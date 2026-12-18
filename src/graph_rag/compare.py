"""Version comparison: Hybrid RAG (v1) against GraphRAG (v2) on the golden set.

    PYTHONPATH=src python3 -m graph_rag.compare          # retrieval-only, free   -> docs/comparison.md
    PYTHONPATH=src python3 -m graph_rag.compare --llm    # adds generation rows, about 16 LLM calls (a few cents)

A row only gets a verdict of better/worse when the gap is at least one golden item (0.1) or, for latency and
throughput, 10%. Otherwise it is a tie.
"""

from __future__ import annotations

import csv
import io
import sys
import time
from pathlib import Path

from hybrid_rag.bench import retrieval_benchmark
from hybrid_rag.data import load_golden
from hybrid_rag.evaluate import V2_FLAGS, evaluate, evaluate_generation

ROOT = Path(__file__).resolve().parents[2]

# (section, key, label, what it measures, type, lower_is_better, kind)   kind: rate | count | ms | rate_s | usd | num
SPEC = [
    ("Retrieval relevancy", "recall_at_k", "Recall@k", "answerable questions whose right source is in the top k", "labelled", False, "rate"),
    ("Retrieval relevancy", "precision_at_k", "Precision@k (context relevancy)", "share of returned chunks that come from a right source", "labelled", False, "rate"),
    ("Retrieval relevancy", "mrr", "MRR", "1 / rank of the first right source, averaged", "labelled", False, "rate"),
    ("Retrieval relevancy", "ndcg_at_k", "nDCG@k", "how early the right chunks are ranked among those returned", "labelled", False, "rate"),
    ("Retrieval relevancy", "items_passed", "Golden items passed", "items where decision and source are both right (of the golden set)", "labelled", False, "count"),
    ("Decision quality", "answer_precision", "Answer precision", "of what was answered, the share that should have been", "labelled", False, "rate"),
    ("Decision quality", "answer_recall", "Answer recall", "of what should be answered, the share that was", "labelled", False, "rate"),
    ("Decision quality", "false_abstain_rate", "False-abstain rate", "answerable questions refused", "labelled", True, "rate"),
    ("Decision quality", "false_answer_rate", "False-answer rate", "out-of-scope questions answered", "labelled", True, "rate"),
    ("Decision quality", "stale_leaks", "Stale-version leaks", "superseded documents returned", "labelled", True, "count"),
    ("Speed", "lat_p50", "Retrieval latency P50", "median time per retrieval", "measured", True, "ms"),
    ("Speed", "lat_p95", "Retrieval latency P95", "95th percentile", "measured", True, "ms"),
    ("Speed", "lat_p99", "Retrieval latency P99", "99th percentile", "measured", True, "ms"),
    ("Speed", "qps_1", "Throughput, 1 thread (QPS)", "retrievals per second, sequential", "measured", False, "qps"),
    ("Speed", "qps_4", "Throughput, 4 threads (QPS)", "retrievals per second, 4 concurrent callers", "measured", False, "qps"),
    ("Answer text", "wer_extractive", "Word error rate, extractive answers", "word edits vs a reference answer / reference words; lower is better; punishes quoting a whole chunk", "labelled", True, "rate"),
    ("Faithfulness (LLM run)", "groundedness_avg", "Groundedness score", "answer sentences supported by the cited source", "proxy", False, "rate"),
    ("Faithfulness (LLM run)", "citation_accuracy_avg", "Citation accuracy", "cited sentences backed by the chunk they cite", "proxy", False, "rate"),
    ("Faithfulness (LLM run)", "faithful_rate", "Faithful rate", "answers consistent with the sources (not 'true')", "proxy", False, "rate"),
    ("Faithfulness (LLM run)", "hallucination_rate", "Hallucination rate", "answers flagged as possibly unsupported", "proxy", True, "rate"),
    ("Faithfulness (LLM run)", "decision_accuracy", "Decision accuracy", "answered or escalated as the golden set expects", "labelled", False, "rate"),
    ("Faithfulness (LLM run)", "fallback_rate", "Fallback rate", "LLM answers served by the fallback model", "measured", True, "rate"),
    ("Faithfulness (LLM run)", "wer_avg", "Word error rate, LLM answers", "word edits vs a reference answer; a correct answer phrased differently still scores badly", "labelled", True, "rate"),
    ("Cost and latency (LLM run)", "ttft_p50", "First-token latency P50", "time to the first streamed token", "measured", True, "ms"),
    ("Cost and latency (LLM run)", "ttft_p95", "First-token latency P95", "95th percentile", "measured", True, "ms"),
    ("Cost and latency (LLM run)", "tokens_per_s_avg", "Generation speed (tokens/s)", "output tokens per second after the first token", "measured", False, "qps"),
    ("Cost and latency (LLM run)", "latency_p95_ms", "End-to-end latency P95", "question to validated answer", "measured", True, "ms"),
    ("Cost and latency (LLM run)", "tokens_in", "Tokens in (total)", "prompt tokens for the golden-set questions", "measured", True, "num"),
    ("Cost and latency (LLM run)", "tokens_out", "Tokens out (total)", "completion tokens for the golden-set questions", "measured", True, "num"),
    ("Cost and latency (LLM run)", "cost_usd", "Estimated cost (total)", "list-price estimate, not the invoice", "measured", True, "usd"),
]


def measure_retrieval(retriever, golden: list[dict] | None = None, repeats: int = 5) -> dict:
    golden = golden or load_golden()
    metrics, items = evaluate(retriever, golden, V2_FLAGS if "Graph" in type(retriever).__name__ else ("known_failure",))
    bench = retrieval_benchmark(retriever, [g["question"] for g in golden], threads=(1, 4), repeats=repeats)
    lat = bench["latency_ms"][1]
    return {"metrics": {**metrics, "items_passed": sum(1 for i in items if i.passed),
                        "lat_p50": lat["p50"], "lat_p95": lat["p95"], "lat_p99": lat["p99"],
                        "qps_1": bench["qps"][1], "qps_4": bench["qps"][4]}, "items": items}


def measure_generation(retriever, chain, golden: list[dict] | None = None, stream: bool = False) -> dict:
    m, rows = evaluate_generation(retriever, golden or load_golden(), chain, stream=stream)
    return {"metrics": m, "rows": rows}


def verdict(a, b, lower_better: bool, kind: str) -> str:
    if a is None or b is None:
        return "n/a"
    delta = b - a
    tie = (abs(delta) / max(abs(a), 1e-9) < 0.10) if kind in ("ms", "qps", "num", "usd") else (abs(delta) < 0.0299)
    if kind in ("count",):
        tie = abs(delta) < 1
    if tie:
        return "tie"
    return "better" if (delta < 0) == lower_better else "worse"


def build_rows(v1: dict, v2: dict, g1: dict | None = None, g2: dict | None = None) -> list[dict]:
    rows = []
    for section, key, label, what, typ, lower, kind in SPEC:
        a = (v1["metrics"].get(key) if key in v1["metrics"] else (g1["metrics"].get(key) if g1 else None))
        b = (v2["metrics"].get(key) if key in v2["metrics"] else (g2["metrics"].get(key) if g2 else None))
        rows.append({"section": section, "metric": label, "what": what, "type": typ, "v1": a, "v2": b,
                     "delta": (round(b - a, 4) if a is not None and b is not None else None),
                     "verdict": verdict(a, b, lower, kind), "kind": kind})
    return rows


def per_question(v1: dict, v2: dict, g1: dict | None = None, g2: dict | None = None) -> list[dict]:
    out = []
    gm1 = {r["id"]: r for r in (g1["rows"] if g1 else [])}
    gm2 = {r["id"]: r for r in (g2["rows"] if g2 else [])}
    for a, b in zip(v1["items"], v2["items"]):
        r1, r2 = a.rank_of_expected, b.rank_of_expected
        winner = "tie" if r1 == r2 else ("v2" if r2 is not None and (r1 is None or r2 < r1) else "v1")
        if a.should_abstain:
            winner = "tie" if a.passed == b.passed else ("v2" if b.passed else "v1")
        out.append({"id": a.id, "question": a.question, "v1_rank": r1, "v2_rank": r2, "winner": winner,
                    "v1_pass": a.passed, "v2_pass": b.passed,
                    "v1_faithful": gm1.get(a.id, {}).get("faithful"), "v2_faithful": gm2.get(a.id, {}).get("faithful")})
    return out


def fmt(v, kind: str) -> str:
    if v is None:
        return "n/a"
    return {"rate": f"{v:.2f}", "count": f"{int(v)}", "ms": f"{v:.2f} ms", "qps": f"{v:,.0f}", "num": f"{int(v):,}", "usd": f"${v:.4f}"}.get(kind, str(v))


def to_markdown(rows: list[dict], pq: list[dict], meta: dict) -> str:
    out = ["# Hybrid RAG (v1) vs GraphRAG (v2)", "",
           f"Generated {meta['when']} on the {meta['n_items']}-item golden set. Embedder: **{meta['embedder']}**. v2 graph weights: {meta['graph']} (untuned).", "",
           "**Read this first.** One golden item moves a rate by 0.01 and a 100-item set is still a small sample, so a verdict is only `better` or `worse` when the gap is at "
           "least three items (0.03) or, for speed and cost, 10%. Otherwise it is a `tie`. `labelled` rows need ground truth; `proxy` rows are lexical heuristics "
           "(\"faithful\" means consistent with the retrieved sources, not true); `measured` rows are timings or token counts. Golden item g04 is a known "
           "failure for both versions.", ""]
    for section in dict.fromkeys(r["section"] for r in rows):
        out += [f"## {section}", "", "| Metric | What it measures | Type | Hybrid (v1) | GraphRAG (v2) | Delta | Verdict |", "|---|---|---|---|---|---|---|"]
        for r in (x for x in rows if x["section"] == section):
            d = "n/a" if r["delta"] is None else (f"{r['delta']:+.2f}" if r["kind"] in ("rate",) else f"{r['delta']:+,.2f}")
            out.append(f"| {r['metric']} | {r['what']} | {r['type']} | {fmt(r['v1'], r['kind'])} | {fmt(r['v2'], r['kind'])} | {d} | {r['verdict']} |")
        out.append("")
    out += ["## Per question", "", "| ID | Question | v1 rank | v2 rank | Winner | v1 pass | v2 pass |", "|---|---|---|---|---|---|---|"]
    out += [f"| {q['id']} | {q['question']} | {q['v1_rank'] or '-'} | {q['v2_rank'] or '-'} | {q['winner']} | {q['v1_pass']} | {q['v2_pass']} |" for q in pq]
    return "\n".join(out) + "\n"


def to_csv(rows: list[dict]) -> str:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["section", "metric", "what", "type", "v1", "v2", "delta", "verdict"])
    for r in rows:
        w.writerow([r["section"], r["metric"], r["what"], r["type"], r["v1"], r["v2"], r["delta"], r["verdict"]])
    return buf.getvalue()


def make_meta(v1_retriever, v2_retriever, golden) -> dict:
    g = v2_retriever.gconfig
    return {"when": time.strftime("%Y-%m-%d %H:%M"), "n_items": len(golden), "embedder": type(v1_retriever.dense.embedder).__name__,
            "graph": f"w_code={g.w_code}, w_prod={g.w_prod}, max_injected={g.max_injected}, enrichment={g.enrich_mode}"}


def main(argv: list[str]) -> int:
    from hybrid_rag.evaluate import default_retriever
    from hybrid_rag.llm import build_default_chain
    from .retriever import build_graph_retriever

    golden = load_golden()
    v1r = default_retriever()
    v2r = build_graph_retriever(hybrid=v1r)
    v1, v2 = measure_retrieval(v1r, golden), measure_retrieval(v2r, golden)
    g1 = g2 = None
    if "--llm" in argv:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
        chain = build_default_chain()
        g1, g2 = measure_generation(v1r, chain, golden, stream=True), measure_generation(v2r, chain, golden, stream=True)
    rows = build_rows(v1, v2, g1, g2)
    md = to_markdown(rows, per_question(v1, v2, g1, g2), make_meta(v1r, v2r, golden))
    out = ROOT / "docs" / "comparison.md"
    out.write_text(md)
    print(md)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
