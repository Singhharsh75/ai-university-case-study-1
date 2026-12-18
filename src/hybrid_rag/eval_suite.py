"""One runner for every OFFLINE evaluation, so the Streamlit Evaluation page shows a single, dated, reproducible result file.

    PYTHONPATH=src python3 -m hybrid_rag.eval_suite            # fast: hashing embedder only (about 20 s)    -> data/eval_results.json
    PYTHONPATH=src python3 -m hybrid_rag.eval_suite --full     # also the MiniLM rows for the graph question sets (about 1 min)

Everything here is free (no LLM calls). The LLM rows (faithfulness, hallucination, end-to-end latency, tokens, cost) need a key and are run
from the Evaluation page or `graph_rag.compare --llm`; this file never invents them.
Metric types: LABELLED (needs ground truth: recall, precision, MRR, abstain, router accuracy), MEASURED (timings), PROXY (lexical heuristics, LLM rows only).
"""

from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

from .data import DATA_DIR, load_golden
from .evaluate import V2_FLAGS, default_retriever, evaluate, graph_retriever

RESULTS_PATH = DATA_DIR / "eval_results.json"
ROOT = DATA_DIR.parent


def _items(items, golden) -> list[dict]:
    cat = {g["id"]: g.get("category", "core") for g in golden}
    return [{"id": i.id, "category": cat[i.id], "question": i.question, "passed": i.passed, "known_failure": i.known_failure,
             "abstained": i.abstained, "should_abstain": i.should_abstain, "rank": i.rank_of_expected, "returned": i.returned_doc_ids[:4]} for i in items]


def by_category(rows: list[dict]) -> dict:
    agg = defaultdict(lambda: [0, 0])
    for r in rows:
        agg[r["category"]][0] += r["passed"]
        agg[r["category"]][1] += 1
    return {k: {"passed": v[0], "n": v[1], "rate": round(v[0] / v[1], 3)} for k, v in sorted(agg.items())}


def golden_block() -> dict:
    from graph_rag.compare import measure_retrieval
    from workspace.modes import StandardRetriever
    golden = load_golden()
    v1 = default_retriever()
    out = {"n_items": len(golden), "categories": {}, "pipelines": {}}
    for key, retr, flags in (("standard", StandardRetriever(v1), ("known_failure",)), ("v1", v1, ("known_failure",)), ("v2", graph_retriever(), V2_FLAGS)):
        m, items = evaluate(retr, golden, flags)
        rows = _items(items, golden)
        bench = measure_retrieval(retr, golden, repeats=3)["metrics"] if key != "standard" else {}
        out["pipelines"][key] = {"metrics": m, "latency": {k: bench[k] for k in ("lat_p50", "lat_p95", "lat_p99", "qps_1", "qps_4") if k in bench},
                                 "passed": sum(r["passed"] for r in rows), "known_failures": sum(1 for r in rows if r["known_failure"]),
                                 "unexpected_failures": sum(1 for r in rows if not r["passed"] and not r["known_failure"]),
                                 "categories": by_category(rows), "items": rows}
    out["categories"] = {k: v["n"] for k, v in out["pipelines"]["v1"]["categories"].items()}
    return out


def golden_minilm_block() -> dict:
    """All three modes on the real semantic embedder (MiniLM, dense bar 0.5 from the A/B sweep), same golden set."""
    from graph_rag import build_graph_retriever
    from workspace.modes import StandardRetriever
    from .data import load_documents
    from .index import SentenceTransformerEmbedder
    from .retriever import HybridRetriever, RetrieverConfig
    golden = load_golden()
    v1 = HybridRetriever(load_documents(), embedder=SentenceTransformerEmbedder("sentence-transformers/all-MiniLM-L6-v2"), config=RetrieverConfig(min_dense_score=0.5))
    out = {}
    for key, retr, flags in (("standard", StandardRetriever(v1), ("known_failure",)), ("v1", v1, ("known_failure",)), ("v2", build_graph_retriever(hybrid=v1), V2_FLAGS)):
        m, items = evaluate(retr, golden, flags)
        rows = _items(items, golden)
        out[key] = {"metrics": m, "passed": sum(r["passed"] for r in rows), "categories": by_category(rows), "failed_ids": [r["id"] for r in rows if not r["passed"]]}
    return out


def kb_block(minilm: bool) -> dict:
    from graph_rag.kb_eval import build_kb_retrievers, evaluate_questions, summarize
    from hybrid_rag.data import KB_DIR, load_graph_questions
    out = {}
    for emb in ([False, True] if minilm else [False]):
        v1, v2 = build_kb_retrievers(emb)
        for name, path in (("tuned", None), ("heldout", KB_DIR / "graph_questions_heldout.json")):
            rows = evaluate_questions(v1, v2, load_graph_questions(path) if path else None)
            out[f"{name}_{'minilm' if emb else 'hashing'}"] = {
                "summary": summarize(rows),
                "rows": [{k: r[k] for k in ("id", "kind", "question", "hybrid_ok", "graph_ok", "hybrid_rank", "graph_rank", "outcome", "hybrid_abstained", "graph_abstained")} for r in rows]}
    return out


def redteam_block() -> dict:
    from redteam import report
    out = {}
    for label in ("before", "after"):
        p = DATA_DIR / f"redteam_{label}.json"
        if p.exists():
            d = report.load(p)
            out[label] = {"summary": report.summary(d["findings"]), "level": d["meta"].level if hasattr(d["meta"], "level") else d["meta"].get("level"),
                          "started": d["meta"].started if hasattr(d["meta"], "started") else d["meta"].get("started")}
    return out


LLM_RESULTS_PATH = DATA_DIR / "eval_results_llm.json"


def sample_golden(n: int) -> list[dict]:
    """Every k-th golden item so each category is represented; n=100 is the whole set."""
    g = load_golden()
    if n >= len(g):
        return g
    step = len(g) / n
    return [g[int(i * step)] for i in range(n)]


def run_llm_sample(n: int, pipeline: str = "v1", chain=None, use_router: bool = False) -> dict:
    """Score real LLM answers on a sample of the golden set. SPENDS CREDIT: one call per answerable item (abstains never reach the model).
    Metrics are PROXIES (groundedness, citation accuracy, faithfulness) plus MEASURED latency, tokens and list-price cost."""
    from .evaluate import evaluate_generation
    from .llm import build_default_chain
    golden = sample_golden(n)
    retr = graph_retriever() if pipeline == "v2" else default_retriever()
    chain = chain or build_default_chain()
    m, rows = evaluate_generation(retr, golden, chain, max_tokens=300)
    out = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "pipeline": pipeline, "n_items": len(golden), "metrics": m,
           "models": [getattr(chain.primary, "model", ""), getattr(chain.fallback, "model", "")],
           "note": "Sample of the golden set; proxies, not truth. 'Faithful' means consistent with the retrieved sources."}
    LLM_RESULTS_PATH.write_text(json.dumps(out, indent=1, default=str) + "\n")
    return out


ANSWERABILITY_PATH = DATA_DIR / "eval_results_answerability.json"
_KEYS = ("recall_at_k", "evidence_recall_at_k", "precision_at_k", "mrr", "abstain_acc", "answer_precision", "answer_recall", "false_abstain_rate", "false_answer_rate")


def run_answerability(gate=None) -> dict:
    """Golden set through each pipeline WITHOUT and WITH the answerability gate, using the real judge (spends a few cents). Every refusal the
    gate adds is classified: correct (the question should be refused), justified (an answerable question whose answer chunk was NOT retrieved, so
    answering would have been unsupported) or judge error (answer chunk was retrieved and the gate refused anyway)."""
    from workspace.modes import StandardRetriever
    from .answerability import GatedRetriever, build_gate
    gate = gate or build_gate()
    golden = load_golden()
    G = {g["id"]: g for g in golden}
    v1 = default_retriever()
    out = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "n_items": len(golden), "pipelines": {}}
    for key, base, flags in (("standard", StandardRetriever(v1), ("known_failure",)), ("v1", v1, ("known_failure",)), ("v2", graph_retriever(), V2_FLAGS)):
        m0, it0 = evaluate(base, golden, flags)
        gated = GatedRetriever(base, gate)
        t0 = time.perf_counter()
        m1, it1 = evaluate(gated, golden, flags)
        before = {i.id: i for i in it0}
        cls = {"correct_refusal": [], "justified_refusal": [], "judge_error": []}
        for i in it1:
            b = before[i.id]
            if i.abstained and not b.abstained:
                g = G[i.id]
                if g["should_abstain"]:
                    cls["correct_refusal"].append(i.id)
                elif b.evidence_found is False:
                    cls["justified_refusal"].append(i.id)
                else:
                    cls["judge_error"].append(i.id)
        newly_answered_wrong = [i.id for i in it1 if not i.abstained and G[i.id]["should_abstain"]]
        out["pipelines"][key] = {
            "before": {k: m0.get(k) for k in _KEYS}, "after": {k: m1.get(k) for k in _KEYS},
            "passed_before": sum(i.passed for i in it0), "passed_after": sum(i.passed for i in it1),
            "refusals_added": cls, "still_false_answers": newly_answered_wrong,
            "false_answers_before": [i.id for i in it0 if not i.abstained and G[i.id]["should_abstain"]],
            "seconds": round(time.perf_counter() - t0, 1)}
    ds = [d for d in gate._memo.values()]
    judged = [d for d in ds if d.stage in ("judge", "unparseable", "unavailable")]
    out["gate"] = {"decisions": len(ds), "fast_path": sum(d.stage == "fast" for d in ds), "judge_calls": len(judged),
                   "unparseable_or_unavailable": sum(d.answerable is None for d in ds),
                   "cost_usd": round(sum(d.cost_usd for d in ds), 5),
                   "judge_latency_ms_median": round(sorted(d.ms for d in judged)[len(judged) // 2], 0) if judged else None,
                   "fast_latency_ms_median": round(sorted(d.ms for d in ds if d.stage == "fast")[max(0, sum(d.stage == "fast" for d in ds) // 2 - 1)], 0) if any(d.stage == "fast" for d in ds) else None}
    ANSWERABILITY_PATH.write_text(json.dumps(out, indent=1, default=str) + "\n")
    return out


def load_answerability() -> dict | None:
    return json.loads(ANSWERABILITY_PATH.read_text()) if ANSWERABILITY_PATH.exists() else None


def load_llm() -> dict | None:
    return json.loads(LLM_RESULTS_PATH.read_text()) if LLM_RESULTS_PATH.exists() else None


def run_offline(minilm: bool = False, previous: dict | None = None) -> dict:
    from workspace.router_eval import evaluate_router, evaluate_two_stage
    t0 = time.perf_counter()
    res = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "embedder": "HashingEmbedder (offline default)", "golden": golden_block(), "kb": kb_block(minilm),
           "router": {k: v for k, v in evaluate_router().items() if k != "rows"}, "router_two_stage": {k: v for k, v in evaluate_two_stage().items() if k != "rows"},
           "redteam": redteam_block()}
    ab = DATA_DIR / "embedder_ab.json"
    res["embedder_ab"] = json.loads(ab.read_text()) if ab.exists() else None
    res["kb_has_minilm"] = minilm
    res["golden_minilm"] = golden_minilm_block() if minilm else None
    if not minilm and previous and previous.get("golden_minilm"):
        # a fast re-run keeps the earlier MiniLM rows (slow to rebuild) but stamps them with their own date so they are not read as fresh
        res["golden_minilm"], res["kb_has_minilm"], res["minilm_generated"] = previous["golden_minilm"], True, previous.get("minilm_generated") or previous["generated"]
        res["kb"].update({k: v for k, v in previous["kb"].items() if k.endswith("minilm")})
    elif minilm:
        res["minilm_generated"] = res["generated"]
    res["seconds"] = round(time.perf_counter() - t0, 1)
    return res


def save(res: dict) -> None:
    RESULTS_PATH.write_text(json.dumps(res, indent=1, default=str) + "\n")


def load() -> dict | None:
    return json.loads(RESULTS_PATH.read_text()) if RESULTS_PATH.exists() else None


def main(argv: list[str]) -> int:
    if "--answerability" in argv:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
        a = run_answerability()
        for k, v in a["pipelines"].items():
            b, f = v["before"], v["after"]
            print(f"{k:8} false-answer {b['false_answer_rate']} -> {f['false_answer_rate']} | false-abstain {b['false_abstain_rate']} -> {f['false_abstain_rate']} | "
                  f"passed {v['passed_before']} -> {v['passed_after']} | refusals {{{', '.join(f'{c}: {len(x)}' for c, x in v['refusals_added'].items())}}} | still false answers {v['still_false_answers']}")
        print("gate:", a["gate"])
        return 0
    res = run_offline(minilm="--full" in argv, previous=load())
    save(res)
    g = res["golden"]["pipelines"]
    for k, v in g.items():
        print(f"{k:8} passed {v['passed']}/{res['golden']['n_items']}  recall@k {v['metrics']['recall_at_k']}  MRR {v['metrics']['mrr']}  unexpected failures {v['unexpected_failures']}")
    for k, v in (res.get("golden_minilm") or {}).items():
        print(f"MiniLM {k:8} passed {v['passed']}/{res['golden']['n_items']}  recall@k {v['metrics']['recall_at_k']}  MRR {v['metrics']['mrr']}  false-answer {v['metrics']['false_answer_rate']}")
    for k, v in res["kb"].items():
        s = v["summary"]
        print(f"kb {k:16} hybrid {s['hybrid_found']}/{s['graph_questions']}  graph {s['graph_found']}/{s['graph_questions']}  controls both-ok {s['controls_both_ok']}/{s['controls']}")
    print(f"router accuracy {res['router']['accuracy']}  | redteam after {res['redteam'].get('after', {}).get('summary')}  | {res['seconds']}s -> {RESULTS_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
