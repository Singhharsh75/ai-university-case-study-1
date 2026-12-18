"""Golden-set evaluation and regression check.

Usage (from the repo root):
    python3 -m hybrid_rag.evaluate                    # print results
    python3 -m hybrid_rag.evaluate --write-baseline   # save current metrics as the baseline

Metrics (answerable questions unless noted):
- recall@k:     fraction of questions where an expected doc appears in the top-k hits
- precision@k:  fraction of returned hits that belong to an expected doc
- mrr:          mean reciprocal rank of the first expected doc
- abstain_acc:  fraction of ALL questions where abstain/answer matched should_abstain
- stale_leaks:  count of forbidden (older-version) docs that appeared in any result
- answer_precision / answer_recall: the answer-or-abstain DECISION, positive class = "should answer".
    precision = of the questions we answered, the share that should have been answered
    recall    = of the questions that should be answered, the share we actually answered
- false_abstain_rate: answerable questions we refused (customer gets sent to a human needlessly)
- false_answer_rate:  out-of-scope questions we answered (risk of a made-up answer)
"""

from __future__ import annotations

import json
import math
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from .answer import build_answer
from .data import DATA_DIR, load_documents, load_golden
from .metrics import percentile, word_error_rate
from .retriever import HybridRetriever, RetrieverConfig

BASELINE_PATH = DATA_DIR / "golden_baseline.json"


def baseline_path_for(pipeline: str = "v1") -> Path:
    return BASELINE_PATH if pipeline == "v1" else DATA_DIR / f"golden_baseline_{pipeline}.json"
HIGHER_IS_BETTER = ("recall_at_k", "evidence_recall_at_k", "precision_at_k", "mrr", "ndcg_at_k", "abstain_acc", "answer_precision", "answer_recall")
LOWER_IS_BETTER = ("stale_leaks", "false_abstain_rate", "false_answer_rate")


@dataclass
class ItemResult:
    id: str
    question: str
    passed: bool
    abstained: bool
    should_abstain: bool
    returned_doc_ids: list[str]
    rank_of_expected: int | None
    known_failure: str = ""
    evidence_found: bool | None = None     # chunk level: does any returned chunk contain the answer-bearing phrase (items with `evidence` only)


V2_FLAGS = ("known_failure", "known_failure_v2")     # an item can be a known failure for GraphRAG only


def evaluate(retriever: HybridRetriever, golden: list[dict], flag_keys: tuple[str, ...] = ("known_failure",)) -> tuple[dict, list[ItemResult]]:
    items: list[ItemResult] = []
    recall_hits = mrr_sum = answerable = 0
    ndcg_sum = 0.0
    wer_vals: list[float] = []
    returned_total = relevant_returned = stale_leaks = abstain_correct = 0
    ev_total = ev_hits = 0

    for g in golden:
        res = retriever.retrieve(g["question"])
        ids = [h.chunk.doc_id for h in res.hits]
        expected, forbidden = set(g["expected_doc_ids"]), set(g["forbidden_doc_ids"])
        stale_leaks += sum(1 for d in ids if d in forbidden)
        abstain_ok = res.abstained == g["should_abstain"]
        abstain_correct += abstain_ok

        rank = None
        if not g["should_abstain"]:
            answerable += 1
            returned_total += len(ids)
            relevant_returned += sum(1 for d in ids if d in expected)
            rank = next((i for i, d in enumerate(ids, start=1) if d in expected), None)
            recall_hits += rank is not None
            mrr_sum += (1 / rank) if rank else 0.0
            # nDCG@k with binary relevance over the returned list: how early the RIGHT chunks are ranked.
            # The ideal ordering is the same chunks with the relevant ones first, so this measures ordering,
            # not recall (recall@k covers whether the right source was found at all).
            rel = [1 if d in expected else 0 for d in ids]
            dcg = sum(r / math.log2(i + 1) for i, r in enumerate(rel, start=1))
            idcg = sum(1 / math.log2(i + 1) for i in range(1, sum(rel) + 1))
            ndcg_sum += (dcg / idcg) if idcg else 0.0
            if g.get("reference_answer") and not res.abstained:
                wer_vals.append(word_error_rate(g["reference_answer"], build_answer(res).text))

        evidence_found = None
        if not g["should_abstain"] and g.get("evidence"):
            evidence_found = any(re.search(g["evidence"], h.chunk.text, re.I) for h in res.hits)
            ev_total += 1
            ev_hits += evidence_found
        passed = abstain_ok and not (set(ids) & forbidden) and (g["should_abstain"] or rank is not None)
        items.append(ItemResult(g["id"], g["question"], passed, res.abstained,
                                g["should_abstain"], ids, rank, next((g[k] for k in flag_keys if g.get(k)), ""), evidence_found))

    answered = [(g, it) for g, it in zip(golden, items) if not it.abstained]
    should_answer = [(g, it) for g, it in zip(golden, items) if not g["should_abstain"]]
    tp = sum(1 for g, _ in answered if not g["should_abstain"])
    n_answerable = len(should_answer)
    n_out_of_scope = len(golden) - n_answerable

    metrics = {
        "n_items": len(golden),
        "recall_at_k": round(recall_hits / answerable, 4) if answerable else 0.0,
        "precision_at_k": round(relevant_returned / returned_total, 4) if returned_total else 0.0,
        "mrr": round(mrr_sum / answerable, 4) if answerable else 0.0,
        "ndcg_at_k": round(ndcg_sum / answerable, 4) if answerable else 0.0,
        # CHUNK-level recall: the returned chunks contain the answer-bearing phrase. recall_at_k only checks the right DOCUMENT, which can
        # be satisfied by a chunk that does not hold the answer.
        "evidence_recall_at_k": round(ev_hits / ev_total, 4) if ev_total else None,
        "wer_extractive": round(sum(wer_vals) / len(wer_vals), 4) if wer_vals else None,
        "abstain_acc": round(abstain_correct / len(golden), 4),
        "stale_leaks": stale_leaks,
        "answer_precision": round(tp / len(answered), 4) if answered else 0.0,
        "answer_recall": round(tp / n_answerable, 4) if n_answerable else 0.0,
        "false_abstain_rate": round(sum(1 for _, it in should_answer if it.abstained) / n_answerable, 4) if n_answerable else 0.0,
        "false_answer_rate": round(sum(1 for g, it in zip(golden, items) if g["should_abstain"] and not it.abstained)
                                   / n_out_of_scope, 4) if n_out_of_scope else 0.0,
    }
    return metrics, items


def evaluate_generation(retriever: HybridRetriever, golden: list[dict], chain, max_tokens: int = 300, stream: bool = False) -> tuple[dict, list[dict]]:
    """Run the golden questions through the LLM and score every answer. Spends tokens: one call per item.

    Measures what retrieval metrics cannot: whether the generated text stays inside its sources.
    """
    from .llm import generate_answer
    from .metrics import assess_answer

    rows: list[dict] = []
    for g in golden:
        t0 = time.perf_counter()
        res = retriever.retrieve(g["question"])
        ans, comp = generate_answer(g["question"], res, chain, max_tokens=max_tokens, stream=stream)
        ms = (time.perf_counter() - t0) * 1000
        q = assess_answer(ans.text, res.hits) if not ans.escalated else None
        rows.append({
            "id": g["id"], "should_abstain": g["should_abstain"], "escalated": ans.escalated,
            "decision_ok": ans.escalated == g["should_abstain"],
            "model": comp.model if comp else "", "used_fallback": bool(comp and comp.used_fallback),
            "groundedness": q.groundedness if q else None,
            "citation_accuracy": q.citation_accuracy if q else None,
            "faithful": q.faithful if q else None,
            "unsupported": (q.unsupported_numbers + q.unsupported_codes) if q else [],
            "tokens_in": comp.tokens_in if comp else 0, "tokens_out": comp.tokens_out if comp else 0,
            "cost_usd": comp.cost_usd if comp else 0.0, "latency_ms": round(ms, 1),
            "ttft_ms": comp.ttft_ms if comp else None, "tokens_per_s": comp.tokens_per_s if comp else None,
            "wer": word_error_rate(g["reference_answer"], ans.text) if (g.get("reference_answer") and not ans.escalated) else None,
        })
    judged = [r for r in rows if r["faithful"] is not None]
    cited = [r["citation_accuracy"] for r in rows if r["citation_accuracy"] is not None]
    metrics = {
        "n_items": len(rows),
        "decision_accuracy": round(sum(r["decision_ok"] for r in rows) / len(rows), 4) if rows else 0.0,
        "groundedness_avg": round(sum(r["groundedness"] for r in judged) / len(judged), 4) if judged else None,
        "citation_accuracy_avg": round(sum(cited) / len(cited), 4) if cited else None,
        "faithful_rate": round(sum(r["faithful"] for r in judged) / len(judged), 4) if judged else None,
        "hallucination_rate": round(sum(not r["faithful"] for r in judged) / len(judged), 4) if judged else None,
        "fallback_rate": round(sum(r["used_fallback"] for r in rows if r["model"]) / max(1, sum(1 for r in rows if r["model"])), 4),
        "latency_p95_ms": round(percentile([r["latency_ms"] for r in rows], 95), 1),
        "cost_usd": round(sum(r["cost_usd"] for r in rows), 5),
        "tokens_in": sum(r["tokens_in"] for r in rows),
        "tokens_out": sum(r["tokens_out"] for r in rows),
        "wer_avg": round(sum(r["wer"] for r in rows if r["wer"] is not None) / max(1, sum(1 for r in rows if r["wer"] is not None)), 4) if any(r["wer"] is not None for r in rows) else None,
        "ttft_p50": round(percentile([r["ttft_ms"] for r in rows if r["ttft_ms"] is not None], 50), 1) if any(r["ttft_ms"] is not None for r in rows) else None,
        "ttft_p95": round(percentile([r["ttft_ms"] for r in rows if r["ttft_ms"] is not None], 95), 1) if any(r["ttft_ms"] is not None for r in rows) else None,
        "tokens_per_s_avg": round(sum(r["tokens_per_s"] for r in rows if r["tokens_per_s"]) / max(1, sum(1 for r in rows if r["tokens_per_s"])), 1) if any(r["tokens_per_s"] for r in rows) else None,
    }
    return metrics, rows


def compare_to_baseline(metrics: dict, baseline: dict) -> list[str]:
    """Return a list of regressions (empty list means no regression)."""
    problems = []
    # A baseline written before a metric existed simply has no value to compare against (skip it).
    # A metric missing from the CURRENT results is a bug and raises KeyError on purpose.
    for k in HIGHER_IS_BETTER:
        if baseline.get(k) is not None and metrics.get(k) is not None and metrics[k] < baseline[k] - 1e-9:
            problems.append(f"{k} dropped: {baseline[k]} -> {metrics[k]}")
    for k in LOWER_IS_BETTER:
        if k in baseline and metrics[k] > baseline[k]:
            problems.append(f"{k} rose: {baseline[k]} -> {metrics[k]}")
    return problems


def default_retriever(config: RetrieverConfig | None = None) -> HybridRetriever:
    return HybridRetriever(load_documents(), config=config)


def graph_retriever(config: RetrieverConfig | None = None):
    from graph_rag import build_graph_retriever          # lazy: v1 does not depend on the graph package
    g = build_graph_retriever()
    return g.with_config(config) if config else g


def main(argv: list[str]) -> int:
    pipeline = argv[argv.index("--pipeline") + 1] if "--pipeline" in argv else "v1"
    bp = baseline_path_for(pipeline)
    metrics, items = evaluate(graph_retriever() if pipeline == "v2" else default_retriever(), load_golden(), V2_FLAGS if pipeline == "v2" else ("known_failure",))
    print(f"pipeline: {pipeline}")
    for it in items:
        mark = ("XPASS" if it.passed else "XFAIL") if it.known_failure else ("PASS" if it.passed else "FAIL")
        print(f"[{mark}] {it.id} abstained={it.abstained} rank={it.rank_of_expected} "
              f"top={it.returned_doc_ids[:2]}  {it.question}")
    print(json.dumps(metrics, indent=2))

    if "--write-baseline" in argv:
        old = json.loads(bp.read_text()) if bp.exists() else {}
        if "_note" in old:                       # the note explains why the baseline changed: keep it, edit it by hand
            metrics = {**metrics, "_note": old["_note"]}
        bp.write_text(json.dumps(metrics, indent=2) + "\n")
        print(f"baseline written to {bp}")
        return 0
    if bp.exists():
        problems = compare_to_baseline(metrics, json.loads(bp.read_text()))
        for p in problems:
            print("REGRESSION:", p)
        return 1 if problems else 0
    print("no baseline yet; run with --write-baseline")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
