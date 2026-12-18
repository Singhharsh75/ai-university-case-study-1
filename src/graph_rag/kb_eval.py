"""Measure Hybrid RAG (v1) against GraphRAG (v2) on the Nimbus Edge question set (docs/knowledge_base/graph_questions.json).

    PYTHONPATH=src python3 -m graph_rag.kb_eval

For every question it reports whether the expected source is in each pipeline's top-k, at which rank, and what each returned.
`graph` questions are designed so hybrid retrieval misses and GraphRAG finds the source; `control` questions should work in
both; `abstain` must be refused by both. The result is written to docs/knowledge_base/RESULTS.md.
These are measurements of a small synthetic set, not a benchmark.
"""

from __future__ import annotations

import sys
import time

from hybrid_rag.data import KB_DIR, load_graph_questions, load_kb_documents
from hybrid_rag.retriever import HybridRetriever

from .retriever import build_graph_retriever


def build_kb_retrievers(minilm: bool = False):
    """minilm=True swaps the offline HashingEmbedder for MiniLM with its separately tuned dense bar (0.5), the same pairing as ab_embedder."""
    docs = load_kb_documents()
    if minilm:
        from hybrid_rag.index import SentenceTransformerEmbedder
        from hybrid_rag.retriever import RetrieverConfig
        hybrid = HybridRetriever(docs, embedder=SentenceTransformerEmbedder("sentence-transformers/all-MiniLM-L6-v2"), config=RetrieverConfig(min_dense_score=0.5))
    else:
        hybrid = HybridRetriever(docs)
    return hybrid, build_graph_retriever(hybrid=hybrid)


def _rank(result, expected: list[str]):
    for i, h in enumerate(result.hits, start=1):
        if h.chunk.doc_id in expected:
            return i
    return None


def evaluate_questions(v1, v2, questions: list[dict] | None = None) -> list[dict]:
    rows = []
    for q in questions or load_graph_questions():
        r1, r2 = v1.retrieve(q["question"]), v2.retrieve(q["question"])
        if q["kind"] == "abstain":
            ok1, ok2, rank1, rank2 = r1.abstained, r2.abstained, None, None
        else:
            rank1, rank2 = _rank(r1, q["expected_doc_ids"]), _rank(r2, q["expected_doc_ids"])
            ok1, ok2 = rank1 is not None, rank2 is not None
        outcome = ("graph-only" if ok2 and not ok1 else "both" if ok1 and ok2 else "hybrid-only" if ok1 else "neither")
        rows.append({"id": q["id"], "kind": q["kind"], "question": q["question"], "expected": q["expected_doc_ids"], "hops": q["hops"],
                     "hybrid_ok": ok1, "graph_ok": ok2, "hybrid_rank": rank1, "graph_rank": rank2, "outcome": outcome,
                     "hybrid_top": [h.chunk.chunk_id for h in r1.hits], "graph_top": [(h.chunk.chunk_id, h.via) for h in r2.hits],
                     "graph_hops": r2.meta.get("hops", []), "hybrid_abstained": r1.abstained, "graph_abstained": r2.abstained})
    return rows


def summarize(rows: list[dict]) -> dict:
    g = [r for r in rows if r["kind"] == "graph"]
    c = [r for r in rows if r["kind"] != "graph"]
    return {"graph_questions": len(g), "hybrid_found": sum(r["hybrid_ok"] for r in g), "graph_found": sum(r["graph_ok"] for r in g),
            "graph_only": sum(r["outcome"] == "graph-only" for r in g),
            "controls": len(c), "controls_both_ok": sum(r["hybrid_ok"] and r["graph_ok"] for r in c)}


def to_markdown(rows: list[dict], s: dict, heldout: bool = False) -> str:
    o = ["# Measured results: Hybrid RAG vs GraphRAG on the Nimbus Edge " + ("HELD-OUT questions" if heldout else "questions"), "",
         *(["These questions were written AFTER the graph weights and hop settings were last changed and were not reworded after seeing results. "
            "They are the honest test of the first question set, which the graph was tuned on.", ""] if heldout else []),
         f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `python -m graph_rag.kb_eval`. Settings are the defaults; GraphRAG weights are untuned.", "",
         f"- Graph questions: hybrid found the source in **{s['hybrid_found']}/{s['graph_questions']}**, GraphRAG in **{s['graph_found']}/{s['graph_questions']}** "
         f"(found by GraphRAG only: {s['graph_only']}).",
         f"- Control and abstain questions answered correctly by both: **{s['controls_both_ok']}/{s['controls']}**.", "",
         "| ID | Kind | Question | Expected | Hybrid | GraphRAG | Outcome |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        h = "abstained" if r["kind"] == "abstain" and r["hybrid_ok"] else (f"rank {r['hybrid_rank']}" if r["hybrid_rank"] else "miss")
        g = "abstained" if r["kind"] == "abstain" and r["graph_ok"] else (f"rank {r['graph_rank']}" if r["graph_rank"] else "miss")
        o.append(f"| {r['id']} | {r['kind']} | {r['question']} | {', '.join(r['expected']) or '-'} | {h} | {g} | {r['outcome']} |")
    o += ["", "## What each pipeline returned", ""]
    for r in rows:
        o += [f"### {r['id']} {r['question']}", f"- Hybrid: {', '.join(r['hybrid_top']) or 'abstained'}"]
        o += [f"- GraphRAG: {', '.join(f'{c} [{'; '.join(v)}]' for c, v in r['graph_top']) or 'abstained'}", ""]
    o += ["## Reading this", "", "- A `graph` question that hybrid also finds means the vocabulary gap is too small: reword the question, do not tune the graph.",
          "- A `graph` question that GraphRAG misses means no identifier path reaches the source from the documents search returns.",
          "- Ten questions on one synthetic knowledge base show a mechanism, not a benchmark."]
    return "\n".join(o) + "\n"


def main(argv: list[str]) -> int:
    heldout = "--heldout" in argv
    minilm = "--minilm" in argv
    v1, v2 = build_kb_retrievers(minilm)
    rows = evaluate_questions(v1, v2, load_graph_questions(KB_DIR / "graph_questions_heldout.json") if heldout else None)
    s = summarize(rows)
    for r in rows:
        print(f"{r['id']:3} {r['kind']:8} hybrid={'ok  ' if r['hybrid_ok'] else 'MISS'} graph={'ok  ' if r['graph_ok'] else 'MISS'} -> {r['outcome']:11} {r['question']}")
        if r["kind"] == "graph":
            print(f"      hybrid top: {r['hybrid_top']}\n      graph  top: {[c for c, _ in r['graph_top']]}  hops: {[(h['code'], h['source'], h['target']) for h in r['graph_hops']]}")
    print("\n" + str(s))
    out = KB_DIR / (("RESULTS_HELDOUT" if heldout else "RESULTS") + ("_MINILM" if minilm else "") + ".md")
    out.write_text(to_markdown(rows, s, heldout))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
