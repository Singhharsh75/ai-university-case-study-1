"""The three user-selectable retrieval modes.

  standard  dense (semantic) search only, same index and filters as the hybrid retriever. Kept as a comparison point:
            it is weaker on exact codes and identifiers, which is why hybrid is the default.
  hybrid    v1: BM25 + dense, fused with RRF.
  graph     v2: hybrid plus bounded reference hops, then relation paths from the entity graph (`relations.py`).
"""

from __future__ import annotations

from dataclasses import dataclass

from hybrid_rag.retriever import Hit, HybridRetriever, RetrievalResult, _CODE

STANDARD, HYBRID, GRAPH = "standard", "hybrid", "graph"
MODE_PIPE = {STANDARD: "std", HYBRID: "v1", GRAPH: "v2"}     # session-state prefix / observability key per mode
PIPE_MODE = {v: k for k, v in MODE_PIPE.items()}


@dataclass(frozen=True)
class ModeInfo:
    key: str
    label: str
    icon: str
    blurb: str
    caveat: str


MODE_INFO = {
    STANDARD: ModeInfo(STANDARD, "Standard RAG", ":material/search:", "Semantic search over meaning. Fast and simple.",
                       "Can miss exact error codes and part numbers."),
    HYBRID: ModeInfo(HYBRID, "Hybrid RAG", ":material/join_inner:", "Keyword (BM25) plus semantic search, fused with RRF.",
                     "The default: handles exact terms and paraphrases."),
    GRAPH: ModeInfo(GRAPH, "GraphRAG", ":material/hub:", "Follows references and entity relationships across documents.",
                    "Best for multi-step and indirect questions."),
}
MODE_ORDER = (STANDARD, HYBRID, GRAPH)


class StandardRetriever:
    """Dense-only retrieval over the hybrid retriever's own dense index, so the embedder, chunks, access tier, version
    filter and source-type filter are exactly the ones the other modes use. Abstains when the best cosine is below
    `min_dense_score`. The unknown-code guard stays on: it is a safety rule, not a ranking feature."""

    def __init__(self, base: HybridRetriever):
        self.base = base

    @property
    def config(self):
        return self.base.config

    def with_config(self, config) -> "StandardRetriever":
        return StandardRetriever(self.base.with_config(config))

    def retrieve(self, query: str) -> RetrievalResult:
        b, cfg = self.base, self.base.config
        if not b.allowed:
            return RetrievalResult(query, abstained=True, reason="no documents in index")
        if cfg.require_known_codes:
            unknown = [c for c in _CODE.findall(query) if not b._code_known(c)]
            if unknown:
                return RetrievalResult(query, abstained=True,
                                       reason=f"the question mentions {', '.join(unknown)}, which is not in the documentation")
        dn = b.dense.search(query, b.allowed)[: cfg.candidate_pool]
        best = dn[0][1] if dn else 0.0
        if best < cfg.min_dense_score:
            return RetrievalResult(query, abstained=True, best_dense=best, reason=f"weak semantic match (dense={best:.2f})")
        hits = [Hit(b.chunks[i], sc, 0.0, sc) for i, sc in dn[: cfg.top_k]]
        return RetrievalResult(query, hits=hits, best_dense=best,
                               meta={"dense_top": [(b.chunks[i].chunk_id, round(sc, 4)) for i, sc in dn[:5]], "pipeline": "standard",
                                     "fusion": "none (dense only)", "candidates": len(dn), "pool": cfg.candidate_pool})
