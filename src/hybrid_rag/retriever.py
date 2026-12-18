"""Hybrid retriever: BM25 + dense, fused with Reciprocal Rank Fusion, with version filtering
and an abstain ("I don't know") cutoff.

Pipeline per query:
  1. Restrict candidates to the latest version of each document family (metadata filter).
  2. Get BM25 ranking and dense ranking over the candidates.
  3. Fuse with RRF: score(c) = sum_over_rankers 1 / (rrf_k + rank(c)).
  4. Abstain if the dense similarity is below `min_dense_score` AND the BM25 side lacks real
     lexical support (a match, covering >= `min_term_coverage` of the query terms). Both
     must be weak: BM25 misses paraphrases and dense misses exact codes.
  5. Return the top_k fused chunks with their provenance so answers can cite them.
"""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field

from .corpus import Chunk, Document, chunk_document, parse_version
from .index import BM25Index, DenseIndex, Embedder, HashingEmbedder


_CODE = re.compile(r"\b[A-Za-z]{1,3}-\d{1,4}\b")


@dataclass(frozen=True)
class RetrieverConfig:
    top_k: int = 4
    rrf_k: int = 60
    # Cosine bar a query must clear to be answered WITHOUT any lexical (BM25) match.
    # 0.6 chosen from the 10-item golden set with the offline HashingEmbedder: out-of-scope
    # queries scored up to 0.486 by accident. Tuned on 10 items; re-tune with a real embedder.
    min_dense_score: float = 0.6
    # BM25 gate: any lexical match counts. Absolute BM25 values depend on corpus size and
    # idf, so a fixed magnitude (e.g. 2.0) silently rejects exact codes in small corpora.
    min_bm25_score: float = 0.0
    # Lexical support must also cover enough of the query. On a 335-chunk vault a single shared word
    # ("share" in "share price of the company") produced a confident answer to an out-of-scope
    # question, so a keyword hit counts only if >= this fraction of query terms appear in one chunk.
    # 0.4 from a 45-query probe: 0/30 in-scope refused, 1/15 out-of-scope answered. Golden g04 sits
    # exactly at 0.4, so this is thin; a real semantic embedder should replace the reliance on it.
    min_term_coverage: float = 0.4
    latest_only: bool = True        # version-metadata filter (meeting follow-up)
    candidate_pool: int = 20        # per-ranker depth before fusion
    # Access tiers the caller may see. Customer-facing default is public only; "internal" docs
    # (agent runbooks, tickets with customer details) are excluded before ranking, not after.
    allowed_access: tuple[str, ...] = ("public",)
    # A question naming an error code / part number that appears nowhere in the (visible) documentation must not
    # be answered with some other code's text. Found by the red-team agent (LLM09-03).
    require_known_codes: bool = True
    # Fusion weights. 1.0 / 1.0 is plain RRF (the tuned default); raising one side makes it count for more in the fused ranking.
    w_dense: float = 1.0
    w_bm25: float = 1.0
    # When the question contains an exact error code / part number, the keyword ranker counts this many times more in fusion.
    # An identifier is a lexical question; a non-semantic or weak embedder otherwise reorders the one chunk that defines it.
    # 1.0 = off (the default). Swept on the 100-item golden set: 1.5 / 2.0 / 3.0 raised error-code answers ranked first from 19 to 21 / 20 / 22 of 25
    # but cost one passing item (g03, whose label expects the ticket), so it stays off until the labels or the embedder justify it.
    code_bm25_boost: float = 1.0
    # Metadata filter on the source type (manual / wiki / ticket). Empty means all types.
    source_types: tuple[str, ...] = ()


@dataclass
class Hit:
    chunk: Chunk
    fused_score: float
    bm25_score: float
    dense_score: float
    via: list[str] = field(default_factory=list)   # why this chunk was included (graph pipeline)


@dataclass
class RetrievalResult:
    query: str
    hits: list[Hit] = field(default_factory=list)
    abstained: bool = False
    reason: str = ""
    # Confidence signals behind the decision, kept for observability.
    best_bm25: float = 0.0
    best_dense: float = 0.0
    coverage: float = 0.0
    meta: dict = field(default_factory=dict)       # pipeline details for observability (enrichment, linked entities, subgraph)


class HybridRetriever:
    def __init__(self, documents: list[Document], embedder: Embedder | None = None,
                 config: RetrieverConfig | None = None):
        self.config = config or RetrieverConfig()
        self.documents = documents
        self.chunks: list[Chunk] = [c for d in documents for c in chunk_document(d)]
        self.allowed = self._allowed_ids()
        self.bm25 = BM25Index(self.chunks)
        self.dense = DenseIndex(self.chunks, embedder or HashingEmbedder())
        self.quarantined = [c for c in self.chunks if c.quarantined]

    def with_config(self, config: RetrieverConfig) -> "HybridRetriever":
        """Cheap copy that shares the built indexes but uses different query-time settings."""
        clone = copy.copy(self)
        clone.config = config
        clone.allowed = clone._allowed_ids()
        return clone

    def _allowed_ids(self) -> set[int]:
        """Chunk ids the caller may see: right access tier, and (optionally) newest version only."""
        newest: dict[str, tuple[int, ...]] = {}
        for c in self.chunks:
            if c.doc_family not in newest or c.version > newest[c.doc_family]:
                newest[c.doc_family] = c.version
        allowed = {i for i, c in enumerate(self.chunks) if c.access in self.config.allowed_access and not c.quarantined
                   and (not self.config.source_types or c.source_type in self.config.source_types)}
        if self.config.latest_only:
            allowed = {i for i in allowed if self.chunks[i].version == newest[self.chunks[i].doc_family]}
        return allowed

    def _code_known(self, code: str) -> bool:
        return any(i in self.allowed for i, _ in self.bm25.postings.get(code.lower(), []))

    def retrieve(self, query: str) -> RetrievalResult:
        cfg = self.config
        allowed = self.allowed
        if allowed is not None and not allowed:
            return RetrievalResult(query, abstained=True, reason="no documents in index")
        if cfg.require_known_codes:
            unknown = [c for c in _CODE.findall(query) if not self._code_known(c)]
            if unknown:
                return RetrievalResult(query, abstained=True, reason=f"the question mentions {', '.join(unknown)}, which is not in the documentation")

        bm = self.bm25.search(query, allowed)[: cfg.candidate_pool]
        dn = self.dense.search(query, allowed)[: cfg.candidate_pool]
        bm_scores = dict(bm)
        dn_scores = dict(dn)

        fused: dict[int, float] = {}
        w_bm25 = cfg.w_bm25 * (cfg.code_bm25_boost if _CODE.search(query) else 1.0)
        for weight, ranking in ((w_bm25, bm), (cfg.w_dense, dn)):
            for rank, (idx, _) in enumerate(ranking, start=1):
                fused[idx] = fused.get(idx, 0.0) + weight / (cfg.rrf_k + rank)

        best_bm = bm[0][1] if bm else 0.0
        best_dn = dn[0][1] if dn else 0.0
        best_cov = max((self.bm25.coverage(query, i) for i, _ in bm[:10]), default=0.0)
        lexical_ok = best_bm > cfg.min_bm25_score and best_cov >= cfg.min_term_coverage
        if not lexical_ok and best_dn < cfg.min_dense_score:
            return RetrievalResult(query, abstained=True, best_bm25=best_bm, best_dense=best_dn, coverage=best_cov,
                                   reason=f"weak match (bm25={best_bm:.2f}, coverage={best_cov:.2f}, dense={best_dn:.2f})")

        ranked = sorted(fused.items(), key=lambda x: -x[1])[: cfg.top_k]
        hits = [Hit(self.chunks[i], score, bm_scores.get(i, 0.0), dn_scores.get(i, 0.0))
                for i, score in ranked]
        # What each ranker returned before fusion, kept so the UI can show how the final list was reached.
        trace = {"dense_top": [(self.chunks[i].chunk_id, round(sc, 4)) for i, sc in dn[:5]],
                 "bm25_top": [(self.chunks[i].chunk_id, round(sc, 3)) for i, sc in bm[:5]],
                 "fusion": f"RRF (k={cfg.rrf_k}, weight dense={cfg.w_dense:g}, keyword={w_bm25:g}{' (code boost)' if w_bm25 != cfg.w_bm25 else ''})",
                 "candidates": len(fused), "pool": cfg.candidate_pool}
        return RetrievalResult(query, hits=hits, best_bm25=best_bm, best_dense=best_dn, coverage=best_cov, meta=trace)
