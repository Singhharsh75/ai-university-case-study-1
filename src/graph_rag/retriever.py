"""GraphRAG retriever (v2): hybrid seeds from the original AND the enriched query, re-ranked with graph signals.

Pipeline per query
  1. Abstain gate = the hybrid gate on the ORIGINAL query. v2 abstains exactly when v1 does, so enrichment can never
     make an out-of-scope question look in-scope and false-answer behaviour cannot regress.
  2. Link entities (products, codes) from the original query only.
  3. Enrich the query (rule-based, or an LLM hypothesis) and run hybrid retrieval on both texts; fuse the two rankings
     with RRF. The seed pool is a superset of v1's.
  4. Graph signals: +w_code if a chunk mentions a code in the question, +w_prod if it belongs to the linked product
     (a boost for chunks already in the pool, never a source of new ones). At most `max_injected` chunks that hybrid
     search did NOT return are pulled in through a code edge.
  5. The top (top_k - max_injected) v1 results are always kept, so the graph can add or reorder but never evict strong
     hybrid evidence; at most `max_per_doc` chunks per document among the fill-ins.
  6. Every candidate is intersected with `hybrid.allowed` (access tier, newest version, quarantine) in ONE place.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

from hybrid_rag.data import load_documents
from hybrid_rag.retriever import Hit, HybridRetriever, RetrievalResult, RetrieverConfig

from .enrich import Enrichment, enrich_llm, enrich_rule
from .graph import KnowledgeGraph, Linked


class GraphUnavailable(Exception):
    pass


@dataclass(frozen=True)
class GraphConfig:
    # Untuned placeholders (about a quarter of the normalised seed score). Tune on the golden set; never on one item.
    w_code: float = 0.25
    w_prod: float = 0.15
    max_injected: int = 1
    max_per_doc: int = 2
    seed_pool: int = 20
    enrich_mode: str = "rule"            # "rule" (free) | "llm" (cheap model, costs tokens)


class GraphRetriever:
    pipeline_id = "v2-graph"

    def __init__(self, hybrid: HybridRetriever, graph: KnowledgeGraph, config: GraphConfig | None = None, enrich_provider=None):
        self.hybrid, self.graph, self.gconfig = hybrid, graph, config or GraphConfig()
        self.enrich_provider = enrich_provider
        self._index = {c.chunk_id: i for i, c in enumerate(hybrid.chunks)}

    # the evaluate()/service code only needs .retrieve, but these keep the retriever interchangeable with v1
    @property
    def config(self) -> RetrieverConfig:
        return self.hybrid.config

    @property
    def allowed(self):
        return self.hybrid.allowed

    @property
    def chunks(self):
        return self.hybrid.chunks

    def with_config(self, config: RetrieverConfig | None = None, graph_config: GraphConfig | None = None) -> "GraphRetriever":
        return GraphRetriever(self.hybrid.with_config(config) if config else self.hybrid, self.graph,
                              graph_config or self.gconfig, self.enrich_provider)

    # ------------------------------------------------------------------------------------------------------
    def retrieve(self, query: str, simulate_failure: bool = False) -> RetrievalResult:
        if simulate_failure:
            raise GraphUnavailable("simulated graph outage")
        gc, hyb = self.gconfig, self.hybrid
        base = hyb.retrieve(query)                                        # v1 answer and abstain gate
        if base.abstained:
            base.meta = {"pipeline": self.pipeline_id, "note": "abstained at the shared hybrid gate"}
            return base

        linked = self.graph.link(query)
        enr: Enrichment = enrich_llm(query, linked, self.enrich_provider) if gc.enrich_mode == "llm" else enrich_rule(query, linked)

        pool = hyb.with_config(dataclasses.replace(hyb.config, top_k=gc.seed_pool))
        rankings = [pool.retrieve(query)]
        if enr.text != query:
            r2 = pool.retrieve(enr.text)
            if not r2.abstained:
                rankings.append(r2)
        fused: dict[int, float] = {}
        scores: dict[int, tuple[float, float]] = {}
        orig_ids = set()
        for k, res in enumerate(rankings):
            for rank, h in enumerate(res.hits, start=1):
                i = self._index[h.chunk.chunk_id]
                fused[i] = fused.get(i, 0.0) + 1.0 / (hyb.config.rrf_k + rank)
                scores.setdefault(i, (h.bm25_score, h.dense_score))
                if k == 0:
                    orig_ids.add(i)
        top = max(fused.values()) if fused else 1.0
        seed_norm = {i: v / top for i, v in fused.items()}

        # at most `max_injected` chunks that search did not return, reached through a code edge
        injected: dict[int, str] = {}
        if gc.max_injected > 0 and linked.codes:
            reachable = {i for code in linked.codes for i in self.graph.code_chunks[code]} & hyb.allowed - set(fused)
            if reachable:
                ranked = hyb.bm25.search(query, reachable)
                order = [i for i, _ in ranked] or sorted(reachable)
                for i in order[: gc.max_injected]:
                    injected[i] = next(c for c in linked.codes if c in self.graph.chunk_codes[i])
                    seed_norm[i] = 0.0

        def score(i: int) -> float:
            return (seed_norm.get(i, 0.0)
                    + gc.w_code * bool(self.graph.chunk_codes[i] & set(linked.codes))
                    + gc.w_prod * bool(self.graph.chunk_product[i] and self.graph.chunk_product[i] in linked.products))

        top_k = hyb.config.top_k
        keep = [self._index[h.chunk.chunk_id] for h in base.hits[: max(0, top_k - gc.max_injected)]]
        per_doc: dict[str, int] = {}
        for i in keep:
            per_doc[self.graph.chunk_doc[i]] = per_doc.get(self.graph.chunk_doc[i], 0) + 1
        chosen = list(keep)
        for i in sorted((i for i in seed_norm if i not in keep and i in hyb.allowed), key=lambda i: (-score(i), -seed_norm[i], i)):
            if len(chosen) >= top_k:
                break
            d = self.graph.chunk_doc[i]
            if per_doc.get(d, 0) >= gc.max_per_doc:
                continue
            chosen.append(i)
            per_doc[d] = per_doc.get(d, 0) + 1
        chosen.sort(key=lambda i: (-score(i), -seed_norm.get(i, 0.0), i))

        hits: list[Hit] = []
        for i in chosen:
            via = []
            if i in injected:
                via.append(f"injected via code {injected[i]}")
            else:
                via.append("seed:original" if i in orig_ids else "seed:enriched")
            shared = sorted(self.graph.chunk_codes[i] & set(linked.codes))
            via += [f"mentions {c}" for c in shared]
            if self.graph.chunk_product[i] and self.graph.chunk_product[i] in linked.products:
                via.append(f"product {self.graph.chunk_product[i]}")
            bm, dn = scores[i] if i in scores else (
                next((s for j, s in hyb.bm25.search(query, {i}) if j == i), 0.0),
                next((s for j, s in hyb.dense.search(query, {i}) if j == i), 0.0))
            hits.append(Hit(hyb.chunks[i], score(i), bm, dn, via))

        meta = {"pipeline": self.pipeline_id, "enrichment": dataclasses.asdict(enr),
                "linked_products": linked.products, "linked_codes": linked.codes,
                "injected": [hyb.chunks[i].chunk_id for i in injected],
                "dot": self.graph.to_dot(query, linked, [(i, h.via) for i, h in zip(chosen, hits)])}
        return RetrievalResult(query, hits=hits, best_bm25=base.best_bm25, best_dense=base.best_dense, coverage=base.coverage, meta=meta)


def build_graph_retriever(hybrid: HybridRetriever | None = None, docs=None, config: GraphConfig | None = None) -> GraphRetriever:
    docs = docs or load_documents()
    hybrid = hybrid or HybridRetriever(docs)
    doc_product = {d.doc_id: ("" if d.metadata.get("product", "all") == "all" else d.metadata["product"]) for d in docs}
    return GraphRetriever(hybrid, KnowledgeGraph(hybrid.chunks, doc_product), config)
