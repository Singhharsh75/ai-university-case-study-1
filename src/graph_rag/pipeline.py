"""Pipeline versions, rollback and fallback.

  v1-hybrid   the baseline (hybrid_rag.HybridRetriever)
  v2-graph    GraphRAG with prompt enrichment

ROLLBACK is a manual switch: v2 is requested but v1 serves, on purpose (demonstrates v2 -> v1 live).
FALLBACK is failure-driven: v2 raised (really or simulated) so v1 serves. An abstain is an answer, not a failure,
and never triggers either.
"""

from __future__ import annotations

from dataclasses import dataclass

from hybrid_rag.retriever import HybridRetriever, RetrievalResult, RetrieverConfig

from .retriever import GraphConfig, GraphRetriever, GraphUnavailable

__all__ = ["GraphUnavailable", "Served", "PipelineRouter", "RoutedRetriever"]


@dataclass
class Served:
    result: RetrievalResult
    requested: str
    served_by: str
    fallback_used: bool = False
    rolled_back: bool = False
    reason: str = ""


class PipelineRouter:
    def __init__(self, v1: HybridRetriever, v2: GraphRetriever):
        self.v1, self.v2 = v1, v2

    def with_config(self, config: RetrieverConfig | None = None, graph_config: GraphConfig | None = None) -> "PipelineRouter":
        return PipelineRouter(self.v1.with_config(config) if config else self.v1, self.v2.with_config(config, graph_config))

    def run(self, query: str, pipeline: str = "v2-graph", rolled_back: bool = False, simulate_failure: bool = False) -> Served:
        if pipeline == "v1-hybrid":
            return Served(self._tag(self.v1.retrieve(query), "v1-hybrid"), pipeline, "v1-hybrid")
        if rolled_back:
            return Served(self._tag(self.v1.retrieve(query), "v1-hybrid"), pipeline, "v1-hybrid", rolled_back=True, reason="rollback to v1")
        try:
            return Served(self.v2.retrieve(query, simulate_failure=simulate_failure), pipeline, "v2-graph")
        except Exception as e:                                    # any v2 failure degrades to v1 and says so
            res = self._tag(self.v1.retrieve(query), "v1-hybrid")
            return Served(res, pipeline, "v1-hybrid", fallback_used=True, reason=f"fallback: {type(e).__name__}: {e}")

    @staticmethod
    def _tag(res: RetrievalResult, pipeline: str) -> RetrievalResult:
        res.meta = {**res.meta, "pipeline": pipeline}
        return res


class RoutedRetriever:
    """Adapter so `answer_question(retriever=...)` can use the router. Records the last Served for the UI and logs."""

    def __init__(self, router: PipelineRouter, pipeline: str = "v2-graph", rolled_back: bool = False, simulate_failure: bool = False):
        self.router, self.pipeline, self.rolled_back, self.simulate_failure = router, pipeline, rolled_back, simulate_failure
        self.last: Served | None = None

    def retrieve(self, query: str) -> RetrievalResult:
        self.last = self.router.run(query, self.pipeline, self.rolled_back, self.simulate_failure)
        return self.last.result
