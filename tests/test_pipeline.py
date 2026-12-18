"""Versions, rollback and fallback. Rollback is manual and deliberate; fallback is failure-driven. Abstain is neither."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from graph_rag import GraphUnavailable, PipelineRouter, RoutedRetriever, build_graph_retriever  # noqa: E402
from graph_rag.retriever import GraphRetriever  # noqa: E402
from hybrid_rag.evaluate import default_retriever  # noqa: E402
from hybrid_rag.service import answer_question  # noqa: E402

V1 = default_retriever()
ROUTER = PipelineRouter(V1, build_graph_retriever(hybrid=V1))
Q = "What does error P-40 mean?"


def ids(res):
    return [h.chunk.chunk_id for h in res.hits]


def test_v2_serves_normally_and_v1_pipeline_is_pure_v1():
    s = ROUTER.run(Q, "v2-graph")
    assert s.served_by == "v2-graph" and not s.fallback_used and not s.rolled_back and s.result.meta["pipeline"] == "v2-graph"
    assert ids(ROUTER.run(Q, "v1-hybrid").result) == ids(V1.retrieve(Q))


def test_rollback_serves_v1_on_purpose_and_the_retrieval_actually_changes():
    on = ROUTER.run("My Wi-Fi keeps dropping on the router", "v2-graph")
    off = ROUTER.run("My Wi-Fi keeps dropping on the router", "v2-graph", rolled_back=True)
    assert off.served_by == "v1-hybrid" and off.rolled_back and not off.fallback_used and off.reason == "rollback to v1"
    assert ids(off.result) == ids(V1.retrieve("My Wi-Fi keeps dropping on the router"))
    assert ids(on.result) != ids(off.result)                       # behaviour really differs, not just a label
    assert any(h.via for h in on.result.hits) and not any(h.via for h in off.result.hits)


def test_simulated_failure_falls_back_to_v1_and_says_why():
    s = ROUTER.run(Q, "v2-graph", simulate_failure=True)
    assert s.served_by == "v1-hybrid" and s.fallback_used and not s.rolled_back and "GraphUnavailable" in s.reason
    assert ids(s.result) == ids(V1.retrieve(Q))


def test_a_real_exception_inside_v2_also_falls_back(monkeypatch):
    def boom(self, query, simulate_failure=False): raise RuntimeError("index corrupt")
    monkeypatch.setattr(GraphRetriever, "retrieve", boom)
    s = ROUTER.run(Q, "v2-graph")
    assert s.fallback_used and "RuntimeError: index corrupt" in s.reason and not s.result.abstained


def test_an_abstain_is_an_answer_not_a_failure():
    s = ROUTER.run("recipe for sourdough bread with olives", "v2-graph")
    assert s.result.abstained and not s.fallback_used and s.served_by == "v2-graph"


def test_routed_retriever_plugs_into_the_service_and_records_what_served():
    rr = RoutedRetriever(ROUTER, "v2-graph", simulate_failure=True)
    svc = answer_question(Q, retriever=rr)
    assert rr.last.fallback_used and not svc.answer.escalated and svc.answer.citations
    rr2 = RoutedRetriever(ROUTER, "v2-graph")
    answer_question(Q, retriever=rr2)
    assert rr2.last.served_by == "v2-graph"


def test_with_config_applies_to_both_pipelines():
    from hybrid_rag.retriever import RetrieverConfig
    r = ROUTER.with_config(RetrieverConfig(top_k=1))
    assert len(r.run(Q, "v1-hybrid").result.hits) == 1 and len(r.run(Q, "v2-graph").result.hits) == 1
