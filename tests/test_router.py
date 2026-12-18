"""Model router: policy, second-stage escalation, per-route chains, service wiring and the labelled eval. No network: httpx.post is faked."""

import sys
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hybrid_rag.evaluate import default_retriever  # noqa: E402
from hybrid_rag.service import answer_question  # noqa: E402
from workspace.router import (COMPLEX, SIMPLE, SMALLTALK, RouteDecision, cheap_model, chain_for, classify, escalate_after_retrieval,  # noqa: E402
                              estimate_route_cost, strong_model)
from workspace.router_eval import evaluate_router, load_set  # noqa: E402


def test_greetings_use_no_model():
    d = classify("hello there")
    assert d.route == SMALLTALK and d.model == "" and chain_for(d) is None


@pytest.mark.parametrize("q", ["What does error E-1042 mean?", "How many LAN ports does the X1 router have?", "How do I print on both sides of the paper?",
                               "NX-200 maximum PoE power per port?"])
def test_single_fact_questions_go_to_the_cheap_model(q):
    d = classify(q)
    assert d.route == SIMPLE and d.model == cheap_model() and d.reasons


@pytest.mark.parametrize("q,why", [("What was the lockout fix in TKT-3052?", "reference"),
                                   ("My X1 router shows E-2001 and E-2015 at the same time, what is the root cause?", "codes"),
                                   ("Why does the T5 battery drain overnight, and how does battery care relate to it?", "multi-step")])
def test_multi_document_questions_go_to_the_strong_model(q, why):
    d = classify(q)
    assert d.route == COMPLEX and d.model == strong_model() and why in " ".join(d.reasons)


def test_a_product_model_name_is_not_counted_as_a_second_code():
    assert classify("What is the maximum PoE power per port on the NX-200?").route == SIMPLE      # NX-200 is a model, not an error id


def test_every_route_has_the_other_model_as_fallback():
    for q, first in (("What does error E-1042 mean?", cheap_model()), ("What was the lockout fix in TKT-3052?", strong_model())):
        ch = chain_for(classify(q))
        assert ch.primary.model == first and ch.fallback.model != first


def test_stage_two_upgrades_a_simple_route_when_retrieval_followed_a_link():
    class H:
        def __init__(self, via): self.via = via
    class R:
        abstained = False
        def __init__(self, hits): self.hits = hits
    simple = classify("NX-100 shows NXE-4102, what is the fix?")
    assert simple.route == SIMPLE
    up = escalate_after_retrieval(simple, R([H(["seed:original"]), H(["hop1 via KB-0207 from tkt-3001@1.0#0"])]))
    assert up.route == COMPLEX and up.model == strong_model() and up.suggest_graph
    assert escalate_after_retrieval(simple, R([H(["seed:original"])])).route == SIMPLE          # no link followed: unchanged
    R.abstained = True
    assert escalate_after_retrieval(simple, R([H(["hop1 via KB-1"])])).route == SIMPLE          # an abstain is never upgraded
    assert escalate_after_retrieval(classify("hi"), R([H(["hop1 via KB-1"])])).route == SMALLTALK   # and never touches small talk


def test_cost_estimate_is_cheaper_when_simple_questions_use_the_cheap_model():
    ds = [classify("What does error E-1042 mean?")] * 3 + [classify("What was the lockout fix in TKT-3052?")]
    c = estimate_route_cost(ds)
    assert 0 < c["routed_usd"] < c["always_strong_usd"] and c["saving_pct"] > 0
    assert estimate_route_cost([RouteDecision(COMPLEX, strong_model())])["saving_pct"] == 0.0


def _fake_post(models_seen, fail_model=None):
    def post(url, headers=None, json=None, timeout=None):
        models_seen.append(json["model"])
        if json["model"] == fail_model:
            raise httpx.ConnectError("down")
        class Resp:
            def raise_for_status(self): pass
            def json(self_inner): return {"choices": [{"message": {"content": "Hold the reset button for 15 seconds. [1]"}}], "usage": {"prompt_tokens": 900, "completion_tokens": 20}}
        return Resp()
    return post


def test_service_uses_the_routed_model_and_records_the_decision(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    seen: list[str] = []
    monkeypatch.setattr(httpx, "post", _fake_post(seen))
    svc = answer_question("How long do I hold the reset button on the X1 router?", retriever=default_retriever(), mode="LLM", use_router=True)
    assert seen == [cheap_model()] and svc.route.route == SIMPLE and svc.completion.model == cheap_model() and not svc.answer.escalated


def test_router_off_keeps_the_default_chain(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    seen: list[str] = []
    monkeypatch.setattr(httpx, "post", _fake_post(seen))
    svc = answer_question("How long do I hold the reset button on the X1 router?", retriever=default_retriever(), mode="LLM")
    assert seen == [strong_model()] and svc.route is None


def test_routed_model_failure_falls_back_to_the_other_model(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    seen: list[str] = []
    monkeypatch.setattr(httpx, "post", _fake_post(seen, fail_model=cheap_model()))
    svc = answer_question("How long do I hold the reset button on the X1 router?", retriever=default_retriever(), mode="LLM", use_router=True)
    assert seen == [cheap_model(), strong_model()] and svc.completion.used_fallback and not svc.answer.escalated


def test_router_is_ignored_in_extractive_mode():
    svc = answer_question("What does error E-1042 mean?", retriever=default_retriever(), mode="Extractive", use_router=True)
    assert svc.route is None and svc.completion is None


def test_labelled_router_set_is_balanced_and_the_router_meets_its_floor():
    items = load_set()
    assert len(items) >= 60 and {i["label"] for i in items} == {"smalltalk", "simple", "complex"}
    res = evaluate_router(items)
    assert res["accuracy"] >= 0.8 and res["over_route"] <= 2 and res["cost"]["saving_pct"] > 30
    assert res["matrix"]["smalltalk"]["smalltalk"] == sum(res["matrix"]["smalltalk"].values())      # greetings never reach retrieval
