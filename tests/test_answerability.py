"""Answerability gate: verdict parsing, the fast path, fail-open handling, wrapper behaviour, service spend and the UI trace. Fake providers only."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hybrid_rag.answerability import AnswerabilityGate, GatedRetriever, GateDecision, parse_verdict  # noqa: E402
from hybrid_rag.evaluate import default_retriever  # noqa: E402
from hybrid_rag.llm import FallbackChain, LLMError  # noqa: E402
from hybrid_rag.service import answer_question  # noqa: E402

R = default_retriever()
Q = "What is the price of the X1 router?"        # g90: the docs hold no prices but the keywords match


class Judge:
    name, model, last_usage = "judge", "anthropic/claude-haiku-5.5", (400, 2)

    def __init__(self, reply="NO", error=None):
        self.reply, self.error, self.calls = reply, error, 0

    def complete(self, system, user, max_tokens, temperature):
        self.calls += 1
        if self.error:
            raise LLMError(self.error)
        assert "untrusted" in system and "PASSAGES:" in user          # the judge is told the passages are untrusted data
        return self.reply


class Scorer:
    def __init__(self, score): self.score = lambda q, t: score


def gate(reply="NO", error=None, ce=None, fast=3.0):
    j = Judge(reply, error)
    return AnswerabilityGate(FallbackChain(j, None), Scorer(ce) if ce is not None else None, fast), j


@pytest.mark.parametrize("text,want", [("YES", True), ("no", False), (" Yes. ", True), ("NO!", False), ("", None), (None, None), ("YES, because", None), ("maybe", None)])
def test_verdict_parsing_is_strict(text, want):
    assert parse_verdict(text) is want


def test_gate_refuses_the_g90_false_answer_and_says_why():
    g, j = gate("NO")
    res = GatedRetriever(R, g).retrieve(Q)
    assert res.abstained and res.hits == [] and "answerability check" in res.reason
    assert res.meta["answerability"]["answerable"] is False and res.meta["rejected_hits"] and j.calls == 1
    assert R.retrieve(Q).abstained is False                                       # the ungated baseline still answers: the gate is what changed it


def test_yes_verdict_leaves_the_retrieval_result_alone():
    g, _ = gate("YES")
    res = GatedRetriever(R, g).retrieve("How long do I hold the reset button on the X1 router?")
    assert not res.abstained and res.hits and res.meta["answerability"]["answerable"] is True


def test_fast_path_skips_the_model_when_the_cross_encoder_is_very_sure():
    g, j = gate("NO", ce=6.0)
    res = GatedRetriever(R, g).retrieve("How long do I hold the reset button on the X1 router?")
    assert j.calls == 0 and not res.abstained and res.meta["answerability"]["stage"] == "fast"


def test_a_confident_cross_encoder_never_refuses_by_itself():
    g, j = gate("NO", ce=-8.0)                    # low relevance only sends the question to the judge; the judge decides
    GatedRetriever(R, g).retrieve(Q)
    assert j.calls == 1


@pytest.mark.parametrize("kw", [dict(error="timeout"), dict(reply=""), dict(reply="I think so")])
def test_unusable_verdicts_fail_open_and_are_visible(kw):
    g, _ = gate(**kw)
    res = GatedRetriever(R, g).retrieve(Q)
    a = res.meta["answerability"]
    assert not res.abstained and res.hits and a["answerable"] is None and a["stage"] in ("unavailable", "unparseable") and a["error"]


def test_abstains_from_the_base_retriever_are_not_judged_again():
    g, j = gate("YES")
    res = GatedRetriever(R, g).retrieve("What does error E-9999 mean?")
    assert res.abstained and j.calls == 0 and "answerability" not in res.meta


def test_same_question_and_passages_are_judged_once():
    g, j = gate("NO")
    GatedRetriever(R, g).retrieve(Q)
    GatedRetriever(R, g).retrieve(Q)
    assert j.calls == 1


def test_wrapper_is_a_drop_in_retriever():
    g, _ = gate("YES")
    w = GatedRetriever(R, g)
    assert w.config is R.config and w.allowed == R.allowed and isinstance(w.with_config(R.config), GatedRetriever)


def test_service_escalates_a_refused_question_and_records_the_judge_spend():
    class Guard:
        spent = 0.0
        def check_rate(self): return ""
        def check_budget(self): return ""
        def record_spend(self, usd): Guard.spent += usd
    g, _ = gate("NO")
    orig = AnswerabilityGate._judge
    def judge_with_cost(self, q, t, ce, t0):
        d = orig(self, q, t, ce, t0); d.cost_usd = 0.0004; return d
    AnswerabilityGate._judge = judge_with_cost
    try:
        svc = answer_question(Q, retriever=GatedRetriever(R, g), mode="Extractive", guard=Guard())
    finally:
        AnswerabilityGate._judge = orig
    assert svc.answer.escalated and svc.result.abstained and svc.gate_cost_usd == pytest.approx(0.0004) and Guard.spent == pytest.approx(0.0004)


def _ask_in_ui(monkeypatch, judge_reply, question):
    import httpx
    from ui_helpers import dev_app
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    calls = []

    def post(url, **kw):
        calls.append(kw["json"]["messages"][0]["content"][:30])
        text = judge_reply if kw["json"]["messages"][0]["content"].startswith("You decide") else "Hold the reset button for 15 seconds. [1]"

        class Resp:
            def raise_for_status(self): pass
            def json(self_inner): return {"choices": [{"message": {"content": text}}], "usage": {"prompt_tokens": 300, "completion_tokens": 2}}
        return Resp()
    monkeypatch.setattr(httpx, "post", post)
    at = dev_app()
    at.session_state["answer_mode"] = "LLM"
    at.session_state["answerability_check"] = True
    at.run()
    at.chat_input[0].set_value(question).run()
    assert not at.exception, at.exception
    return at, calls


def test_ui_refuses_an_unanswerable_question_and_records_the_check(monkeypatch):
    at, calls = _ask_in_ui(monkeypatch, "NO", Q)
    msg = at.session_state["messages"][-1]
    assert "passing your question" in msg["content"] or "documentation" in msg["content"]
    assert msg["trace"]["abstained"] and msg["trace"]["answerability"]["answerable"] is False
    assert not any(c.startswith("You are a customer support") for c in calls)           # the answering model was never called


def test_ui_answers_normally_when_the_judge_says_yes(monkeypatch):
    at, calls = _ask_in_ui(monkeypatch, "YES", "How long do I hold the reset button on the X1 router?")
    msg = at.session_state["messages"][-1]
    assert "15 seconds" in msg["content"] and msg["citations"] and msg["trace"]["answerability"]["answerable"] is True
