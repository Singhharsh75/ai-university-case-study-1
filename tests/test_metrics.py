"""Unit tests for answer-quality metrics, session summary, cost capture and golden-set extras. No network."""

import sys
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hybrid_rag.data import load_golden  # noqa: E402
from hybrid_rag.evaluate import default_retriever, evaluate, evaluate_generation  # noqa: E402
from hybrid_rag.llm import (  # noqa: E402
    AnthropicProvider, FallbackChain, LLMError, OpenRouterProvider, estimate_cost,
)
from hybrid_rag.metrics import assess_answer, summarize  # noqa: E402

R = default_retriever()
RESET = R.retrieve("How long do I hold the reset button on the X1 router?")
ERR = R.retrieve("What does error E-1042 mean?")


# ---- groundedness / faithfulness proxies ----
def test_supported_answer_is_faithful_with_full_groundedness():
    q = assess_answer("Hold the reset button for 15 seconds. [1]", RESET.hits)
    assert q.groundedness == 1.0 and q.citation_accuracy == 1.0 and q.faithful
    assert q.unsupported_numbers == [] and q.verdict == "faithful"


def test_invented_number_is_flagged_as_possible_hallucination():
    q = assess_answer("Hold the reset button for 99 seconds. [1]", RESET.hits)
    assert "99" in q.unsupported_numbers and not q.faithful and q.verdict == "possible hallucination"


def test_invented_error_code_is_flagged():
    q = assess_answer("Error E-9999 means the firmware image is corrupt. [1]", ERR.hits)
    assert "E-9999" in q.unsupported_codes and not q.faithful


def test_off_topic_sentence_lowers_groundedness():
    q = assess_answer("Hold the reset button for 15 seconds. [1] The weather in Paris is lovely in spring and tourists enjoy museums.", RESET.hits)
    assert q.groundedness < 1.0 and q.n_sentences == 2


def test_citation_pointing_at_the_wrong_chunk_hurts_citation_accuracy():
    wrong = next(i for i, h in enumerate(RESET.hits, start=1) if "hold the reset button" not in h.chunk.text.lower())
    q = assess_answer(f"Hold the reset button for 15 seconds. [{wrong}]", RESET.hits)
    assert q.citation_accuracy == 0.0


def test_citation_after_the_full_stop_stays_attached_to_its_sentence():
    """Regression: '... seconds. [1]' used to split the [1] off, leaving citation accuracy as n/a."""
    q = assess_answer("Hold the reset button for 15 seconds. [1] Then wait for the green light. [1]", RESET.hits)
    assert q.n_sentences == 2 and q.citation_accuracy == 1.0


def test_known_limit_paraphrased_contradiction_is_not_caught():
    """Documented weakness: this is a proxy, not a truth check. A word-number contradiction passes."""
    q = assess_answer("Hold the reset button for ten seconds. [1]", RESET.hits)
    assert q.unsupported_numbers == []   # 'ten' is not a digit, so nothing is flagged


def test_empty_answer_has_zero_groundedness():
    assert assess_answer("", RESET.hits).groundedness == 0.0


# ---- session summary ----
def rec(**kw):
    base = dict(question="q", mode="LLM", abstained=False, escalated=False, retrieval_ms=10.0, total_ms=100.0,
                model="anthropic/claude-sonnet-5.5", used_fallback=False, tokens_in=1000, tokens_out=50,
                cost_usd=0.0025, best_bm25=5.0, best_dense=0.4, coverage=0.8, groundedness=1.0,
                citation_accuracy=1.0, faithful=True, unsupported=[])
    base.update(kw)
    return base


def test_summarize_empty_log_returns_none_not_zero_division():
    s = summarize([])
    assert s["queries"] == 0 and s["deflection_rate"] is None and s["hallucination_rate"] is None


def test_summarize_rates_and_cost():
    log = [rec(), rec(faithful=False, groundedness=0.5, used_fallback=True, total_ms=300.0),
           rec(escalated=True, abstained=True, model="", faithful=None, groundedness=None, citation_accuracy=None,
               tokens_in=0, tokens_out=0, cost_usd=0.0)]
    s = summarize(log)
    assert s["queries"] == 3 and s["deflection_rate"] == pytest.approx(2 / 3, abs=1e-3)
    assert s["hallucination_rate"] == 0.5 and s["faithful_rate"] == 0.5
    assert s["fallback_rate"] == 0.5          # 1 of the 2 LLM answers
    assert s["cost_usd"] == pytest.approx(0.005) and s["cost_per_answer_usd"] == pytest.approx(0.0025)
    assert s["tokens_in"] == 2000 and s["latency_p95_ms"] > s["latency_p50_ms"]


def test_extractive_answers_do_not_bias_quality_rates():
    log = [rec(mode="Extractive", model="", faithful=None, groundedness=None, citation_accuracy=None,
               tokens_in=0, tokens_out=0, cost_usd=0.0)]
    s = summarize(log)
    assert s["faithful_rate"] is None and s["fallback_rate"] is None and s["cost_per_answer_usd"] is None


# ---- token and cost capture ----
def test_estimate_cost_uses_list_prices_and_unknown_model_is_zero():
    assert estimate_cost("anthropic/claude-sonnet-5.5", 1_000_000, 1_000_000) == pytest.approx(12.0)
    assert estimate_cost("anthropic/claude-haiku-5.5", 1000, 100) == pytest.approx(0.00015)
    assert estimate_cost("some/unknown-model", 1000, 100) == 0.0


def _resp(url, body):
    return httpx.Response(200, request=httpx.Request("POST", url), json=body)


def test_openrouter_and_anthropic_usage_are_captured(monkeypatch):
    monkeypatch.setattr(httpx, "post", lambda url, **k: _resp(url, {
        "choices": [{"message": {"content": "x [1]"}}], "usage": {"prompt_tokens": 120, "completion_tokens": 30}}))
    p = OpenRouterProvider(api_key="k")
    p.complete("s", "u", 10, 0.0)
    assert p.last_usage == (120, 30)
    monkeypatch.setattr(httpx, "post", lambda url, **k: _resp(url, {
        "content": [{"type": "text", "text": "x"}], "usage": {"input_tokens": 77, "output_tokens": 9}}))
    a = AnthropicProvider(api_key="k")
    a.complete("s", "u", 10, 0.0)
    assert a.last_usage == (77, 9)


def test_chain_records_usage_and_cost_on_the_attempt(monkeypatch):
    monkeypatch.setattr(httpx, "post", lambda url, **k: _resp(url, {
        "choices": [{"message": {"content": "x [1]"}}], "usage": {"prompt_tokens": 1000, "completion_tokens": 100}}))
    comp = FallbackChain(OpenRouterProvider(model="anthropic/claude-sonnet-5.5", api_key="k"), None).complete("s", "u")
    assert comp.tokens_in == 1000 and comp.tokens_out == 100
    assert comp.cost_usd == pytest.approx(0.003)   # 1000*2/1e6 + 100*10/1e6


def test_failed_attempt_costs_nothing():
    class Down:
        name, model = "d", "anthropic/claude-sonnet-5.5"
        def complete(self, *a): raise LLMError("down")
    class Up:
        name, model = "u", "anthropic/claude-haiku-5.5"
        last_usage = (500, 50)
        def complete(self, *a): return "ok [1]"
    comp = FallbackChain(Down(), Up()).complete("s", "u")
    assert [a.cost_usd for a in comp.attempts][0] == 0.0 and comp.cost_usd == pytest.approx(0.000075)


# ---- retrieval confidence on results ----
def test_result_exposes_confidence_signals_for_answers_and_abstentions():
    assert RESET.best_bm25 > 0 and RESET.coverage >= 0.4
    out = R.retrieve("recipe for sourdough bread with olives")
    assert out.abstained and out.coverage < 0.4 and out.best_dense < 0.6


# ---- golden-set extras ----
def test_golden_decision_precision_recall_and_false_rates():
    m, _ = evaluate(R, load_golden())
    # 100-item set: the documented failures keep these below 1.0 / above 0.0, and they must stay explainable by known_failure flags.
    flagged_wrong_answers = sum(1 for g in load_golden() if g.get("known_failure") and g["should_abstain"])
    n_out = sum(g["should_abstain"] for g in load_golden())
    assert m["false_answer_rate"] == pytest.approx(flagged_wrong_answers / n_out, abs=1e-3)
    assert 0.9 < m["answer_precision"] <= 1.0 and 0.9 < m["answer_recall"] <= 1.0 and m["false_abstain_rate"] < 0.1


def test_false_rates_move_when_the_abstain_gate_is_loosened_or_tightened():
    import dataclasses
    tight = R.with_config(dataclasses.replace(R.config, min_dense_score=0.99, min_term_coverage=0.99))
    m, _ = evaluate(tight, load_golden())
    assert m["false_abstain_rate"] > 0 and m["answer_recall"] < 1.0
    loose = R.with_config(dataclasses.replace(R.config, min_dense_score=0.0))
    m2, _ = evaluate(loose, load_golden())
    assert m2["false_answer_rate"] > 0 and m2["answer_precision"] < 1.0


def test_evaluate_generation_scores_answers_with_a_fake_model():
    class Echo:
        name, model, last_usage = "echo", "anthropic/claude-haiku-5.5", (400, 40)
        def complete(self, system, user, max_tokens, temperature):
            import re as _re
            first = _re.search(r'<source-\w+ id="1"[^>]*>\n(.*?)\n</source-', user, _re.S).group(1)   # text of source [1]
            first = first.replace("&gt;", ">").replace("&lt;", "<").replace("&amp;", "&")
            return f"{first} [1]"
    m, rows = evaluate_generation(R, load_golden(), FallbackChain(Echo(), None))
    assert m["n_items"] == 100 and m["decision_accuracy"] > 0.9
    assert m["groundedness_avg"] == 1.0 and m["hallucination_rate"] == 0.0
    answered = [r for r in rows if r["model"]]
    assert len(answered) > 80 and m["cost_usd"] == pytest.approx(len(answered) * (400 * 0.10 + 40 * 0.50) / 1e6)
    flagged = {g["id"] for g in load_golden() if g.get("known_failure")}
    assert all(r["tokens_in"] == 0 for r in rows if r["should_abstain"] and r["id"] not in flagged)   # out-of-scope never reaches the LLM, except the documented false answers


def test_numbered_list_markers_are_not_counted_as_invented_numbers():
    from hybrid_rag.metrics import assess_answer
    res = R.retrieve("How do I update the firmware?")
    q = assess_answer("1. Download the latest firmware image from the support portal. [1]\n2. Do not power off the device during the update. [1]", res.hits)
    assert q.unsupported_numbers == []
    assert assess_answer("Hold the button for 99 seconds. [1]", res.hits).unsupported_numbers == ["99"]     # a real invented number still counts
