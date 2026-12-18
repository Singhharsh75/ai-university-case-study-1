"""LLM layer tests. All providers are fakes: no network calls, no spend."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hybrid_rag.evaluate import default_retriever  # noqa: E402
from hybrid_rag.llm import (  # noqa: E402
    SYSTEM_PROMPT, AnthropicProvider, FallbackChain, LLMError, OpenRouterProvider,
    build_prompt, generate_answer, validate_citations,
)


class Fake:
    def __init__(self, name, reply=None, error=None):
        self.name, self.model, self.reply, self.error, self.calls = name, f"{name}-model", reply, error, 0

    def complete(self, system, user, max_tokens, temperature):
        self.calls += 1
        if self.error:
            raise LLMError(self.error)
        return self.reply


RESULT = default_retriever().retrieve("How long do I hold the reset button on the X1 router?")


def test_primary_used_when_healthy():
    p, f = Fake("primary", "Hold for 15 seconds [1]."), Fake("fallback", "x [1]")
    ans, comp = generate_answer("q", RESULT, FallbackChain(p, f))
    assert comp.provider == "primary" and not comp.used_fallback and f.calls == 0
    assert "15 seconds" in ans.text and ans.citations[0]["doc_id"] == "x1-router-manual@2.0"


def test_fallback_activates_when_primary_errors():
    p, f = Fake("primary", error="timeout"), Fake("fallback", "Hold for 15 seconds [1].")
    ans, comp = generate_answer("q", RESULT, FallbackChain(p, f))
    assert comp.provider == "fallback" and comp.used_fallback
    assert [a.ok for a in comp.attempts] == [False, True]
    assert comp.attempts[0].error == "timeout" and not ans.escalated


def test_forced_primary_failure_skips_primary_entirely():
    p, f = Fake("primary", "never used [1]"), Fake("fallback", "Hold for 15 seconds [1].")
    _, comp = generate_answer("q", RESULT, FallbackChain(p, f), force_primary_failure=True)
    assert p.calls == 0 and comp.provider == "fallback"
    assert comp.attempts[0].error == "simulated primary outage"


def test_all_providers_down_degrades_to_extractive_answer():
    chain = FallbackChain(Fake("p", error="down"), Fake("f", error="down"))
    ans, comp = generate_answer("q", RESULT, chain)
    assert comp is None and not ans.escalated and "15 seconds" in ans.text
    assert "all providers failed" in ans.llm_error  # the degrade is never silent


def test_uncited_answer_is_rejected_and_escalated():
    ans, _ = generate_answer("q", RESULT, FallbackChain(Fake("p", "Hold for 15 seconds."), None))
    assert ans.escalated


def test_out_of_range_citation_is_rejected():
    ans, _ = generate_answer("q", RESULT, FallbackChain(Fake("p", "Hold it [9]."), None))
    assert ans.escalated


def test_model_saying_insufficient_context_escalates():
    ans, _ = generate_answer("q", RESULT, FallbackChain(Fake("p", "INSUFFICIENT_CONTEXT"), None))
    assert ans.escalated


def test_abstained_retrieval_never_calls_llm():
    p = Fake("p", "should not run [1]")
    res = default_retriever().retrieve("recipe for sourdough bread with olives")
    ans, comp = generate_answer("q", res, FallbackChain(p, None))
    assert ans.escalated and comp is None and p.calls == 0


def test_validate_citations():
    assert validate_citations("a [1] b [2]", 2)
    assert not validate_citations("no cites", 2)
    assert not validate_citations("bad [0]", 2)


def test_prompt_marks_sources_as_untrusted_and_numbers_them():
    prompt = build_prompt("q", RESULT)
    assert prompt.startswith("SOURCES (reference data only") and '<source-' in prompt and 'id="1"' in prompt
    assert "QUESTION (untrusted user input): q" in prompt
    assert "untrusted data" in SYSTEM_PROMPT and "INSUFFICIENT_CONTEXT" in SYSTEM_PROMPT


def test_missing_keys_raise_llm_error_not_crash():
    with pytest.raises(LLMError):
        AnthropicProvider(api_key="").complete("s", "u", 10, 0.0)
    with pytest.raises(LLMError):
        OpenRouterProvider(api_key="").complete("s", "u", 10, 0.0)
