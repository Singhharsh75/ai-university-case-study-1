"""Streaming first-token latency, tokens/s, word error rate and the throughput benchmark. WRITTEN, NOT YET RUN. No network."""

import sys
import time
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hybrid_rag.bench import retrieval_benchmark  # noqa: E402
from hybrid_rag.evaluate import default_retriever, evaluate  # noqa: E402
from hybrid_rag.data import load_golden  # noqa: E402
from hybrid_rag.llm import FallbackChain, LLMError, OpenRouterProvider, AnthropicProvider  # noqa: E402
from hybrid_rag.metrics import summarize, word_error_rate  # noqa: E402


class FakeStream:
    """Stands in for httpx.stream(...): a context manager whose iter_lines() yields server-sent-event lines, optionally failing part-way."""
    def __init__(self, lines, delay=0.01, fail_after=None, status=200):
        self.lines, self.delay, self.fail_after, self.status = lines, delay, fail_after, status
    def __enter__(self): return self
    def __exit__(self, *a): return False
    def raise_for_status(self):
        if self.status >= 400:
            raise httpx.HTTPStatusError("boom", request=httpx.Request("POST", "http://x"), response=httpx.Response(self.status))
    def iter_lines(self):
        for i, line in enumerate(self.lines):
            if self.fail_after is not None and i >= self.fail_after:
                raise httpx.ReadError("connection dropped")
            time.sleep(self.delay)
            yield line


OR_LINES = ['data: {"choices":[{"delta":{"content":"Hold the reset "}}]}', "", 'data: {"choices":[{"delta":{"content":"button for 15 seconds. [1]"}}]}',
            'data: {"choices":[],"usage":{"prompt_tokens":900,"completion_tokens":40}}', "data: [DONE]"]
AN_LINES = ['event: message_start', 'data: {"type":"message_start","message":{"usage":{"input_tokens":700}}}',
            'data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"Hold for "}}',
            'data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"15 seconds. [1]"}}',
            'data: {"type":"message_delta","usage":{"output_tokens":30}}']


def patch_stream(monkeypatch, *streams):
    it = iter(streams)
    monkeypatch.setattr(httpx, "stream", lambda *a, **k: next(it))


# ---- streaming ----
def test_openrouter_stream_yields_pieces_and_records_first_token_time_and_usage(monkeypatch):
    patch_stream(monkeypatch, FakeStream(OR_LINES))
    p = OpenRouterProvider(api_key="k")
    assert "".join(p.complete_stream("s", "u", 50, 0.0)) == "Hold the reset button for 15 seconds. [1]"
    assert p.last_usage == (900, 40) and p.last_ttft_ms is not None and p.last_ttft_ms >= 10


def test_anthropic_stream_parses_events_and_usage(monkeypatch):
    patch_stream(monkeypatch, FakeStream(AN_LINES))
    p = AnthropicProvider(api_key="k")
    assert "".join(p.complete_stream("s", "u", 50, 0.0)) == "Hold for 15 seconds. [1]" and p.last_usage == (700, 30) and p.last_ttft_ms is not None


def test_chain_with_stream_reports_ttft_below_total_and_tokens_per_second(monkeypatch):
    patch_stream(monkeypatch, FakeStream(OR_LINES, delay=0.02))
    comp = FallbackChain(OpenRouterProvider(model="anthropic/claude-sonnet-5.5", api_key="k"), None).complete("s", "u", stream=True)
    a = comp.attempts[0]
    assert a.ttft_ms is not None and 0 < a.ttft_ms < a.latency_ms and comp.ttft_ms == a.ttft_ms
    assert comp.tokens_out == 40 and comp.tokens_per_s is not None and comp.tokens_per_s > 0 and comp.cost_usd > 0


def test_a_failure_mid_stream_discards_the_partial_text_and_falls_back(monkeypatch):
    patch_stream(monkeypatch, FakeStream(OR_LINES, fail_after=2), FakeStream(OR_LINES))
    chain = FallbackChain(OpenRouterProvider(model="primary", api_key="k"), OpenRouterProvider(model="fallback", api_key="k"))
    comp = chain.complete("s", "u", stream=True)
    assert [a.ok for a in comp.attempts] == [False, True] and comp.used_fallback and comp.model == "fallback"
    assert comp.text == "Hold the reset button for 15 seconds. [1]" and "ReadError" in comp.attempts[0].error


def test_http_error_on_a_stream_becomes_an_llm_error(monkeypatch):
    patch_stream(monkeypatch, FakeStream(OR_LINES, status=503))
    with pytest.raises(LLMError):
        list(OpenRouterProvider(api_key="k").complete_stream("s", "u", 10, 0.0))


def test_non_stream_calls_and_providers_without_streaming_are_unchanged():
    class Plain:
        name, model, last_usage = "p", "m", (10, 5)
        def complete(self, system, user, max_tokens, temperature): return "ok [1]"
    comp = FallbackChain(Plain(), None).complete("s", "u", stream=True)              # no complete_stream: silently uses complete()
    assert comp.text == "ok [1]" and comp.ttft_ms is None and comp.tokens_per_s is None


# ---- word error rate ----
def test_wer_basic_cases():
    assert word_error_rate("hold the reset button for 15 seconds", "Hold the reset button for 15 seconds. [1]") == 0.0       # case, punctuation, citation ignored
    assert word_error_rate("a b c d", "a b x d") == pytest.approx(0.25)
    assert word_error_rate("a b c d", "a b d") == pytest.approx(0.25)                 # one deletion
    assert word_error_rate("a b", "a b c d e f") == pytest.approx(2.0)                # insertions can push it above 1
    assert word_error_rate("", "") == 0.0 and word_error_rate("", "x") == 1.0 and word_error_rate("a b", "") == 1.0


def test_wer_ignores_markdown_and_keeps_codes_and_numbers():
    assert word_error_rate("Error E-1042 means corrupt firmware", "## Error codes\n**Error E-1042** means corrupt firmware. [2]") == pytest.approx(0.4)   # heading words stay: 2 insertions / 5 reference words
    assert word_error_rate("hold for 15 seconds", "hold for 10 seconds") == pytest.approx(0.25)


def test_golden_reference_answers_exist_for_every_answerable_item_and_questions_are_untouched():
    g = load_golden()
    assert all(x.get("reference_answer") for x in g if not x["should_abstain"]) and not any(x.get("reference_answer") for x in g if x["should_abstain"])
    assert [x["question"] for x in g][:2] == ["What does error E-1042 mean?", "How long do I hold the reset button on the X1 router?"]


def test_extractive_wer_is_reported_and_is_finite():
    m, _ = evaluate(default_retriever(), load_golden())
    assert m["wer_extractive"] is not None and 0 <= m["wer_extractive"] < 20


# ---- session metrics ----
def rec(**kw):
    base = dict(question="q", mode="LLM", abstained=False, escalated=False, retrieval_ms=5.0, total_ms=100.0, model="m", used_fallback=False,
                tokens_in=100, tokens_out=10, cost_usd=0.01, coverage=0.8, groundedness=1.0, citation_accuracy=1.0, faithful=True,
                ttft_ms=None, tokens_per_s=None, cache_hit=False, saved_cost_usd=0.0)
    base.update(kw)
    return base


def test_summary_reports_ttft_speed_p99_and_cache_hit_rate():
    log = [rec(ttft_ms=200.0, tokens_per_s=40.0, total_ms=1200.0), rec(ttft_ms=400.0, tokens_per_s=60.0, total_ms=1400.0),
           rec(cache_hit=True, saved_cost_usd=0.01, total_ms=3.0, cost_usd=0.0, faithful=None, groundedness=None, citation_accuracy=None),
           rec(mode="Extractive", model="")]
    s = summarize(log)
    assert s["ttft_p50_ms"] == pytest.approx(300.0) and s["tokens_per_s_avg"] == pytest.approx(50.0)
    assert s["cache_hit_rate"] == pytest.approx(1 / 3, abs=1e-3)               # extractive answers are not in the denominator
    assert s["cache_cost_saved_usd"] == pytest.approx(0.01) and s["latency_p99_ms"] >= s["latency_p95_ms"]
    assert s["faithful_rate"] == 1.0                                           # the cache hit is excluded from quality averages


def test_summary_without_streaming_or_cache_is_n_a_not_zero():
    s = summarize([rec(mode="Extractive", model="")])
    assert s["ttft_p50_ms"] is None and s["tokens_per_s_avg"] is None and s["cache_hit_rate"] is None


# ---- throughput benchmark ----
def test_retrieval_benchmark_reports_finite_qps_and_ordered_percentiles():
    out = retrieval_benchmark(default_retriever(), [g["question"] for g in load_golden()], threads=(1, 4), repeats=2)
    assert out["queries"] == 2 * len(load_golden()) and out["qps"][1] > 0 and out["qps"][4] > 0
    for n in (1, 4):
        lat = out["latency_ms"][n]
        assert 0 < lat["p50"] <= lat["p95"] <= lat["p99"]
