"""Headless UI tests using Streamlit's AppTest (no browser, no server). Pages: AI Chat, Document Library, Knowledge Graph,
Conversation History, Settings, plus the passcode-protected Developer page."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

from ui_helpers import APP, ask, dev_app as _run, go, key_buttons, login as _login, metric as _metric, new_app as _run_locked, setv


def test_sidebar_has_the_five_pages_plus_developer():
    at = _run_locked()
    nav = next(r for r in at.radio if r.key == "nav")
    pages = ["AI Chat", "Document Library", "Knowledge Graph", "Evaluation", "Conversation History", "Settings", "Developer"]
    assert len(nav.options) == 7 and all(p in o for p, o in zip(pages, nav.options))
    assert nav.value == "AI Chat" and not at.tabs


def test_in_scope_question_gets_cited_latest_version_answer():
    at = _run()
    ask(at, "How long do I hold the reset button on the X1 router?")
    assert not at.exception, at.exception
    reply = at.session_state["messages"][-1]
    assert reply["role"] == "assistant" and "15 seconds" in reply["content"]
    assert reply["citations"][0]["doc_id"] == "x1-router-manual@2.0"
    assert len(at.session_state["latencies_ms"]) == 1


def test_out_of_scope_question_escalates():
    at = _run()
    ask(at, "recipe for sourdough bread with olives")
    assert not at.exception, at.exception
    reply = at.session_state["messages"][-1]
    assert "human support agent" in reply["content"] and reply["citations"] == []


def test_developer_slider_changes_retrieval():
    at = _run()
    setv(at, top_k=1)
    ask(at, "How do I update the firmware?")
    assert not at.exception, at.exception
    assert len(at.session_state["last_result"].hits) == 1


# ---- LLM mode (httpx.post is faked: no network, no spend) -------------------------------------
import httpx  # noqa: E402
import json  # noqa: E402
import pytest  # noqa: E402


def _fake_post_factory(primary_ok: bool, fallback_ok: bool, calls: list, reply: str = "Hold 15 seconds [1].",
                       usage: tuple = (1000, 50)):
    """Fake OpenRouter: Sonnet is the primary, Haiku the fallback. `calls` records the models asked."""
    def fake_post(url, **kwargs):
        model = kwargs["json"]["model"]
        calls.append(model)
        req = httpx.Request("POST", url)
        ok = primary_ok if "sonnet" in model else fallback_ok
        if not ok:
            raise httpx.ConnectTimeout("simulated outage", request=req)
        return httpx.Response(200, request=req, json={
            "choices": [{"message": {"content": reply}}],
            "usage": {"prompt_tokens": usage[0], "completion_tokens": usage[1]}})
    return fake_post


@pytest.fixture
def llm_env(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-openrouter")
    monkeypatch.delenv("LLM_PRIMARY_MODEL", raising=False)
    monkeypatch.delenv("LLM_FALLBACK_MODEL", raising=False)


def _ask_in_llm_mode(outage: bool = False) -> AppTest:
    at = _run()
    setv(at, answer_mode="LLM", cache_enabled=False, force_outage=outage)   # the cache is process-wide; these tests are about the model path
    ask(at, "How long do I hold the reset button on the X1 router?")
    assert not at.exception, at.exception
    return at


def test_llm_mode_uses_sonnet_when_healthy(monkeypatch, llm_env):
    calls: list = []
    monkeypatch.setattr(httpx, "post", _fake_post_factory(True, True, calls))
    at = _ask_in_llm_mode()
    comp = at.session_state["last_completion"]
    assert comp.model == "anthropic/claude-sonnet-5.5" and not comp.used_fallback
    assert calls == ["anthropic/claude-sonnet-5.5"]


def test_llm_mode_falls_back_to_haiku_when_sonnet_times_out(monkeypatch, llm_env):
    calls: list = []
    monkeypatch.setattr(httpx, "post", _fake_post_factory(False, True, calls))
    at = _ask_in_llm_mode()
    comp = at.session_state["last_completion"]
    assert comp.model == "anthropic/claude-haiku-5.5" and comp.used_fallback
    assert calls == ["anthropic/claude-sonnet-5.5", "anthropic/claude-haiku-5.5"]
    assert "15 seconds" in at.session_state["messages"][-1]["content"]


def test_outage_checkbox_skips_sonnet_without_calling_it(monkeypatch, llm_env):
    calls: list = []
    monkeypatch.setattr(httpx, "post", _fake_post_factory(True, True, calls))
    at = _ask_in_llm_mode(outage=True)
    assert at.session_state["last_completion"].model == "anthropic/claude-haiku-5.5"
    assert calls == ["anthropic/claude-haiku-5.5"]


def test_both_providers_down_still_answers_extractively(monkeypatch, llm_env):
    monkeypatch.setattr(httpx, "post", _fake_post_factory(False, False, []))
    at = _ask_in_llm_mode()
    reply = at.session_state["messages"][-1]
    assert "15 seconds" in reply["content"] and reply["citations"]
    assert "all providers failed" in at.session_state["last_llm_error"]
    assert any("LLM unavailable" in e.value for e in go(at, "Developer").error)


# ---- Quick suggestions ------------------------------------------------------------------------
def test_suggestion_buttons_are_shown_on_empty_chat():
    at = _run()
    labels = [b.label for b in key_buttons(at, "sugg_v1_")]
    assert len(labels) == 8 and "What does error E-1042 mean?" in labels


def test_clicking_a_suggestion_asks_it_and_answers_with_citation():
    at = _run()
    next(b for b in at.button if b.label == "What does error E-1042 mean?").click().run()
    assert not at.exception, at.exception
    msgs = at.session_state["messages"]
    assert (msgs[0]["role"], msgs[0]["content"]) == ("user", "What does error E-1042 mean?")
    # Extractive answers quote the top-ranked chunk: the manual entry ("firmware image is corrupt") or a ticket ("fw corrupt").
    assert "corrupt" in msgs[1]["content"].lower() and msgs[1]["citations"]


def test_every_suggestion_is_answerable_not_escalated():
    import sys
    sys.path.insert(0, str(Path(APP).parents[1] / "src"))
    from hybrid_rag.answer import build_answer
    from hybrid_rag.evaluate import default_retriever
    source = Path(APP).read_text()
    ns: dict = {}
    source = (Path(APP).parent / "ui" / "state.py").read_text()
    start = source.index("SUGGESTIONS = [")
    exec(source[start:source.index("]", start) + 1], ns)
    r = default_retriever()
    escalated = [q for q in ns["SUGGESTIONS"] if build_answer(r.retrieve(q)).escalated]
    assert not escalated, f"suggestions that would escalate: {escalated}"


def test_starter_suggestions_give_way_to_follow_ups_after_the_first_answer():
    at = _run()
    ask(at, "How do I update the firmware?")
    assert not at.exception, at.exception
    assert not key_buttons(at, "sugg_v1_")
    follow = [b.label for b in key_buttons(at, "fu_v1_")]
    assert follow and all(q.startswith("Tell me about ") for q in follow)
    assert at.session_state["messages"][-1]["follow_ups"] == follow


# ---- Observability panel ----------------------------------------------------------------------
def _metric(at: AppTest, label: str):
    return next(m for m in at.metric if m.label == label)


def test_observability_shows_session_metrics_after_an_extractive_question():
    at = _run()
    assert _metric(go(at, "Developer"), "Queries").value == "0" and _metric(at, "Deflection rate").value == "n/a"
    ask(at, "What does error E-1042 mean?")
    go(at, "Developer")
    assert not at.exception, at.exception
    assert _metric(at, "Queries").value == "1" and _metric(at, "Deflection rate").value == "100%"
    # extractive answers quote the source, so quality proxies are excluded rather than reported as 100%
    assert _metric(at, "Faithful rate").value == "n/a" and _metric(at, "Hallucination rate").value == "n/a"


def test_out_of_scope_question_lowers_deflection_and_is_logged_as_abstained():
    at = _run()
    ask(at, "What does error E-1042 mean?")
    ask(at, "recipe for sourdough bread with olives")
    go(at, "Developer")
    assert _metric(at, "Queries").value == "2" and _metric(at, "Deflection rate").value == "50%"
    assert _metric(at, "Abstain rate").value == "50%"
    assert at.session_state["query_log"][-1]["abstained"] is True


def test_llm_answer_records_tokens_cost_groundedness_and_faithful_verdict(monkeypatch, llm_env):
    monkeypatch.setattr(httpx, "post", _fake_post_factory(True, True, [], usage=(1000, 50)))
    at = _ask_in_llm_mode()
    rec = at.session_state["query_log"][-1]
    assert rec["tokens_in"] == 1000 and rec["tokens_out"] == 50
    assert rec["cost_usd"] == pytest.approx(0.0025)            # sonnet: 1000*2/1e6 + 50*10/1e6
    assert rec["faithful"] is True and rec["groundedness"] == 1.0 and rec["citation_accuracy"] == 1.0
    go(at, "Developer")
    assert _metric(at, "Faithful rate").value == "100%" and _metric(at, "Hallucination rate").value == "0%"
    assert _metric(at, "Cost (est.)").value == "$0.0025"
    assert _metric(at, "Verdict").value == "faithful"


def test_invented_number_is_flagged_in_the_panel(monkeypatch, llm_env):
    monkeypatch.setattr(httpx, "post", _fake_post_factory(True, True, [], reply="Hold the reset button for 99 seconds. [1]"))
    at = go(_ask_in_llm_mode(), "Developer")
    assert _metric(at, "Verdict").value == "possible hallucination"
    assert _metric(at, "Hallucination rate").value == "100%"
    assert any("99" in w.value for w in at.warning)


def test_fallback_is_counted_in_fallback_rate_and_costed_at_haiku_prices(monkeypatch, llm_env):
    monkeypatch.setattr(httpx, "post", _fake_post_factory(False, True, [], usage=(1000, 50)))
    at = _ask_in_llm_mode()
    go(at, "Developer")
    assert _metric(at, "Fallback rate").value == "100%"
    assert at.session_state["query_log"][-1]["cost_usd"] == pytest.approx(0.000125)   # haiku prices


def test_golden_retrieval_button_reports_recall_precision_and_mrr():
    at = go(_run(), "Developer")
    next(b for b in at.button if b.key == "run_golden").click().run()
    assert not at.exception, at.exception
    for label in ("Recall@k", "Precision@k", "MRR", "Answer precision", "Answer recall", "False abstain rate"):
        assert any(m.label == label for m in at.metric), label
    from hybrid_rag.evaluate import baseline_path_for
    base = json.loads(baseline_path_for("v1").read_text())
    assert _metric(at, "Recall@k").value == f"{base['recall_at_k']:.2f}" and _metric(at, "Precision@k").value == f"{base['precision_at_k']:.2f}"
    assert _metric(at, "Answer precision").value == f"{base['answer_precision']:.2f}"


def test_changing_a_setting_shows_a_delta_against_the_baseline():
    at = _run()
    setv(at, top_k=1)
    go(at, "Developer")
    next(b for b in at.button if b.key == "run_golden").click().run()
    assert not at.exception, at.exception
    m = at.session_state["golden_retrieval"][0]
    assert m["recall_at_k"] <= 0.92 and m["precision_at_k"] != 0.5222
    assert _metric(at, "Precision@k").delta not in (None, "")


def test_golden_llm_button_scores_generation_quality(monkeypatch, llm_env):
    monkeypatch.setattr(httpx, "post", _fake_post_factory(True, True, [], reply="Hold 15 seconds. [1]"))
    at = go(_run(), "Developer")
    next(b for b in at.button if b.key == "run_golden_llm").click().run()
    assert not at.exception, at.exception
    gm, rows = at.session_state["golden_llm"]
    assert gm["n_items"] == 100 and gm["cost_usd"] > 0 and len(rows) == 100
    assert any(m.label == "Decision accuracy" for m in at.metric)


# ---- Response cache in the UI (written, not yet run) -------------------------------------------------------
def _clear_cache(at):
    go(at, "Developer")
    next(b for b in at.button if b.key == "cache_clear").click().run()
    go(at, "AI Chat")


def test_second_identical_llm_question_is_answered_from_cache_with_no_second_model_call(monkeypatch, llm_env):
    calls: list = []
    monkeypatch.setattr(httpx, "post", _fake_post_factory(True, True, calls))
    at = _run()
    _clear_cache(at)
    setv(at, answer_mode="LLM", cache_mode="Exact")
    q = "How long do I hold the reset button on the X1 router?"
    ask(at, q)
    ask(at, q)
    assert not at.exception, at.exception
    log = at.session_state["query_log"]
    assert [r["cache_hit"] for r in log] == [False, True] and len(calls) == 1
    assert log[1]["cost_usd"] == 0 and log[1]["saved_cost_usd"] > 0 and log[1]["faithful"] is None
    assert "answered from cache" in at.session_state["messages"][-1]["cache"]
    go(at, "Developer")
    assert _metric(at, "Cache hit rate").value in ("50%",) and _metric(at, "Cache cost saved").value != "n/a"


def test_turning_the_cache_off_sends_every_question_to_the_model(monkeypatch, llm_env):
    calls: list = []
    monkeypatch.setattr(httpx, "post", _fake_post_factory(True, True, calls))
    at = _run()
    _clear_cache(at)
    setv(at, answer_mode="LLM", cache_enabled=False)
    q = "How long do I hold the reset button on the X1 router?"
    ask(at, q)
    ask(at, q)
    assert len(calls) == 2


def test_a_simulated_outage_is_not_hidden_by_a_cached_answer(monkeypatch, llm_env):
    calls: list = []
    monkeypatch.setattr(httpx, "post", _fake_post_factory(True, True, calls))
    at = _run()
    _clear_cache(at)
    setv(at, answer_mode="LLM", cache_mode="Exact")
    q = "How long do I hold the reset button on the X1 router?"
    ask(at, q)
    setv(at, force_outage=True)
    ask(at, q)
    assert at.session_state["last_completion"].model == "anthropic/claude-haiku-5.5" and at.session_state["query_log"][-1]["cache_hit"] is False


def test_clear_cache_button_empties_it(monkeypatch, llm_env):
    monkeypatch.setattr(httpx, "post", _fake_post_factory(True, True, []))
    at = _run()
    _clear_cache(at)
    setv(at, answer_mode="LLM")
    ask(at, "How long do I hold the reset button on the X1 router?")
    assert any("Cache entries" == m.label and m.value == "1" for m in go(at, "Developer").metric)
    next(b for b in at.button if b.key == "cache_clear").click().run()
    assert any("Cache entries" == m.label and m.value == "0" for m in at.metric)
