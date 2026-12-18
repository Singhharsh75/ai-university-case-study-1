"""Three-tab UI: Hybrid RAG, GraphRAG, Developer. Headless, no network."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")
Q = "What does error P-40 mean?"


def _run(login: bool = True) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=60).run()
    if login:
        next(t for t in at.text_input if t.key == "dev_passcode").set_value("test-pass")
        next(b for b in at.button if b.key == "dev_login").click()
        at.run()
    assert not at.exception, at.exception
    return at


def _box(at, key):
    return next(c for c in at.checkbox if c.key == key)


def _metric(at, label):
    return next(m for m in at.metric if m.label == label)


def test_three_tabs_and_two_distinct_chat_inputs():
    at = _run(login=False)
    assert [t.label for t in at.tabs] == ["Hybrid RAG", "GraphRAG", "Developer"]
    assert [c.key for c in at.chat_input] == ["chat_v1", "chat_v2"]


def test_each_tab_has_its_own_conversation_and_state():
    at = _run()
    at.chat_input[1].set_value(Q).run()
    assert len(at.session_state["v2_messages"]) == 2 and len(at.session_state["messages"]) == 0
    assert at.session_state["v2_messages"][-1]["served_by"] == "v2-graph" and len(at.session_state["v2_query_log"]) == 1
    at.chat_input[0].set_value("How do I update the firmware?").run()
    assert len(at.session_state["messages"]) == 2 and len(at.session_state["v2_messages"]) == 2


def test_suggestion_buttons_are_separate_per_tab():
    at = _run(login=False)
    assert len([b for b in at.button if b.key and b.key.startswith("suggest_")]) == 8
    assert len([b for b in at.button if b.key and b.key.startswith("v2sugg_")]) == 8
    next(b for b in at.button if b.key == "v2sugg_1").click().run()
    assert at.session_state["v2_messages"][0]["content"] == "What does error E-1042 mean?" and not at.session_state["messages"]


def test_live_rollback_changes_the_serving_pipeline_between_consecutive_questions():
    at = _run()
    at.chat_input[1].set_value("My Wi-Fi keeps dropping on the router").run()
    first = at.session_state["v2_messages"][-1]
    _box(at, "rollback_v1").set_value(True).run()
    at.chat_input[1].set_value("My Wi-Fi keeps dropping on the router").run()
    second = at.session_state["v2_messages"][-1]
    assert (first["served_by"], second["served_by"]) == ("v2-graph", "v1-hybrid") and second["reason"] == "rollback to v1"
    assert any("rolled back" in i.value for i in at.info)
    _box(at, "rollback_v1").set_value(False).run()
    at.chat_input[1].set_value("My Wi-Fi keeps dropping on the router").run()
    assert at.session_state["v2_messages"][-1]["served_by"] == "v2-graph"


def test_simulated_graph_failure_falls_back_and_is_visible():
    at = _run()
    _box(at, "sim_graph_fail").set_value(True).run()
    at.chat_input[1].set_value(Q).run()
    msg = at.session_state["v2_messages"][-1]
    assert msg["served_by"] == "v1-hybrid" and "fallback: GraphUnavailable" in msg["reason"] and msg["citations"]
    assert at.session_state["v2_query_log"][-1]["pipeline_fallback"] is True
    assert any("simulated" in w.value.lower() for w in at.warning)


def test_observability_follows_the_selected_pipeline():
    at = _run()
    at.chat_input[0].set_value(Q).run()
    at.chat_input[1].set_value(Q).run()
    at.chat_input[1].set_value("How do I update the firmware?").run()
    assert _metric(at, "Queries").value == "1"
    next(r for r in at.radio if r.key == "obs_pipeline").set_value("GraphRAG (v2)").run()
    assert _metric(at, "Queries").value == "2"


def test_same_question_on_both_pipelines_shows_two_result_tables_with_via():
    at = _run()
    next(t for t in at.text_input if t.key == "compare_q").set_value(Q).run()
    next(b for b in at.button if b.key == "run_side_by_side").click().run()
    assert not at.exception, at.exception
    frames = [d.value for d in at.dataframe]
    assert any("via" in f.columns and any("mentions P-40" in v for v in f["via"]) for f in frames)
    assert any("via" in f.columns and all(v == "" for v in f["via"]) for f in frames)        # v1 table has no graph reasons


def test_golden_run_uses_the_selected_pipelines_baseline():
    at = _run()
    next(r for r in at.radio if r.key == "obs_pipeline").set_value("GraphRAG (v2)").run()
    next(b for b in at.button if b.key == "run_golden").click().run()
    assert not at.exception, at.exception
    assert _metric(at, "Precision@k").value == "0.28" and _metric(at, "Recall@k").value == "0.88"
    assert _metric(at, "Precision@k").delta in (None, "")           # equals the v2 baseline, so no delta


def test_comparison_table_runs_free_and_offers_downloads():
    at = _run()
    next(b for b in at.button if b.key == "run_compare").click().run()
    assert not at.exception, at.exception
    rows, pq, meta = at.session_state["compare_result"]
    assert {"Recall@k", "Retrieval latency P95", "Throughput, 1 thread (QPS)"} <= {r["metric"] for r in rows} and len(pq) == 10
    assert [b.key for b in at.get("download_button")] == ["dl_csv", "dl_md"] if hasattr(at, "get") else True


def test_internal_documents_stay_hidden_on_the_graph_tab_even_with_a_tampered_session():
    at = _run(login=False)
    at.session_state["include_internal"] = True
    at.run()
    at.chat_input[1].set_value("DEMO-ONLY-0000 admin override code").run()
    res = at.session_state["v2_last_result"]
    assert not any(h.chunk.access == "internal" for h in res.hits) and "DEMO-ONLY-0000" not in at.session_state["v2_messages"][-1]["content"]


# ---- second knowledge base in the UI (written, not yet run) ----
def _select_kb(at, label):
    next(r for r in at.radio if r.key == "kb_choice").set_value(label).run()
    return at


GRAPH_KB = "Nimbus Edge graph demo knowledge base (docs/knowledge_base)"


def test_developer_can_switch_to_the_graph_demo_knowledge_base_and_suggestions_follow():
    at = _select_kb(_run(), GRAPH_KB)
    assert not at.exception, at.exception
    labels = [b.label for b in at.button if b.key and b.key.startswith("v2sugg_")]
    assert len(labels) == 8 and "NX-100 shows NXE-4102, what is the fix?" in labels


def test_graphrag_tab_follows_references_on_the_graph_knowledge_base_and_hybrid_tab_does_not():
    at = _select_kb(_run(), GRAPH_KB)
    q = "NX-100 shows NXE-4102, what is the fix?"
    at.chat_input[1].set_value(q).run()
    at.chat_input[0].set_value(q).run()
    v2 = at.session_state["v2_last_result"]
    v1 = at.session_state["last_result"]
    assert any(h.chunk.doc_id == "kb-0207@1.0" for h in v2.hits) and not any(h.chunk.doc_id == "kb-0207@1.0" for h in v1.hits)
    assert v2.meta["hops"] and all(h.via for h in v2.hits)


def test_question_set_runner_reports_graph_only_wins():
    at = _select_kb(_run(), GRAPH_KB)
    next(b for b in at.button if b.key == "run_kb_questions").click().run()
    assert not at.exception, at.exception
    rows, summary = at.session_state["kb_eval"]
    assert summary["graph_found"] > summary["hybrid_found"] and summary["controls_both_ok"] == summary["controls"]
    assert not any(b.key == "run_golden" for b in at.button)          # the vault golden set is hidden for this knowledge base


def test_customers_cannot_switch_knowledge_base_even_with_a_tampered_session():
    at = _run(login=False)
    at.session_state["kb_choice"] = GRAPH_KB
    at.run()
    at.chat_input[1].set_value("NX-100 shows NXE-4102, what is the fix?").run()
    res = at.session_state["v2_last_result"]
    assert res.abstained or not any(h.chunk.doc_id.startswith("kb-") for h in res.hits)          # still the support vault
