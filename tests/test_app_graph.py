"""Retrieval modes (Standard, Hybrid, GraphRAG) in the chat page and the Developer page. Headless, no network."""

import json

import pytest
from streamlit.testing.v1 import AppTest

from hybrid_rag.evaluate import baseline_path_for
from ui_helpers import ask, dev_app, go, key_buttons, new_app, setv
Q = "What does error P-40 mean?"


def _run(login: bool = True) -> AppTest:
    at = dev_app() if login else new_app()
    assert not at.exception, at.exception
    return at


def _box(at, key):
    return next(c for c in at.checkbox if c.key == key)


def _metric(at, label):
    return next(m for m in at.metric if m.label == label)


def test_chat_has_one_input_and_a_mode_per_conversation():
    at = _run(login=False)
    assert [c.key for c in at.chat_input] == ["chat_v1"] and not at.tabs
    at.session_state["rag_mode"] = "graph"
    at.run()
    assert [c.key for c in at.chat_input] == ["chat_v2"]
    at.session_state["rag_mode"] = "standard"
    at.run()
    assert [c.key for c in at.chat_input] == ["chat_std"]


def test_each_tab_has_its_own_conversation_and_state():
    at = _run()
    ask(at, Q, "graph")
    assert len(at.session_state["v2_messages"]) == 2 and len(at.session_state["messages"]) == 0
    assert at.session_state["v2_messages"][-1]["served_by"] == "v2-graph" and len(at.session_state["v2_query_log"]) == 1
    ask(at, "How do I update the firmware?", "hybrid")
    assert len(at.session_state["messages"]) == 2 and len(at.session_state["v2_messages"]) == 2


def test_suggestion_buttons_are_separate_per_tab():
    at = _run(login=False)
    assert len(key_buttons(at, "sugg_v1_")) == 8
    at.session_state["rag_mode"] = "graph"
    at.run()
    assert len(key_buttons(at, "sugg_v2_")) == 8
    next(b for b in at.button if b.key == "sugg_v2_1").click().run()
    assert at.session_state["v2_messages"][0]["content"] == "What does error E-1042 mean?" and not at.session_state["messages"]


def test_live_rollback_changes_the_serving_pipeline_between_consecutive_questions():
    at = _run()
    ask(at, "My Wi-Fi keeps dropping on the router", "graph")
    first = at.session_state["v2_messages"][-1]
    setv(at, rollback_v1=True)
    ask(at, "My Wi-Fi keeps dropping on the router")
    second = at.session_state["v2_messages"][-1]
    assert (first["served_by"], second["served_by"]) == ("v2-graph", "v1-hybrid") and second["reason"] == "rollback to v1"
    assert any("rolled back" in i.value for i in at.info)
    setv(at, rollback_v1=False)
    ask(at, "My Wi-Fi keeps dropping on the router")
    assert at.session_state["v2_messages"][-1]["served_by"] == "v2-graph"


def test_simulated_graph_failure_falls_back_and_is_visible():
    at = _run()
    setv(at, sim_graph_fail=True)
    ask(at, Q, "graph")
    msg = at.session_state["v2_messages"][-1]
    assert msg["served_by"] == "v1-hybrid" and "fallback: GraphUnavailable" in msg["reason"] and msg["citations"]
    assert at.session_state["v2_query_log"][-1]["pipeline_fallback"] is True
    assert any("simulated" in w.value.lower() for w in at.warning)


def test_observability_follows_the_selected_pipeline():
    at = _run()
    ask(at, Q, "hybrid")
    ask(at, Q, "graph")
    ask(at, "How do I update the firmware?")
    go(at, "Developer")
    assert _metric(at, "Queries").value == "1"
    next(r for r in at.radio if r.key == "obs_pipeline").set_value("GraphRAG (v2)").run()
    assert _metric(at, "Queries").value == "2"


def test_same_question_on_both_pipelines_shows_two_result_tables_with_via():
    at = go(_run(), "Developer")
    next(t for t in at.text_input if t.key == "compare_q").set_value(Q).run()
    next(b for b in at.button if b.key == "run_side_by_side").click().run()
    assert not at.exception, at.exception
    frames = [d.value for d in at.dataframe]
    assert any("via" in f.columns and any("mentions P-40" in v for v in f["via"]) for f in frames)
    assert any("via" in f.columns and all(v == "" for v in f["via"]) for f in frames)        # v1 table has no graph reasons


def test_golden_run_uses_the_selected_pipelines_baseline():
    at = go(_run(), "Developer")
    next(r for r in at.radio if r.key == "obs_pipeline").set_value("GraphRAG (v2)").run()
    next(b for b in at.button if b.key == "run_golden").click().run()
    assert not at.exception, at.exception
    base = json.loads(baseline_path_for("v2").read_text())
    assert _metric(at, "Precision@k").value == f"{base['precision_at_k']:.2f}" and _metric(at, "Recall@k").value == f"{base['recall_at_k']:.2f}"
    assert _metric(at, "Precision@k").delta in (None, "")           # equals the v2 baseline, so no delta


def test_comparison_table_runs_free_and_offers_downloads():
    at = go(_run(), "Developer")
    next(b for b in at.button if b.key == "run_compare").click().run()
    assert not at.exception, at.exception
    rows, pq, meta = at.session_state["compare_result"]
    assert {"Recall@k", "Retrieval latency P95", "Throughput, 1 thread (QPS)"} <= {r["metric"] for r in rows} and len(pq) == 100
    assert [b.key for b in at.get("download_button")] == ["dl_csv", "dl_md"] if hasattr(at, "get") else True


def test_internal_documents_stay_hidden_on_the_graph_tab_even_with_a_tampered_session():
    at = _run(login=False)
    at.session_state["include_internal"] = True
    at.run()
    ask(at, "DEMO-ONLY-0000 admin override code", "graph")
    res = at.session_state["v2_last_result"]
    assert not any(h.chunk.access == "internal" for h in res.hits) and "DEMO-ONLY-0000" not in at.session_state["v2_messages"][-1]["content"]


# ---- second knowledge base in the UI (written, not yet run) ----
def _select_kb(at, label):
    go(at, "Developer")
    next(r for r in at.radio if r.key == "kb_choice").set_value(label).run()
    return go(at, "AI Chat")


GRAPH_KB = "Nimbus Edge graph demo knowledge base (docs/knowledge_base)"


def test_developer_can_switch_to_the_graph_demo_knowledge_base_and_suggestions_follow():
    at = _select_kb(_run(), GRAPH_KB)
    assert not at.exception, at.exception
    at.session_state["rag_mode"] = "graph"
    at.run()
    labels = [b.label for b in key_buttons(at, "sugg_v2_")]
    assert len(labels) == 8 and "NX-100 shows NXE-4102, what is the fix?" in labels


def test_graphrag_tab_follows_references_on_the_graph_knowledge_base_and_hybrid_tab_does_not():
    at = _select_kb(_run(), GRAPH_KB)
    q = "NX-100 shows NXE-4102, what is the fix?"
    ask(at, q, "graph")
    ask(at, q, "hybrid")
    v2 = at.session_state["v2_last_result"]
    v1 = at.session_state["last_result"]
    assert any(h.chunk.doc_id == "kb-0207@1.0" for h in v2.hits) and not any(h.chunk.doc_id == "kb-0207@1.0" for h in v1.hits)
    assert v2.meta["hops"] and all(h.via for h in v2.hits)


def test_question_set_runner_reports_graph_only_wins():
    at = go(_select_kb(_run(), GRAPH_KB), "Developer")
    next(b for b in at.button if b.key == "run_kb_questions").click().run()
    assert not at.exception, at.exception
    rows, summary = at.session_state["kb_eval"]
    assert summary["graph_found"] > summary["hybrid_found"] and summary["controls_both_ok"] == summary["controls"]
    assert not any(b.key == "run_golden" for b in at.button)          # the vault golden set is hidden for this knowledge base


def test_customers_cannot_switch_knowledge_base_even_with_a_tampered_session():
    at = _run(login=False)
    at.session_state["kb_choice"] = GRAPH_KB
    at.run()
    ask(at, "NX-100 shows NXE-4102, what is the fix?", "graph")
    res = at.session_state["v2_last_result"]
    assert res.abstained or not any(h.chunk.doc_id.startswith("kb-") for h in res.hits)          # still the support vault
