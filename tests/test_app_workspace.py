"""UI tests for the workspace pages: Document Library, Knowledge Graph, Conversation History, Settings, theme, modes."""

import pytest

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ui_helpers import ask, dev_app, go, key_buttons, metric, new_app, setv
from workspace.store import DocumentStore


def _with_samples(at):
    """Load and index the sample documents through the UI, then select 'My documents'."""
    go(at, "Document Library")
    next(b for b in at.button if b.key == "load_samples").click().run()
    store = DocumentStore(__import__("os").environ["WORKSPACE_DIR"] + "/uploads", at.session_state["sid"])
    for r in store.records():
        store.process(r.id)
    return setv(at, kb_pick="uploads")


def test_every_page_renders_without_error():
    at = new_app()
    for page in ("Document Library", "Knowledge Graph", "Conversation History", "Settings"):
        go(at, page)
        assert not at.exception, (page, at.exception)


def test_welcome_screen_shows_three_mode_cards_and_selection_switches_the_mode():
    at = new_app()
    assert [b.key for b in at.button if b.key and b.key.startswith("pick_")] == ["pick_standard", "pick_hybrid", "pick_graph"]
    assert next(b for b in at.button if b.key == "pick_hybrid").disabled                   # the current mode is the selected card
    next(b for b in at.button if b.key == "pick_graph").click().run()
    assert at.session_state["rag_mode"] == "graph" and next(b for b in at.button if b.key == "pick_graph").disabled
    assert [c.key for c in at.chat_input] == ["chat_v2"]


def test_standard_rag_mode_answers_with_its_own_conversation_and_trace():
    at = new_app()
    ask(at, "How long do I hold the reset button on the X1 router?", "standard")
    msg = at.session_state["std_messages"][-1]
    assert "15 seconds" in msg["content"] and msg["trace"]["strategy"] == "Standard RAG" and "fusion" in msg["trace"]
    assert not at.session_state["messages"] and msg["citations"][0]["excerpt"]


def test_answers_carry_source_cards_with_real_excerpts_and_no_invented_pages():
    at = new_app()
    ask(at, "How long do I hold the reset button on the X1 router?")
    c = at.session_state["messages"][-1]["citations"][0]
    assert c["excerpt"] and "reset" in c["excerpt"].lower() and c["page"] is None
    assert any(e.label.startswith("How was this answer generated?") for e in at.expander)


def test_library_upload_flow_reports_status_and_enforces_limits(monkeypatch):
    monkeypatch.setenv("MAX_UPLOAD_MB", "1")
    at = go(new_app(), "Document Library")
    assert any("Nothing here yet" in m.value for m in at.markdown)
    assert metric(at, "Largest file allowed").value == "1.0 MB"
    next(b for b in at.button if b.key == "load_samples").click().run()
    assert not at.exception, at.exception
    assert metric(at, "Documents").value == "2"
    next(b for b in at.button if b.key == "load_samples").click().run()                    # again: duplicates are refused, not doubled
    assert metric(at, "Documents").value == "2"


def test_chat_with_uploads_uses_only_the_users_documents_and_cites_the_file():
    at = _with_samples(new_app())
    ask(at, "Who manages Northwind Systems?", "hybrid")
    msg = at.session_state["messages"][-1]
    assert msg["citations"] and msg["citations"][0]["file"].endswith(".md") and "Dana Reyes" in msg["content"]


def test_graphrag_answers_the_indirect_ownership_question_and_shows_the_path():
    at = _with_samples(new_app())
    ask(at, "Which company indirectly owns Lumen Camera?", "graph")
    msg = at.session_state["v2_messages"][-1]
    paths = [p["text"] for p in msg["trace"]["graph"]["relationship_paths"]]
    assert "Northwind Systems —acquired→ Contoso Devices —acquired→ Fabrikam Optics —owns→ Lumen Camera" in paths
    assert {c["file"] for c in msg["citations"]} >= {"acquisitions.md", "products.md"}


def test_graph_suggestions_adapt_to_the_documents_and_are_empty_without_them():
    at = go(_with_samples(new_app()), "AI Chat")
    at.session_state["rag_mode"] = "graph"
    at.run()
    labels = [b.label for b in key_buttons(at, "sugg_v2_")]
    assert any("indirectly owns" in x for x in labels)
    at2 = setv(new_app(), kb_pick="uploads", rag_mode="graph")                             # nothing uploaded yet
    assert not key_buttons(at2, "sugg_v2_") and any("No searchable documents" in m.value for m in at2.markdown)


def test_knowledge_graph_page_has_empty_state_then_entities():
    at = setv(go(new_app(), "Knowledge Graph"))
    assert any("No relationships extracted yet" in m.value for m in at.markdown)
    at = go(_with_samples(new_app()), "Knowledge Graph")
    assert not at.exception, at.exception
    assert metric(at, "Entities").value != "0" and metric(at, "Relationships").value != "0"
    setv(at, kg_preds=["owns"])
    assert not at.exception, at.exception


def test_history_saves_opens_and_deletes_conversations():
    at = new_app()
    ask(at, "How do I update the firmware?")
    at = go(at, "Conversation History")
    open_btn = next(b for b in at.button if b.key and b.key.startswith("open_"))
    at.session_state["messages"] = []
    open_btn.click().run()
    assert at.session_state["messages"][0]["content"] == "How do I update the firmware?"
    assert next(r for r in at.radio if r.key == "nav").value == "AI Chat"
    go(at, "Conversation History")
    next(b for b in at.button if b.key and b.key.startswith("hdel_")).click().run()
    assert any("No saved conversations" in m.value for m in at.markdown)


def test_history_survives_a_refresh_via_the_session_id_in_the_url():
    at = new_app()
    ask(at, "How do I update the firmware?")
    sid = at.session_state["sid"]
    from streamlit.testing.v1 import AppTest
    from ui_helpers import APP
    again = AppTest.from_file(APP, default_timeout=60)
    again.query_params["sid"] = sid
    again.run()
    go(again, "Conversation History")
    assert any(b.key and b.key.startswith("open_") for b in again.button)


def test_regenerate_and_clear_conversation():
    at = new_app()
    ask(at, "How do I update the firmware?")
    next(b for b in at.button if b.key == "regen_v1").click().run()
    assert [m["role"] for m in at.session_state["messages"]] == ["user", "assistant"]
    next(b for b in at.button if b.key == "clear_v1").click().run()
    assert at.session_state["messages"] == []
    go(at, "Conversation History")
    assert any("No saved conversations" in m.value for m in at.markdown)


def test_settings_validate_apply_to_retrieval_and_persist():
    at = go(new_app(), "Settings")
    assert not any(b.key == "save_settings" and b.disabled for b in at.button)
    setv(at, top_k=2, s_w_bm25=2.5, s_sources=["manual"])
    next(b for b in at.button if b.key == "save_settings").click().run()
    assert at.session_state["settings"].top_k == 2 and at.session_state["settings"].source_types == ("manual",)
    ask(at, "How do I update the firmware?")
    assert len(at.session_state["last_result"].hits) <= 2
    assert {h.chunk.source_type for h in at.session_state["last_result"].hits} == {"manual"}
    setv(at, s_w_dense=0.0, s_w_bm25=0.0)
    go(at, "Settings")
    assert next(b for b in at.button if b.key == "save_settings").disabled and any("weight" in e.value for e in at.error)


def test_settings_page_exposes_no_secrets_and_rerank_is_disabled():
    at = go(new_app(), "Settings")
    assert next(c for c in at.checkbox if c.key == "s_rerank").disabled
    text = " ".join(m.value for m in at.markdown).lower()
    assert "api key" not in text.replace("api keys, ", "x") or "administrator" in text
    assert not any("passcode" in (t.key or "") for t in at.text_input)


def test_theme_switch_changes_the_injected_css_and_persists_in_settings():
    at = new_app()
    css = lambda: " ".join(m.value for m in at.markdown if "--kai-bg" in m.value)
    assert "#f6f7fb" in css()
    next(r for r in at.radio if r.key == "theme").set_value("dark").run()
    assert "#0e1220" in css() and at.session_state["s_theme"] == "dark"
    go(at, "Settings")
    next(b for b in at.button if b.key == "save_settings").click().run()
    assert at.session_state["settings"].theme == "dark"


def test_sidebar_shows_mode_knowledge_base_and_indexed_count():
    at = new_app()
    side = " ".join(m.value for m in at.sidebar.markdown)
    assert "Hybrid RAG" in side and "Indexed documents" in side


@pytest.mark.parametrize("page", ["Document Library", "Knowledge Graph", "Settings"])
def test_developer_only_controls_are_not_on_customer_pages(page):
    at = go(new_app(), page)
    assert not any(b.key in ("dev_login", "run_golden") for b in at.button) and not any(c.key == "include_internal" for c in at.checkbox)


def test_hi_gets_a_greeting_not_an_escalation_and_a_real_question_still_works():
    at = new_app()
    ask(at, "hi")
    msgs = at.session_state["messages"]
    assert [m["role"] for m in msgs] == ["user", "assistant"] and msgs[1]["smalltalk"] and "human" not in msgs[1]["content"].lower().split("pass you")[0]
    assert not at.session_state["query_log"]                                  # not counted as a retrieval query
    ask(at, "How do I update the firmware?")
    assert at.session_state["messages"][-1]["citations"] and not at.session_state["messages"][-1].get("smalltalk")
