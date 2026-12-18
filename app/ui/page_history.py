"""Conversation History: saved conversations for this browser session. Open one to continue, or delete it."""

from __future__ import annotations

import streamlit as st

from workspace.modes import MODE_INFO, MODE_PIPE

from . import components as ui
from .state import K, KB_NAMES, conv_store


def _open(cid: str) -> None:
    conv = conv_store().load(cid)
    if not conv or conv["mode"] not in MODE_PIPE:
        return
    pipe = MODE_PIPE[conv["mode"]]
    st.session_state[K("messages", pipe)] = conv["messages"]
    st.session_state[K("conv_id", pipe)] = cid
    st.session_state["rag_mode"] = conv["mode"]
    if conv["kb"] == "uploads":
        st.session_state["kb_pick"] = "uploads"
    elif conv["kb"] == "vault":
        st.session_state["kb_pick"] = "vault"
    st.session_state["nav"] = "AI Chat"


def render() -> None:
    store = conv_store()
    ui.hero("Conversation History", "Pick up where you left off. Conversations are saved for this browser session.")
    items = store.list()
    if not items:
        ui.empty_state(":material/forum:", "No saved conversations", "Ask a question in AI Chat and the conversation appears here.")
        return
    query = st.text_input("Search conversations", key="hist_search", placeholder="Search by question...", label_visibility="collapsed")
    shown = [c for c in items if query.casefold() in c["title"].casefold()]
    st.caption(f"{len(shown)} of {len(items)} conversations")
    for c in shown:
        with st.container(border=True):
            a, b, d = st.columns([6, 2, 2])
            a.markdown(f"**{c['title']}**  \n{MODE_INFO[c['mode']].label} · {KB_NAMES.get(c['kb'], c['kb'])} · {c['turns']} question(s) · {c['updated']}")
            b.button("Open", key=f"open_{c['id']}", icon=":material/open_in_new:", on_click=_open, args=(c["id"],), width="stretch")
            d.button("Delete", key=f"hdel_{c['id']}", icon=":material/delete:", on_click=store.delete, args=(c["id"],), width="stretch")
    with st.expander("Delete all history"):
        if st.checkbox("I understand this cannot be undone", key="hist_confirm") and st.button("Delete all conversations", key="hist_delete_all", type="primary"):
            for c in items:
                store.delete(c["id"])
            st.toast("History deleted.", icon=":material/check_circle:")
            st.rerun()
