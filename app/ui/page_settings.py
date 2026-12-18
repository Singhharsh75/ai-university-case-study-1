"""Settings page: validated, persisted per session. Credentials and infrastructure are administrator-only and never shown."""

from __future__ import annotations

import os

import streamlit as st

from hybrid_rag.corpus import SOURCE_TYPES
from hybrid_rag.llm import DEFAULT_FALLBACK_MODEL, DEFAULT_PRIMARY_MODEL
from workspace.modes import MODE_INFO, MODE_ORDER
from workspace.settings import THEMES, UserSettings

from . import components as ui
from .state import is_authed, settings_store


def _sync_theme() -> None:
    st.session_state["theme"] = st.session_state["s_theme"]


def _reset() -> None:
    d = UserSettings()
    ss = st.session_state
    for key, value in (("top_k", d.top_k), ("min_dense_score", d.min_dense_score), ("max_tokens", d.max_tokens), ("s_w_dense", d.w_dense),
                       ("s_w_bm25", d.w_bm25), ("s_sources", []), ("s_mode", d.mode), ("rag_mode", d.mode), ("theme", d.theme), ("s_theme", d.theme)):
        ss[key] = value


def collect() -> UserSettings:
    ss = st.session_state
    return UserSettings(mode=ss.get("s_mode", "hybrid"), top_k=int(ss.get("top_k", 4)), min_dense_score=float(ss.get("min_dense_score", 0.6)),
                        w_dense=float(ss.get("s_w_dense", 1.0)), w_bm25=float(ss.get("s_w_bm25", 1.0)), source_types=tuple(ss.get("s_sources", ())),
                        max_tokens=int(ss.get("max_tokens", 400)), theme=ss.get("theme", "light"))


def render() -> None:
    ui.hero("Settings", "Tune retrieval and appearance. Changes apply immediately; Save keeps them for your next visit.")
    a, b = st.columns(2)
    with a:
        st.subheader("Retrieval")
        st.radio("Default RAG mode", MODE_ORDER, key="s_mode", format_func=lambda k: MODE_INFO[k].label, horizontal=True,
                 help="The mode used when you open the app. You can switch at any time in AI Chat.")
        st.slider("Top-K (chunks retrieved)", 1, 10, key="top_k")
        st.slider("Similarity threshold", 0.0, 1.0, step=0.01, key="min_dense_score",
                  help="Cosine score a question needs to be answered when no keyword matches. Higher refuses more. Untuned placeholder: see docs/design.md.")
        st.multiselect("Document types to search", SOURCE_TYPES, key="s_sources", help="Empty means all types. Uploaded files are indexed as 'wiki'.")
    with b:
        st.subheader("Hybrid weights and reranking")
        st.slider("Semantic (dense) weight", 0.0, 5.0, step=0.1, key="s_w_dense", help="1.0 / 1.0 is standard Reciprocal Rank Fusion, the tuned default.")
        st.slider("Keyword (BM25) weight", 0.0, 5.0, step=0.1, key="s_w_bm25")
        if st.session_state.get("s_w_dense", 1.0) == 0 and st.session_state.get("s_w_bm25", 1.0) == 0:
            st.error("At least one weight must be above 0.")
        st.checkbox("Reranking", False, disabled=True, key="s_rerank", help="No reranker is installed in this deployment, so this stays off. See docs/ui_workspace.md.")
        st.subheader("Answers and appearance")
        st.slider("Response length (max tokens)", 50, 800, step=50, key="max_tokens", help="Applies to model-written answers. Extractive answers quote the source.")
        st.radio("Theme", THEMES, key="s_theme", horizontal=True, format_func=str.capitalize, on_change=_sync_theme)

    st.subheader("Answers and models")
    st.radio("Answer style", ["LLM", "Extractive"], key="answer_mode", horizontal=True,
             format_func=lambda m: "Written by the model from the retrieved sources" if m == "LLM" else "Quoted directly from the documents",
             help="Model answers read better and still cite every source. If the model is unavailable the app falls back to quoting. Applies to this session.")
    mode = st.session_state.get("answer_mode", "Extractive")
    if mode == "LLM":
        st.caption(f"Primary {os.getenv('LLM_PRIMARY_MODEL', DEFAULT_PRIMARY_MODEL)} · fallback {os.getenv('LLM_FALLBACK_MODEL', DEFAULT_FALLBACK_MODEL)}")
    else:
        st.caption("Answers quote the retrieved documents; no model is called. Model choice, API keys and budgets are managed by the administrator in the server environment"
                   + (" and in the Developer page." if is_authed() else "."))

    s = collect()
    errs = s.validate()
    for e in errs:
        st.error(e)
    c1, c2 = st.columns([1, 1])
    if c1.button("Save settings", type="primary", icon=":material/save:", disabled=bool(errs), key="save_settings", width="stretch"):
        problems = settings_store().save(s)
        if problems:
            st.error("; ".join(problems))
        else:
            st.session_state["settings"] = s
            st.toast("Settings saved.", icon=":material/check_circle:")
    c2.button("Reset to defaults", icon=":material/restart_alt:", key="reset_settings", on_click=_reset, width="stretch")
