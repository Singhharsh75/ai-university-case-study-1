"""Session state, stores, retriever construction and configuration shared by every page."""

from __future__ import annotations

import dataclasses
import os
from pathlib import Path

import streamlit as st

from graph_rag import GraphConfig, PipelineRouter, RoutedRetriever, build_graph_retriever
from hybrid_rag import RetrieverConfig
from hybrid_rag.cache import MODES as CACHE_MODES, CacheContext, ResponseCache, make_llm_verifier
from hybrid_rag.data import DATA_DIR, load_documents, load_graph_questions, load_kb_documents
from hybrid_rag.index import SentenceTransformerEmbedder
from hybrid_rag.llm import DEFAULT_FALLBACK_MODEL, DEFAULT_PRIMARY_MODEL, PROMPT_VERSION
from hybrid_rag.retriever import HybridRetriever
from hybrid_rag.security import BudgetTracker, AttemptLimiter, Guard, SecurityContext
from workspace.conversations import ConversationStore, new_id, valid_id
from workspace.modes import GRAPH, HYBRID, MODE_PIPE, STANDARD, StandardRetriever
from workspace.relations import RelationGraph, RelationRetriever
from workspace.settings import SettingsStore, UserSettings
from workspace.store import DocumentStore

DEFAULTS = RetrieverConfig()
GDEFAULTS = GraphConfig()
KB_LABELS = {"vault": "Support vault (default)", "graph_kb": "Nimbus Edge graph demo knowledge base (docs/knowledge_base)"}
KB_NAMES = {"vault": "Support vault", "uploads": "My documents", "graph_kb": "Nimbus Edge demo"}
PAGES = ("AI Chat", "Document Library", "Knowledge Graph", "Evaluation", "Conversation History", "Settings")
DEV_PAGE = "Developer"

SUGGESTIONS = [
    "How do I reset my X1 router?", "What does error E-1042 mean?", "My Wi-Fi keeps dropping, what can I do?", "How do I update the firmware?",
    "How do I fix a paper jam on my P2 printer?", "How do I return a product?", "I forgot my portal password", "What does error P-40 mean?",
]

# Widget keys that must survive a page change. Streamlit drops the state of widgets that are not rendered in a run, and the
# retrieval settings live in widgets on the Settings and Developer pages while the chat page reads them.
KEEP_KEYS = ("top_k", "rrf_k", "min_dense_score", "latest_only", "include_internal", "w_code", "w_prod", "max_injected", "max_ref_injected", "w_ref",
             "enrich_mode", "rollback_v1", "sim_graph_fail", "answer_mode", "force_outage", "use_router", "answerability_check", "temperature", "max_tokens", "stream_llm",
             "cache_enabled", "cache_mode", "cache_sim", "cache_floor", "cache_ttl_h", "kb_choice", "obs_pipeline", "compare_q",
             "s_w_dense", "s_w_bm25", "s_sources", "s_mode", "s_theme", "theme", "kb_pick", "rag_mode")


def default_answer_mode() -> str:
    """LLM answers (written from the retrieved chunks, with citations) when a key is configured, else quoted extractive answers.
    DEFAULT_ANSWER_MODE=Extractive|LLM overrides. If the model fails at run time the answer degrades to extractive and says so."""
    forced = os.getenv("DEFAULT_ANSWER_MODE", "").strip()
    if forced in ("Extractive", "LLM"):
        return forced
    return "LLM" if os.getenv("OPENROUTER_API_KEY") else "Extractive"


def workspace_dir() -> Path:
    return Path(os.getenv("WORKSPACE_DIR") or DATA_DIR)


def K(name: str, pipe: str = "v1") -> str:
    """Session-state key for a pipeline. v1 keeps the original un-prefixed names."""
    return name if pipe == "v1" else f"{pipe}_{name}"


# ---- security ---------------------------------------------------------------------------------------------------
def dev_passcode() -> str:
    return os.getenv("DEV_PASSCODE", "")


def is_authed() -> bool:
    return bool(dev_passcode()) and bool(st.session_state.get("dev_authed", False))


@st.cache_resource
def get_shared_budget() -> BudgetTracker:
    return BudgetTracker(float(os.getenv("LLM_DAILY_BUDGET_USD", "1.0")))


@st.cache_resource
def get_global_limiter() -> AttemptLimiter:
    return AttemptLimiter(max_attempts=20, window_s=300.0, lockout_s=300.0)


def get_guard() -> Guard:
    if "guard" not in st.session_state:
        st.session_state["guard"] = Guard(rate_limit=int(os.getenv("RATE_LIMIT_PER_MIN", "10")), budget=get_shared_budget())
    return st.session_state["guard"]


# ---- session, stores and settings -------------------------------------------------------------------------------
def bootstrap() -> None:
    """Runs first on every rerun: session id (kept in the URL so a refresh keeps conversations), persisted settings, keep-alive."""
    ss = st.session_state
    if "sid" not in ss:
        sid = st.query_params.get("sid")
        ss["sid"] = sid if valid_id(sid) else new_id()
    if st.query_params.get("sid") != ss["sid"]:
        st.query_params["sid"] = ss["sid"]
    if "settings" not in ss:
        s = SettingsStore(workspace_dir() / "sessions", ss["sid"]).load()
        ss["settings"] = s
        theme = s.theme
        if not (workspace_dir() / "sessions" / ss["sid"] / "settings.json").exists():
            try:
                theme = "dark" if st.context.theme.type == "dark" else "light"     # first visit: follow the browser's theme
            except Exception:
                pass
        for key, value in (("top_k", s.top_k), ("min_dense_score", s.min_dense_score), ("max_tokens", s.max_tokens), ("s_w_dense", s.w_dense),
                           ("s_w_bm25", s.w_bm25), ("s_sources", list(s.source_types)), ("s_mode", s.mode), ("rag_mode", s.mode),
                           ("theme", theme), ("s_theme", theme), ("answer_mode", default_answer_mode())):
            ss.setdefault(key, value)
    for key in KEEP_KEYS:
        if key in ss:
            ss[key] = ss[key]
    for pipe in MODE_PIPE.values():
        for name, default in (("messages", []), ("latencies_ms", []), ("last_result", None), ("last_completion", None),
                              ("last_llm_error", ""), ("query_log", []), ("last_served", None), ("conv_id", None)):
            ss.setdefault(K(name, pipe), list(default) if isinstance(default, list) else default)


def doc_store() -> DocumentStore:
    return DocumentStore(workspace_dir() / "uploads", st.session_state["sid"])


def conv_store() -> ConversationStore:
    return ConversationStore(workspace_dir() / "sessions", st.session_state["sid"])


def settings_store() -> SettingsStore:
    return SettingsStore(workspace_dir() / "sessions", st.session_state["sid"])


def theme() -> str:
    return st.session_state.get("theme", "light")


# ---- knowledge bases and retrievers -------------------------------------------------------------------------------
def current_kb() -> str:
    """'graph_kb' only for an authenticated developer; 'uploads' when the user picked their own documents and has some; else the vault."""
    ss = st.session_state
    if is_authed() and ss.get("kb_choice") == KB_LABELS["graph_kb"]:
        return "graph_kb"
    if ss.get("kb_pick") == "uploads":
        return "uploads"
    return "vault"


def _key(kb: str) -> tuple[str, tuple]:
    return (st.session_state["sid"], doc_store().fingerprint()) if kb == "uploads" else ("", ())


@st.cache_resource(max_entries=8)
def _base(kb: str, sid: str, fp: tuple) -> HybridRetriever:
    if kb == "uploads":
        return HybridRetriever(DocumentStore(workspace_dir() / "uploads", sid).documents())
    return HybridRetriever(load_kb_documents() if kb == "graph_kb" else load_documents())


@st.cache_resource(max_entries=8)
def _graph(kb: str, sid: str, fp: tuple):
    return build_graph_retriever(hybrid=_base(kb, sid, fp))


@st.cache_resource(max_entries=8)
def _relations(kb: str, sid: str, fp: tuple) -> RelationGraph:
    return RelationGraph(_base(kb, sid, fp).chunks)


def get_base_retriever(kb: str = "vault") -> HybridRetriever:
    return _base(kb, *_key(kb))


def get_graph_retriever(kb: str = "vault"):
    return _graph(kb, *_key(kb))


def get_relation_graph(kb: str = "vault") -> RelationGraph:
    return _relations(kb, *_key(kb))


def suggestion_questions(kb: str) -> list[str]:
    if kb == "graph_kb":
        return [q["question"] for q in load_graph_questions() if q["kind"] in ("graph", "control")][:8]
    return SUGGESTIONS if kb == "vault" else []


# ---- configuration ----------------------------------------------------------------------------------------------
def current_config() -> RetrieverConfig:
    """Widget values feed the config, but the ACCESS TIER comes only from the security context: a customer session
    cannot reach internal documents even if the session state is tampered with."""
    ss = st.session_state
    ctx = SecurityContext("developer", bool(ss.get("include_internal"))) if is_authed() else SecurityContext()
    cfg = RetrieverConfig(
        top_k=ss.get("top_k", DEFAULTS.top_k), rrf_k=ss.get("rrf_k", DEFAULTS.rrf_k),
        min_dense_score=ss.get("min_dense_score", DEFAULTS.min_dense_score), latest_only=ss.get("latest_only", DEFAULTS.latest_only),
        w_dense=float(ss.get("s_w_dense", DEFAULTS.w_dense)), w_bm25=float(ss.get("s_w_bm25", DEFAULTS.w_bm25)),
        source_types=tuple(ss.get("s_sources", ())))
    return ctx.clamp(cfg)


def current_graph_config() -> GraphConfig:
    ss = st.session_state
    return GraphConfig(w_code=ss.get("w_code", GDEFAULTS.w_code), w_prod=ss.get("w_prod", GDEFAULTS.w_prod),
                       max_injected=ss.get("max_injected", GDEFAULTS.max_injected), w_ref=ss.get("w_ref", GDEFAULTS.w_ref),
                       max_ref_injected=ss.get("max_ref_injected", GDEFAULTS.max_ref_injected),
                       enrich_mode="llm" if str(ss.get("enrich_mode", "")).startswith("LLM") else "rule")


def router_for_ui() -> PipelineRouter:
    kb = current_kb()
    return PipelineRouter(get_base_retriever(kb), get_graph_retriever(kb)).with_config(current_config(), current_graph_config())


@st.cache_resource
def _gate():
    from hybrid_rag.answerability import build_gate
    return build_gate()


def answerability_default() -> bool:
    return os.getenv("ANSWERABILITY_CHECK", "on").strip().lower() not in ("off", "0", "false", "no")


def retriever_for(pipe: str):
    """The retriever behind a mode: 'std' dense only, 'v1' hybrid, 'v2' GraphRAG (reference hops, then entity relationship paths).
    In LLM answer mode the answerability gate wraps it (a model reads the passages and refuses if they lack the answer)."""
    r = _retriever_for(pipe)
    ss = st.session_state
    if ss.get("answer_mode", "Extractive") == "LLM" and ss.get("answerability_check", answerability_default()) and os.getenv("OPENROUTER_API_KEY"):
        from hybrid_rag.answerability import GatedRetriever
        return GatedRetriever(r, _gate())
    return r


def _retriever_for(pipe: str):
    kb, cfg = current_kb(), current_config()
    base = get_base_retriever(kb).with_config(cfg)
    if pipe == "std":
        return StandardRetriever(base)
    if pipe == "v1":
        return base
    routed = RoutedRetriever(router_for_ui(), "v2-graph", rolled_back=bool(st.session_state.get("rollback_v1")),
                             simulate_failure=bool(st.session_state.get("sim_graph_fail")))
    return RelationRetriever(routed, get_relation_graph(kb), base)


def evaluation_retriever(pipe: str):
    cfg = current_config()
    kb = current_kb()
    return get_base_retriever(kb).with_config(cfg) if pipe == "v1" else get_graph_retriever(kb).with_config(cfg, current_graph_config())


# ---- response cache ---------------------------------------------------------------------------------------------
@st.cache_resource
def _cache_holder() -> dict:
    return {"cache": None}


def cache_holder() -> dict:
    return _cache_holder()


def get_cache() -> ResponseCache:
    """One response cache for the whole server process, created on first use (loading the embedding model takes a few seconds)."""
    holder = _cache_holder()
    if holder["cache"] is None:
        try:
            embedder = SentenceTransformerEmbedder("sentence-transformers/all-MiniLM-L6-v2")
        except Exception:
            embedder = None
        terms = {w.casefold() for d in load_documents() + load_kb_documents() for w in d.metadata.get("product", "").split() if w.casefold() != "all"}
        holder["cache"] = ResponseCache(embedder=embedder, entity_terms=terms)
    return holder["cache"]


def current_cache_ctx(pipe: str):
    """CacheContext for this request, or None when caching is off, the answer mode is not LLM, or the knowledge base is user uploads
    (their content changes without any cache invalidation signal, so cached answers could go stale)."""
    ss = st.session_state
    if ss.get("answer_mode") != "LLM" or not ss.get("cache_enabled", True) or current_kb() == "uploads":
        return None
    cache = get_cache()
    cache.ttl_s = float(ss.get("cache_ttl_h", 24)) * 3600
    mode = ss.get("cache_mode", CACHE_MODES[2])
    if cache.embedder is None:
        mode = "Exact"
    key = (current_kb(), {"std": "standard", "v1": "v1-hybrid", "v2": "v2-graph"}[pipe], os.getenv("LLM_PRIMARY_MODEL", DEFAULT_PRIMARY_MODEL),
           os.getenv("LLM_FALLBACK_MODEL", DEFAULT_FALLBACK_MODEL), float(ss.get("temperature", 0.0)), int(ss.get("max_tokens", 400)),
           PROMPT_VERSION, current_config().allowed_access, current_config().source_types, current_config().w_dense, current_config().w_bm25)
    return CacheContext(cache, key, mode, float(ss.get("cache_sim", 0.90)), float(ss.get("cache_floor", 0.80)),
                        make_llm_verifier() if mode == "Semantic + LLM verify" else None)
