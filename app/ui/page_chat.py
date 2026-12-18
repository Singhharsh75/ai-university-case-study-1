"""AI Chat page: welcome screen with mode cards, adaptive suggestions, cited answers, transparency, history persistence."""

from __future__ import annotations

import streamlit as st

from hybrid_rag.llm import build_default_chain
from hybrid_rag.security import MAX_INPUT_CHARS, sanitize_output
from hybrid_rag.service import answer_question
from workspace.conversations import new_id
from workspace.modes import GRAPH, HYBRID, MODE_INFO, MODE_ORDER, MODE_PIPE, STANDARD
from workspace.smalltalk import smalltalk_reply
from workspace.suggestions import build_suggestions, empty_state as suggestion_empty_state, follow_ups
from workspace.trace import build_trace, enrich_citations

from . import components as ui
from .state import (K, KB_NAMES, conv_store, current_cache_ctx, current_config, current_kb, doc_store, get_base_retriever, get_cache,
                    get_guard, get_relation_graph, is_authed, retriever_for, suggestion_questions, cache_holder)


def _pick_mode(key: str) -> None:
    st.session_state["rag_mode"] = key


def _ask(pipe: str, text: str) -> None:
    st.session_state[K("pending_question", pipe)] = text


def _regenerate(pipe: str) -> None:
    msgs = st.session_state[K("messages", pipe)]
    if len(msgs) >= 2 and msgs[-1]["role"] == "assistant" and msgs[-2]["role"] == "user":
        question = msgs[-2]["content"]
        del msgs[-2:]
        st.session_state[K("pending_question", pipe)] = question
        st.session_state["bypass_cache"] = True            # a regenerated answer must be computed again, not replayed


def _new_conversation(pipe: str) -> None:
    st.session_state[K("messages", pipe)] = []
    st.session_state[K("conv_id", pipe)] = None


def _clear_conversation(pipe: str) -> None:
    cid = st.session_state.get(K("conv_id", pipe))
    if cid:
        conv_store().delete(cid)
    _new_conversation(pipe)


def _go(page: str) -> None:
    st.session_state["nav"] = page


def _render_message(m: dict, pipe: str, last: bool) -> None:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m["role"] != "assistant":
            return
        ui.source_cards(m.get("citations") or [])
        if m.get("llm_error"):
            st.warning(f"The language model was unavailable, so this answer quotes the documents directly. Reason: {m['llm_error']}", icon=":material/warning:")
        if m.get("cache"):
            st.caption(m["cache"])
        if m.get("served_by"):
            st.caption(f"served by {m['served_by']}" + (f" ({m['reason']})" if m.get("reason") else ""))
        if m.get("trace"):
            ui.trace_panel(m["trace"])
        with st.expander("Copy answer"):
            st.code(m["content"], language=None, wrap_lines=True)
        if last:
            st.button("Regenerate", key=f"regen_{pipe}", icon=":material/refresh:", on_click=_regenerate, args=(pipe,))
            if m.get("follow_ups"):
                st.caption("Suggested follow-up questions")
                for i, q in enumerate(m["follow_ups"]):
                    st.button(q, key=f"fu_{pipe}_{i}", on_click=_ask, args=(pipe, q))


def render() -> None:
    ss = st.session_state
    mode = ss.get("rag_mode", HYBRID)
    if mode not in MODE_ORDER:
        mode = ss["rag_mode"] = HYBRID
    pipe = MODE_PIPE[mode]
    kb = current_kb()
    cfg = current_config()
    hybrid = get_base_retriever(kb).with_config(cfg)
    messages = ss[K("messages", pipe)]

    if kb == "uploads" and not doc_store().fingerprint():
        ui.hero("Welcome to Knowledge AI", "Explore your documents using intelligent retrieval.")
        ui.empty_state(":material/upload_file:", "No searchable documents yet",
                       "You selected My documents, but nothing has been indexed. Upload files or load the samples in the Document Library.")
        st.button("Open Document Library", on_click=_go, args=("Document Library",), type="primary")
        return

    if not messages:
        ui.hero("Welcome to Knowledge AI", "Explore your documents using intelligent retrieval.")
        st.markdown("**Choose how to search**")
        ui.mode_cards(mode, _pick_mode)
        input_slot = st.container()        # the question box sits right under the cards instead of at the bottom of a long page
    else:
        input_slot = None
        top = st.columns([4, 1, 1])
        with top[0]:
            st.radio("Retrieval mode", MODE_ORDER, key="rag_mode", horizontal=True, format_func=lambda k: MODE_INFO[k].label, label_visibility="collapsed")
        top[1].button("New", key=f"new_{pipe}", icon=":material/add:", on_click=_new_conversation, args=(pipe,), help="Start a new conversation (this one stays in History)")
        top[2].button("Clear", key=f"clear_{pipe}", icon=":material/delete:", on_click=_clear_conversation, args=(pipe,), help="Delete this conversation")
    st.caption(f"{MODE_INFO[mode].label} · {KB_NAMES[kb]} · Answers come only from the documents, with sources. If it isn't documented, you are passed to a human agent.")
    if mode == GRAPH:
        if ss.get("rollback_v1"):
            st.info("GraphRAG is currently rolled back: answers are served by the Hybrid RAG (v1) pipeline.")
        if ss.get("sim_graph_fail"):
            st.warning("GraphRAG failure is being simulated: answers fall back to the Hybrid RAG (v1) pipeline.")

    for i, m in enumerate(messages):
        _render_message(m, pipe, last=i == len(messages) - 1)

    relations = get_relation_graph(kb) if mode == GRAPH else None
    suggestions = build_suggestions(mode, hybrid, relations, suggestion_questions(kb), limit=8)
    if not messages:
        st.markdown("**Try asking**")
        if suggestions:
            cols = st.columns(4)
            for i, text in enumerate(suggestions):
                cols[i % 4].button(text, key=f"sugg_{pipe}_{i}", on_click=_ask, args=(pipe, text), width="stretch")
        else:
            ui.empty_state(":material/lightbulb:", "No suggestions yet", suggestion_empty_state(mode, len(hybrid.allowed), kb))

    if input_slot is not None:
        with input_slot:
            typed = st.chat_input("Ask a question about your documents", max_chars=MAX_INPUT_CHARS, key=f"chat_{pipe}")
    else:
        typed = st.chat_input("Ask a question about your documents", max_chars=MAX_INPUT_CHARS, key=f"chat_{pipe}")
    question = typed or ss.pop(K("pending_question", pipe), None)
    if not question:
        return
    chat = smalltalk_reply(question, suggestions)
    if chat:        # greetings and thanks: no retrieval, no claim about the documents, so nothing to cite
        messages.append({"role": "user", "content": sanitize_output(question[:MAX_INPUT_CHARS]), "mode": mode})
        messages.append({"role": "assistant", "content": chat, "citations": [], "mode": mode, "smalltalk": True})
        if not ss[K("conv_id", pipe)]:
            ss[K("conv_id", pipe)] = new_id()
        conv_store().save(ss[K("conv_id", pipe)], mode, kb, messages)
        st.rerun()
    answer_mode = ss.get("answer_mode", "Extractive")
    bypass = ss.pop("bypass_cache", False)
    with st.spinner(f"Searching with {MODE_INFO[mode].label}..."):
        retriever = retriever_for(pipe)
        svc = answer_question(
            question, retriever=retriever, mode=answer_mode, chain=build_default_chain() if answer_mode == "LLM" else None,
            max_tokens=ss.get("max_tokens", 400), temperature=ss.get("temperature", 0.0),
            force_primary_failure=ss.get("force_outage", False), guard=get_guard(),
            cache_ctx=None if bypass else current_cache_ctx(pipe), stream=bool(ss.get("stream_llm")), use_router=bool(ss.get("use_router")))
    messages.append({"role": "user", "content": sanitize_output(svc.question), "mode": mode})
    if svc.blocked:   # refused before retrieval: show the reason, do not count it as a served query
        messages.append({"role": "assistant", "content": svc.blocked, "citations": [], "mode": mode})
        st.rerun()
    result, answer, completion, q = svc.result, svc.answer, svc.completion, svc.quality
    served = getattr(retriever, "last", None)
    ss[K("last_result", pipe)] = result
    ss[K("last_completion", pipe)] = completion
    ss[K("last_llm_error", pipe)] = answer.llm_error
    ss[K("last_served", pipe)] = served
    holder = cache_holder()
    if answer_mode == "LLM" and ss.get("cache_enabled", True) and holder["cache"] is not None and not result.abstained:
        holder["cache"].record_latency("hit" if answer.cache_hit else "miss", svc.total_ms)
    ss[K("latencies_ms", pipe)].append(svc.total_ms)
    ss[K("query_log", pipe)].append({
        "question": svc.question, "mode": answer_mode, "abstained": result.abstained, "escalated": answer.escalated,
        "retrieval_ms": svc.retrieval_ms, "total_ms": svc.total_ms, "pipeline": pipe,
        "served_by": served.served_by if served else ("standard" if pipe == "std" else "v1-hybrid"), "pipeline_fallback": bool(served and served.fallback_used),
        "route": svc.route.route if svc.route else "", "route_reasons": "; ".join(svc.route.reasons) if svc.route else "",
        "model": completion.model if completion else "", "used_fallback": bool(completion and completion.used_fallback),
        "tokens_in": completion.tokens_in if completion else 0, "tokens_out": completion.tokens_out if completion else 0,
        "cost_usd": (completion.cost_usd if completion else 0.0) + answer.verifier_cost + svc.gate_cost_usd,
        "cache_hit": answer.cache_hit, "cache_kind": answer.cache_kind, "saved_cost_usd": answer.cache_saved_usd,
        "ttft_ms": completion.ttft_ms if completion else None, "tokens_per_s": completion.tokens_per_s if completion else None,
        "best_bm25": result.best_bm25, "best_dense": result.best_dense, "coverage": result.coverage,
        "groundedness": q.groundedness if q else None, "citation_accuracy": q.citation_accuracy if q else None,
        "faithful": q.faithful if q else None, "unsupported": (q.unsupported_numbers + q.unsupported_codes) if q else [],
    })
    labels = {d.doc_id: d.metadata.get("filename") or d.doc_family for d in hybrid.documents}
    msg = {"role": "assistant", "content": answer.text, "mode": mode, "citations": enrich_citations(answer.citations, result.hits, labels),
           "trace": build_trace(mode, svc, served, cfg)}
    if answer.llm_error:
        msg["llm_error"] = answer.llm_error
    if not answer.escalated:
        msg["follow_ups"] = follow_ups(result.hits, hybrid, relations, svc.question)
    if answer.cache_hit:
        msg["cache"] = f"answered from cache ({answer.cache_kind}, similarity {answer.cache_similarity:.2f}, age {answer.cache_age_s:.0f}s)"
    if mode == GRAPH and served:
        msg.update(served_by=served.served_by, reason=served.reason)
    messages.append(msg)
    if not ss[K("conv_id", pipe)]:
        ss[K("conv_id", pipe)] = new_id()
    conv_store().save(ss[K("conv_id", pipe)], mode, kb, messages)
    st.rerun()
