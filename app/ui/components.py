"""Reusable presentational components. They render data they are given and compute nothing about retrieval."""

from __future__ import annotations

import html

import streamlit as st

from workspace.modes import MODE_INFO, MODE_ORDER

STATUS_STYLE = {"indexed": ("kai-ok", "Indexed"), "processing": ("kai-warn", "Processing"), "uploaded": ("kai-warn", "Queued"), "failed": ("kai-bad", "Failed")}


def hero(title: str, subtitle: str) -> None:
    st.markdown(f'<div class="kai-hero"><h1>{html.escape(title)}</h1><div class="kai-sub">{html.escape(subtitle)}</div></div>', unsafe_allow_html=True)


def badge(text: str, cls: str = "") -> str:
    return f'<span class="kai-badge {cls}">{html.escape(text)}</span>'


def status_badge(status: str) -> str:
    cls, label = STATUS_STYLE.get(status, ("", status))
    return badge(label, cls)


def empty_state(icon: str, title: str, body: str) -> None:
    with st.container(border=True):
        st.markdown(f'<span class="kai-card-marker"></span>', unsafe_allow_html=True)
        st.markdown(f"### {icon} {title}")
        st.write(body)


def mode_cards(current: str, on_pick) -> None:
    """Three selectable cards. The selected one is outlined and its button reads 'Selected'."""
    for col, key in zip(st.columns(len(MODE_ORDER)), MODE_ORDER):
        info, selected = MODE_INFO[key], key == current
        with col.container(border=True):
            st.markdown('<span class="kai-card-marker"></span>' + ('<span class="kai-selected"></span>' if selected else ""), unsafe_allow_html=True)
            st.markdown(f"#### {info.icon} {info.label}")
            st.write(info.blurb)
            st.caption(info.caveat)
            st.button("Selected" if selected else "Use this mode", key=f"pick_{key}", type="primary" if selected else "secondary",
                      disabled=selected, on_click=on_pick, args=(key,), width="stretch")


def source_cards(citations: list[dict]) -> None:
    """One expander per source the retrieval returned. Page and excerpt appear only when they were captured."""
    if not citations:
        return
    st.markdown(f"**Sources used** ({len(citations)})")
    for c in citations:
        name = c.get("file") or c.get("doc_id", "source")
        bits = [f"{c['n']}. {name}"]
        if c.get("page"):
            bits.append(f"Page {c['page']}")
        if c.get("section") and not c.get("page"):
            bits.append(f"Section: {c['section']}")
        with st.expander(" · ".join(bits)):
            st.caption(f"{c.get('source_type', '')} · version {c.get('version', '?')} · reference {c.get('chunk_id', c.get('doc_id', ''))}")
            if c.get("excerpt"):
                st.markdown(f'<div class="kai-excerpt">{html.escape(c["excerpt"])}</div>', unsafe_allow_html=True)


def trace_panel(t: dict) -> None:
    """'How was this answer generated?' Shows only what was captured for this answer."""
    with st.expander("How was this answer generated?"):
        cols = st.columns(4)
        cols[0].metric("Strategy", t["strategy"])
        cols[1].metric("Chunks / documents", f"{t['chunks']} / {t['documents']}")
        cols[2].metric("Top-K", t["top_k"])
        cols[3].metric("Time", f"{t['total_ms']} ms", help=f"Retrieval {t['retrieval_ms']} ms")
        line = f"Model: {t['model']} · Reranking: {t['reranking']}"
        if t.get("tokens"):
            line += f" · Tokens: {t['tokens']['in']} in / {t['tokens']['out']} out"
        if t.get("answer_cache_hit"):
            line += " · answered from cache"
        st.caption(line)
        if t["abstained"]:
            st.warning(f"No answer: {t['reason']}")
        a = t.get("answerability")
        if a:
            if a["stage"] in ("unavailable", "unparseable"):
                st.warning(f"Answerability check could not decide ({a['stage']}: {a['error']}); the retrieval decision stands.")
            else:
                how = "skipped by the cross-encoder fast path" if a["stage"] == "fast" else f"judge said {a['verdict'] or 'YES/NO'} in {a['ms']:.0f} ms, ${a['cost_usd']:.5f}"
                st.caption(f"Answerability check: {'answerable' if a['answerable'] else 'not answerable'} ({how}"
                           + (f", relevance {a['ce_score']}" if a.get("ce_score") is not None else "") + ")")
        if t.get("dense_top") or t.get("bm25_top"):
            a, b = st.columns(2)
            if t.get("dense_top"):
                a.markdown("**Semantic (dense) results**")
                a.dataframe([{"chunk": c, "cosine": s} for c, s in t["dense_top"]], hide_index=True, width="stretch")
            if t.get("bm25_top"):
                b.markdown("**Keyword (BM25) results**")
                b.dataframe([{"chunk": c, "bm25": s} for c, s in t["bm25_top"]], hide_index=True, width="stretch")
        if t.get("fusion"):
            st.caption(f"Fusion: {t['fusion']}")
        g = t.get("graph")
        if g:
            if g["fallback_or_rollback"]:
                st.info(f"Served by {g['served_by']}: {g['fallback_or_rollback']}")
            st.markdown("**Matched entities:** " + (", ".join(g["matched_entities"]) or "none"))
            if g["relationship_paths"]:
                st.markdown("**Traversed relationships**")
                for p in g["relationship_paths"]:
                    st.markdown(f"- {p['text']}")
                    with st.expander("Evidence for each link", expanded=False):
                        for e in p["edges"]:
                            st.caption(f"{e['from']} —{e['relation']}→ {e['to']}: “{e['sentence']}” ({e['doc']}, {e['section']})")
            if g["reference_hops"]:
                st.markdown("**Reference hops:** " + " | ".join(f"hop{h['hop']} {h['code']}: {h['source']} → {h['target']}" for h in g["reference_hops"]))
            if g["relation_chunks_added"]:
                st.caption("Evidence chunks added by relationship paths: " + ", ".join(g["relation_chunks_added"]))
        if t["final"]:
            st.markdown("**Final selected sources**")
            st.dataframe([{"chunk": f["chunk"], "section": f["section"], "score": f["score"], "keyword": f["keyword"], "semantic": f["semantic"],
                           "via": ", ".join(f["via"])} for f in t["final"]], hide_index=True, width="stretch")
