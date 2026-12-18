"""Document Library: upload (validated server-side), list, search, filter, paginate, delete, reprocess."""

from __future__ import annotations

import streamlit as st

from workspace.store import ALLOWED_EXT, STATUSES, UploadError, human_size

from . import components as ui
from .state import current_kb, doc_store, is_authed

PAGE_SIZE = 8


def _go_chat() -> None:
    st.session_state["kb_pick"] = "uploads"
    st.session_state["nav"] = "AI Chat"


def render() -> None:
    store = doc_store()
    lim = store.limits
    ui.hero("Document Library", "Upload documents, watch them being indexed, and search them with any retrieval mode.")

    used, quota = store.storage_used(), lim.quota_bytes
    c1, c2, c3 = st.columns(3)
    recs_all = store.records()
    c1.metric("Documents", len(recs_all), help="In your session. Other users' files are not shown.")
    c2.metric("Storage used (all users)", human_size(used), help=f"Quota {human_size(quota)} of original files across the server.")
    c3.metric("Largest file allowed", human_size(lim.max_file_bytes))
    st.progress(min(used / quota, 1.0), text=f"{used / quota:.1%} of the {human_size(quota)} quota")

    st.subheader("Upload")
    gen = st.session_state.setdefault("uploader_gen", 0)
    with st.form(f"upload_form_{gen}", clear_on_submit=False):
        files = st.file_uploader("Drag and drop files here", accept_multiple_files=True, type=[e.lstrip(".") for e in ALLOWED_EXT], key=f"uploader_{gen}",
                                 help=f"Supported: {', '.join(ALLOWED_EXT)}. PDF needs the optional pypdf package. Limit {human_size(lim.max_file_bytes)} per file.")
        internal = st.checkbox("Mark as internal (hidden from customers)", False, key="upload_internal") if is_authed() else False
        submitted = st.form_submit_button("Upload and index", type="primary", icon=":material/upload:")
    if submitted:
        if not files:
            st.warning("Choose at least one file first.")
        else:
            ok = 0
            for f in files:
                try:
                    rec = store.save_stream(f.name, f, f.size, access="internal" if internal else "public")
                    store.submit(rec.id)
                    ok += 1
                except UploadError as e:
                    st.error(str(e), icon=":material/error:")
            if ok:
                st.toast(f"{ok} file(s) uploaded. Indexing started.", icon=":material/check_circle:")
                st.session_state["uploader_gen"] = gen + 1
                st.rerun()

    left, right = st.columns([3, 2])
    with left:
        if st.button("Load sample documents", icon=":material/science:", key="load_samples",
                     help="Two small synthetic files with company and product relationships, for trying GraphRAG."):
            added, skipped = store.add_samples()
            for r in added:
                store.submit(r.id)
            if added:
                st.toast(f"Loaded {len(added)} sample document(s).", icon=":material/check_circle:")
                st.rerun()
            elif skipped:
                st.info("The sample documents are already in your library.")
    right.button("Chat with my documents", icon=":material/chat:", key="chat_with_docs", on_click=_go_chat, disabled=not any(r.status == "indexed" for r in recs_all), width="stretch")

    st.subheader("Your documents")
    if not recs_all:
        ui.empty_state(":material/folder_open:", "Nothing here yet", "Upload a file above, or load the sample documents to see how indexing, search and the knowledge graph work.")
        return

    f1, f2, f3 = st.columns([3, 2, 2])
    query = f1.text_input("Search documents", key="lib_search", placeholder="File name contains...", label_visibility="collapsed")
    status = f2.selectbox("Status", ["All"] + [s.capitalize() for s in STATUSES], key="lib_status", label_visibility="collapsed")
    kind = f3.selectbox("Type", ["All types"] + list(ALLOWED_EXT), key="lib_ext", label_visibility="collapsed")

    def table() -> None:
        recs = store.records()
        rows = [r for r in recs if query.casefold() in r.name.casefold() and (status == "All" or r.status == status.lower()) and (kind == "All types" or r.ext == kind)]
        rows.sort(key=lambda r: r.uploaded_at, reverse=True)
        pages = max(1, -(-len(rows) // PAGE_SIZE))
        page = min(st.session_state.get("lib_page", 1), pages)
        if pages > 1:
            page = st.number_input("Page", 1, pages, page, key="lib_page", help=f"{len(rows)} documents, {PAGE_SIZE} per page")
        if not rows:
            st.info("No documents match these filters.")
        for r in rows[(page - 1) * PAGE_SIZE: page * PAGE_SIZE]:
            with st.container(border=True):
                a, b, c, d = st.columns([4, 2, 3, 2])
                a.markdown(f"**{r.name}**  \n{ui.badge('v' + r.version)} {ui.badge('internal', 'kai-warn') if r.access == 'internal' else ''}", unsafe_allow_html=True)
                b.caption(f"{human_size(r.size)}  \n{r.uploaded_at}")
                c.markdown(ui.status_badge(r.status), unsafe_allow_html=True)
                if r.status == "processing":
                    c.progress(r.progress, text="indexing")
                elif r.status == "indexed":
                    c.caption(f"{r.chunks} chunks" + (f" · {r.pages} pages" if r.pages else "") + (f" · {r.quarantined} quarantined" if r.quarantined else ""))
                elif r.status == "failed":
                    c.caption(r.error)
                with d:
                    x, y = st.columns(2)
                    x.button("", key=f"re_{r.id}", icon=":material/refresh:", help="Reprocess", disabled=r.status == "processing", on_click=store.reprocess, args=(r.id,))
                    y.button("", key=f"del_{r.id}", icon=":material/delete:", help="Delete", on_click=store.delete, args=(r.id,))
                if r.quarantined:
                    st.warning(f"{r.quarantined} chunk(s) contain instruction-like text and are excluded from search.")

    if store.busy():                                                   # poll while something is indexing, then stop
        @st.fragment(run_every=2)
        def live() -> None:
            table()
            if not store.busy():
                st.rerun()
        live()
    else:
        table()
