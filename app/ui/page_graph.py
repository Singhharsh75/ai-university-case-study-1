"""Knowledge Graph page: entities, relationships, provenance, filtered exploration with a bounded visualisation."""

from __future__ import annotations

from collections import Counter

import streamlit as st

from workspace.relations import RelationGraph

from . import components as ui
from .state import KB_NAMES, current_config, current_kb, get_base_retriever, get_graph_retriever, get_relation_graph

MAX_LIST = 25


def neighbourhood(relations, key: str, depth: int):
    """Relations within `depth` undirected hops of entity `key`."""
    seen, frontier, keep = {key}, {key}, []
    for _ in range(depth):
        nxt = set()
        for r in relations:
            if r.subj in frontier or r.obj in frontier:
                if r not in keep:
                    keep.append(r)
                nxt |= {r.subj, r.obj} - seen
        seen |= nxt
        frontier = nxt
    return keep


def render() -> None:
    kb = current_kb()
    hybrid = get_base_retriever(kb).with_config(current_config())
    g: RelationGraph = get_relation_graph(kb)
    ui.hero("Knowledge Graph", "Entities and the relationships the documents state between them.")
    st.caption(f"Knowledge base: {KB_NAMES[kb]}. Only relationships from documents you may read are shown.")
    visible = g.visible(set(hybrid.allowed))
    stats = g.stats(set(hybrid.allowed))

    with st.expander("Identifier reference graph (error codes, articles, tickets, parts)"):
        st.json(get_graph_retriever(kb).graph.stats(), expanded=False)
        st.caption("This second graph links documents through explicit identifiers such as KB-0207 or PN-1220. GraphRAG follows it as well.")

    if not visible:
        n = len(hybrid.allowed)
        ui.empty_state(":material/hub:", "No relationships extracted yet",
                       ("There are no searchable documents in this knowledge base. " if n == 0 else
                        f"{n} chunks are indexed, but none states a relationship in a form the extractor recognises. ")
                       + "Relationships are found where a sentence names two entities and a verb such as acquired, owns, depends on, partners with, "
                         "supplies, is part of or reports to (for example “Company A acquired Company B.”). The graph is built automatically when documents are "
                         "indexed. Upload documents in the Document Library, or load the sample documents, then choose My documents in the sidebar.")
        return

    m = st.columns(4)
    m[0].metric("Entities", stats["entities"])
    m[1].metric("Relationships", stats["relations"])
    m[2].metric("Source documents", stats["documents"])
    m[3].metric("Relationship types", len(stats["predicates"]))

    f1, f2, f3 = st.columns([3, 2, 2])
    search = f1.text_input("Search entities", key="kg_search", placeholder="Entity name...")
    cats = f2.multiselect("Entity category", sorted(stats["categories"]), key="kg_cats", help="A heuristic label for filtering, not used to decide what is retrieved.")
    preds = f3.multiselect("Relationship", sorted(stats["predicates"]), key="kg_preds")

    rels = [r for r in visible if (not preds or r.pred in preds) and (not cats or (g.entities[r.subj].category in cats or g.entities[r.obj].category in cats))]
    if search:
        s = search.casefold()
        rels = [r for r in rels if s in g.label(r.subj).casefold() or s in g.label(r.obj).casefold()]
    degree = Counter(k for r in rels for k in (r.subj, r.obj))
    focus_options = ["(none)"] + [g.label(k) for k, _ in degree.most_common(MAX_LIST * 2)]
    e1, e2, e3 = st.columns([3, 2, 2])
    focus = e1.selectbox("Focus on an entity", focus_options, key="kg_focus", help="Show only what is within a few hops of one entity.")
    depth = e2.slider("Hops from focus", 1, 3, 2, key="kg_depth")
    limit = e3.slider("Max nodes drawn", 10, 80, 30, 5, key="kg_limit", help="Large graphs stay readable by drawing the best-connected entities first.")
    if focus != "(none)":
        fk = next(k for k in degree if g.label(k) == focus)
        rels = neighbourhood(rels, fk, depth)
        degree = Counter(k for r in rels for k in (r.subj, r.obj))
    else:
        fk = None
    if not rels:
        st.info("Nothing matches these filters. Clear a filter to see more.")
        return
    if len(degree) > limit:
        st.caption(f"Showing the {limit} best-connected of {len(degree)} entities in the drawing. The lists below are complete.")
    st.graphviz_chart(g.to_dot(rels, max_nodes=limit, highlight={fk} if fk else None), width="stretch")
    st.caption("Blue = organisation, green = product, amber = component, purple = person, grey = other (heuristic categories).")

    st.subheader(f"Entities ({len(degree)})")
    for key, d in degree.most_common(MAX_LIST):
        e = g.entities[key]
        mine = [r for r in rels if key in (r.subj, r.obj)]
        with st.expander(f"{e.name} · {e.category} · {d} link(s)"):
            if len(e.aliases) > 1:
                st.caption("Also written as: " + ", ".join(sorted(e.aliases - {e.name})))
            st.dataframe([{"from": g.label(r.subj), "relationship": r.pred, "to": g.label(r.obj), "document": r.doc_id, "section": r.section} for r in mine],
                         hide_index=True, width="stretch")
            st.markdown("**Source text**")
            for r in mine[:6]:
                st.caption(f"“{r.sentence}” ({r.doc_id}, {r.section})")
            st.caption("Connected entities: " + ", ".join(sorted({g.label(r.obj if r.subj == key else r.subj) for r in mine})))
    if len(degree) > MAX_LIST:
        st.caption(f"{len(degree) - MAX_LIST} more entities. Use search or a filter to find them.")
