"""Contextual prompt suggestions. Every suggestion is built from something that exists in the active knowledge base (a real
document, section, identifier or graph entity), so a click never asks about data that is not there. With nothing to build
from, the caller shows an empty state instead of generic prompts."""

from __future__ import annotations

from collections import Counter

from hybrid_rag.retriever import _CODE

from .modes import GRAPH, HYBRID, STANDARD
from .relations import OWNERSHIP, RelationGraph


def _doc_labels(hybrid) -> dict[str, str]:
    """doc_id -> a name a person would recognise: the uploaded file name, else the document family."""
    return {d.doc_id: d.metadata.get("filename") or d.doc_family for d in hybrid.documents}


def build_suggestions(mode: str, hybrid, relations: RelationGraph | None, base_questions: list[str] | None = None, limit: int = 6) -> list[str]:
    chunks = [hybrid.chunks[i] for i in sorted(hybrid.allowed)]
    if not chunks:
        return []
    labels = _doc_labels(hybrid)
    out: list[str] = list(base_questions or [])[:limit] if mode in (STANDARD, HYBRID) else []
    docs = list(dict.fromkeys(labels.get(c.doc_id, c.doc_family) for c in chunks))
    uploaded = any(d.metadata.get("upload_id") for d in hybrid.documents)
    sections = {}
    for c in chunks:
        if c.section not in ("intro", "resolution") and not c.section.lower().startswith("part "):
            sections.setdefault(labels.get(c.doc_id, c.doc_family), []).append(c.section)

    if mode == STANDARD and uploaded:
        out += [f"Summarize {docs[0]}", f"Explain the main concepts in {docs[0]}"]
        sec = next(iter(sections.values()), [])
        out += [f"Find the section about {s}" for s in sec[:2]]
    elif mode == HYBRID and uploaded:
        codes = Counter(m.upper() for c in chunks for m in _CODE.findall(c.text))
        out += [f"Find references to {code}" for code, _ in codes.most_common(2)]
        for name, secs in sections.items():
            if len(set(secs)) >= 2:
                a, b = list(dict.fromkeys(secs))[:2]
                out.append(f"Compare the {a} and {b} sections of {name}")
                break
        if len(docs) >= 2:
            out.append(f"What are the major differences between {docs[0]} and {docs[1]}?")
    elif mode == GRAPH and relations is not None:
        rels = relations.visible(set(hybrid.allowed))
        if rels:
            r0 = rels[0]
            a, b = relations.label(r0.subj), relations.label(r0.obj)
            out += [f"How is {a} related to {b}?"]
            deg = Counter(k for r in rels for k in (r.subj, r.obj))
            top = relations.label(deg.most_common(1)[0][0])
            out += [f"Which entities are connected to {top}?"]
            own = [r for r in rels if r.pred in OWNERSHIP]
            owned = {r.obj for r in own}
            chain = next((r for r in own if r.subj in owned), None)         # an owner that is itself owned: an indirect chain exists
            if chain is not None:
                leaf = next((r.obj for r in own if r.subj == chain.obj), chain.obj)
                out.append(f"Which company indirectly owns {relations.label(leaf)}?")
            dep = next((r for r in rels if r.pred == "depends on"), None)
            if dep:
                out.append(f"What does {relations.label(dep.subj)} depend on?")
    if mode == GRAPH:
        out += list(base_questions or [])[:limit]
    return list(dict.fromkeys(out))[:limit]


def empty_state(mode: str, n_docs: int, kb: str) -> str:
    if n_docs == 0:
        return "There are no searchable documents yet. Open the Document Library, upload files or load the sample documents, and suggestions will appear here."
    if mode == GRAPH:
        return ("No entity relationships have been extracted from these documents yet, so there are no graph suggestions. "
                "Relationships are found where a document states them (for example \"Company A acquired Company B\"). Ask any question in your own words.")
    return "Ask any question in your own words. Suggestions appear once the knowledge base has identifiers or sections to point at."


def follow_ups(hits, hybrid, relations: RelationGraph | None = None, asked: str = "", limit: int = 3) -> list[str]:
    """Next questions drawn from what was just retrieved: other sections of the cited documents, and entities linked to the ones
    in the answer. Built from real data only, so each one has something to find."""
    out: list[str] = []
    cited = {h.chunk.chunk_id for h in hits}
    docs = {h.chunk.doc_id for h in hits}
    for i in sorted(hybrid.allowed):
        c = hybrid.chunks[i]
        if c.doc_id in docs and c.chunk_id not in cited and c.section not in ("intro", "resolution") and not c.section.lower().startswith(("part ", "page ")):
            out.append(f"Tell me about {c.section}")
        if len(out) >= limit:
            break
    if relations is not None and len(out) < limit:
        seen = set()
        for h in hits:
            for r in relations.relations:
                if r.chunk_id == h.chunk.chunk_id:
                    for k in (r.subj, r.obj):
                        if k not in seen and relations.label(k).casefold() not in asked.casefold():
                            seen.add(k)
                            out.append(f"What else is connected to {relations.label(k)}?")
    return [q for q in dict.fromkeys(out) if q.casefold() != asked.casefold()][:limit]
