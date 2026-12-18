"""Retrieval transparency: turns what the backend actually recorded into a display-ready dict. Anything the backend did not
capture is absent (or marked as not available); nothing is estimated or invented. The dict is JSON-safe so it is saved with
the conversation."""

from __future__ import annotations

from .modes import GRAPH, HYBRID, MODE_INFO, STANDARD


def build_trace(mode: str, svc, served, cfg, relation_labels: dict | None = None) -> dict:
    result, comp = svc.result, svc.completion
    hits = result.hits
    t = {
        "strategy": MODE_INFO[mode].label,
        "documents": len({h.chunk.doc_id for h in hits}),
        "chunks": len(hits),
        "top_k": cfg.top_k,
        "reranking": "not available (this deployment has no reranker)",
        "retrieval_ms": round(svc.retrieval_ms),
        "total_ms": round(svc.total_ms),
        "abstained": bool(result.abstained),
        "reason": result.reason,
        "model": comp.model if comp else "none (extractive answer, no model call)",
        "answer_cache_hit": bool(svc.answer.cache_hit),
        "final": [{"chunk": h.chunk.chunk_id, "section": h.chunk.section, "score": round(h.fused_score, 4),
                   "keyword": round(h.bm25_score, 2), "semantic": round(h.dense_score, 3), "via": list(h.via)} for h in hits],
    }
    if (result.meta or {}).get("answerability"):
        t["answerability"] = result.meta["answerability"]
    if getattr(svc, "route", None) is not None:
        t["route"] = {"route": svc.route.route, "model": svc.route.model or "none", "why": svc.route.reasons, "suggest_graph": svc.route.suggest_graph}
    if comp:
        t["tokens"] = {"in": comp.tokens_in, "out": comp.tokens_out}
        t["used_fallback_model"] = bool(comp.used_fallback)
    meta = result.meta or {}
    if mode in (STANDARD, HYBRID, GRAPH):
        for key in ("dense_top", "bm25_top", "fusion"):
            if key in meta:
                t[key] = meta[key]
    if mode == GRAPH:
        rel = meta.get("relations") or {}
        t["graph"] = {
            "served_by": served.served_by if served else "v2-graph",
            "fallback_or_rollback": (served.reason if served and (served.fallback_used or served.rolled_back) else ""),
            "matched_entities": rel.get("entities", []),
            "relationship_paths": rel.get("paths", []),
            "relation_chunks_added": rel.get("added", []),
            "reference_hops": meta.get("hops", []),
            "linked_codes": meta.get("linked_codes", []),
            "linked_products": meta.get("linked_products", []),
        }
    return t


def enrich_citations(citations: list[dict], hits, labels: dict[str, str] | None = None, excerpt_chars: int = 500) -> list[dict]:
    """Attach what the retrieval actually returned to each citation: file name, page (only when the section is a PDF page) and an
    excerpt of the cited chunk. `n` refers to the n-th retrieved hit, the same numbering the answer's [n] markers use."""
    import re
    labels = labels or {}
    out = []
    for c in citations:
        n = c.get("n", 0)
        d = dict(c)
        if 1 <= n <= len(hits):
            ch = hits[n - 1].chunk
            m = re.fullmatch(r"Page (\d+)", ch.section)
            d.update(file=labels.get(ch.doc_id, ch.doc_family), chunk_id=ch.chunk_id, excerpt=ch.text.strip()[:excerpt_chars], page=int(m.group(1)) if m else None)
        out.append(d)
    return out
