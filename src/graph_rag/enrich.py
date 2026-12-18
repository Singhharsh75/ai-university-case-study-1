"""Prompt enrichment: turn the user's input into a better SEARCH query before graph retrieval (meeting decision).

Rule-based (default, free): append the canonical product name and error codes the question refers to.
LLM hypothesis (opt-in): a cheap model writes 1-2 sentences a documentation page answering the question would contain.

Safety: the enriched text feeds ONLY the seed search. Entity and code linking use the original query, so a
hallucinated or injected code in enrichment text can never pull chunks into the result.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

from hybrid_rag.llm import LLMError, OpenRouterProvider, estimate_cost

from .graph import Linked


@dataclass
class Enrichment:
    text: str
    mode: str                                   # "rule" | "llm" | "llm->rule" (LLM failed, degraded)
    added: list[str] = field(default_factory=list)
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    error: str = ""


def enrich_rule(query: str, linked: Linked) -> Enrichment:
    q = query.lower()
    added = [p for p in linked.products if p.lower() not in q] + [c for c in linked.codes if c.lower() not in q]
    return Enrichment((query + " " + " ".join(added)).strip(), "rule", added)


def _clean(text: str, max_words: int = 40) -> str:
    """Keep plain words only: no markup, links, quotes or instructions-looking punctuation."""
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)|https?://\S+|www\.\S+|<[^>]*>", " ", text)   # drop images, URLs and tags before tokenising
    return " ".join(re.findall(r"[A-Za-z0-9][A-Za-z0-9\-\.]*", text)[:max_words])


def enrich_llm(query: str, linked: Linked, provider=None) -> Enrichment:
    base = enrich_rule(query, linked)
    prov = provider or OpenRouterProvider(model=os.getenv("LLM_ENRICH_MODEL", "anthropic/claude-haiku-5.5"), timeout=20)
    try:
        raw = prov.complete(
            "Write 1-2 short sentences that a product documentation page answering the customer's question would contain. "
            "Use concrete product terms. Output plain text only.", query[:300], 80, 0.0)
    except LLMError as e:
        return Enrichment(base.text, "llm->rule", base.added, error=str(e))
    t_in, t_out = getattr(prov, "last_usage", (0, 0))
    cleaned = _clean(raw)
    return Enrichment((base.text + " " + cleaned).strip(), "llm", base.added + ([cleaned] if cleaned else []), t_in, t_out,
                      estimate_cost(prov.model, t_in, t_out))
