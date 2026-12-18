"""Extractive, cited answer builder.

No LLM is called here. The answer is the best retrieved passage, quoted, with numbered
citations to every source used. This keeps every claim traceable until generation is added.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .retriever import RetrievalResult
from .security import guard_answer, sanitize_output

ESCALATION_MESSAGE = (
    "I couldn't find this in our documentation, so I won't guess. "
    "I'm passing your question to a human support agent."
)


@dataclass
class Answer:
    text: str
    escalated: bool
    citations: list[dict] = field(default_factory=list)
    llm_error: str = ""  # set when the LLM path failed and this answer is the extractive degrade
    guard_reason: str = ""  # set when the answer-time guard replaced the answer with an escalation


def build_answer(result: RetrievalResult) -> Answer:
    if result.abstained or not result.hits:
        return Answer(ESCALATION_MESSAGE, escalated=True)
    citations = []
    for n, hit in enumerate(result.hits, start=1):
        c = hit.chunk
        citations.append({"n": n, "doc_id": c.doc_id, "source_type": c.source_type,
                          "section": c.section,
                          "version": ".".join(str(p) for p in c.version)})
    best = result.hits[0].chunk
    body = sanitize_output(best.text.strip())
    reason = guard_answer(body)
    if reason:
        return Answer(ESCALATION_MESSAGE, escalated=True, guard_reason=reason)
    return Answer(f"{body}\n\n[1]", escalated=False, citations=citations)
