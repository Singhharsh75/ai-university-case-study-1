"""Greetings and thanks. They carry no factual claim, so they need no citation, and answering them must not loosen the retrieval
abstain gate (a greeting has no match in any document, so it would otherwise be escalated to a human). Matching is exact on the
whole message: anything with a real question in it goes to retrieval as usual."""

from __future__ import annotations

import re

_GREETING = re.compile(r"^(hi|hii+|hello|hey|heya|hiya|yo|good (morning|afternoon|evening)|greetings|howdy|hola|namaste)( (there|team|assistant|bot))?$")
_THANKS = re.compile(r"^(thanks|thank you|thx|ty|cheers|many thanks|thanks a lot|thank you (so much|very much))$")
_BYE = re.compile(r"^(bye|goodbye|see you|see ya|cya|good night)$")
_HELP = re.compile(r"^(help|what can you do|who are you|what are you|how does this work)$")


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", text.lower())).strip()


def smalltalk_reply(text: str, examples: list[str] | None = None) -> str | None:
    """A friendly reply for pure small talk, else None."""
    t = _norm(text)
    if not t or len(t) > 40:
        return None
    ask = ""
    if examples:
        ask = " For example: " + " · ".join(f"“{q}”" for q in examples[:3])
    if _GREETING.match(t):
        return "Hello! I answer questions from your documents and always show my sources. If I can't find something, I'll say so and pass you to a person." + ask
    if _HELP.match(t):
        return ("I search the documents in the selected knowledge base and answer only from them, with a source for every answer. "
                "Pick Standard, Hybrid or GraphRAG above, then ask a question." + ask)
    if _THANKS.match(t):
        return "You're welcome! Ask another question any time."
    if _BYE.match(t):
        return "Goodbye! Your conversation is saved in Conversation History."
    return None
