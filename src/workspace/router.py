"""Query triage and model router.

Policy (rule-based on purpose: every decision comes with the reasons, so the team can explain it and a reviewer can audit it):

  smalltalk  greeting / thanks / "what can you do". No retrieval, no model call, cost 0. (smalltalk.py)
  simple     one-document lookup: a single error code, spec, policy or how-to. Retrieval, then the CHEAP model (Haiku) writes the answer.
  complex    needs several documents or several steps: references to KB-/TKT-/PN- ids, two or more error codes, comparisons, "why"/
             "permanent fix"/"after I", long multi-clause questions. Retrieval (GraphRAG suggested), then the STRONG model (Sonnet).

Everything that is not small talk goes through retrieval, and the abstain gate still decides whether to answer: the router only
chooses WHICH model writes an answer that retrieval already justified. A wrong route therefore costs money or quality, never a safety control.
Each route's chain has the other model as its fallback, so a provider outage still degrades instead of failing.

Cost saving is an ESTIMATE from list prices (`estimate_route_cost`): the share of questions sent to the cheap model times the price gap.
It is not measured spend.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

from hybrid_rag.llm import DEFAULT_FALLBACK_MODEL, DEFAULT_PRIMARY_MODEL, FallbackChain, OpenRouterProvider, estimate_cost

from .smalltalk import smalltalk_reply

SMALLTALK, SIMPLE, COMPLEX = "smalltalk", "simple", "complex"
ROUTES = (SMALLTALK, SIMPLE, COMPLEX)

_REF = re.compile(r"\b(?:KB|TKT|PN)-?\d{3,5}\b", re.I)                       # cross-document identifiers
_CODE = re.compile(r"\b[A-Za-z]{1,4}-\d{1,5}\b")                              # error codes, part numbers, model numbers
_MODEL = re.compile(r"NX-[A-Z]?\d{1,3}")                                       # product model names
_MULTI_CUES = re.compile(
    r"\b(why|permanent fix|root cause|compare|comparison|difference between|versus|\bvs\b|both (?:of )?the|as well as|"
    r"after (?:i|we|the|updating|swapping|replacing)|still (?:overheats|fails|happens|freezes|drops)|"
    r"what (?:do|would) i need|how (?:do|should) i (?:lay out|design|plan|size|choose)|reusable|interchangeable|elsewhere|"
    r"before and after|step by step|what else|and also|then what)\b", re.I)
_SIMPLE_CUES = re.compile(r"^(what (?:is|are|does)|how (?:many|long|much|often)|which|where|when|can i|do you|does|is there|who)\b", re.I)


@dataclass
class RouteDecision:
    route: str
    model: str            # model that writes the answer ("" for small talk)
    reasons: list[str] = field(default_factory=list)
    suggest_graph: bool = False   # multi-document questions benefit from GraphRAG retrieval; advisory, the user's mode choice wins
    score: int = 0                # complexity points that led to the decision

    @property
    def summary(self) -> str:
        return f"{self.route} -> {self.model or 'no model'}: " + "; ".join(self.reasons)


def cheap_model() -> str:
    return os.getenv("LLM_FALLBACK_MODEL", DEFAULT_FALLBACK_MODEL)


def strong_model() -> str:
    return os.getenv("LLM_PRIMARY_MODEL", DEFAULT_PRIMARY_MODEL)


def classify(question: str) -> RouteDecision:
    """Decide a route for one question. Pure function: no network, no state."""
    q = " ".join(question.split())
    if smalltalk_reply(q) is not None:
        return RouteDecision(SMALLTALK, "", ["greeting or thanks: nothing to look up, no model call"])

    points, reasons = 0, []
    words = len(q.split())
    refs = _REF.findall(q)
    codes = {c.upper() for c in _CODE.findall(q)}
    # A product model name (NX-200, NX-C5) is not a code the answer hinges on; error ids (NXE-4102, E-1042) and part numbers (PN-1220) are.
    hinge_codes = {c for c in codes if not _MODEL.fullmatch(c)}
    if refs:
        points += 3
        reasons.append(f"cites cross-document reference(s) {', '.join(sorted(set(r.upper() for r in refs)))}")
    if len(hinge_codes) >= 2:
        points += 2
        reasons.append(f"names {len(hinge_codes)} different codes")
    if _MULTI_CUES.search(q):
        points += 2
        reasons.append(f"multi-step wording ('{_MULTI_CUES.search(q).group(0).strip()}')")
    if words > 18:
        points += 1
        reasons.append(f"long question ({words} words)")
    if q.count(",") >= 2 or q.count("?") >= 2:
        points += 1
        reasons.append("several clauses")
    if points == 0 and _SIMPLE_CUES.match(q):
        reasons.append("single-fact question form")
    if points == 0 and not reasons:
        reasons.append("short, one topic")

    if points >= 2:
        return RouteDecision(COMPLEX, strong_model(), reasons, suggest_graph=bool(refs or points >= 3), score=points)
    return RouteDecision(SIMPLE, cheap_model(), reasons or ["one topic"], score=points)


def escalate_after_retrieval(decision: RouteDecision, result) -> RouteDecision:
    """Second stage. Some questions look simple but are not: the complexity is in the DOCUMENTS (a cross-reference), not the wording.
    If retrieval had to follow a reference or relation path to find the evidence, the answer must combine documents, so a simple
    route is upgraded to the strong model. Never downgrades, and never changes an abstain (no model runs then)."""
    if decision.route != SIMPLE or getattr(result, "abstained", False):
        return decision
    paths = [v for h in result.hits for v in getattr(h, "via", []) if v.startswith("hop") or v == "relation path"]
    if not paths:
        return decision
    return RouteDecision(COMPLEX, strong_model(), [*decision.reasons, f"retrieval followed {len(paths)} cross-document link(s): the answer combines documents"],
                         suggest_graph=True, score=decision.score + 2)


def chain_for(decision: RouteDecision, timeout: float = 30.0) -> FallbackChain | None:
    """Provider chain for a route: the chosen model first, the other model as fallback. None for small talk (no model is called)."""
    if decision.route == SMALLTALK:
        return None
    other = cheap_model() if decision.model == strong_model() else strong_model()
    return FallbackChain(OpenRouterProvider(model=decision.model, timeout=timeout), OpenRouterProvider(model=other, timeout=timeout))


def estimate_route_cost(decisions: list[RouteDecision], tokens_in: int = 1500, tokens_out: int = 150) -> dict:
    """List-price ESTIMATE of routed spend against sending every non-small-talk question to the strong model."""
    per_q = lambda m: estimate_cost(m, tokens_in, tokens_out)      # noqa: E731
    routed = sum(per_q(d.model) for d in decisions if d.model)
    always_strong = sum(per_q(strong_model()) for d in decisions if d.route != SMALLTALK)
    return {"routed_usd": round(routed, 6), "always_strong_usd": round(always_strong, 6),
            "saving_pct": round(100 * (1 - routed / always_strong), 1) if always_strong else 0.0,
            "assumed_tokens_in": tokens_in, "assumed_tokens_out": tokens_out}
