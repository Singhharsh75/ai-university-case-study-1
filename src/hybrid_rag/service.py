"""Single entry point for answering one question: validation, limits, retrieval, generation, quality scoring.

The Streamlit app and the red-team agent both call `answer_question`, so the agent attacks the exact code path
customers use and any defence added here protects both.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from .answer import Answer, build_answer
from .llm import Completion, FallbackChain, build_default_chain, generate_answer
from .metrics import AnswerQuality, assess_answer
from .retriever import RetrievalResult
from .security import MAX_TOKENS_CAP, Guard, validate_input


@dataclass
class ServiceResult:
    question: str
    answer: Answer
    result: RetrievalResult
    completion: Completion | None
    mode: str
    retrieval_ms: float
    total_ms: float
    quality: AnswerQuality | None
    gate_cost_usd: float = 0.0   # answerability judge spend (a model call made before the answer)
    route: object = None     # workspace.router.RouteDecision when the model router is on (LLM mode only)
    blocked: str = ""    # non-empty: refused before any retrieval (input rules, rate limit). `answer.text` holds the message.
    degraded: str = ""   # non-empty: LLM mode was switched to extractive (spend cap reached)


def _refused(question: str, mode: str, reason: str, t0: float) -> ServiceResult:
    return ServiceResult(question[:200], Answer(reason, escalated=False), RetrievalResult(question[:200], abstained=True, reason="refused"),
                         None, mode, 0.0, (time.perf_counter() - t0) * 1000, None, blocked=reason)


def answer_question(question: str, *, retriever, mode: str = "Extractive", chain: FallbackChain | None = None,
                    max_tokens: int = 400, temperature: float = 0.0, force_primary_failure: bool = False,
                    guard: Guard | None = None, cache_ctx=None, stream: bool = False, use_router: bool = False) -> ServiceResult:
    t0 = time.perf_counter()
    question, reason = validate_input(question)
    if reason:
        return _refused(question, mode, reason, t0)
    if guard is not None:
        reason = guard.check_rate()
        if reason:
            return _refused(question, mode, reason, t0)
    max_tokens, temperature = max(1, min(int(max_tokens), MAX_TOKENS_CAP)), min(max(float(temperature), 0.0), 1.0)

    degraded = ""
    if mode == "LLM" and guard is not None:
        degraded = guard.check_budget()
        if degraded:
            mode = "Extractive"     # circuit breaker: documentation-only answers once the day's budget is spent

    decision = None
    if use_router and mode == "LLM":
        from workspace.router import classify          # lazy: the retrieval package does not depend on the workspace package
        decision = classify(question)

    result = retriever.retrieve(question)
    retrieval_ms = (time.perf_counter() - t0) * 1000
    gate_cost = float((result.meta or {}).get("answerability", {}).get("cost_usd", 0.0))
    if guard is not None and gate_cost:
        guard.record_spend(gate_cost)

    if decision is not None:
        from workspace.router import chain_for, escalate_after_retrieval
        decision = escalate_after_retrieval(decision, result)       # stage 2: a simple-looking question whose evidence needed a graph hop
        chain = chain_for(decision) or chain                       # chosen model first, the other model as the fallback

    completion = None
    if mode == "LLM":
        answer, completion = generate_answer(
            question, result, chain or build_default_chain(), max_tokens=max_tokens,
            temperature=temperature, force_primary_failure=force_primary_failure, cache_ctx=cache_ctx, stream=stream)
        if guard is not None and (completion is not None or answer.verifier_cost):
            guard.record_spend((completion.cost_usd if completion else 0.0) + answer.verifier_cost)
    else:
        answer = build_answer(result)
    if degraded:
        answer.llm_error = degraded

    total_ms = (time.perf_counter() - t0) * 1000
    # Quality proxies only for text a model wrote. Extractive answers quote the source, so they would
    # always score as faithful and bias the rates upward.
    # A cache hit repeats an answer that was already scored when it was stored; counting it again would weight one model answer many times.
    quality = assess_answer(answer.text, result.hits) if (completion is not None and not answer.escalated and not answer.cache_hit) else None
    return ServiceResult(question, answer, result, completion, mode, retrieval_ms, total_ms, quality, degraded=degraded, route=decision, gate_cost_usd=gate_cost)
