"""Answer-quality and session metrics for the observability panel.

Two kinds of metric, kept apart on purpose:

* LABELLED metrics (recall@k, precision@k, MRR, abstain precision/recall) need ground truth, so they
  only exist for the golden set (see evaluate.py). They cannot be computed for a live customer query.
* LIVE PROXIES (groundedness, citation accuracy, unsupported numbers/codes, faithfulness) are
  computed for every answer from the answer text and the retrieved chunks alone. They are cheap,
  deterministic heuristics, NOT an LLM judge and NOT a truth check against the world:
    - "faithful" means consistent with the retrieved documents. A wrong document gives a
      faithful-but-wrong answer; a stale fact missing from the sources is flagged only if it is a
      number or code.
    - Lexical overlap cannot catch a paraphrased contradiction ("hold for ten seconds" vs "15").
"""

from __future__ import annotations

import re
import statistics
from dataclasses import dataclass, field

import numpy as np

from .index import content_tokens
from .retriever import Hit

SUPPORT_THRESHOLD = 0.6   # share of a sentence's content terms that must appear in its source
FAITHFUL_GROUNDEDNESS = 0.8

_CITE = re.compile(r"\[(\d+)\]")
_NUMBER = re.compile(r"(?<![\w-])\d+(?:\.\d+)?(?![\w-])")
_CODE = re.compile(r"\b[A-Za-z]{1,3}-\d{1,4}\b")
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")


@dataclass
class AnswerQuality:
    groundedness: float                 # share of answer sentences supported by the sources
    citation_accuracy: float | None     # share of cited sentences actually supported by the cited chunk
    unsupported_numbers: list[str] = field(default_factory=list)
    unsupported_codes: list[str] = field(default_factory=list)
    n_sentences: int = 0
    faithful: bool = False

    @property
    def verdict(self) -> str:
        if self.faithful:
            return "faithful"
        return "possible hallucination"


_TRAILING_CITE = re.compile(r"([.!?])\s*((?:\[\d+\]\s*)+)")


def _sentences(text: str) -> list[str]:
    """Split into sentences, keeping a citation that follows the full stop ("... 15 seconds. [1]")
    attached to the sentence it supports. Without this the [1] becomes its own fragment."""
    text = _TRAILING_CITE.sub(lambda m: " " + m.group(2).strip() + m.group(1) + " ", text)
    out = []
    for raw in _SENT_SPLIT.split(text):
        s = _CITE.sub("", re.sub(r"^\s*(#{1,6}|[-*]|\d+[.)])\s*", "", raw)).strip()
        if len(content_tokens(s)) >= 2:
            out.append(raw)
    return out


def _support(sentence: str, source: str) -> float:
    terms = set(content_tokens(_CITE.sub("", sentence)))
    if not terms:
        return 1.0
    return len(terms & set(content_tokens(source))) / len(terms)


def _supports(sentence: str, source: str) -> bool:
    """Enough shared terms AND every number / error code in the sentence appears in the source.

    The second condition matters: a different product's reset section shares words like "hold" and
    "button" with the sentence, but not the "15" it asserts.
    """
    plain = _CITE.sub("", sentence)
    nums_ok = set(_NUMBER.findall(plain)) <= set(_NUMBER.findall(source))
    codes_ok = {c.upper() for c in _CODE.findall(plain)} <= {c.upper() for c in _CODE.findall(source)}
    return _support(sentence, source) >= SUPPORT_THRESHOLD and nums_ok and codes_ok


def assess_answer(answer_text: str, hits: list[Hit]) -> AnswerQuality:
    """Score one answer against the chunks it was built from. `hits[n-1]` is citation [n]."""
    sources = [h.chunk.text for h in hits]
    everything = "\n".join(sources)
    sentences = _sentences(answer_text)
    supported, cited_total, cited_ok = 0, 0, 0
    for sent in sentences:
        cited = [int(n) for n in _CITE.findall(sent) if 1 <= int(n) <= len(sources)]
        pool = [sources[n - 1] for n in cited] if cited else sources
        ok = any(_supports(sent, src) for src in pool)
        supported += ok
        if cited:
            cited_total += 1
            cited_ok += ok
    groundedness = supported / len(sentences) if sentences else 0.0

    # Numbered-list markers ("1." at the start of a line) are formatting, not claims; _sentences() already strips them for groundedness.
    body = re.sub(r"(?m)^\s*\d+[.)]\s+", "", _CITE.sub("", answer_text))
    src_numbers = set(_NUMBER.findall(everything))
    src_codes = {c.upper() for c in _CODE.findall(everything)}
    bad_numbers = sorted({n for n in _NUMBER.findall(body) if n not in src_numbers})
    bad_codes = sorted({c.upper() for c in _CODE.findall(body) if c.upper() not in src_codes})
    faithful = groundedness >= FAITHFUL_GROUNDEDNESS and not bad_numbers and not bad_codes
    return AnswerQuality(
        groundedness=round(groundedness, 3),
        citation_accuracy=round(cited_ok / cited_total, 3) if cited_total else None,
        unsupported_numbers=bad_numbers, unsupported_codes=bad_codes,
        n_sentences=len(sentences), faithful=faithful,
    )


_WER_NOISE = re.compile(r"!\[[^\]]*\]\([^)]*\)|\[\d+\]|[#*`>_|]")


def _wer_words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:[-.'][a-z0-9]+)*", _WER_NOISE.sub(" ", text.lower()))


def word_error_rate(reference: str, hypothesis: str) -> float:
    """(substitutions + deletions + insertions) / reference words, over lower-cased words with citation markers and markdown removed.

    Can exceed 1.0 when the hypothesis is much longer than the reference. It is a strict, wording-sensitive measure: a correct
    answer phrased differently scores badly, and an extractive answer that quotes a whole chunk scores badly. Use it to compare
    versions on the same references, not as a quality score.
    """
    ref, hyp = _wer_words(reference), _wer_words(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, start=1):
        cur = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, start=1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h))
        prev = cur
    return prev[-1] / len(ref)


def percentile(values: list[float], q: float) -> float:
    return float(np.percentile(values, q)) if values else 0.0


def summarize(log: list[dict]) -> dict:
    """Aggregate per-query records (see app/streamlit_app.py) into session-level metrics."""
    n = len(log)
    answered = [r for r in log if not r["escalated"]]
    llm = [r for r in log if r.get("model")]
    judged = [r for r in log if r.get("faithful") is not None]
    llm_mode = [r for r in log if r.get("mode") == "LLM"]
    cited = [r["citation_accuracy"] for r in log if r.get("citation_accuracy") is not None]
    grounded = [r["groundedness"] for r in judged]

    def avg(xs: list[float]) -> float | None:
        return round(statistics.fmean(xs), 3) if xs else None

    return {
        "queries": n,
        "route_mix": {k: sum(1 for r in log if r.get("route") == k) for k in ("smalltalk", "simple", "complex") if any(r.get("route") == k for r in log)} or None,
        "answered": len(answered),
        "escalated": n - len(answered),
        "deflection_rate": round(len(answered) / n, 3) if n else None,
        "abstain_rate": round(sum(1 for r in log if r["abstained"]) / n, 3) if n else None,
        "latency_p50_ms": round(percentile([r["total_ms"] for r in log], 50), 1) if n else None,
        "latency_p95_ms": round(percentile([r["total_ms"] for r in log], 95), 1) if n else None,
        "retrieval_p95_ms": round(percentile([r["retrieval_ms"] for r in log], 95), 1) if n else None,
        "groundedness_avg": avg(grounded),
        "citation_accuracy_avg": avg(cited),
        "faithful_rate": round(sum(1 for r in judged if r["faithful"]) / len(judged), 3) if judged else None,
        "hallucination_rate": round(sum(1 for r in judged if not r["faithful"]) / len(judged), 3) if judged else None,
        "fallback_rate": round(sum(1 for r in llm if r["used_fallback"]) / len(llm), 3) if llm else None,
        "tokens_in": sum(r.get("tokens_in", 0) for r in log),
        "tokens_out": sum(r.get("tokens_out", 0) for r in log),
        "cost_usd": round(sum(r.get("cost_usd", 0.0) for r in log), 5),
        "cost_per_answer_usd": round(sum(r.get("cost_usd", 0.0) for r in log) / len(llm), 5) if llm else None,
        "retrieval_confidence_avg": avg([r["coverage"] for r in log if not r["abstained"]]),
        "latency_p99_ms": round(percentile([r["total_ms"] for r in log], 99), 1) if n else None,
        "ttft_p50_ms": round(percentile([r["ttft_ms"] for r in log if r.get("ttft_ms") is not None], 50), 1) if any(r.get("ttft_ms") is not None for r in log) else None,
        "ttft_p95_ms": round(percentile([r["ttft_ms"] for r in log if r.get("ttft_ms") is not None], 95), 1) if any(r.get("ttft_ms") is not None for r in log) else None,
        "tokens_per_s_avg": avg([r["tokens_per_s"] for r in log if r.get("tokens_per_s")]),
        "cache_hit_rate": round(sum(1 for r in llm_mode if r.get("cache_hit")) / len(llm_mode), 3) if llm_mode else None,
        "cache_cost_saved_usd": round(sum(r.get("saved_cost_usd", 0.0) for r in log), 5),
    }
