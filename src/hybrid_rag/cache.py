"""Semantic response cache: quick answers for repeated and paraphrased questions, without serving a stale or wrong one.

Matching modes
  Exact                  normalised question text is identical
  Semantic               embedding cosine >= `sim_threshold`, plus the guards below
  Semantic + LLM verify  cosine >= `verify_floor`, plus the guards, plus a cheap yes/no check by a small model

Guards (ALL must pass before a non-identical question is served a cached answer)
  entity   codes, numbers, versions, product words and negations must be the SAME set in both questions. Embeddings put
           "error E-1042" and "error E-1077", "hold 10 seconds" and "hold 15 seconds", "reset" and "do not reset" very close
           together; this guard is what stops those from sharing an answer.
  context  every chunk the cached answer cited must be in the NEW question's retrieved results with the same id (the id
           carries the document version). A document edit, version bump, quarantine, access change, rollback or switch
           between pipelines therefore invalidates the entry automatically.
  config   same pipeline, models, temperature, max tokens, prompt version and access tier.
  verifier (mode 3) a small model must answer YES. Any error, timeout or unclear reply counts as NO (fails closed).

What is stored (decided by the caller, see llm.generate_answer): only answers that passed citation validation, the output
sanitiser and the faithfulness proxy, were not produced by the fallback model, and used only public, non-quarantined chunks.
The cache is in memory, bounded (TTL + LRU), thread-safe, and shared by every session in the process.
"""

from __future__ import annotations

import re
import statistics
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

MODES = ("Exact", "Semantic", "Semantic + LLM verify")
_NEGATIONS = {"not", "no", "never", "without", "cannot", "cant", "dont", "doesnt", "wont", "isnt"}


def normalize(question: str) -> str:
    return re.sub(r"\s+", " ", question.casefold()).strip().rstrip("?!. ").strip()


def entities(question: str, terms: set[str] | frozenset[str] = frozenset()) -> frozenset[str]:
    """What must not differ between two questions that share an answer."""
    toks = [t.strip(".-'") for t in re.findall(r"[a-z0-9][a-z0-9\-\.']*", question.casefold())]
    out = {t for t in toks if any(ch.isdigit() for ch in t)}         # error codes, models, numbers, versions
    out |= {t.replace("'", "") for t in toks if t.replace("'", "") in _NEGATIONS}
    out |= {t for t in toks if t in terms}                           # product words: router, printer, tablet ...
    return frozenset(out)


@dataclass
class CacheEntry:
    question: str
    norm: str
    vec: np.ndarray | None
    text: str
    citations: list
    cited_ids: tuple[str, ...]
    config_key: tuple
    model: str
    tokens_in: int
    tokens_out: int
    cost_usd: float
    created: float
    hits: int = 0


@dataclass
class Lookup:
    hit: bool
    entry: CacheEntry | None = None
    kind: str = ""                 # exact | semantic | semantic+verified
    similarity: float = 0.0
    age_s: float = 0.0
    verifier_cost: float = 0.0
    reason: str = ""               # why the best candidate was rejected, when there was one


@dataclass
class CacheContext:
    """Everything generate_answer needs to use the cache for one request."""
    cache: "ResponseCache"
    config_key: tuple
    mode: str = "Semantic + LLM verify"
    sim_threshold: float = 0.90
    verify_floor: float = 0.80
    verifier: Callable[[str, str], tuple[bool, float]] | None = None


class ResponseCache:
    def __init__(self, embedder=None, ttl_s: float = 86_400.0, max_entries: int = 500,
                 clock: Callable[[], float] = time.time, entity_terms=()):
        self.embedder, self.ttl_s, self.max_entries, self.clock = embedder, ttl_s, max_entries, clock
        self.entity_terms = frozenset(t.casefold() for t in entity_terms)
        self._entries: OrderedDict[int, CacheEntry] = OrderedDict()
        self._seq = 0
        self._lock = threading.RLock()
        self._reset_counters()

    def _reset_counters(self) -> None:
        self.c = {"hits_exact": 0, "hits_semantic": 0, "hits_verified": 0, "misses": 0, "verifier_calls": 0, "verifier_yes": 0,
                  "verifier_no": 0, "verifier_cost": 0.0, "tokens_saved": 0, "cost_saved": 0.0, "evictions": 0, "expired": 0, "stored": 0}
        self.rejected: dict[str, int] = {}
        self.latency_ms: dict[str, list[float]] = {"hit": [], "miss": []}

    # ---- helpers ----------------------------------------------------------------------------------------
    def _embed(self, norm: str):
        if self.embedder is None:
            return None
        v = self.embedder.embed([norm])[0]
        return v / (np.linalg.norm(v) or 1.0)

    def _expire(self) -> None:
        now = self.clock()
        for k in [k for k, e in self._entries.items() if now - e.created > self.ttl_s]:
            del self._entries[k]
            self.c["expired"] += 1

    def _reject(self, reason: str) -> str:
        self.rejected[reason] = self.rejected.get(reason, 0) + 1
        return reason

    # ---- lookup / store ---------------------------------------------------------------------------------
    def lookup(self, question: str, retrieved_ids, config_key: tuple, mode: str = "Semantic + LLM verify",
               sim_threshold: float = 0.90, verify_floor: float = 0.80, verifier=None) -> Lookup:
        retrieved = set(retrieved_ids)
        with self._lock:
            self._expire()
            norm, ents = normalize(question), entities(question, self.entity_terms)
            qvec, reason, vcost = None, "", 0.0
            for key in reversed(list(self._entries)):                 # most recently used first
                e = self._entries[key]
                if e.config_key != config_key:
                    continue                                          # not comparable, not a rejection
                identical = e.norm == norm
                sim = 1.0
                if not identical:
                    if mode == "Exact":
                        continue
                    qvec = self._embed(norm) if qvec is None else qvec
                    sim = float(e.vec @ qvec) if (e.vec is not None and qvec is not None) else 0.0
                    if sim < (sim_threshold if mode == "Semantic" else verify_floor):
                        continue
                    if entities(e.question, self.entity_terms) != ents:
                        reason = self._reject("entity guard")
                        continue
                if not set(e.cited_ids) <= retrieved:
                    reason = self._reject("context guard")
                    continue
                verified = False
                if not identical and mode == "Semantic + LLM verify":
                    if verifier is None:
                        reason = self._reject("no verifier")
                        continue
                    self.c["verifier_calls"] += 1
                    ok, cost = verifier(e.question, question)
                    vcost += cost
                    self.c["verifier_cost"] += cost
                    if not ok:
                        self.c["verifier_no"] += 1
                        reason = self._reject("verifier said no")
                        continue
                    self.c["verifier_yes"] += 1
                    verified = True
                e.hits += 1
                self._entries.move_to_end(key)
                self.c["hits_exact" if identical else "hits_verified" if verified else "hits_semantic"] += 1
                self.c["tokens_saved"] += e.tokens_in + e.tokens_out
                self.c["cost_saved"] += e.cost_usd
                return Lookup(True, e, "exact" if identical else "semantic+verified" if verified else "semantic", sim,
                              self.clock() - e.created, vcost)
            self.c["misses"] += 1
            return Lookup(False, reason=reason, verifier_cost=vcost)

    def store(self, question: str, text: str, citations: list, cited_ids, config_key: tuple, model: str,
              tokens_in: int = 0, tokens_out: int = 0, cost_usd: float = 0.0) -> None:
        with self._lock:
            norm = normalize(question)
            for k in [k for k, e in self._entries.items() if e.norm == norm and e.config_key == config_key]:
                del self._entries[k]
            self._seq += 1
            self._entries[self._seq] = CacheEntry(question, norm, self._embed(norm), text, list(citations), tuple(cited_ids), config_key,
                                                  model, tokens_in, tokens_out, cost_usd, self.clock())
            self.c["stored"] += 1
            while len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)
                self.c["evictions"] += 1

    # ---- observability ----------------------------------------------------------------------------------
    def record_latency(self, kind: str, ms: float) -> None:
        with self._lock:
            self.latency_ms["hit" if kind == "hit" else "miss"].append(ms)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._reset_counters()

    def stats(self) -> dict:
        with self._lock:
            hits = self.c["hits_exact"] + self.c["hits_semantic"] + self.c["hits_verified"]
            total = hits + self.c["misses"]
            med = lambda xs: round(statistics.median(xs), 1) if xs else None
            return {**self.c, "entries": len(self._entries), "hits": hits, "lookups": total,
                    "hit_rate": round(hits / total, 3) if total else None, "rejected": dict(self.rejected),
                    "median_hit_ms": med(self.latency_ms["hit"]), "median_miss_ms": med(self.latency_ms["miss"]),
                    "embedder": type(self.embedder).__name__ if self.embedder is not None else "none (exact only)"}

    def __len__(self) -> int:
        return len(self._entries)


# ---------------------------------------------------------------------------------------------------------
VERIFY_SYSTEM = ("You compare two customer support questions, A and B. Reply YES only if the answer to A would fully and "
                 "correctly answer B: same product and model, same error code, same numbers, same intent, same polarity "
                 "(a question about doing something is not the same as one about NOT doing it). Otherwise reply NO. "
                 "Reply with the single word YES or NO.")


def make_llm_verifier(provider=None, model: str | None = None) -> Callable[[str, str], tuple[bool, float]]:
    """Cheap yes/no question-equivalence check. Fails closed: any error or unclear reply is NO. Returns (ok, cost_usd)."""
    import os

    from .llm import LLMError, OpenRouterProvider, estimate_cost

    prov = provider or OpenRouterProvider(model=model or os.getenv("LLM_VERIFY_MODEL", "anthropic/claude-haiku-5.5"), timeout=15)

    def verify(cached_question: str, new_question: str) -> tuple[bool, float]:
        try:
            raw = prov.complete(VERIFY_SYSTEM, f"A: {cached_question[:300]}\nB: {new_question[:300]}", 5, 0.0)
        except LLMError:
            return False, 0.0
        t_in, t_out = getattr(prov, "last_usage", (0, 0))
        return bool(re.fullmatch(r"YES\.?", raw.strip().upper())), estimate_cost(getattr(prov, "model", ""), t_in, t_out)

    return verify
