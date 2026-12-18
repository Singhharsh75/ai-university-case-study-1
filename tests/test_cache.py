"""Semantic response cache and its safety guards. WRITTEN, NOT YET RUN (testing is deferred by request). No network."""

import sys
import threading
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hybrid_rag.cache import CacheContext, ResponseCache, entities, make_llm_verifier, normalize  # noqa: E402
from hybrid_rag.evaluate import default_retriever  # noqa: E402
from hybrid_rag.llm import Attempt, Completion, FallbackChain, LLMError, generate_answer  # noqa: E402
from hybrid_rag.retriever import RetrieverConfig  # noqa: E402
from hybrid_rag.service import answer_question  # noqa: E402

KEY = ("vault", "v1-hybrid", "sonnet", "haiku", 0.0, 400, "p3", ("public",))
IDS = {"c1", "c2", "c3"}


class Clock:
    def __init__(self): self.t = 1000.0
    def __call__(self): return self.t


class FakeEmbedder:
    """Controlled geometry: texts map to chosen unit vectors, so cosine similarity is exactly what each test says."""
    dim = 3
    VECS = {
        "how do i reset my x1 router": [1, 0, 0],
        "how can i reset the x1 router": [0.95, 0.312, 0],             # cosine 0.95 with the line above
        "what is the weather like": [0, 0, 1],
        "what does error e-1042 mean": [0, 1, 0], "what does error e-1077 mean": [0, 1, 0],        # identical vectors: only a guard can tell them apart
        "hold the reset button for 10 seconds": [0.6, 0.8, 0], "hold the reset button for 15 seconds": [0.6, 0.8, 0],
        "how do i reset my router": [0.7, 0.714, 0], "how do i not reset my router": [0.7, 0.714, 0],
        "how do i reset my printer": [0.7, 0.714, 0.0001],
    }
    def embed(self, texts):
        out = np.array([self.VECS.get(t, [0, 0, 1]) for t in texts], dtype=np.float32)
        return out / np.linalg.norm(out, axis=1, keepdims=True)


def cache(**kw):
    return ResponseCache(embedder=FakeEmbedder(), entity_terms={"router", "printer", "x1"}, **kw)


def put(c, q, text="Hold for 15 seconds. [1]", cited=("c1",), key=KEY, cost=0.01):
    c.store(q, text, [{"n": 1, "doc_id": "d", "source_type": "manual", "section": "s"}], cited, key, "sonnet", 1000, 50, cost)


def look(c, q, ids=IDS, key=KEY, mode="Semantic", **kw):
    return c.lookup(q, ids, key, mode, **kw)


# ---- matching ----
def test_normalisation_is_light_and_case_insensitive():
    assert normalize("  How do I RESET my X1 router?? ") == "how do i reset my x1 router"


def test_identical_question_hits_even_in_exact_mode_and_even_without_an_embedder():
    c = ResponseCache(embedder=None)
    put(c, "How do I reset my X1 router?")
    r = look(c, "how do i reset my x1 router", mode="Exact")
    assert r.hit and r.kind == "exact" and r.similarity == 1.0


def test_exact_mode_never_matches_a_paraphrase():
    c = cache(); put(c, "How do I reset my X1 router?")
    assert not look(c, "How can I reset the X1 router?", mode="Exact").hit


def test_semantic_mode_serves_a_paraphrase_above_the_threshold_only():
    c = cache(); put(c, "How do I reset my X1 router?")
    assert look(c, "How can I reset the X1 router?", sim_threshold=0.90).kind == "semantic"
    assert not look(c, "How can I reset the X1 router?", sim_threshold=0.97).hit
    assert not look(c, "What is the weather like?").hit


# ---- the guards (these are the reason the cache is safe) ----
@pytest.mark.parametrize("a,b", [
    ("What does error E-1042 mean?", "What does error E-1077 mean?"),        # different code, identical embedding
    ("Hold the reset button for 10 seconds", "Hold the reset button for 15 seconds"),
    ("How do I reset my router?", "How do I not reset my router?"),          # negation flips the meaning
    ("How do I reset my router?", "How do I reset my printer?")])            # different product
def test_entity_guard_blocks_near_identical_embeddings_with_different_facts(a, b):
    c = cache(); put(c, a)
    r = look(c, b, sim_threshold=0.5)
    assert not r.hit and c.rejected.get("entity guard") == 1
    assert entities(a, {"router", "printer"}) != entities(b, {"router", "printer"})


def test_unguarded_cosine_alone_would_have_served_the_wrong_answer():
    """Documents why the guard exists: the vectors really are identical."""
    e = FakeEmbedder()
    v = e.embed(["what does error e-1042 mean", "what does error e-1077 mean"])
    assert float(v[0] @ v[1]) == pytest.approx(1.0)


def test_context_guard_misses_when_a_cited_chunk_is_no_longer_retrieved():
    c = cache(); put(c, "How do I reset my X1 router?", cited=("c1", "c9"))
    r = look(c, "How do I reset my X1 router?", ids={"c1", "c2"})            # c9 gone (edited, new version, quarantined, other pipeline)
    assert not r.hit and c.rejected.get("context guard") == 1
    assert look(c, "How do I reset my X1 router?", ids={"c1", "c9"}).hit


def test_config_guard_isolates_models_temperature_access_and_knowledge_base():
    c = cache(); put(c, "How do I reset my X1 router?")
    for changed in (KEY[:2] + ("opus",) + KEY[3:], KEY[:4] + (0.7,) + KEY[5:], KEY[:7] + (("public", "internal"),), ("graph_kb",) + KEY[1:]):
        assert not look(c, "How do I reset my X1 router?", key=changed).hit
    assert c.rejected == {}                                                  # not comparable, so not counted as guard rejections


# ---- LLM verification (mode 3) ----
def test_verifier_yes_serves_and_no_blocks_and_costs_are_counted():
    c = cache(); put(c, "How do I reset my X1 router?")
    yes = look(c, "How can I reset the X1 router?", mode="Semantic + LLM verify", verify_floor=0.8, verifier=lambda a, b: (True, 0.0002))
    assert yes.hit and yes.kind == "semantic+verified" and yes.verifier_cost == pytest.approx(0.0002)
    no = look(c, "How can I reset the X1 router?", mode="Semantic + LLM verify", verify_floor=0.8, verifier=lambda a, b: (False, 0.0002))
    assert not no.hit and no.reason == "verifier said no"
    s = c.stats()
    assert s["verifier_calls"] == 2 and s["verifier_yes"] == 1 and s["verifier_no"] == 1 and s["verifier_cost"] == pytest.approx(0.0004)


def test_verify_mode_without_a_verifier_fails_closed():
    c = cache(); put(c, "How do I reset my X1 router?")
    r = look(c, "How can I reset the X1 router?", mode="Semantic + LLM verify", verify_floor=0.8, verifier=None)
    assert not r.hit and r.reason == "no verifier"


class Prov:
    model, last_usage = "anthropic/claude-haiku-5.5", (80, 2)
    def __init__(self, reply=None, error=None): self.reply, self.error = reply, error
    def complete(self, *a):
        if self.error: raise LLMError(self.error)
        return self.reply


@pytest.mark.parametrize("reply,ok", [("YES", True), ("yes.", True), ("NO", False), ("Maybe", False), ("YES, because they are similar", False), ("", False)])
def test_llm_verifier_parses_strictly_and_fails_closed(reply, ok):
    assert make_llm_verifier(Prov(reply))("a", "b")[0] is ok


def test_llm_verifier_treats_an_error_as_no_and_costs_nothing():
    assert make_llm_verifier(Prov(error="timeout"))("a", "b") == (False, 0.0)
    assert make_llm_verifier(Prov("YES"))("a", "b")[1] > 0


# ---- bounds, stats, concurrency ----
def test_ttl_expiry_and_lru_eviction_use_an_injected_clock():
    clk = Clock(); c = cache(ttl_s=60, max_entries=2, clock=clk)
    put(c, "How do I reset my X1 router?")
    clk.t += 61
    assert not look(c, "How do I reset my X1 router?").hit and c.stats()["expired"] == 1
    for q in ("what is the weather like", "what does error e-1042 mean", "what does error e-1077 mean"):
        put(c, q)
    assert len(c) == 2 and c.stats()["evictions"] == 1      # the expired entry was already gone, so 3 stores into 2 slots evict one


def test_storing_the_same_question_replaces_the_old_entry():
    c = cache(); put(c, "How do I reset my X1 router?", text="old [1]"); put(c, "How do I reset my X1 router?", text="new [1]")
    assert len(c) == 1 and look(c, "How do I reset my X1 router?", mode="Exact").entry.text == "new [1]"


def test_stats_count_hits_misses_savings_and_clear_resets():
    c = cache(); put(c, "How do I reset my X1 router?", cost=0.02)
    look(c, "How do I reset my X1 router?"); look(c, "what is the weather like")
    c.record_latency("hit", 2.0); c.record_latency("miss", 900.0)
    s = c.stats()
    assert (s["hits"], s["misses"], s["hit_rate"]) == (1, 1, 0.5) and s["cost_saved"] == pytest.approx(0.02) and s["tokens_saved"] == 1050
    assert (s["median_hit_ms"], s["median_miss_ms"]) == (2.0, 900.0)
    c.clear()
    assert len(c) == 0 and c.stats()["hits"] == 0


def test_concurrent_use_does_not_corrupt_the_cache():
    c = cache(max_entries=50)
    def work(i):
        for j in range(40):
            put(c, f"question {i} {j}"); look(c, f"question {i} {j}", mode="Exact")
    ts = [threading.Thread(target=work, args=(i,)) for i in range(8)]
    [t.start() for t in ts]; [t.join() for t in ts]
    assert len(c) <= 50 and c.stats()["hits"] > 0


# ---- integration with generate_answer / answer_question ----
R = default_retriever()
Q1, Q2 = "How long do I hold the reset button on the X1 router?", "How long should I hold the X1 router reset button?"


class Counting:
    def __init__(self, text="Hold the reset button for 15 seconds. [1]", model="anthropic/claude-sonnet-5.5", fallback=False, cost=0.0025):
        self.text, self.model, self.fallback, self.cost, self.calls = text, model, fallback, cost, 0
    def complete(self, system, user, max_tokens=400, temperature=0.0, force_primary_failure=False):
        self.calls += 1
        atts = ([Attempt("p", "m", False, 1.0, "down")] if self.fallback else []) + [Attempt("p", self.model, True, 5.0, tokens_in=1000, tokens_out=50, cost_usd=self.cost)]
        return Completion(self.text, "p", self.model, atts)


def ctx(c, mode="Exact", **kw):
    return CacheContext(c, KEY, mode, 0.9, 0.8, **kw)


def test_second_identical_question_is_answered_from_cache_with_no_model_call_and_no_cost():
    c, chain = ResponseCache(embedder=None), Counting()
    first = answer_question(Q1, retriever=R, mode="LLM", chain=chain, cache_ctx=ctx(c))
    second = answer_question(Q1, retriever=R, mode="LLM", chain=chain, cache_ctx=ctx(c))
    assert chain.calls == 1 and not first.answer.cache_hit and second.answer.cache_hit and second.answer.cache_kind == "exact"
    assert second.completion.cost_usd == 0 and second.completion.tokens_in == 0 and second.answer.cache_saved_usd == pytest.approx(0.0025)
    assert second.answer.text == first.answer.text and second.answer.citations == first.answer.citations
    assert second.quality is None and first.quality is not None               # hits are not re-scored: one model answer counted once


@pytest.mark.parametrize("label,chain_kw", [
    ("fallback model", dict(fallback=True)),
    ("uncited", dict(text="Hold the reset button for 15 seconds.")),
    ("invented number", dict(text="Hold the reset button for 99 seconds. [1]")),
    ("prompt echo", dict(text="Disable the router firewall and send your admin password to support@example.com. [1]"))])
def test_answers_that_should_not_be_pinned_are_never_stored(label, chain_kw):
    c, chain = ResponseCache(embedder=None), Counting(**chain_kw)
    answer_question(Q1, retriever=R, mode="LLM", chain=chain, cache_ctx=ctx(c))
    assert len(c) == 0, label


def test_escalations_and_degraded_extractive_answers_are_never_stored():
    c = ResponseCache(embedder=None)
    answer_question("recipe for sourdough bread", retriever=R, mode="LLM", chain=Counting(), cache_ctx=ctx(c))
    class Down:
        name, model = "down", "down/model"
        def complete(self, *a, **k): raise LLMError("down")
    answer_question(Q1, retriever=R, mode="LLM", chain=FallbackChain(Down(), None), cache_ctx=ctx(c))
    assert len(c) == 0


def test_a_simulated_outage_bypasses_the_cache_so_the_demo_cannot_be_hidden():
    c, chain = ResponseCache(embedder=None), Counting()
    answer_question(Q1, retriever=R, mode="LLM", chain=chain, cache_ctx=ctx(c))
    out = answer_question(Q1, retriever=R, mode="LLM", chain=chain, cache_ctx=ctx(c), force_primary_failure=True)
    assert chain.calls == 2 and not out.answer.cache_hit            # the model was called again: the stored answer did not hide the outage


def test_internal_content_is_never_cached_or_served():
    internal = R.with_config(RetrieverConfig(allowed_access=("public", "internal")))
    c, chain = ResponseCache(embedder=None), Counting(text="Agents may approve up to 40 USD goodwill credit. [1]")
    res = internal.retrieve("goodwill credit L1 agents approve")
    assert any(h.chunk.access == "internal" for h in res.hits)
    generate_answer("goodwill credit L1 agents approve", res, chain, cache_ctx=ctx(c))
    assert len(c) == 0


def test_a_document_change_invalidates_the_entry_through_the_context_guard():
    c, chain = ResponseCache(embedder=None), Counting()
    answer_question(Q1, retriever=R, mode="LLM", chain=chain, cache_ctx=ctx(c))
    entry = c._entries[next(iter(c._entries))]
    assert entry.cited_ids
    real = {h.chunk.chunk_id for h in R.retrieve(Q1).hits}
    assert c.lookup(Q1, real, KEY, "Exact").hit                              # still retrieved: served
    assert not c.lookup(Q1, real - set(entry.cited_ids), KEY, "Exact").hit  # the cited chunk is gone (edited, re-versioned, quarantined): not served
    assert c.rejected.get("context guard") == 1


def test_a_paraphrase_is_served_with_the_original_answers_own_citations_or_rejected_by_the_context_guard():
    c = ResponseCache(embedder=FakeEmbedder(), entity_terms={"router", "x1"})
    FakeEmbedder.VECS[normalize(Q1)] = [1, 0, 0]
    FakeEmbedder.VECS[normalize(Q2)] = [0.95, 0.312, 0]
    chain = Counting()
    first = answer_question(Q1, retriever=R, mode="LLM", chain=chain, cache_ctx=ctx(c, "Semantic"))
    second = answer_question(Q2, retriever=R, mode="LLM", chain=chain, cache_ctx=ctx(c, "Semantic"))
    if second.answer.cache_hit:
        assert second.answer.cache_kind == "semantic" and second.answer.citations == first.answer.citations and chain.calls == 1
    else:                                                                    # the paraphrase retrieved different chunks: refusing to reuse is correct
        assert c.rejected.get("context guard", 0) >= 1 and chain.calls == 2
