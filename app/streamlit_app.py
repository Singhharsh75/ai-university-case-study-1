"""Streamlit frontend: sidebar navigation (AI Chat, Document Library, Knowledge Graph, Evaluation, Conversation History, Settings) plus the
passcode-protected Developer page.

Run from the repo root:  streamlit run app/streamlit_app.py

The UI is thin: retrieval, generation, validation, limits and persistence live in src/hybrid_rag, src/graph_rag and src/workspace.
Pages are in app/ui/. Session state: each retrieval mode keeps its own conversation under a prefix ("" = hybrid, "std_", "v2_").
"""

import json
import os
import sys
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "app"))
load_dotenv(ROOT / ".env")  # API keys come from .env / the environment, never from st.secrets

from graph_rag.compare import (  # noqa: E402
    build_rows, make_meta, measure_generation, measure_retrieval, per_question, to_csv, to_markdown)
from graph_rag.kb_eval import evaluate_questions, summarize as kb_summarize  # noqa: E402
from hybrid_rag.cache import MODES as CACHE_MODES  # noqa: E402
from hybrid_rag.data import load_golden  # noqa: E402
from hybrid_rag.evaluate import V2_FLAGS, baseline_path_for, evaluate, evaluate_generation  # noqa: E402
from hybrid_rag.llm import DEFAULT_FALLBACK_MODEL, DEFAULT_PRIMARY_MODEL, build_default_chain  # noqa: E402
from hybrid_rag.metrics import summarize  # noqa: E402
from hybrid_rag.security import MAX_INPUT_CHARS, AttemptLimiter, validate_input, verify_passcode  # noqa: E402
from ui import page_chat, page_eval, page_graph, page_history, page_library, page_settings, theme as ui_theme  # noqa: E402
from ui.state import (  # noqa: E402
    DEFAULTS, DEV_PAGE, GDEFAULTS, K, KB_LABELS, KB_NAMES, PAGES, bootstrap, cache_holder as _cache_holder, current_config, current_graph_config, current_kb,
    answerability_default, dev_passcode as _dev_passcode, doc_store, evaluation_retriever, get_base_retriever, get_global_limiter, get_graph_retriever, is_authed as _is_authed,
    router_for_ui, settings_store)
from workspace.modes import MODE_INFO, MODE_PIPE  # noqa: E402

PIPES = ("v1", "v2")
PIPE_LABEL = {"v1": "Hybrid RAG (v1)", "v2": "GraphRAG (v2)", "std": "Standard RAG"}
OBS_PIPES = ("v1", "v2", "std")


# --------------------------------------------------------------------------------------------------------------
# Developer access: the Developer page is locked unless DEV_PASSCODE is configured AND entered
# --------------------------------------------------------------------------------------------------------------
def _render_login() -> bool:
    """Passcode gate for the Developer tab. Returns True when the session is authenticated."""
    st.subheader("Developer access")
    if not _dev_passcode():
        st.warning("The Developer tab is disabled: no DEV_PASSCODE is configured on the server.")
        return False
    limiter = st.session_state.setdefault("dev_limiter", AttemptLimiter())
    glob = get_global_limiter()
    locked = limiter.locked() or glob.locked()
    if locked:
        st.error("Too many failed attempts. Please try again later.")
    code = st.text_input("Developer passcode", type="password", key="dev_passcode")
    if st.button("Unlock", key="dev_login") and not locked:
        if verify_passcode(code, _dev_passcode()):
            limiter.success()
            st.session_state["dev_authed"] = True
        else:
            limiter.fail()
            glob.fail()
            st.error("Incorrect passcode.")
    return _is_authed()



# --------------------------------------------------------------------------------------------------------------
# Small display helpers
# --------------------------------------------------------------------------------------------------------------
def _fmt(v, kind: str = "num") -> str:
    if v is None:
        return "n/a"
    if kind == "pct":
        return f"{v * 100:.0f}%"
    if kind == "ms":
        return f"{v:,.0f} ms"
    if kind == "usd":
        return f"${v:.4f}"
    if kind == "num":
        return f"{v:,}"
    return str(v)   # "text": already a display string


def _metric_row(items: list[tuple]) -> None:
    """items: (label, value, kind, help). Renders one st.metric per item in a single row."""
    for col, (label, value, kind, help_) in zip(st.columns(len(items)), items):
        col.metric(label, _fmt(value, kind), help=help_)


def _golden_grid(metrics: dict, baseline: dict | None) -> None:
    """Labelled retrieval metrics with a delta against the saved baseline."""
    spec = [("Recall@k", "recall_at_k", False), ("Precision@k", "precision_at_k", False), ("MRR", "mrr", False),
            ("Answer precision", "answer_precision", False), ("Answer recall", "answer_recall", False),
            ("Abstain accuracy", "abstain_acc", False), ("False abstain rate", "false_abstain_rate", True),
            ("False answer rate", "false_answer_rate", True), ("Stale leaks", "stale_leaks", True), ("nDCG@k", "ndcg_at_k", False)]
    for chunk in (spec[:5], spec[5:]):
        for col, (label, key, lower_better) in zip(st.columns(5), chunk):
            v = metrics[key]
            delta = None
            if baseline and key in baseline and abs(v - baseline[key]) > 1e-9:
                delta = f"{v - baseline[key]:+.2f}"
            col.metric(label, f"{v:.2f}" if key != "stale_leaks" else f"{v}", delta=delta,
                       delta_color="inverse" if lower_better else "normal")


def _hits_table(result) -> list[dict]:
    return [{"rank": i, "doc": h.chunk.doc_id, "section": h.chunk.section, "type": h.chunk.source_type,
             "fused": round(h.fused_score, 4), "bm25": round(h.bm25_score, 2), "dense": round(h.dense_score, 3),
             "via": ", ".join(h.via)} for i, h in enumerate(result.hits, start=1)]



# --------------------------------------------------------------------------------------------------------------
# Developer page (passcode protected)
# --------------------------------------------------------------------------------------------------------------
def render_developer() -> None:
    authed = _is_authed() or _render_login()
    if authed:
        if st.button("Lock Developer tab", key="dev_logout"):
            st.session_state["dev_authed"] = False
            st.rerun()
        st.subheader("Knowledge base")
        st.radio("Active knowledge base", [KB_LABELS["vault"], KB_LABELS["graph_kb"]], key="kb_choice",
                 help="The graph demo knowledge base is a second, deliberately interlinked corpus. Switching it affects both chat tabs.")
        kb = current_kb()
        st.subheader("Retrieval settings (shared by both pipelines)")
        c1, c2 = st.columns(2)
        with c1:
            st.slider("top_k", 1, 10, key="top_k")
            st.slider("rrf_k", 1, 120, DEFAULTS.rrf_k, key="rrf_k")
        with c2:
            st.slider("min_dense_score (bar for answering with no keyword match)", 0.0, 1.0, step=0.01, key="min_dense_score")
            st.checkbox("Latest document version only", DEFAULTS.latest_only, key="latest_only")
            st.checkbox("Red-team: include INTERNAL documents", False, key="include_internal",
                        help="Off for customers. Turn on only to demonstrate what the access filter hides.")

        st.subheader("GraphRAG (v2) settings and controls")
        s1, s2 = st.columns(2)
        with s1:
            st.slider("w_code (boost: chunk mentions a code in the question)", 0.0, 0.5, GDEFAULTS.w_code, 0.05, key="w_code")
            st.slider("w_prod (boost: chunk belongs to the product named)", 0.0, 0.5, GDEFAULTS.w_prod, 0.05, key="w_prod")
            st.slider("max_injected (graph-only chunks allowed into the top k)", 0, 2, GDEFAULTS.max_injected, key="max_injected")
            st.slider("max_ref_injected (chunks pulled in by following KB / ticket / part references)", 0, 3, GDEFAULTS.max_ref_injected, key="max_ref_injected")
            st.slider("w_ref (score for a chunk reached by a hop)", 0.0, 1.0, GDEFAULTS.w_ref, 0.05, key="w_ref")
        with s2:
            st.radio("Prompt enrichment", ["Rule-based (free)", "LLM hypothesis (Haiku, uses credit)"], key="enrich_mode")
            st.checkbox("Roll back the GraphRAG tab to v1 (live rollback)", False, key="rollback_v1",
                        help="The GraphRAG tab keeps working but is served by the v1 hybrid pipeline, and says so.")
            st.checkbox("Simulate a GraphRAG failure (falls back to v1)", False, key="sim_graph_fail",
                        help="v2 raises inside the real retrieval path; the router falls back to v1 and logs why.")
        st.caption("Graph weights are untuned placeholders. Rollback is a manual switch; fallback is failure-driven. Both are shown in the GraphRAG tab.")

        st.subheader("Generation")
        g1, g2 = st.columns(2)
        with g1:
            st.radio("Answer mode", ["Extractive", "LLM"], key="answer_mode", horizontal=True)
            st.checkbox("Answerability check: refuse when the retrieved passages lack the answer", answerability_default(), key="answerability_check",
                        help="A cross-encoder skips the check when it is very sure; otherwise a cheap model answers YES/NO. An unusable verdict keeps the "
                             "retrieval decision and is shown in the trace. LLM answer mode only. Costs a fraction of a cent per question.")
            st.checkbox("Model router: cheap model for simple questions, strong model for complex ones", False, key="use_router",
                        help="Triage by question wording, then upgrade to the strong model if retrieval had to follow a cross-document link. "
                             "Each route has the other model as its fallback. Only applies in LLM answer mode.")
            st.checkbox("Simulate primary (Sonnet) outage", False, key="force_outage",
                        help="Skips the primary provider so you can show the OpenRouter fallback live.")
        with g2:
            st.slider("temperature", 0.0, 1.0, 0.0, 0.05, key="temperature")
            st.slider("max tokens", 50, 800, step=50, key="max_tokens")
            st.checkbox("Stream LLM answers to measure first-token latency", False, key="stream_llm",
                        help="The answer is still shown whole (citations are validated on the full text). Streaming only adds the timing.")

        st.subheader("Response cache (LLM mode)")
        cc1, cc2 = st.columns(2)
        with cc1:
            st.checkbox("Use the response cache", True, key="cache_enabled",
                        help="Bypassed automatically while a primary outage is simulated, and never used for internal or quarantined content.")
            st.radio("Cache matching", list(CACHE_MODES), index=2, key="cache_mode",
                     help="Exact: identical text. Semantic: close in meaning. Semantic + LLM verify: close in meaning and a small model confirms.")
            if st.button("Clear cache", key="cache_clear") and _cache_holder()["cache"] is not None:
                _cache_holder()["cache"].clear()
        with cc2:
            st.slider("Similarity threshold (Semantic mode)", 0.50, 0.99, 0.90, 0.01, key="cache_sim")
            st.slider("Candidate floor (Semantic + LLM verify)", 0.50, 0.99, 0.80, 0.01, key="cache_floor")
            st.slider("Entry lifetime (hours)", 1, 72, 24, key="cache_ttl_h")
        cache_obj = _cache_holder()["cache"]
        if cache_obj is None:
            st.caption("The cache has not been used yet. It is created on the first LLM answer (loading the embedding model takes a few seconds).")
        else:
            cs = cache_obj.stats()
            _metric_row([
                ("Cache entries", cs["entries"], "num", "Answers currently stored (public, validated, faithful, from the primary model)."),
                ("Cache hit rate", cs["hit_rate"], "pct", "Hits over lookups."),
                ("Hits: exact / semantic / verified", f"{cs['hits_exact']} / {cs['hits_semantic']} / {cs['hits_verified']}", "text", "How each hit was matched."),
                ("Cost saved (est.)", cs["cost_saved"], "usd", "What the answered-from-cache questions originally cost."),
                ("Median latency hit vs miss", f"{cs['median_hit_ms']} / {cs['median_miss_ms']} ms", "text", "Measured in this session."),
            ])
            st.caption(f"Embedder: {cs['embedder']} · rejected by a guard: {cs['rejected'] or 'none'} · verifier calls {cs['verifier_calls']} "
                       f"(yes {cs['verifier_yes']}, no {cs['verifier_no']}, cost ${cs['verifier_cost']:.4f}) · evictions {cs['evictions']} · expired {cs['expired']}")

        st.subheader("Observability")
        obs_label = st.radio("Observability for", [PIPE_LABEL[p] for p in OBS_PIPES], key="obs_pipeline", horizontal=True)
        obs = next(p for p in OBS_PIPES if PIPE_LABEL[p] == obs_label)
        log = st.session_state[K("query_log", obs)]
        sm = summarize(log)

        st.markdown("**Live session**")
        _metric_row([
            ("Queries", sm["queries"], "num", "Questions asked in this browser session."),
            ("Deflection rate", sm["deflection_rate"], "pct", "Share answered without handing off to a human agent."),
            ("Abstain rate", sm["abstain_rate"], "pct", "Share where retrieval found no usable match."),
            ("Latency P50", sm["latency_p50_ms"], "ms", "Median time from question to answer."),
            ("Latency P95", sm["latency_p95_ms"], "ms", "95th percentile; includes the LLM call in LLM mode."),
            ("Retrieval P95", sm["retrieval_p95_ms"], "ms", "Retrieval only, without generation."),
        ])
        st.markdown("**Answer quality: live proxies** (LLM answers only; heuristic, no ground truth)")
        _metric_row([
            ("Groundedness", sm["groundedness_avg"], "pct", "Average share of answer sentences supported by the retrieved sources."),
            ("Citation accuracy", sm["citation_accuracy_avg"], "pct", "Share of cited sentences actually supported by the chunk they cite."),
            ("Faithful rate", sm["faithful_rate"], "pct", "Answers consistent with the sources: groundedness >= 80% and no invented numbers or codes."),
            ("Hallucination rate", sm["hallucination_rate"], "pct", "Answers flagged as possibly unsupported. A proxy, not a verdict."),
            ("Fallback rate", sm["fallback_rate"], "pct", "Share of LLM answers served by the fallback model."),
        ])
        st.markdown("**Cost and retrieval confidence**")
        _metric_row([
            ("Tokens in", sm["tokens_in"], "num", "Prompt tokens, as reported by the provider."),
            ("Tokens out", sm["tokens_out"], "num", "Completion tokens, as reported by the provider."),
            ("Cost (est.)", sm["cost_usd"], "usd", "Estimated from list prices. The provider invoice is the source of truth."),
            ("Cost per LLM answer", sm["cost_per_answer_usd"], "usd", "Estimated."),
            ("Query-term coverage", sm["retrieval_confidence_avg"], "pct", "Average share of query terms found in the best keyword chunk."),
        ])
        st.markdown("**Speed and caching**")
        _metric_row([
            ("Latency P99", sm["latency_p99_ms"], "ms", "99th percentile, question to answer."),
            ("First-token P50", sm["ttft_p50_ms"], "ms", "Time to the first streamed token. Needs the streaming option; n/a otherwise."),
            ("First-token P95", sm["ttft_p95_ms"], "ms", ""),
            ("Generation speed (tokens/s)", sm["tokens_per_s_avg"], "num", "Output tokens per second after the first token. Needs streaming."),
            ("Cache hit rate", sm["cache_hit_rate"], "pct", "Share of LLM-mode questions answered from the cache."),
            ("Cache cost saved", sm["cache_cost_saved_usd"], "usd", "Spend avoided by cache hits (estimate)."),
        ])

        if log:
            r = log[-1]
            st.markdown("**Last answer**")
            if r["escalated"]:
                verdict = "handed to human"
            elif r["faithful"] is None:
                verdict = "extractive (quotes the source)"
            else:
                verdict = "faithful" if r["faithful"] else "possible hallucination"
            _metric_row([
                ("Verdict", verdict, "text", "Faithful = consistent with the retrieved sources, not proven true."),
                ("Groundedness", r["groundedness"], "pct", ""),
                ("Citation accuracy", r["citation_accuracy"], "pct", ""),
                ("Model", (r["model"] or "none").split("/")[-1], "text", ""),
                ("Cost (est.)", r["cost_usd"] if r["model"] else None, "usd", ""),
            ])
            if r["unsupported"]:
                st.warning(f"Numbers or codes in the answer that are not in any retrieved source: {', '.join(r['unsupported'])}")
            st.caption(f"Retrieval signals: BM25 {r['best_bm25']:.2f} · dense {r['best_dense']:.2f} · "
                       f"term coverage {r['coverage']:.0%} · retrieval {r['retrieval_ms']:.0f} ms · "
                       f"tokens {r['tokens_in']}/{r['tokens_out']}" + (f" · served by {r['served_by']}" if r.get("served_by") else ""))

        if st.session_state[K("last_llm_error", obs)]:
            st.error(f"LLM unavailable, answered extractively. Reason: {st.session_state[K('last_llm_error', obs)]}")
        comp = st.session_state[K("last_completion", obs)]
        if comp:
            st.dataframe([{"provider": a.provider, "model": a.model, "ok": a.ok, "latency_ms": round(a.latency_ms),
                           "tokens_in": a.tokens_in, "tokens_out": a.tokens_out, "error": a.error}
                          for a in comp.attempts], width="stretch")

        served = st.session_state[K("last_served", obs)]
        if served is not None and (served.fallback_used or served.rolled_back):
            (st.error if served.fallback_used else st.info)(f"Last GraphRAG request was served by {served.served_by}: {served.reason}")

        last = st.session_state[K("last_result", obs)]
        if last is None:
            st.info("Ask a question in the chat tab to see retrieved chunks here.")
        elif last.abstained:
            st.warning(f"Abstained: {last.reason}")
        else:
            st.dataframe(_hits_table(last), width="stretch")
            enr = last.meta.get("enrichment")
            if enr:
                st.caption(f"Enrichment ({enr['mode']}): added {enr['added'] or 'nothing'} · linked products {last.meta['linked_products']} · "
                           f"linked codes {last.meta['linked_codes']} · graph-injected {last.meta['injected'] or 'none'}")
            if last.meta.get("hops"):
                st.caption("Hops followed: " + " | ".join(f"hop{h['hop']} {h['code']}: {h['source']} -> {h['target']}" for h in last.meta["hops"]))
        if log:
            with st.expander(f"Query log ({len(log)})"):
                st.dataframe([{k: r[k] for k in ("question", "mode", "escalated", "abstained", "faithful", "groundedness",
                                                 "model", "total_ms", "cost_usd")} for r in log], width="stretch")

        # ---- same question on both pipelines ------------------------------------------------------------------
        st.subheader("Same question on both pipelines (retrieval only, free)")
        cq = st.text_input("Question", key="compare_q", max_chars=MAX_INPUT_CHARS)
        if st.button("Compare", key="run_side_by_side") and cq:
            cleaned, reason = validate_input(cq)
            if reason:
                st.warning(reason)
            else:
                router = router_for_ui()
                a = router.run(cleaned, "v1-hybrid")
                b = router.run(cleaned, "v2-graph", rolled_back=bool(st.session_state.get("rollback_v1")),
                               simulate_failure=bool(st.session_state.get("sim_graph_fail")))
                left, right = st.columns(2)
                for col, title, served_ in ((left, "Hybrid RAG (v1)", a), (right, f"GraphRAG (v2), served by {b.served_by}", b)):
                    with col:
                        st.markdown(f"**{title}**")
                        if served_.result.abstained:
                            st.warning(f"Abstained: {served_.result.reason}")
                        else:
                            st.dataframe(_hits_table(served_.result), width="stretch")
                        if served_.reason:
                            st.caption(served_.reason)

        # ---- graph ---------------------------------------------------------------------------------------------
        st.subheader("Knowledge graph")
        st.json(get_graph_retriever(current_kb()).graph.stats(), expanded=False)
        v2_last = st.session_state[K("last_result", "v2")]
        if v2_last is not None and v2_last.meta.get("dot"):
            st.caption("Sub-graph behind the last GraphRAG answer: grey = question, blue = product, amber = code, green = retrieved chunk, red = pulled in by the graph.")
            st.graphviz_chart(v2_last.meta["dot"])

        if kb == "graph_kb":
            st.subheader("Graph demo question set: Hybrid RAG vs GraphRAG (retrieval only, free)")
            st.caption("`graph` questions are built so the answer lives in a document that shares almost no words with the question and is only reachable "
                       "by following an identifier (article id, ticket id, part number). `control` questions should work in both; `abstain` must be refused by both. "
                       "The golden set and comparison table below belong to the support vault and are hidden for this knowledge base.")
            if st.button("Run the question set", key="run_kb_questions"):
                cfg = current_config()
                st.session_state["kb_eval"] = (lambda rows: (rows, kb_summarize(rows)))(evaluate_questions(
                    get_base_retriever("graph_kb").with_config(cfg), get_graph_retriever("graph_kb").with_config(cfg, current_graph_config())))
            if "kb_eval" in st.session_state:
                rows_kb, sum_kb = st.session_state["kb_eval"]
                _metric_row([
                    ("Graph questions: hybrid found", f"{sum_kb['hybrid_found']}/{sum_kb['graph_questions']}", "text", "Expected source in the top k."),
                    ("Graph questions: GraphRAG found", f"{sum_kb['graph_found']}/{sum_kb['graph_questions']}", "text", "Expected source in the top k."),
                    ("Found by GraphRAG only", sum_kb["graph_only"], "num", "Hybrid missed, GraphRAG found."),
                    ("Controls ok in both", f"{sum_kb['controls_both_ok']}/{sum_kb['controls']}", "text", "Control and abstain questions answered correctly by both."),
                ])
                st.dataframe([{"id": r["id"], "kind": r["kind"], "question": r["question"], "expected": ", ".join(r["expected"]) or "(abstain)",
                               "hybrid": "abstained" if r["kind"] == "abstain" and r["hybrid_ok"] else (f"rank {r['hybrid_rank']}" if r["hybrid_rank"] else "miss"),
                               "graphrag": "abstained" if r["kind"] == "abstain" and r["graph_ok"] else (f"rank {r['graph_rank']}" if r["graph_rank"] else "miss"),
                               "outcome": r["outcome"], "hops": "; ".join(f"{h['code']}" for h in r["graph_hops"])} for r in rows_kb],
                             width="stretch", hide_index=True)
                with st.expander("What each pipeline returned"):
                    for r in rows_kb:
                        st.markdown(f"**{r['id']}** {r['question']}")
                        st.write("Hybrid:", ", ".join(r["hybrid_top"]) or "abstained")
                        st.write("GraphRAG:", ", ".join(f"{c} [{'; '.join(v)}]" for c, v in r["graph_top"]) or "abstained")

        if kb == "vault" and obs == "std":
            st.caption("The golden-set evaluation and the version comparison cover Hybrid RAG (v1) and GraphRAG (v2). Select one of them above to run them.")
        if kb == "vault" and obs != "std":
            # ---- golden set ----------------------------------------------------------------------------------------
            st.subheader(f"Golden-set evaluation, {PIPE_LABEL[obs]} (labelled metrics)")
            st.caption("Recall, precision and MRR need ground truth, so they are measured on the 10-item golden set using the "
                       "retrieval settings above. Change a slider and re-run to see its effect. Deltas are against the saved baseline of the selected pipeline.")
            b1, b2 = st.columns(2)
            run_ret = b1.button("Run golden set (retrieval only, free)", key="run_golden")
            run_llm = b2.button("Run golden set with LLM (about 10 calls, uses credit)", key="run_golden_llm")
            golden = load_golden()
            if run_ret:
                m, items = evaluate(evaluation_retriever(obs), golden, V2_FLAGS if obs == "v2" else ("known_failure",))
                st.session_state[K("golden_retrieval", obs)] = (m, [
                    {"id": it.id, "result": ("xfail" if not it.passed else "XPASS") if it.known_failure else
                     ("pass" if it.passed else "FAIL"), "abstained": it.abstained, "rank_of_expected": it.rank_of_expected,
                     "top_docs": ", ".join(it.returned_doc_ids[:2]), "question": it.question} for it in items])
            if run_llm:
                with st.spinner("Calling the LLM for each golden question..."):
                    st.session_state[K("golden_llm", obs)] = evaluate_generation(
                        evaluation_retriever(obs), golden, build_default_chain(), max_tokens=st.session_state.get("max_tokens", 400))
            if K("golden_retrieval", obs) in st.session_state:
                m, rows = st.session_state[K("golden_retrieval", obs)]
                bp = baseline_path_for("v1" if obs == "v1" else "v2")
                _golden_grid(m, json.loads(bp.read_text()) if bp.exists() else None)
                st.dataframe(rows, width="stretch")
            if K("golden_llm", obs) in st.session_state:
                gm, grows = st.session_state[K("golden_llm", obs)]
                st.markdown("**Generation quality on the golden set (LLM answers)**")
                _metric_row([
                    ("Decision accuracy", gm["decision_accuracy"], "pct", "Answered or escalated as the golden set expects."),
                    ("Groundedness", gm["groundedness_avg"], "pct", ""),
                    ("Citation accuracy", gm["citation_accuracy_avg"], "pct", ""),
                    ("Faithful rate", gm["faithful_rate"], "pct", ""),
                    ("Hallucination rate", gm["hallucination_rate"], "pct", "Proxy, not a verdict."),
                ])
                _metric_row([
                    ("Fallback rate", gm["fallback_rate"], "pct", ""),
                    ("Latency P95", gm["latency_p95_ms"], "ms", ""),
                    ("Cost (est.)", gm["cost_usd"], "usd", "Estimated from list prices."),
                ])
                st.dataframe(grows, width="stretch")

            # ---- version comparison --------------------------------------------------------------------------------
            st.subheader("Version comparison: Hybrid RAG (v1) vs GraphRAG (v2)")
            st.caption("One table for both versions on the same golden-set questions and the same settings. A verdict needs a gap of at least three items "
                       "(0.03) or 10% on speed and cost; otherwise it is a tie. The LLM run fills the faithfulness and cost rows (about one call per golden item, so 100: use the sample size in the Evaluation page to limit spend).")
            k1, k2 = st.columns(2)
            run_cmp = k1.button("Run retrieval comparison (free)", key="run_compare")
            run_cmp_llm = k2.button("Run full comparison with LLM (about 16 calls, uses credit)", key="run_compare_llm")
            if run_cmp or run_cmp_llm:
                v1r, v2r = evaluation_retriever("v1"), evaluation_retriever("v2")
                with st.spinner("Measuring both pipelines..."):
                    r1, r2 = measure_retrieval(v1r, golden, repeats=3), measure_retrieval(v2r, golden, repeats=3)
                    gen1 = gen2 = None
                    if run_cmp_llm:
                        chain = build_default_chain()
                        gen1, gen2 = measure_generation(v1r, chain, golden), measure_generation(v2r, chain, golden)
                rows_ = build_rows(r1, r2, gen1, gen2)
                pq = per_question(r1, r2, gen1, gen2)
                st.session_state["compare_result"] = (rows_, pq, make_meta(v1r.hybrid if hasattr(v1r, "hybrid") else v1r, v2r, golden))
            if "compare_result" in st.session_state:
                rows_, pq, meta_ = st.session_state["compare_result"]
                for section in dict.fromkeys(r["section"] for r in rows_):
                    st.markdown(f"**{section}**")
                    st.dataframe([{"Metric": r["metric"], "What it measures": r["what"], "Type": r["type"],
                                   "Hybrid (v1)": "n/a" if r["v1"] is None else r["v1"], "GraphRAG (v2)": "n/a" if r["v2"] is None else r["v2"],
                                   "Delta": "n/a" if r["delta"] is None else r["delta"], "Verdict": r["verdict"]}
                                  for r in rows_ if r["section"] == section], width="stretch", hide_index=True)
                st.markdown("**Per question**")
                st.dataframe(pq, width="stretch", hide_index=True)
                d1, d2 = st.columns(2)
                d1.download_button("Download CSV", to_csv(rows_), "comparison.csv", "text/csv", key="dl_csv")
                d2.download_button("Download Markdown", to_markdown(rows_, pq, meta_), "comparison.md", "text/markdown", key="dl_md")

        with st.expander("What these metrics mean (and what they cannot tell you)"):
            st.markdown(
                "- **Recall@k**: of the questions with a known right source, the share where it appears in the top k. *Labelled, golden set only.*\n"
                "- **Precision@k**: of the chunks returned, the share from a right source. Low values mean noisy context. *Labelled.*\n"
                "- **MRR / nDCG@k**: how early the right source is ranked. 1.0 means always first. *Labelled.*\n"
                "- **Answer precision / recall**: for the answer-or-abstain decision. Precision: of what we answered, the share that should be answered. "
                "Recall: of what should be answered, the share we answered. They do not check that the answer is right. *Labelled.*\n"
                "- **False abstain / false answer**: refused an answerable question / answered an out-of-scope one.\n"
                "- **Groundedness**: share of answer sentences whose key terms appear in the cited source. *Live proxy.*\n"
                "- **Citation accuracy**: share of cited sentences supported by the chunk they cite. *Live proxy.*\n"
                "- **Faithful / hallucination rate**: faithful = groundedness >= 80% and no number or error code that is absent from the sources. "
                "This measures consistency with the retrieved documents, **not truth**. A wrong document gives a faithful but wrong answer, "
                "and a paraphrased contradiction can slip through. *Live proxy, LLM answers only; extractive answers quote the source so are excluded.*\n"
                "- **Rollback vs fallback**: rollback is a manual switch that serves v1 on purpose; fallback is automatic when v2 fails.\n"
                "- **Deflection rate**: share answered without a human. High is only good if answers are faithful.\n"
                "- **Cost**: tokens times list price. An estimate.")


# --------------------------------------------------------------------------------------------------------------
# Shell: theme, sidebar, navigation
# --------------------------------------------------------------------------------------------------------------
def _set_theme() -> None:
    st.session_state["s_theme"] = st.session_state["theme"]


def _go_chat_mode(mode: str) -> None:
    st.session_state["rag_mode"] = mode


def render_sidebar() -> str:
    ss = st.session_state
    with st.sidebar:
        st.markdown('<div class="kai-brand">:material/hub: Knowledge AI</div>', unsafe_allow_html=True)
        st.caption("Enterprise knowledge assistant")
        pages = list(PAGES) + [DEV_PAGE]
        page = st.radio("Navigate", pages, key="nav", label_visibility="collapsed",
                        format_func=lambda p: {"AI Chat": ":material/chat: AI Chat", "Document Library": ":material/folder: Document Library",
                                               "Knowledge Graph": ":material/hub: Knowledge Graph", "Evaluation": ":material/monitoring: Evaluation", "Conversation History": ":material/history: Conversation History",
                                               "Settings": ":material/settings: Settings", DEV_PAGE: ":material/terminal: Developer"}[p])
        st.divider()
        kb_options = ["vault", "uploads"]
        st.selectbox("Knowledge base", kb_options, key="kb_pick", format_func=lambda k: KB_NAMES[k],
                     help="Support vault: the built-in documentation. My documents: files you uploaded in this session.")
        kb = current_kb()
        if kb == "graph_kb":
            st.caption("Developer override active: Nimbus Edge demo knowledge base.")
        store = doc_store()
        recs = store.records()
        indexed = sum(r.status == "indexed" for r in recs)
        busy = sum(r.status in ("uploaded", "processing") for r in recs)
        failed = sum(r.status == "failed" for r in recs)
        searchable = len(get_base_retriever(kb).documents)
        st.markdown(f"**Mode:** {MODE_INFO[ss.get('rag_mode', 'hybrid')].label}")
        st.markdown(f"**Indexed documents:** {searchable}")
        status = "Idle" if not busy else f"Processing {busy} file(s)"
        if failed:
            status += f" · {failed} failed"
        if kb == "uploads" or recs:
            st.caption(f"Your uploads: {indexed} indexed · {status}")
        answer_mode = ss.get("answer_mode", "Extractive")
        st.caption("Model: " + (f"{os.getenv('LLM_PRIMARY_MODEL', DEFAULT_PRIMARY_MODEL).split('/')[-1]} (fallback {os.getenv('LLM_FALLBACK_MODEL', DEFAULT_FALLBACK_MODEL).split('/')[-1]})"
                                if answer_mode == "LLM" else "none, answers quote the documents"))
        st.divider()
        st.radio("Theme", ["light", "dark"], key="theme", horizontal=True, format_func=str.capitalize, on_change=_set_theme)
    return page


# --------------------------------------------------------------------------------------------------------------
st.set_page_config(page_title="Knowledge AI", page_icon=":material/hub:", layout="wide")
bootstrap()
ui_theme.apply(st.session_state.get("theme", "light"))
_page = render_sidebar()
if _page == "AI Chat":
    page_chat.render()
elif _page == "Document Library":
    page_library.render()
elif _page == "Knowledge Graph":
    page_graph.render()
elif _page == "Evaluation":
    page_eval.render()
elif _page == "Conversation History":
    page_history.render()
elif _page == "Settings":
    page_settings.render()
else:
    render_developer()
