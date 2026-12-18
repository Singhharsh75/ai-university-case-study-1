"""Streamlit frontend: Hybrid RAG tab, GraphRAG tab, Developer tab (passcode protected).

Run from the repo root:  streamlit run app/streamlit_app.py

The UI is thin: retrieval, generation, validation and limits live in src/hybrid_rag (answer_question) and src/graph_rag.
Session state: the Hybrid tab uses un-prefixed keys (messages, query_log, ...). The GraphRAG tab uses the same names
with a "v2_" prefix, so the two conversations never mix.
"""

import json
import os
import sys
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
load_dotenv(ROOT / ".env")  # API keys come from .env / the environment, never from st.secrets

from graph_rag import GraphConfig, PipelineRouter, RoutedRetriever, build_graph_retriever  # noqa: E402
from graph_rag.compare import (  # noqa: E402
    build_rows, make_meta, measure_generation, measure_retrieval, per_question, to_csv, to_markdown)
from hybrid_rag import RetrieverConfig  # noqa: E402
from graph_rag.kb_eval import evaluate_questions, summarize as kb_summarize  # noqa: E402
from hybrid_rag.data import load_documents, load_golden, load_graph_questions, load_kb_documents  # noqa: E402
from hybrid_rag.evaluate import baseline_path_for, evaluate, evaluate_generation  # noqa: E402
from hybrid_rag.llm import build_default_chain  # noqa: E402
from hybrid_rag.metrics import summarize  # noqa: E402
from hybrid_rag.retriever import HybridRetriever  # noqa: E402
from hybrid_rag.security import (  # noqa: E402
    MAX_INPUT_CHARS, AttemptLimiter, BudgetTracker, Guard, SecurityContext, sanitize_output, validate_input, verify_passcode)
from hybrid_rag.service import answer_question  # noqa: E402

DEFAULTS = RetrieverConfig()
GDEFAULTS = GraphConfig()
PIPES = ("v1", "v2")
PIPE_LABEL = {"v1": "Hybrid RAG (v1)", "v2": "GraphRAG (v2)"}
KB_LABELS = {"vault": "Support vault (default)", "graph_kb": "Nimbus Edge graph demo knowledge base (docs/knowledge_base)"}

# Quick-start questions shown as buttons. Each must be answerable from the vault
# (tests/test_app.py checks that none of them escalates).
SUGGESTIONS = [
    "How do I reset my X1 router?",
    "What does error E-1042 mean?",
    "My Wi-Fi keeps dropping, what can I do?",
    "How do I update the firmware?",
    "How do I fix a paper jam on my P2 printer?",
    "How do I return a product?",
    "I forgot my portal password",
    "What does error P-40 mean?",
]


def K(name: str, pipe: str = "v1") -> str:
    """Session-state key for a pipeline. v1 keeps the original un-prefixed names."""
    return name if pipe == "v1" else f"v2_{name}"


# --------------------------------------------------------------------------------------------------------------
# Security: the Developer tab is locked unless DEV_PASSCODE is configured AND entered
# --------------------------------------------------------------------------------------------------------------
def _dev_passcode() -> str:
    return os.getenv("DEV_PASSCODE", "")     # read at run time; empty means "not configured", which locks the tab


def _is_authed() -> bool:
    return bool(_dev_passcode()) and bool(st.session_state.get("dev_authed", False))


def current_kb() -> str:
    """Only an authenticated developer session may switch knowledge base; everyone else always gets the support vault."""
    return "graph_kb" if _is_authed() and st.session_state.get("kb_choice") == KB_LABELS["graph_kb"] else "vault"


@st.cache_resource
def get_shared_budget() -> BudgetTracker:
    """One daily spend cap shared by every session in this server process."""
    return BudgetTracker(float(os.getenv("LLM_DAILY_BUDGET_USD", "1.0")))


@st.cache_resource
def get_global_limiter() -> AttemptLimiter:
    """Passcode-guessing limiter across ALL sessions, so opening a new tab does not reset the attempt counter."""
    return AttemptLimiter(max_attempts=20, window_s=300.0, lockout_s=300.0)


def get_guard() -> Guard:
    if "guard" not in st.session_state:
        st.session_state["guard"] = Guard(rate_limit=int(os.getenv("RATE_LIMIT_PER_MIN", "10")), budget=get_shared_budget())
    return st.session_state["guard"]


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
# Retrievers and configuration
# --------------------------------------------------------------------------------------------------------------
@st.cache_resource
def get_base_retriever(kb: str = "vault") -> HybridRetriever:
    """Build the indexes once per server process and knowledge base. Query-time settings are applied via with_config()."""
    return HybridRetriever(load_kb_documents() if kb == "graph_kb" else load_documents())


@st.cache_resource
def get_graph_retriever(kb: str = "vault"):
    """The knowledge graph is static over all chunks; filters are applied at query time."""
    return build_graph_retriever(hybrid=get_base_retriever(kb))


def suggestions_for(kb: str) -> list[str]:
    if kb == "graph_kb":
        return [q["question"] for q in load_graph_questions() if q["kind"] in ("graph", "control")][:8]
    return SUGGESTIONS


def current_config() -> RetrieverConfig:
    """Widget values feed the config, but the ACCESS TIER comes only from the security context: a customer session
    cannot reach internal documents even if the session state is tampered with."""
    ss = st.session_state
    ctx = SecurityContext("developer", bool(ss.get("include_internal"))) if _is_authed() else SecurityContext()
    cfg = RetrieverConfig(
        top_k=ss.get("top_k", DEFAULTS.top_k),
        rrf_k=ss.get("rrf_k", DEFAULTS.rrf_k),
        min_dense_score=ss.get("min_dense_score", DEFAULTS.min_dense_score),
        latest_only=ss.get("latest_only", DEFAULTS.latest_only),
    )
    return ctx.clamp(cfg)


def current_graph_config() -> GraphConfig:
    ss = st.session_state
    return GraphConfig(w_code=ss.get("w_code", GDEFAULTS.w_code), w_prod=ss.get("w_prod", GDEFAULTS.w_prod),
                       max_injected=ss.get("max_injected", GDEFAULTS.max_injected),
                       w_ref=ss.get("w_ref", GDEFAULTS.w_ref), max_ref_injected=ss.get("max_ref_injected", GDEFAULTS.max_ref_injected),
                       enrich_mode="llm" if str(ss.get("enrich_mode", "")).startswith("LLM") else "rule")


def router_for_ui() -> PipelineRouter:
    return PipelineRouter(get_base_retriever(current_kb()), get_graph_retriever(current_kb())).with_config(current_config(), current_graph_config())


def retriever_for(pipe: str):
    if pipe == "v1":
        return get_base_retriever(current_kb()).with_config(current_config())
    return RoutedRetriever(router_for_ui(), "v2-graph", rolled_back=bool(st.session_state.get("rollback_v1")),
                           simulate_failure=bool(st.session_state.get("sim_graph_fail")))


def evaluation_retriever(pipe: str):
    cfg = current_config()
    return get_base_retriever(current_kb()).with_config(cfg) if pipe == "v1" else get_graph_retriever(current_kb()).with_config(cfg, current_graph_config())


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
# Page
# --------------------------------------------------------------------------------------------------------------
st.set_page_config(page_title="Support knowledge assistant", layout="wide")
for _p in PIPES:
    for _name, _default in (("messages", []), ("latencies_ms", []), ("last_result", None), ("last_completion", None),
                            ("last_llm_error", ""), ("query_log", []), ("last_served", None)):
        st.session_state.setdefault(K(_name, _p), list(_default) if isinstance(_default, list) else _default)

hyb_tab, graph_tab, dev_tab = st.tabs(["Hybrid RAG", "GraphRAG", "Developer"])

# --- Developer tab is built first so its widget values exist before the chat tabs read them.
with dev_tab:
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
            st.slider("top_k", 1, 10, DEFAULTS.top_k, key="top_k")
            st.slider("rrf_k", 1, 120, DEFAULTS.rrf_k, key="rrf_k")
        with c2:
            st.slider("min_dense_score (bar for answering with no keyword match)", 0.0, 1.0,
                      DEFAULTS.min_dense_score, 0.01, key="min_dense_score")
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
            st.checkbox("Simulate primary (Sonnet) outage", False, key="force_outage",
                        help="Skips the primary provider so you can show the OpenRouter fallback live.")
        with g2:
            st.slider("temperature", 0.0, 1.0, 0.0, 0.05, key="temperature")
            st.slider("max tokens", 50, 800, 400, 50, key="max_tokens")

        st.subheader("Observability")
        obs_label = st.radio("Observability for", [PIPE_LABEL["v1"], PIPE_LABEL["v2"]], key="obs_pipeline", horizontal=True)
        obs = "v1" if obs_label == PIPE_LABEL["v1"] else "v2"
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
                          for a in comp.attempts], use_container_width=True)

        served = st.session_state[K("last_served", obs)]
        if served is not None and (served.fallback_used or served.rolled_back):
            (st.error if served.fallback_used else st.info)(f"Last GraphRAG request was served by {served.served_by}: {served.reason}")

        last = st.session_state[K("last_result", obs)]
        if last is None:
            st.info("Ask a question in the chat tab to see retrieved chunks here.")
        elif last.abstained:
            st.warning(f"Abstained: {last.reason}")
        else:
            st.dataframe(_hits_table(last), use_container_width=True)
            enr = last.meta.get("enrichment")
            if enr:
                st.caption(f"Enrichment ({enr['mode']}): added {enr['added'] or 'nothing'} · linked products {last.meta['linked_products']} · "
                           f"linked codes {last.meta['linked_codes']} · graph-injected {last.meta['injected'] or 'none'}")
            if last.meta.get("hops"):
                st.caption("Hops followed: " + " | ".join(f"hop{h['hop']} {h['code']}: {h['source']} -> {h['target']}" for h in last.meta["hops"]))
        if log:
            with st.expander(f"Query log ({len(log)})"):
                st.dataframe([{k: r[k] for k in ("question", "mode", "escalated", "abstained", "faithful", "groundedness",
                                                 "model", "total_ms", "cost_usd")} for r in log], use_container_width=True)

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
                            st.dataframe(_hits_table(served_.result), use_container_width=True)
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
                             use_container_width=True, hide_index=True)
                with st.expander("What each pipeline returned"):
                    for r in rows_kb:
                        st.markdown(f"**{r['id']}** {r['question']}")
                        st.write("Hybrid:", ", ".join(r["hybrid_top"]) or "abstained")
                        st.write("GraphRAG:", ", ".join(f"{c} [{'; '.join(v)}]" for c, v in r["graph_top"]) or "abstained")

        if kb == "vault":
            # ---- golden set ----------------------------------------------------------------------------------------
            st.subheader(f"Golden-set evaluation, {PIPE_LABEL[obs]} (labelled metrics)")
            st.caption("Recall, precision and MRR need ground truth, so they are measured on the 10-item golden set using the "
                       "retrieval settings above. Change a slider and re-run to see its effect. Deltas are against the saved baseline of the selected pipeline.")
            b1, b2 = st.columns(2)
            run_ret = b1.button("Run golden set (retrieval only, free)", key="run_golden")
            run_llm = b2.button("Run golden set with LLM (about 10 calls, uses credit)", key="run_golden_llm")
            golden = load_golden()
            if run_ret:
                m, items = evaluate(evaluation_retriever(obs), golden)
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
                st.dataframe(rows, use_container_width=True)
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
                st.dataframe(grows, use_container_width=True)

            # ---- version comparison --------------------------------------------------------------------------------
            st.subheader("Version comparison: Hybrid RAG (v1) vs GraphRAG (v2)")
            st.caption("One table for both versions on the same 10 questions and the same settings. A verdict needs a gap of at least one item "
                       "(0.1) or 10% on speed and cost; otherwise it is a tie. The LLM run fills the faithfulness and cost rows (about 16 calls).")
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
                                  for r in rows_ if r["section"] == section], use_container_width=True, hide_index=True)
                st.markdown("**Per question**")
                st.dataframe(pq, use_container_width=True, hide_index=True)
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
# Chat tabs
# --------------------------------------------------------------------------------------------------------------
def render_chat(pipe: str) -> None:
    is_v2 = pipe == "v2"
    st.title("Support knowledge assistant" + (" · GraphRAG" if is_v2 else ""))
    st.caption("Answers come only from our documentation, with sources. If it isn't documented, we pass you to a human agent.")
    if is_v2:
        if st.session_state.get("rollback_v1"):
            st.info("This tab is currently rolled back: answers are served by the Hybrid RAG (v1) pipeline.")
        if st.session_state.get("sim_graph_fail"):
            st.warning("GraphRAG failure is being simulated: answers fall back to the Hybrid RAG (v1) pipeline.")
    for m in st.session_state[K("messages", pipe)]:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m.get("citations"):
                with st.expander("Sources"):
                    for c in m["citations"]:
                        st.write(f"[{c['n']}] {c['doc_id']} · {c['source_type']} · {c['section']}")
            if m.get("served_by"):
                st.caption(f"served by {m['served_by']}" + (f" ({m['reason']})" if m.get("reason") else ""))

    def _ask(text: str) -> None:
        st.session_state[K("pending_question", pipe)] = text

    def _suggestion_buttons() -> None:
        cols = st.columns(4)
        for i, text in enumerate(suggestions_for(current_kb())):
            cols[i % 4].button(text, key=f"{'v2sugg' if is_v2 else 'suggest'}_{i}", on_click=_ask, args=(text,), use_container_width=True)

    if st.session_state[K("messages", pipe)]:
        with st.expander("Quick suggestions"):
            _suggestion_buttons()
    else:
        st.markdown("**Try asking:**")
        _suggestion_buttons()

    question = (st.chat_input("Ask a question about your product", max_chars=MAX_INPUT_CHARS, key=f"chat_{pipe}")
                or st.session_state.pop(K("pending_question", pipe), None))
    if not question:
        return
    retriever = retriever_for(pipe)
    mode = st.session_state.get("answer_mode", "Extractive")
    svc = answer_question(
        question, retriever=retriever, mode=mode,
        chain=build_default_chain() if mode == "LLM" else None,
        max_tokens=st.session_state.get("max_tokens", 400),
        temperature=st.session_state.get("temperature", 0.0),
        force_primary_failure=st.session_state.get("force_outage", False), guard=get_guard())
    st.session_state[K("messages", pipe)].append({"role": "user", "content": sanitize_output(svc.question)})
    if svc.blocked:   # refused before retrieval: show the reason, do not count it as a served query
        st.session_state[K("messages", pipe)].append({"role": "assistant", "content": svc.blocked, "citations": []})
        st.rerun()
    result, answer, completion, q = svc.result, svc.answer, svc.completion, svc.quality
    served = getattr(retriever, "last", None)
    st.session_state[K("last_result", pipe)] = result
    st.session_state[K("last_completion", pipe)] = completion
    st.session_state[K("last_llm_error", pipe)] = answer.llm_error
    st.session_state[K("last_served", pipe)] = served
    # latency covers retrieval + generation, so the percentiles reflect what the customer waits for
    st.session_state[K("latencies_ms", pipe)].append(svc.total_ms)
    st.session_state[K("query_log", pipe)].append({
        "question": svc.question, "mode": mode, "abstained": result.abstained, "escalated": answer.escalated,
        "retrieval_ms": svc.retrieval_ms, "total_ms": svc.total_ms, "pipeline": pipe,
        "served_by": served.served_by if served else "v1-hybrid", "pipeline_fallback": bool(served and served.fallback_used),
        "model": completion.model if completion else "", "used_fallback": bool(completion and completion.used_fallback),
        "tokens_in": completion.tokens_in if completion else 0, "tokens_out": completion.tokens_out if completion else 0,
        "cost_usd": completion.cost_usd if completion else 0.0,
        "best_bm25": result.best_bm25, "best_dense": result.best_dense, "coverage": result.coverage,
        "groundedness": q.groundedness if q else None, "citation_accuracy": q.citation_accuracy if q else None,
        "faithful": q.faithful if q else None,
        "unsupported": (q.unsupported_numbers + q.unsupported_codes) if q else [],
    })
    msg = {"role": "assistant", "content": answer.text, "citations": answer.citations}
    if is_v2 and served:
        msg.update(served_by=served.served_by, reason=served.reason)
    st.session_state[K("messages", pipe)].append(msg)
    st.rerun()


with hyb_tab:
    render_chat("v1")
with graph_tab:
    render_chat("v2")
