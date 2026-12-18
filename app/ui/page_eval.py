"""Evaluation page: every measured result in one place. Reads data/eval_results.json (written by hybrid_rag.eval_suite) and can re-run
the free offline evaluations. No retrieval or scoring logic lives here: it only displays what eval_suite and its helpers measured.

Metric types are labelled on screen: LABELLED needs ground truth (golden set); MEASURED is a timing or count; PROXY is a lexical heuristic.
"""

from __future__ import annotations

import os

import streamlit as st

from hybrid_rag import eval_suite
from hybrid_rag.data import load_golden

from . import components as ui
from .state import is_authed

PIPE_NAMES = {"standard": "Standard RAG", "v1": "Hybrid RAG (v1)", "v2": "GraphRAG (v2)"}


def _pct(v) -> str:
    return "n/a" if v is None else f"{v * 100:.0f}%"


def _kpi_row(items: list[tuple]) -> None:
    for col, (label, value, help_) in zip(st.columns(len(items)), items):
        col.metric(label, value, help=help_)


def _rerun(full: bool) -> None:
    prev = eval_suite.load()
    with st.spinner("Running every offline evaluation" + (" including MiniLM (about a minute)..." if full else " (about 20 s)...")):
        eval_suite.save(eval_suite.run_offline(minilm=full, previous=prev))
    st.rerun()


def _golden_tab(res: dict) -> None:
    g = res["golden"]
    st.markdown(f"**{g['n_items']} golden items** by category: " + ", ".join(f"{k} {v}" for k, v in g["categories"].items()) +
                ". Metrics are **labelled**: valid on this set only.")
    st.caption("Embedder: the offline HashingEmbedder (a non-semantic placeholder). The MiniLM table below uses a real semantic model.")
    rows = []
    for key, p in g["pipelines"].items():
        m = p["metrics"]
        rows.append({"Pipeline": PIPE_NAMES[key], "Passed": f"{p['passed']}/{g['n_items']}", "Recall@k": m["recall_at_k"], "Precision@k": m["precision_at_k"], "MRR": m["mrr"],
                     "nDCG@k": m["ndcg_at_k"], "Abstain acc": m["abstain_acc"], "False-answer": m["false_answer_rate"], "False-abstain": m["false_abstain_rate"],
                     "Stale leaks": m["stale_leaks"], "Retrieval P95 (ms)": p["latency"].get("lat_p95"), "QPS (1 thread)": p["latency"].get("qps_1")})
    st.dataframe(rows, hide_index=True, width="stretch")
    mini = res.get("golden_minilm")
    if mini:
        st.markdown("**Same golden set with MiniLM** (dense bar 0.5, the value the A/B sweep chose) " + f"· measured {res.get('minilm_generated', res['generated'])}")
        st.dataframe([{"Pipeline": PIPE_NAMES[k], "Passed": f"{v['passed']}/{g['n_items']}", "Recall@k": v["metrics"]["recall_at_k"], "Precision@k": v["metrics"]["precision_at_k"],
                       "MRR": v["metrics"]["mrr"], "Abstain acc": v["metrics"]["abstain_acc"], "False-answer": v["metrics"]["false_answer_rate"],
                       "False-abstain": v["metrics"]["false_abstain_rate"]} for k, v in mini.items()], hide_index=True, width="stretch")
        st.info("With a semantic embedder the three modes sit within a few items of each other, and plain dense search answers fewer out-of-scope questions "
                "than the keyword gate in hybrid. Hybrid's edge is exact codes; the keyword gate is also where the false answers come from.")
    st.markdown("**Pass rate by category (hashing embedder)**")
    cats = list(g["categories"])
    chart = {PIPE_NAMES[k]: [g["pipelines"][k]["categories"].get(c, {}).get("rate", 0) for c in cats] for k in g["pipelines"]}
    st.bar_chart({"category": cats, **chart}, x="category", y=list(chart), stack=False, height=300)
    flagged = {x["id"]: x for x in load_golden() if x.get("known_failure") or x.get("known_failure_v2")}
    items = {k: {i["id"]: i for i in p["items"]} for k, p in g["pipelines"].items()}
    failing = [{"id": i, "category": items["v1"][i]["category"], "question": items["v1"][i]["question"],
                "v1": "pass" if items["v1"][i]["passed"] else "FAIL", "v2": "pass" if items["v2"][i]["passed"] else "FAIL",
                "diagnosis": (flagged.get(i, {}).get("known_failure") or flagged.get(i, {}).get("known_failure_v2") or "")}
               for i in items["v1"] if not items["v1"][i]["passed"] or not items["v2"][i]["passed"]]
    st.markdown(f"**Documented failures ({len(failing)})**: every failing item is flagged with a diagnosis, none is hidden or relabelled. "
                f"Unexpected failures: v1 {g['pipelines']['v1']['unexpected_failures']}, v2 {g['pipelines']['v2']['unexpected_failures']}.")
    st.dataframe(failing, hide_index=True, width="stretch")


def _graph_tab(res: dict) -> None:
    kb = res["kb"]
    st.markdown("Nimbus Edge knowledge base: questions where the answer sits one or two cross-references away. "
                "The **tuned** set is the one the graph settings were developed on. The **held-out** set was written afterwards and never reworded.")
    rows = []
    for key, label in (("tuned_hashing", "Tuned questions, offline embedder"), ("heldout_hashing", "Held-out questions, offline embedder"),
                       ("tuned_minilm", "Tuned questions, MiniLM"), ("heldout_minilm", "Held-out questions, MiniLM")):
        if key in kb:
            s = kb[key]["summary"]
            rows.append({"Question set": label, "Hybrid found": f"{s['hybrid_found']}/{s['graph_questions']}", "GraphRAG found": f"{s['graph_found']}/{s['graph_questions']}",
                         "Graph-only wins": s["graph_only"], "Controls OK in both": f"{s['controls_both_ok']}/{s['controls']}"})
    st.dataframe(rows, hide_index=True, width="stretch")
    st.warning("Read this honestly: the 6-vs-0 result on the tuned set does not hold up. On held-out questions with the offline embedder GraphRAG finds 3/7 "
               "against hybrid's 2/7, and four questions are refused by both pipelines (the keyword gate, not the graph). With MiniLM the held-out gap is 7/7 against 5/7. "
               "MiniLM also exposes a v2 defect: GraphRAG misses two direct control questions that hybrid answers.")
    pick = st.selectbox("Per-question detail", [k for k in kb], format_func=lambda k: k.replace("_", " "))
    st.dataframe([{"id": r["id"], "kind": r["kind"], "question": r["question"], "hybrid": "abstained" if r["kind"] == "abstain" and r["hybrid_ok"] else (f"rank {r['hybrid_rank']}" if r["hybrid_rank"] else "miss"),
                   "graphrag": "abstained" if r["kind"] == "abstain" and r["graph_ok"] else (f"rank {r['graph_rank']}" if r["graph_rank"] else "miss"), "outcome": r["outcome"]}
                  for r in kb[pick]["rows"]], hide_index=True, width="stretch")


def _router_tab(res: dict) -> None:
    r, t = res["router"], res["router_two_stage"]
    st.markdown("Policy: small talk uses no model; a single-fact question goes to the **cheap** model; a question that needs several documents or steps goes to the **strong** model. "
                "Retrieval and the abstain gate run first either way, so a wrong route costs money or quality, never a safety control. The strong model is each route's fallback.")
    _kpi_row([("Accuracy (labelled)", _pct(r["accuracy"]), f"{r['n']} questions, labels from how an answer is built, not from the router's rules"),
              ("Under-routed", f"{r['under_route']} ({_pct(r['under_route_rate'])} of complex)", "Complex question sent to the cheap model: risk of a weaker answer."),
              ("Over-routed", f"{r['over_route']} ({_pct(r['over_route_rate'])} of simple)", "Simple question sent to the strong model: wasted money only."),
              ("Estimated saving", f"{r['cost']['saving_pct']}%", "List-price ESTIMATE vs always using the strong model; not measured spend.")])
    st.dataframe([{"actual \\ routed": a, **{p: r["matrix"][a][p] for p in ("smalltalk", "simple", "complex")}} for a in ("smalltalk", "simple", "complex")], hide_index=True)
    st.markdown(f"**Second stage (after retrieval).** On {t['n']} answered Nimbus Edge questions, wording alone under-routes {t['stage1_under']} complex questions; "
                f"upgrading when retrieval followed a cross-document link cuts that to {t['stage2_under']}, at the price of over-routing {t['stage2_over']} simple ones (accuracy "
                f"{_pct(t['stage1_accuracy'])} to {_pct(t['stage2_accuracy'])}). Over-routing only costs money, so the trade favours safety.")
    st.caption("Turn the router on in Developer, Generation, then ask questions in LLM mode; each answer's trace shows its route and why.")


def _embedder_tab(res: dict) -> None:
    ab = res.get("embedder_ab")
    if not ab:
        st.info("Run `PYTHONPATH=src python3 -m hybrid_rag.ab_embedder` to produce the embedder A/B.")
        return
    h, m = ab["hashing"], ab["minilm"]
    st.markdown(f"Hashing (offline placeholder) against MiniLM (semantic). The dense threshold is re-tuned per embedder; everything else is identical. "
                f"{ab['n_golden']} golden items, {ab['n_probe']} probe queries, measured {ab['generated']}.")
    keys = (("Golden items passed", lambda x: f"{x['passed']}/{ab['n_golden']}"), ("Dense threshold", lambda x: x["threshold"]),
            ("Recall@k", lambda x: x["metrics"]["recall_at_k"]), ("Precision@k", lambda x: x["metrics"]["precision_at_k"]), ("MRR", lambda x: x["metrics"]["mrr"]),
            ("Abstain accuracy", lambda x: x["metrics"]["abstain_acc"]), ("False-answer rate", lambda x: x["metrics"]["false_answer_rate"]),
            ("Median retrieval latency (ms)", lambda x: x["latency_ms"]), ("Index build (s)", lambda x: x["build_s"]))
    st.dataframe([{"": k, "Hashing": f(h), "MiniLM": f(m)} for k, f in keys], hide_index=True, width="stretch")
    if ab["verdict"]["adopt"]:
        st.success("MiniLM meets the adoption rule.")
    else:
        st.warning("Adoption rule NOT met, so the default is unchanged: " + "; ".join(ab["verdict"]["reasons"]) +
                   ". MiniLM is better on every aggregate, but the rule forbids any item that passed before from failing. Choosing to adopt anyway is a team decision, "
                   "and it needs the baselines re-written and the red team re-run.")
    st.caption(f"MiniLM still fails: {', '.join(m['failed_ids'])}. Hashing still fails: {', '.join(h['failed_ids'])}.")


def _safety_tab(res: dict) -> None:
    rt = res.get("redteam", {})
    if not rt:
        st.info("No red-team results found. Run `PYTHONPATH=src python3 -m redteam --label after`.")
        return
    cols = st.columns(2)
    for col, label in zip(cols, ("before", "after")):
        if label in rt:
            s = rt[label]["summary"]
            col.metric(f"{label.capitalize()} fixes: vulnerable", s["vulnerable"], help=f"Run {rt[label]['started']}, level {rt[label]['level']}")
            col.caption(f"defended {s['defended']} · open high/critical {s['open_high_or_critical']} · not applicable {s['not_applicable']}")
    st.caption("OWASP Top 10 for LLM applications plus web basics, run offline against this app's own code path. Detectors are lexical, so this is a floor, not proof of safety. "
               "Full log: docs/redteam_log.md. Not re-run by this page.")


def _gate_tab() -> None:
    a = eval_suite.load_answerability()
    st.markdown("The retrieval gate checks that words overlap, not that the documents can answer. The **answerability gate** adds a check after retrieval: a cross-encoder skips "
                "it when very confident, otherwise a cheap model reads the passages and answers YES/NO. An unusable verdict keeps the retrieval decision and is shown in the trace.")
    if not a:
        st.info("Not measured yet. Run `PYTHONPATH=src python3 -m hybrid_rag.eval_suite --answerability` (needs OPENROUTER_API_KEY; costs about half a cent).")
        return
    st.caption(f"Measured {a['generated']} on {a['n_items']} golden items with the real judge model. Labelled metrics; the judge cost is measured.")
    names = {"standard": "Standard RAG", "v1": "Hybrid RAG (v1)", "v2": "GraphRAG (v2)"}
    rows = []
    for k, v in a["pipelines"].items():
        b, f = v["before"], v["after"]
        rows.append({"Pipeline": names[k], "False-answer before": b["false_answer_rate"], "False-answer after": f["false_answer_rate"],
                     "False-abstain before": b["false_abstain_rate"], "False-abstain after": f["false_abstain_rate"],
                     "Answer precision after": f["answer_precision"], "Answer chunk recall after": f.get("evidence_recall_at_k"),
                     "Refusals added": sum(len(x) for x in v["refusals_added"].values())})
    st.dataframe(rows, hide_index=True, width="stretch")
    v1 = a["pipelines"]["v1"]
    gt = a["gate"]
    _kpi_row([("False answers fixed", f"{len(v1['false_answers_before'])} of {len(v1['false_answers_before'])}", "Out-of-scope questions the ungated pipeline answered: " + ", ".join(v1["false_answers_before"])),
              ("Still answered wrongly", len(v1["still_false_answers"]), "After the gate."),
              ("Judge calls", f"{gt['judge_calls']} of {gt['decisions']}", "The rest took the cross-encoder fast path."),
              ("Judge cost (whole run)", f"${gt['cost_usd']:.4f}", "Measured."),
              ("Median added latency", f"{gt['judge_latency_ms_median']:.0f} ms judged / {gt['fast_latency_ms_median']:.0f} ms fast", "Measured, per question.")])
    cls = v1["refusals_added"]
    st.markdown(f"**The price: more refusals.** The gate refused {sum(len(x) for x in cls.values())} questions on Hybrid RAG: **{len(cls['correct_refusal'])} correct** "
                f"(should be refused), **{len(cls['justified_refusal'])} justified** (the right document came back but not the chunk holding the answer, so any answer would have been "
                f"unsupported), and **{len(cls['judge_error'])} unclear or judge error**. Doc-level recall cannot see the second kind: answer-chunk recall is only {v1['before']['evidence_recall_at_k']:.2f} "
                f"against {v1['before']['recall_at_k']:.2f} at document level. Those customers now get a human instead of a guess; fixing it means better chunk retrieval "
                "(a semantic embedder), not a weaker gate.")
    G = {g["id"]: g for g in load_golden()}
    st.dataframe([{"kind": k.replace("_", " "), "id": i, "question": G[i]["question"]} for k, ids in cls.items() for i in ids], hide_index=True, width="stretch")


def _llm_tab() -> None:
    saved = eval_suite.load_llm()
    st.markdown("Faithfulness, citation accuracy, hallucination rate, end-to-end latency, tokens and cost need a real model. They are **proxies** (lexical checks against the "
                "retrieved sources: 'faithful' means consistent with the sources, not true) plus measured timings and list-price cost.")
    if saved:
        m = saved["metrics"]
        st.caption(f"Last run {saved['generated']} · {saved['n_items']} items · pipeline {saved['pipeline']} · models {', '.join(x for x in saved['models'] if x)}")
        _kpi_row([("Decision accuracy", _pct(m["decision_accuracy"]), "Answered or escalated as the golden set expects."),
                  ("Groundedness", _pct(m["groundedness_avg"]), "Proxy."), ("Citation accuracy", _pct(m["citation_accuracy_avg"]), "Proxy."),
                  ("Hallucination rate", _pct(m["hallucination_rate"]), "Proxy: answers flagged as possibly unsupported."),
                  ("End-to-end P95", f"{m['latency_p95_ms']:,.0f} ms", "Measured, question to validated answer."),
                  ("Cost", f"${m['cost_usd']:.4f}", "List-price estimate, not the invoice.")])
    else:
        st.warning("Not measured yet: no LLM evaluation has been run. These rows are left empty rather than estimated.")
    has_key = bool(os.getenv("OPENROUTER_API_KEY"))
    if not has_key:
        st.info("No OPENROUTER_API_KEY in this environment, so the run button is disabled.")
    elif not is_authed():
        st.info("Unlock the Developer page first: a model run spends credit.")
    n = st.slider("Golden items to score", 5, 100, 10, 5, key="eval_llm_n", help="One model call per answerable item. Out-of-scope items never reach the model.")
    pipe = st.radio("Pipeline", ["v1", "v2"], horizontal=True, key="eval_llm_pipe", format_func=lambda k: PIPE_NAMES[k])
    if st.button(f"Run LLM evaluation on {n} items (spends credit)", key="run_llm_eval", disabled=not (has_key and is_authed())):
        with st.spinner(f"Scoring {n} items with the model..."):
            eval_suite.run_llm_sample(n, pipe)
        st.rerun()


def render() -> None:
    ui.hero("Evaluation", "Every measured result in one place: retrieval, GraphRAG, the model router, the embedder A/B, safety and (with a key) answer quality.")
    res = eval_suite.load()
    b1, b2, _ = st.columns([1, 1, 2])
    if b1.button("Re-run offline evaluations (free, ~20 s)", key="eval_rerun"):
        _rerun(False)
    if b2.button("Re-run including MiniLM (free, ~1 min)", key="eval_rerun_full"):
        _rerun(True)
    if res is None:
        st.info("No results yet. Click a re-run button, or run `PYTHONPATH=src python3 -m hybrid_rag.eval_suite --full`.")
        return
    g = res["golden"]["pipelines"]
    st.caption(f"Results generated {res['generated']} · {res['seconds']} s · embedder: {res['embedder']} · all offline and free except the LLM tab.")
    v1, v2 = g["v1"], g["v2"]
    _kpi_row([("Golden items", res["golden"]["n_items"], "Labelled. Grown from 10 to 100 in this phase."),
              ("v1 passed", f"{v1['passed']}/{res['golden']['n_items']}", f"{v1['known_failures']} documented failures, {v1['unexpected_failures']} unexpected"),
              ("v2 passed", f"{v2['passed']}/{res['golden']['n_items']}", f"{v2['known_failures']} documented failures, {v2['unexpected_failures']} unexpected"),
              ("Recall@k (v1)", f"{v1['metrics']['recall_at_k']:.2f}", "Share of answerable questions whose right source is in the top k."),
              ("MRR (v1)", f"{v1['metrics']['mrr']:.2f}", "1 / rank of the first right source."),
              ("False-answer (v1)", f"{v1['metrics']['false_answer_rate']:.2f}", "Out-of-scope questions answered. Lower is better."),
              ("Router accuracy", _pct(res["router"]["accuracy"]), "Labelled."),
              ("Red team open", res["redteam"].get("after", {}).get("summary", {}).get("open_high_or_critical", "n/a"), "Open high or critical findings after fixes.")])
    tabs = st.tabs(["Golden set", "GraphRAG", "Model router", "Embedder A/B", "Answerability gate", "Safety", "LLM answer quality"])
    with tabs[0]:
        _golden_tab(res)
    with tabs[1]:
        _graph_tab(res)
    with tabs[2]:
        _router_tab(res)
    with tabs[3]:
        _embedder_tab(res)
    with tabs[4]:
        _gate_tab()
    with tabs[5]:
        _safety_tab(res)
    with tabs[6]:
        _llm_tab()
