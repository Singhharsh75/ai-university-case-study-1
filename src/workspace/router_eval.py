"""Labelled evaluation of the query router.

    PYTHONPATH=src python3 -m workspace.router_eval        # writes data/router_results.json and docs/router_eval.md

Labels (data/router_set.json) come from how an answer is built, not from the router's rules. Metrics are LABELLED. The cost figure is a
list-price ESTIMATE (assumed 1,500 prompt + 150 completion tokens), not measured spend. Two mistakes cost different things:
  under-route  a complex question sent to the cheap model: risk of a weaker answer (the abstain gate and citation checks still apply)
  over-route   a simple question sent to the strong model: wasted money only
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from .router import COMPLEX, ROUTES, SIMPLE, classify, estimate_route_cost

ROOT = Path(__file__).resolve().parents[2]
SET_PATH = ROOT / "data" / "router_set.json"
RESULTS_PATH = ROOT / "data" / "router_results.json"


def load_set() -> list[dict]:
    return json.loads(SET_PATH.read_text())


def evaluate_router(items: list[dict] | None = None) -> dict:
    items = items or load_set()
    rows, matrix = [], {a: {p: 0 for p in ROUTES} for a in ROUTES}
    decisions = []
    for it in items:
        t0 = time.perf_counter()
        d = classify(it["question"])
        ms = (time.perf_counter() - t0) * 1000
        decisions.append(d)
        matrix[it["label"]][d.route] += 1
        rows.append({"question": it["question"], "label": it["label"], "route": d.route, "ok": d.route == it["label"], "model": d.model,
                     "score": d.score, "reasons": d.reasons, "source": it.get("source", ""), "ms": round(ms, 3)})
    n = len(rows)
    per_route = {}
    for r in ROUTES:
        tp = matrix[r][r]
        pred = sum(matrix[a][r] for a in ROUTES)
        act = sum(matrix[r].values())
        per_route[r] = {"precision": round(tp / pred, 3) if pred else None, "recall": round(tp / act, 3) if act else None, "n": act}
    under = matrix[COMPLEX][SIMPLE]            # complex answered by the cheap model
    over = matrix[SIMPLE][COMPLEX]             # simple answered by the strong model
    cost = estimate_route_cost(decisions)
    cost_perfect = estimate_route_cost([classify_label(it["label"]) for it in items])
    return {"n": n, "accuracy": round(sum(r["ok"] for r in rows) / n, 4), "matrix": matrix, "per_route": per_route,
            "under_route": under, "over_route": over,
            "under_route_rate": round(under / max(1, sum(matrix[COMPLEX].values())), 3),
            "over_route_rate": round(over / max(1, sum(matrix[SIMPLE].values())), 3),
            "cost": cost, "cost_if_perfect": cost_perfect,
            "latency_ms_max": max(r["ms"] for r in rows), "rows": rows}


def evaluate_two_stage() -> dict:
    """Stage 2 on the Nimbus Edge questions (the only corpus with cross-references), GraphRAG retrieval, offline embedder.
    Questions that abstain are skipped: no model runs for them, so the route is moot."""
    from graph_rag.kb_eval import build_kb_retrievers
    from .router import escalate_after_retrieval
    _, v2 = build_kb_retrievers()
    rows = []
    for it in load_set():
        if not it["source"].startswith("kb "):
            continue
        res = v2.retrieve(it["question"])
        if res.abstained:
            continue
        d1 = classify(it["question"])
        d2 = escalate_after_retrieval(d1, res)
        rows.append({"question": it["question"], "label": it["label"], "stage1": d1.route, "stage2": d2.route})
    n = len(rows)
    return {"n": n, "stage1_accuracy": round(sum(r["stage1"] == r["label"] for r in rows) / n, 3) if n else None,
            "stage2_accuracy": round(sum(r["stage2"] == r["label"] for r in rows) / n, 3) if n else None,
            "stage1_under": sum(r["label"] == COMPLEX and r["stage1"] == SIMPLE for r in rows),
            "stage2_under": sum(r["label"] == COMPLEX and r["stage2"] == SIMPLE for r in rows),
            "stage2_over": sum(r["label"] == SIMPLE and r["stage2"] == COMPLEX for r in rows), "rows": rows}


def classify_label(label: str):
    """A decision with the model a perfect router would have chosen, for the cost comparison."""
    from .router import RouteDecision, cheap_model, strong_model
    return RouteDecision(label, {"smalltalk": "", "simple": cheap_model(), "complex": strong_model()}[label])


def to_markdown(res: dict) -> str:
    o = ["# Query router: measured on the labelled set", "",
         f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `python -m workspace.router_eval` on {res['n']} questions (`data/router_set.json`).", "",
         "Labels come from how an answer is built (one document vs several), not from the router's rules. Accuracy is a LABELLED metric on a small set the rules were "
         "written alongside, so read it as an upper bound. The cost line is a **list-price estimate**, not spend.", "",
         f"- **Accuracy: {res['accuracy']:.0%}**  |  under-routed (complex to cheap model): {res['under_route']} ({res['under_route_rate']:.0%} of complex)  |  "
         f"over-routed (simple to strong model): {res['over_route']} ({res['over_route_rate']:.0%} of simple)",
         f"- Estimated cost: routed ${res['cost']['routed_usd']:.4f} vs always-strong ${res['cost']['always_strong_usd']:.4f} "
         f"(**{res['cost']['saving_pct']}% cheaper**); a perfect router would save {res['cost_if_perfect']['saving_pct']}%.", "",
         "| actual \\ routed | smalltalk | simple | complex |", "|---|---|---|---|"]
    for a in ROUTES:
        o.append(f"| {a} | " + " | ".join(str(res["matrix"][a][p]) for p in ROUTES) + " |")
    t = res.get("two_stage")
    if t and t["n"]:
        o += ["", "## Second stage: escalate after retrieval", "",
              f"On the {t['n']} answered Nimbus Edge questions (GraphRAG retrieval, offline embedder; abstained questions skipped because no model runs): "
              f"stage 1 alone {t['stage1_accuracy']:.0%} accurate ({t['stage1_under']} complex questions under-routed); after the retrieval-based upgrade "
              f"**{t['stage2_accuracy']:.0%}** ({t['stage2_under']} under-routed, {t['stage2_over']} simple questions over-routed)."]
    o += ["", "## Mistakes (stage 1)", "", "| Label | Routed | Question | Why |", "|---|---|---|---|"]
    for r in res["rows"]:
        if not r["ok"]:
            o.append(f"| {r['label']} | {r['route']} | {r['question']} | {'; '.join(r['reasons'])} |")
    return "\n".join(o) + "\n"


def main() -> int:
    res = evaluate_router()
    res["two_stage"] = evaluate_two_stage()
    RESULTS_PATH.write_text(json.dumps(res, indent=1) + "\n")
    (ROOT / "docs" / "router_eval.md").write_text(to_markdown(res))
    print(f"accuracy {res['accuracy']:.1%} over {res['n']} | under {res['under_route']} over {res['over_route']} | "
          f"est. saving {res['cost']['saving_pct']}% (perfect {res['cost_if_perfect']['saving_pct']}%)")
    t = res["two_stage"]
    print(f"two-stage on {t['n']} answered KB questions: stage1 {t['stage1_accuracy']} -> stage2 {t['stage2_accuracy']} (under {t['stage1_under']} -> {t['stage2_under']}, over {t['stage2_over']})")
    print(res["matrix"])
    for r in res["rows"]:
        if not r["ok"]:
            print(f"  MISS label={r['label']:9} routed={r['route']:9} {r['question']}  [{'; '.join(r['reasons'])}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
