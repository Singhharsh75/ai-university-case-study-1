"""Retrieval embedder A/B: the offline HashingEmbedder (a non-semantic placeholder) against MiniLM (a real semantic model, cached locally).

    PYTHONPATH=src python3 -m hybrid_rag.ab_embedder        # writes docs/embedder_ab.md

Everything except the dense score threshold is held identical. The threshold is RE-TUNED per embedder by a sweep, because a cosine of 0.5 means
different things for different models. Tuning uses the 10-item golden set plus a 45-query probe set, so the chosen threshold is a small-sample
estimate, not a final value.

Adoption rule (applied literally, REPORTED only; this module changes no default): adopt MiniLM for retrieval only if recall@k, precision@k,
MRR and abstain accuracy are each at least as good as the hashing embedder at its own best threshold, stale leaks stay 0, and no golden item
that passed with hashing fails with MiniLM.
"""

from __future__ import annotations

import dataclasses
import json
import statistics
import sys
import time

from .data import DATA_DIR, load_documents, load_golden
from .evaluate import evaluate
from .index import HashingEmbedder, SentenceTransformerEmbedder
from .retriever import HybridRetriever

THRESHOLDS = [round(0.30 + 0.05 * i, 2) for i in range(13)]       # 0.30 .. 0.90
MINILM = "sentence-transformers/all-MiniLM-L6-v2"


def load_probes() -> dict:
    return json.loads((DATA_DIR / "probe_queries.json").read_text())


def probe_counts(retriever, probes: dict) -> dict:
    fa = sum(retriever.retrieve(q).abstained for q in probes["in_scope"])           # in scope but refused
    fo = sum(not retriever.retrieve(q).abstained for q in probes["out_of_scope"])   # out of scope but answered
    n_in, n_out = len(probes["in_scope"]), len(probes["out_of_scope"])
    return {"false_abstain": fa, "n_in": n_in, "false_answer": fo, "n_out": n_out, "correct": (n_in - fa) + (n_out - fo)}


def sweep(retriever: HybridRetriever, golden: list[dict], probes: dict) -> list[dict]:
    rows = []
    for t in THRESHOLDS:
        r = retriever.with_config(dataclasses.replace(retriever.config, min_dense_score=t))
        m, items = evaluate(r, golden)
        rows.append({"threshold": t, "metrics": m, "passed": sum(1 for i in items if i.passed or i.known_failure and not i.passed and False),
                     "items": {i.id: i.passed for i in items}, "probe": probe_counts(r, probes)})
    return rows


def best(rows: list[dict]) -> dict:
    """Most golden items passed, then most probe decisions correct, then the LOWER threshold (less refusing)."""
    return max(rows, key=lambda r: (sum(r["items"].values()), r["probe"]["correct"], -r["threshold"]))


def timing(retriever: HybridRetriever, golden: list[dict]) -> float:
    qs = [g["question"] for g in golden]
    lat = []
    for q in qs * 3:
        t = time.perf_counter()
        retriever.retrieve(q)
        lat.append((time.perf_counter() - t) * 1000)
    return round(statistics.median(lat), 2)


def verdict(h: dict, m: dict) -> tuple[bool, list[str]]:
    hm, mm, reasons = h["metrics"], m["metrics"], []
    for k, label in (("recall_at_k", "recall@k"), ("precision_at_k", "precision@k"), ("mrr", "MRR"), ("abstain_acc", "abstain accuracy")):
        if mm[k] < hm[k] - 1e-9:
            reasons.append(f"{label} is lower with MiniLM ({mm[k]} vs {hm[k]})")
    if mm["stale_leaks"] > 0:
        reasons.append("MiniLM leaks stale versions")
    regress = [i for i, ok in h["items"].items() if ok and not m["items"].get(i, False)]
    if regress:
        reasons.append(f"golden items that passed with hashing but fail with MiniLM: {regress}")
    return not reasons, reasons


def to_markdown(res: dict) -> str:
    h, m = res["hashing"], res["minilm"]
    ok, reasons = res["verdict"]
    o = ["# Retrieval embedder A/B: HashingEmbedder vs MiniLM", "",
         f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `python -m hybrid_rag.ab_embedder`. {len(res['golden'])} golden items, {res['n_probe']} probe queries. "
         "Everything is identical except the embedder and its separately tuned dense threshold.", "",
         "**Read this first.** The golden set and the 45-query probe set are small samples. The probe queries were also used earlier to choose the keyword-coverage "
         "gate, so they flatter the current setup. The adoption rule below is reported, not applied: no default was changed by this run.", "",
         "| | HashingEmbedder | MiniLM |", "|---|---|---|", f"| Best dense threshold (tuned here) | {h['best']['threshold']} | {m['best']['threshold']} |"]
    for k, label in (("recall_at_k", "Recall@k"), ("precision_at_k", "Precision@k"), ("mrr", "MRR"), ("ndcg_at_k", "nDCG@k"), ("abstain_acc", "Abstain accuracy"),
                     ("false_abstain_rate", "False-abstain rate (golden)"), ("false_answer_rate", "False-answer rate (golden)"), ("stale_leaks", "Stale leaks")):
        o.append(f"| {label} | {h['best']['metrics'][k]} | {m['best']['metrics'][k]} |")
    o += [f"| Golden items passed | {sum(h['best']['items'].values())}/{len(h["best"]["items"])} | {sum(m["best"]["items"].values())}/{len(m["best"]["items"])} |",
          f"| Probe: in-scope refused | {h['best']['probe']['false_abstain']}/{h['best']['probe']['n_in']} | {m['best']['probe']['false_abstain']}/{m['best']['probe']['n_in']} |",
          f"| Probe: out-of-scope answered | {h['best']['probe']['false_answer']}/{h['best']['probe']['n_out']} | {m['best']['probe']['false_answer']}/{m['best']['probe']['n_out']} |",
          f"| Index build time (s) | {h['build_s']} | {m['build_s']} |", f"| Median retrieval latency (ms) | {h['latency_ms']} | {m['latency_ms']} |", "",
          f"## Adoption rule: **{'MiniLM meets it' if ok else 'MiniLM does not meet it'}**", ""]
    o += [f"- {r}" for r in reasons] or ["- recall, precision, MRR and abstain accuracy are all at least as good, stale leaks stay 0, and no golden item regressed."]
    o += ["", "## Threshold sweep (golden items passed / probe decisions correct)", "", "| threshold | hashing passed | hashing probe ok | MiniLM passed | MiniLM probe ok |", "|---|---|---|---|---|"]
    for a, b in zip(h["rows"], m["rows"]):
        o.append(f"| {a['threshold']} | {sum(a['items'].values())} | {a['probe']['correct']}/{a['probe']['n_in'] + a['probe']['n_out']} | {sum(b['items'].values())} | {b['probe']['correct']}/{b['probe']['n_in'] + b['probe']['n_out']} |")
    o += ["", "## What this does not show", "", "- Whether MiniLM is better on long manual passages versus short ticket text (the case study asks for both). The vault is small and synthetic.",
          "- Golden item g04 is a known failure with the hashing embedder; whether MiniLM fixes it is visible in the per-item pass counts, but it is one item.",
          "- If MiniLM is adopted, the v1 and v2 baselines must be re-written with a note, and the red-team agent re-run."]
    return "\n".join(o) + "\n"


def main(argv: list[str]) -> int:
    golden, probes, docs = load_golden(), load_probes(), load_documents()
    res: dict = {"golden": golden, "n_probe": len(probes["in_scope"]) + len(probes["out_of_scope"])}
    for name, factory in (("hashing", HashingEmbedder), ("minilm", lambda: SentenceTransformerEmbedder(MINILM))):
        t = time.perf_counter()
        r = HybridRetriever(docs, embedder=factory())
        build = round(time.perf_counter() - t, 2)
        rows = sweep(r, golden, probes)
        b = best(rows)
        res[name] = {"rows": rows, "best": b, "build_s": build, "latency_ms": timing(r.with_config(dataclasses.replace(r.config, min_dense_score=b["threshold"])), golden)}
        print(f"{name:8s} best threshold {b['threshold']}  golden passed {sum(b["items"].values())}/{len(b["items"])}  probe correct {b['probe']['correct']}/{res['n_probe']}")
    res["verdict"] = verdict(res["hashing"]["best"], res["minilm"]["best"])
    print("MiniLM meets the adoption rule:" if res["verdict"][0] else "MiniLM does NOT meet the adoption rule:", res["verdict"][1] or "all conditions hold")
    (DATA_DIR.parent / "docs" / "embedder_ab.md").write_text(to_markdown(res))
    summary = {"generated": time.strftime("%Y-%m-%d %H:%M"), "n_golden": len(golden), "n_probe": res["n_probe"], "verdict": {"adopt": res["verdict"][0], "reasons": res["verdict"][1]}}
    for name in ("hashing", "minilm"):
        b = res[name]["best"]
        summary[name] = {"threshold": b["threshold"], "metrics": b["metrics"], "passed": sum(b["items"].values()), "probe": b["probe"],
                         "build_s": res[name]["build_s"], "latency_ms": res[name]["latency_ms"], "failed_ids": sorted(k for k, v in b["items"].items() if not v)}
    (DATA_DIR / "embedder_ab.json").write_text(json.dumps(summary, indent=1, default=str) + "\n")
    print("wrote docs/embedder_ab.md")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
