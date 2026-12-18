"""Embedder A/B tool: decision logic and report. Uses only the fast hashing embedder; MiniLM is never loaded here. WRITTEN, NOT YET RUN."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hybrid_rag import ab_embedder as ab  # noqa: E402
from hybrid_rag.data import load_golden  # noqa: E402
from hybrid_rag.evaluate import default_retriever  # noqa: E402


def row(t, passed, probe_ok, **m):
    base = {"recall_at_k": 0.875, "precision_at_k": 0.25, "mrr": 0.78, "abstain_acc": 1.0, "stale_leaks": 0, "ndcg_at_k": 0.8, "false_abstain_rate": 0.0, "false_answer_rate": 0.0}
    base.update(m)
    ids = {f"g{i:02d}": i <= passed for i in range(1, 11)}
    return {"threshold": t, "metrics": base, "items": ids, "probe": {"false_abstain": 0, "n_in": 30, "false_answer": 0, "n_out": 15, "correct": probe_ok}}


def test_best_threshold_prefers_more_golden_passes_then_probe_then_lower_threshold():
    rows = [row(0.5, 8, 40), row(0.6, 9, 40), row(0.7, 9, 44), row(0.8, 9, 44)]
    assert ab.best(rows)["threshold"] == 0.7


def test_adoption_rule_is_applied_literally():
    h, ok_m, worse = row(0.6, 9, 44), row(0.4, 9, 45), row(0.4, 9, 45, precision_at_k=0.2)
    assert ab.verdict(h, ok_m) == (True, [])
    ok, reasons = ab.verdict(h, worse)
    assert not ok and any("precision@k" in r for r in reasons)
    leak = row(0.4, 9, 45, stale_leaks=1)
    assert not ab.verdict(h, leak)[0]


def test_a_newly_failing_golden_item_blocks_adoption_even_if_the_totals_look_better():
    h = row(0.6, 9, 44)
    m = row(0.4, 9, 45)
    m["items"]["g01"], m["items"]["g10"] = False, True            # one item regressed, another improved: same total, still not adoptable
    ok, reasons = ab.verdict(h, m)
    assert not ok and any("g01" in r for r in reasons)


def test_probe_set_is_well_formed_and_sweep_runs_on_the_fast_embedder(monkeypatch):
    probes = ab.load_probes()
    assert len(probes["in_scope"]) == 30 and len(probes["out_of_scope"]) == 15
    monkeypatch.setattr(ab, "THRESHOLDS", [0.5, 0.6])
    rows = ab.sweep(default_retriever(), load_golden(), probes)
    assert [r["threshold"] for r in rows] == [0.5, 0.6] and all(r["probe"]["n_in"] == 30 for r in rows)


def test_report_states_its_limits_and_that_nothing_was_changed():
    h, m = row(0.6, 9, 44), row(0.4, 9, 45)
    res = {"golden": load_golden(), "n_probe": 45, "verdict": (True, []),
           "hashing": {"rows": [h], "best": h, "build_s": 0.1, "latency_ms": 1.0}, "minilm": {"rows": [m], "best": m, "build_s": 3.0, "latency_ms": 4.0}}
    md = ab.to_markdown(res)
    for needle in ("small sample", "reported, not applied", "no default was changed", "Adoption rule", "Threshold sweep"):
        assert needle in md
