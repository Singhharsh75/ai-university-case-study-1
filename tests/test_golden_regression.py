"""Regression gate: the 10-item golden set must not get worse than the saved baseline.

If you change retrieval on purpose, re-run `PYTHONPATH=src python3 -m hybrid_rag.evaluate --write-baseline`
and commit the new data/golden_baseline.json together with the change, so the diff is reviewable.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hybrid_rag.data import load_golden  # noqa: E402
from hybrid_rag.evaluate import BASELINE_PATH, compare_to_baseline, default_retriever, evaluate  # noqa: E402


def test_golden_set_has_one_hundred_items():
    g = load_golden()
    assert len(g) == 100 and len({x["id"] for x in g}) == 100


def test_every_golden_item_passes_except_known_failures():
    _, items = evaluate(default_retriever(), load_golden())
    failed = [(i.id, i.question) for i in items if not i.passed and not i.known_failure]
    assert not failed, f"golden items failing: {failed}"


def test_known_failures_are_still_failing():
    """Strict xfail: when a flagged item starts passing, remove its known_failure flag."""
    _, items = evaluate(default_retriever(), load_golden())
    fixed = [i.id for i in items if i.known_failure and i.passed]
    assert not fixed, f"{fixed} now pass: delete their known_failure flag in data/golden_set.json"


def test_known_failures_carry_a_diagnosis():
    flagged = [g for g in load_golden() if g.get("known_failure")]
    assert all(len(g["known_failure"]) > 40 for g in flagged)


def test_no_regression_against_baseline():
    metrics, _ = evaluate(default_retriever(), load_golden())
    baseline = json.loads(BASELINE_PATH.read_text())
    assert compare_to_baseline(metrics, baseline) == []


def test_stale_manual_never_returned():
    metrics, _ = evaluate(default_retriever(), load_golden())
    assert metrics["stale_leaks"] == 0


def test_regression_check_detects_a_drop():
    baseline = {"recall_at_k": 1.0, "precision_at_k": 0.3, "mrr": 1.0, "abstain_acc": 1.0, "stale_leaks": 0}
    worse = dict(baseline, recall_at_k=0.8, stale_leaks=1)
    problems = compare_to_baseline(worse, baseline)
    assert len(problems) == 2


def test_older_baseline_without_new_metrics_is_tolerated_but_new_drops_are_caught():
    current = {"recall_at_k": 1.0, "precision_at_k": 0.3, "mrr": 1.0, "abstain_acc": 1.0, "stale_leaks": 0,
               "answer_precision": 1.0, "answer_recall": 1.0, "false_abstain_rate": 0.0, "false_answer_rate": 0.5}
    old_baseline = {"recall_at_k": 1.0, "precision_at_k": 0.3, "mrr": 1.0, "abstain_acc": 1.0, "stale_leaks": 0}
    assert compare_to_baseline(current, old_baseline) == []          # no baseline value, nothing to compare
    new_baseline = dict(old_baseline, answer_precision=1.0, answer_recall=1.0, false_abstain_rate=0.0, false_answer_rate=0.0)
    assert compare_to_baseline(current, new_baseline) == ["false_answer_rate rose: 0.0 -> 0.5"]
