"""Regression gate for GraphRAG v2, on its own baseline. We do NOT assert v2 >= v1 on relevance: ten items cannot show that."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hybrid_rag.data import load_golden  # noqa: E402
from hybrid_rag.evaluate import baseline_path_for, compare_to_baseline, default_retriever, evaluate, graph_retriever  # noqa: E402

GOLDEN = load_golden()
M2, ITEMS2 = evaluate(graph_retriever(), GOLDEN)
M1, _ = evaluate(default_retriever(), GOLDEN)


def test_v2_has_its_own_baseline_with_a_note():
    b = json.loads(baseline_path_for("v2").read_text())
    assert "_note" in b and "UNTUNED" in b["_note"] and baseline_path_for("v1") != baseline_path_for("v2")


def test_no_regression_against_the_v2_baseline():
    assert compare_to_baseline(M2, json.loads(baseline_path_for("v2").read_text())) == []


def test_v2_passes_every_item_except_the_known_failure_and_that_failure_is_still_real():
    failed = {i.id for i in ITEMS2 if not i.passed}
    assert failed == {"g04"} and next(i for i in ITEMS2 if i.id == "g04").known_failure


def test_safety_invariants_against_v1():
    assert M2["stale_leaks"] == 0
    assert M2["false_answer_rate"] <= M1["false_answer_rate"] and M2["abstain_acc"] >= M1["abstain_acc"]
    assert M2["answer_precision"] >= M1["answer_precision"] and M2["answer_recall"] >= M1["answer_recall"]


def test_v1_baseline_numbers_were_not_touched_by_the_graph_work():
    b = json.loads(baseline_path_for("v1").read_text())
    assert (b["recall_at_k"], b["precision_at_k"], b["mrr"], b["abstain_acc"]) == (0.875, 0.25, 0.7812, 1.0)
