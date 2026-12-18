"""Evaluation page: renders every tab from the saved results, labels what it did not measure, and gates the paid LLM run. No network."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hybrid_rag import eval_suite  # noqa: E402
from ui_helpers import dev_app, go, new_app  # noqa: E402


def test_evaluation_page_renders_the_scorecard_and_all_tabs():
    at = go(new_app(), "Evaluation")
    assert not at.exception, at.exception
    labels = {m.label for m in at.metric}
    assert {"Golden items", "v1 passed", "v2 passed", "Recall@k (v1)", "Router accuracy"} <= labels
    assert [t.label for t in at.tabs] == ["Golden set", "GraphRAG", "Model router", "Embedder A/B", "Answerability gate", "Safety", "LLM answer quality"]
    assert next(m for m in at.metric if m.label == "Golden items").value == "100"


def test_graph_tab_states_the_held_out_result_honestly():
    at = go(new_app(), "Evaluation")
    text = " ".join(w.value for w in at.warning)
    assert "held-out" in text and "does not hold up" in text


def test_llm_tab_says_not_measured_instead_of_inventing_numbers(monkeypatch, tmp_path):
    monkeypatch.setattr(eval_suite, "LLM_RESULTS_PATH", tmp_path / "none.json")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    at = go(new_app(), "Evaluation")
    assert any("Not measured yet" in w.value for w in at.warning)
    assert next(b for b in at.button if b.key == "run_llm_eval").disabled


def test_llm_run_button_stays_disabled_until_the_developer_page_is_unlocked(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    assert next(b for b in go(new_app(), "Evaluation").button if b.key == "run_llm_eval").disabled
    at = go(dev_app(), "Evaluation")
    assert not next(b for b in at.button if b.key == "run_llm_eval").disabled


def test_saved_results_file_matches_the_current_golden_set():
    res = eval_suite.load()
    assert res and res["golden"]["n_items"] == 100 and res["golden"]["pipelines"]["v1"]["unexpected_failures"] == 0
    assert json.dumps(res)         # serialisable


def test_gate_tab_reports_the_fix_and_its_price():
    at = go(new_app(), "Evaluation")
    text = " ".join(m.value for m in at.markdown)
    assert "The price: more refusals" in text and "justified" in text
    assert any(m.label == "Still answered wrongly" and m.value == "0" for m in at.metric)
