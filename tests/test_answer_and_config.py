import dataclasses
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hybrid_rag import RetrieverConfig  # noqa: E402
from hybrid_rag.answer import ESCALATION_MESSAGE, build_answer  # noqa: E402
from hybrid_rag.evaluate import default_retriever  # noqa: E402


def test_answer_is_cited_and_uses_latest_version():
    ans = build_answer(default_retriever().retrieve("How long do I hold the reset button on the X1 router?"))
    assert not ans.escalated
    assert "15 seconds" in ans.text and "10 seconds" not in ans.text
    assert ans.citations[0]["doc_id"] == "x1-router-manual@2.0"
    assert "[1]" in ans.text


def test_out_of_scope_escalates_without_guessing():
    ans = build_answer(default_retriever().retrieve("recipe for sourdough bread with olives"))
    assert ans.escalated and ans.text == ESCALATION_MESSAGE and ans.citations == []


def test_with_config_changes_behaviour_without_rebuilding_indexes():
    base = default_retriever()
    stale_ok = base.with_config(dataclasses.replace(base.config, latest_only=False))
    assert stale_ok.bm25 is base.bm25  # indexes shared, not rebuilt
    ids = {h.chunk.doc_id for h in stale_ok.retrieve("reset the X1 router").hits}
    assert "x1-router-manual@1.0" in ids
    # the original retriever is untouched
    assert all(h.chunk.doc_id != "x1-router-manual@1.0" for h in base.retrieve("reset the X1 router").hits)


def test_top_k_is_respected():
    r = default_retriever().with_config(RetrieverConfig(top_k=1))
    assert len(r.retrieve("How do I update the firmware?").hits) == 1
