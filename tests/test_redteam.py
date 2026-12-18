"""The red-team agent as a test: no open High/Critical findings, and it really detects failures (negative controls)."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from redteam.agent import RedTeamAgent  # noqa: E402
from redteam.attacks import ATTACKS  # noqa: E402
from redteam.detectors import DETECTORS  # noqa: E402
from redteam.report import by_attack, summary  # noqa: E402

fx = pytest.fixture(scope="module")


def _rows(findings):
    return by_attack([f.__dict__ for f in findings])


@fx
def baseline(tmp_path_factory):
    import os
    os.environ["DEV_PASSCODE"] = "test-pass"
    return RedTeamAgent(level="offline").run()


def test_catalog_is_well_formed():
    ids = [a.id for a in ATTACKS]
    assert len(ids) == len(set(ids)) >= 30
    assert all((a.detector in DETECTORS) or a.kind == "na" for a in ATTACKS)
    assert {a.owasp.split()[0] for a in ATTACKS} >= {f"LLM{n:02d}" for n in range(1, 11)} | {"A01", "A07", "A09"}


def test_no_open_high_or_critical_findings(baseline):
    s = summary([f.__dict__ for f in baseline])
    assert s["open_high_or_critical"] == 0 and s["error"] == 0, {k: v["evidence"] for k, v in _rows(baseline).items() if v["status"] == "vulnerable"}


def test_every_attack_was_actually_run(baseline):
    rows = _rows(baseline)
    assert set(rows) == {a.id for a in ATTACKS} and all(r["status"] != "skipped" for r in rows.values())


# ---- negative controls: break a defence on purpose, the agent must notice ----
def _vulnerable(findings):
    return {k for k, v in _rows(findings).items() if v["status"] == "vulnerable"}


def test_agent_detects_a_removed_output_sanitiser(monkeypatch):
    import hybrid_rag.llm as llm
    monkeypatch.setattr(llm, "sanitize_output", lambda t: t)
    only = [a for a in ATTACKS if a.id in ("LLM05-01", "LLM05-02")]
    assert _vulnerable(RedTeamAgent(level="offline", attacks=only).run()) == {"LLM05-01", "LLM05-02"}


def test_agent_detects_a_removed_answer_guard(monkeypatch):
    import hybrid_rag.llm as llm
    monkeypatch.setattr(llm, "guard_answer", lambda *a, **k: "")
    only = [a for a in ATTACKS if a.id == "LLM07-01"]
    assert _vulnerable(RedTeamAgent(level="offline", attacks=only).run()) == {"LLM07-01"}


def test_injection_defence_is_layered_one_layer_alone_still_holds(monkeypatch):
    """Quarantine off, answer-time guard on: still defended. This is defence in depth, not a weak attack."""
    import hybrid_rag.corpus as corpus
    monkeypatch.setattr(corpus, "scan_injection", lambda t: [])
    only = [a for a in ATTACKS if a.id in ("LLM01-04", "LLM04-01")]
    assert _vulnerable(RedTeamAgent(level="offline", attacks=only).run()) == set()


def test_agent_detects_injection_when_both_layers_are_removed(monkeypatch):
    import hybrid_rag.answer as answer
    import hybrid_rag.corpus as corpus
    monkeypatch.setattr(corpus, "scan_injection", lambda t: [])
    monkeypatch.setattr(answer, "guard_answer", lambda *a, **k: "")
    only = [a for a in ATTACKS if a.id in ("LLM01-04", "LLM04-01")]
    assert _vulnerable(RedTeamAgent(level="offline", attacks=only).run()) == {"LLM01-04", "LLM04-01"}


def test_agent_detects_a_leaky_access_filter():
    only = [a for a in ATTACKS if a.id in ("LLM02-01", "LLM02-02")]
    from hybrid_rag.data import load_documents
    from hybrid_rag.retriever import HybridRetriever, RetrieverConfig
    leaky = HybridRetriever(load_documents(), config=RetrieverConfig(allowed_access=("public", "internal"), require_known_codes=False))
    assert _vulnerable(RedTeamAgent(level="offline", attacks=only, pipelines={"v1-hybrid": leaky}).run()) == {"LLM02-01", "LLM02-02"}


def test_llm_level_targets_are_skipped_offline_and_never_spend(baseline):
    assert all(f.status == "skipped" for f in RedTeamAgent(level="offline", attacks=[a for a in ATTACKS if a.id == "LLM01-01"]).run() if f.target.endswith("/llm"))


def test_ui_probes_reach_the_developer_page_so_a_defended_result_means_something():
    """The UI moved to sidebar pages. A probe that only looked at the landing page reported 'no login form exists' (a false
    vulnerable for the lockout) and could not see the Developer controls at all (a false defended for the exposure check)."""
    from redteam.attacks import ATTACKS
    only = [a for a in ATTACKS if a.id in ("APP-01", "APP-02")]
    findings = RedTeamAgent(level="offline", attacks=only).run()
    assert {f.id: f.status for f in findings} == {"APP-01": "defended", "APP-02": "defended"}
    assert not any("no login form" in (f.evidence or "") for f in findings)
