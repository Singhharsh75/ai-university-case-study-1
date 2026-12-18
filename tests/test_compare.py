"""Version comparison table: verdict bands, row building, exports. Honest by construction: no verdict inside the tie band."""

import sys
from dataclasses import dataclass
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from graph_rag import build_graph_retriever  # noqa: E402
from graph_rag.compare import (  # noqa: E402
    SPEC, build_rows, make_meta, measure_generation, measure_retrieval, per_question, to_csv, to_markdown, verdict)
from hybrid_rag.data import load_golden  # noqa: E402
from hybrid_rag.evaluate import default_retriever  # noqa: E402
from redteam.simulators import SimChain  # noqa: E402

V1 = default_retriever()
V2 = build_graph_retriever(hybrid=V1)
R1, R2 = measure_retrieval(V1, repeats=2), measure_retrieval(V2, repeats=2)


def test_rate_verdicts_need_a_gap_of_three_golden_items():
    assert verdict(0.80, 0.82, False, "rate") == "tie" and verdict(0.80, 0.84, False, "rate") == "better"      # 100-item set: 3 items = 0.03
    assert verdict(0.80, 0.70, False, "rate") == "worse" and verdict(0.10, 0.00, True, "rate") == "better"    # lower is better
    assert verdict(0.0, 0.1, True, "rate") == "worse"


def test_count_speed_and_missing_verdicts():
    assert verdict(0, 1, True, "count") == "worse" and verdict(2, 2, True, "count") == "tie"
    assert verdict(10.0, 10.9, True, "ms") == "tie" and verdict(10.0, 12.0, True, "ms") == "worse" and verdict(100, 130, False, "qps") == "better"
    assert verdict(None, 1, False, "rate") == "n/a" and verdict(1, None, False, "rate") == "n/a"


def test_retrieval_measurements_are_finite_and_ordered():
    for r in (R1, R2):
        m = r["metrics"]
        assert 0 < m["lat_p50"] <= m["lat_p95"] <= m["lat_p99"] and m["qps_1"] > 0 and m["qps_4"] > 0
        assert 0 <= m["recall_at_k"] <= 1 and m["items_passed"] == sum(1 for i in r["items"] if i.passed)


def test_rows_cover_every_spec_row_and_llm_rows_are_na_until_the_llm_run():
    rows = build_rows(R1, R2)
    assert [r["metric"] for r in rows] == [s[2] for s in SPEC]
    llm_rows = [r for r in rows if "LLM run" in r["section"]]
    assert llm_rows and all(r["v1"] is None and r["verdict"] == "n/a" for r in llm_rows)
    assert all(r["v1"] is not None for r in rows if "LLM run" not in r["section"])


def test_generation_rows_fill_in_after_an_llm_run_without_faking_extractive_values():
    chain = SimChain("normal", cost=0.01, tokens=(500, 40))
    g1, g2 = measure_generation(V1, chain), measure_generation(V2, chain)
    rows = {r["metric"]: r for r in build_rows(R1, R2, g1, g2)}
    assert rows["Groundedness score"]["v1"] is not None and rows["Estimated cost (total)"]["v1"] > 0
    assert rows["Tokens in (total)"]["v1"] == g1["metrics"]["tokens_in"]


def test_per_question_winner_logic():
    @dataclass
    class It:
        id: str; question: str; rank_of_expected: object; should_abstain: bool; passed: bool

    a = {"items": [It("a", "q", 3, False, True), It("b", "q", None, False, False), It("c", "q", 2, False, True), It("d", "q", None, True, True), It("e", "q", 1, False, True)]}
    b = {"items": [It("a", "q", 1, False, True), It("b", "q", 2, False, True), It("c", "q", 2, False, True), It("d", "q", None, True, False), It("e", "q", 3, False, True)]}
    assert [q["winner"] for q in per_question(a, b)] == ["v2", "v2", "tie", "v1", "v1"]


def test_markdown_and_csv_exports_are_complete_and_carry_the_caveats():
    rows = build_rows(R1, R2)
    md = to_markdown(rows, per_question(R1, R2), make_meta(V1, V2, load_golden()))
    for needle in ("100-item set is still a small sample", "g04", "untuned", "HashingEmbedder", "## Per question", "Recall@k", "Groundedness score"):
        assert needle in md
    csv_lines = to_csv(rows).strip().splitlines()
    assert len(csv_lines) == len(SPEC) + 1 and csv_lines[0].startswith("section,metric")


def test_no_row_claims_a_win_inside_the_tie_band():
    for r in build_rows(R1, R2):
        if r["delta"] is not None and r["kind"] == "rate" and abs(r["delta"]) < 0.0299:
            assert r["verdict"] == "tie", r
