"""The 100-item golden set, the held-out graph questions and the error-code chunking: structure and ground truth. No network."""

import importlib.util
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hybrid_rag.corpus import chunk_document  # noqa: E402
from hybrid_rag.data import KB_DIR, load_documents, load_golden, load_graph_questions, load_kb_documents  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
VAULT_IDS = {d.doc_id for d in load_documents()}
KB_IDS = {d.doc_id for d in load_kb_documents()}


def test_golden_ids_are_unique_and_every_expected_document_exists():
    g = load_golden()
    assert [x["id"] for x in g] == [f"g{i:02d}" if i < 100 else f"g{i}" for i in range(1, 101)]
    for x in g:
        assert set(x["expected_doc_ids"]) <= VAULT_IDS, x["id"]
        assert set(x["forbidden_doc_ids"]) <= VAULT_IDS, x["id"]
        assert x["should_abstain"] == (not x["expected_doc_ids"]), x["id"]


def test_golden_mix_covers_every_category_and_keeps_the_original_ten_untouched():
    g = load_golden()
    cats = {c: sum(1 for x in g if x.get("category") == c) for c in {x.get("category") for x in g}}
    assert cats["error_code"] >= 20 and cats["wiki"] >= 15 and cats["ticket"] >= 5 and cats["internal_access"] >= 3 and sum(1 for x in g if x["should_abstain"]) >= 15
    first = json.loads((ROOT / "data" / "golden_set.json").read_text())[:10]
    assert [x["id"] for x in first] == [f"g{i:02d}" for i in range(1, 11)] and first[0]["question"] == "What does error E-1042 mean?"


def test_golden_generator_reproduces_the_committed_file(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("gen_golden", ROOT / "scripts" / "generate_golden.py")
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    out = tmp_path / "golden.json"
    out.write_text((ROOT / "data" / "golden_set.json").read_text())
    gen.OUT = out
    gen.main()
    assert json.loads(out.read_text()) == json.loads((ROOT / "data" / "golden_set.json").read_text())


def test_every_flagged_failure_has_a_real_diagnosis():
    for x in load_golden():
        for k in ("known_failure", "known_failure_v2"):
            assert k not in x or len(x[k]) > 60, (x["id"], k)


def test_stale_version_items_forbid_the_older_manual():
    by_id = {x["id"]: x for x in load_golden()}
    assert "x1-router-manual@1.0" in by_id["g02"]["forbidden_doc_ids"]
    charger = next(x for x in load_golden() if x["question"].startswith("What wattage charger"))
    assert "t5-tablet-manual@3.0" in charger["forbidden_doc_ids"]          # 3.0 says 12W, 3.1 says 20W: a second conflict check


def test_error_code_entries_are_one_chunk_each_and_name_the_product():
    doc = next(d for d in load_documents() if d.doc_id == "x1-router-manual@2.0")
    entries = [c for c in chunk_document(doc) if c.section.startswith("Error codes ")]
    assert {c.section.split()[-1] for c in entries} == {"E-1042", "E-1077", "E-2001", "E-2015", "E-3003", "E-4120"}
    assert all(c.text.startswith("X1 router. Error ") and c.text.count("\n") == 0 for c in entries)


def test_heldout_graph_questions_are_valid_and_distinct_from_the_tuned_set():
    tuned = load_graph_questions()
    held = load_graph_questions(KB_DIR / "graph_questions_heldout.json")
    assert not ({q["question"] for q in tuned} & {q["question"] for q in held})
    assert {q["kind"] for q in held} == {"graph", "control", "abstain"} and sum(q["kind"] == "graph" for q in held) >= 7
    for q in held:
        assert set(q["expected_doc_ids"]) <= KB_IDS, q["id"]
    assert all(q["id"].startswith("H") for q in held)


def test_results_files_in_the_kb_folder_are_not_indexed_as_documents():
    assert not any("RESULTS" in i for i in KB_IDS)
