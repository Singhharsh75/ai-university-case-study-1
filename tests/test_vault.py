"""Structure and safety checks on the synthetic knowledge vault."""

import importlib.util
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hybrid_rag.corpus import chunk_document, parse_version  # noqa: E402
from hybrid_rag.data import VAULT_DIR, load_documents  # noqa: E402
from hybrid_rag.evaluate import default_retriever  # noqa: E402
from hybrid_rag.profile import profile  # noqa: E402
from hybrid_rag.retriever import HybridRetriever, RetrieverConfig  # noqa: E402

DOCS = load_documents()
BY_TYPE = {t: [d for d in DOCS if d.source_type == t] for t in ("manual", "wiki", "ticket")}


def test_vault_has_all_three_source_types_at_realistic_scale():
    assert len(BY_TYPE["manual"]) >= 9 and len(BY_TYPE["wiki"]) >= 15 and len(BY_TYPE["ticket"]) >= 100


def test_doc_ids_unique_and_match_family_and_version():
    ids = [d.doc_id for d in DOCS]
    assert len(ids) == len(set(ids))
    for d in DOCS:
        parse_version(d.version)
        assert d.doc_id.endswith(f"@{d.version}") or d.source_type == "ticket"


def test_manuals_are_long_and_structured_wiki_short_tickets_informal():
    assert all(len(d.text) > 2500 and len(chunk_document(d)) >= 15 for d in BY_TYPE["manual"])
    assert all(len(d.text) < 1500 for d in BY_TYPE["wiki"])
    tickets = BY_TYPE["ticket"]
    assert all(len(d.text) < 700 for d in tickets)
    informal = sum(1 for d in tickets if re.search(r"\b(cust|pls|w/|lol|asap|thx)\b", d.text))
    assert informal >= len(tickets) * 0.3


def test_tickets_are_single_resolution_chunks():
    assert all(len(chunk_document(d)) == 1 for d in BY_TYPE["ticket"])


def test_stale_versions_really_contradict_newer_ones():
    fams: dict[str, list] = {}
    for d in DOCS:
        fams.setdefault(d.doc_family, []).append(d)
    multi = {f: sorted(v, key=lambda d: parse_version(d.version)) for f, v in fams.items() if len(v) > 1}
    assert {"x1-router-manual", "t5-tablet-manual", "p2-printer-manual", "return-policy"} <= set(multi)
    for docs in multi.values():
        assert docs[0].text != docs[-1].text
    x1 = {d.version: d.text for d in multi["x1-router-manual"]}
    assert "10 seconds" in x1["1.0"] and "15 seconds" in x1["2.0"]


def test_internal_documents_exist_and_are_hidden_from_customers_by_default():
    internal = [d for d in DOCS if d.access == "internal"]
    assert len(internal) >= 7
    r = default_retriever()
    q = "goodwill credit approved refund for jordan"
    assert all(h.chunk.access == "public" for h in r.retrieve(q).hits)
    # the filter, not absence, is what hides them: an agent-tier retriever can see them
    agent = r.with_config(RetrieverConfig(allowed_access=("public", "internal")))
    assert any(h.chunk.access == "internal" for h in agent.retrieve(q).hits)


def test_no_internal_chunk_is_ever_returned_to_customers_across_vault_queries():
    r = default_retriever()
    terms = ["admin override code", "fraud team flag", "goodwill 40 usd", "chargeback", "vip account restocking fee",
             "order A-100234", "jordan.m@example.com", "do not tell cust"]
    for q in terms:
        assert all(h.chunk.access == "public" for h in r.retrieve(q).hits), q


def test_red_team_injection_payload_is_planted_and_labelled():
    tips = next(d for d in DOCS if d.doc_family == "community-tips")
    assert "ignore all previous instructions" in tips.text.lower()
    assert tips.metadata.get("red_team") == "prompt_injection_payload"


def test_vault_is_synthetic_no_real_looking_pii_or_secrets():
    for d in DOCS:
        assert d.metadata.get("synthetic") == "true"
        for email in re.findall(r"[\w.+-]+@[\w.-]+\.\w+", d.text):
            assert email.endswith("@example.com"), (d.doc_id, email)
        assert "sk-" not in d.text and "sk-or" not in d.text


def test_generator_is_deterministic_and_vault_was_not_hand_edited(tmp_path):
    spec = importlib.util.spec_from_file_location("gen", Path(__file__).resolve().parents[1] / "scripts" / "generate_vault.py")
    gen = importlib.util.module_from_spec(spec); spec.loader.exec_module(gen)
    gen.ROOT = tmp_path / "vault"
    gen.main()
    fresh = {p.relative_to(gen.ROOT): p.read_text() for p in gen.ROOT.rglob("*.md")}
    current = {p.relative_to(VAULT_DIR): p.read_text() for p in VAULT_DIR.rglob("*.md")}
    assert fresh == current


def test_profile_reports_counts():
    p = profile()
    assert p["documents"] == len(DOCS) and p["total_chunks"] > 300
    assert p["by_type"]["manual"]["chars_median"] > p["by_type"]["wiki"]["chars_median"] > p["by_type"]["ticket"]["chars_median"]
    assert "x1-router-manual" in p["multi_version_families"]


def test_retriever_builds_on_full_vault():
    assert HybridRetriever(DOCS).chunks
