import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hybrid_rag import Document, HybridRetriever, RetrieverConfig, chunk_document  # noqa: E402

MANUAL_V1 = """# Resetting the X1 router
1. Hold the reset button for 10 seconds.
2. Wait for the light to blink amber.
Error E-1042 means the firmware is corrupt.
"""

MANUAL_V2 = """# Resetting the X1 router
1. Hold the reset button for 15 seconds.
2. Wait for the light to blink green.
Error E-1042 means the firmware is corrupt; reflash from the portal.
"""

WIKI = """# Warranty
Products are covered for 2 years from purchase.

## Claims
Submit the serial number and proof of purchase through the support portal.
"""

TICKET = """Customer reported the X1 printer jams on tray 2. Resolved by replacing the
feed roller kit RK-88 and clearing the sensor. Resolution: roller swapped, jam gone.
"""

DOCS = [
    Document("x1-manual@1.0", "x1-manual", "1.0", "manual", MANUAL_V1),
    Document("x1-manual@2.0", "x1-manual", "2.0", "manual", MANUAL_V2),
    Document("warranty@1.0", "warranty", "1.0", "wiki", WIKI),
    Document("ticket-881", "ticket-881", "1.0", "ticket", TICKET),
]


def test_manual_chunks_keep_section_and_steps_together():
    chunks = chunk_document(DOCS[0])
    assert len(chunks) == 1
    assert chunks[0].section == "Resetting the X1 router"
    assert "Hold the reset button" in chunks[0].text and "Wait for the light" in chunks[0].text


def test_wiki_chunks_split_on_headers():
    sections = [c.section for c in chunk_document(DOCS[2])]
    assert sections == ["Warranty", "Claims"]


def test_ticket_is_one_resolution_chunk():
    chunks = chunk_document(DOCS[3])
    assert len(chunks) == 1 and chunks[0].section == "resolution"


def test_bad_version_rejected():
    with pytest.raises(ValueError):
        chunk_document(Document("x", "x", "v2-beta", "wiki", "# t\nbody"))


def test_latest_version_only_returned_for_stale_conflict():
    r = HybridRetriever(DOCS)
    res = r.retrieve("what does error E-1042 mean")
    assert not res.abstained
    assert all(h.chunk.doc_id != "x1-manual@1.0" for h in res.hits)
    assert any(h.chunk.doc_id == "x1-manual@2.0" for h in res.hits)


def test_version_filter_can_be_disabled():
    r = HybridRetriever(DOCS, config=RetrieverConfig(latest_only=False))
    ids = {h.chunk.doc_id for h in r.retrieve("reset the X1 router").hits}
    assert "x1-manual@1.0" in ids


def test_exact_code_found_by_sparse_signal():
    r = HybridRetriever(DOCS)
    res = r.retrieve("RK-88")
    assert res.hits and res.hits[0].chunk.doc_id == "ticket-881"
    assert res.hits[0].bm25_score > 0


def test_paraphrase_found_by_dense_signal_or_bm25_fallback():
    r = HybridRetriever(DOCS)
    res = r.retrieve("how long is the product covered after purchase")
    assert not res.abstained
    assert res.hits[0].chunk.doc_family == "warranty"


def test_abstains_on_unrelated_query():
    r = HybridRetriever(DOCS)
    res = r.retrieve("recipe for sourdough bread with olives")
    assert res.abstained and res.hits == []


def test_retrieval_is_deterministic():
    r1 = HybridRetriever(DOCS).retrieve("reset router light")
    r2 = HybridRetriever(DOCS).retrieve("reset router light")
    assert [h.chunk.chunk_id for h in r1.hits] == [h.chunk.chunk_id for h in r2.hits]
