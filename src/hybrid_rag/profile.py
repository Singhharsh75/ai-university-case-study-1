"""Corpus profile: what is actually in the vault, before anyone tunes retrieval.

    PYTHONPATH=src python3 -m hybrid_rag.profile
"""

from __future__ import annotations

import statistics
from collections import Counter, defaultdict

from .corpus import chunk_document
from .data import load_documents


def profile() -> dict:
    docs = load_documents()
    by_type: dict[str, list] = defaultdict(list)
    for d in docs:
        by_type[d.source_type].append(d)
    out: dict = {"documents": len(docs), "by_type": {}, "access": dict(Counter(d.access for d in docs)),
                 "multi_version_families": {}}
    for stype, ds in by_type.items():
        chunks = [c for d in ds for c in chunk_document(d)]
        out["by_type"][stype] = {
            "docs": len(ds), "chunks": len(chunks),
            "chars_median": int(statistics.median(len(d.text) for d in ds)),
            "chars_max": max(len(d.text) for d in ds),
            "chunk_chars_median": int(statistics.median(len(c.text) for c in chunks)),
        }
    fam: dict[str, list[str]] = defaultdict(list)
    for d in docs:
        fam[d.doc_family].append(d.version)
    out["multi_version_families"] = {f: sorted(v) for f, v in fam.items() if len(v) > 1}
    out["total_chunks"] = sum(v["chunks"] for v in out["by_type"].values())
    return out


if __name__ == "__main__":
    import json
    print(json.dumps(profile(), indent=2))
