"""Loaders for the synthetic knowledge vault and the golden set (data/ at the repo root).

Vault layout: data/knowledge_vault/{manuals,wiki,tickets}/*.md, each file starting with a
front-matter block (doc_id, doc_family, version, source_type, product, access) then the body.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from .corpus import Document

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
VAULT_DIR = DATA_DIR / "knowledge_vault"
KB_DIR = DATA_DIR.parent / "docs" / "knowledge_base"     # graph demo knowledge base: linked manuals, wiki articles, tickets
NON_DOCUMENTS = {"README.md", "RESULTS.md", "RESULTS_HELDOUT.md", "RESULTS_MINILM.md", "RESULTS_HELDOUT_MINILM.md", "test_questions.md"}
_FRONT = re.compile(r"\A---\n(.*?)\n---\n(.*)\Z", re.S)
_REQUIRED = ("doc_id", "doc_family", "version", "source_type")


def parse_vault_file(path: Path) -> Document:
    m = _FRONT.match(path.read_text())
    if not m:
        raise ValueError(f"{path}: missing front matter")
    meta = dict(line.split(": ", 1) for line in m.group(1).splitlines() if ": " in line)
    missing = [k for k in _REQUIRED if k not in meta]
    if missing:
        raise ValueError(f"{path}: front matter missing {missing}")
    return Document(
        doc_id=meta["doc_id"], doc_family=meta["doc_family"], version=meta["version"],
        source_type=meta["source_type"], text=m.group(2).strip(),
        metadata={k: v for k, v in meta.items() if k not in _REQUIRED},
        access=meta.get("access", "public"),
    )


def load_documents(vault: Path | None = None) -> list[Document]:
    root = vault or VAULT_DIR
    return [parse_vault_file(p) for p in sorted(root.rglob("*.md")) if p.name not in NON_DOCUMENTS]


def load_golden(path: Path | None = None) -> list[dict]:
    return json.loads((path or DATA_DIR / "golden_set.json").read_text())


def load_kb_documents() -> list[Document]:
    return load_documents(KB_DIR)


def load_graph_questions(path: Path | None = None) -> list[dict]:
    return json.loads((path or KB_DIR / "graph_questions.json").read_text())
