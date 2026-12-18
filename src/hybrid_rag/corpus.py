"""Document model and source-aware chunking.

Chunk boundaries follow each source type's own structure (see case study §2):
- manual: procedure steps (numbered lines) and section headers
- wiki:   markdown section headers (## ...)
- ticket: the whole resolution summary is one chunk (short, self-contained)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .security import scan_injection

SOURCE_TYPES = ("manual", "wiki", "ticket")


@dataclass(frozen=True)
class Document:
    doc_id: str          # unique id of this document version, e.g. "router-x1-manual@2.1"
    doc_family: str      # stable id across versions, e.g. "router-x1-manual"
    version: str        # dotted version string, e.g. "2.1"
    source_type: str     # one of SOURCE_TYPES
    text: str
    metadata: dict = field(default_factory=dict)
    access: str = "public"   # "public" (customer-visible) or "internal" (agents only)


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    doc_family: str
    version: tuple[int, ...]
    source_type: str
    section: str
    text: str
    access: str = "public"
    quarantined: bool = False   # instruction-like content found at ingestion; never retrieved


_HEADER = re.compile(r"^(#{1,6})\s+(.*)$")
_STEP = re.compile(r"^\s*(\d+[.)]|[-*])\s+")


def parse_version(version: str) -> tuple[int, ...]:
    """'2.10' -> (2, 10). Non-numeric parts are rejected early rather than sorted wrong."""
    parts = version.strip().split(".")
    if not all(p.isdigit() for p in parts):
        raise ValueError(f"version must be dotted integers, got {version!r}")
    return tuple(int(p) for p in parts)


def chunk_document(doc: Document) -> list[Chunk]:
    if doc.source_type not in SOURCE_TYPES:
        raise ValueError(f"unknown source_type {doc.source_type!r}")
    version = parse_version(doc.version)

    if doc.source_type == "ticket":
        pieces = [("resolution", doc.text.strip())]
    elif doc.source_type == "wiki":
        pieces = _split_by_headers(doc.text)
    else:  # manual
        pieces = _split_manual(doc.text)

    product = str(doc.metadata.get("product", "")).strip()
    chunks = []
    for i, (section, text) in enumerate(p for p in pieces if p[1]):
        # Contextual prefix: an error-code entry on its own never names the product, so a query like "X1 router shows E-2001"
        # matched tickets that do. Naming the product inside the chunk keeps the entry findable by the question a customer asks.
        if doc.source_type == "manual" and product and _ERROR_LINE.match(text):
            text = f"{product}. {text}"
        chunks.append(Chunk(
            chunk_id=f"{doc.doc_id}#{i}",
            doc_id=doc.doc_id,
            doc_family=doc.doc_family,
            version=version,
            source_type=doc.source_type,
            section=section,
            text=text,
            access=doc.access,
            quarantined=bool(scan_injection(text)),
        ))
    return chunks


def _split_by_headers(text: str) -> list[tuple[str, str]]:
    sections: list[tuple[str, list[str]]] = [("intro", [])]
    for line in text.splitlines():
        m = _HEADER.match(line)
        if m:
            sections.append((m.group(2).strip(), [line]))
        else:
            sections[-1][1].append(line)
    return [(name, "\n".join(lines).strip()) for name, lines in sections]


def _split_manual(text: str) -> list[tuple[str, str]]:
    """Group each section header with its following procedure steps."""
    pieces: list[tuple[str, str]] = []
    section, buf = "intro", []
    for line in text.splitlines():
        m = _HEADER.match(line)
        if m:
            pieces.append((section, "\n".join(buf).strip()))
            section, buf = m.group(2).strip(), [line]
        else:
            buf.append(line)
    pieces.append((section, "\n".join(buf).strip()))
    # Long sections are split at step boundaries so a single procedure never gets cut mid-step.
    out: list[tuple[str, str]] = []
    for name, body in pieces:
        if name.lower() == "error codes":
            out.extend(_split_error_codes(name, body))
        else:
            out.extend(_split_steps(name, body, max_lines=12))
    return out


_ERROR_LINE = re.compile(r"^\s*Error\s+([A-Z]{1,3}-\d+)\b")


def _split_error_codes(name: str, body: str) -> list[tuple[str, str]]:
    """An error-code section is a lookup table: each entry is its own chunk.

    One chunk per section buried a code in four other codes' text, so BM25 length normalisation ranked short tickets that
    merely mention the code above the manual that defines it. Lines that are not an entry stay attached to the section header.
    """
    head, entries = [], []
    for line in body.splitlines():
        m = _ERROR_LINE.match(line)
        if m:
            entries.append((f"{name} {m.group(1)}", line.strip()))
        elif line.strip() and not entries:
            head.append(line)
    if not entries:
        return [(name, body)]
    return ([(name, "\n".join(head).strip())] if len(head) > 1 else []) + entries


def _split_steps(name: str, body: str, max_lines: int) -> list[tuple[str, str]]:
    lines = body.splitlines()
    if len(lines) <= max_lines:
        return [(name, body)]
    groups, cur = [], []
    for line in lines:
        if _STEP.match(line) and len(cur) >= max_lines // 2:
            groups.append(cur)
            cur = []
        cur.append(line)
    if cur:
        groups.append(cur)
    return [(name, "\n".join(g).strip()) for g in groups]
