"""Deterministic knowledge graph over a knowledge base's chunks. No LLM, no new dependency.

Nodes:  Product, Document, Chunk, Code (error code, part number, article id, ticket id: E-1042, PN-1220, KB-0207, TKT-3052)
Edges:  Product -HAS_DOC-> Document -HAS_CHUNK-> Chunk -MENTIONS-> Code
        Chunk -REFERS_TO-> Document        when the chunk names an article or ticket id (KB-0207, TKT-3052) that resolves to a document
        Chunk -SHARES_PART-> Chunk         when two chunks in different documents name the same part number (PN-1220)

REFERS_TO and SHARES_PART are what make the graph more than a keyword index: they follow the identifiers people
actually write ("see KB-0207", "same blower as PN-1220") to text that shares no vocabulary with the question.

The graph is STATIC over all chunks and built once. Version and access filters are applied at query time by the
retriever (`hybrid.allowed`), never baked in. It only knows relations that are explicit in the text; it cannot link a
symptom to its fix unless a document says so.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field

CODE = re.compile(r"\b[A-Za-z]{1,3}-\d{1,4}\b")
CODE_NO_DASH = re.compile(r"\b([A-Za-z]{1,3})(\d{3,4})\b")      # "E1042" -> "E-1042" (3+ digits so X1/T5/W7 never match)
INFORMAL_REF = re.compile(r"\b(kb|tkt|pn)[\s-]?(\d{3,5})\b", re.I)   # agents type "kb0207", "KB 0207", "pn1220"
AMBIGUOUS_NOUNS = {"watch": r"\b(?:my|the|this|your|new|a)\s+watch\b"}   # "watch" is also a common verb

# Identifier families that are explicit cross-references. Ordinary error codes (E-1042, P-40, RK-88) are deliberately
# NOT followed across documents: many unrelated chunks share them, and following them would flood the results.
HOP_PREFIXES = {"KB", "TKT", "PN"}


def extract_codes(text: str) -> set[str]:
    """Normalised, upper-case identifiers in `text`, including informal spellings of article / ticket / part ids."""
    out = {m.upper() for m in CODE.findall(text)}
    out |= {f"{p}-{n}".upper() for p, n in INFORMAL_REF.findall(text)}
    return out


@dataclass
class Linked:
    products: list[str] = field(default_factory=list)
    codes: list[str] = field(default_factory=list)


class KnowledgeGraph:
    def __init__(self, chunks, doc_product: dict[str, str], doc_ref: dict[str, str] | None = None):
        """doc_ref maps an article / ticket id to its document id, e.g. {"KB-0207": "kb-0207@1.0"}."""
        self.n = len(chunks)
        self.chunk_doc = [c.doc_id for c in chunks]
        self.chunk_id = [c.chunk_id for c in chunks]
        self.chunk_product = [doc_product.get(c.doc_id, "") for c in chunks]     # "" = applies to all products
        self.ref_doc = {k.upper(): v for k, v in (doc_ref or {}).items()}
        # A model name such as NX-200 has the shape of an error code but names a product, so it must never act as a code edge.
        self.model_tokens = {name.split()[0].upper() for name in set(doc_product.values()) if name}
        self.chunk_codes: list[set[str]] = []
        self.code_chunks: dict[str, set[int]] = defaultdict(set)
        self.product_docs: dict[str, set[str]] = defaultdict(set)
        self.doc_chunks: dict[str, list[int]] = defaultdict(list)
        for i, c in enumerate(chunks):
            self.doc_chunks[c.doc_id].append(i)
            if c.quarantined:                     # quarantined text must not create paths to anything
                self.chunk_codes.append(set())
                continue
            codes = extract_codes(c.text) - self.model_tokens
            self.chunk_codes.append(codes)
            for code in codes:
                self.code_chunks[code].add(i)
            if self.chunk_product[i]:
                self.product_docs[self.chunk_product[i]].add(c.doc_id)
        self.products = sorted({p for p in self.chunk_product if p})
        self._alias_re = {p: self._aliases(p) for p in self.products}

    # ---- entity linking -------------------------------------------------------------------------------
    @staticmethod
    def _aliases(product: str) -> list[re.Pattern]:
        words = product.lower().split()
        pats = [re.escape(product.lower())]
        if len(words) > 1:
            if any(ch.isdigit() for ch in words[0]):
                pats.append(re.escape(words[0]))                  # model code: "x1", "t5", "nx-100"
            noun = words[-1]
            pats.append(AMBIGUOUS_NOUNS.get(noun, r"\b" + re.escape(noun) + r"s?\b"))
        return [re.compile(p if p.startswith(r"\b") else r"\b" + p + r"\b") for p in pats]

    def link(self, query: str) -> Linked:
        """Link products and KNOWN codes mentioned in the ORIGINAL query (never in LLM-written enrichment text)."""
        q = query.lower()
        products = [p for p in self.products if any(r.search(q) for r in self._alias_re[p])]
        found = extract_codes(query) | {f"{a}-{b}".upper() for a, b in CODE_NO_DASH.findall(query)}
        return Linked(products, sorted(c for c in found - self.model_tokens if c in self.code_chunks or c in self.ref_doc))

    # ---- multi-hop ---------------------------------------------------------------------------------------
    def hop_targets(self, i: int, max_df: int = 12) -> list[tuple[str, list[int]]]:
        """Chunks reachable from chunk `i` through an explicit cross-reference, as (identifier, candidate chunks).

        article / ticket id that resolves to a document -> that document's chunks   (REFERS_TO)
        part number shared with other documents         -> the other chunks naming it (SHARES_PART), if not too common
        """
        out: list[tuple[str, list[int]]] = []
        for code in sorted(self.chunk_codes[i]):
            if code in self.ref_doc:
                targets = [j for j in self.doc_chunks.get(self.ref_doc[code], []) if self.chunk_doc[j] != self.chunk_doc[i]]
            elif code.split("-")[0] in HOP_PREFIXES and len(self.code_chunks[code]) <= max_df:
                targets = [j for j in self.code_chunks[code] if self.chunk_doc[j] != self.chunk_doc[i]]
            else:
                continue
            if targets:
                out.append((code, sorted(targets)))
        return out

    # ---- inspection -------------------------------------------------------------------------------------
    def stats(self) -> dict:
        mentions = sum(len(c) for c in self.chunk_codes)
        top = sorted(self.code_chunks.items(), key=lambda kv: -len(kv[1]))[:5]
        refs = sum(1 for i in range(self.n) for code in self.chunk_codes[i] if code in self.ref_doc and self.ref_doc[code] != self.chunk_doc[i])
        parts = sum(1 for code, ix in self.code_chunks.items() if code.split("-")[0] == "PN" and len({self.chunk_doc[j] for j in ix}) > 1)
        return {"products": len(self.products), "documents": len(self.doc_chunks), "chunks": self.n, "codes": len(self.code_chunks),
                "edges_has_doc": sum(len(v) for v in self.product_docs.values()), "edges_has_chunk": self.n,
                "edges_mentions": mentions, "edges_refers_to": refs, "shared_parts": parts, "top_codes": {c: len(ix) for c, ix in top}}

    def to_dot(self, query: str, linked: Linked, hits: list[tuple[int, list[str]]],
               hop_edges: dict[int, tuple[int, str, int]] | None = None) -> str:
        """Graphviz DOT for the sub-graph behind one answer. Rendered client-side by st.graphviz_chart."""
        esc = lambda t: t.replace('"', "'")[:60]
        hop_edges = hop_edges or {}
        lines = ["digraph G {", "rankdir=LR;", 'node [fontname="Helvetica", fontsize=10];',
                 f'q [label="{esc(query)}", shape=oval, style=filled, fillcolor="#e8e8e8"];']
        for p in linked.products:
            lines += [f'"p:{p}" [label="{esc(p)}", shape=box, style=filled, fillcolor="#cfe8ff"];', f'q -> "p:{p}" [label="links"];']
        for code in linked.codes:
            lines += [f'"c:{code}" [label="{code}", shape=ellipse, style=filled, fillcolor="#ffe9b3"];', f'q -> "c:{code}" [label="links"];']
        shown = {i for i, _ in hits}
        for i, via in hits:
            node = f'"k:{self.chunk_id[i]}"'
            graph_only = i in hop_edges or any(v.startswith("injected") for v in via)
            lines.append(f'{node} [label="{esc(self.chunk_id[i])}", shape=note, style=filled, fillcolor="{"#ffd0d0" if graph_only else "#d9f2d9"}"];')
            if any(v.startswith("seed") for v in via):
                lines.append(f'q -> {node} [label="seed"];')
            for code in self.chunk_codes[i] & set(linked.codes):
                lines.append(f'"c:{code}" -> {node} [label="MENTIONS"];')
            if self.chunk_product[i] in linked.products:
                lines.append(f'"p:{self.chunk_product[i]}" -> {node} [label="HAS_DOC"];')
        for tgt, (src, code, hop) in hop_edges.items():
            if src not in shown:
                lines.append(f'"k:{self.chunk_id[src]}" [label="{esc(self.chunk_id[src])}", shape=note, style=filled, fillcolor="#eeeeee"];')
            lines.append(f'"k:{self.chunk_id[src]}" -> "k:{self.chunk_id[tgt]}" [label="hop{hop}: {code}", color="#c0392b", fontcolor="#c0392b"];')
        lines.append("}")
        return "\n".join(l for l in lines if l)
