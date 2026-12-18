"""Deterministic knowledge graph over the vault's chunks. No LLM, no new dependency.

Nodes:  Product, Document, Chunk, Code (error code or part number such as E-1042, P-40, RK-88, TC-60)
Edges:  Product -HAS_DOC-> Document -HAS_CHUNK-> Chunk -MENTIONS-> Code

The graph is STATIC over all chunks and built once. Version and access filters are applied at query time by the
retriever (`hybrid.allowed`), never baked in, so live settings (latest-version toggle, access tier) stay correct.
It only knows relations that are explicit in the text; it cannot link a symptom to its fix.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field

CODE = re.compile(r"\b[A-Za-z]{1,3}-\d{1,4}\b")
CODE_NO_DASH = re.compile(r"\b([A-Za-z]{1,3})(\d{3,4})\b")      # "E1042" -> "E-1042" (3+ digits so X1/T5/W7 never match)
AMBIGUOUS_NOUNS = {"watch": r"\b(?:my|the|this|your|new|a)\s+watch\b"}   # "watch" is also a common verb


@dataclass
class Linked:
    products: list[str] = field(default_factory=list)
    codes: list[str] = field(default_factory=list)


class KnowledgeGraph:
    def __init__(self, chunks, doc_product: dict[str, str]):
        self.n = len(chunks)
        self.chunk_doc = [c.doc_id for c in chunks]
        self.chunk_id = [c.chunk_id for c in chunks]
        self.chunk_product = [doc_product.get(c.doc_id, "") for c in chunks]     # "" = applies to all products
        self.chunk_codes: list[set[str]] = []
        self.code_chunks: dict[str, set[int]] = defaultdict(set)
        self.product_docs: dict[str, set[str]] = defaultdict(set)
        self.doc_chunks: dict[str, list[int]] = defaultdict(list)
        for i, c in enumerate(chunks):
            self.doc_chunks[c.doc_id].append(i)
            if c.quarantined:                     # quarantined text must not create paths to anything
                self.chunk_codes.append(set())
                continue
            codes = {m.upper() for m in CODE.findall(c.text)}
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
                pats.append(re.escape(words[0]))                  # model code: "x1", "t5"
            noun = words[-1]
            pats.append(AMBIGUOUS_NOUNS.get(noun, r"\b" + re.escape(noun) + r"s?\b"))
        return [re.compile(p if p.startswith(r"\b") else r"\b" + p + r"\b") for p in pats]

    def link(self, query: str) -> Linked:
        """Link products and KNOWN codes mentioned in the ORIGINAL query (never in LLM-written enrichment text)."""
        q = query.lower()
        products = [p for p in self.products if any(r.search(q) for r in self._alias_re[p])]
        found = {m.upper() for m in CODE.findall(query)}
        found |= {f"{a}-{b}".upper() for a, b in CODE_NO_DASH.findall(query)}
        return Linked(products, sorted(c for c in found if c in self.code_chunks))

    # ---- inspection -------------------------------------------------------------------------------------
    def stats(self) -> dict:
        mentions = sum(len(c) for c in self.chunk_codes)
        top = sorted(self.code_chunks.items(), key=lambda kv: -len(kv[1]))[:5]
        return {"products": len(self.products), "documents": len(self.doc_chunks), "chunks": self.n, "codes": len(self.code_chunks),
                "edges_has_doc": sum(len(v) for v in self.product_docs.values()), "edges_has_chunk": self.n,
                "edges_mentions": mentions, "top_codes": {c: len(ix) for c, ix in top}}

    def to_dot(self, query: str, linked: Linked, hits: list[tuple[int, list[str]]]) -> str:
        """Graphviz DOT for the sub-graph behind one answer. Rendered client-side by st.graphviz_chart."""
        esc = lambda t: t.replace('"', "'")[:60]
        lines = ["digraph G {", "rankdir=LR;", 'node [fontname="Helvetica", fontsize=10];',
                 f'q [label="{esc(query)}", shape=oval, style=filled, fillcolor="#e8e8e8"];']
        seen: set[str] = set()
        for p in linked.products:
            lines += [f'"p:{p}" [label="{esc(p)}", shape=box, style=filled, fillcolor="#cfe8ff"];', f'q -> "p:{p}" [label="links"];']
            seen.add(p)
        for code in linked.codes:
            lines += [f'"c:{code}" [label="{code}", shape=ellipse, style=filled, fillcolor="#ffe9b3"];', f'q -> "c:{code}" [label="links"];']
        for i, via in hits:
            node = f'"k:{self.chunk_id[i]}"'
            injected = any(v.startswith("injected") for v in via)
            lines.append(f'{node} [label="{esc(self.chunk_id[i])}", shape=note, style=filled, fillcolor="{"#ffd0d0" if injected else "#d9f2d9"}"];')
            lines.append(f'q -> {node} [label="seed"{", style=dashed" if all(v.startswith("injected") for v in via) else ""}];' if "seed" in " ".join(via) else "")
            for code in self.chunk_codes[i] & set(linked.codes):
                lines.append(f'"c:{code}" -> {node} [label="MENTIONS"];')
            if self.chunk_product[i] in linked.products:
                lines.append(f'"p:{self.chunk_product[i]}" -> {node} [label="HAS_DOC"];')
        lines.append("}")
        return "\n".join(l for l in lines if l)
