"""Entity-relationship graph over document chunks (the "Company A acquired Company B" kind of GraphRAG).

This complements `graph_rag.graph.KnowledgeGraph`, which follows explicit identifiers (KB-/TKT-/PN- references). Here the
nodes are named entities and the edges are verbs stated in the text, so a question can be answered by chaining facts that
live in different documents:  Company A -acquired-> Company B -owns-> Product X.

Deterministic and offline: sentence patterns over capitalised names, no LLM, no new dependency. That makes it
cheap and auditable, and also limited: it only finds the verbs in `_VERBS`, in plain active or passive sentences, between
capitalised names. A fact phrased any other way is missed, never invented. Every edge keeps its provenance (document, chunk,
section, the exact sentence) so a path can always be traced to the text that supports it.

Access: the graph is built once over all non-quarantined chunks; the caller passes the retriever's `allowed` set at query
time so a customer never sees an edge whose source chunk they may not read.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field

# --- predicates: (regex, canonical predicate, swap subject/object for passive voice) -----------------------------------------------
_VERBS: list[tuple[str, str, bool]] = [
    (r"was\s+acquired\s+by|were\s+acquired\s+by|is\s+acquired\s+by", "acquired", True),
    (r"is\s+owned\s+by|are\s+owned\s+by|was\s+bought\s+by|is\s+a\s+subsidiary\s+of|is\s+a\s+division\s+of", "owns", True),
    (r"is\s+part\s+of|is\s+a\s+part\s+of|belongs\s+to|is\s+a\s+component\s+of|is\s+included\s+in", "part of", False),
    (r"depends\s+on|relies\s+on|requires|needs", "depends on", False),
    (r"partners\s+with|partnered\s+with|collaborates\s+with|works\s+with", "partners with", False),
    (r"integrates\s+with|connects\s+to|is\s+compatible\s+with", "connects to", False),
    (r"reports\s+to", "reports to", False),
    (r"acquired|acquires|bought|purchased|took\s+over", "acquired", False),
    (r"owns|owned|holds", "owns", False),
    (r"manufactures|manufactured|produces|produced|develops|developed|builds|built|makes|made", "develops", False),
    (r"supplies|supplied|provides|provided|sells|sold|ships", "supplies", False),
    (r"includes|contains|comprises|consists\s+of", "includes", False),
    (r"replaces|replaced|supersedes|superseded", "replaces", False),
    (r"manages|managed|leads|led|runs", "manages", False),
]
OWNERSHIP = frozenset({"owns", "acquired"})
_OWNERSHIP_WORDS = re.compile(r"\b(own\w*|acqui\w+|subsidiar\w+|parent|indirect\w*|belong\w*|bought|purchase\w*)\b", re.I)

_TOKEN = r"[A-Z][\w\-&]*"
_NAME = rf"(?:{_TOKEN}(?:\s+(?:{_TOKEN}|\d+))*(?:\s+of\s+{_TOKEN}(?:\s+{_TOKEN})*)?)"
_PATTERNS = [(re.compile(rf"(?P<s>{_NAME})\s+(?:has\s+|have\s+|had\s+|also\s+|now\s+)?(?P<v>{verb})\s+(?:the\s+|a\s+|an\s+)?(?P<o>{_NAME})"), pred, swap)
             for verb, pred, swap in _VERBS]
_LEADING_NOISE = {"the", "a", "an", "in", "on", "at", "after", "before", "later", "then", "also", "today", "however", "since", "when", "while",
                  "if", "and", "but", "or", "so", "this", "that", "these", "those", "meanwhile", "subsequently", "finally", "recently",
                  "note", "see", "per", "our", "their", "its", "his", "her", "each", "every", "any", "all", "some", "both", "once", "because"}
_CORP_SUFFIX = {"inc", "inc.", "corp", "corp.", "corporation", "ltd", "ltd.", "llc", "gmbh", "plc", "co", "co."}
_SENTENCE = re.compile(r"(?<=[.!?])\s+|\n+")
_PRODUCT_WORDS = {"product", "service", "platform", "device", "router", "switch", "camera", "module", "system", "app", "software", "suite", "printer", "watch"}
_CODE_LIKE = re.compile(r"[A-Za-z]+-?\d+")


def _clean(name: str) -> str:
    toks = name.strip(" ,.;:()[]\"'").split()
    while toks and (toks[0].lower() in _LEADING_NOISE or toks[0].isdigit()):
        toks.pop(0)
    return " ".join(toks)


def entity_key(name: str) -> str:
    """Deduplication key: case-folded, punctuation and corporate suffixes removed ("Acme Inc." == "ACME" == "acme").
    The display name keeps the suffix; only the key drops it."""
    toks = _clean(name).split()
    while len(toks) > 1 and toks[-1].lower().strip(".,") in _CORP_SUFFIX:
        toks.pop()
    return re.sub(r"[^\w\s\-&]", "", " ".join(toks)).casefold().strip()


@dataclass(frozen=True)
class Relation:
    subj: str                  # entity keys
    pred: str
    obj: str
    doc_id: str
    chunk_id: str
    chunk_idx: int
    section: str
    sentence: str


@dataclass
class Entity:
    key: str
    name: str                                    # display name (the first surface form seen)
    aliases: set[str] = field(default_factory=set)
    docs: set[str] = field(default_factory=set)
    chunks: set[int] = field(default_factory=set)
    category: str = "Entity"


@dataclass
class RelationResult:
    entities: list[str] = field(default_factory=list)          # entity keys found in the question
    paths: list[list[Relation]] = field(default_factory=list)  # each path is an ordered chain of edges
    truncated: bool = False


class RelationGraph:
    def __init__(self, chunks, max_nodes: int = 20000):
        self.entities: dict[str, Entity] = {}
        self.relations: list[Relation] = []
        self.out: dict[str, list[int]] = defaultdict(list)
        self.inc: dict[str, list[int]] = defaultdict(list)
        self.chunks = chunks
        seen: set[tuple] = set()
        votes: dict[str, Counter] = defaultdict(Counter)
        for i, c in enumerate(chunks):
            if c.quarantined:                               # instruction-like text must not create edges
                continue
            for sentence in _sentences(c.text):
                for rel, subj_name, obj_name in self._extract(sentence, c, i):
                    sig = (rel.subj, rel.pred, rel.obj, rel.chunk_idx)
                    if sig in seen or rel.subj == rel.obj or len(self.entities) >= max_nodes:
                        continue
                    seen.add(sig)
                    self.relations.append(rel)
                    for key, surface, role in ((rel.subj, subj_name, "s"), (rel.obj, obj_name, "o")):
                        e = self.entities.setdefault(key, Entity(key, surface))
                        e.aliases.add(surface)
                        e.docs.add(c.doc_id)
                        e.chunks.add(i)
                        votes[key][(role, rel.pred)] += 1
        for n, r in enumerate(self.relations):
            self.out[r.subj].append(n)
            self.inc[r.obj].append(n)
        for key, e in self.entities.items():
            e.category = _categorise(e.name, votes[key])
        self._alias_re = None

    # ---- extraction -------------------------------------------------------------------------------------------
    @staticmethod
    def _extract(sentence: str, chunk, idx: int):
        for pattern, pred, swap in _PATTERNS:
            for m in pattern.finditer(sentence):
                s, o = _clean(m.group("s")), _clean(m.group("o"))
                if not s or not o or entity_key(s) == "" or entity_key(o) == "":
                    continue
                if swap:
                    s, o = o, s
                yield Relation(entity_key(s), pred, entity_key(o), chunk.doc_id, chunk.chunk_id, idx, chunk.section, sentence.strip()), s, o

    # ---- lookup -----------------------------------------------------------------------------------------------
    def find_entities(self, text: str) -> list[str]:
        """Entities named in `text` (longest alias first, each span claimed once)."""
        if self._alias_re is None:
            names = sorted({(a.casefold(), k) for k, e in self.entities.items() for a in e.aliases | {e.name}
                            if len(entity_key(a)) >= 2}, key=lambda x: -len(x[0]))
            self._alias_re = [(re.compile(r"(?<![\w\-])" + re.escape(entity_key(a)) + r"(?![\w\-])"), k) for a, k in names]
        low = text.casefold()
        found: list[str] = []
        for pat, key in self._alias_re:
            m = pat.search(low)
            if m and key not in found:
                found.append(key)
                low = low[:m.start()] + " " * (m.end() - m.start()) + low[m.end():]
        return found

    # ---- traversal --------------------------------------------------------------------------------------------
    def _chains(self, start: str, forward: bool, preds: frozenset[str] | None, allowed_edge, max_depth: int, budget: list[int]):
        """Maximal directed chains from `start` (edges followed forward or backward), bounded by depth and a visit budget.
        Backward chains are returned root-first so they read in the direction of the relation."""
        adj = self.out if forward else self.inc
        results: list[list[int]] = []

        def walk(node: str, trail: list[int], seen: set[str]) -> None:
            if budget[0] <= 0:
                return
            budget[0] -= 1
            nxt = [n for n in adj.get(node, []) if allowed_edge(self.relations[n]) and (preds is None or self.relations[n].pred in preds)]
            nxt = [n for n in nxt if (self.relations[n].obj if forward else self.relations[n].subj) not in seen]
            if not nxt or len(trail) >= max_depth:
                if trail:
                    results.append(trail)
                return
            for n in nxt:
                r = self.relations[n]
                walk(r.obj if forward else r.subj, trail + [n], seen | {r.obj if forward else r.subj})

        walk(start, [], {start})
        return [t if forward else t[::-1] for t in results]

    def search(self, question: str, allowed_chunks: set[int] | None = None, max_depth: int = 3, max_paths: int = 6,
               max_visits: int = 500) -> RelationResult:
        """Relationship paths around the entities named in the question. Edges whose source chunk is not in `allowed_chunks`
        are invisible. Ownership questions follow only ownership edges, so "who indirectly owns X" returns the ownership chain."""
        ents = self.find_entities(question)
        res = RelationResult(entities=ents)
        if not ents:
            return res
        ok = (lambda r: True) if allowed_chunks is None else (lambda r: r.chunk_idx in allowed_chunks)
        preds = OWNERSHIP if _OWNERSHIP_WORDS.search(question) else None
        budget = [max_visits]
        chains: list[list[int]] = []
        for a in ents:
            for forward in (False, True):
                chains += self._chains(a, forward, preds, ok, max_depth, budget)
        # a chain touching several of the named entities is the strongest evidence, so rank those first; then prefer longer (indirect), then longer chains (indirect), then more distinct documents
        def score(c: list[int]) -> tuple:
            nodes = {self.relations[n].subj for n in c} | {self.relations[n].obj for n in c}
            return (-len(nodes & set(ents)), -len(c), -len({self.relations[n].doc_id for n in c}))
        uniq, seen_sig = [], set()
        for c in sorted(chains, key=score):
            sig = tuple(c)
            if sig in seen_sig or any(set(c) <= set(u) for u in uniq):    # drop chains contained in a longer one already kept
                continue
            seen_sig.add(sig)
            uniq.append(c)
        res.truncated = budget[0] <= 0 or len(uniq) > max_paths
        res.paths = [[self.relations[n] for n in c] for c in uniq[:max_paths]]
        return res

    # ---- views ------------------------------------------------------------------------------------------------
    def label(self, key: str) -> str:
        return self.entities[key].name if key in self.entities else key

    def path_text(self, path: list[Relation]) -> str:
        parts = [self.label(path[0].subj)]
        for r in path:
            parts.append(f"—{r.pred}→ {self.label(r.obj)}")
        return " ".join(parts)

    def visible(self, allowed_chunks: set[int] | None) -> list[Relation]:
        return [r for r in self.relations if allowed_chunks is None or r.chunk_idx in allowed_chunks]

    def stats(self, allowed_chunks: set[int] | None = None) -> dict:
        rels = self.visible(allowed_chunks)
        used = {r.subj for r in rels} | {r.obj for r in rels}
        return {"entities": len(used), "relations": len(rels), "documents": len({r.doc_id for r in rels}),
                "predicates": dict(Counter(r.pred for r in rels).most_common()),
                "categories": dict(Counter(self.entities[k].category for k in used).most_common())}

    def to_dot(self, relations: list[Relation], max_nodes: int = 40, highlight: set[str] | None = None) -> str:
        """Graphviz DOT for at most `max_nodes` entities (highest degree first) so big graphs stay readable."""
        deg = Counter()
        for r in relations:
            deg[r.subj] += 1
            deg[r.obj] += 1
        keep = {k for k, _ in deg.most_common(max_nodes)}
        esc = lambda t: t.replace('"', "'")[:40]
        colour = {"Organization": "#cfe8ff", "Product": "#d9f2d9", "Component": "#ffe9b3", "Person": "#f3d9fa", "Entity": "#eeeeee"}
        lines = ["digraph G {", "rankdir=LR;", 'node [fontname="Helvetica", fontsize=10, shape=box, style="rounded,filled"];']
        for k in keep:
            e = self.entities[k]
            pen = ', penwidth=3, color="#c0392b"' if highlight and k in highlight else ""
            lines.append(f'"{k}" [label="{esc(e.name)}", fillcolor="{colour.get(e.category, "#eeeeee")}"{pen}];')
        for r in relations:
            if r.subj in keep and r.obj in keep:
                lines.append(f'"{r.subj}" -> "{r.obj}" [label="{r.pred}", fontsize=9];')
        lines.append("}")
        return "\n".join(lines)


def _sentences(text: str) -> list[str]:
    out = []
    # An abbreviation's dot ends no sentence when a lower-case word follows ("Acme Inc. partners with ..."). Before a capital it is ambiguous; treat it as an end.
    text = re.sub(r"\b(Inc|Corp|Ltd|Co|Bros|Mr|Ms|Dr)\.(?=\s+[a-z])", r"\1", text)
    for line in _SENTENCE.split(text):
        line = re.sub(r"^[\s>*\-\d.)]+", "", line).strip()
        if line and not line.startswith("#"):
            out.append(line)
    return out


def _categorise(name: str, votes: Counter) -> str:
    """Heuristic label for display and filtering only. It is never used to decide what is retrieved."""
    words = {w.casefold() for w in name.split()}
    if words & _PRODUCT_WORDS or any(_CODE_LIKE.fullmatch(w) for w in name.split()):
        return "Product"
    if any(role == "s" and p in {"acquired", "partners with", "supplies", "develops", "owns"} or role == "o" and p == "acquired" for (role, p) in votes):
        return "Organization"
    if any(role == "s" and p in {"reports to", "manages"} for (role, p) in votes):
        return "Person"
    if any(role == "o" and p in {"depends on", "part of", "includes"} for (role, p) in votes):
        return "Component"
    return "Entity"


class RelationRetriever:
    """Wraps a pipeline retriever (v2 routed retriever). It abstains exactly when the wrapped retriever abstains, never
    widens access (supporting chunks must be in `hybrid.allowed`), and adds at most `max_chunks` evidence chunks, replacing
    the lowest-ranked hits so the total never exceeds the wrapped result."""

    def __init__(self, base, graph: RelationGraph, hybrid, max_chunks: int = 3, max_depth: int = 3):
        self.base, self.graph, self.hybrid, self.max_chunks, self.max_depth = base, graph, hybrid, max_chunks, max_depth

    @property
    def last(self):
        return getattr(self.base, "last", None)

    def retrieve(self, query: str):
        from hybrid_rag.retriever import Hit
        res = self.base.retrieve(query)
        if res.abstained:
            return res
        found = self.graph.search(query, self.hybrid.allowed, max_depth=self.max_depth)
        info = {"entities": [self.graph.label(k) for k in found.entities], "paths": [], "added": [], "truncated": found.truncated}
        res.meta = {**res.meta, "relations": info}
        if not found.paths:
            return res
        info["paths"] = [{"text": self.graph.path_text(p),
                          "edges": [{"from": self.graph.label(r.subj), "relation": r.pred, "to": self.graph.label(r.obj), "doc": r.doc_id,
                                     "chunk": r.chunk_id, "section": r.section, "sentence": r.sentence} for r in p]} for p in found.paths]
        have = {h.chunk.chunk_id for h in res.hits}
        wanted: list[int] = []
        for p in found.paths:
            for r in p:
                if r.chunk_idx not in wanted and r.chunk_idx in self.hybrid.allowed:
                    wanted.append(r.chunk_idx)
        support = {h.chunk.chunk_id for h in res.hits if any(self.hybrid.chunks[i].chunk_id == h.chunk.chunk_id for i in wanted)}
        new = [i for i in wanted if self.hybrid.chunks[i].chunk_id not in have][: self.max_chunks]
        if not new:
            return res
        keep = [h for h in res.hits if h.chunk.chunk_id in support]
        rest = [h for h in res.hits if h.chunk.chunk_id not in support]
        room = len(res.hits) - len(keep) - len(new)
        added = [Hit(self.hybrid.chunks[i], 0.0, 0.0, 0.0, via=["relation path"]) for i in new]
        res.hits = keep + added + rest[: max(room, 0)]
        info["added"] = [h.chunk.chunk_id for h in added]
        return res
