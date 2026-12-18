"""Sparse (BM25) and dense (cosine) indexes over chunks.

Dense embedding is behind a small protocol so the default can run offline
(HashingEmbedder) and a real model can be swapped in via config.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter, defaultdict
from typing import Protocol

import numpy as np

from .corpus import Chunk

_TOKEN = re.compile(r"[a-z0-9]+(?:[-_./][a-z0-9]+)*")  # keeps error codes and SKUs like "err-1042", "x1/b2"


# Filler words only. Without this, a query like "recipe for bread with olives" gets a
# "lexical match" on "for" and "with", which defeats the sparse-side abstain gate.
STOPWORDS = frozenset(
    "a an and are as at be by for from has have how in is it its of on or that the this to "
    "was what when where which who why will with you your i my we our can do does not".split()
)


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def stem(t: str) -> str:
    """Very light suffix stripping so product/products, update/updating, drop/dropping match.

    Tokens containing digits or punctuation (error codes, SKUs, wi-fi) are left untouched.
    """
    if len(t) <= 4 or not t.isalpha():
        return t
    if t.endswith("ies"):
        t = t[:-3] + "y"
    elif t.endswith("ing"):
        t = t[:-3]
    elif t.endswith("ed"):
        t = t[:-2]
    elif t.endswith("s") and not t.endswith("ss"):
        t = t[:-1]
    if len(t) > 3 and t[-1] == t[-2] and t[-1] not in "ls":
        t = t[:-1]           # dropp -> drop
    if len(t) > 3 and t.endswith("e"):
        t = t[:-1]           # update/updated/updating -> updat
    return t


def content_tokens(text: str) -> list[str]:
    return [stem(t) for t in tokenize(text) if t not in STOPWORDS]


class Embedder(Protocol):
    dim: int

    def embed(self, texts: list[str]) -> np.ndarray:  # shape (n, dim), L2-normalised rows
        ...


class HashingEmbedder:
    """Deterministic, dependency-free embedder: hashed character 3-grams + word tokens.

    A stand-in for a real embedding model so the pipeline runs offline and tests are
    reproducible. Not a quality baseline for the case study; replace before evaluation.
    """

    def __init__(self, dim: int = 512):
        self.dim = dim

    def _bucket(self, feature: str) -> int:
        return int.from_bytes(hashlib.md5(feature.encode()).digest()[:4], "little") % self.dim

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            toks = tokenize(text)
            feats = [f"w:{t}" for t in toks]
            for t in toks:
                padded = f"#{t}#"
                feats += [f"c:{padded[i:i + 3]}" for i in range(max(1, len(padded) - 2))]
            for f in feats:
                out[row, self._bucket(f)] += 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.maximum(norms, 1e-12)


class SentenceTransformerEmbedder:
    """Optional real embedder. Requires `sentence-transformers` (see requirements.txt)."""

    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer  # imported lazily

        try:                                             # offline first: the model is cached locally, no network or tokens needed
            self._model = SentenceTransformer(model_name, local_files_only=True)
        except Exception:
            self._model = SentenceTransformer(model_name)
        self.dim = self._model.get_sentence_embedding_dimension()

    def embed(self, texts: list[str]) -> np.ndarray:
        vecs = self._model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
        return np.asarray(vecs, dtype=np.float32)


class BM25Index:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.chunks = chunks
        self.doc_len = [len(content_tokens(c.text)) for c in chunks]
        self.avgdl = (sum(self.doc_len) / len(chunks)) if chunks else 0.0
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.chunk_terms: list[set[str]] = [set(content_tokens(c.text)) for c in chunks]
        for i, c in enumerate(chunks):
            for term, tf in Counter(content_tokens(c.text)).items():
                self.postings[term].append((i, tf))
        n = len(chunks)
        self.idf = {t: math.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5)) for t, p in self.postings.items()}

    def coverage(self, query: str, idx: int) -> float:
        """Fraction of the query's distinct content terms that appear in chunk `idx`."""
        terms = set(content_tokens(query))
        if not terms:
            return 0.0
        return len(terms & self.chunk_terms[idx]) / len(terms)

    def search(self, query: str, allowed: set[int] | None = None) -> list[tuple[int, float]]:
        scores: dict[int, float] = defaultdict(float)
        for term in set(content_tokens(query)):
            if term not in self.postings:
                continue
            for i, tf in self.postings[term]:
                if allowed is not None and i not in allowed:
                    continue
                norm = tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * self.doc_len[i] / self.avgdl))
                scores[i] += self.idf[term] * norm
        return sorted(scores.items(), key=lambda x: -x[1])


class DenseIndex:
    def __init__(self, chunks: list[Chunk], embedder: Embedder):
        self.embedder = embedder
        self.matrix = embedder.embed([c.text for c in chunks]) if chunks else np.zeros((0, embedder.dim), np.float32)

    def search(self, query: str, allowed: set[int] | None = None) -> list[tuple[int, float]]:
        if self.matrix.shape[0] == 0:
            return []
        q = self.embedder.embed([query])[0]
        sims = self.matrix @ q
        idx = range(len(sims)) if allowed is None else sorted(allowed)
        ranked = sorted(((i, float(sims[i])) for i in idx), key=lambda x: -x[1])
        return ranked
