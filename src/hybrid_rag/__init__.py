"""Hybrid (BM25 + dense) retrieval for the customer-facing knowledge assistant."""

from .corpus import Chunk, Document, chunk_document, parse_version
from .index import HashingEmbedder, SentenceTransformerEmbedder
from .retriever import Hit, HybridRetriever, RetrievalResult, RetrieverConfig

__all__ = [
    "Chunk", "Document", "chunk_document", "parse_version",
    "HashingEmbedder", "SentenceTransformerEmbedder",
    "Hit", "HybridRetriever", "RetrievalResult", "RetrieverConfig",
]
