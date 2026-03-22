"""Retrieval logic for vector and keyword baselines."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

from src.embed_store import EmbeddingBackend, StoredChunk

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class RetrievalResult:
    """A ranked retrieval result."""

    chunk_id: str
    score: float
    text: str
    metadata: dict[str, str | int]


def cosine_similarity(left: list[float], right: list[float]) -> float:
    """Compute cosine similarity between normalized vectors."""
    if len(left) != len(right):
        raise ValueError("Vectors must have the same length")
    return sum(a * b for a, b in zip(left, right, strict=True))


def retrieve_vector(
    query: str,
    records: list[StoredChunk],
    embedding_backend: EmbeddingBackend,
    top_k: int = 3,
) -> list[RetrievalResult]:
    """Retrieve top-k chunks with vector similarity."""
    if top_k <= 0:
        raise ValueError("top_k must be greater than 0")

    query_embedding = embedding_backend.embed_query(query)
    scored = [
        RetrievalResult(
            chunk_id=record.id,
            score=cosine_similarity(query_embedding, record.embedding),
            text=record.document,
            metadata=record.metadata,
        )
        for record in records
    ]
    ranked = sorted(scored, key=lambda item: item.score, reverse=True)[:top_k]
    LOGGER.info("Vector retrieval query=%r top_k=%s", query, top_k)
    for result in ranked:
        LOGGER.info(
            "Retrieved chunk_id=%s source=%s score=%.4f",
            result.chunk_id,
            result.metadata.get("source"),
            result.score,
        )
    return ranked


def _keyword_score(query: str, text: str) -> float:
    query_terms = [term.lower() for term in query.split() if term.strip()]
    if not query_terms:
        return 0.0
    lowered_text = text.lower()
    matched_terms = sum(1 for term in query_terms if term in lowered_text)
    length_penalty = math.log(max(len(text.split()), 2))
    return matched_terms / length_penalty


def retrieve_keyword(
    query: str,
    records: list[StoredChunk],
    top_k: int = 3,
) -> list[RetrievalResult]:
    """Retrieve top-k chunks with a simple substring baseline."""
    scored = [
        RetrievalResult(
            chunk_id=record.id,
            score=_keyword_score(query, record.document),
            text=record.document,
            metadata=record.metadata,
        )
        for record in records
    ]
    ranked = sorted(scored, key=lambda item: item.score, reverse=True)[:top_k]
    LOGGER.info("Keyword retrieval query=%r top_k=%s", query, top_k)
    for result in ranked:
        LOGGER.info(
            "Retrieved chunk_id=%s source=%s score=%.4f",
            result.chunk_id,
            result.metadata.get("source"),
            result.score,
        )
    return ranked
