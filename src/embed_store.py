"""Embedding backends and a simple inspectable vector store."""

from __future__ import annotations

import json
import hashlib
import logging
import math
import os
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from src.chunker import ChunkRecord

LOGGER = logging.getLogger(__name__)
DEFAULT_VECTOR_STORE_PATH = Path("data/processed/vector_store.json")
TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_]+")


class EmbeddingBackend(Protocol):
    """Embedding backend contract."""

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed multiple texts."""

    def embed_query(self, text: str) -> list[float]:
        """Embed one query."""

    @property
    def name(self) -> str:
        """Return backend name."""


def _normalize(vector: list[float]) -> list[float]:
    magnitude = math.sqrt(sum(value * value for value in vector))
    if magnitude == 0:
        return vector
    return [value / magnitude for value in vector]


@dataclass
class HashingEmbeddingBackend:
    """Deterministic local embedding backend for learning and tests."""

    dimensions: int = 128

    @property
    def name(self) -> str:
        return f"hashing-{self.dimensions}"

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        counts = Counter(token.lower() for token in TOKEN_PATTERN.findall(text))
        for token, count in counts.items():
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:8], byteorder="big") % self.dimensions
            vector[index] += float(count)
        return _normalize(vector)

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


@dataclass
class OpenAIEmbeddingBackend:
    """Optional OpenAI embedding backend."""

    model: str = "text-embedding-3-small"

    def __post_init__(self) -> None:
        try:
            from openai import OpenAI
        except ImportError as exc:  # pragma: no cover - exercised only with optional dep
            raise RuntimeError(
                "OpenAI embedding backend requires the 'openai' package."
            ) from exc
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY is required for the OpenAI backend.")
        self._client = OpenAI(api_key=api_key)

    @property
    def name(self) -> str:
        return f"openai:{self.model}"

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        response = self._client.embeddings.create(model=self.model, input=texts)
        return [item.embedding for item in response.data]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_texts([text])[0]


def create_embedding_backend(name: str = "hashing", dimensions: int = 128) -> EmbeddingBackend:
    """Create a supported embedding backend."""
    normalized_name = name.lower()
    if normalized_name == "hashing":
        return HashingEmbeddingBackend(dimensions=dimensions)
    if normalized_name == "openai":
        return OpenAIEmbeddingBackend()
    raise ValueError(f"Unsupported embedding backend: {name}")


@dataclass(frozen=True)
class StoredChunk:
    """Chunk plus embedding persisted in the vector store."""

    id: str
    document: str
    metadata: dict[str, str | int]
    embedding: list[float]


def build_store_records(
    chunks: list[ChunkRecord],
    embedding_backend: EmbeddingBackend,
) -> list[StoredChunk]:
    """Embed chunk records into stored chunk objects."""
    LOGGER.info("Embedding %s chunks with backend=%s", len(chunks), embedding_backend.name)
    embeddings = embedding_backend.embed_texts([chunk.text for chunk in chunks])
    return [
        StoredChunk(
            id=chunk.chunk_id,
            document=chunk.text,
            metadata=chunk.metadata,
            embedding=embedding,
        )
        for chunk, embedding in zip(chunks, embeddings, strict=True)
    ]


def save_store(
    records: list[StoredChunk],
    path: str | Path = DEFAULT_VECTOR_STORE_PATH,
    backend_name: str = "unknown",
) -> Path:
    """Persist vector store records as JSON."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "backend": backend_name,
        "records": [
            {
                "id": record.id,
                "document": record.document,
                "metadata": record.metadata,
                "embedding": record.embedding,
            }
            for record in records
        ],
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return output_path


def load_store(path: str | Path = DEFAULT_VECTOR_STORE_PATH) -> tuple[str, list[StoredChunk]]:
    """Load vector store records from disk."""
    input_path = Path(path)
    if not input_path.exists():
        raise FileNotFoundError(f"Vector store does not exist: {input_path}")
    payload = json.loads(input_path.read_text(encoding="utf-8"))
    records = [
        StoredChunk(
            id=item["id"],
            document=item["document"],
            metadata=item["metadata"],
            embedding=item["embedding"],
        )
        for item in payload.get("records", [])
    ]
    return payload.get("backend", "unknown"), records
