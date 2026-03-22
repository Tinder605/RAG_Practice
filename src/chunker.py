"""Chunk splitting for RAG experiments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from src.load_docs import LoadedDocument

DEFAULT_CHUNK_SIZE = 120
DEFAULT_CHUNK_OVERLAP = 20


@dataclass(frozen=True)
class ChunkRecord:
    """A chunk ready for embedding and retrieval."""

    chunk_id: str
    doc_id: str
    source: str
    chunk_index: int
    text: str
    metadata: dict[str, str | int]


def _word_windows(words: list[str], chunk_size: int, chunk_overlap: int) -> Iterable[list[str]]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap must be 0 or greater")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    step = chunk_size - chunk_overlap
    for start in range(0, len(words), step):
        window = words[start : start + chunk_size]
        if not window:
            break
        yield window
        if start + chunk_size >= len(words):
            break


def chunk_document(
    document: LoadedDocument,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[ChunkRecord]:
    """Split one document into chunk records."""
    words = document.text.split()
    chunks: list[ChunkRecord] = []
    for chunk_index, window in enumerate(_word_windows(words, chunk_size, chunk_overlap)):
        chunk_text = " ".join(window).strip()
        chunk_id = f"{document.doc_id}-chunk-{chunk_index:04d}"
        metadata = {
            "chunk_id": chunk_id,
            "doc_id": document.doc_id,
            "source": document.source,
            "chunk_index": chunk_index,
        }
        chunks.append(
            ChunkRecord(
                chunk_id=chunk_id,
                doc_id=document.doc_id,
                source=document.source,
                chunk_index=chunk_index,
                text=chunk_text,
                metadata=metadata,
            )
        )
    return chunks


def chunk_documents(
    documents: list[LoadedDocument],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[ChunkRecord]:
    """Split all loaded documents into chunks."""
    chunks: list[ChunkRecord] = []
    for document in documents:
        chunks.extend(
            chunk_document(
                document=document,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
        )
    return chunks
