"""Document loading utilities for local RAG experiments."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

SUPPORTED_EXTENSIONS = {".txt", ".md"}


@dataclass(frozen=True)
class LoadedDocument:
    """A loaded source document."""

    doc_id: str
    source: str
    text: str


def iter_document_paths(docs_dir: str | Path) -> Iterable[Path]:
    """Yield supported document paths from a directory."""
    base_path = Path(docs_dir)
    if not base_path.exists():
        raise FileNotFoundError(f"Document directory does not exist: {base_path}")
    if not base_path.is_dir():
        raise NotADirectoryError(f"Document path is not a directory: {base_path}")

    for path in sorted(base_path.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            yield path


def load_documents(docs_dir: str | Path) -> list[LoadedDocument]:
    """Load text documents from disk."""
    documents: list[LoadedDocument] = []
    for path in iter_document_paths(docs_dir):
        text = path.read_text(encoding="utf-8").strip()
        if not text:
            continue
        documents.append(
            LoadedDocument(
                doc_id=path.stem,
                source=str(path),
                text=text,
            )
        )
    return documents
