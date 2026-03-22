"""Evaluation helpers for retrieval comparisons."""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict
from pathlib import Path

from src.chunker import chunk_documents
from src.embed_store import build_store_records, create_embedding_backend, save_store
from src.load_docs import load_documents
from src.retrieve import retrieve_keyword, retrieve_vector

LOGGER = logging.getLogger(__name__)


def evaluate_queries(
    queries_path: str,
    docs_dir: str = "data/docs",
    output_path: str = "data/processed/evaluation.json",
    chunk_size: int = 120,
    chunk_overlap: int = 20,
    top_k: int = 3,
    embedding_backend_name: str = "hashing",
) -> Path:
    """Evaluate vector and keyword retrieval for a query set."""
    documents = load_documents(docs_dir)
    chunks = chunk_documents(documents, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    embedding_backend = create_embedding_backend(embedding_backend_name)
    records = build_store_records(chunks, embedding_backend)
    save_store(records, backend_name=embedding_backend.name)

    queries = json.loads(Path(queries_path).read_text(encoding="utf-8"))
    output_records = []
    for item in queries:
        query = item["question"]
        vector_results = retrieve_vector(query, records, embedding_backend, top_k=top_k)
        keyword_results = retrieve_keyword(query, records, top_k=top_k)
        output_records.append(
            {
                "question": query,
                "expected_doc_id": item.get("expected_doc_id"),
                "vector_results": [asdict(result) for result in vector_results],
                "keyword_results": [asdict(result) for result in keyword_results],
            }
        )

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(output_records, indent=2), encoding="utf-8")
    LOGGER.info("Wrote evaluation results to %s", destination)
    return destination


def build_parser() -> argparse.ArgumentParser:
    """Create CLI parser."""
    parser = argparse.ArgumentParser(description="Evaluate retrieval baselines.")
    parser.add_argument("queries_path", help="JSON file with questions to evaluate")
    parser.add_argument("--docs-dir", default="data/docs")
    parser.add_argument("--output-path", default="data/processed/evaluation.json")
    parser.add_argument("--chunk-size", type=int, default=120)
    parser.add_argument("--chunk-overlap", type=int, default=20)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--embedding-backend", default="hashing", choices=["hashing", "openai"])
    return parser


def main() -> None:
    """CLI entry point."""
    parser = build_parser()
    args = parser.parse_args()
    evaluate_queries(
        queries_path=args.queries_path,
        docs_dir=args.docs_dir,
        output_path=args.output_path,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        top_k=args.top_k,
        embedding_backend_name=args.embedding_backend,
    )


if __name__ == "__main__":
    main()
