"""End-to-end local RAG command."""

from __future__ import annotations

import argparse
import json
import logging
import os
from dataclasses import asdict, dataclass
from typing import Any

from src.chunker import chunk_documents
from src.embed_store import (
    build_store_records,
    create_embedding_backend,
    save_store,
)
from src.load_docs import load_documents
from src.prompt_builder import build_prompt
from src.retrieve import RetrievalResult, retrieve_vector

LOGGER = logging.getLogger(__name__)


def configure_logging(verbose: bool = False) -> None:
    """Configure basic logging."""
    logging.basicConfig(
        level=logging.INFO if verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )


def grounded_answer_from_results(question: str, results: list[RetrievalResult]) -> str:
    """Create a simple grounded answer without calling an external LLM."""
    if not results:
        return "I could not find relevant context for that question."

    question_terms = {term.lower() for term in question.split() if term.strip()}
    selected_sentences: list[str] = []
    for result in results:
        for sentence in result.text.split(". "):
            sentence_terms = set(sentence.lower().split())
            if question_terms & sentence_terms:
                selected_sentences.append(sentence.strip())
        if selected_sentences:
            break

    if not selected_sentences:
        selected_sentences = [results[0].text.strip()]

    sources = ", ".join(str(result.metadata.get("source")) for result in results)
    return f"{'. '.join(selected_sentences[:2]).strip()}.\n\nSources: {sources}"


def maybe_generate_openai_answer(prompt: str, model: str) -> str:
    """Generate an answer with OpenAI if configured."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is required for OpenAI answer generation.")
    try:
        from openai import OpenAI
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError("OpenAI answer generation requires the 'openai' package.") from exc

    client = OpenAI(api_key=api_key)
    response = client.responses.create(
        model=model,
        input=prompt,
    )
    return response.output_text


@dataclass(frozen=True)
class AskResult:
    """Structured result from the ask pipeline."""

    question: str
    answer: str
    prompt: str
    retrieved_chunks: list[dict[str, Any]]
    vector_store_path: str
    embedding_backend: str


def answer_question(
    question: str,
    docs_dir: str = "data/docs",
    store_path: str = "data/processed/vector_store.json",
    chunk_size: int = 120,
    chunk_overlap: int = 20,
    top_k: int = 3,
    embedding_backend_name: str = "hashing",
    use_openai_answer: bool = False,
    answer_model: str = "gpt-4.1-mini",
) -> AskResult:
    """Run the full minimum RAG flow."""
    documents = load_documents(docs_dir)
    if not documents:
        raise ValueError(f"No supported documents found in {docs_dir}")
    LOGGER.info("Loaded %s documents", len(documents))

    chunks = chunk_documents(
        documents=documents,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    LOGGER.info("Generated %s chunks", len(chunks))

    embedding_backend = create_embedding_backend(embedding_backend_name)
    records = build_store_records(chunks, embedding_backend)
    persisted_path = save_store(records, path=store_path, backend_name=embedding_backend.name)

    results = retrieve_vector(
        query=question,
        records=records,
        embedding_backend=embedding_backend,
        top_k=top_k,
    )
    prompt = build_prompt(question=question, results=results, strict=True)
    answer = (
        maybe_generate_openai_answer(prompt, answer_model)
        if use_openai_answer
        else grounded_answer_from_results(question, results)
    )
    return AskResult(
        question=question,
        answer=answer,
        prompt=prompt,
        retrieved_chunks=[asdict(result) for result in results],
        vector_store_path=str(persisted_path),
        embedding_backend=embedding_backend.name,
    )


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser."""
    parser = argparse.ArgumentParser(description="Ask a question over local documents.")
    parser.add_argument("question", help="Question to ask")
    parser.add_argument("--docs-dir", default="data/docs")
    parser.add_argument("--store-path", default="data/processed/vector_store.json")
    parser.add_argument("--chunk-size", type=int, default=120)
    parser.add_argument("--chunk-overlap", type=int, default=20)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--embedding-backend", default="hashing", choices=["hashing", "openai"])
    parser.add_argument("--use-openai-answer", action="store_true")
    parser.add_argument("--answer-model", default="gpt-4.1-mini")
    parser.add_argument("--verbose", action="store_true")
    return parser


def main() -> None:
    """CLI entry point."""
    parser = build_parser()
    args = parser.parse_args()
    configure_logging(args.verbose)
    result = answer_question(
        question=args.question,
        docs_dir=args.docs_dir,
        store_path=args.store_path,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        top_k=args.top_k,
        embedding_backend_name=args.embedding_backend,
        use_openai_answer=args.use_openai_answer,
        answer_model=args.answer_model,
    )
    print(json.dumps(asdict(result), indent=2))


if __name__ == "__main__":
    main()
