"""Prompt construction for grounded answer generation."""

from __future__ import annotations

from src.retrieve import RetrievalResult

STRICT_SYSTEM_PROMPT = (
    "You are a grounded question-answering assistant. "
    "Answer only from the retrieved context. "
    "If the context is insufficient, say that the answer is not available in the context."
)

DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful question-answering assistant. "
    "Use the retrieved context first and be explicit when the context is incomplete."
)


def build_prompt(
    question: str,
    results: list[RetrievalResult],
    strict: bool = True,
) -> str:
    """Build a readable prompt from retrieval results."""
    system_prompt = STRICT_SYSTEM_PROMPT if strict else DEFAULT_SYSTEM_PROMPT
    context_sections = []
    for index, result in enumerate(results, start=1):
        context_sections.append(
            "\n".join(
                [
                    f"[Chunk {index}]",
                    f"chunk_id: {result.chunk_id}",
                    f"source: {result.metadata.get('source')}",
                    f"score: {result.score:.4f}",
                    result.text,
                ]
            )
        )
    context_text = "\n\n".join(context_sections) if context_sections else "[No retrieved context]"
    return (
        f"System instructions:\n{system_prompt}\n\n"
        f"Retrieved context:\n{context_text}\n\n"
        f"User question:\n{question}\n"
    )
