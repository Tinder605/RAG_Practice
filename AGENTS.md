# AGENTS.md

## Project overview
This repository is a minimum RAG experiment project for learning how retrieval works.

The goal is to validate the following flow end-to-end:

1. Load local documents
2. Split documents into chunks
3. Generate embeddings for each chunk
4. Store chunk text, metadata, and embeddings in a vector store
5. Embed the user query
6. Retrieve top-k similar chunks
7. Pass retrieved chunks to an LLM
8. Generate an answer grounded in the retrieved context
9. Compare vector retrieval with simpler baselines such as keyword/LIKE search when requested

This project is for learning and verification, not for production optimization.

---

## Primary goals
When working in this repository, prioritize the following:

1. Clarity over cleverness
2. Small, testable modules
3. Easy-to-read code for learning purposes
4. Reproducible experiments
5. Explicit logging of retrieval behavior
6. Minimal dependencies unless clearly justified

---

## Expected architecture
Prefer the following project structure unless the user explicitly asks to change it:

- `data/docs/` : input documents
- `data/processed/` : optional processed outputs
- `src/load_docs.py` : document loading
- `src/chunker.py` : chunk splitting
- `src/embed_store.py` : embedding generation and vector store persistence
- `src/retrieve.py` : retrieval logic
- `src/prompt_builder.py` : LLM prompt construction
- `src/ask.py` : end-to-end QA entry point
- `src/evaluate.py` : evaluation and comparison scripts
- `tests/` : unit tests
- `README.md` : setup and usage instructions

Keep responsibilities separated by file.

---

## Domain rules for this repo
Important conceptual rules:

- Chroma stores chunk-level records, not whole-document records by default.
- A document is split into chunks before embedding.
- Query text is embedded at retrieval time, but is not normally persisted unless explicitly requested.
- Retrieved chunks are passed to the LLM as context.
- The LLM should answer using retrieved context, not unsupported guesses.
- Embeddings are used for similarity search, not as human-readable knowledge.
- Original text must remain accessible alongside embedding-based retrieval.
- Metadata should be preserved for each chunk, such as:
  - `chunk_id`
  - `doc_id`
  - `source`
  - `chunk_index`
  - optional section/category fields

---

## Implementation preferences
Follow these preferences unless the user asks otherwise:

### General
- Use Python
- Prefer simple functions over unnecessary abstraction
- Add type hints to public functions
- Keep functions focused and short
- Add docstrings for public modules and functions
- Use clear variable names
- Avoid magic numbers; define constants where useful

### Data handling
- Prefer plain Python dictionaries or dataclasses for internal data structures
- Keep chunk records explicit and inspectable
- Make intermediate outputs debuggable

### Logging
- Log enough to inspect:
  - number of loaded documents
  - number of generated chunks
  - embedding progress
  - retrieval query
  - retrieved chunk ids/sources
  - similarity scores if available

### Error handling
- Fail with readable error messages
- Validate required environment variables early
- Handle missing files and empty document directories gracefully

---

## Retrieval and evaluation expectations
If implementing retrieval or evaluation:

- Make `top_k` configurable
- Make chunk size and overlap configurable
- Expose retrieved chunk text and metadata for inspection
- Support simple experiments comparing:
  - vector retrieval
  - keyword/substring search if requested
- Keep evaluation outputs easy to read, such as JSON, JSONL, or CSV

When reporting results, make it easy to answer:
- Which chunks were retrieved?
- From which source files?
- With what score?
- Was the answer grounded in the retrieved context?

---

## Chroma guidance
If Chroma is used:

- Treat Chroma as the vector store for chunk-level retrieval
- Store:
  - ids
  - documents
  - metadatas
  - embeddings
- Keep the stored schema simple and inspectable
- Do not hide retrieval details behind unnecessary wrappers
- Make it easy to swap Chroma for another backend later if needed

---

## LLM prompt rules
When building prompts for answer generation:

- Clearly separate:
  - system instructions
  - retrieved context
  - user question
- Prefer grounded answering behavior
- Instruct the model not to invent facts outside the retrieved context when strict mode is enabled
- Keep prompts readable for humans because this is a learning project

---

## Testing expectations
When adding or modifying code:

- Add or update tests when practical
- Prefer small unit tests for:
  - document loading
  - chunk generation
  - metadata creation
  - retrieval result formatting
- Avoid tests that depend on real external API calls unless explicitly requested
- Mock external services where reasonable

---

## README expectations
Update `README.md` when changing setup or behavior.

README should ideally include:
- project purpose
- architecture overview
- setup steps
- environment variables
- how to ingest documents
- how to run retrieval
- how to run the end-to-end RAG demo
- how to run tests
- optional experiment ideas

---

## Environment and secrets
- Never hardcode API keys
- Use environment variables
- Provide `.env.example` when useful
- Do not print secrets in logs

---

## Performance and scope control
This is a minimum experiment project.

Therefore:
- prefer correctness and explainability over optimization
- do not introduce complex orchestration unless requested
- do not add frameworks that obscure the core RAG flow
- do not over-engineer abstraction layers

---

## Safe modification policy
Before making major structural changes:

1. inspect the current repository layout
2. preserve existing useful files where possible
3. avoid renaming files unless necessary
4. keep changes incremental and reviewable

---

## Definition of done
A task is complete only if the following are satisfied where applicable:

- code is readable
- code matches the repository’s learning-focused purpose
- retrieval flow is inspectable
- key assumptions are documented
- relevant tests pass or limitations are clearly stated
- README is updated if behavior changed

---

## Preferred workflow for Codex
When implementing features in this repo:

1. understand the requested experiment goal
2. inspect existing files before editing
3. propose or follow the simplest architecture that fits
4. implement in small steps
5. keep retrieval behavior observable
6. update tests/docs as needed

If requirements are ambiguous, prefer the smallest implementation that preserves the core RAG learning objective.

---

## Anti-patterns to avoid
Avoid the following unless explicitly requested:

- overusing classes for simple pipelines
- hiding retrieval details
- mixing ingestion, retrieval, and answer generation in one large file
- introducing heavy frameworks too early
- making the project production-oriented before the minimum experiment works
- silently changing the meaning of chunking, top-k, or retrieval flow