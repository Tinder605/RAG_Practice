# rag-minimum-lab

This repository is a minimum retrieval-augmented generation experiment for learning the end-to-end RAG flow.


## Purpose

The goal of this project is to understand the following:

- How data is handled in AI systems
- How Retrieval-Augmented Generation (RAG) works
- How embeddings enable semantic search
- The relationship between vector search and document storage
- Why document-oriented data models fit AI workloads better than relational models

This experiment implements the following minimal pipeline:

1. Load documents from local files
2. Split documents into chunks
3. Convert each chunk into an embedding
4. Store embeddings in a vector store
5. Convert the user query into an embedding
6. Retrieve similar chunks using vector search
7. Pass retrieved chunks to a language model (or local generator)
8. Generate an answer based on retrieved context

---
## What is a Document Model

A document model stores data as structured objects similar to JSON.

```
{
	id: “doc1_chunk3”,
	text: “CockroachDB is distributed SQL”,
	embedding: […],
	metadata: {
		source: “cockroach.md”,
		section: “overview”,
		tags: [“db”]
	}
}
```

Characteristics:

- Flexible schema
- Nested structure
- Optional fields
- Suitable for semi-structured data

AI systems typically handle data such as:

- text
- metadata
- embedding vectors
- tags
- source references
- scores
- model versions

This structure naturally fits a document-oriented model better than a normalized relational schema.

---

## What is RAG

RAG (Retrieval-Augmented Generation) is an architecture that combines retrieval and generation.

Standard LLM flow:

" Question → LLM → Answer " 

RAG:

" Question → Embedding → Vector Search → Top-K Chunks → LLM → Answer "

Important points:

- The LLM does not rely only on its internal knowledge
- Documents are retrieved first
- Retrieved text is passed as context
- The answer must stay grounded in the retrieved data

## RAG × Document Model

In real RAG systems, the storage unit is usually a chunk, not a row.

Each chunk is stored with text, metadata, and embedding.

Example stored record:

```
{
    id,
    document,
    metadata,
    embedding
}
```

This structure is naturally document-oriented.

Relational storage would require multiple tables:

- chunks
- embeddings
- metadata
- tags

Document storage keeps them together.

This is why document models fit RAG well.

## Experiment Flow

This project implements the following steps:

1. Load `.txt` or `.md` files from `data/docs/`
2. Split each document into chunks
3. Generate embeddings for each chunk
4. Store records in `data/processed/vector_store.json`
5. Embed the query
6. Retrieve top-k similar chunks
7. Build a grounded prompt
8. Generate an answer


<u>flowchart</u>

```mermaid

flowchart TB
    p0[start]
    p1[load_document]
    p2[create chunks from document]
    p3[create embedding <br/>（hashing/OpenAI）]
    p4[build store records]
    p5[save store]
    p6[retrieve topN vector]
    p7[build prompt]
    if1{use LLM?}
    p8[generate OpenAI answer]
    p9[generate Grounded answer]
    p10[return answer]
    pe[end]

    p0 --> p1
    p1 --> p2
    p2 --> p3
    p3 --> p4
    p4 --> p5
    p5 --> p6
    p6 --> p7
    p7 --> if1
    if1 -- True --> p8
    if1 -- False --> p9
    p8 --> p10
    p9 --> p10
    p10 --> pe
```

## Architecture

- `src/load_docs.py`: load local `.txt` and `.md` documents
- `src/chunker.py`: split documents into chunk-level records
- `src/embed_store.py`: create embeddings and persist an inspectable JSON vector store
- `src/retrieve.py`: vector retrieval and keyword baseline retrieval
- `src/prompt_builder.py`: assemble readable grounded prompts
- `src/ask.py`: run the end-to-end RAG demo
- `src/evaluate.py`: compare retrieval methods for a query set
- `tests/`: unit tests for the core flow

## Setup

Create and activate a virtual environment, then install the project.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Optional OpenAI support:

```bash
pip install -e ".[openai]"
cp .env.example .env
```

Set `OPENAI_API_KEY` in your shell or `.env` loader of choice if you want to use OpenAI embeddings or answer generation.

## Default local mode

The default backend is a deterministic hashing embedding backend implemented with the standard library.

This mode is useful for:

- learning the RAG flow without external APIs
- keeping tests reproducible
- inspecting stored embeddings and retrieval output locally

## Ingest and Ask

Place `.txt` or `.md` files in `data/docs/`, then ask a question:

```bash
python3 -m src.ask "What is passed to the language model in a RAG pipeline?" --verbose
```

Example output fields:

- `answer`
- `prompt`
- `retrieved_chunks`
- `vector_store_path`
- `embedding_backend`

Useful options:

- `--chunk-size 120`
- `--chunk-overlap 20`
- `--top-k 3`
- `--embedding-backend hashing`
- `--embedding-backend openai`
- `--use-openai-answer`

## Retrieval Evaluation

Run a simple comparison between vector retrieval and a keyword baseline:

```bash
python3 -m src.evaluate data/eval_queries.json
```

The script writes results to `data/processed/evaluation.json`.

Each result includes:

- the question
- vector retrieval results
- keyword retrieval results
- scores, chunk ids, and source metadata

## Logging and Inspectability

Verbose mode logs:

- number of loaded documents
- number of generated chunks
- embedding progress
- retrieval query
- retrieved chunk ids
- source files
- similarity scores

Stored chunk records keep:

- `chunk_id`
- `doc_id`
- `source`
- `chunk_index`
- `document`
- `embedding`

## Running Tests

```bash
pytest
```

## Experiment Ideas

- compare smaller and larger chunk sizes
- compare vector retrieval and keyword retrieval on the same queries
- inspect retrieved chunks before looking at the final answer
- switch from the local hashing backend to OpenAI embeddings
- replace the JSON vector store with Chroma later while keeping the chunk schema simple

----
### Appendix

#### How embeddings are abstracted
- Hashing (without OpenAI)
    1.	Split each chunk into tokens (words)
    2.	Hash each token to a fixed index
    3.	Count the occurrences of each token
    4.	Normalize the vector
- OpenAI
    1.	Split text into tokens internally
    2.	Convert tokens into a high-dimensional embedding vector
    3.	Use a pre-trained model to map semantic meaning
    4.	Normalize the vector for similarity search


#### How answers are generated
- Grounded (without OpenAI)
    1.	Split both the query and chunks into words
    2.	Find sentences that share words with the query
    3.	Select the most relevant sentences
    4.	Generate an answer from the selected sentences
- OpenAI
    1.	Retrieve top-k relevant chunks using vector similarity
    2.	Provide the chunks as context in the prompt
    3.	Send the prompt to the LLM
    4.	Generate an answer based on the given context