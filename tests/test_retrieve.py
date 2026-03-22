from src.embed_store import HashingEmbeddingBackend, build_store_records
from src.chunker import ChunkRecord
from src.retrieve import retrieve_keyword, retrieve_vector


def test_vector_and_keyword_retrieval_return_relevant_chunk() -> None:
    chunks = [
        ChunkRecord(
            chunk_id="cats-0",
            doc_id="cats",
            source="data/docs/cats.txt",
            chunk_index=0,
            text="Cats enjoy sleeping in sunny windows.",
            metadata={
                "chunk_id": "cats-0",
                "doc_id": "cats",
                "source": "data/docs/cats.txt",
                "chunk_index": 0,
            },
        ),
        ChunkRecord(
            chunk_id="dogs-0",
            doc_id="dogs",
            source="data/docs/dogs.txt",
            chunk_index=0,
            text="Dogs often enjoy long walks and playing fetch.",
            metadata={
                "chunk_id": "dogs-0",
                "doc_id": "dogs",
                "source": "data/docs/dogs.txt",
                "chunk_index": 0,
            },
        ),
    ]
    backend = HashingEmbeddingBackend(dimensions=64)
    records = build_store_records(chunks, backend)

    vector_results = retrieve_vector("Which animal likes fetch?", records, backend, top_k=1)
    keyword_results = retrieve_keyword("fetch", records, top_k=1)

    assert vector_results[0].metadata["doc_id"] == "dogs"
    assert keyword_results[0].metadata["doc_id"] == "dogs"
