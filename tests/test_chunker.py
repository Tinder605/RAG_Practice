from src.chunker import chunk_document
from src.load_docs import LoadedDocument


def test_chunk_document_preserves_metadata() -> None:
    document = LoadedDocument(
        doc_id="doc-1",
        source="data/docs/doc-1.txt",
        text="one two three four five six seven eight nine ten",
    )

    chunks = chunk_document(document, chunk_size=4, chunk_overlap=1)

    assert [chunk.chunk_id for chunk in chunks] == [
        "doc-1-chunk-0000",
        "doc-1-chunk-0001",
        "doc-1-chunk-0002",
    ]
    assert chunks[0].metadata["doc_id"] == "doc-1"
    assert chunks[1].metadata["chunk_index"] == 1
