from pathlib import Path

from src.ask import answer_question


def test_answer_question_runs_end_to_end(tmp_path: Path) -> None:
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "solar.txt").write_text(
        "Solar panels convert sunlight into electricity using photovoltaic cells.",
        encoding="utf-8",
    )

    result = answer_question(
        question="What converts sunlight into electricity?",
        docs_dir=str(docs_dir),
        store_path=str(tmp_path / "vector_store.json"),
        chunk_size=20,
        chunk_overlap=5,
        top_k=1,
    )

    assert "photovoltaic" in result.answer.lower()
    assert result.retrieved_chunks[0]["metadata"]["doc_id"] == "solar"
