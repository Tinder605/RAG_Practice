from pathlib import Path

from src.load_docs import load_documents


def test_load_documents_skips_empty_and_unsupported_files(tmp_path: Path) -> None:
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "a.txt").write_text("alpha", encoding="utf-8")
    (docs_dir / "b.md").write_text("beta", encoding="utf-8")
    (docs_dir / "empty.txt").write_text("   ", encoding="utf-8")
    (docs_dir / "ignore.json").write_text("{}", encoding="utf-8")

    documents = load_documents(docs_dir)

    assert [doc.doc_id for doc in documents] == ["a", "b"]
    assert [doc.text for doc in documents] == ["alpha", "beta"]
