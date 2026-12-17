"""
Tests for chunking, retrieval, and grounded answers.

Run with either:
    python -m tests.test_rag     (no pytest needed)
    pytest                       (if pytest is installed)
"""

from pathlib import Path

from app.documents import load_document
from app.rag import UNKNOWN_ANSWER, RagEngine, chunk_text

SAMPLE = (
    Path(__file__).resolve().parent.parent / "sample" / "sample_handbook.txt"
)


def make_engine() -> RagEngine:
    engine = RagEngine()
    engine.openai = None  # tests always use the local, no-key path
    engine.add_chunks(load_document(SAMPLE.name, SAMPLE.read_bytes()))
    return engine


def test_chunking_splits_with_overlap() -> None:
    text = " ".join(f"Sentence number {i} about vacation policy." for i in range(80))
    chunks = chunk_text(text, document="doc.txt", chunk_size=300, overlap=60)
    assert len(chunks) > 3, "long text should produce several chunks"
    assert all(len(c.text) <= 300 for c in chunks)
    assert chunks[0].chunk_id == "doc.txt#0"
    # Overlap: the start of chunk 2 repeats text from the end of chunk 1.
    assert chunks[1].text[:40] in chunks[0].text


def test_chunking_empty_text() -> None:
    assert chunk_text("   \n  ", document="empty.txt") == []


def test_retrieval_finds_relevant_chunk() -> None:
    engine = make_engine()
    hits = engine.index.search("How many vacation days do employees get?", top_k=3)
    assert hits, "expected at least one hit"
    top_chunk, top_score = hits[0]
    assert top_score > 0
    assert "vacation" in top_chunk.text.lower()


def test_answer_is_grounded_with_citations() -> None:
    engine = make_engine()
    result = engine.ask("How many vacation days do employees get?")
    assert result["grounded"] is True
    assert "20 days" in result["answer"]
    assert "[1]" in result["answer"], "answer should cite its source"
    assert result["sources"], "sources should be returned"
    assert result["sources"][0]["document"] == SAMPLE.name
    assert result["sources"][0]["score"] > 0


def test_out_of_scope_question_is_refused() -> None:
    engine = make_engine()
    result = engine.ask("What is the capital city of France?")
    assert result["grounded"] is False
    assert result["answer"] == UNKNOWN_ANSWER
    assert result["sources"] == []


def test_remote_work_answer() -> None:
    engine = make_engine()
    result = engine.ask("Which days do employees work from the office?")
    assert result["grounded"] is True
    assert "Tuesdays" in result["answer"] or "Thursdays" in result["answer"]


if __name__ == "__main__":
    tests = [
        test_chunking_splits_with_overlap,
        test_chunking_empty_text,
        test_retrieval_finds_relevant_chunk,
        test_answer_is_grounded_with_citations,
        test_out_of_scope_question_is_refused,
        test_remote_work_answer,
    ]
    for test in tests:
        test()
        print(f"PASS {test.__name__}")
    print(f"\nAll {len(tests)} tests passed.")
