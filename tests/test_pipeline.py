"""Tests for modular-rag-pipeline (offline stub embeddings)."""

from __future__ import annotations

from modular_rag import RAGPipeline, Document


def test_ingest_and_retrieve():
    pipeline = RAGPipeline(top_k=3)
    doc = pipeline.ingest(
        "The capital of France is Paris. The Eiffel Tower is in Paris.",
        source="france.txt",
    )
    assert isinstance(doc, Document)
    assert doc.id

    results = pipeline.retrieve("capital of France", top_k=3)
    assert len(results) > 0
    assert any("Paris" in r.chunk.text for r in results)


def test_answer_returns_sources():
    pipeline = RAGPipeline(top_k=5)
    pipeline.ingest("Python is a programming language created by Guido van Rossum.", source="python.txt")
    pipeline.ingest("The moon orbits the Earth every 27.3 days.", source="moon.txt")

    out = pipeline.answer("Python programming language Guido van Rossum")
    assert "answer" in out
    assert "sources" in out
    assert "context" in out
    assert len(out["sources"]) >= 1
    assert "python.txt" in out["sources"]


def test_empty_store_returns_no_results():
    pipeline = RAGPipeline()
    results = pipeline.retrieve("anything")
    assert results == []
