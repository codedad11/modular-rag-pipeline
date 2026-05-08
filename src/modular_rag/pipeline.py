"""Core RAG pipeline: ingest -> chunk -> embed -> store -> retrieve -> answer."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Iterable, List, Optional

from pydantic import BaseModel


class Document(BaseModel):
    id: str
    text: str
    source: str = "unknown"
    metadata: dict = field(default_factory=dict)


class Chunk(BaseModel):
    id: str
    document_id: str
    text: str
    index: int


class RetrievalResult(BaseModel):
    chunk: Chunk
    score: float


class EmbeddingModel:
    """Deterministic stub embedding: shared-vocab bag-of-words for offline testing.

    Builds a vocabulary across all embedded texts so the same word maps to the
    same dimension, making keyword queries retrieve matching documents.
    """

    def __init__(self, dim: int = 64):
        self.dim = dim
        self._vocab: dict[str, int] = {}

    def _tokenize(self, text: str) -> List[str]:
        return re.findall(r"\w+", text.lower())

    def embed(self, text: str) -> List[float]:
        tokens = self._tokenize(text)
        # Grow shared vocab
        for tok in tokens:
            if tok not in self._vocab:
                self._vocab[tok] = len(self._vocab) % self.dim
        vector = [0.0] * self.dim
        for tok in tokens:
            vector[self._vocab[tok]] += 1.0
        # L2 normalize
        norm = sum(v * v for v in vector) ** 0.5
        if norm == 0:
            return vector
        return [v / norm for v in vector]


class VectorStore:
    """In-memory cosine-similarity vector store."""

    def __init__(self, dim: int):
        self.dim = dim
        self._vectors: List[tuple[str, List[float]]] = []
        self._chunks: dict[str, Chunk] = {}

    def add(self, chunk_id: str, vector: List[float], chunk: Chunk) -> None:
        self._vectors.append((chunk_id, vector))
        self._chunks[chunk_id] = chunk

    def search(self, query_vector: List[float], top_k: int = 5) -> List[RetrievalResult]:
        if not self._vectors:
            return []
        scored: List[tuple[str, float]] = []
        for chunk_id, vector in self._vectors:
            scored.append((chunk_id, _cosine(query_vector, vector)))
        scored.sort(key=lambda x: x[1], reverse=True)
        results: List[RetrievalResult] = []
        for chunk_id, score in scored[:top_k]:
            results.append(RetrievalResult(chunk=self._chunks[chunk_id], score=score))
        return results


def _cosine(a: List[float], b: List[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(y * y for y in b) ** 0.5
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def chunk_text(text: str, doc_id: str, chunk_size: int = 200, overlap: int = 40) -> List[Chunk]:
    """Split text into overlapping chunks."""
    words = text.split()
    chunks: List[Chunk] = []
    i = 0
    idx = 0
    while i < len(words):
        window = words[i : i + chunk_size]
        chunk_text_str = " ".join(window)
        chunks.append(
            Chunk(
                id=f"{doc_id}-{idx}",
                document_id=doc_id,
                text=chunk_text_str,
                index=idx,
            )
        )
        idx += 1
        i += max(chunk_size - overlap, 1)
    return chunks


class RAGPipeline:
    """End-to-end RAG with pluggable embedding, store, reranker, and LLM."""

    def __init__(
        self,
        embedding: Optional[EmbeddingModel] = None,
        store: Optional[VectorStore] = None,
        top_k: int = 5,
    ):
        self.embedding = embedding or EmbeddingModel()
        self.store = store or VectorStore(dim=self.embedding.dim)
        self.top_k = top_k
        self.documents: dict[str, Document] = {}

    def ingest(self, text: str, source: str = "unknown") -> Document:
        doc_id = hashlib.sha256((source + text).encode("utf-8")).hexdigest()[:16]
        doc = Document(id=doc_id, text=text, source=source)
        self.documents[doc_id] = doc
        chunks = chunk_text(text, doc_id)
        for chunk in chunks:
            vector = self.embedding.embed(chunk.text)
            self.store.add(chunk.id, vector, chunk)
        return doc

    def retrieve(self, query: str, top_k: Optional[int] = None) -> List[RetrievalResult]:
        k = top_k or self.top_k
        query_vector = self.embedding.embed(query)
        return self.store.search(query_vector, top_k=k)

    def answer(self, query: str) -> dict:
        """Retrieve top chunks and synthesize a grounded answer (offline stub)."""
        results = self.retrieve(query)
        context = "\n".join(f"[{r.chunk.index}] {r.chunk.text}" for r in results)
        sources = sorted({self.documents[r.chunk.document_id].source for r in results})
        return {
            "query": query,
            "answer": f"Based on {len(results)} retrieved chunk(s), the context is:\n{context[:500]}",
            "sources": sources,
            "context": context,
        }
