"""Modular RAG Pipeline.

Offline-first scaffold: document ingestion, chunking, embedding stub,
vector retrieval, optional reranking, and grounded answer generation.
Swap in real embedding/LLM providers as needed.
"""

from .pipeline import RAGPipeline, Document, Chunk, RetrievalResult

__all__ = ["RAGPipeline", "Document", "Chunk", "RetrievalResult"]
__version__ = "0.1.0"
