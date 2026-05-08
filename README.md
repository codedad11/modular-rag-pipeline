# modular-rag-pipeline

Modular Retrieval-Augmented Generation (RAG) pipeline: ingest → chunk → embed → store → retrieve → answer.

> Pilot project — offline-first stub embeddings. No API key or vector DB required to run the tests.

## How it works

1. `ingest(text, source)` hashes the doc, chunks it into overlapping windows, embeds each chunk, and stores vectors in memory.
2. `retrieve(query)` embeds the query and returns top-k chunks by cosine similarity.
3. `answer(query)` retrieves context and synthesizes a grounded answer with source citations.

## Install

```bash
pip install -e .
```

## Quick start

```python
from modular_rag import RAGPipeline

rag = RAGPipeline(top_k=5)
rag.ingest("The capital of France is Paris.", source="france.txt")
out = rag.answer("What is the capital of France?")
print(out["answer"])
print("Sources:", out["sources"])
```

## Run tests

```bash
pip install pytest
pytest
```

## Roadmap

- Real embedding provider (sentence-transformers, Ollama, OpenAI)
- Persistent vector store (Chroma, Qdrant, LanceDB)
- Reranker stage (cross-encoder)
- Citation-aware answer generation with an LLM
