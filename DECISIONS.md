# Design Decisions — RAG Docs Assistant

## Day 1 — Ingestion

### Why ChromaDB?
Free, embedded (no server process), persists to disk, works well with sentence-transformers.
Alternatives: Pinecone (paid), Qdrant (heavier), FAISS (no metadata filtering).

### Why all-MiniLM-L6-v2 embeddings?
80MB model, CPU-only, fast on 8GB machines, 384 dimensions, good English-doc quality.
Alternative: all-mpnet-base-v2 (better quality, 3x slower, overkill here).

### Why character-based chunking (~1500 chars)?
No tokenizer dependency. FastAPI docs are paragraph-structured.
1500 chars ≈ 300–400 tokens — fits Groq's context with room for top-k=4 + prompt.

### Why no LangChain?
Used sentence-transformers + chromadb directly — fewer abstractions, full control.
LangChain would hide bugs I need to learn from at this scale.

## Open questions
- [ ] Day 3: tune chunk size (1000 vs 1500 vs 2000)
- [ ] Day 4: prompt template for "say I don't know" behavior