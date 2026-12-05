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

## Day 2 (final) — Language integrity

### Problem observed
openai/gpt-oss-20b answered a FastAPI path-parameter question in German.
Root cause: reasoning models can latch onto a training-data language when
the topic is heavily represented in that language. Not a Groq bug — a
model-behavior quirk.

### Fix, in two layers
1. Prompt: explicit "Respond in ENGLISH ONLY" line, and "Answer (in English):"
   at the end of the template as a reminder.
2. Code: a post-processor that measures the ratio of non-ASCII characters in
   the answer. Above 5%, the model has drifted language, so the endpoint
   returns a refusal instead of a wrong-language answer. This is a guarantee,
   not a hope.

### Why 5% threshold?
Allows legitimate accented words in English text (café, naïve, résumé) while
catching full-sentence drift into another language. Tuned empirically.

### What this proves
RAG correctness has three layers — retrieval, groundedness, language/format
integrity. Tutorials cover the first two; production systems check all three.

## Day 3 — UI

### Why Streamlit over React/Next.js?
- Ships in ~80 lines of Python, no Node toolchain, no build step
- The point of this project is the RAG pipeline, not frontend polish
- A React UI would add 2–3 days for zero additional AI-learning value

### Why a form + session-state history instead of a single-shot Q&A?
- Recruiters can compare a successful answer next to a refusal in one screen
- Makes the "say I don't know" behavior visible, which is the project's core proof

### Why does the UI talk to FastAPI over HTTP instead of importing the RAG code?
- Same reason any real app separates frontend from backend: in production
  you'd scale and redeploy them independently
- Also means the UI can point at a remote API in production by changing
  API_URL — no code change