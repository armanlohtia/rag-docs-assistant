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

### Benchmark results after fixing corpus language and chunking

| MAX_CHARS | Chunks | Accuracy | Avg top-1 distance |
|-----------|--------|----------|--------------------|
| 1000      | 67     | 2/5 (40%)| 0.767              |
| 1500      | 44     | 5/5 (100%)| 0.790             |
| 2000      | 34     | 4/5 (80%)| 0.771              |

### Decision
Chose 1500 chars (the original default — but now justified with data, not guessed).

### Rationale
- 1000 fails catastrophically (2/5): smaller chunks lose enough context that
  "key features" matched first-steps.md and "install FastAPI" matched index.md.
  The top-1 distances were actually similar to 1500 (0.767 vs 0.790), which is
  the key insight: a chunk can be a *confident wrong match*. Shorter distances
  are not the goal — correct matches are.
- 2000 fails on one query (path parameter → body.md): chunks are so large
  that body.md's chunk containing path-param examples in a broader context
  beat the dedicated path-params.md chunk.
- 1500 hits the sweet spot: enough context per chunk to be unambiguous, tight
  enough to stay topically coherent. 44 chunks is also the lowest risk for
  the 8GB laptop ingestion constraint.

### Key lesson from this experiment
Accuracy, not distance, must drive the decision. My first instinct was to
prefer 1000 because its average distance was slightly lower — that would
have been a serious mistake. A 40% accuracy RAG system is worse than no RAG.