"""
RAG Docs Assistant — FastAPI service
Endpoints:
  POST /query  — accept {"question": "..."} and return {"answer": "...", "sources": [...]}
  GET  /health — liveness check
  GET  /metrics — Prometheus metrics (populated later on Day 10)
"""
import os
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from groq import Groq
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer

load_dotenv()

CHROMA_DIR = Path("chroma_db")
COLLECTION_NAME = "docs"
EMBED_MODEL = "all-MiniLM-L6-v2"
GROQ_MODEL = "openai/gpt-oss-20b"
TOP_K = 4

if not os.getenv("GROQ_API_KEY"):
    raise SystemExit("GROQ_API_KEY is not set. Create a .env file with GROQ_API_KEY=gsk_...")

app = FastAPI(title="RAG Docs Assistant")

print("Loading embedding model ...")
embedder = SentenceTransformer(EMBED_MODEL)

print("Loading ChromaDB collection ...")
chroma = chromadb.PersistentClient(path=str(CHROMA_DIR))
collection = chroma.get_collection(COLLECTION_NAME)

groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))


class QueryRequest(BaseModel):
    question: str


class QueryResponse(BaseModel):
    answer: str
    sources: list[str]


PROMPT_TEMPLATE = """You are a documentation assistant. Answer the user's question using ONLY the context below.

Respond in ENGLISH ONLY. Do not respond in any other language under any circumstances.

If the context does not contain the answer, your ENTIRE response must be exactly:
I don't have that in the docs.

Rules:
- Do not use outside knowledge.
- Do not add any text before or after that sentence when refusing.
- Do not say "however", "but", "you could", or offer alternatives.

Context:
{context}

Question: {question}

Answer (in English):"""


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "chunks": collection.count()}


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest) -> QueryResponse:
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question must not be empty.")

    query_embedding = embedder.encode([question], convert_to_numpy=True).tolist()
    results = collection.query(
        query_embeddings=query_embedding,
        n_results=TOP_K,
        include=["documents", "metadatas"],
    )

    docs = results["documents"][0]
    metas = results["metadatas"][0]
    sources = sorted({m["source"] for m in metas})

    context = "\n\n---\n\n".join(docs)
    prompt = PROMPT_TEMPLATE.format(context=context, question=question)

    try:
        completion = groq_client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            max_tokens=512,
        )
    except Exception as e: # noqa: BLE001
        raise HTTPException(status_code=502, detail=f"LLM call failed: {e}")

    answer = completion.choices[0].message.content.strip()
        # Safety net 1: normalise refusal outputs (from earlier).
    if "i don't have that in the docs" in answer.lower() and len(answer) > 60:
        answer = "I don't have that in the docs."

    # Safety net 2: reject non-English output from the model.
    import re
    non_ascii = len(re.findall(r"[^\x00-\x7F]", answer))
    # If more than 5% of characters are non-ASCII, the model drifted language.
    # (Allows legitimate é, ü, ñ in English text, but catches full German/French.)
    if non_ascii / max(len(answer), 1) > 0.05:
        answer = "I don't have that in the docs. (Model output language was invalid; try rephrasing.)"
    return QueryResponse(answer=answer, sources=sources)