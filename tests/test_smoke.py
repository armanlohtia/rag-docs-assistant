"""
Smoke tests — run in CI without a Groq key.
These verify the RAG pipeline imports and the vector store is queryable,
but they do NOT call the LLM.
"""
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer


def test_chroma_db_exists():
    """The chroma_db folder must exist (baked into the image / committed)."""
    assert Path("chroma_db").exists(), "chroma_db/ missing — run ingestion first"


def test_collection_has_chunks():
    """The docs collection must be populated."""
    client = chromadb.PersistentClient(path="chroma_db")
    collection = client.get_collection("docs")
    assert collection.count() > 0, "Collection is empty"


def test_retrieval_returns_path_param_chunk():
    """The classic test — semantic search finds the right file."""
    model = SentenceTransformer("all-MiniLM-L6-v2")
    client = chromadb.PersistentClient(path="chroma_db")
    collection = client.get_collection("docs")

    query = "How do I define a path parameter in FastAPI?"
    emb = model.encode([query], convert_to_numpy=True).tolist()
    results = collection.query(
        query_embeddings=emb, n_results=1, include=["metadatas"],
    )
    assert "path-params.md" in results["metadatas"][0][0]["source"]