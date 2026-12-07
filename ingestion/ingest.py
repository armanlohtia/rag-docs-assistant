"""
Ingestion pipeline: docs/*.md -> chunk -> embed -> ChromaDB
Run: python ingestion/ingest.py
"""
import os
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

DOCS_DIR = Path("docs")
CHROMA_DIR = Path("chroma_db")
COLLECTION_NAME = "docs"
EMBED_MODEL = "all-MiniLM-L6-v2"
MAX_CHARS = int(os.getenv("MAX_CHARS", "1500"))


def load_docs(docs_dir: Path) -> list[dict]:
    docs = []
    for path in sorted(docs_dir.rglob("*.md")):
        text = path.read_text(encoding="utf-8")
        docs.append({"source": str(path.relative_to(docs_dir)), "text": text})
    return docs


def chunk_markdown(text: str, max_chars: int = MAX_CHARS) -> list[str]:
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: list[str] = []
    current = ""
    for p in paragraphs:
        if len(current) + len(p) + 2 > max_chars and current:
            chunks.append(current)
            current = p
        else:
            current = f"{current}\n\n{p}" if current else p
    if current:
        chunks.append(current)
    return chunks


def main() -> None:
    print(f"[1/5] Loading docs from {DOCS_DIR}/ ...")
    docs = load_docs(DOCS_DIR)
    if not docs:
        raise SystemExit(f"No .md files found in {DOCS_DIR}/ — add some first.")
    print(f"      {len(docs)} file(s) loaded")

    print("[2/5] Chunking ...")
    items: list[dict] = []
    for doc in docs:
        for i, chunk in enumerate(chunk_markdown(doc["text"])):
            items.append({
                "id": f"{doc['source']}::{i}",
                "text": chunk,
                "source": doc["source"],
            })
    print(f"      {len(items)} chunk(s) created")

    print(f"[3/5] Loading embedding model '{EMBED_MODEL}' ...")
    print("      (first run downloads ~80MB from Hugging Face)")
    model = SentenceTransformer(EMBED_MODEL)

    print("[4/5] Embedding chunks on CPU ...")
    texts = [it["text"] for it in items]
    embeddings = model.encode(
        texts,
        batch_size=16,
        show_progress_bar=True,
        convert_to_numpy=True,
    )

    print(f"[5/5] Writing to ChromaDB at {CHROMA_DIR}/ ...")
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    try:
        client.delete_collection(COLLECTION_NAME)
        print("      Dropped existing collection (fresh rebuild)")
    except Exception as e:  # noqa: BLE001
        print(f"      No existing collection to drop (or error: {e})")

    collection = client.create_collection(COLLECTION_NAME)
    collection.add(
        ids=[it["id"] for it in items],
        documents=[it["text"] for it in items],
        metadatas=[{"source": it["source"]} for it in items],
        embeddings=embeddings.tolist(),
    )
    print(f"\n✅ Done. {collection.count()} chunks stored in '{COLLECTION_NAME}'.")


if __name__ == "__main__":
    main()