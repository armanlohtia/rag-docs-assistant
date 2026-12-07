"""Dump chunks for specific source files — used to debug retrieval failures."""
import chromadb

client = chromadb.PersistentClient(path="chroma_db")
collection = client.get_collection("docs")

for source in ["first-steps.md", "path-params.md", "index.md"]:
    print(f"\n{'='*70}\n=== {source} ===\n{'='*70}")
    results = collection.get(where={"source": source}, include=["documents"])
    for i, doc in enumerate(results["documents"]):
        preview = doc[:180].replace("\n", " ")
        print(f"\n[chunk {i}] ({len(doc)} chars)")
        print(f"  {preview}...")