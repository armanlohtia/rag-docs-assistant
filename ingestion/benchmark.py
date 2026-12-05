"""
Benchmark: run a fixed set of queries against chroma_db and report top-1 quality.
Run: python ingestion/benchmark.py
"""
import chromadb
from sentence_transformers import SentenceTransformer

QUERIES = [
    ("How do I define a path parameter in FastAPI?", "path-params.md"),
    ("How do I add a query parameter?", "query-params.md"),
    ("How do I send a request body?", "body.md"),
    ("What are FastAPI's key features?", "index.md"),
    ("How do I install FastAPI and start a server?", "first-steps.md"),
]

model = SentenceTransformer("all-MiniLM-L6-v2")
client = chromadb.PersistentClient(path="chroma_db")
collection = client.get_collection("docs")

print(f"Chunks in collection: {collection.count()}")
print(f"{'Query':<50} {'Top-1 source':<22} {'Distance':>9} {'Correct?':>10}")
print("-" * 95)

correct = 0
total_dist = 0.0
for q, expected in QUERIES:
    emb = model.encode([q], convert_to_numpy=True).tolist()
    res = collection.query(
        query_embeddings=emb,
        n_results=1,
        include=["metadatas", "distances"],
    )
    src = res["metadatas"][0][0]["source"]
    dist = res["distances"][0][0]
    is_correct = expected in src
    correct += int(is_correct)
    total_dist += dist
    print(f"{q[:48]:<50} {src:<22} {dist:>9.3f} {'✅' if is_correct else '❌':>10}")

print()
print(f"Accuracy:          {correct}/{len(QUERIES)} = {correct/len(QUERIES)*100:.0f}%")
print(f"Avg top-1 distance: {total_dist/len(QUERIES):.3f}   (lower is better)")