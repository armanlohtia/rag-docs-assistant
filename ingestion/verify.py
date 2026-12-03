"""Quick sanity check: query the store with a real question."""
import chromadb
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")
client = chromadb.PersistentClient(path="chroma_db")
collection = client.get_collection("docs")

query = "How do I define a path parameter in FastAPI?"
print(f"Query: {query}\n")

embedding = model.encode([query], convert_to_numpy=True).tolist()
results = collection.query(
    query_embeddings=embedding,
    n_results=3,
    include=["documents", "metadatas", "distances"],
)

for i, (doc, meta, dist) in enumerate(zip(
    results["documents"][0],
    results["metadatas"][0],
    results["distances"][0],
)):
    print(f"--- Result {i+1} (distance={dist:.3f}, source={meta['source']}) ---")
    print(doc[:300].replace("\n", " "))
    print()