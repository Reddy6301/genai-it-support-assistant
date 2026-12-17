import sys, json, uuid
from pathlib import Path
from dotenv import load_dotenv
from google import genai
from google.genai import types
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct

load_dotenv()
rows = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
client = genai.Client()
res = client.models.embed_content(
    model="gemini-embedding-001",
    contents=[r["text"] for r in rows],
    config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT", output_dimensionality=768),
)
vectors = [e.values for e in res.embeddings]
dim = len(vectors[0])
db = QdrantClient(path="qdrant_data")
if not db.collection_exists("it_docs"):
    db.create_collection("it_docs", vectors_config=VectorParams(size=dim, distance=Distance.COSINE))
points = [PointStruct(id=str(uuid.uuid5(uuid.NAMESPACE_URL, r["chunk_id"])), vector=v, payload=r) for r, v in zip(rows, vectors)]
db.upsert("it_docs", points=points)
print(f"Indexed {len(points)} chunks, vector size {dim}")