import sys
from dotenv import load_dotenv
from google import genai
from google.genai import types
from qdrant_client import QdrantClient

sys.stdout.reconfigure(encoding="utf-8")
load_dotenv()
client = genai.Client()
res = client.models.embed_content(
    model="gemini-embedding-001",
    contents=sys.argv[1],
    config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY", output_dimensionality=768),
)
db = QdrantClient(path="qdrant_data")
hits = db.query_points("it_docs", query=res.embeddings[0].values, limit=3).points
for h in hits:
    p = h.payload
    print(f"score {h.score:.3f} | {p['source_file']} p{p['page_number']} | {p['heading']}")
    print("    " + p["text"][:150].replace("\n", " "))
