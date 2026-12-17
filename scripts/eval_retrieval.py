import json
import sys
from pathlib import Path
from dotenv import load_dotenv
from google import genai
from google.genai import types
from qdrant_client import QdrantClient

sys.stdout.reconfigure(encoding="utf-8")
load_dotenv()

client = genai.Client()
db = QdrantClient(path="qdrant_data")
cases = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))

in_ok = 0
in_scores = []
out_scores = []

for c in cases:
    r = client.models.embed_content(
        model="gemini-embedding-001",
        contents=c["question"],
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_QUERY",
            output_dimensionality=768,
        ),
    )
    top = db.query_points("it_docs", query=r.embeddings[0].values, limit=1).points[0]
    heading = top.payload["heading"]

    if c["in_scope"]:
        ok = c["expected_heading_contains"].lower() in heading.lower()
        in_ok += int(ok)
        in_scores.append(top.score)
        flag = "OK " if ok else "BAD"
    else:
        out_scores.append(top.score)
        flag = "OUT"

    print(f"{flag} {top.score:.3f} | {c['question']} -> {heading}")

print(f"In-scope correct top hit: {in_ok}/{len(in_scores)}")
if in_scores:
    print(f"In-scope score range: {min(in_scores):.3f} to {max(in_scores):.3f}")
if out_scores:
    print(f"Out-of-scope score range: {min(out_scores):.3f} to {max(out_scores):.3f}")