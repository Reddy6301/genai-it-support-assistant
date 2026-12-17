import hashlib
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel

app = FastAPI(title="IT Support Assistant")
DATA_DIR = Path("data")
MAX_BYTES = 10 * 1024 * 1024

class QueryIn(BaseModel):
    question: str

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/docs/ingest")
async def ingest(file: UploadFile = File(...)):
    name = Path(file.filename or "").name
    if not name.lower().endswith(".pdf"):
        raise HTTPException(400, "Only PDF files are allowed")
    content = await file.read()
    if not content.startswith(b"%PDF"):
        raise HTTPException(400, "File is not a valid PDF")
    if len(content) > MAX_BYTES:
        raise HTTPException(413, "File too large (max 10 MB)")
    doc_hash = hashlib.sha256(content).hexdigest()
    DATA_DIR.mkdir(exist_ok=True)
    (DATA_DIR / name).write_bytes(content)
    return {"filename": name, "sha256": doc_hash, "size_bytes": len(content)}

@app.post("/chat/query")
def query(body: QueryIn):
    return {"answer": "not implemented yet", "question": body.question}
