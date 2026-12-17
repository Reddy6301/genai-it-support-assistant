import hashlib
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
from app.rag import answer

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
    if not name.lower().endswith(".pdf") or len(name) <= 4:
        raise HTTPException(400, "Only named PDF files are allowed")
    content = b""
    while chunk := await file.read(1024 * 1024):
        content += chunk
        if len(content) > MAX_BYTES:
            raise HTTPException(413, "File too large (max 10 MB)")
    if not content.startswith(b"%PDF"):
        raise HTTPException(400, "File is not a valid PDF")
    doc_hash = hashlib.sha256(content).hexdigest()
    DATA_DIR.mkdir(exist_ok=True)
    path = DATA_DIR / f"{doc_hash[:12]}_{name}"
    duplicate = path.exists()
    if not duplicate:
        path.write_bytes(content)
    return {"filename": name, "sha256": doc_hash, "size_bytes": len(content), "duplicate": duplicate}

@app.post("/chat/query")
def query(body: QueryIn):
    try:
        return answer(body.question)
    except Exception:
        raise HTTPException(502, "Answer service failed")

