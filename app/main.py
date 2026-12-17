from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="IT Support Assistant")

class QueryIn(BaseModel):
    question: str

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/docs/ingest")
def ingest():
    return {"status": "not implemented yet"}

@app.post("/chat/query")
def query(body: QueryIn):
    return {"answer": "not implemented yet", "question": body.question}
