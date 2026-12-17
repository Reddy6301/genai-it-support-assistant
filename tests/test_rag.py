from types import SimpleNamespace
from fastapi.testclient import TestClient
from app import rag
from app.main import app

client = TestClient(app)
CHUNK = {
    "chunk_id": "c1",
    "source_file": "a.pdf",
    "page_number": 1,
    "heading": "VPN",
    "text": "Check base internet and restart VPN.",
}

def fake_llm(parsed):
    models = SimpleNamespace(generate_content=lambda **kw: SimpleNamespace(parsed=parsed))
    return SimpleNamespace(models=models)

def test_query_endpoint(monkeypatch):
    monkeypatch.setattr("app.main.answer", lambda q: {"answer": "ok", "citations": [], "grounded": True})
    assert client.post("/chat/query", json={"question": "vpn"}).json()["answer"] == "ok"

def test_no_chunks_refuses(monkeypatch):
    monkeypatch.setattr(rag, "retrieve", lambda q: [])
    assert rag.answer("cake")["grounded"] is False

def test_invented_citation_refuses(monkeypatch):
    monkeypatch.setattr(rag, "retrieve", lambda q: [(0.7, CHUNK)])
    monkeypatch.setattr(rag, "_gen", lambda: fake_llm(rag.LLMAnswer(answerable=True, answer="x", chunk_ids=["fake-999"])))
    assert rag.answer("vpn")["grounded"] is False

def test_valid_citation_answers(monkeypatch):
    monkeypatch.setattr(rag, "retrieve", lambda q: [(0.7, CHUNK)])
    monkeypatch.setattr(rag, "_gen", lambda: fake_llm(rag.LLMAnswer(answerable=True, answer="Restart VPN", chunk_ids=["c1"])))
    out = rag.answer("vpn")
    assert out["grounded"] is True and out["citations"][0]["chunk_id"] == "c1"

def test_llm_says_unanswerable_refuses(monkeypatch):
    monkeypatch.setattr(rag, "retrieve", lambda q: [(0.7, CHUNK)])
    monkeypatch.setattr(rag, "_gen", lambda: fake_llm(rag.LLMAnswer(answerable=False, answer="", chunk_ids=[])))
    assert rag.answer("vpn phone")["grounded"] is False
