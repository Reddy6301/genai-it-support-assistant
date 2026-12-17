from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}

def test_query():
    r = client.post("/chat/query", json={"question": "VPN not working"})
    assert r.status_code == 200

def test_ingest_pdf(tmp_path, monkeypatch):
    monkeypatch.setattr("app.main.DATA_DIR", tmp_path)
    r = client.post("/docs/ingest", files={"file": ("vpn.pdf", b"%PDF-1.4 test", "application/pdf")})
    assert r.status_code == 200
    assert r.json()["filename"] == "vpn.pdf"
    assert (tmp_path / "vpn.pdf").exists()

def test_ingest_rejects_non_pdf(tmp_path, monkeypatch):
    monkeypatch.setattr("app.main.DATA_DIR", tmp_path)
    r = client.post("/docs/ingest", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert r.status_code == 400

def test_ingest_rejects_fake_pdf(tmp_path, monkeypatch):
    monkeypatch.setattr("app.main.DATA_DIR", tmp_path)
    r = client.post("/docs/ingest", files={"file": ("fake.pdf", b"not a pdf", "application/pdf")})
    assert r.status_code == 400
