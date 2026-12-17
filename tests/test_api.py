from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def upload(name, data):
    return client.post("/docs/ingest", files={"file": (name, data, "application/pdf")})


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_ingest_pdf(tmp_path, monkeypatch):
    monkeypatch.setattr("app.main.DATA_DIR", tmp_path)
    r = upload("vpn.pdf", b"%PDF-1.4 test")
    assert r.status_code == 200
    assert r.json()["duplicate"] is False
    assert len(list(tmp_path.glob("*_vpn.pdf"))) == 1


def test_ingest_rejects_non_pdf(tmp_path, monkeypatch):
    monkeypatch.setattr("app.main.DATA_DIR", tmp_path)
    assert upload("notes.txt", b"hello").status_code == 400


def test_ingest_rejects_fake_pdf(tmp_path, monkeypatch):
    monkeypatch.setattr("app.main.DATA_DIR", tmp_path)
    assert upload("fake.pdf", b"not a pdf").status_code == 400


def test_ingest_too_large(tmp_path, monkeypatch):
    monkeypatch.setattr("app.main.DATA_DIR", tmp_path)
    monkeypatch.setattr("app.main.MAX_BYTES", 10)
    assert upload("big.pdf", b"%PDF" + b"x" * 100).status_code == 413


def test_ingest_duplicate(tmp_path, monkeypatch):
    monkeypatch.setattr("app.main.DATA_DIR", tmp_path)
    upload("a.pdf", b"%PDF-1.4 same")
    r = upload("a.pdf", b"%PDF-1.4 same")
    assert r.json()["duplicate"] is True
    assert len(list(tmp_path.glob("*.pdf"))) == 1


def test_same_name_different_content(tmp_path, monkeypatch):
    monkeypatch.setattr("app.main.DATA_DIR", tmp_path)
    upload("report.pdf", b"%PDF-1.4 one")
    upload("report.pdf", b"%PDF-1.4 two")
    assert len(list(tmp_path.glob("*_report.pdf"))) == 2


def test_ingest_empty_name(tmp_path, monkeypatch):
    monkeypatch.setattr("app.main.DATA_DIR", tmp_path)
    assert upload(".pdf", b"%PDF-1.4 x").status_code == 400


def test_failed_index_removes_file(tmp_path, monkeypatch):
    monkeypatch.setattr("app.main.DATA_DIR", tmp_path)

    def boom(*a, **k):
        raise RuntimeError("bad pdf")

    monkeypatch.setattr("app.main.index_pdf", boom)
    assert upload("x.pdf", b"%PDF-1.4 x").status_code == 422
    assert list(tmp_path.glob("*.pdf")) == []


def test_zero_chunks_rejected_and_removed(tmp_path, monkeypatch):
    monkeypatch.setattr("app.main.DATA_DIR", tmp_path)
    monkeypatch.setattr("app.main.index_pdf", lambda *a, **k: 0)
    assert upload("blank.pdf", b"%PDF-1.4 x").status_code == 422
    assert list(tmp_path.glob("*.pdf")) == []
def test_query_empty_rejected():
    assert client.post("/chat/query", json={"question": ""}).status_code == 422
    assert client.post("/chat/query", json={"question": "   "}).status_code == 422

def test_query_too_long_rejected():
    assert client.post("/chat/query", json={"question": "a" * 1001}).status_code == 422
