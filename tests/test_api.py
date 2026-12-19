from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from app import rag
from app.main import app

client = TestClient(app)


class FakeAPIError(Exception):
    def __init__(self, status_code, message="temp error"):
        super().__init__(message)
        self.status_code = status_code


def upload(name, data):
    return client.post("/docs/ingest", files={"file": (name, data, "application/pdf")})


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["registry_available"] is True
    assert body["qdrant_available"] is True
    assert body["reconciliation_status"] == "clean"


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


def test_ingest_size_boundaries(tmp_path, monkeypatch):
    monkeypatch.setattr("app.main.DATA_DIR", tmp_path)
    monkeypatch.setattr("app.main.MAX_BYTES", 10)

    below = upload("below.pdf", b"%PDF" + b"x" * 5)
    assert below.status_code == 200
    assert below.json()["size_bytes"] == 9

    exact = upload("exact.pdf", b"%PDF" + b"x" * 6)
    assert exact.status_code == 200
    assert exact.json()["size_bytes"] == 10

    above = upload("above.pdf", b"%PDF" + b"x" * 7)
    assert above.status_code == 413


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


def test_embed_retries_twice_on_503_then_succeeds(monkeypatch):
    monkeypatch.setattr(rag._embed_content.retry, "sleep", lambda _: None)
    mock_embed = MagicMock(side_effect=[
        FakeAPIError(503, "UNAVAILABLE"),
        FakeAPIError(503, "UNAVAILABLE"),
        SimpleNamespace(embeddings=[SimpleNamespace(values=[0.1] * 768)]),
    ])
    mock_client = SimpleNamespace(models=SimpleNamespace(embed_content=mock_embed))
    monkeypatch.setattr(rag, "_gen", lambda: mock_client)

    res = rag._embed_content("VPN issue")
    assert len(res.embeddings[0].values) == 768
    assert mock_embed.call_count == 3


def test_generate_retries_exhaust_after_3_attempts(monkeypatch):
    monkeypatch.setattr(rag._generate_content.retry, "sleep", lambda _: None)
    mock_gen = MagicMock(side_effect=[
        FakeAPIError(503, "UNAVAILABLE"),
        FakeAPIError(503, "UNAVAILABLE"),
        FakeAPIError(503, "UNAVAILABLE"),
        FakeAPIError(503, "UNAVAILABLE"),
    ])
    mock_client = SimpleNamespace(models=SimpleNamespace(generate_content=mock_gen))
    monkeypatch.setattr(rag, "_gen", lambda: mock_client)

    with pytest.raises(FakeAPIError):
        rag._generate_content("Question: test")
    assert mock_gen.call_count == 3


def test_retry_not_attempted_on_400_error(monkeypatch):
    calls = 0

    def fake_retrieve(question):
        return [(
            0.9,
            {
                "chunk_id": "c1",
                "source_file": "doc.pdf",
                "page_number": 1,
                "heading": "H",
                "text": "body",
            },
        )]

    def fake_generate(*args, **kwargs):
        nonlocal calls
        calls += 1
        raise FakeAPIError(400, "invalid argument")

    monkeypatch.setattr(rag, "retrieve", fake_retrieve)
    monkeypatch.setattr(rag, "_generate_content", fake_generate)

    with pytest.raises(FakeAPIError):
        rag.answer("test question")

    assert calls == 1


def test_retry_not_attempted_on_400_with_429_in_message(monkeypatch):
    monkeypatch.setattr(rag._generate_content.retry, "sleep", lambda _: None)
    mock_gen = MagicMock(side_effect=FakeAPIError(400, "quota 429 text in bad request"))
    mock_client = SimpleNamespace(models=SimpleNamespace(generate_content=mock_gen))
    monkeypatch.setattr(rag, "_gen", lambda: mock_client)

    with pytest.raises(FakeAPIError):
        rag._generate_content("Question: test")
    assert mock_gen.call_count == 1