from pathlib import Path
from types import SimpleNamespace
import logging
import threading
import time

import pytest
from fastapi.testclient import TestClient

from app import main, pipeline, rag


@pytest.fixture(autouse=True)
def no_real_indexing():
    """Override conftest's global mock so real pipeline indexing runs here."""
    yield


def _unit_vec(seed: float = 1.0) -> list[float]:
    vec = [0.0] * 768
    vec[0] = seed
    return vec


@pytest.fixture(autouse=True)
def mock_ai_and_docling(monkeypatch, tmp_path):
    monkeypatch.setattr(main, "DATA_DIR", tmp_path / "data")

    def fake_build_chunks(pdf_path, name, doc_hash, doc_id=None, version=None):
        text = pdf_path.read_bytes().decode("utf-8", errors="ignore")
        rows = []
        for i in range(2):
            chunk_id = f"{doc_hash[:12]}-v{version}-{i}" if version is not None else f"{doc_hash[:12]}-{i}"
            row = {
                "chunk_id": chunk_id,
                "source_file": name,
                "page_number": i + 1,
                "heading": f"Section {i + 1}",
                "department": "IT",
                "allowed_roles": ["employee"],
                "doc_hash": doc_hash,
                "text": f"{text} chunk-{i}",
            }
            if doc_id is not None:
                row["doc_id"] = doc_id
            if version is not None:
                row["version"] = version
            rows.append(row)
        return rows

    def fake_embed_batch(contents):
        return SimpleNamespace(
            embeddings=[SimpleNamespace(values=_unit_vec(1.0)) for _ in contents]
        )

    def fake_embed_query(question):
        return SimpleNamespace(embeddings=[SimpleNamespace(values=_unit_vec(1.0))])

    monkeypatch.setattr(pipeline, "build_chunks", fake_build_chunks)
    monkeypatch.setattr(pipeline, "_embed_batch", fake_embed_batch)
    monkeypatch.setattr(rag, "_embed_content", fake_embed_query)


def _upload(client: TestClient, name: str, body: bytes):
    return client.post("/docs/ingest", files={"file": (name, body, "application/pdf")})


def _qdrant_points_for(doc_id: str, version: int):
    db = rag._qdrant()
    if not db.collection_exists(rag.COLLECTION):
        return []
    points, _ = db.scroll(
        rag.COLLECTION,
        scroll_filter=pipeline._version_filter(doc_id, version),
        limit=100,
    )
    return points


def test_first_upload_and_activation():
    client = TestClient(main.app)
    res = _upload(client, "VPN_Guide.pdf", b"%PDF-1.4 v1 vpn guide")
    assert res.status_code == 200
    body = res.json()
    assert body["filename"] == "VPN_Guide.pdf"
    assert body["duplicate"] is False
    assert body["chunks_indexed"] == 2

    active = rag._registry().get_active_version("vpn_guide.pdf")
    assert active is not None
    assert active.version == 1
    assert active.status == "active"

    points = _qdrant_points_for("vpn_guide.pdf", 1)
    assert len(points) == 2

    hits = rag.retrieve("vpn")
    assert len(hits) == 2
    assert all(payload["version"] == 1 and payload["source_file"] == "VPN_Guide.pdf" for _, payload in hits)


def test_successful_replacement_and_superseded_cleanup():
    client = TestClient(main.app)
    r1 = _upload(client, "policy.pdf", b"%PDF-1.4 old policy content")
    assert r1.status_code == 200

    r2 = _upload(client, "Policy.pdf", b"%PDF-1.4 new policy content")
    assert r2.status_code == 200
    assert r2.json()["duplicate"] is False

    versions = rag._registry().list_versions("policy.pdf")
    assert [(v.version, v.status) for v in versions] == [(1, "superseded"), (2, "active")]

    # Superseded Qdrant points are cleaned up; only v2 points remain
    assert _qdrant_points_for("policy.pdf", 1) == []
    assert len(_qdrant_points_for("policy.pdf", 2)) == 2

    hits = rag.retrieve("policy")
    assert len(hits) == 2
    assert all(payload["version"] == 2 and "new policy content" in payload["text"] for _, payload in hits)


def test_retrieval_excludes_superseded_even_if_cleanup_lagged(monkeypatch):
    client = TestClient(main.app)
    _upload(client, "policy.pdf", b"%PDF-1.4 old policy")

    # Simulate cleanup failing during replacement so v1 vectors stay in Qdrant
    monkeypatch.setattr(main, "delete_version_vectors", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("cleanup skipped")))
    r2 = _upload(client, "policy.pdf", b"%PDF-1.4 new policy")
    assert r2.status_code == 200

    # Both v1 and v2 vectors exist in Qdrant, but retrieve() only returns active v2
    assert len(_qdrant_points_for("policy.pdf", 1)) == 2
    assert len(_qdrant_points_for("policy.pdf", 2)) == 2
    hits = rag.retrieve("policy")
    assert len(hits) == 2
    assert all(payload["version"] == 2 for _, payload in hits)


def test_failed_replacement_preserves_previous_active(monkeypatch):
    client = TestClient(main.app)
    r1 = _upload(client, "guide.pdf", b"%PDF-1.4 good v1")
    assert r1.status_code == 200

    def fail_embed(contents):
        raise RuntimeError("embedding outage")

    monkeypatch.setattr(pipeline, "_embed_batch", fail_embed)
    r2 = _upload(client, "guide.pdf", b"%PDF-1.4 broken v2")
    assert r2.status_code == 422

    versions = rag._registry().list_versions("guide.pdf")
    assert [(v.version, v.status) for v in versions] == [(1, "active"), (2, "failed")]
    assert len(_qdrant_points_for("guide.pdf", 1)) == 2
    assert _qdrant_points_for("guide.pdf", 2) == []

    hits = rag.retrieve("guide")
    assert len(hits) == 2
    assert all(payload["version"] == 1 and "good v1" in payload["text"] for _, payload in hits)


def test_duplicate_upload_returns_duplicate_without_reindexing(monkeypatch):
    client = TestClient(main.app)
    r1 = _upload(client, "guide.pdf", b"%PDF-1.4 same bytes")
    assert r1.status_code == 200

    def fail_if_called(*a, **k):
        raise AssertionError("build_chunks must not be called for active duplicates")

    monkeypatch.setattr(pipeline, "build_chunks", fail_if_called)
    r2 = _upload(client, "GUIDE.PDF", b"%PDF-1.4 same bytes")
    assert r2.status_code == 200
    assert r2.json()["duplicate"] is True
    assert r2.json()["chunks_indexed"] is None
    assert len(rag._registry().list_versions("guide.pdf")) == 1


def test_version_specific_and_doc_specific_qdrant_point_ids(monkeypatch):
    client = TestClient(main.app)
    same_bytes = b"%PDF-1.4 shared content"
    _upload(client, "a.pdf", same_bytes)
    _upload(client, "b.pdf", same_bytes)

    a_v1_ids = {p.id for p in _qdrant_points_for("a.pdf", 1)}
    b_v1_ids = {p.id for p in _qdrant_points_for("b.pdf", 1)}
    assert len(a_v1_ids) == 2
    assert len(b_v1_ids) == 2
    assert a_v1_ids.isdisjoint(b_v1_ids)

    # Keep v1 points around briefly to compare point IDs with v2 of a.pdf
    monkeypatch.setattr(main, "delete_version_vectors", lambda *a, **k: None)
    _upload(client, "a.pdf", b"%PDF-1.4 updated a")
    a_v2_ids = {p.id for p in _qdrant_points_for("a.pdf", 2)}
    assert a_v1_ids.isdisjoint(a_v2_ids)


def test_startup_recovery_cleans_interrupted_pending_versions(tmp_path):
    # 1. Activate v1 via API
    client = TestClient(main.app)
    assert _upload(client, "doc.pdf", b"%PDF-1.4 active v1").status_code == 200

    # 2. Simulate an interrupted v2 upload (pending in SQLite + partial points in Qdrant)
    reg = rag._registry()
    staged_path = main.DATA_DIR / "deadbeef_doc.pdf"
    staged_path.write_bytes(b"%PDF-1.4 crashed v2")
    pending = reg.begin_version("doc.pdf", "f" * 64, 19, staged_path).version
    assert pending.version == 2
    pipeline.index_pdf(staged_path, "doc.pdf", "f" * 64, doc_id=pending.doc_id, version=pending.version)
    assert len(_qdrant_points_for("doc.pdf", 2)) == 2

    # Simulate process restart: close singletons and boot FastAPI lifespan
    rag.close_singletons()
    with TestClient(main.app):
        versions = rag._registry().list_versions("doc.pdf")
        assert [(v.version, v.status) for v in versions] == [(1, "active"), (2, "failed")]
        assert len(_qdrant_points_for("doc.pdf", 1)) == 2
        assert _qdrant_points_for("doc.pdf", 2) == []
        assert not staged_path.exists()
        hits = rag.retrieve("doc")
        assert all(payload["version"] == 1 for _, payload in hits)


def test_concurrent_replacements_same_document():
    client = TestClient(main.app)
    results = []
    guard = threading.Lock()

    def do_upload(body: bytes):
        r = _upload(client, "concurrent.pdf", body)
        with guard:
            results.append(r.status_code)

    t1 = threading.Thread(target=do_upload, args=(b"%PDF-1.4 content one",))
    t2 = threading.Thread(target=do_upload, args=(b"%PDF-1.4 content two",))
    t1.start()
    t2.start()
    t1.join(timeout=10.0)
    t2.join(timeout=10.0)

    assert results == [200, 200]
    versions = rag._registry().list_versions("concurrent.pdf")
    assert [(v.version, v.status) for v in versions] == [(1, "superseded"), (2, "active")]
    assert _qdrant_points_for("concurrent.pdf", 1) == []
    assert len(_qdrant_points_for("concurrent.pdf", 2)) == 2


def test_retrieve_holds_read_gate_against_superseded_cleanup(monkeypatch):
    client = TestClient(main.app)
    _upload(client, "doc.pdf", b"%PDF-1.4 v1")

    in_query = threading.Event()
    allow_query = threading.Event()
    cleanup_done = threading.Event()
    real_qdrant = rag._qdrant()
    orig_query_points = real_qdrant.query_points

    def paused_query_points(*args, **kwargs):
        in_query.set()
        assert allow_query.wait(timeout=5.0)
        return orig_query_points(*args, **kwargs)

    monkeypatch.setattr(real_qdrant, "query_points", paused_query_points)

    query_hits = []

    def reader():
        query_hits.extend(rag.retrieve("doc"))

    def cleaner():
        assert in_query.wait(timeout=5.0)
        pipeline.delete_version_vectors("doc.pdf", 1)
        cleanup_done.set()

    t_read = threading.Thread(target=reader)
    t_clean = threading.Thread(target=cleaner)
    t_read.start()
    t_clean.start()

    assert in_query.wait(timeout=5.0)
    time.sleep(0.05)
    # Cleanup must block until retrieve() releases the read gate
    assert not cleanup_done.is_set()

    allow_query.set()
    t_read.join(timeout=5.0)
    t_clean.join(timeout=5.0)

    assert cleanup_done.is_set()
    assert len(query_hits) == 2
    assert _qdrant_points_for("doc.pdf", 1) == []


@pytest.mark.parametrize("bad_name", ["../evil.pdf", "dir/file.pdf", r"dir\file.pdf", "CON.pdf", "COM1.backup.pdf"])
def test_ingest_rejects_unsafe_filenames(bad_name):
    client = TestClient(main.app)
    res = _upload(client, bad_name, b"%PDF-1.4 test")
    assert res.status_code == 400


def test_staging_write_failure_marks_failed_and_preserves_active(monkeypatch):
    client = TestClient(main.app)
    assert _upload(client, "guide.pdf", b"%PDF-1.4 v1 active").status_code == 200
    assert rag._registry().is_active_version("guide.pdf", rag._registry().get_active_version("guide.pdf").doc_hash, version=1)

    orig_write_bytes = Path.write_bytes
    staged_paths: list[Path] = []

    def fail_write(self, data):
        if self.name.endswith("_guide.pdf"):
            staged_paths.append(self)
            orig_write_bytes(self, b"%PDF-partial")
            raise OSError("disk full")
        return orig_write_bytes(self, data)

    monkeypatch.setattr(Path, "write_bytes", fail_write)
    res = _upload(client, "guide.pdf", b"%PDF-1.4 v2 write fails")
    assert res.status_code == 422

    assert len(staged_paths) == 1
    assert not staged_paths[0].exists()

    versions = rag._registry().list_versions("guide.pdf")
    assert [(v.version, v.status) for v in versions] == [(1, "active"), (2, "failed")]
    assert len(_qdrant_points_for("guide.pdf", 1)) == 2
    assert _qdrant_points_for("guide.pdf", 2) == []
    hits = rag.retrieve("guide")
    assert len(hits) == 2
    assert all(payload["version"] == 1 for _, payload in hits)


def test_startup_recovery_survives_stale_file_unlink_error(monkeypatch, caplog):
    client = TestClient(main.app)
    assert _upload(client, "doc.pdf", b"%PDF-1.4 active v1").status_code == 200

    reg = rag._registry()
    staged_path = main.DATA_DIR / "deadbeef_doc.pdf"
    staged_path.write_bytes(b"%PDF-1.4 crashed v2")
    pending = reg.begin_version("doc.pdf", "f" * 64, 19, staged_path).version
    pipeline.index_pdf(staged_path, "doc.pdf", "f" * 64, doc_id=pending.doc_id, version=pending.version)

    orig_unlink = Path.unlink

    def fail_unlink(self, missing_ok=False):
        if self == staged_path:
            raise PermissionError("file locked")
        return orig_unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", fail_unlink)
    rag.close_singletons()

    with caplog.at_level(logging.ERROR, logger="app"):
        with TestClient(main.app):
            versions = rag._registry().list_versions("doc.pdf")
            assert [(v.version, v.status) for v in versions] == [(1, "active"), (2, "failed")]
            assert len(_qdrant_points_for("doc.pdf", 1)) == 2
            assert _qdrant_points_for("doc.pdf", 2) == []
            assert staged_path.exists()

    assert any("Failed to remove stale file" in rec.message for rec in caplog.records)
