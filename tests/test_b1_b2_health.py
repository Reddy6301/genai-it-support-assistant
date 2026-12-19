from types import SimpleNamespace
import uuid

import pytest
from fastapi.testclient import TestClient
from qdrant_client.models import Distance, PointIdsList, PointStruct, VectorParams

from app import main, pipeline, rag
from app.reconcile import reconcile


@pytest.fixture(autouse=True)
def no_real_indexing():
    """Override conftest's mock so real indexing and Qdrant verification run."""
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

    monkeypatch.setattr(pipeline, "build_chunks", fake_build_chunks)
    monkeypatch.setattr(
        pipeline,
        "_embed_batch",
        lambda contents: SimpleNamespace(
            embeddings=[SimpleNamespace(values=_unit_vec(1.0)) for _ in contents]
        ),
    )
    monkeypatch.setattr(
        rag,
        "_embed_content",
        lambda q: SimpleNamespace(embeddings=[SimpleNamespace(values=_unit_vec(1.0))]),
    )


def _upload(client: TestClient, name: str, body: bytes):
    return client.post("/docs/ingest", files={"file": (name, body, "application/pdf")})


def _points_for(doc_id: str, version: int):
    db = rag._qdrant()
    if not db.collection_exists(rag.COLLECTION):
        return []
    pts, _ = db.scroll(rag.COLLECTION, scroll_filter=pipeline._version_filter(doc_id, version), limit=100)
    return pts


# --- B1 Tests ---

def test_b1_duplicate_with_complete_qdrant_points(monkeypatch):
    client = TestClient(main.app)
    r1 = _upload(client, "vpn.pdf", b"%PDF-1.4 vpn content")
    assert r1.status_code == 200
    assert r1.json()["duplicate"] is False

    monkeypatch.setattr(pipeline, "build_chunks", lambda *a, **k: (_ for _ in ()).throw(AssertionError("should not reindex")))
    r2 = _upload(client, "vpn.pdf", b"%PDF-1.4 vpn content")
    assert r2.status_code == 200
    assert r2.json()["duplicate"] is True
    assert r2.json()["chunks_indexed"] is None
    assert len(_points_for("vpn.pdf", 1)) == 2


def test_b1_duplicate_repairs_when_all_qdrant_points_missing():
    client = TestClient(main.app)
    body = b"%PDF-1.4 vpn content"
    assert _upload(client, "vpn.pdf", body).status_code == 200
    assert len(_points_for("vpn.pdf", 1)) == 2

    # Remove all Qdrant points for v1 while SQLite still shows v1 active
    pipeline.delete_version_vectors("vpn.pdf", 1)
    assert _points_for("vpn.pdf", 1) == []

    r2 = _upload(client, "vpn.pdf", body)
    assert r2.status_code == 200
    assert r2.json()["duplicate"] is False
    assert r2.json()["chunks_indexed"] == 2

    versions = rag._registry().list_versions("vpn.pdf")
    assert [(v.version, v.status) for v in versions] == [(1, "superseded"), (2, "active")]
    assert _points_for("vpn.pdf", 1) == []
    assert len(_points_for("vpn.pdf", 2)) == 2


def test_b1_duplicate_repairs_when_partial_qdrant_points_missing():
    client = TestClient(main.app)
    body = b"%PDF-1.4 vpn content"
    assert _upload(client, "vpn.pdf", body).status_code == 200
    v1_pts = _points_for("vpn.pdf", 1)
    assert len(v1_pts) == 2

    # Delete only 1 of 2 points
    rag._qdrant().delete(rag.COLLECTION, points_selector=PointIdsList(points=[v1_pts[0].id]))
    assert len(_points_for("vpn.pdf", 1)) == 1

    r2 = _upload(client, "vpn.pdf", body)
    assert r2.status_code == 200
    assert r2.json()["duplicate"] is False
    assert r2.json()["chunks_indexed"] == 2

    assert [(v.version, v.status) for v in rag._registry().list_versions("vpn.pdf")] == [
        (1, "superseded"),
        (2, "active"),
    ]
    assert _points_for("vpn.pdf", 1) == []
    assert len(_points_for("vpn.pdf", 2)) == 2


def test_b1_repeated_repair_attempts_do_not_create_duplicate_points():
    client = TestClient(main.app)
    body = b"%PDF-1.4 vpn content"
    assert _upload(client, "vpn.pdf", body).status_code == 200
    pipeline.delete_version_vectors("vpn.pdf", 1)

    # First re-upload repairs -> v2 active
    r2 = _upload(client, "vpn.pdf", body)
    assert r2.status_code == 200
    assert r2.json()["duplicate"] is False

    # Subsequent re-uploads see complete v2 -> duplicate: true, no v3, no extra points
    r3 = _upload(client, "vpn.pdf", body)
    assert r3.status_code == 200
    assert r3.json()["duplicate"] is True
    assert [(v.version, v.status) for v in rag._registry().list_versions("vpn.pdf")] == [
        (1, "superseded"),
        (2, "active"),
    ]
    assert len(_points_for("vpn.pdf", 2)) == 2


def test_b1_failed_repair_preserves_previous_active_version(monkeypatch):
    client = TestClient(main.app)
    body = b"%PDF-1.4 vpn content"
    assert _upload(client, "vpn.pdf", body).status_code == 200
    v1_pts = _points_for("vpn.pdf", 1)
    # Remove 1 point to trigger repair path on next upload
    rag._qdrant().delete(rag.COLLECTION, points_selector=PointIdsList(points=[v1_pts[0].id]))

    monkeypatch.setattr(pipeline, "_embed_batch", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("embed failed")))
    r2 = _upload(client, "vpn.pdf", body)
    assert r2.status_code == 422

    assert [(v.version, v.status) for v in rag._registry().list_versions("vpn.pdf")] == [
        (1, "active"),
        (2, "failed"),
    ]
    # Remaining v1 point was not destroyed and is still retrievable
    assert len(_points_for("vpn.pdf", 1)) == 1
    assert _points_for("vpn.pdf", 2) == []
    hits = rag.retrieve("vpn")
    assert len(hits) == 1
    assert hits[0][1]["version"] == 1


# --- B2 Tests ---

def test_b2_empty_registry_with_legacy_qdrant_points_untouched():
    db = rag._qdrant()
    db.create_collection(rag.COLLECTION, vectors_config=VectorParams(size=768, distance=Distance.COSINE))
    legacy_ids = [str(uuid.uuid4()), str(uuid.uuid4())]
    db.upsert(
        rag.COLLECTION,
        points=[
            PointStruct(id=legacy_ids[0], vector=_unit_vec(), payload={"chunk_id": "old-0", "text": "legacy 0"}),
            PointStruct(id=legacy_ids[1], vector=_unit_vec(), payload={"chunk_id": "old-1", "text": "legacy 1"}),
        ],
    )

    report = reconcile(dry_run=False)
    assert report.legacy_point_count == 2
    assert report.status == "inconsistent"
    assert report.repairs_applied == []
    assert db.count(rag.COLLECTION, exact=True).count == 2


def test_b2_detects_missing_and_incomplete_active_versions():
    client = TestClient(main.app)
    _upload(client, "missing.pdf", b"%PDF-1.4 missing")
    _upload(client, "partial.pdf", b"%PDF-1.4 partial")

    pipeline.delete_version_vectors("missing.pdf", 1)
    partial_pts = _points_for("partial.pdf", 1)
    rag._qdrant().delete(rag.COLLECTION, points_selector=PointIdsList(points=[partial_pts[0].id]))

    report = reconcile(dry_run=True)
    assert report.status == "inconsistent"
    assert len(report.missing_active_versions) == 1
    assert report.missing_active_versions[0]["doc_id"] == "missing.pdf"
    assert len(report.incomplete_active_versions) == 1
    assert report.incomplete_active_versions[0]["doc_id"] == "partial.pdf"
    assert report.incomplete_active_versions[0]["actual_chunks"] == 1


def test_b2_detects_and_repairs_unknown_and_dry_run_is_non_destructive():
    client = TestClient(main.app)
    _upload(client, "valid.pdf", b"%PDF-1.4 valid doc")

    # Inject orphan Qdrant point referencing an unknown doc/version
    db = rag._qdrant()
    orphan_id = str(uuid.uuid4())
    db.upsert(
        rag.COLLECTION,
        points=[
            PointStruct(
                id=orphan_id,
                vector=_unit_vec(),
                payload={"doc_id": "ghost.pdf", "version": 99, "chunk_id": "ghost-0", "text": "orphan"},
            )
        ],
    )

    dry_report = reconcile(dry_run=True)
    assert dry_report.status == "inconsistent"
    assert len(dry_report.orphan_qdrant_groups) == 1
    assert dry_report.orphan_qdrant_groups[0]["reason"] == "unknown_version"
    assert dry_report.repairs_applied == []
    assert len(_points_for("ghost.pdf", 99)) == 1

    # Apply repair and verify idempotency on repeat run
    repair_report = reconcile(dry_run=False)
    assert repair_report.status == "repaired"
    assert len(repair_report.repairs_applied) == 1
    assert _points_for("ghost.pdf", 99) == []
    assert len(_points_for("valid.pdf", 1)) == 2

    second_report = reconcile(dry_run=False)
    assert second_report.status == "clean"
    assert second_report.inconsistency_count == 0
    assert len(_points_for("valid.pdf", 1)) == 2


# --- Health Tests ---

def test_health_reports_accurate_counts_and_mismatch():
    client = TestClient(main.app)
    _upload(client, "a.pdf", b"%PDF-1.4 a")
    _upload(client, "b.pdf", b"%PDF-1.4 b")

    h1 = client.get("/health")
    assert h1.status_code == 200
    body = h1.json()
    assert body["status"] == "ok"
    assert body["registry_available"] is True
    assert body["qdrant_available"] is True
    assert body["registered_documents"] == 2
    assert body["active_versions"] == 2
    assert body["expected_active_chunks"] == 4
    assert body["actual_active_points"] == 4
    assert body["inconsistencies"] == 0
    assert body["reconciliation_status"] == "clean"

    # Remove 1 point and verify /health surfaces the inconsistency
    pts = _points_for("a.pdf", 1)
    rag._qdrant().delete(rag.COLLECTION, points_selector=PointIdsList(points=[pts[0].id]))
    h2 = client.get("/health").json()
    assert h2["expected_active_chunks"] == 4
    assert h2["actual_active_points"] == 3
    assert h2["active_index_consistent"] is False
    assert h2["active_version_mismatches"] == 1
    assert h2["inconsistencies"] == 1
    assert h2["reconciliation_status"] == "inconsistent"


def test_health_empty_registry_with_legacy_qdrant_is_inconsistent():
    db = rag._qdrant()
    db.create_collection(rag.COLLECTION, vectors_config=VectorParams(size=768, distance=Distance.COSINE))
    db.upsert(
        rag.COLLECTION,
        points=[
            PointStruct(id=str(uuid.uuid4()), vector=_unit_vec(), payload={"chunk_id": "old-0", "text": "legacy"}),
        ],
    )

    body = TestClient(main.app).get("/health").json()
    assert body["status"] == "ok"
    assert body["registered_documents"] == 0
    assert body["active_versions"] == 0
    assert body["legacy_points"] == 1
    assert body["orphan_points"] == 0
    assert body["total_qdrant_points"] == 1
    assert body["reconciliation_status"] == "inconsistent"
    assert body["inconsistencies"] >= 1
    # Legacy points are never automatically deleted
    assert db.count(rag.COLLECTION, exact=True).count == 1


def test_health_empty_registry_with_unknown_version_qdrant_is_inconsistent():
    db = rag._qdrant()
    db.create_collection(rag.COLLECTION, vectors_config=VectorParams(size=768, distance=Distance.COSINE))
    db.upsert(
        rag.COLLECTION,
        points=[
            PointStruct(
                id=str(uuid.uuid4()),
                vector=_unit_vec(),
                payload={"doc_id": "ghost.pdf", "version": 7, "chunk_id": "g-0", "text": "orphan"},
            ),
        ],
    )

    body = TestClient(main.app).get("/health").json()
    assert body["status"] == "ok"
    assert body["registered_documents"] == 0
    assert body["legacy_points"] == 0
    assert body["orphan_points"] == 1
    assert body["total_qdrant_points"] == 1
    assert body["reconciliation_status"] == "inconsistent"
    assert body["inconsistencies"] >= 1


def test_health_detects_offsetting_per_version_mismatches():
    client = TestClient(main.app)
    _upload(client, "a.pdf", b"%PDF-1.4 a")
    _upload(client, "b.pdf", b"%PDF-1.4 b")

    # Delete 1 point from a.pdf (1 instead of 2) and add 1 extra point to b.pdf (3 instead of 2)
    pts_a = _points_for("a.pdf", 1)
    rag._qdrant().delete(rag.COLLECTION, points_selector=PointIdsList(points=[pts_a[0].id]))
    rag._qdrant().upsert(
        rag.COLLECTION,
        points=[
            PointStruct(
                id=str(uuid.uuid4()),
                vector=_unit_vec(),
                payload={"doc_id": "b.pdf", "version": 1, "chunk_id": "extra-b", "text": "extra"},
            )
        ],
    )

    body = client.get("/health").json()
    # Aggregate counts appear equal (4 == 4), but per-version check catches both mismatches
    assert body["expected_active_chunks"] == 4
    assert body["actual_active_points"] == 4
    assert body["active_index_consistent"] is False
    assert body["active_version_mismatches"] == 2
    assert body["reconciliation_status"] == "inconsistent"
    assert body["inconsistencies"] == 2


def test_health_reports_degraded_when_storage_unavailable(monkeypatch):
    client = TestClient(main.app)

    orig_qdrant = rag._qdrant
    monkeypatch.setattr(rag, "_qdrant", lambda: (_ for _ in ()).throw(RuntimeError("qdrant down")))
    r_q = client.get("/health")
    assert r_q.status_code == 200
    assert r_q.json()["status"] == "degraded"
    assert r_q.json()["registry_available"] is True
    assert r_q.json()["qdrant_available"] is False
    assert r_q.json()["reconciliation_status"] == "unavailable"

    monkeypatch.setattr(rag, "_qdrant", orig_qdrant)
    monkeypatch.setattr(rag, "_registry", lambda: (_ for _ in ()).throw(RuntimeError("sqlite down")))
    r_sql = client.get("/health")
    assert r_sql.status_code == 200
    assert r_sql.json()["status"] == "degraded"
    assert r_sql.json()["registry_available"] is False
    assert r_sql.json()["qdrant_available"] is True
    assert r_sql.json()["reconciliation_status"] == "unavailable"
