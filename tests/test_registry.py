import hashlib
import sqlite3
import threading
import time
import unicodedata

import pytest

from app.registry import (
    _LIVE_INSTANCES,
    DocumentRegistry,
    InvalidFilenameError,
    InvalidInputError,
    RegistryError,
    canonical_doc_id,
    normalize_filename,
)


def _h(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def test_normalize_filename_valid_cases():
    assert normalize_filename("vpn.pdf") == "vpn.pdf"
    assert normalize_filename("  VPN  Guide.PDF ") == "VPN Guide.pdf"
    assert normalize_filename("IT_Policy.PDF") == "IT_Policy.pdf"
    assert normalize_filename("my.con.pdf") == "my.con.pdf"
    assert normalize_filename("policy.v2.pdf") == "policy.v2.pdf"

    decomposed = "cafe\u0301.pdf"
    assert normalize_filename(decomposed) == unicodedata.normalize("NFC", "café.pdf")


def test_canonical_doc_id_is_casefolded():
    assert canonical_doc_id("Policy.pdf") == "policy.pdf"
    assert canonical_doc_id("  POLICY.PDF  ") == "policy.pdf"


@pytest.mark.parametrize(
    "bad_name",
    [
        "",
        "   ",
        ".pdf",
        "   .pdf",
        "..",
        "../.pdf",
        "../../etc/policy.pdf",
        "docs/POLICY.PDF",
        r"C:\Users\hp\docs\IT_Policy.PDF",
        r"docs\policy.pdf",
        "report..pdf",
        "report.pdf.",
        "CON.pdf",
        "CON.backup.pdf",
        "nul.pdf",
        "nul.v2.pdf",
        "COM1.pdf",
        "COM1.backup.pdf",
        "LPT9.pdf",
        "LPT3.archive.pdf",
        "notes.txt",
        "report.pdf.exe",
        "bad\x00name.pdf",
        "bad\nname.pdf",
        "bad:name.pdf",
        "bad*name.pdf",
        "bad?name.pdf",
        "bad<name>.pdf",
        "bad|name.pdf",
    ],
)
def test_normalize_filename_rejects_invalid(bad_name):
    with pytest.raises(InvalidFilenameError):
        normalize_filename(bad_name)


def test_begin_and_activate_first_version(tmp_path):
    db_path = tmp_path / "registry.db"
    h1 = _h("hash1")
    with DocumentRegistry(db_path) as reg:
        res = reg.begin_version("VPN.pdf", h1.upper(), 1234, tmp_path / "hash1_VPN.pdf")
        assert res.is_duplicate is False
        assert res.active_version is None
        assert res.version.doc_id == "vpn.pdf"
        assert res.version.doc_hash == h1
        assert res.version.version == 1
        assert res.version.status == "pending"

        # Pending version is not yet active
        assert reg.get_active_version("vpn.pdf") is None
        assert reg.get_active_doc_hashes() == set()

        act = reg.activate_version("vpn.pdf", 1, chunk_count=5)
        assert act.superseded is None
        assert act.activated.status == "active"
        assert act.activated.chunk_count == 5
        assert act.activated.activated_at is not None

        active = reg.get_active_version("VPN.PDF")
        assert active is not None
        assert active.version == 1
        assert active.doc_hash == h1
        assert reg.get_active_doc_hashes() == {h1}
        assert reg.is_active_version("vpn.pdf", h1, version=1) is True


def test_duplicate_active_hash_is_detected(tmp_path):
    samehash = _h("samehash")
    with DocumentRegistry(tmp_path / "registry.db") as reg:
        r1 = reg.begin_version("a.pdf", samehash, 100, tmp_path / "1.pdf")
        reg.activate_version("a.pdf", r1.version.version, chunk_count=3)

        r2 = reg.begin_version("A.PDF", samehash, 100, tmp_path / "2.pdf")
        assert r2.is_duplicate is True
        assert r2.version.version == 1
        assert r2.active_version is not None
        assert r2.active_version.doc_hash == samehash
        assert len(reg.list_versions("a.pdf")) == 1


def test_version_replacement_supersedes_previous_active(tmp_path):
    h1, h2 = _h("hash_v1"), _h("hash_v2")
    with DocumentRegistry(tmp_path / "registry.db") as reg:
        v1 = reg.begin_version("policy.pdf", h1, 100, tmp_path / "v1.pdf").version
        reg.activate_version("policy.pdf", v1.version, chunk_count=4)

        begin_v2 = reg.begin_version("Policy.pdf", h2, 200, tmp_path / "v2.pdf")
        assert begin_v2.is_duplicate is False
        assert begin_v2.version.version == 2
        assert begin_v2.version.status == "pending"
        # v1 remains active until v2 is promoted
        assert reg.get_active_version("policy.pdf").doc_hash == h1

        act = reg.activate_version("policy.pdf", 2, chunk_count=7)
        assert act.activated.version == 2
        assert act.activated.status == "active"
        assert act.superseded is not None
        assert act.superseded.version == 1
        assert act.superseded.status == "superseded"

        assert reg.get_active_doc_hashes() == {h2}
        assert reg.is_active_version("policy.pdf", h1) is False
        assert reg.is_active_version("policy.pdf", h2, version=2) is True


def test_failed_replacement_keeps_existing_active_version(tmp_path):
    h1, h2 = _h("hash_v1"), _h("hash_v2")
    with DocumentRegistry(tmp_path / "registry.db") as reg:
        v1 = reg.begin_version("guide.pdf", h1, 100, tmp_path / "v1.pdf").version
        reg.activate_version("guide.pdf", v1.version, chunk_count=2)

        v2 = reg.begin_version("guide.pdf", h2, 150, tmp_path / "v2.pdf").version
        failed = reg.fail_version("guide.pdf", v2.version, "empty text")
        assert failed.status == "failed"
        assert failed.error_message == "empty text"

        active = reg.get_active_version("guide.pdf")
        assert active is not None
        assert active.version == 1
        assert active.doc_hash == h1

        # Re-uploading h2 after a prior failure is not treated as an active duplicate
        retry_v3 = reg.begin_version("guide.pdf", h2, 150, tmp_path / "v3.pdf")
        assert retry_v3.is_duplicate is False
        assert retry_v3.version.version == 3
        assert retry_v3.version.status == "pending"


def test_invalid_state_transitions_raise(tmp_path):
    h1 = _h("h1")
    with DocumentRegistry(tmp_path / "registry.db") as reg:
        v1 = reg.begin_version("doc.pdf", h1, 50, tmp_path / "v1.pdf").version
        with pytest.raises(ValueError):
            reg.activate_version("doc.pdf", v1.version, chunk_count=0)

        reg.activate_version("doc.pdf", v1.version, chunk_count=1)
        with pytest.raises(RegistryError):
            reg.activate_version("doc.pdf", v1.version, chunk_count=1)
        with pytest.raises(RegistryError):
            reg.fail_version("doc.pdf", v1.version, "too late")


def test_document_lock_serializes_same_document_across_threads(tmp_path):
    with DocumentRegistry(tmp_path / "registry.db") as reg:
        events: list[str] = []

        def worker(label: str, doc_hash: str):
            with reg.document_lock("Shared.pdf"):
                events.append(f"enter-{label}")
                res = reg.begin_version("Shared.pdf", doc_hash, 10, tmp_path / f"{label}.pdf")
                time.sleep(0.05)
                reg.activate_version("Shared.pdf", res.version.version, chunk_count=2)
                events.append(f"exit-{label}")

        t1 = threading.Thread(target=worker, args=("1", _h("h1")))
        t2 = threading.Thread(target=worker, args=("2", _h("h2")))
        t1.start()
        t2.start()
        t1.join()
        t2.join()

        # Must not interleave enter/exit for the same document
        assert events in (
            ["enter-1", "exit-1", "enter-2", "exit-2"],
            ["enter-2", "exit-2", "enter-1", "exit-1"],
        )
        versions = reg.list_versions("shared.pdf")
        assert [v.status for v in versions] == ["superseded", "active"]


@pytest.mark.parametrize("bad_hash", ["", "short", "g" * 64, "a" * 63, "a" * 65, 123])
def test_begin_version_rejects_invalid_sha256(tmp_path, bad_hash):
    with DocumentRegistry(tmp_path / "registry.db") as reg:
        with pytest.raises(InvalidInputError):
            reg.begin_version("doc.pdf", bad_hash, 100, tmp_path / "doc.pdf")


@pytest.mark.parametrize("bad_size", [0, -1, -999, True, False, "100"])
def test_begin_version_rejects_invalid_size(tmp_path, bad_size):
    with DocumentRegistry(tmp_path / "registry.db") as reg:
        with pytest.raises(InvalidInputError):
            reg.begin_version("doc.pdf", _h("ok"), bad_size, tmp_path / "doc.pdf")


def test_begin_version_rejects_empty_file_path(tmp_path):
    with DocumentRegistry(tmp_path / "registry.db") as reg:
        with pytest.raises(InvalidInputError):
            reg.begin_version("doc.pdf", _h("ok"), 100, "   ")


def test_database_reopening_persists_state_and_allows_replacement(tmp_path):
    db_path = tmp_path / "registry.db"
    h1, h2 = _h("v1"), _h("v2")

    with DocumentRegistry(db_path) as reg1:
        r1 = reg1.begin_version("manual.pdf", h1, 500, tmp_path / "v1.pdf")
        reg1.activate_version("manual.pdf", r1.version.version, chunk_count=4)

    with DocumentRegistry(db_path) as reg2:
        active = reg2.get_active_version("manual.pdf")
        assert active is not None
        assert active.version == 1
        assert active.doc_hash == h1

        r2 = reg2.begin_version("manual.pdf", h2, 600, tmp_path / "v2.pdf")
        assert r2.version.version == 2
        act = reg2.activate_version("manual.pdf", 2, chunk_count=6)
        assert act.activated.version == 2
        assert act.superseded is not None and act.superseded.version == 1
        assert [v.status for v in reg2.list_versions("manual.pdf")] == ["superseded", "active"]


def test_partial_unique_index_enforces_single_active_version(tmp_path):
    with DocumentRegistry(tmp_path / "registry.db") as reg:
        v1 = reg.begin_version("doc.pdf", _h("v1"), 100, tmp_path / "v1.pdf").version
        reg.activate_version("doc.pdf", v1.version, chunk_count=2)
        v2 = reg.begin_version("doc.pdf", _h("v2"), 100, tmp_path / "v2.pdf").version

        with pytest.raises(sqlite3.IntegrityError):
            with reg._conn:
                reg._conn.execute(
                    "UPDATE document_versions SET status = 'active' WHERE doc_id = ? AND version = ?",
                    ("doc.pdf", v2.version),
                )


def test_older_pending_version_cannot_supersede_newer_active_version(tmp_path):
    with DocumentRegistry(tmp_path / "registry.db") as reg:
        v1 = reg.begin_version("doc.pdf", _h("v1"), 100, tmp_path / "v1.pdf").version
        v2 = reg.begin_version("doc.pdf", _h("v2"), 120, tmp_path / "v2.pdf").version
        reg.activate_version("doc.pdf", v2.version, chunk_count=3)

        with pytest.raises(RegistryError, match="stale version"):
            reg.activate_version("doc.pdf", v1.version, chunk_count=2)

        assert reg.get_active_version("doc.pdf").version == 2


def test_concurrent_duplicate_and_distinct_documents(tmp_path):
    with DocumentRegistry(tmp_path / "registry.db") as reg:
        same_hash = _h("identical")
        dup_flags: list[bool] = []
        guard = threading.Lock()

        def upload_same(idx: int):
            with reg.document_lock("dup.pdf"):
                res = reg.begin_version("dup.pdf", same_hash, 100, tmp_path / f"dup_{idx}.pdf")
                if not res.is_duplicate:
                    time.sleep(0.03)
                    reg.activate_version("dup.pdf", res.version.version, chunk_count=2)
                with guard:
                    dup_flags.append(res.is_duplicate)

        def upload_other():
            with reg.document_lock("other.pdf"):
                res = reg.begin_version("other.pdf", same_hash, 100, tmp_path / "other.pdf")
                reg.activate_version("other.pdf", res.version.version, chunk_count=2)

        threads = [
            threading.Thread(target=upload_same, args=(1,)),
            threading.Thread(target=upload_same, args=(2,)),
            threading.Thread(target=upload_other),
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert sorted(dup_flags) == [False, True]
        assert len(reg.list_versions("dup.pdf")) == 1
        assert len(reg.get_active_versions()) == 2


def test_startup_recovery_helpers_identify_and_fail_pending_versions(tmp_path):
    db_path = tmp_path / "registry.db"
    with DocumentRegistry(db_path) as reg1:
        v1 = reg1.begin_version("a.pdf", _h("a1"), 100, tmp_path / "a1.pdf").version
        reg1.activate_version("a.pdf", v1.version, chunk_count=3)
        v2 = reg1.begin_version("a.pdf", _h("a2"), 120, tmp_path / "a2.pdf").version
        b1 = reg1.begin_version("b.pdf", _h("b1"), 80, tmp_path / "b1.pdf").version

    # Simulate process restart on a fresh DocumentRegistry instance before any uploads start
    with DocumentRegistry(db_path) as reg2:
        pending = reg2.get_pending_versions()
        assert [(p.doc_id, p.version) for p in pending] == [("a.pdf", v2.version), ("b.pdf", b1.version)]

        failed = reg2.fail_stale_pending_versions("process crashed")
        assert [(f.doc_id, f.version, f.status) for f in failed] == [
            ("a.pdf", v2.version, "failed"),
            ("b.pdf", b1.version, "failed"),
        ]
        assert reg2.get_pending_versions() == []
        # Active version remains untouched and idempotent re-run before uploads returns empty list
        assert reg2.get_active_version("a.pdf").version == 1
        assert reg2.fail_stale_pending_versions() == []


def test_fail_stale_pending_versions_rejects_call_after_uploads_start(tmp_path):
    db_path = tmp_path / "registry.db"
    with DocumentRegistry(db_path) as reg:
        reg.begin_version("a.pdf", _h("a1"), 100, tmp_path / "a1.pdf")
        with pytest.raises(RegistryError, match="startup-only"):
            reg.fail_stale_pending_versions()

    with DocumentRegistry(db_path) as reg2:
        with reg2.document_lock("b.pdf"):
            with pytest.raises(RegistryError, match="document locks are held"):
                reg2.fail_stale_pending_versions()


def _create_previous_schema_db(db_path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE documents (
            doc_id TEXT PRIMARY KEY,
            display_name TEXT NOT NULL,
            active_version INTEGER,
            active_doc_hash TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );

        CREATE TABLE document_versions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
            version INTEGER NOT NULL,
            filename TEXT NOT NULL,
            doc_hash TEXT NOT NULL,
            size_bytes INTEGER NOT NULL,
            file_path TEXT NOT NULL,
            chunk_count INTEGER,
            status TEXT NOT NULL CHECK (status IN ('pending', 'active', 'superseded', 'failed')),
            error_message TEXT,
            created_at TEXT NOT NULL,
            activated_at TEXT,
            UNIQUE (doc_id, version)
        );

        CREATE INDEX idx_document_versions_doc_status
            ON document_versions(doc_id, status);
        CREATE INDEX idx_document_versions_hash
            ON document_versions(doc_hash);
        """
    )
    return conn


def test_previous_schema_without_conflicts_migrates_safely(tmp_path):
    db_path = tmp_path / "legacy_ok.db"
    h1, h2 = _h("v1"), _h("v2")
    conn = _create_previous_schema_db(db_path)
    with conn:
        conn.execute(
            "INSERT INTO documents VALUES (?, ?, ?, ?, ?, ?)",
            ("policy.pdf", "policy.pdf", 2, h2, "2026-01-01T00:00:00Z", "2026-01-02T00:00:00Z"),
        )
        conn.execute(
            "INSERT INTO document_versions (doc_id, version, filename, doc_hash, size_bytes, file_path, chunk_count, status, error_message, created_at, activated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            ("policy.pdf", 1, "policy.pdf", h1, 100, "v1.pdf", 3, "superseded", None, "2026-01-01T00:00:00Z", "2026-01-01T00:00:01Z"),
        )
        conn.execute(
            "INSERT INTO document_versions (doc_id, version, filename, doc_hash, size_bytes, file_path, chunk_count, status, error_message, created_at, activated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            ("policy.pdf", 2, "policy.pdf", h2, 120, "v2.pdf", 4, "active", None, "2026-01-02T00:00:00Z", "2026-01-02T00:00:01Z"),
        )
    conn.close()

    with DocumentRegistry(db_path) as reg:
        active = reg.get_active_version("policy.pdf")
        assert active is not None
        assert active.version == 2
        assert active.doc_hash == h2
        # Partial unique index is now enforced
        with pytest.raises(sqlite3.IntegrityError):
            with reg._conn:
                reg._conn.execute(
                    "UPDATE document_versions SET status = 'active' WHERE doc_id = ? AND version = 1",
                    ("policy.pdf",),
                )


def test_previous_schema_with_multiple_active_versions_fails_safely(tmp_path):
    db_path = tmp_path / "legacy_conflict.db"
    h1, h2 = _h("v1"), _h("v2")
    conn = _create_previous_schema_db(db_path)
    with conn:
        conn.execute(
            "INSERT INTO documents VALUES (?, ?, ?, ?, ?, ?)",
            ("policy.pdf", "policy.pdf", 2, h2, "2026-01-01T00:00:00Z", "2026-01-02T00:00:00Z"),
        )
        for ver, doc_hash in [(1, h1), (2, h2)]:
            conn.execute(
                "INSERT INTO document_versions (doc_id, version, filename, doc_hash, size_bytes, file_path, chunk_count, status, error_message, created_at, activated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                ("policy.pdf", ver, "policy.pdf", doc_hash, 100, f"v{ver}.pdf", 3, "active", None, "2026-01-01T00:00:00Z", "2026-01-01T00:00:01Z"),
            )
    conn.close()

    with pytest.raises(RegistryError, match="multiple active versions"):
        DocumentRegistry(db_path)

    # Confirm no existing records were silently deleted or superseded
    verify_conn = sqlite3.connect(str(db_path))
    rows = verify_conn.execute(
        "SELECT version, status FROM document_versions WHERE doc_id = 'policy.pdf' ORDER BY version"
    ).fetchall()
    verify_conn.close()
    assert rows == [(1, "active"), (2, "active")]


def test_activate_version_rolls_back_atomically_on_db_error(tmp_path):
    h1, h2 = _h("v1"), _h("v2")
    with DocumentRegistry(tmp_path / "registry.db") as reg:
        v1 = reg.begin_version("doc.pdf", h1, 100, tmp_path / "v1.pdf").version
        reg.activate_version("doc.pdf", v1.version, chunk_count=2)
        v2 = reg.begin_version("doc.pdf", h2, 200, tmp_path / "v2.pdf").version

        # Force an abort when updating documents table inside activate_version's transaction
        reg._conn.execute(
            """
            CREATE TRIGGER abort_docs_update
            BEFORE UPDATE ON documents
            BEGIN
                SELECT RAISE(ABORT, 'simulated failure');
            END;
            """
        )

        with pytest.raises(sqlite3.DatabaseError, match="simulated failure"):
            reg.activate_version("doc.pdf", v2.version, chunk_count=5)

        reg._conn.execute("DROP TRIGGER abort_docs_update")

        # Verify full rollback: v1 is still active, v2 is still pending, documents untouched
        versions = reg.list_versions("doc.pdf")
        assert [(v.version, v.status) for v in versions] == [(1, "active"), (2, "pending")]
        doc_row = reg._conn.execute(
            "SELECT active_version, active_doc_hash FROM documents WHERE doc_id = ?",
            ("doc.pdf",),
        ).fetchone()
        assert doc_row["active_version"] == 1
        assert doc_row["active_doc_hash"] == h1


def test_two_instances_block_recovery_until_previous_closes(tmp_path):
    db_path = tmp_path / "registry.db"
    reg_a = DocumentRegistry(db_path)
    reg_b = DocumentRegistry(db_path)
    try:
        v1 = reg_a.begin_version("vpn.pdf", _h("v1"), 100, tmp_path / "v1.pdf").version
        assert v1.status == "pending"

        # Instance B cannot run startup recovery while Instance A is open
        with pytest.raises(RegistryError, match="another DocumentRegistry instance is open"):
            reg_b.fail_stale_pending_versions()

        # Instance A's pending upload remains pending and can still be activated
        assert [v.status for v in reg_a.list_versions("vpn.pdf")] == ["pending"]
        act = reg_a.activate_version("vpn.pdf", v1.version, chunk_count=3)
        assert act.activated.status == "active"

        # Create a second pending upload on Instance A, then close Instance A
        v2 = reg_a.begin_version("vpn.pdf", _h("v2"), 200, tmp_path / "v2.pdf").version
        assert v2.status == "pending"
        reg_a.close()

        # Now Instance B is the sole live instance and recovery succeeds
        failed = reg_b.fail_stale_pending_versions("recovered after A closed")
        assert [(f.doc_id, f.version, f.status) for f in failed] == [("vpn.pdf", 2, "failed")]
        assert reg_b.get_active_version("vpn.pdf").version == 1
    finally:
        reg_a.close()
        reg_b.close()


def test_shared_document_locks_serialize_across_instances(tmp_path):
    db_path = tmp_path / "registry.db"
    events: list[str] = []

    with DocumentRegistry(db_path) as reg_a, DocumentRegistry(db_path) as reg_b:
        def worker(reg: DocumentRegistry, label: str, doc_hash: str):
            with reg.document_lock("Shared.pdf"):
                events.append(f"enter-{label}")
                res = reg.begin_version("Shared.pdf", doc_hash, 100, tmp_path / f"{label}.pdf")
                time.sleep(0.05)
                reg.activate_version("Shared.pdf", res.version.version, chunk_count=2)
                events.append(f"exit-{label}")

        t1 = threading.Thread(target=worker, args=(reg_a, "A", _h("a")))
        t2 = threading.Thread(target=worker, args=(reg_b, "B", _h("b")))
        t1.start()
        t2.start()
        t1.join()
        t2.join()

        assert events in (
            ["enter-A", "exit-A", "enter-B", "exit-B"],
            ["enter-B", "exit-B", "enter-A", "exit-A"],
        )
        assert [v.status for v in reg_a.list_versions("shared.pdf")] == ["superseded", "active"]


def test_failed_init_does_not_leave_stale_live_instance_and_repeated_close_is_safe(tmp_path):
    db_path = tmp_path / "conflict.db"
    conn = _create_previous_schema_db(db_path)
    with conn:
        conn.execute(
            "INSERT INTO documents VALUES (?, ?, ?, ?, ?, ?)",
            ("doc.pdf", "doc.pdf", 2, _h("v2"), "2026-01-01T00:00:00Z", "2026-01-02T00:00:00Z"),
        )
        for ver, h in [(1, _h("v1")), (2, _h("v2"))]:
            conn.execute(
                "INSERT INTO document_versions (doc_id, version, filename, doc_hash, size_bytes, file_path, chunk_count, status, error_message, created_at, activated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                ("doc.pdf", ver, "doc.pdf", h, 100, f"v{ver}.pdf", 3, "active", None, "2026-01-01T00:00:00Z", "2026-01-01T00:00:01Z"),
            )
    conn.close()

    with pytest.raises(RegistryError, match="multiple active versions"):
        DocumentRegistry(db_path)

    assert db_path.resolve() not in _LIVE_INSTANCES

    # Repeated close() on a valid instance is safe and unregisters cleanly
    ok_path = tmp_path / "ok.db"
    reg = DocumentRegistry(ok_path)
    assert ok_path.resolve() in _LIVE_INSTANCES
    reg.close()
    reg.close()
    assert ok_path.resolve() not in _LIVE_INSTANCES


def test_failed_close_does_not_unregister_instance(tmp_path):
    db_path = tmp_path / "close_fail.db"
    reg = DocumentRegistry(db_path)
    real_conn = reg._conn

    class FailingConn:
        def close(self):
            raise RuntimeError("close failed")

    reg._conn = FailingConn()  # type: ignore[assignment]
    with pytest.raises(RuntimeError, match="close failed"):
        reg.close()

    assert db_path.resolve() in _LIVE_INSTANCES

    reg._conn = real_conn
    reg.close()
    assert db_path.resolve() not in _LIVE_INSTANCES


def test_concurrent_document_lock_and_close_do_not_deadlock(tmp_path):
    db_path = tmp_path / "concurrent_close.db"
    errors: list[BaseException] = []

    for _ in range(10):
        reg_a = DocumentRegistry(db_path)
        reg_b = DocumentRegistry(db_path)
        barrier = threading.Barrier(3)

        def lock_worker(reg: DocumentRegistry, name: str):
            try:
                barrier.wait(timeout=2.0)
                for _ in range(20):
                    try:
                        with reg.document_lock(name):
                            pass
                    except RegistryError:
                        # Expected once reg.close() has started
                        break
            except BaseException as exc:  # pragma: no cover - captured for assertion
                errors.append(exc)

        def close_worker(reg: DocumentRegistry):
            try:
                barrier.wait(timeout=2.0)
                reg.close()
                reg.close()
            except BaseException as exc:  # pragma: no cover - captured for assertion
                errors.append(exc)

        t1 = threading.Thread(target=lock_worker, args=(reg_a, "doc.pdf"))
        t2 = threading.Thread(target=lock_worker, args=(reg_b, "doc.pdf"))
        t3 = threading.Thread(target=close_worker, args=(reg_a,))
        t1.start()
        t2.start()
        t3.start()
        for t in (t1, t2, t3):
            t.join(timeout=5.0)
            assert not t.is_alive(), "Thread deadlocked during concurrent document_lock and close"

        reg_b.close()
        assert errors == []


def test_close_waits_for_active_document_lock_and_lifecycle_completes(tmp_path):
    db_path = tmp_path / "close_wait.db"
    h1 = _h("v1")
    reg = DocumentRegistry(db_path)

    lock_acquired = threading.Event()
    allow_upload = threading.Event()
    close_finished = threading.Event()
    upload_errors: list[BaseException] = []

    def uploader():
        try:
            with reg.document_lock("doc.pdf"):
                lock_acquired.set()
                assert allow_upload.wait(timeout=2.0)
                res = reg.begin_version("doc.pdf", h1, 123, tmp_path / "v1.pdf")
                act = reg.activate_version("doc.pdf", res.version.version, chunk_count=4)
                assert act.activated.status == "active"
        except BaseException as exc:  # pragma: no cover
            upload_errors.append(exc)

    def closer():
        assert lock_acquired.wait(timeout=2.0)
        reg.close()
        close_finished.set()

    t_up = threading.Thread(target=uploader)
    t_close = threading.Thread(target=closer)
    t_up.start()
    t_close.start()

    assert lock_acquired.wait(timeout=2.0)
    # Give closer time to enter reg.close() and block on active document_lock
    time.sleep(0.05)
    assert not close_finished.is_set()

    # Resume uploader; begin_version + activate_version must succeed before close completes
    allow_upload.set()
    t_up.join(timeout=5.0)
    t_close.join(timeout=5.0)

    assert not t_up.is_alive()
    assert not t_close.is_alive()
    assert upload_errors == []
    assert close_finished.is_set()
    assert db_path.resolve() not in _LIVE_INSTANCES

    with DocumentRegistry(db_path) as verify_reg:
        assert verify_reg.is_active_version("doc.pdf", h1, version=1) is True


def test_close_inside_document_lock_raises_instead_of_deadlocking(tmp_path):
    db_path = tmp_path / "same_thread_close.db"
    h1 = _h("v1")
    reg = DocumentRegistry(db_path)
    try:
        with reg.document_lock("doc.pdf"):
            with pytest.raises(RegistryError, match="same thread"):
                reg.close()
            # Registry remains open and usable after the rejected close()
            res = reg.begin_version("doc.pdf", h1, 100, tmp_path / "v1.pdf")
            reg.activate_version("doc.pdf", res.version.version, chunk_count=2)
    finally:
        reg.close()

    assert db_path.resolve() not in _LIVE_INSTANCES
    with DocumentRegistry(db_path) as verify_reg:
        assert verify_reg.is_active_version("doc.pdf", h1, version=1) is True
