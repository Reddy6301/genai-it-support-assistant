"""Authoritative SQLite-backed document-version registry for JIRA-103.

Provides:
- Safe filename validation and canonical document ID normalization.
- Thread-safe, single-process synchronization using Python's standard library.
- Atomic version lifecycle transitions (pending -> active / failed, active -> superseded).
"""

from __future__ import annotations

import logging
import re
import sqlite3
import threading
import unicodedata
import weakref
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

log = logging.getLogger(__name__)

DEFAULT_REGISTRY_PATH = Path("data/registry.db")

_INVALID_FILENAME_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_WHITESPACE_RUNS = re.compile(r"\s+")
_SHA256_HEX = re.compile(r"^[0-9a-fA-F]{64}$")
_WINDOWS_RESERVED_NAMES = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)

VALID_STATUSES = frozenset({"pending", "active", "superseded", "failed"})

_REGISTRY_GUARD = threading.RLock()
_LIVE_INSTANCES: dict[Path, weakref.WeakSet["DocumentRegistry"]] = {}
_DOC_LOCKS: dict[Path, dict[str, threading.Lock]] = {}


class RegistryError(Exception):
    """Base exception for document registry errors."""


class InvalidFilenameError(RegistryError, ValueError):
    """Raised when an uploaded filename fails validation or normalization."""


class InvalidInputError(RegistryError, ValueError):
    """Raised when registry metadata (hash, size, path) fails validation."""


@dataclass(frozen=True)
class DocumentVersion:
    """Immutable snapshot of a single document version record."""

    doc_id: str
    version: int
    filename: str
    doc_hash: str
    size_bytes: int
    file_path: str
    chunk_count: int | None
    status: str
    error_message: str | None
    created_at: str
    activated_at: str | None


@dataclass(frozen=True)
class BeginVersionResult:
    """Result of registering an incoming document upload."""

    is_duplicate: bool
    version: DocumentVersion
    active_version: DocumentVersion | None


@dataclass(frozen=True)
class ActivationResult:
    """Result of promoting a pending version to active."""

    activated: DocumentVersion
    superseded: DocumentVersion | None


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def normalize_filename(filename: str) -> str:
    """Validate and normalize an uploaded PDF filename.

    Rejects any directory separators (`/` or `\\`), traversal segments, control
    characters, invalid Windows filesystem characters, Windows reserved device
    names, empty stems, trailing dots, or non-PDF extensions. Normalizes Unicode
    to NFC and collapses whitespace runs while preserving stem casing.
    """
    if not isinstance(filename, str):
        raise InvalidFilenameError("Filename must be a string")

    if "\x00" in filename or any(ord(ch) < 32 for ch in filename):
        raise InvalidFilenameError("Filename contains invalid control characters")

    if "/" in filename or "\\" in filename:
        raise InvalidFilenameError("Filename must not contain directory separators")

    basename = unicodedata.normalize("NFC", filename)
    basename = _WHITESPACE_RUNS.sub(" ", basename).strip()

    if not basename or basename in {".", ".."}:
        raise InvalidFilenameError("Filename cannot be empty or a traversal segment")

    if basename.endswith("."):
        raise InvalidFilenameError("Filename cannot end with a dot")

    if _INVALID_FILENAME_CHARS.search(basename):
        raise InvalidFilenameError("Filename contains disallowed characters")

    if not basename.lower().endswith(".pdf"):
        raise InvalidFilenameError("Only PDF files are allowed")

    stem = basename[:-4].strip()
    if not stem or stem in {".", ".."} or stem.endswith("."):
        raise InvalidFilenameError("Only named PDF files are allowed")

    if stem.split(".", 1)[0].strip().upper() in _WINDOWS_RESERVED_NAMES:
        raise InvalidFilenameError("Filename uses a reserved Windows device name")

    # Canonicalize extension casing while preserving stem casing for display.
    return f"{stem}.pdf"


def _validate_sha256(doc_hash: str) -> str:
    if not isinstance(doc_hash, str):
        raise InvalidInputError("doc_hash must be a 64-character SHA-256 hex string")
    cleaned = doc_hash.strip()
    if not _SHA256_HEX.fullmatch(cleaned):
        raise InvalidInputError("doc_hash must be a 64-character SHA-256 hex string")
    return cleaned.lower()


def _validate_size_bytes(size_bytes: int) -> int:
    if isinstance(size_bytes, bool) or not isinstance(size_bytes, int) or size_bytes <= 0:
        raise InvalidInputError("size_bytes must be a positive integer")
    return size_bytes


def _validate_file_path(file_path: str | Path) -> str:
    if not isinstance(file_path, (str, Path)):
        raise InvalidInputError("file_path must be a string or Path")
    stored = str(file_path).strip()
    if not stored:
        raise InvalidInputError("file_path cannot be empty")
    return stored


def canonical_doc_id(filename: str) -> str:
    """Return the canonical lowercase document identifier for a filename."""
    normalized = normalize_filename(filename)
    return normalized.casefold()


class DocumentRegistry:
    """SQLite-backed authoritative registry for document versions.

    Integration contract: callers performing document replacement must hold
    `document_lock(filename)` across the entire lifecycle (`begin_version` ->
    indexing -> `activate_version` or `fail_version`).
    """

    def __init__(self, db_path: str | Path = DEFAULT_REGISTRY_PATH) -> None:
        self.db_path = Path(db_path)
        self._resolved_db_path = self.db_path.resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._active_ops_cond = threading.Condition(self._lock)
        self._active_document_locks = 0
        self._thread_document_locks: dict[int, int] = {}
        self._closing = False
        self._operations_started = False
        with _REGISTRY_GUARD:
            self._conn = sqlite3.connect(
                str(self.db_path),
                check_same_thread=False,
                timeout=30.0,
                isolation_level="IMMEDIATE",
            )
            self._conn.row_factory = sqlite3.Row
            try:
                self._init_schema()
            except Exception:
                self.close()
                raise
            live = _LIVE_INSTANCES.setdefault(self._resolved_db_path, weakref.WeakSet())
            live.add(self)

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA foreign_keys=ON;")
            self._conn.execute("PRAGMA busy_timeout=5000;")
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    doc_id TEXT PRIMARY KEY,
                    display_name TEXT NOT NULL,
                    active_version INTEGER,
                    active_doc_hash TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS document_versions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
                    version INTEGER NOT NULL,
                    filename TEXT NOT NULL,
                    doc_hash TEXT NOT NULL CHECK (length(doc_hash) = 64),
                    size_bytes INTEGER NOT NULL CHECK (size_bytes > 0),
                    file_path TEXT NOT NULL,
                    chunk_count INTEGER,
                    status TEXT NOT NULL CHECK (status IN ('pending', 'active', 'superseded', 'failed')),
                    error_message TEXT,
                    created_at TEXT NOT NULL,
                    activated_at TEXT,
                    UNIQUE (doc_id, version)
                );

                CREATE INDEX IF NOT EXISTS idx_document_versions_doc_status
                    ON document_versions(doc_id, status);

                CREATE INDEX IF NOT EXISTS idx_document_versions_status_created
                    ON document_versions(status, created_at);

                CREATE INDEX IF NOT EXISTS idx_document_versions_hash
                    ON document_versions(doc_hash);
                """
            )
            dup_rows = self._conn.execute(
                """
                SELECT doc_id, COUNT(*) AS cnt
                FROM document_versions
                WHERE status = 'active'
                GROUP BY doc_id
                HAVING cnt > 1
                ORDER BY doc_id ASC
                """
            ).fetchall()
            if dup_rows:
                conflicts = ", ".join(f"{r['doc_id']} ({r['cnt']} active)" for r in dup_rows)
                raise RegistryError(
                    "Cannot enforce single active version invariant; existing database has multiple "
                    f"active versions for: {conflicts}. Inspect and resolve manually before restarting."
                )
            self._conn.execute(
                """
                CREATE UNIQUE INDEX IF NOT EXISTS uq_document_versions_one_active
                    ON document_versions(doc_id)
                    WHERE status = 'active';
                """
            )
            self._conn.commit()

    def close(self) -> None:
        """Close the underlying SQLite connection after active document lifecycles finish."""
        tid = threading.get_ident()
        with _REGISTRY_GUARD:
            with self._lock:
                if self._thread_document_locks.get(tid, 0) > 0:
                    raise RegistryError(
                        "Cannot call close() from inside an active document_lock() on the same thread"
                    )
                if self._conn is None:
                    live = _LIVE_INSTANCES.get(self._resolved_db_path)
                    if live is not None:
                        live.discard(self)
                        if not live:
                            _LIVE_INSTANCES.pop(self._resolved_db_path, None)
                    return
                self._closing = True

        with self._lock:
            while self._active_document_locks > 0:
                self._active_ops_cond.wait()

        with _REGISTRY_GUARD:
            with self._lock:
                if self._conn is not None:
                    try:
                        self._conn.close()
                    except Exception:
                        self._closing = False
                        raise
                    self._conn = None  # type: ignore[assignment]
            live = _LIVE_INSTANCES.get(self._resolved_db_path)
            if live is not None:
                live.discard(self)
                if not live:
                    _LIVE_INSTANCES.pop(self._resolved_db_path, None)

    def __enter__(self) -> "DocumentRegistry":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def _get_doc_lock(self, doc_id: str) -> threading.Lock:
        with _REGISTRY_GUARD:
            doc_locks = _DOC_LOCKS.setdefault(self._resolved_db_path, {})
            lock = doc_locks.get(doc_id)
            if lock is None:
                lock = threading.Lock()
                doc_locks[doc_id] = lock
            return lock

    def _release_active_doc_lock_tracking(self, tid: int) -> None:
        with self._lock:
            self._active_document_locks -= 1
            remaining = self._thread_document_locks.get(tid, 0) - 1
            if remaining > 0:
                self._thread_document_locks[tid] = remaining
            else:
                self._thread_document_locks.pop(tid, None)
            self._active_ops_cond.notify_all()

    @contextmanager
    def document_lock(self, filename_or_doc_id: str) -> Iterator[str]:
        """Serialize operations for the same logical document across instances in this process."""
        doc_id = canonical_doc_id(filename_or_doc_id)
        tid = threading.get_ident()
        with _REGISTRY_GUARD:
            with self._lock:
                if self._closing or self._conn is None:
                    raise RegistryError("DocumentRegistry is closed or closing")
                self._operations_started = True
                self._active_document_locks += 1
                self._thread_document_locks[tid] = self._thread_document_locks.get(tid, 0) + 1
            lock = self._get_doc_lock(doc_id)
        try:
            lock.acquire()
        except BaseException:
            self._release_active_doc_lock_tracking(tid)
            raise
        try:
            yield doc_id
        finally:
            lock.release()
            self._release_active_doc_lock_tracking(tid)

    @staticmethod
    def _row_to_version(row: sqlite3.Row) -> DocumentVersion:
        return DocumentVersion(
            doc_id=row["doc_id"],
            version=row["version"],
            filename=row["filename"],
            doc_hash=row["doc_hash"],
            size_bytes=row["size_bytes"],
            file_path=row["file_path"],
            chunk_count=row["chunk_count"],
            status=row["status"],
            error_message=row["error_message"],
            created_at=row["created_at"],
            activated_at=row["activated_at"],
        )

    def _fetch_active_version_locked(self, doc_id: str) -> DocumentVersion | None:
        row = self._conn.execute(
            """
            SELECT *
            FROM document_versions
            WHERE doc_id = ? AND status = 'active'
            ORDER BY version DESC
            LIMIT 1
            """,
            (doc_id,),
        ).fetchone()
        return self._row_to_version(row) if row is not None else None

    def _fetch_version_locked(self, doc_id: str, version: int) -> DocumentVersion | None:
        row = self._conn.execute(
            """
            SELECT *
            FROM document_versions
            WHERE doc_id = ? AND version = ?
            """,
            (doc_id, version),
        ).fetchone()
        return self._row_to_version(row) if row is not None else None

    def begin_version(
        self,
        filename: str,
        doc_hash: str,
        size_bytes: int,
        file_path: str | Path,
        *,
        allow_repair: bool = False,
    ) -> BeginVersionResult:
        """Register an upload as a pending version or return an active duplicate.

        Callers must hold `document_lock(filename)` across the full replacement lifecycle.
        When `allow_repair=True`, an identical active hash still creates a new pending
        version so missing or incomplete Qdrant vectors can be safely repaired.
        """
        safe_name = normalize_filename(filename)
        doc_id = safe_name.casefold()
        normalized_hash = _validate_sha256(doc_hash)
        validated_size = _validate_size_bytes(size_bytes)
        stored_path = _validate_file_path(file_path)
        now = _utc_now()

        with self._lock:
            self._operations_started = True
            active = self._fetch_active_version_locked(doc_id)
            if not allow_repair and active is not None and active.doc_hash == normalized_hash:
                return BeginVersionResult(
                    is_duplicate=True,
                    version=active,
                    active_version=active,
                )

            with self._conn:
                existing_doc = self._conn.execute(
                    "SELECT doc_id FROM documents WHERE doc_id = ?",
                    (doc_id,),
                ).fetchone()
                if existing_doc is None:
                    self._conn.execute(
                        """
                        INSERT INTO documents (
                            doc_id, display_name, active_version, active_doc_hash, created_at, updated_at
                        ) VALUES (?, ?, NULL, NULL, ?, ?)
                        """,
                        (doc_id, safe_name, now, now),
                    )
                else:
                    self._conn.execute(
                        "UPDATE documents SET display_name = ?, updated_at = ? WHERE doc_id = ?",
                        (safe_name, now, doc_id),
                    )

                max_row = self._conn.execute(
                    "SELECT COALESCE(MAX(version), 0) AS max_ver FROM document_versions WHERE doc_id = ?",
                    (doc_id,),
                ).fetchone()
                next_version = int(max_row["max_ver"]) + 1

                self._conn.execute(
                    """
                    INSERT INTO document_versions (
                        doc_id, version, filename, doc_hash, size_bytes, file_path,
                        chunk_count, status, error_message, created_at, activated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, NULL, 'pending', NULL, ?, NULL)
                    """,
                    (doc_id, next_version, safe_name, normalized_hash, validated_size, stored_path, now),
                )

            pending = self._fetch_version_locked(doc_id, next_version)
            assert pending is not None
            return BeginVersionResult(
                is_duplicate=False,
                version=pending,
                active_version=active,
            )

    def activate_version(
        self,
        doc_id_or_filename: str,
        version: int,
        chunk_count: int,
    ) -> ActivationResult:
        """Promote a pending version to active and supersede any prior active version."""
        if chunk_count <= 0:
            raise ValueError("chunk_count must be positive to activate a version")

        doc_id = canonical_doc_id(doc_id_or_filename)
        now = _utc_now()

        with self._lock:
            self._operations_started = True
            target = self._fetch_version_locked(doc_id, version)
            if target is None:
                raise RegistryError(f"Version {version} not found for document '{doc_id}'")
            if target.status != "pending":
                raise RegistryError(
                    f"Cannot activate version {version} for '{doc_id}' with status '{target.status}'"
                )

            prior_active = self._fetch_active_version_locked(doc_id)
            if prior_active is not None and version <= prior_active.version:
                raise RegistryError(
                    f"Cannot activate stale version {version} for '{doc_id}' "
                    f"when version {prior_active.version} is already active"
                )

            with self._conn:
                if prior_active is not None:
                    self._conn.execute(
                        """
                        UPDATE document_versions
                        SET status = 'superseded'
                        WHERE doc_id = ? AND status = 'active'
                        """,
                        (doc_id,),
                    )

                self._conn.execute(
                    """
                    UPDATE document_versions
                    SET status = 'active', chunk_count = ?, activated_at = ?, error_message = NULL
                    WHERE doc_id = ? AND version = ?
                    """,
                    (chunk_count, now, doc_id, version),
                )

                self._conn.execute(
                    """
                    UPDATE documents
                    SET display_name = ?, active_version = ?, active_doc_hash = ?, updated_at = ?
                    WHERE doc_id = ?
                    """,
                    (target.filename, version, target.doc_hash, now, doc_id),
                )

            activated = self._fetch_version_locked(doc_id, version)
            assert activated is not None
            superseded = (
                self._fetch_version_locked(doc_id, prior_active.version)
                if prior_active is not None
                else None
            )
            return ActivationResult(activated=activated, superseded=superseded)

    def fail_version(
        self,
        doc_id_or_filename: str,
        version: int,
        error_message: str = "",
    ) -> DocumentVersion:
        """Mark a pending version as failed without disturbing any active version."""
        doc_id = canonical_doc_id(doc_id_or_filename)
        now = _utc_now()

        with self._lock:
            self._operations_started = True
            target = self._fetch_version_locked(doc_id, version)
            if target is None:
                raise RegistryError(f"Version {version} not found for document '{doc_id}'")
            if target.status != "pending":
                raise RegistryError(
                    f"Cannot fail version {version} for '{doc_id}' with status '{target.status}'"
                )

            with self._conn:
                self._conn.execute(
                    """
                    UPDATE document_versions
                    SET status = 'failed', error_message = ?
                    WHERE doc_id = ? AND version = ?
                    """,
                    (error_message[:500] if error_message else None, doc_id, version),
                )
                self._conn.execute(
                    "UPDATE documents SET updated_at = ? WHERE doc_id = ?",
                    (now, doc_id),
                )

            failed = self._fetch_version_locked(doc_id, version)
            assert failed is not None
            return failed

    def get_active_version(self, doc_id_or_filename: str) -> DocumentVersion | None:
        """Return the currently active version for a document, if any."""
        doc_id = canonical_doc_id(doc_id_or_filename)
        with self._lock:
            return self._fetch_active_version_locked(doc_id)

    def get_active_versions(self) -> list[DocumentVersion]:
        """Return all currently active document versions."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT *
                FROM document_versions
                WHERE status = 'active'
                ORDER BY doc_id ASC, version DESC
                """
            ).fetchall()
            return [self._row_to_version(r) for r in rows]

    def get_active_doc_hashes(self) -> set[str]:
        """Return the set of SHA-256 hashes for all currently active documents."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT doc_hash FROM document_versions WHERE status = 'active'"
            ).fetchall()
            return {r["doc_hash"] for r in rows}

    def is_active_version(
        self,
        doc_id_or_filename: str,
        doc_hash: str,
        version: int | None = None,
    ) -> bool:
        """Check whether a given document hash (and optional version) is currently active."""
        doc_id = canonical_doc_id(doc_id_or_filename)
        normalized_hash = _validate_sha256(doc_hash)
        with self._lock:
            self._operations_started = True
            active = self._fetch_active_version_locked(doc_id)
            if active is None:
                return False
            if active.doc_hash != normalized_hash:
                return False
            if version is not None and active.version != version:
                return False
            return True

    def get_pending_versions(self) -> list[DocumentVersion]:
        """Return all pending document versions for startup recovery inspection."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT *
                FROM document_versions
                WHERE status = 'pending'
                ORDER BY doc_id ASC, version ASC
                """
            ).fetchall()
            return [self._row_to_version(r) for r in rows]

    def fail_stale_pending_versions(
        self,
        error_message: str = "Interrupted before activation",
    ) -> list[DocumentVersion]:
        """Startup-only recovery: mark leftover pending versions as failed.

        Contract: must only be invoked during application startup before any
        other live registry instance exists for this database, while no document
        locks are held, and before any normal operations begin on this instance.
        Holds the process-wide registry guard throughout the recovery transaction.
        """
        now = _utc_now()
        msg = error_message[:500] if error_message else None
        with _REGISTRY_GUARD:
            live = _LIVE_INSTANCES.get(self._resolved_db_path, weakref.WeakSet())
            if any(inst is not self for inst in live):
                raise RegistryError(
                    "fail_stale_pending_versions() cannot run while another DocumentRegistry "
                    "instance is open for this database"
                )
            doc_locks = _DOC_LOCKS.get(self._resolved_db_path, {})
            if any(lock.locked() for lock in doc_locks.values()):
                raise RegistryError(
                    "fail_stale_pending_versions() cannot run while document locks are held"
                )
            with self._lock:
                if self._operations_started:
                    raise RegistryError(
                        "fail_stale_pending_versions() is startup-only and cannot be called "
                        "after upload or lock operations have started"
                    )
                pending_rows = self._conn.execute(
                    """
                    SELECT *
                    FROM document_versions
                    WHERE status = 'pending'
                    ORDER BY doc_id ASC, version ASC
                    """
                ).fetchall()
                if not pending_rows:
                    return []

                targets = [(r["doc_id"], r["version"]) for r in pending_rows]
                doc_ids = sorted({r["doc_id"] for r in pending_rows})

                with self._conn:
                    self._conn.execute(
                        """
                        UPDATE document_versions
                        SET status = 'failed', error_message = ?
                        WHERE status = 'pending'
                        """,
                        (msg,),
                    )
                    for doc_id in doc_ids:
                        self._conn.execute(
                            "UPDATE documents SET updated_at = ? WHERE doc_id = ?",
                            (now, doc_id),
                        )

                return [
                    ver
                    for doc_id, version in targets
                    if (ver := self._fetch_version_locked(doc_id, version)) is not None
                ]

    def count_documents(self) -> int:
        """Return total number of registered logical documents."""
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) AS cnt FROM documents").fetchone()
            return int(row["cnt"])

    def list_all_versions(self) -> list[DocumentVersion]:
        """Return all recorded versions across all documents."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT *
                FROM document_versions
                ORDER BY doc_id ASC, version ASC
                """
            ).fetchall()
            return [self._row_to_version(r) for r in rows]

    def list_versions(self, doc_id_or_filename: str) -> list[DocumentVersion]:
        """Return all recorded versions for a document in ascending version order."""
        doc_id = canonical_doc_id(doc_id_or_filename)
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT *
                FROM document_versions
                WHERE doc_id = ?
                ORDER BY version ASC
                """,
                (doc_id,),
            ).fetchall()
            return [self._row_to_version(r) for r in rows]
