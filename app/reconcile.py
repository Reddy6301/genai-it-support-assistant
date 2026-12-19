"""Registry-Qdrant reconciliation and lightweight health summary (JIRA-103 B2)."""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from typing import Any

from qdrant_client.models import FieldCondition, Filter, IsEmptyCondition, MatchValue, PayloadField

from app import pipeline, rag

log = logging.getLogger("app.reconcile")


@dataclass
class ReconciliationReport:
    """Structured report of SQLite-vs-Qdrant state and any repairs performed."""

    dry_run: bool
    status: str
    missing_active_versions: list[dict[str, Any]] = field(default_factory=list)
    incomplete_active_versions: list[dict[str, Any]] = field(default_factory=list)
    orphan_qdrant_groups: list[dict[str, Any]] = field(default_factory=list)
    legacy_point_count: int = 0
    pending_versions: list[dict[str, Any]] = field(default_factory=list)
    failed_versions: list[dict[str, Any]] = field(default_factory=list)
    repairs_applied: list[dict[str, Any]] = field(default_factory=list)

    @property
    def inconsistency_count(self) -> int:
        return (
            len(self.missing_active_versions)
            + len(self.incomplete_active_versions)
            + len(self.orphan_qdrant_groups)
            + (1 if self.legacy_point_count > 0 else 0)
            + len(self.pending_versions)
            + len(self.failed_versions)
        )

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["inconsistency_count"] = self.inconsistency_count
        return data


def _scroll_all_qdrant_points() -> tuple[dict[tuple[str, int], list[Any]], int]:
    """Scan Qdrant payloads once to group versioned points and count legacy points."""
    db = rag._qdrant()
    if not db.collection_exists(rag.COLLECTION):
        return {}, 0

    grouped: dict[tuple[str, int], list[Any]] = {}
    legacy_count = 0
    offset = None
    while True:
        batch, offset = db.scroll(
            rag.COLLECTION,
            limit=250,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        for pt in batch:
            payload = pt.payload or {}
            doc_id = payload.get("doc_id")
            version = payload.get("version")
            if isinstance(doc_id, str) and isinstance(version, int) and not isinstance(version, bool):
                grouped.setdefault((doc_id, version), []).append(pt)
            else:
                legacy_count += 1
        if offset is None:
            break
    return grouped, legacy_count


def _points_valid_for_version(doc_id: str, version: int, points: list[Any], expected_chunks: int | None) -> bool:
    if expected_chunks is None or expected_chunks <= 0 or len(points) != expected_chunks:
        return False
    seen_ids: set[str] = set()
    for pt in points:
        payload = pt.payload or {}
        if payload.get("doc_id") != doc_id or payload.get("version") != version:
            return False
        if not payload.get("chunk_id") or str(pt.id) != pipeline._point_id(payload):
            return False
        seen_ids.add(str(pt.id))
    return len(seen_ids) == expected_chunks


def reconcile(dry_run: bool = True) -> ReconciliationReport:
    """Detect (and optionally repair safe) inconsistencies between SQLite and Qdrant."""
    reg = rag._registry()
    all_versions = reg.list_all_versions()
    version_map = {(v.doc_id, v.version): v for v in all_versions}

    grouped_points, legacy_count = _scroll_all_qdrant_points()

    missing_active: list[dict[str, Any]] = []
    incomplete_active: list[dict[str, Any]] = []
    orphan_groups: list[dict[str, Any]] = []
    pending_list: list[dict[str, Any]] = []
    failed_list: list[dict[str, Any]] = []
    repairs: list[dict[str, Any]] = []

    for ver in all_versions:
        if ver.status == "active":
            pts = grouped_points.get((ver.doc_id, ver.version), [])
            if len(pts) == 0:
                issue = {
                    "doc_id": ver.doc_id,
                    "version": ver.version,
                    "expected_chunks": ver.chunk_count or 0,
                    "actual_chunks": 0,
                }
                missing_active.append(issue)
                log.warning("Reconciliation: active version missing Qdrant vectors: %s", issue)
            elif not _points_valid_for_version(ver.doc_id, ver.version, pts, ver.chunk_count):
                issue = {
                    "doc_id": ver.doc_id,
                    "version": ver.version,
                    "expected_chunks": ver.chunk_count or 0,
                    "actual_chunks": len(pts),
                }
                incomplete_active.append(issue)
                log.warning("Reconciliation: active version has incomplete/mismatched Qdrant index: %s", issue)
        elif ver.status == "pending":
            item = {"doc_id": ver.doc_id, "version": ver.version}
            pending_list.append(item)
            log.info("Reconciliation: pending version present: %s", item)
        elif ver.status == "failed":
            item = {"doc_id": ver.doc_id, "version": ver.version}
            failed_list.append(item)

    if legacy_count > 0:
        log.warning("Reconciliation: detected %d legacy Qdrant point(s) without doc_id/version; leaving untouched", legacy_count)

    repairable_targets: list[tuple[str, int, int, str]] = []
    for (doc_id, version), pts in sorted(grouped_points.items()):
        ver = version_map.get((doc_id, version))
        if ver is None:
            reason = "unknown_version"
        elif ver.status in {"superseded", "failed"}:
            reason = ver.status
        else:
            # Never touch active or pending versions.
            continue
        orphan_info = {
            "doc_id": doc_id,
            "version": version,
            "point_count": len(pts),
            "reason": reason,
        }
        orphan_groups.append(orphan_info)
        repairable_targets.append((doc_id, version, len(pts), reason))
        log.warning("Reconciliation: orphan/inactive Qdrant points detected: %s", orphan_info)

    if not dry_run:
        for doc_id, version, point_count, reason in repairable_targets:
            pipeline.delete_version_vectors(doc_id, version)
            action = {
                "action": "deleted_orphan_vectors",
                "doc_id": doc_id,
                "version": version,
                "deleted_points": point_count,
                "reason": reason,
            }
            repairs.append(action)
            log.info("Reconciliation repair applied: %s", action)

    if missing_active or incomplete_active or legacy_count > 0 or pending_list or (dry_run and orphan_groups):
        status = "inconsistent"
    elif repairs:
        status = "repaired"
    elif failed_list:
        status = "attention_needed"
    else:
        status = "clean"

    return ReconciliationReport(
        dry_run=dry_run,
        status=status,
        missing_active_versions=missing_active,
        incomplete_active_versions=incomplete_active,
        orphan_qdrant_groups=orphan_groups,
        legacy_point_count=legacy_count,
        pending_versions=pending_list,
        failed_versions=failed_list,
        repairs_applied=repairs,
    )


def get_health_summary() -> dict[str, Any]:
    """Lightweight operational health check for SQLite registry and Qdrant."""
    registry_available = False
    qdrant_available = False
    registered_documents = 0
    active_versions_count = 0
    expected_active_chunks = 0
    actual_active_points = 0
    active_mismatches = 0
    total_qdrant_points = 0
    legacy_points = 0
    orphan_points = 0
    pending_count = 0
    active_versions = []

    try:
        reg = rag._registry()
        registered_documents = reg.count_documents()
        active_versions = reg.get_active_versions()
        active_versions_count = len(active_versions)
        expected_active_chunks = sum(v.chunk_count or 0 for v in active_versions)
        pending_count = len(reg.get_pending_versions())
        registry_available = True
    except Exception:
        log.exception("Health check failed querying SQLite registry")

    try:
        db = rag._qdrant()
        exists = db.collection_exists(rag.COLLECTION)
        if exists:
            total_qdrant_points = db.count(rag.COLLECTION, exact=True).count
            legacy_filter = Filter(
                should=[
                    IsEmptyCondition(is_empty=PayloadField(key="doc_id")),
                    IsEmptyCondition(is_empty=PayloadField(key="version")),
                ]
            )
            legacy_points = db.count(rag.COLLECTION, count_filter=legacy_filter, exact=True).count
            for ver in active_versions:
                actual_for_ver = db.count(
                    rag.COLLECTION,
                    count_filter=pipeline._version_filter(ver.doc_id, ver.version),
                    exact=True,
                ).count
                actual_active_points += actual_for_ver
                if actual_for_ver != (ver.chunk_count or 0):
                    active_mismatches += 1
        elif active_versions:
            active_mismatches = len(active_versions)
        qdrant_available = True
    except Exception:
        log.exception("Health check failed querying Qdrant")

    if not registry_available or not qdrant_available:
        return {
            "status": "degraded",
            "registry_available": registry_available,
            "qdrant_available": qdrant_available,
            "registered_documents": registered_documents,
            "active_versions": active_versions_count,
            "expected_active_chunks": expected_active_chunks,
            "actual_active_points": actual_active_points,
            "active_index_consistent": False,
            "active_version_mismatches": active_mismatches,
            "total_qdrant_points": total_qdrant_points,
            "legacy_points": legacy_points,
            "orphan_points": orphan_points,
            "pending_versions": pending_count,
            "inconsistencies": 0,
            "reconciliation_status": "unavailable",
        }

    orphan_points = max(0, total_qdrant_points - actual_active_points - legacy_points)
    active_index_consistent = active_mismatches == 0
    inconsistencies = (
        active_mismatches
        + pending_count
        + (1 if legacy_points > 0 else 0)
        + (1 if orphan_points > 0 else 0)
    )
    reconciliation_status = "clean" if inconsistencies == 0 else "inconsistent"
    return {
        "status": "ok",
        "registry_available": True,
        "qdrant_available": True,
        "registered_documents": registered_documents,
        "active_versions": active_versions_count,
        "expected_active_chunks": expected_active_chunks,
        "actual_active_points": actual_active_points,
        "active_index_consistent": active_index_consistent,
        "active_version_mismatches": active_mismatches,
        "total_qdrant_points": total_qdrant_points,
        "legacy_points": legacy_points,
        "orphan_points": orphan_points,
        "pending_versions": pending_count,
        "inconsistencies": inconsistencies,
        "reconciliation_status": reconciliation_status,
    }
