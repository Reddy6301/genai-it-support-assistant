import html
import threading
import uuid
from google.genai import types
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    MatchValue,
    PointStruct,
    VectorParams,
)
from app import rag

_converter = None
_qdrant_write_lock = threading.Lock()

def _conv():
    global _converter
    if _converter is None:
        from docling.document_converter import DocumentConverter
        _converter = DocumentConverter()
    return _converter

def build_chunks(pdf_path, name, doc_hash, doc_id=None, version=None):
    from docling.chunking import HybridChunker
    doc = _conv().convert(str(pdf_path)).document
    chunker = HybridChunker()
    rows = []
    for i, ch in enumerate(chunker.chunk(dl_doc=doc)):
        pages = sorted({p.page_no for item in ch.meta.doc_items for p in item.prov})
        chunk_id = f"{doc_hash[:12]}-v{version}-{i}" if version is not None else f"{doc_hash[:12]}-{i}"
        row = {
            "chunk_id": chunk_id,
            "source_file": name,
            "page_number": pages[0] if pages else None,
            "heading": html.unescape(" > ".join(ch.meta.headings or [])),
            "department": "IT",
            "allowed_roles": ["employee"],
            "doc_hash": doc_hash,
            "text": html.unescape(chunker.contextualize(chunk=ch)),
        }
        if doc_id is not None:
            row["doc_id"] = doc_id
        if version is not None:
            row["version"] = version
        rows.append(row)
    return rows

@rag._retry_policy
def _embed_batch(contents: list[str]):
    return rag._gen().models.embed_content(
        model=rag.EMBED_MODEL,
        contents=contents,
        config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT", output_dimensionality=768),
    )

def _point_id(row: dict) -> str:
    doc_id = row.get("doc_id")
    version = row.get("version")
    if doc_id is not None and version is not None:
        seed = f"{doc_id}:v{version}:{row['chunk_id']}"
    else:
        seed = row["chunk_id"]
    return str(uuid.uuid5(uuid.NAMESPACE_URL, seed))


def _version_filter(doc_id: str, version: int) -> Filter:
    return Filter(
        must=[
            FieldCondition(key="doc_id", match=MatchValue(value=doc_id)),
            FieldCondition(key="version", match=MatchValue(value=version)),
        ]
    )


def _verify_indexed_version(db, doc_id: str, version: int, point_ids: list[str]) -> None:
    count_res = db.count(rag.COLLECTION, count_filter=_version_filter(doc_id, version), exact=True)
    if count_res.count != len(point_ids):
        raise RuntimeError(
            f"Qdrant count mismatch for {doc_id} v{version}: expected {len(point_ids)}, got {count_res.count}"
        )
    retrieved = db.retrieve(rag.COLLECTION, ids=point_ids, with_payload=False, with_vectors=False)
    if len(retrieved) != len(point_ids):
        raise RuntimeError(
            f"Qdrant retrieve mismatch for {doc_id} v{version}: expected {len(point_ids)}, got {len(retrieved)}"
        )


def index_chunks(rows):
    vectors = []
    for i in range(0, len(rows), 50):
        batch = rows[i:i + 50]
        res = _embed_batch([r["text"] for r in batch])
        batch_vectors = [e.values for e in (res.embeddings or [])]
        if len(batch_vectors) != len(batch):
            raise RuntimeError(f"Embedding count mismatch: expected {len(batch)}, got {len(batch_vectors)}")
        vectors.extend(batch_vectors)
    if len(vectors) != len(rows):
        raise RuntimeError(f"Total embedding count mismatch: expected {len(rows)}, got {len(vectors)}")
    points = [PointStruct(id=_point_id(r), vector=v, payload=r) for r, v in zip(rows, vectors)]
    with _qdrant_write_lock:
        db = rag._qdrant()
        if not db.collection_exists(rag.COLLECTION):
            db.create_collection(rag.COLLECTION, vectors_config=VectorParams(size=len(vectors[0]), distance=Distance.COSINE))
        db.upsert(rag.COLLECTION, points=points)
        doc_id = rows[0].get("doc_id")
        version = rows[0].get("version")
        if doc_id is not None and version is not None:
            _verify_indexed_version(db, doc_id, version, [p.id for p in points])


def index_pdf(pdf_path, name, doc_hash, doc_id=None, version=None):
    rows = build_chunks(pdf_path, name, doc_hash, doc_id=doc_id, version=version)
    if rows:
        index_chunks(rows)
    return len(rows)


def delete_version_vectors(doc_id: str, version: int) -> None:
    with rag._rw_gate().write():
        with _qdrant_write_lock:
            db = rag._qdrant()
            if not db.collection_exists(rag.COLLECTION):
                return
            db.delete(
                rag.COLLECTION,
                points_selector=FilterSelector(filter=_version_filter(doc_id, version)),
            )


def verify_active_version_index(doc_id: str, version: int, expected_chunks: int | None) -> bool:
    """Verify Qdrant contains the exact expected points and deterministic IDs for an active version."""
    if expected_chunks is None or expected_chunks <= 0:
        return False
    db = rag._qdrant()
    if not db.collection_exists(rag.COLLECTION):
        return False
    points = []
    offset = None
    flt = _version_filter(doc_id, version)
    while True:
        batch, offset = db.scroll(
            rag.COLLECTION,
            scroll_filter=flt,
            limit=100,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        points.extend(batch)
        if len(points) > expected_chunks or offset is None:
            break
    if len(points) != expected_chunks:
        return False
    seen_ids: set[str] = set()
    for pt in points:
        payload = pt.payload or {}
        if payload.get("doc_id") != doc_id or payload.get("version") != version:
            return False
        if not payload.get("chunk_id"):
            return False
        if str(pt.id) != _point_id(payload):
            return False
        seen_ids.add(str(pt.id))
    return len(seen_ids) == expected_chunks