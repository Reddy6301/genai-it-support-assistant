import html, uuid
from google.genai import types
from qdrant_client.models import VectorParams, Distance, PointStruct
from app import rag

_converter = None

def _conv():
    global _converter
    if _converter is None:
        from docling.document_converter import DocumentConverter
        _converter = DocumentConverter()
    return _converter

def build_chunks(pdf_path, name, doc_hash):
    from docling.chunking import HybridChunker
    doc = _conv().convert(str(pdf_path)).document
    chunker = HybridChunker()
    rows = []
    for i, ch in enumerate(chunker.chunk(dl_doc=doc)):
        pages = sorted({p.page_no for item in ch.meta.doc_items for p in item.prov})
        rows.append({
            "chunk_id": f"{doc_hash[:12]}-{i}",
            "source_file": name,
            "page_number": pages[0] if pages else None,
            "heading": html.unescape(" > ".join(ch.meta.headings or [])),
            "department": "IT",
            "allowed_roles": ["employee"],
            "doc_hash": doc_hash,
            "text": html.unescape(chunker.contextualize(chunk=ch)),
        })
    return rows

@rag._retry_policy
def _embed_batch(contents: list[str]):
    return rag._gen().models.embed_content(
        model=rag.EMBED_MODEL,
        contents=contents,
        config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT", output_dimensionality=768),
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
    db = rag._qdrant()
    if not db.collection_exists(rag.COLLECTION):
        db.create_collection(rag.COLLECTION, vectors_config=VectorParams(size=len(vectors[0]), distance=Distance.COSINE))
    points = [PointStruct(id=str(uuid.uuid5(uuid.NAMESPACE_URL, r["chunk_id"])), vector=v, payload=r) for r, v in zip(rows, vectors)]
    db.upsert(rag.COLLECTION, points=points)

def index_pdf(pdf_path, name, doc_hash):
    rows = build_chunks(pdf_path, name, doc_hash)
    if rows:
        index_chunks(rows)
    return len(rows)