import sys, json, hashlib
from pathlib import Path
from docling.document_converter import DocumentConverter
from docling.chunking import HybridChunker

sys.stdout.reconfigure(encoding="utf-8")
pdf = Path(sys.argv[1])
doc_hash = hashlib.sha256(pdf.read_bytes()).hexdigest()
doc = DocumentConverter().convert(str(pdf)).document
chunker = HybridChunker()
rows = []
for i, ch in enumerate(chunker.chunk(dl_doc=doc)):
    pages = sorted({p.page_no for item in ch.meta.doc_items for p in item.prov})
    rows.append({
        "chunk_id": f"{doc_hash[:12]}-{i}",
        "source_file": pdf.name,
        "page_number": pages[0] if pages else None,
        "heading": " > ".join(ch.meta.headings or []),
        "department": "IT",
        "allowed_roles": ["employee"],
        "doc_hash": doc_hash,
        "text": chunker.contextualize(chunk=ch),
    })
out = pdf.with_suffix(".chunks.json")
out.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"Chunks: {len(rows)}")
for r in rows[:3]:
    print(r["chunk_id"], "| page", r["page_number"], "|", r["heading"], "|", len(r["text"]), "chars")
