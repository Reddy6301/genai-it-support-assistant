import sys, time
from pathlib import Path
from docling.document_converter import DocumentConverter

sys.stdout.reconfigure(encoding="utf-8")
pdf = Path(sys.argv[1])
start = time.time()
result = DocumentConverter().convert(str(pdf))
md = result.document.export_to_markdown()
out = pdf.with_suffix(".md")
out.write_text(md, encoding="utf-8")
print(f"Pages: {len(result.document.pages)}")
print(f"Characters: {len(md)}")
print(f"Seconds: {time.time() - start:.1f}")
print("----- first 1200 chars -----")
print(md[:1200])
