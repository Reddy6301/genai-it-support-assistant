import asyncio
import hashlib
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel, StringConstraints
from app import rag
from app.rag import answer
from app.pipeline import delete_version_vectors, index_pdf, verify_active_version_index
from app.reconcile import get_health_summary
from app.registry import InvalidFilenameError, normalize_filename

DATA_DIR = Path("data")
MAX_BYTES = 10 * 1024 * 1024

log = logging.getLogger("app")


def recover_startup_state() -> None:
    """Mark leftover pending versions from a prior crashed process as failed and clean up."""
    reg = rag._registry()
    stale = reg.fail_stale_pending_versions("Interrupted before activation")
    if not stale:
        return
    active_paths = {Path(v.file_path) for v in reg.get_active_versions()}
    for ver in stale:
        try:
            delete_version_vectors(ver.doc_id, ver.version)
        except Exception:
            log.exception("Failed to clean up Qdrant vectors for stale %s v%s", ver.doc_id, ver.version)
        stale_path = Path(ver.file_path)
        if stale_path not in active_paths:
            try:
                stale_path.unlink(missing_ok=True)
            except OSError:
                log.exception("Failed to remove stale file %s for %s v%s", stale_path, ver.doc_id, ver.version)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    recover_startup_state()
    try:
        yield
    finally:
        rag.close_singletons()


app = FastAPI(title="IT Support Assistant", lifespan=lifespan)

class QueryIn(BaseModel):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]

@app.get("/health")
def health():
    return get_health_summary()

def _ingest_sync(name: str, content: bytes, doc_hash: str) -> dict:
    reg = rag._registry()
    with reg.document_lock(name):
        DATA_DIR.mkdir(exist_ok=True)
        path = DATA_DIR / f"{doc_hash[:12]}_{name}"
        begin = reg.begin_version(name, doc_hash, len(content), path)
        if begin.is_duplicate:
            active_ver = begin.active_version
            assert active_ver is not None
            if verify_active_version_index(active_ver.doc_id, active_ver.version, active_ver.chunk_count):
                return {
                    "filename": name,
                    "sha256": doc_hash,
                    "size_bytes": len(content),
                    "duplicate": True,
                    "chunks_indexed": None,
                }
            log.warning(
                "Active version %s v%s failed Qdrant verification; scheduling repair version",
                active_ver.doc_id,
                active_ver.version,
            )
            begin = reg.begin_version(name, doc_hash, len(content), path, allow_repair=True)

        pending = begin.version
        try:
            path.write_bytes(content)
            chunks = index_pdf(path, name, doc_hash, doc_id=pending.doc_id, version=pending.version)
            if not chunks:
                raise ValueError("no text")
            act = reg.activate_version(pending.doc_id, pending.version, chunks)
        except Exception as exc:
            reg.fail_version(pending.doc_id, pending.version, str(exc))
            try:
                delete_version_vectors(pending.doc_id, pending.version)
            except Exception:
                log.exception("Failed to clean up Qdrant vectors for failed %s v%s", pending.doc_id, pending.version)
            if begin.active_version is None or Path(begin.active_version.file_path) != path:
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    log.exception("Failed to remove staged file %s for failed %s v%s", path, pending.doc_id, pending.version)
            raise HTTPException(422, "Could not read or index this PDF")

        if act.superseded is not None:
            try:
                delete_version_vectors(act.superseded.doc_id, act.superseded.version)
            except Exception:
                log.exception(
                    "Failed to clean up Qdrant vectors for superseded %s v%s",
                    act.superseded.doc_id,
                    act.superseded.version,
                )

        return {
            "filename": name,
            "sha256": doc_hash,
            "size_bytes": len(content),
            "duplicate": False,
            "chunks_indexed": chunks,
        }


@app.post("/docs/ingest")
async def ingest(file: UploadFile = File(...)):
    buf = bytearray()
    try:
        try:
            name = normalize_filename(file.filename or "")
        except InvalidFilenameError as exc:
            raise HTTPException(400, str(exc))
        while chunk := await file.read(1024 * 1024):
            if len(buf) + len(chunk) > MAX_BYTES:
                raise HTTPException(413, "File too large (max 10 MB)")
            buf.extend(chunk)
    finally:
        await file.close()
    content = bytes(buf)
    if not content.startswith(b"%PDF"):
        raise HTTPException(400, "File is not a valid PDF")
    doc_hash = hashlib.sha256(content).hexdigest()
    return await asyncio.to_thread(_ingest_sync, name, content, doc_hash)

@app.post("/chat/query")
def query(body: QueryIn):
    try:
        return answer(body.question)
    except Exception:
        log.exception("answer failed")
        raise HTTPException(502, "Answer service failed")


