import pytest
from qdrant_client import QdrantClient
from app import rag


@pytest.fixture(autouse=True)
def isolated_storage(tmp_path, monkeypatch):
    rag.close_singletons()
    monkeypatch.setattr(rag, "REGISTRY_PATH", tmp_path / "registry.db")
    monkeypatch.setattr(rag, "QDRANT_PATH", tmp_path / "qdrant")
    yield
    rag.close_singletons()


@pytest.fixture(autouse=True)
def no_real_indexing(monkeypatch):
    monkeypatch.setattr("app.main.index_pdf", lambda *a, **k: 3)
    monkeypatch.setattr("app.main.verify_active_version_index", lambda *a, **k: True)
