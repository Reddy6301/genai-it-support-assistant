import pytest

@pytest.fixture(autouse=True)
def no_real_indexing(monkeypatch):
    monkeypatch.setattr("app.main.index_pdf", lambda *a, **k: 3)
