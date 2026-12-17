from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}

def test_query():
    r = client.post("/chat/query", json={"question": "VPN not working"})
    assert r.status_code == 200
