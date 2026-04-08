import os
os.environ["API_KEY_REQUIRED"] = "true"
os.environ["API_KEY"] = "super-secret"

from fastapi.testclient import TestClient
from server.app import app

client = TestClient(app)

def test_health_public():
    resp = client.get("/health")
    assert resp.status_code == 200

def test_protected_no_key():
    resp = client.post("/step")
    assert resp.status_code == 401

def test_protected_with_key():
    resp = client.post("/step", headers={"X-API-Key": "super-secret"})
    # Since this isn't a valid request body for /step, it should return 422 Unprocessable Entity
    # Or 404, or 400 depending on fastmcp routing, but NOT 401
    assert resp.status_code != 401

if __name__ == "__main__":
    test_health_public()
    test_protected_no_key()
    test_protected_with_key()
    print("ALL AUTH TESTS PASSED!")
