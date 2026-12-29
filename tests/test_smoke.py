import pytest
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}

def test_predict_validation_error():
    # Empty payload should trigger a 422 validation error.
    response = client.post("/predict", json={})
    assert response.status_code == 422
