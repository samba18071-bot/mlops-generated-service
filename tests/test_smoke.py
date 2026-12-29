import pytest
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}

def test_predict_validation_error():
    # Payload missing required fields should trigger 422
    payload = {"open": 100.0, "high": 105.0}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422
    # Ensure the response mentions validation error
    assert "field required" in response.text.lower()
