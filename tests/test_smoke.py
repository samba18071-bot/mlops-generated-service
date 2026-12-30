import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health_endpoint() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict_validation_error() -> None:
    # Sending an empty JSON should trigger Pydantic's validation and result in
    # a 422 Unprocessable Entity response before any model loading occurs.
    response = client.post("/predict", json={})
    assert response.status_code == 422
    # The response body contains a ``detail`` field with validation errors –
    # we only assert that the key exists.
    assert "detail" in response.json()
