import pytest
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_health_endpoint() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    json_body = response.json()
    assert json_body.get("status") == "ok"


def test_predict_validation_error() -> None:
    # Send an incomplete payload – FastAPI/Pydantic should return 422.
    response = client.post("/predict", json={"open_close": 1.23})
    assert response.status_code == 422
    # The response body contains a ``detail`` field with validation errors.
    assert "detail" in response.json()
