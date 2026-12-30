"""FastAPI application exposing the low‑light enhancement model.

The service provides two endpoints:

* ``GET /health`` – simple health‑check returning ``{"status": "ok"}``.
* ``POST /predict`` – accepts a JSON payload matching ``PredictRequest`` and
  returns the enhanced image path together with any detections.

Model loading is performed lazily during the application's lifespan. If the
model artifact is missing, the ``/predict`` handler raises a 503 error.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException

from src.predict import PredictRequest, PredictResponse, predict, get_pipeline

@asynccontextmanager
async def lifespan(app: FastAPI):
    """FastAPI lifespan context manager.

    Loads the prediction pipeline once when the application starts and stores it
    on ``app.state``. If loading fails, ``app.state.model`` is set to ``None`` so
    that request handlers can respond with a 503 error.
    """
    try:
        pipeline = get_pipeline()
        app.state.model = pipeline
    except Exception:
        app.state.model = None
    yield
    # No explicit teardown required for this simple example.

app = FastAPI(
    title="Low‑Light Enhancement Service",
    lifespan=lifespan,
)

# ---------------------------------------------------------------------------
# Health‑check endpoint
# ---------------------------------------------------------------------------

@app.get("/health", response_model=dict)
async def health() -> dict:
    return {"status": "ok"}

# ---------------------------------------------------------------------------
# Prediction endpoint
# ---------------------------------------------------------------------------

@app.post("/predict", response_model=PredictResponse)
async def predict_endpoint(request: PredictRequest) -> PredictResponse:
    # Retrieve the model from the app state – ``getattr`` avoids AttributeError.
    model = getattr(app.state, "model", None)
    if model is None:
        # Attempt a lazy load in case the lifespan failed.
        try:
            model = get_pipeline()
            app.state.model = model
        except Exception as exc:
            raise HTTPException(status_code=503, detail="Model not available") from exc

    # Delegate the heavy work to ``src.predict.predict`` which returns a
    # Pydantic model ready for FastAPI to serialise.
    return predict(request)
