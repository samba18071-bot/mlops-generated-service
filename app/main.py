from pathlib import Path
from contextlib import asynccontextmanager
import joblib
import numpy as np
from datetime import datetime

from fastapi import FastAPI, HTTPException
from src.predict import StockInput, PredictionResult

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "model.pkl"
model = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global model
    if MODEL_PATH.is_file():
        model = joblib.load(MODEL_PATH)
    else:
        model = None
    yield
    # No explicit teardown needed

app = FastAPI(title="Stock Direction Predictor", lifespan=lifespan)

@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}

@app.post("/predict", response_model=PredictionResult)
async def predict_endpoint(payload: StockInput) -> PredictionResult:
    if model is None:
        raise HTTPException(status_code=503, detail="Model not available")
    dt = datetime.fromisoformat(payload.date)
    month = dt.month
    open_close = payload.open - payload.close
    low_high = payload.low - payload.high
    is_quarter_end = 1 if month % 3 == 0 else 0
    feats = np.array([[open_close, low_high, is_quarter_end]], dtype=float)
    prob = model.predict_proba(feats)[0, 1]
    pred = int(prob >= 0.5)
    return PredictionResult(prediction=pred, probability=prob)
