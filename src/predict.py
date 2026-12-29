from pydantic import BaseModel, Field, field_validator
from datetime import datetime
import numpy as np
import joblib
from pathlib import Path
from typing import Optional

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "model.pkl"

def load_model() -> Optional[object]:
    if MODEL_PATH.is_file():
        return joblib.load(MODEL_PATH)
    return None

class StockInput(BaseModel):
    open: float = Field(..., gt=0)
    high: float = Field(..., gt=0)
    low: float = Field(..., gt=0)
    close: float = Field(..., gt=0)
    volume: float = Field(..., ge=0)
    date: str = Field(..., description="Date in ISO format (YYYY-MM-DD)")

    @field_validator("date")
    @classmethod
    def validate_date(cls, v: str) -> str:
        datetime.fromisoformat(v)  # raises ValueError if invalid
        return v

class PredictionResult(BaseModel):
    prediction: int = Field(..., description="0 or 1")
    probability: float = Field(..., ge=0.0, le=1.0)

def _engineered_features(data: StockInput) -> np.ndarray:
    dt = datetime.fromisoformat(data.date)
    month = dt.month
    open_close = data.open - data.close
    low_high = data.low - data.high
    is_quarter_end = 1 if month % 3 == 0 else 0
    return np.array([[open_close, low_high, is_quarter_end]], dtype=float)

def predict(input_data: StockInput) -> PredictionResult:
    model = load_model()
    if model is None:
        raise RuntimeError("Model artifact not found.")
    feats = _engineered_features(input_data)
    prob = model.predict_proba(feats)[0, 1]
    pred = int(prob >= 0.5)
    return PredictionResult(prediction=pred, probability=prob)
