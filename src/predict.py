import os
from pathlib import Path
from typing import Any

import numpy as np
import joblib
from pydantic import BaseModel, Field, field_validator


class PredictionInput(BaseModel):
    open_close: float = Field(..., description="Difference between opening and closing price")
    low_high: float = Field(..., description="Difference between low and high price")
    is_quarter_end: int = Field(..., description="Flag indicating quarter end (0 or 1)")

    @field_validator("is_quarter_end")
    @classmethod
    def validate_quarter_flag(cls, v: int) -> int:
        if v not in (0, 1):
            raise ValueError("is_quarter_end must be 0 or 1")
        return v


class PredictionOutput(BaseModel):
    prediction: int = Field(..., description="Binary class prediction (0 or 1)")
    probability: float = Field(..., ge=0.0, le=1.0, description="Probability of class 1")


_MODEL: Any = None  # Cached model instance


def _model_path() -> Path:
    return Path("models") / "model.pkl"


def load_model() -> Any:
    """Load the trained pipeline lazily.

    The function caches the model after the first successful load to avoid
    repeated disk I/O in a production setting.
    """
    global _MODEL
    if _MODEL is not None:
        return _MODEL

    path = _model_path()
    if not path.is_file():
        raise FileNotFoundError(f"Model file not found at {path}")
    _MODEL = joblib.load(path)
    return _MODEL


def predict(input_data: PredictionInput) -> PredictionOutput:
    model = load_model()
    # The pipeline expects a 2‑D array with the same column order used during training.
    X = np.array(
        [[input_data.open_close, input_data.low_high, input_data.is_quarter_end]], dtype=float
    )
    prob = float(model.predict_proba(X)[0, 1])
    pred = int(prob >= 0.5)
    return PredictionOutput(prediction=pred, probability=prob)
