from pathlib import Path
from typing import List

from pydantic import BaseModel, Field, conlist

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "model.pt"

class PredictRequest(BaseModel):
    features: conlist(item_type=float, min_length=2, max_length=2) = Field(
        ..., description="List of two numeric features: [machine_maintenance_hours, training_hours]"
    )

class PredictResponse(BaseModel):
    prediction: float = Field(..., description="Predicted efficiency score")

def _load_model() -> "torch.nn.Module":
    import torch
    import torch.nn as nn

    model = nn.Sequential(
        nn.Linear(2, 5),
        nn.ReLU(),
        nn.Linear(5, 1),
        nn.Sigmoid(),
    )
    state_dict = torch.load(MODEL_PATH, map_location=torch.device("cpu"))
    model.load_state_dict(state_dict)
    model.eval()
    return model

def predict(request: PredictRequest) -> PredictResponse:
    import torch

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model file not found at {MODEL_PATH}")
    model = _load_model()
    input_tensor = torch.tensor([request.features], dtype=torch.float32)
    with torch.no_grad():
        output = model(input_tensor)
    return PredictResponse(prediction=output.item())
