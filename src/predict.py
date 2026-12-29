import joblib
import pandas as pd
from pydantic import BaseModel, Field, field_validator

MODEL_PATH = "models/model.pkl"

def load_model():
    """Load the trained model lazily."""
    try:
        return joblib.load(MODEL_PATH)
    except Exception as e:
        raise RuntimeError(f"Model could not be loaded from {MODEL_PATH}") from e

class HousingFeatures(BaseModel):
    MedInc: float = Field(..., description="Median income in block")
    HouseAge: float = Field(..., description="Median house age")
    AveRooms: float = Field(..., description="Average number of rooms")
    AveBedrms: float = Field(..., description="Average number of bedrooms")
    Population: float = Field(..., description="Block population")
    AveOccup: float = Field(..., description="Average house occupancy")
    Latitude: float = Field(..., description="Latitude")
    Longitude: float = Field(..., description="Longitude")

    @field_validator("*")
    @classmethod
    def non_negative(cls, v: float) -> float:
        if v < 0:
            raise ValueError("Feature values must be non‑negative")
        return v

class PredictionResponse(BaseModel):
    prediction: float = Field(..., description="Predicted median house value")

def predict(features: HousingFeatures) -> PredictionResponse:
    model = load_model()
    input_df = pd.DataFrame([features.model_dump()], columns=[
        "MedInc", "HouseAge", "AveRooms", "AveBedrms",
        "Population", "AveOccup", "Latitude", "Longitude"
    ])
    pred = model.predict(input_df)[0]
    return PredictionResponse(prediction=float(pred))
