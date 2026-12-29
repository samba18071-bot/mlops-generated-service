from contextlib import asynccontextmanager
from fastapi import FastAPI
from src.predict import HousingFeatures, PredictionResponse, predict, load_model

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Warm‑up model loading; ignore errors – endpoint will surface them.
    try:
        load_model()
    except Exception:
        pass
    yield

app = FastAPI(lifespan=lifespan, title="California Housing Regression API")

@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}

@app.post("/predict", response_model=PredictionResponse)
async def predict_endpoint(payload: HousingFeatures) -> PredictionResponse:
    return predict(payload)
