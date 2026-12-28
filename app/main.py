from fastapi import FastAPI, HTTPException, Request
from src.predict import PredictionInput, PredictionOutput, load_model
from contextlib import asynccontextmanager

@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        model = load_model()
        app.state.model = model
    except FileNotFoundError:
        app.state.model = None
    yield
    # No cleanup required

app = FastAPI(lifespan=lifespan)

@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}

@app.post("/predict", response_model=PredictionOutput)
async def predict_endpoint(payload: PredictionInput) -> PredictionOutput:
    model = getattr(app.state, "model", None)
    if model is None:
        raise HTTPException(
            status_code=500,
            detail="Model not loaded – ensure that 'models/model.pkl' exists.",
        )
    prob = float(
        model.predict_proba(
            [[payload.open_close, payload.low_high, payload.is_quarter_end]]
        )[0, 1]
    )
    pred = int(prob >= 0.5)
    return PredictionOutput(prediction=pred, probability=prob)
