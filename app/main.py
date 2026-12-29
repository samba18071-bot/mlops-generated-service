from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse

from src.predict import PredictRequest, PredictResponse, _load_model, MODEL_PATH

app = FastAPI()

@app.get("/health")
async def health():
    return {"status": "ok"}

@app.post("/predict", response_model=PredictResponse)
async def predict_endpoint(request: PredictRequest):
    model = getattr(app.state, "model", None)
    if model is None:
        try:
            model = _load_model()
            app.state.model = model
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
    import torch
    input_tensor = torch.tensor([request.features], dtype=torch.float32)
    with torch.no_grad():
        output = model(input_tensor)
    return PredictResponse(prediction=output.item())
