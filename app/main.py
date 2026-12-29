from contextlib import asynccontextmanager
import os
from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field, field_validator
from src.guardrails import validate_input
from src.llm_observability import telemetry
from src.llm_app import chat_completion

@asynccontextmanager
async def lifespan(app: FastAPI):
    yield

app = FastAPI(lifespan=lifespan)

class ChatRequest(BaseModel):
    text: str = Field(..., description="User message to the LLM")

    @field_validator("text")
    @classmethod
    def non_empty(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("text must be a non‑empty string")
        return v

class ChatResponse(BaseModel):
    response: str

@app.get("/health")
async def health():
    return {"status": "ok"}

@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(payload: ChatRequest):
    # Guardrail validation (redundant but explicit)
    guard = validate_input(payload.text)
    if not guard.allowed:
        raise HTTPException(status_code=400, detail="input blocked by guardrails")
    # Ensure LLM credentials are present
    if not os.getenv("LLM_API_KEY"):
        raise HTTPException(status_code=503, detail="LLM API key not configured")
    result = chat_completion(payload.text)
    if "error" in result:
        raise HTTPException(status_code=500, detail=result["error"])
    return ChatResponse(response=result["response"])

@app.get("/metrics")
async def metrics():
    return PlainTextResponse(telemetry.render_prometheus())

@app.get("/monitor")
async def monitor():
    return telemetry.summary()
