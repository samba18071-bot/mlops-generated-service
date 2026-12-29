import os
import httpx
import yaml
from src.guardrails import validate_input, validate_output
from src.llm_observability import telemetry

# Load prompt registry once at import time
_PROMPT_REGISTRY_PATH = "prompts/registry.yaml"
with open(_PROMPT_REGISTRY_PATH, "r", encoding="utf-8") as _f:
    _PROMPT_REGISTRY = yaml.safe_load(_f) or {}

def _get_system_prompt(prompt_id: str = "default", version: str = "v1") -> str:
    """Retrieve a system prompt from the registry, falling back to a generic message."""
    prompts = _PROMPT_REGISTRY.get("prompts", {})
    prompt_entry = prompts.get(prompt_id, {})
    return prompt_entry.get("versions", {}).get(version, "You are a helpful assistant.")

def chat_completion(user_text: str) -> dict:
    """Validate input, call the LLM endpoint, apply output guardrails and record telemetry."""
    # Guardrail input
    input_check = validate_input(user_text)
    if not input_check.allowed:
        return {"error": "input blocked by guardrails", "flags": input_check.flags}

    sanitized_input = input_check.sanitized_text

    # Environment configuration
    api_key = os.getenv("LLM_API_KEY")
    base_url = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1")
    model = os.getenv("LLM_MODEL", "gpt-3.5-turbo")
    system_prompt = _get_system_prompt()

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": sanitized_input},
        ],
        "temperature": 0.2,
    }

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    # Perform request
    try:
        response = httpx.post(f"{base_url.rstrip('/')}/chat/completions", json=payload, headers=headers, timeout=30.0)
        response.raise_for_status()
        data = response.json()
        raw_output = data["choices"][0]["message"]["content"]
    except Exception as exc:
        # Record failed telemetry and re‑raise for the caller to handle
        telemetry.record(
            prompt_id="chat",
            prompt_version="v1",
            model=model,
            prompt_tokens=0,
            completion_tokens=0,
            latency_ms=0,
            ok=False,
        )
        raise exc

    # Guardrail output
    output_check = validate_output(raw_output)
    final_output = output_check.sanitized_text if output_check.allowed else output_check.flags

    # Record successful telemetry (token counts are placeholders)
    telemetry.record(
        prompt_id="chat",
        prompt_version="v1",
        model=model,
        prompt_tokens=0,
        completion_tokens=0,
        latency_ms=0,
        ok=True,
    )

    return {"response": final_output}
