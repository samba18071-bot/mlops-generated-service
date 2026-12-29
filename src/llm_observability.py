"""Reusable, dependency-free LLMOps observability helper (tokens, latency, cost, Prometheus)."""

import json
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path

MODEL_COST_PER_1K = {
    "gpt-4o-mini": (0.00015, 0.0006),
    "gpt-4o": (0.0025, 0.01),
    "openai/gpt-oss-120b": (0.00015, 0.0006),
    "default": (0.0002, 0.0008),
}


@dataclass
class LLMTrace:
    timestamp: float
    prompt_id: str
    prompt_version: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    estimated_cost_usd: float
    status: str


def estimate_cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    in_rate, out_rate = MODEL_COST_PER_1K.get(model, MODEL_COST_PER_1K["default"])
    return round((prompt_tokens / 1000.0) * in_rate + (completion_tokens / 1000.0) * out_rate, 6)


class LLMTelemetryStore:
    """Thread-safe in-memory + optional JSONL trace recorder for generated LLM services."""

    def __init__(self, trace_file: Path | None = None, max_traces: int = 200) -> None:
        self._lock = threading.Lock()
        self._trace_file = trace_file
        self._traces: deque[LLMTrace] = deque(maxlen=max_traces)
        self.total_calls = 0
        self.total_errors = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.latency_ms_sum = 0.0
        self.cost_usd_total = 0.0

    def record(
        self,
        prompt_id: str,
        prompt_version: str,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        latency_ms: float,
        ok: bool = True,
    ) -> LLMTrace:
        cost = estimate_cost_usd(model, prompt_tokens, completion_tokens)
        trace = LLMTrace(
            timestamp=round(time.time(), 3),
            prompt_id=prompt_id,
            prompt_version=prompt_version,
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=round(latency_ms, 2),
            estimated_cost_usd=cost,
            status="ok" if ok else "error",
        )
        with self._lock:
            self.total_calls += 1
            if not ok:
                self.total_errors += 1
            self.prompt_tokens += prompt_tokens
            self.completion_tokens += completion_tokens
            self.latency_ms_sum += latency_ms
            self.cost_usd_total += cost
            self._traces.appendleft(trace)
        if self._trace_file is not None:
            try:
                self._trace_file.parent.mkdir(parents=True, exist_ok=True)
                with self._trace_file.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(asdict(trace)) + "\n")
            except OSError:
                pass
        return trace

    def summary(self) -> dict[str, object]:
        with self._lock:
            avg_lat = round(self.latency_ms_sum / self.total_calls, 2) if self.total_calls else 0.0
            err_rate = round(self.total_errors / self.total_calls, 4) if self.total_calls else 0.0
            return {
                "total_calls": self.total_calls,
                "total_errors": self.total_errors,
                "error_rate": err_rate,
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "avg_latency_ms": avg_lat,
                "estimated_cost_usd": round(self.cost_usd_total, 6),
                "recent_traces": [asdict(t) for t in list(self._traces)[:20]],
            }

    def render_prometheus(self) -> str:
        s = self.summary()
        return "\n".join(
            [
                "# HELP llm_requests_total Total LLM inference requests.",
                "# TYPE llm_requests_total counter",
                f"llm_requests_total {s['total_calls']}",
                "# HELP llm_errors_total Total failed LLM inference requests.",
                "# TYPE llm_errors_total counter",
                f"llm_errors_total {s['total_errors']}",
                "# HELP llm_tokens_total Total LLM tokens processed.",
                "# TYPE llm_tokens_total counter",
                f'llm_tokens_total{{type="prompt"}} {s["prompt_tokens"]}',
                f'llm_tokens_total{{type="completion"}} {s["completion_tokens"]}',
                "# HELP llm_estimated_cost_usd_total Estimated USD token spend.",
                "# TYPE llm_estimated_cost_usd_total counter",
                f"llm_estimated_cost_usd_total {s['estimated_cost_usd']}",
                "# HELP llm_latency_ms_avg Average LLM request latency in ms.",
                "# TYPE llm_latency_ms_avg gauge",
                f"llm_latency_ms_avg {s['avg_latency_ms']}",
                "",
            ]
        )


telemetry = LLMTelemetryStore()
