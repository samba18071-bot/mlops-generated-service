"""Reusable MLOps prediction & feature-drift monitoring helper."""

import math
import threading
import time
from collections import deque


class MLOpsMonitor:
    """Thread-safe prediction metrics and simple z-score feature drift checker."""

    def __init__(self, max_events: int = 500) -> None:
        self._lock = threading.Lock()
        self.predictions_total = 0
        self.errors_total = 0
        self.latency_ms_sum = 0.0
        self.drift_alerts_total = 0
        self._recent_latencies: deque[float] = deque(maxlen=max_events)
        self._baseline_stats: dict[str, tuple[float, float]] = {}

    def set_baseline(self, stats: dict[str, tuple[float, float]]) -> None:
        with self._lock:
            self._baseline_stats = dict(stats)

    def record_prediction(self, latency_ms: float, ok: bool = True, features: dict[str, float] | None = None) -> list[str]:
        drifted: list[str] = []
        with self._lock:
            self.predictions_total += 1
            if not ok:
                self.errors_total += 1
            self.latency_ms_sum += latency_ms
            self._recent_latencies.append(round(latency_ms, 2))
            if features and self._baseline_stats:
                for name, val in features.items():
                    if name in self._baseline_stats and isinstance(val, (int, float)) and math.isfinite(val):
                        mean, std = self._baseline_stats[name]
                        if std > 0 and abs(val - mean) / std > 3.5:
                            drifted.append(name)
                if drifted:
                    self.drift_alerts_total += 1
        return drifted

    def summary(self) -> dict[str, object]:
        with self._lock:
            avg_lat = round(self.latency_ms_sum / self.predictions_total, 2) if self.predictions_total else 0.0
            err_rate = round(self.errors_total / self.predictions_total, 4) if self.predictions_total else 0.0
            return {
                "timestamp": round(time.time(), 3),
                "predictions_total": self.predictions_total,
                "errors_total": self.errors_total,
                "error_rate": err_rate,
                "avg_latency_ms": avg_lat,
                "drift_alerts_total": self.drift_alerts_total,
            }

    def render_prometheus(self) -> str:
        s = self.summary()
        return "\n".join(
            [
                "# HELP ml_predictions_total Total model predictions served.",
                "# TYPE ml_predictions_total counter",
                f"ml_predictions_total {s['predictions_total']}",
                "# HELP ml_prediction_errors_total Total failed model predictions.",
                "# TYPE ml_prediction_errors_total counter",
                f"ml_prediction_errors_total {s['errors_total']}",
                "# HELP ml_drift_alerts_total Total feature drift anomalies detected (>3.5 sigma).",
                "# TYPE ml_drift_alerts_total counter",
                f"ml_drift_alerts_total {s['drift_alerts_total']}",
                "# HELP ml_prediction_latency_ms_avg Average prediction latency in ms.",
                "# TYPE ml_prediction_latency_ms_avg gauge",
                f"ml_prediction_latency_ms_avg {s['avg_latency_ms']}",
                "",
            ]
        )


monitor = MLOpsMonitor()
