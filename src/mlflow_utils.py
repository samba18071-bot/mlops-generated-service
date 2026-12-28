from contextlib import contextmanager
import importlib
import inspect
import os
import tempfile
from pathlib import Path
from typing import Any, Iterator

import joblib
import mlflow


@contextmanager
def start_mlflow_run(
    experiment_name: str = "default-experiment",
    run_name: str | None = None,
) -> Iterator[mlflow.ActiveRun]:
    """Configure MLflow tracking URI from environment and yield an active run."""
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)
    with mlflow.start_run(run_name=run_name) as run:
        yield run


def log_training_summary(
    params: dict[str, Any],
    metrics: dict[str, float],
    model: Any | None = None,
    artifact_path: str = "model",
    registered_model_name: str | None = None,
) -> None:
    """Log parameters, numeric metrics, and a model artifact using the matching MLflow flavor."""
    if params:
        mlflow.log_params(params)
    if metrics:
        mlflow.log_metrics(metrics)
    if model is None:
        return

    module_name = type(model).__module__.split(".")[0]
    flavor_map = {
        "xgboost": "mlflow.xgboost",
        "torch": "mlflow.pytorch",
        "sklearn": "mlflow.sklearn",
    }
    flavor_module_name = flavor_map.get(module_name)
    if flavor_module_name:
        flavor = importlib.import_module(flavor_module_name)
        sig = inspect.signature(flavor.log_model)
        kwargs: dict[str, Any] = {}
        if "name" in sig.parameters:
            kwargs["name"] = artifact_path
        else:
            kwargs["artifact_path"] = artifact_path
        if registered_model_name and "registered_model_name" in sig.parameters:
            kwargs["registered_model_name"] = registered_model_name
        flavor.log_model(model, **kwargs)
    else:
        with tempfile.TemporaryDirectory() as tmpdir:
            model_file = Path(tmpdir) / "model.joblib"
            joblib.dump(model, model_file)
            mlflow.log_artifact(str(model_file), artifact_path=artifact_path)
