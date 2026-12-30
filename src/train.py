"""Training entry‑point for the low‑light enhancement project.

The original notebook does not contain a training phase – it works with a
pre‑built enhancement pipeline.  For the purpose of a production‑ready
repository we provide a *dummy* training script that demonstrates the
required MLflow integration while keeping the code completely CPU‑compatible.

The script:

1. Loads a small synthetic dataset (a few sample images) using ``src.data``.
2. Constructs a minimal ``sklearn`` pipeline that simply passes the data
   through – this satisfies the "log a sklearn model" requirement.
3. Logs hyper‑parameters, a dummy metric and the pipeline artifact to MLflow.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Any

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from src.data import get_exdark_images, load_image
from src.mlflow_utils import start_mlflow_run, log_training_summary


class IdentityTransformer(BaseEstimator, TransformerMixin):
    """A no‑op transformer used to build a trivial sklearn pipeline.

    The transformer accepts any input and returns it unchanged.  It exists
    solely so that we have a concrete ``model`` object to pass to
    ``log_training_summary``.
    """

    def fit(self, X, y=None):  # noqa: D401
        """Fit does nothing and returns ``self``."""
        return self

    def transform(self, X):  # noqa: D401
        """Return ``X`` unchanged."""
        return X


def _load_sample_data(limit: int = 5) -> list[bytes]:
    """Load a handful of images as raw ``bytes``.

    The function is deliberately lightweight – it reads at most *limit*
    images from the ExDark dataset (or returns an empty list if the data is
    missing).  The returned list can be used as a placeholder training set.
    """
    images: list[bytes] = []
    for img_path in get_exdark_images()[:limit]:
        try:
            img = load_image(img_path)
            # Encode to PNG bytes – this keeps the data in a serialisable form
            # without pulling in heavy image libraries.
            _, buf = cv2.imencode(".png", img)
            images.append(buf.tobytes())
        except Exception:
            # Silently skip unreadable files – training is only illustrative.
            continue
    return images


def train() -> None:
    """Execute the dummy training routine and log results to MLflow.

    The routine is intentionally simple: it creates a trivial sklearn pipeline
    and logs a single dummy metric (``dummy_accuracy``).  Real‑world projects
    would replace this block with actual model training code.
    """
    # ---------------------------------------------------------------------
    # 1️⃣  Prepare a tiny synthetic dataset
    # ---------------------------------------------------------------------
    training_data = _load_sample_data()
    # ``X`` is a list of raw image bytes; ``y`` is not used for this dummy run.
    X = training_data
    y = [0] * len(training_data)  # placeholder labels

    # ---------------------------------------------------------------------
    # 2️⃣  Build a minimal sklearn pipeline (IdentityTransformer)
    # ---------------------------------------------------------------------
    pipeline = Pipeline([
        ("identity", IdentityTransformer()),
        # ``FunctionTransformer`` is used to keep the pipeline serialisable.
        ("noop", FunctionTransformer(lambda x: x)),
    ])

    # Fit the pipeline – this is effectively a no‑op.
    pipeline.fit(X, y)

    # ---------------------------------------------------------------------
    # 3️⃣  Log everything to MLflow
    # ---------------------------------------------------------------------
    params: Dict[str, Any] = {
        "enhancer_type": "adaptive",
        "denoise_method": "bilateral",
        "conf_threshold": 0.25,
        "sample_count": len(X),
    }
    metrics: Dict[str, Any] = {"dummy_accuracy": 1.0}

    with start_mlflow_run(experiment_name="low_light_enhancement") as run:  # noqa: F841
        # ``log_training_summary`` will handle artifact storage for us.
        log_training_summary(params=params, metrics=metrics, model=pipeline)


if __name__ == "__main__":
    train()
