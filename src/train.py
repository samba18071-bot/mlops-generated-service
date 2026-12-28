import os
import joblib
from pathlib import Path
from typing import Tuple

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

from src.data import load_data, preprocess
from src.mlflow_utils import start_mlflow_run, log_training_summary


def _split_data(
    X: pd.DataFrame, y: pd.Series, test_size: float = 0.1, random_state: int = 2022
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    return train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )


def _build_pipeline() -> Pipeline:
    # The scaler is part of the pipeline so it is fitted only on the training set.
    return Pipeline([
        ("scaler", StandardScaler()),
        ("model", XGBClassifier(eval_metric="logloss")),
    ])


def train() -> None:
    # ---------------------------------------------------------------------
    # Load & preprocess data
    # ---------------------------------------------------------------------
    raw_df = load_data()
    X, y = preprocess(raw_df)

    # ---------------------------------------------------------------------
    # Train / validation split
    # ---------------------------------------------------------------------
    X_train, X_valid, y_train, y_valid = _split_data(X, y)

    # ---------------------------------------------------------------------
    # Model definition & training
    # ---------------------------------------------------------------------
    pipeline = _build_pipeline()
    pipeline.fit(X_train, y_train)

    # ---------------------------------------------------------------------
    # Evaluation
    # ---------------------------------------------------------------------
    train_auc = roc_auc_score(y_train, pipeline.predict_proba(X_train)[:, 1])
    valid_auc = roc_auc_score(y_valid, pipeline.predict_proba(X_valid)[:, 1])

    # ---------------------------------------------------------------------
    # MLflow tracking – the utilities are assumed to be provided elsewhere.
    # ---------------------------------------------------------------------
    with start_mlflow_run() as run:
        log_training_summary(
            run=run,
            params={"model": "XGBClassifier", "scaler": "StandardScaler"},
            metrics={"train_auc": train_auc, "valid_auc": valid_auc},
        )

    # ---------------------------------------------------------------------
    # Persist the trained pipeline for later inference
    # ---------------------------------------------------------------------
    model_dir = Path("models")
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "model.pkl"
    joblib.dump(pipeline, model_path)
    print(f"Model saved to {model_path}")


if __name__ == "__main__":
    train()
