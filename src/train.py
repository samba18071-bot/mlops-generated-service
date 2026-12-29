import os
from pathlib import Path
import joblib
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.model_selection import train_test_split

from .data import load_housing_data
from .mlflow_utils import start_mlflow_run, log_training_summary

MODEL_DIR = Path("models")
MODEL_PATH = MODEL_DIR / "model.pkl"

def train() -> None:
    """Train the regression model and log the run to MLflow."""
    X, y = load_housing_data()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=7
    )

    pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("model", GradientBoostingRegressor(
                n_estimators=150,
                learning_rate=0.05,
                random_state=7,
            )),
        ]
    )

    pipeline.fit(X_train, y_train)

    preds = pipeline.predict(X_test)
    rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
    mae = float(mean_absolute_error(y_test, preds))

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)

    params = {"n_estimators": 150, "learning_rate": 0.05, "random_state": 7}
    metrics = {"rmse": rmse, "mae": mae}

    with start_mlflow_run(experiment_name="CaliforniaHousing") as run:
        log_training_summary(params=params, metrics=metrics, model=pipeline)

if __name__ == "__main__":
    train()
