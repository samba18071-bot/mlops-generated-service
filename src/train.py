import os
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import joblib
from src.mlflow_utils import start_mlflow_run, log_training_summary
from src import data as data_mod

def train_and_save(model_path: Path = Path(__file__).resolve().parents[1] / "models" / "model.pkl"):
    # Load and preprocess data
    df_raw = data_mod.load_raw_data()
    df = data_mod.preprocess(df_raw)
    X, y = data_mod.get_features_and_target(df)

    X_train, X_valid, y_train, y_valid = train_test_split(
        X, y, test_size=0.1, random_state=2022, stratify=y
    )

    pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000)),
        ]
    )
    pipeline.fit(X_train, y_train)

    # Compute metrics
    train_pred = pipeline.predict_proba(X_train)[:, 1]
    valid_pred = pipeline.predict_proba(X_valid)[:, 1]
    train_auc = roc_auc_score(y_train, train_pred)
    valid_auc = roc_auc_score(y_valid, valid_pred)

    # Log to MLflow
    with start_mlflow_run():
        log_training_summary(
            model=pipeline,
            params={"model_type": "LogisticRegression"},
            metrics={"train_auc": train_auc, "valid_auc": valid_auc},
        )

    # Persist model
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path)
    return model_path
