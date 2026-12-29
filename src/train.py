from pathlib import Path
from typing import Tuple

import torch
import torch.nn as nn
import torch.optim as optim

from src.data import load_data
from src.mlflow_utils import start_mlflow_run, log_training_summary

MODEL_DIR = Path(__file__).resolve().parents[1] / "models"
MODEL_PATH = MODEL_DIR / "model.pt"

def build_model(input_dim: int = 2, hidden_dim: int = 5) -> nn.Module:
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, 1),
        nn.Sigmoid(),
    )

def train(
    epochs: int = 200,
    learning_rate: float = 0.01,
    hidden_dim: int = 5,
    experiment_name: str = "NeuralNetworkTraining",
) -> Tuple[nn.Module, float]:
    X_train, X_val, y_train, y_val = load_data()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(hidden_dim=hidden_dim).to(device)
    loss_fn = nn.MSELoss()
    optimizer = optim.SGD(model.parameters(), lr=learning_rate)

    X_train, y_train = X_train.to(device), y_train.to(device)
    X_val, y_val = X_val.to(device), y_val.to(device)

    with start_mlflow_run(experiment_name=experiment_name) as run:
        for epoch in range(1, epochs + 1):
            model.train()
            optimizer.zero_grad()
            preds = model(X_train)
            loss = loss_fn(preds, y_train)
            loss.backward()
            optimizer.step()

            model.eval()
            with torch.no_grad():
                val_preds = model(X_val)
                val_loss = loss_fn(val_preds, y_val)

            if epoch % 50 == 0 or epoch == 1:
                print(
                    f"Epoch {epoch}/{epochs} - Train loss: {loss.item():.4f} - Val loss: {val_loss.item():.4f}"
                )

        params = {
            "epochs": epochs,
            "learning_rate": learning_rate,
            "hidden_dim": hidden_dim,
            "device": str(device),
        }
        metrics = {"final_val_loss": val_loss.item()}
        log_training_summary(params=params, metrics=metrics)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), MODEL_PATH)
    return model, val_loss.item()
