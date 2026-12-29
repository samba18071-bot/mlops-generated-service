import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
import torch

def generate_synthetic_data(random_state: int = 42):
    rng = np.random.default_rng(random_state)
    machine_maintenance_hours = rng.uniform(5, 50, 500)
    training_hours = rng.uniform(2, 20, 500)
    efficiency_score = (0.4 * machine_maintenance_hours + 0.6 * training_hours) / 50
    X = np.column_stack((machine_maintenance_hours, training_hours))
    y = efficiency_score.reshape(-1, 1)
    return X, y

def load_data(test_size: float = 0.2, random_state: int = 42):
    X, y = generate_synthetic_data(random_state)
    X_train_np, X_val_np, y_train_np, y_val_np = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    scaler = MinMaxScaler()
    X_train_np = scaler.fit_transform(X_train_np)
    X_val_np = scaler.transform(X_val_np)

    X_train = torch.tensor(X_train_np, dtype=torch.float32)
    X_val = torch.tensor(X_val_np, dtype=torch.float32)
    y_train = torch.tensor(y_train_np, dtype=torch.float32)
    y_val = torch.tensor(y_val_np, dtype=torch.float32)

    return X_train, X_val, y_train, y_val
