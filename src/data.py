import os
from pathlib import Path
import pandas as pd
import numpy as np

DEFAULT_DATA_FILE = "Tesla.csv"

def _data_path() -> Path:
    env_path = os.getenv("DATA_PATH")
    if env_path:
        return Path(env_path)
    # Resolve relative to project root's data/ folder
    return Path(__file__).resolve().parents[1] / "data" / DEFAULT_DATA_FILE

def load_raw_data() -> pd.DataFrame:
    path = _data_path()
    if not path.is_file():
        raise FileNotFoundError(f"Data file not found at {path}")
    return pd.read_csv(path)

def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    # Parse date column if present
    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
        df["day"] = df["Date"].dt.day
        df["month"] = df["Date"].dt.month
        df["year"] = df["Date"].dt.year
    # Drop unused columns
    df = df.drop(columns=[col for col in ["Adj Close", "Date"] if col in df.columns], errors="ignore")
    # Feature engineering
    df["open_close"] = df["Open"] - df["Close"]
    df["low_high"] = df["Low"] - df["High"]
    df["is_quarter_end"] = np.where(df["month"] % 3 == 0, 1, 0)
    # Target: 1 if next day's close > today close
    df["target"] = np.where(df["Close"].shift(-1) > df["Close"], 1, 0)
    df = df.dropna(subset=["target"]).reset_index(drop=True)
    return df

def get_features_and_target(df: pd.DataFrame):
    feature_cols = ["open_close", "low_high", "is_quarter_end"]
    X = df[feature_cols].copy()
    y = df["target"].astype(int).copy()
    return X, y
