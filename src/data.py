import os
import pandas as pd
import numpy as np
from typing import Tuple


def load_data() -> pd.DataFrame:
    """Load the raw CSV dataset.

    The path can be overridden with the ``DATA_PATH`` environment variable.
    By default it expects the file under ``data/Tesla.csv`` relative to the
    project root.
    """
    default_path = os.path.join("data", "Tesla.csv")
    path = os.getenv("DATA_PATH", default_path)
    return pd.read_csv(path)


def _parse_date(df: pd.DataFrame) -> pd.DataFrame:
    """Parse the ``Date`` column and create ``day``, ``month`` and ``year``.

    The original notebook split the string manually; we use ``pd.to_datetime``
    which is more robust.
    """
    if "Date" not in df.columns:
        raise KeyError("'Date' column is required for preprocessing")
    dt = pd.to_datetime(df["Date"], errors="coerce")
    df = df.copy()
    df["day"] = dt.dt.day
    df["month"] = dt.dt.month
    df["year"] = dt.dt.year
    return df


def preprocess(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Perform the same feature engineering steps as the original notebook.

    Returns
    -------
    X : pd.DataFrame
        Feature matrix containing ``open-close``, ``low-high`` and
        ``is_quarter_end``.
    y : pd.Series
        Binary target where ``1`` indicates that the next day's closing price
        is higher than the current day's closing price.
    """
    df = df.copy()

    # Drop the column that is not needed for modelling
    if "Adj Close" in df.columns:
        df = df.drop(columns=["Adj Close"])

    # Date handling
    df = _parse_date(df)

    # Quarter‑end flag
    df["is_quarter_end"] = np.where(df["month"] % 3 == 0, 1, 0)

    # Feature engineering
    df["open-close"] = df["Open"] - df["Close"]
    df["low-high"] = df["Low"] - df["High"]

    # Target – 1 if next day's close is higher than today’s close
    df["target"] = np.where(df["Close"].shift(-1) > df["Close"], 1, 0)

    # Remove rows where the target could not be computed (last row)
    df = df.dropna(subset=["target"]).reset_index(drop=True)

    feature_cols = ["open-close", "low-high", "is_quarter_end"]
    X = df[feature_cols]
    y = df["target"].astype(int)
    return X, y
