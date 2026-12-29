import os
from pathlib import Path
import pandas as pd
from sklearn.datasets import fetch_california_housing

DATA_PATH = os.getenv("DATA_PATH", "data/california_housing.csv")

def _load_from_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)

def load_housing_data() -> tuple[pd.DataFrame, pd.Series]:
    """Load the California housing dataset.

    Returns
    -------
    X : pd.DataFrame
        Feature matrix.
    y : pd.Series
        Target vector.
    """
    csv_path = Path(DATA_PATH)
    if csv_path.is_file():
        df = _load_from_csv(csv_path)
        X = df.drop(columns=["MedHouseVal"])
        y = df["MedHouseVal"]
        return X, y

    # Fallback to sklearn's fetcher
    housing = fetch_california_housing(as_frame=True)
    df = housing.frame
    X = df.drop(columns=["MedHouseVal"])
    y = df["MedHouseVal"]
    return X, y
