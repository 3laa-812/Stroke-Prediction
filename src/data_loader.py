"""Dataset loading and schema validation for Stroke Prediction."""

from pathlib import Path
from typing import Tuple
import pandas as pd

DATA_PATH = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "raw"
    / "healthcare-dataset-stroke-data.csv"
)

ID_COLUMN = "id"
TARGET_COLUMN = "stroke"

REQUIRED_COLUMNS = {
    "id",
    "gender",
    "age",
    "hypertension",
    "heart_disease",
    "ever_married",
    "work_type",
    "Residence_type",
    "avg_glucose_level",
    "bmi",
    "smoking_status",
    "stroke",
}


def load_dataset(path: Path | str = DATA_PATH) -> pd.DataFrame:
    """Load the raw stroke CSV and validate required columns and target values."""
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found: {csv_path}")

    df = pd.read_csv(csv_path)
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    target_values = set(df[TARGET_COLUMN].dropna().unique().tolist())
    if not target_values.issubset({0, 1}):
        raise ValueError(f"Unexpected target values in '{TARGET_COLUMN}': {sorted(target_values)}")

    return df


def split_features_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Separate predictor features (excluding id and stroke) from target."""
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Target column '{TARGET_COLUMN}' not found in dataframe.")

    drop_cols = [c for c in (TARGET_COLUMN, ID_COLUMN) if c in df.columns]
    X = df.drop(columns=drop_cols).copy()
    y = df[TARGET_COLUMN].copy()
    return X, y
