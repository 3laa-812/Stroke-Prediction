"""Reusable prediction interface for Member 5 (Streamlit) and tests."""

import json
from pathlib import Path
from typing import Any, Dict, Tuple, Union
import joblib
import pandas as pd

from src.preprocessing import ALL_MODEL_FEATURES

DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "best_model.joblib"
DEFAULT_METADATA_PATH = Path(__file__).resolve().parents[1] / "models" / "model_metadata.json"


def load_model_and_metadata(
    model_path: Path | str = DEFAULT_MODEL_PATH,
    metadata_path: Path | str = DEFAULT_METADATA_PATH,
) -> Tuple[Any, Dict[str, Any]]:
    """Load the saved preprocessing+classifier pipeline and its JSON metadata."""
    m_path = Path(model_path)
    meta_path = Path(metadata_path)
    if not m_path.exists():
        raise FileNotFoundError(f"Saved model not found: {m_path}")
    if not meta_path.exists():
        raise FileNotFoundError(f"Model metadata not found: {meta_path}")

    pipeline = joblib.load(m_path)
    with open(meta_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    return pipeline, metadata


def validate_input_features(df: pd.DataFrame) -> pd.DataFrame:
    """Validate that all required model features are present and return ordered feature frame."""
    missing = set(ALL_MODEL_FEATURES) - set(df.columns)
    if missing:
        raise ValueError(f"Missing required input features: {sorted(missing)}")
    return df[ALL_MODEL_FEATURES].copy()


def predict_stroke(
    data: Union[Dict[str, Any], pd.DataFrame],
    model_path: Path | str = DEFAULT_MODEL_PATH,
    metadata_path: Path | str = DEFAULT_METADATA_PATH,
) -> Union[Dict[str, Any], pd.DataFrame]:
    """Predict stroke probability and binary class using the saved pipeline and threshold."""
    is_single_record = isinstance(data, dict)
    df = pd.DataFrame([data]) if is_single_record else data.copy()
    features_df = validate_input_features(df)

    pipeline, metadata = load_model_and_metadata(model_path, metadata_path)
    threshold = float(metadata["threshold"])
    probs = pipeline.predict_proba(features_df)[:, 1]
    preds = (probs >= threshold).astype(int)

    if is_single_record:
        return {
            "stroke_probability": float(probs[0]),
            "predicted_class": int(preds[0]),
            "threshold": threshold,
        }

    return pd.DataFrame({
        "stroke_probability": probs.astype(float),
        "predicted_class": preds.astype(int),
        "threshold": threshold,
    }, index=df.index)
