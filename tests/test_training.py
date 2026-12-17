"""Tests for training pipeline fitting, probability bounds, and model persistence."""

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.preprocessing import build_preprocessor


def test_pipeline_fit_predict_and_reload(tmp_path):
    X_sample = pd.DataFrame([
        {"gender": "Female", "age": 72.0, "hypertension": 1, "heart_disease": 1, "ever_married": "Yes",
         "work_type": "Private", "Residence_type": "Urban", "avg_glucose_level": 210.0, "bmi": 31.2, "smoking_status": "formerly smoked"},
        {"gender": "Male", "age": 25.0, "hypertension": 0, "heart_disease": 0, "ever_married": "No",
         "work_type": "Private", "Residence_type": "Rural", "avg_glucose_level": 85.0, "bmi": 22.5, "smoking_status": "never smoked"},
        {"gender": "Female", "age": 68.0, "hypertension": 1, "heart_disease": 0, "ever_married": "Yes",
         "work_type": "Self-employed", "Residence_type": "Urban", "avg_glucose_level": 195.0, "bmi": None, "smoking_status": "smokes"},
        {"gender": "Male", "age": 18.0, "hypertension": 0, "heart_disease": 0, "ever_married": "No",
         "work_type": "children", "Residence_type": "Rural", "avg_glucose_level": 78.0, "bmi": 19.0, "smoking_status": "Unknown"},
    ])
    y_sample = pd.Series([1, 0, 1, 0])

    pipe = Pipeline([
        ("preprocessor", build_preprocessor()),
        ("classifier", LogisticRegression(class_weight="balanced", max_iter=500, random_state=42)),
    ])
    pipe.fit(X_sample, y_sample)

    probs = pipe.predict_proba(X_sample)[:, 1]
    assert probs.shape == (4,)
    assert ((probs >= 0.0) & (probs <= 1.0)).all()

    model_file = tmp_path / "test_model.joblib"
    joblib.dump(pipe, model_file)
    loaded = joblib.load(model_file)
    loaded_probs = loaded.predict_proba(X_sample)[:, 1]
    assert (loaded_probs == probs).all()
