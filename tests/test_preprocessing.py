"""Tests for leakage-free preprocessing pipeline."""

import numpy as np
import pandas as pd

from src.data_loader import load_dataset, split_features_target
from src.preprocessing import ALL_MODEL_FEATURES, build_preprocessor


def test_id_and_stroke_excluded_from_features():
    df = load_dataset()
    X, y = split_features_target(df)
    assert "id" not in X.columns
    assert "stroke" not in X.columns
    assert list(X.columns) == ALL_MODEL_FEATURES or set(X.columns) == set(ALL_MODEL_FEATURES)
    assert y.name == "stroke"


def test_missing_bmi_and_unknown_category_handled():
    train_df = pd.DataFrame([
        {
            "gender": "Female", "age": 65.0, "hypertension": 1, "heart_disease": 0,
            "ever_married": "Yes", "work_type": "Private", "Residence_type": "Urban",
            "avg_glucose_level": 180.0, "bmi": 29.0, "smoking_status": "never smoked",
        },
        {
            "gender": "Male", "age": 40.0, "hypertension": 0, "heart_disease": 0,
            "ever_married": "No", "work_type": "Govt_job", "Residence_type": "Rural",
            "avg_glucose_level": 95.0, "bmi": np.nan, "smoking_status": "smokes",
        },
    ])
    test_df = pd.DataFrame([
        {
            "gender": "NonBinaryTest", "age": 50.0, "hypertension": 0, "heart_disease": 1,
            "ever_married": "Yes", "work_type": "NewCategory", "Residence_type": "Urban",
            "avg_glucose_level": 110.0, "bmi": np.nan, "smoking_status": "Unknown",
        },
    ])

    preprocessor = build_preprocessor()
    X_train_t = preprocessor.fit_transform(train_df)
    X_test_t = preprocessor.transform(test_df)

    assert not np.isnan(X_train_t).any()
    assert not np.isnan(X_test_t).any()
    assert X_train_t.shape[1] == X_test_t.shape[1]
