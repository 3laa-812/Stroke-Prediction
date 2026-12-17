"""Tests for reusable prediction function and input validation."""

import pytest

from src.predict import predict_stroke


def test_predict_stroke_valid_single_record():
    sample = {
        "gender": "Male",
        "age": 67.0,
        "hypertension": 0,
        "heart_disease": 1,
        "ever_married": "Yes",
        "work_type": "Private",
        "Residence_type": "Urban",
        "avg_glucose_level": 228.69,
        "bmi": 36.6,
        "smoking_status": "formerly smoked",
    }
    res = predict_stroke(sample)
    assert set(res.keys()) == {"stroke_probability", "predicted_class", "threshold"}
    assert 0.0 <= res["stroke_probability"] <= 1.0
    assert res["predicted_class"] in (0, 1)
    assert 0.0 < res["threshold"] < 1.0


def test_predict_stroke_missing_feature_raises_value_error():
    incomplete = {
        "gender": "Female",
        "age": 45.0,
    }
    with pytest.raises(ValueError, match="Missing required input features"):
        predict_stroke(incomplete)
