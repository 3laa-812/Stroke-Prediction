"""Tests for the Member 5 Streamlit application and its input validation."""

import math
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from app.input_validation import out_of_observed_range, validate_patient_input
from src.predict import predict_stroke

APP_PATH = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")
APP_TIMEOUT = 120

VALID_INPUT = {
    "age": 45.0,
    "avg_glucose_level": 100.0,
    "bmi": 28.1,
    "gender": "Female",
    "ever_married": "Yes",
    "work_type": "Private",
    "Residence_type": "Urban",
    "smoking_status": "never smoked",
    "hypertension": 0,
    "heart_disease": 0,
}


# ---------------------------------------------------------------------------
# Input validation (Task 9)
# ---------------------------------------------------------------------------
def test_valid_input_has_no_errors():
    assert validate_patient_input(dict(VALID_INPUT)) == []


def test_unknown_bmi_is_accepted():
    assert validate_patient_input(dict(VALID_INPUT, bmi=None)) == []


@pytest.mark.parametrize(
    ("field", "value", "expected"),
    [
        ("age", 0.0, "Age must be greater than 0"),
        ("age", 150.0, "Age must be greater than 0"),
        ("age", "45", "Age must be a finite number"),
        ("age", math.nan, "Age must be a finite number"),
        ("avg_glucose_level", 10.0, "Average glucose level must be between 30"),
        ("avg_glucose_level", math.inf, "Average glucose level must be a finite number"),
        ("bmi", 5.0, "BMI must be between 10"),
        ("bmi", 150.0, "BMI must be between 10"),
        ("bmi", math.nan, "BMI must be a finite number"),
        ("gender", "Unknown", "Invalid gender"),
        ("ever_married", "Maybe", "Invalid ever married"),
        ("work_type", "Student", "Invalid work type"),
        ("Residence_type", "Suburban", "Invalid residence type"),
        ("smoking_status", "sometimes", "Invalid smoking status"),
        ("hypertension", 2, "Hypertension must be 0 (No) or 1 (Yes)"),
        ("hypertension", True, "Hypertension must be 0 (No) or 1 (Yes)"),
        ("heart_disease", -1, "Heart disease must be 0 (No) or 1 (Yes)"),
    ],
)
def test_invalid_values_are_rejected(field, value, expected):
    errors = validate_patient_input(dict(VALID_INPUT, **{field: value}))
    assert any(expected in err for err in errors), errors


def test_missing_and_unexpected_fields_are_rejected():
    record = dict(VALID_INPUT)
    del record["smoking_status"]
    record["id"] = 123
    errors = validate_patient_input(record)
    assert any("Missing required features: smoking_status" in err for err in errors), errors
    assert any("Unexpected fields" in err and "id" in err for err in errors), errors


def test_out_of_observed_range_flags_only_unusual_values():
    assert out_of_observed_range(dict(VALID_INPUT)) == []
    notes = out_of_observed_range(dict(VALID_INPUT, age=100.0, bmi=None))
    assert len(notes) == 1 and notes[0].startswith("Age (100)")


# ---------------------------------------------------------------------------
# Full Streamlit application (Task 14)
# ---------------------------------------------------------------------------
def _run_app() -> AppTest:
    at = AppTest.from_file(APP_PATH, default_timeout=APP_TIMEOUT)
    at.run()
    assert not at.exception, at.exception
    return at


def _number_input(at: AppTest, label_prefix: str):
    matches = [w for w in at.number_input if w.label.startswith(label_prefix)]
    assert len(matches) == 1, [w.label for w in at.number_input]
    return matches[0]


def _submit(at: AppTest) -> AppTest:
    predict_buttons = [b for b in at.button if b.label == "Predict"]
    assert len(predict_buttons) == 1
    predict_buttons[0].click().run()
    assert not at.exception, at.exception
    return at


def _metrics(at: AppTest) -> dict:
    return {m.label: m.value for m in at.metric}


def test_all_pages_render_without_errors():
    at = _run_app()
    assert not at.error, [e.value for e in at.error]
    assert not at.warning, [w.value for w in at.warning]

    markdown_text = " ".join(m.value for m in at.markdown)
    for section in (
        "Stroke Prediction Project",
        "Data Overview",
        "Data Analysis Dashboard",
        "Stroke Risk Prediction",
        "Model Performance",
        "About — Stroke Prediction",
    ):
        assert section in markdown_text, f"Missing section: {section}"

    # Data Overview loads the real dataset (5,110 rows x 12 columns)
    assert "5,110" in markdown_text
    assert len(at.dataframe) >= 5

    captions = " ".join(c.value for c in at.caption)
    assert "Median BMI is" in captions
    assert "Stroke cases are concentrated at older ages" in captions
    assert not at.metric, "No prediction should be shown before submitting the form"


def test_valid_submission_uses_saved_model():
    at = _submit(_run_app())
    assert not at.error, [e.value for e in at.error]

    metrics = _metrics(at)
    expected = predict_stroke(dict(VALID_INPUT))
    assert metrics["Stroke Probability"] == f"{expected['stroke_probability']:.1%}"
    assert metrics["Predicted Class"].startswith(str(expected["predicted_class"]))
    assert metrics["Decision Threshold"] == "0.65"
    assert any(s.value == "Prediction Result" for s in at.subheader)


def test_missing_bmi_submission():
    at = _run_app()
    at.checkbox[0].check()
    _submit(at)
    assert not at.error, [e.value for e in at.error]

    metrics = _metrics(at)
    expected = predict_stroke(dict(VALID_INPUT, bmi=None))
    assert metrics["Stroke Probability"] == f"{expected['stroke_probability']:.1%}"
    assert metrics["Decision Threshold"] == "0.65"

    summaries = [
        df.value for df in at.dataframe if {"Feature", "Column", "Value"}.issubset(df.value.columns)
    ]
    assert len(summaries) == 1
    summary = summaries[0]
    bmi_row = summary.loc[summary["Column"] == "bmi", "Value"].iloc[0]
    assert bmi_row.startswith("Unknown")


def test_invalid_input_blocks_prediction():
    at = _run_app()
    _number_input(at, "Age").set_value(0.0)
    _submit(at)

    assert len(at.error) == 1
    assert "prediction was not run" in at.error[0].value
    assert "Age must be greater than 0" in at.error[0].value
    assert not at.metric, "Invalid input must not produce a prediction"


def test_out_of_range_input_shows_note_and_still_predicts():
    at = _run_app()
    _number_input(at, "Average Glucose Level").set_value(350.0)
    _submit(at)

    assert any("outside the range seen in the training data" in i.value for i in at.info)
    assert "Stroke Probability" in _metrics(at)


def test_missing_model_is_reported_gracefully(monkeypatch):
    def _raise_missing(*_args, **_kwargs):
        raise FileNotFoundError("Saved model not found: models/best_model.joblib")

    monkeypatch.setattr("src.predict.predict_stroke", _raise_missing)
    at = _submit(_run_app())

    assert any("Model artifacts could not be found" in e.value for e in at.error)
    assert not at.metric
