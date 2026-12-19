"""Input validation for the Streamlit prediction form (Member 5).

Validation runs before any data reaches `src.predict.predict_stroke`, so invalid
records are rejected in the app instead of being silently passed to the model.
"""

import math
from numbers import Real
from typing import Any

from src.preprocessing import ALL_MODEL_FEATURES

GENDER_OPTIONS = ["Female", "Male", "Other"]
EVER_MARRIED_OPTIONS = ["No", "Yes"]
WORK_TYPE_OPTIONS = ["Govt_job", "Never_worked", "Private", "Self-employed", "children"]
RESIDENCE_OPTIONS = ["Rural", "Urban"]
SMOKING_OPTIONS = ["Unknown", "formerly smoked", "never smoked", "smokes"]
BINARY_OPTIONS = [0, 1]

# Hard limits: values outside these ranges are rejected.
NUMERIC_LIMITS = {
    "age": (0.0, 120.0),
    "avg_glucose_level": (30.0, 400.0),
    "bmi": (10.0, 100.0),
}

# Ranges observed in the training dataset; values outside are accepted but flagged.
OBSERVED_RANGES = {
    "age": (0.08, 82.0),
    "avg_glucose_level": (55.12, 271.74),
    "bmi": (10.3, 97.6),
}

FEATURE_LABELS = {
    "age": "Age",
    "avg_glucose_level": "Average glucose level",
    "bmi": "BMI",
    "gender": "Gender",
    "ever_married": "Ever married",
    "work_type": "Work type",
    "Residence_type": "Residence type",
    "smoking_status": "Smoking status",
    "hypertension": "Hypertension",
    "heart_disease": "Heart disease",
}

CATEGORICAL_OPTIONS = {
    "gender": GENDER_OPTIONS,
    "ever_married": EVER_MARRIED_OPTIONS,
    "work_type": WORK_TYPE_OPTIONS,
    "Residence_type": RESIDENCE_OPTIONS,
    "smoking_status": SMOKING_OPTIONS,
}


def _is_real_number(value: Any) -> bool:
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)


def validate_patient_input(patient_input: dict[str, Any]) -> list[str]:
    """Return a list of human-readable validation errors (empty when the record is valid)."""
    errors: list[str] = []

    missing = [feat for feat in ALL_MODEL_FEATURES if feat not in patient_input]
    if missing:
        errors.append(f"Missing required features: {', '.join(missing)}.")

    unexpected = sorted(set(patient_input) - set(ALL_MODEL_FEATURES))
    if unexpected:
        errors.append(f"Unexpected fields are not accepted by the model: {', '.join(unexpected)}.")

    for feat, (low, high) in NUMERIC_LIMITS.items():
        if feat not in patient_input:
            continue
        value = patient_input[feat]
        label = FEATURE_LABELS[feat]
        if feat == "bmi" and value is None:
            continue
        if not _is_real_number(value):
            errors.append(f"{label} must be a finite number.")
        elif feat == "age" and not (low < value <= high):
            errors.append(f"{label} must be greater than {low:g} and at most {high:g} years.")
        elif feat != "age" and not (low <= value <= high):
            unit = "mg/dL" if feat == "avg_glucose_level" else "kg/m²"
            suffix = ", or marked as unknown" if feat == "bmi" else ""
            errors.append(f"{label} must be between {low:g} and {high:g} {unit}{suffix}.")

    for feat, options in CATEGORICAL_OPTIONS.items():
        if feat in patient_input and patient_input[feat] not in options:
            errors.append(
                f"Invalid {FEATURE_LABELS[feat].lower()} '{patient_input[feat]}'. "
                f"Allowed values: {', '.join(options)}."
            )

    for feat in ("hypertension", "heart_disease"):
        if feat not in patient_input:
            continue
        value = patient_input[feat]
        if isinstance(value, bool) or value not in BINARY_OPTIONS:
            errors.append(f"{FEATURE_LABELS[feat]} must be 0 (No) or 1 (Yes).")

    return errors


def out_of_observed_range(patient_input: dict[str, Any]) -> list[str]:
    """Return notes for valid numeric values that fall outside the training data range."""
    notes: list[str] = []
    for feat, (low, high) in OBSERVED_RANGES.items():
        value = patient_input.get(feat)
        if _is_real_number(value) and not (low <= value <= high):
            notes.append(
                f"{FEATURE_LABELS[feat]} ({value:g}) is outside the range seen in the training "
                f"data ({low:g}–{high:g}); the prediction may be less reliable."
            )
    return notes
