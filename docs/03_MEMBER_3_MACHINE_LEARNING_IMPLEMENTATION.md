# Member 3 — Complete Machine-Learning Implementation Plan

## 1. Responsibility and objective

Member 3 owns the complete machine-learning implementation.

The goal is to build a reproducible pipeline that:
1. Loads the original dataset.
2. Separates features and target.
3. Splits data without leakage.
4. Preprocesses numerical and categorical features.
5. Establishes a baseline.
6. Trains and compares multiple classifiers.
7. Evaluates class-imbalance strategies.
8. Performs cross-validation and hyperparameter tuning.
9. Selects a classification threshold using training-only information.
10. Evaluates the final model on an untouched test set.
11. Saves the fitted pipeline and metadata.
12. Exposes a reusable prediction function for Member 5.

The model is an academic prediction experiment, not a clinically validated diagnostic system.

## 2. Non-negotiable rules

- Load the original CSV, not a dataframe created by an exploratory notebook.
- Exclude `id` from model features.
- Never include `stroke` in the feature matrix.
- Split before fitting any preprocessing transformer.
- Fit imputers, encoders, scalers, feature selectors, and resampling methods only within training data or training folds.
- Do not use the test set for model selection, tuning, or threshold selection.
- Do not apply SMOTE before splitting.
- Keep the complete preprocessing-plus-classifier pipeline together when saving the model.
- Report actual metrics only.
- Do not select a model using accuracy alone.

## 3. Recommended structure

```text
src/
├── __init__.py
├── data_loader.py
├── preprocessing.py
├── train.py
├── evaluate.py
└── predict.py

notebooks/
└── 03_model_experimentation.ipynb

models/
├── best_model.joblib
└── model_metadata.json

reports/
└── model_comparison.md

tests/
├── test_preprocessing.py
├── test_training.py
└── test_prediction.py
```

## 4. Task 1 — Load and validate the original dataset

**File:** `src/data_loader.py`

Implement a reusable loader that:
- Reads the original CSV.
- Checks required columns.
- Checks that the target exists.
- Reports a clear error if the file is missing.
- Does not modify the raw file.

Example:

```python
from pathlib import Path
import pandas as pd

DATA_PATH = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "raw"
    / "healthcare-dataset-stroke-data.csv"
)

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


def load_dataset(path=DATA_PATH):
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    df = pd.read_csv(path)
    missing = REQUIRED_COLUMNS - set(df.columns)

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    return df
```

Before training, inspect dimensions, target values, missing values, duplicates, and class counts. Unexpected values should cause a clear validation warning or error, not silent deletion.

## 5. Task 2 — Separate features and target

```python
y = df["stroke"]
X = df.drop(columns=["stroke", "id"])
```

- `stroke` is the target and must never be in `X`.
- `id` is an identifier and must not be used as a predictor.
- Preserve the raw dataframe for traceability.

## 6. Task 3 — Create a stratified train/test split

The dataset is highly imbalanced, with approximately 4.87% positive stroke records. Use stratification to preserve the target proportions.

Recommended initial split: 80% training and 20% test.

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)
```

The exact class counts should be printed and recorded.

Use:
- Training data for preprocessing fitting, cross-validation, tuning, and threshold selection.
- Test data only for final evaluation.

Never use the test set to tune hyperparameters, select features, choose a threshold, or decide whether to use SMOTE.

## 7. Task 4 — Build the preprocessing pipeline

**File:** `src/preprocessing.py`

Feature groups:

Numerical:
- `age`
- `avg_glucose_level`
- `bmi`

Categorical:
- `gender`
- `ever_married`
- `work_type`
- `Residence_type`
- `smoking_status`

Binary:
- `hypertension`
- `heart_disease`

Suggested implementation:

```python
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERICAL_FEATURES = [
    "age",
    "avg_glucose_level",
    "bmi",
]

CATEGORICAL_FEATURES = [
    "gender",
    "ever_married",
    "work_type",
    "Residence_type",
    "smoking_status",
]

BINARY_FEATURES = [
    "hypertension",
    "heart_disease",
]

numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore")),
])

preprocessor = ColumnTransformer([
    ("num", numerical_pipeline, NUMERICAL_FEATURES),
    ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
    ("bin", "passthrough", BINARY_FEATURES),
])
```

The preprocessor must be fitted only as part of a pipeline fitted on training data. Scaling is important for models such as Logistic Regression and SVM. Tree-based models generally do not require scaling, but using a consistent pipeline is acceptable if documented.

## 8. Task 5 — Establish a baseline

Use `DummyClassifier(strategy="most_frequent")`.

```python
from sklearn.dummy import DummyClassifier

baseline = DummyClassifier(strategy="most_frequent")
```

Evaluate its metrics and confusion matrix. It demonstrates why high accuracy can be misleading: predicting the majority class for every record can achieve high accuracy while failing to identify positive cases.

## 9. Task 6 — Train candidate models

Start with a manageable set:

1. Logistic Regression.
2. Decision Tree.
3. Random Forest.
4. Support Vector Machine.
5. Gradient Boosting or HistGradientBoosting.

Suggested Logistic Regression pipeline:

```python
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

model = Pipeline([
    ("preprocessor", preprocessor),
    (
        "classifier",
        LogisticRegression(
            class_weight="balanced",
            max_iter=2000,
            random_state=42,
        ),
    ),
])
```

Use appropriate class-weight options for supported models. Tune tree depth, leaf size, number of estimators, regularization, and other relevant parameters using a limited, justified search space.

Do not train many algorithms merely to increase the number of models in the report. Explain why each candidate was included.

## 10. Task 7 — Evaluate class-imbalance strategies

Compare at least:
- No special imbalance handling as a reference.
- Class-weighted training.

Optional:
- SMOTE or a categorical-aware method such as SMOTENC.

SMOTE rules:
- Never apply it to the full dataset before splitting.
- Apply it only within the training folds.
- Use an `imblearn.pipeline.Pipeline` when combining resampling and model fitting during cross-validation.
- Ordinary SMOTE on one-hot encoded categorical variables may create invalid fractional category values. For mixed categorical and numerical data, use a suitable categorical-aware approach such as SMOTENC with correctly identified categorical features, or avoid resampling.
- Do not assume resampling will improve results.

Compare recall, precision, F1, and PR-AUC, not accuracy alone.

## 11. Task 8 — Cross-validation and tuning

Use stratified five-fold cross-validation on the training set:

```python
from sklearn.model_selection import StratifiedKFold

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42,
)
```

Recommended metrics:

```python
scoring = {
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
}
```

Use `GridSearchCV` or `RandomizedSearchCV` for a limited search. Record the mean and standard deviation across folds.

Prioritize recall and PR-AUC while considering precision and the operational implications of false positives. Do not optimize accuracy as the sole or primary objective.

Because the positive class is small, inspect the number of positive observations in each fold and interpret variability cautiously.

## 12. Task 9 — Evaluate using appropriate metrics

**File:** `src/evaluate.py`

Report:
- Accuracy.
- Precision.
- Recall.
- F1-score.
- ROC-AUC.
- Average precision / PR-AUC.
- Confusion matrix.
- Classification report.

Interpretation:
- Precision: among records predicted positive, how many are actually positive?
- Recall: among actual positive records, how many did the model identify?
- F1: harmonic mean of precision and recall.
- ROC-AUC: ranking discrimination across thresholds.
- PR-AUC: precision-recall performance, especially useful for imbalanced classes.
- Confusion matrix: true positives, true negatives, false positives, and false negatives.

Explain false negatives carefully. Do not claim that a particular recall level makes the model safe for medical use.

## 13. Task 10 — Select a classification threshold without test leakage

The default threshold is often 0.5, but it may not be the most useful operating point for this imbalanced dataset.

Threshold selection procedure:
1. Generate out-of-fold predicted probabilities for training observations.
2. Calculate precision, recall, and F1 at a range of thresholds.
3. Select a threshold using a documented criterion.
4. Freeze the threshold.
5. Refit the selected pipeline on all training data.
6. Evaluate once on the untouched test set.

Illustrative threshold analysis:

```python
import numpy as np
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
)

thresholds = np.arange(0.10, 0.81, 0.05)
threshold_results = []

for threshold in thresholds:
    predictions = (
        oof_probabilities >= threshold
    ).astype(int)

    threshold_results.append({
        "threshold": threshold,
        "precision": precision_score(
            y_train, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_train, predictions, zero_division=0
        ),
        "f1": f1_score(
            y_train, predictions, zero_division=0
        ),
    })
```

`oof_probabilities` must come from out-of-fold predictions. Do not fit a model on all training records and then use predictions on those same records for threshold selection.

For stronger methodological rigor, separate hyperparameter tuning and threshold selection or use nested cross-validation. For the project's schedule, a clearly documented OOF threshold-selection process is a practical baseline.

Threshold values such as 0.35 are examples only. The actual threshold must come from the experiment.

## 14. Task 11 — Train and save the final model

After selecting the model and threshold:
- Refit the selected pipeline on all training data.
- Keep the test set untouched.
- Save the complete fitted pipeline, including preprocessing.
- Save the threshold and configuration as metadata.

```python
import joblib

final_model.fit(X_train, y_train)

joblib.dump(
    final_model,
    "models/best_model.joblib",
)
```

Example metadata structure:

```json
{
  "model_name": "LogisticRegression",
  "threshold": 0.35,
  "target_column": "stroke",
  "excluded_features": ["id"],
  "random_state": 42,
  "test_size": 0.2,
  "cv_folds": 5,
  "positive_class": 1
}
```

The threshold is illustrative and must be replaced with the measured selected threshold.

## 15. Task 12 — Final evaluation on the untouched test set

Only after model and threshold decisions are frozen:
- Generate probabilities.
- Apply the selected threshold.
- Calculate final metrics.
- Create the confusion matrix.
- Create ROC and precision-recall curves.
- Compare the selected model with the baseline.

Do not change the model based on test results and continue presenting that same test result as an unbiased final evaluation. If the test results drive further model changes, a new independent test set is required for a fresh final assessment.

## 16. Task 13 — Build a reusable prediction function

**File:** `src/predict.py`

The function should:
- Load the saved pipeline.
- Validate required input features.
- Accept one record or a dataframe.
- Produce positive-class probability.
- Apply the saved threshold.
- Return probability, predicted class, and threshold.

Illustrative output:

```python
{
    "stroke_probability": 0.72,
    "predicted_class": 1,
    "threshold": 0.35
}
```

These values are examples, not actual model outputs.

The Streamlit application must call this function or the saved pipeline directly. It must not implement a second, inconsistent preprocessing system.

## 17. Task 14 — Add tests

`tests/test_preprocessing.py`
- Missing BMI values are handled.
- Unknown categorical values do not crash encoding.
- `id` and `stroke` are excluded from model inputs.
- Transformed data contains no unexpected missing values.

`tests/test_training.py`
- A small valid dataset can be used to fit the pipeline.
- Prediction shape is correct.
- Predicted probabilities are within [0, 1].
- Saved model can be loaded.

`tests/test_prediction.py`
- Valid input produces the expected output structure.
- Missing required features produce a clear error.
- Output includes probability, class, and threshold.

## 18. Task 15 — Document experiments

Create `reports/model_comparison.md` with:

1. Problem statement.
2. Dataset and target description.
3. Feature list and excluded identifier.
4. Split strategy.
5. Preprocessing pipeline.
6. Baseline results.
7. Candidate models.
8. Imbalance strategies.
9. Cross-validation method.
10. Hyperparameter tuning.
11. Threshold-selection method.
12. Model comparison.
13. Final test-set results.
14. Confusion matrix interpretation.
15. Limitations.
16. Conclusion.

Comparison table:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| DummyClassifier | — | — | — | — | — | — |
| Logistic Regression | — | — | — | — | — | — |
| Decision Tree | — | — | — | — | — | — |
| Random Forest | — | — | — | — | — | — |
| SVM | — | — | — | — | — | — |
| Gradient Boosting | — | — | — | — | — | — |

Populate with actual results. Clearly distinguish cross-validation results from final test results.

## 19. Expected deliverables

- `notebooks/03_model_experimentation.ipynb`
- `src/data_loader.py`
- `src/preprocessing.py`
- `src/train.py`
- `src/evaluate.py`
- `src/predict.py`
- `models/best_model.joblib`
- `models/model_metadata.json`
- `reports/model_comparison.md`
- `tests/test_preprocessing.py`
- `tests/test_training.py`
- `tests/test_prediction.py`

## 20. Member 3 completion checklist

- [ ] Original CSV loader and schema validation.
- [ ] Feature/target separation.
- [ ] Identifier excluded.
- [ ] Stratified train/test split.
- [ ] Train-only preprocessing pipeline.
- [ ] DummyClassifier baseline.
- [ ] At least four candidate classifiers.
- [ ] Class-weight experiments.
- [ ] Optional SMOTE experiment implemented without leakage, if selected.
- [ ] Stratified cross-validation.
- [ ] Hyperparameter tuning.
- [ ] Precision, recall, F1, ROC-AUC, PR-AUC and confusion matrix.
- [ ] Training-only out-of-fold threshold selection.
- [ ] Final pipeline fitted on training data.
- [ ] Untouched test-set evaluation.
- [ ] Model and metadata saved.
- [ ] Reusable prediction function.
- [ ] Automated tests.
- [ ] Model comparison report.

## 21. Handoff to Members 4 and 5

Member 4 receives:
- Training and evaluation scripts.
- Model comparison report.
- Cross-validation results.
- Final test predictions and metrics.
- Confusion matrix and curves.
- Selected threshold and limitations.

Member 5 receives:
- `best_model.joblib`.
- `model_metadata.json`.
- Input feature schema.
- Reusable prediction function.
- Instructions for loading and invoking the model.

## 22. Academic interpretation

A model that predicts every record as no-stroke may achieve high accuracy because the target is imbalanced. That is not a useful result for the project's objective.

The team must discuss recall and precision together, examine false negatives and false positives, and use PR-AUC alongside ROC-AUC.

Feature importance and statistical association do not prove causation. Predicted probabilities are not diagnoses. This model is for academic demonstration only and is not clinically validated.
