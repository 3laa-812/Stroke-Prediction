# Stroke Prediction — Master Implementation Plan

## Project context

**Project type:** Academic machine-learning project  
**Scope:** Advanced  
**Application:** Streamlit  
**Team size:** 5 members  
**Dataset:** Healthcare Stroke Prediction dataset (5,110 records, 12 columns)  
**Primary objective:** Build and evaluate a reproducible machine-learning pipeline that predicts the stroke target while handling severe class imbalance correctly.

This plan covers the remaining improvements for Members 1 and 2 and the complete machine-learning implementation assigned to Member 3. Members 4 and 5 consume the resulting model and evaluation artifacts.

## Execution principles

1. Keep the existing merged work on `main`; do not revert it.
2. Improve Members 1 and 2's existing notebooks rather than replacing them unnecessarily.
3. Member 3 must load the original CSV, not use a dataframe left in memory by an exploratory notebook.
4. Never fit imputers, encoders, scalers, feature selectors, resampling methods, or thresholds using the held-out test set.
5. Preserve the raw dataset unchanged.
6. Use reproducible Python source files for the actual pipeline; notebooks should explain experiments, not be the only way to run them.
7. Report actual metrics only. Never invent or estimate model results.
8. Describe the result as an academic prediction model, not a clinically validated diagnostic tool.

## Team workflow

```text
Member 1 — Data Understanding
    |
    v
Member 2 — Exploratory Data Analysis
    |
    v
Member 3 — Preprocessing and Machine Learning
    |
    v
Member 4 — Independent Evaluation and Error Analysis
    |
    v
Member 5 — Streamlit Application Integration
```

Members 1 and 2 can work in parallel. Member 3 can begin building the data-loading and pipeline skeleton while they finish, but should reconcile feature definitions and data-quality decisions before finalizing training.

## Recommended repository structure

```text
Stroke-Prediction/
├── data/
│   └── raw/
│       └── healthcare-dataset-stroke-data.csv
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_eda.ipynb
│   └── 03_model_experimentation.ipynb
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
├── models/
│   ├── best_model.joblib
│   └── model_metadata.json
├── reports/
│   ├── data_quality_report.md
│   ├── eda_summary.md
│   ├── model_comparison.md
│   └── figures/
├── tests/
│   ├── test_preprocessing.py
│   ├── test_training.py
│   └── test_prediction.py
├── requirements.txt
└── README.md
```

Create files as they are implemented; avoid empty placeholders.

## Suggested seven-day schedule

| Day | Member 1 | Member 2 | Member 3 |
|---|---|---|---|
| 1 | Data dictionary and validation | Target distribution | Data loader and split |
| 2 | Data-quality report | Categorical EDA | Preprocessing pipeline |
| 3 | Outlier/missing-value reconciliation | Numerical EDA | Baseline and first models |
| 4 | Notebook cleanup | Statistical tests | Imbalance and cross-validation |
| 5 | Final report | EDA report and figures | Tuning and threshold selection |
| 6 | Review integration | Review integration | Final model and test evaluation |
| 7 | Documentation verification | Documentation verification | Prediction function, tests, handoff |

## Branch strategy

```text
main
├── feature/m1-data-understanding-improvements
├── feature/m2-eda-improvements
└── feature/m3-ml-pipeline
```

Each member should:
1. Work only on their assigned branch.
2. Commit focused changes.
3. Open a pull request against `main`.
4. Explain what changed and how it was tested.
5. Ensure notebooks run from a fresh kernel.
6. Avoid overwriting another member's files.

Do not commit virtual environments, notebook checkpoints, local caches, or unnecessary generated files.

## Dependencies

Verify and maintain a minimal, compatible, tested `requirements.txt`. Expected packages:

```text
pandas
numpy
matplotlib
seaborn
scikit-learn
scipy
joblib
jupyter
imbalanced-learn
streamlit
pytest
```

`imbalanced-learn` is required only if the optional SMOTE experiment is implemented. Pin compatible versions after testing the complete environment; do not copy an unrelated full environment freeze.

## Handoff contracts

### Member 1 → Members 2 and 3
- Original dataset schema and data dictionary.
- Data-quality report.
- Missing-value and duplicate findings.
- Explanation of raw versus exploratory-imputed data.
- Identifier and invalid-value decisions.

### Member 2 → Members 3 and 4
- Reproducible EDA notebook.
- Target-focused summary tables.
- Statistical test results and interpretations.
- Figures and modeling implications.
- No claims of causation.

### Member 3 → Members 4 and 5
- Saved fitted preprocessing-plus-model pipeline.
- Model metadata, including selected threshold.
- Reproducible training/evaluation scripts.
- Cross-validation comparison.
- Untouched test-set metrics and confusion matrix.
- Reusable prediction function and input schema.

## Final definition of done

- [ ] Member 1's data-quality notebook and report agree.
- [ ] Member 2's EDA is target-focused and reproducible.
- [ ] `id` is excluded from model features and correlation analysis.
- [ ] Member 3's pipeline starts from the original CSV.
- [ ] All learned preprocessing is fitted only on training data.
- [ ] A DummyClassifier baseline is reported.
- [ ] Multiple classifiers are compared using stratified cross-validation.
- [ ] Imbalance handling is evaluated without leakage.
- [ ] Threshold selection uses training-only out-of-fold predictions.
- [ ] The test set is used only for final evaluation.
- [ ] The complete pipeline is saved and reloadable.
- [ ] Member 4 can reproduce the evaluation.
- [ ] Member 5 can integrate the saved pipeline without duplicating preprocessing.
- [ ] The limitations and non-clinical nature of the project are explicit.

## Academic interpretation and limitations

- Accuracy alone is misleading for this imbalanced dataset.
- Recall and precision must be discussed together.
- PR-AUC is particularly informative for the minority positive class.
- False negatives and false positives must be interpreted.
- Feature importance and statistical association do not establish causality.
- Predicted probabilities are not medical diagnoses.
- This academic model is not clinically validated and must not be used to make medical decisions.
