# Stroke Prediction — Team Handoff, Integration, and Quality Checklist

## 1. Purpose

This document defines how the outputs from Members 1, 2, and 3 are reviewed and passed to Members 4 and 5.

## 2. Handoff matrix

| From | To | Required handoff |
|---|---|---|
| Member 1 | Members 2 and 3 | Data dictionary, schema, missingness, duplicates, outliers, data-quality report |
| Member 2 | Members 3 and 4 | EDA notebook, target-focused tables, statistical tests, figures, conclusions |
| Member 3 | Member 4 | Fitted pipeline, scripts, model comparison, test metrics, confusion matrix, threshold |
| Member 3 | Member 5 | Saved pipeline, metadata, feature schema, prediction function |
| Member 4 | Whole team | Independent evaluation, error analysis, limitations, final performance interpretation |
| Member 5 | Whole team | Working Streamlit integration and user-facing demonstration |

## 3. Repository quality checks

Before merging a pull request:
- [ ] Branch is based on the latest relevant `main`.
- [ ] PR title and description explain the change.
- [ ] Only relevant files are included.
- [ ] No raw data modifications unless explicitly agreed.
- [ ] No credentials, local paths, virtual environments, or caches are committed.
- [ ] Notebooks execute from a fresh kernel.
- [ ] Source code imports successfully.
- [ ] Tests pass where applicable.
- [ ] Reports match reproducible outputs.
- [ ] No fabricated metrics or unsupported conclusions.

## 4. Data integrity checks

- [ ] Original dataset remains unchanged.
- [ ] Required columns are validated.
- [ ] `id` is excluded from modeling features.
- [ ] `stroke` is the target and never an input feature.
- [ ] Missing values are documented.
- [ ] BMI imputation for modeling is fitted only on training data.
- [ ] Outlier counts state whether they use raw or transformed data.
- [ ] No unexplained row deletion.

## 5. Machine-learning leakage checks

- [ ] Split happens before fitting transformations.
- [ ] Imputer is inside the fitted pipeline.
- [ ] Encoder is inside the fitted pipeline.
- [ ] Scaler is inside the fitted pipeline.
- [ ] Resampling, if used, happens inside training folds only.
- [ ] Cross-validation is stratified.
- [ ] Hyperparameter tuning uses training data only.
- [ ] Threshold selection uses training-only out-of-fold predictions.
- [ ] Test set is not used for model selection.
- [ ] Final test metrics are generated after decisions are frozen.

## 6. Evaluation checks

- [ ] DummyClassifier baseline is included.
- [ ] Precision is reported.
- [ ] Recall is reported.
- [ ] F1-score is reported.
- [ ] ROC-AUC is reported.
- [ ] PR-AUC / average precision is reported.
- [ ] Confusion matrix is reported.
- [ ] False positives and false negatives are explained.
- [ ] Cross-validation metrics are distinguished from test metrics.
- [ ] Limitations are documented.

## 7. Streamlit integration contract

Member 5 should:
1. Load the saved pipeline.
2. Load the selected threshold from metadata.
3. Validate form inputs against the expected feature schema.
4. Pass the input to the reusable prediction function.
5. Display the predicted class and model probability clearly.
6. Explain that the output is an academic prediction, not medical advice or diagnosis.
7. Avoid reimplementing imputation, encoding, or scaling in the UI.

The UI should not claim that a person has or does not have a stroke. Use careful wording such as “model prediction” and “estimated model probability,” with a visible academic-use limitation.

## 8. Final project review

The project is ready for final presentation when:
- All notebooks execute from a clean environment.
- The reports match the actual code and outputs.
- The model can be trained from the documented instructions.
- The saved model can be loaded in a separate process.
- The Streamlit application can make a prediction without notebook state.
- The team can explain the split, preprocessing, imbalance strategy, metrics, threshold, and limitations.
