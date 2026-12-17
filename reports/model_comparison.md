# Model Comparison and Evaluation Report — Stroke Prediction (Member 3)

## 1. Problem Statement

Build a reproducible, leakage-free machine-learning pipeline to predict the binary `stroke` target on an imbalanced healthcare tabular dataset, prioritizing minority-class detection (`Recall`, `Precision`, `F1`, `PR-AUC`, and `ROC-AUC`) over raw accuracy. This is an academic prediction experiment and **not** a clinically validated diagnostic tool.

## 2. Dataset and Target Description

- **Source:** `data/raw/healthcare-dataset-stroke-data.csv` (5,110 records, 12 original columns).
- **Target (`stroke`):** `0` = No Stroke (4,861 records, 95.13%), `1` = Stroke (249 records, 4.87%).
- **Missingness:** Only `bmi` has missing values (201 rows, 3.93%).

## 3. Feature List and Excluded Identifier

- **Excluded identifier:** `id` (excluded from all features and model training).
- **Included features (10 total):**
  - Numerical (3): `age`, `avg_glucose_level`, `bmi`
  - Categorical (5): `gender`, `ever_married`, `work_type`, `Residence_type`, `smoking_status`
  - Binary (2): `hypertension`, `heart_disease`

## 4. Split Strategy

- **Stratified 80/20 split** (`random_state=42`, `stratify=y`) performed **before** any preprocessing:
  - **Training set:** 4,088 rows (`199` positive stroke cases, `3,889` negative cases; `4.87%` positive).
  - **Held-out test set:** 1,022 rows (`50` positive stroke cases, `972` negative cases; `4.89%` positive).

## 5. Preprocessing Pipeline

Implemented in [preprocessing.py](file:///home/alaar/Desktop/uni/pattern/Stroke-Prediction/src/preprocessing.py) using `ColumnTransformer`:
- **Numerical pipeline:** `SimpleImputer(strategy="median")` → `StandardScaler()`.
- **Categorical pipeline:** `SimpleImputer(strategy="most_frequent")` → `OneHotEncoder(handle_unknown="ignore")`.
- **Binary features:** `passthrough`.
- Fitted strictly inside training folds during cross-validation and on `X_train` only when refitting the final model.

## 6. Baseline Results

`DummyClassifier(strategy="most_frequent")` on 5-fold stratified CV:
- Accuracy: `0.9513` | Precision: `0.0000` | Recall: `0.0000` | F1: `0.0000` | ROC-AUC: `0.5000` | PR-AUC: `0.0487`.
- **Interpretation:** Predicting the majority class achieves 95.13% accuracy while catching **zero** stroke cases, proving why accuracy alone is misleading.

## 7. Candidate Models

Five candidate classifiers (all with `class_weight="balanced"`) were compared against `DummyClassifier`:
1. **Logistic Regression** (linear baseline, interpretable coefficients).
2. **Decision Tree** (`max_depth=5`, `min_samples_leaf=20`, non-linear interpretable rules).
3. **Random Forest** (`n_estimators=200`, `max_depth=8`, `min_samples_leaf=10`, variance reduction).
4. **Support Vector Machine (`SVC`, RBF kernel, `probability=True`)** (margin-based non-linear boundary).
5. **HistGradientBoostingClassifier** (`max_iter=150`, `max_depth=4`, `learning_rate=0.05`, boosted trees).

## 8. Imbalance Strategies

Compared on Logistic Regression using 5-fold stratified CV (with SMOTE applied strictly inside `imblearn.pipeline.Pipeline` training folds):

| Strategy | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| No Imbalance Handling (LR) | 0.9511 | 0.0000 | 0.0000 | 0.0000 | 0.8396 | 0.1922 |
| Class-Weighted (`balanced`) | 0.7388 | 0.1329 | **0.7890** | **0.2274** | 0.8387 | **0.1933** |
| Fold-Only SMOTE (LR + SMOTE) | 0.7439 | 0.1310 | 0.7540 | 0.2231 | 0.8363 | 0.1917 |

- Without imbalance handling, Logistic Regression predicts all negatives (`Recall = 0.0`).
- `class_weight="balanced"` outperformed fold-only SMOTE on Recall, F1, ROC-AUC, and PR-AUC without synthesizing fractional one-hot records.

## 9. Cross-Validation Method

- **5-fold `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`** on `X_train` (4,088 rows, ~40 positive cases per fold).

## 10. Hyperparameter Tuning

`GridSearchCV` on `X_train` optimizing `average_precision` (`PR-AUC`):

| Tuned Model | Best Parameters | CV PR-AUC | CV ROC-AUC | CV Recall | CV Precision | CV F1 |
|---|---|---:|---:|---:|---:|---:|
| Logistic Regression | `C=1.0` | 0.1933 ± 0.0389 | **0.8387** | 0.7890 | 0.1329 | 0.2274 |
| Random Forest | `max_depth=12, min_samples_leaf=20` | 0.1863 ± 0.0280 | 0.8386 | **0.8292** | 0.1325 | 0.2284 |
| SVM | `C=0.5, gamma=0.05` | 0.1960 ± 0.0376 | 0.8308 | 0.8091 | 0.1249 | 0.2163 |
| **HistGradientBoosting** | **`learning_rate=0.05, max_depth=4`** | **0.2116 ± 0.0352** | 0.8342 | 0.6885 | **0.1513** | **0.2478** |

**Selected model:** `HistGradientBoosting` (highest CV `PR-AUC = 0.2116` and highest CV `F1 = 0.2478`).

## 11. Threshold-Selection Method

Using **training-only out-of-fold (`cross_val_predict`)** probabilities from the selected `HistGradientBoosting` pipeline across thresholds `0.10` to `0.80` (step `0.05`):
- At `0.50` (default): Precision `0.1504`, Recall `0.6884`, F1 `0.2468`.
- At **`0.65` (selected, OOF F1-max)**: Precision `0.1896`, Recall `0.4925`, **F1 `0.2737`**.
- Threshold `0.65` was frozen before touching the test set.

## 12. Model Comparison (5-Fold Stratified CV on Training Set)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| DummyClassifier | 0.9513 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.0487 |
| Logistic Regression | 0.7388 | 0.1329 | 0.7890 | 0.2274 | **0.8387** | 0.1933 |
| Decision Tree | 0.6942 | 0.1192 | 0.7781 | 0.2048 | 0.7888 | 0.1485 |
| Random Forest | 0.7463 | 0.1385 | **0.8037** | 0.2362 | 0.8357 | 0.1800 |
| SVM | 0.7458 | 0.1216 | 0.6785 | 0.2062 | 0.7941 | 0.1521 |
| **HistGradientBoosting** | **0.7955** | **0.1513** | 0.6885 | **0.2478** | 0.8342 | **0.2116** |

## 13. Final Test-Set Results (Untouched Test Set, `N = 1,022`, `50` positives)

| Evaluation | Threshold | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| DummyClassifier | 0.50 | 0.9511 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.0489 |
| HistGradientBoosting (default) | 0.50 | 0.8131 | 0.1690 | **0.7200** | 0.2738 | 0.8427 | 0.2572 |
| **HistGradientBoosting (frozen)** | **0.65** | **0.8982** | **0.2453** | 0.5200 | **0.3333** | **0.8427** | **0.2572** |

- Figures: [test_roc_pr_curves.png](file:///home/alaar/Desktop/uni/pattern/Stroke-Prediction/reports/figures/test_roc_pr_curves.png), [test_confusion_matrix.png](file:///home/alaar/Desktop/uni/pattern/Stroke-Prediction/reports/figures/test_confusion_matrix.png)

## 14. Confusion Matrix Interpretation (Test Set @ `threshold = 0.65`)

- **True Negatives (TN = 892):** Correctly identified as non-stroke.
- **False Positives (FP = 80):** Flagged as positive without having a stroke (false alarms).
- **False Negatives (FN = 24):** Actual stroke cases missed by the model at `0.65` (48% of the 50 test positives).
- **True Positives (TP = 26):** Actual stroke cases correctly identified (`52.00%` Recall).
- **Trade-off note:** Lowering the threshold back toward `0.50` increases Recall to `72.00%` (`36/50` caught, `FN = 14`) at the cost of more false positives (`FP = 177`, Precision `16.90%`). Neither operating point is clinically safe on its own.

## 15. Limitations

- **Moderate Precision & PR-AUC (`0.2572`):** With only 4.87% positives and overlapping clinical profiles, false positives and false negatives remain substantial.
- **Small positive count per fold:** ~40 positive cases per CV fold introduces variance (`PR-AUC std = 0.0352`).
- **Non-clinical scope:** Probabilities are academic model scores, not medical diagnoses.

## 16. Conclusion

Member 3 delivered a complete, leakage-free `HistGradientBoosting` pipeline (`models/best_model.joblib`), frozen metadata (`models/model_metadata.json`), reusable prediction API (`src/predict.py`), automated `pytest` suite (5/5 passing), and reproducible evaluation artifacts ready for Members 4 and 5.
