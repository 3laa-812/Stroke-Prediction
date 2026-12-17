# Data Quality Report — Healthcare Stroke Prediction Dataset

## 1. Dataset Source and Description

- **File:** `data/raw/healthcare-dataset-stroke-data.csv`
- **Source:** Healthcare Stroke Prediction Dataset (Kaggle / clinical-style tabular dataset)
- **Raw data policy:** The raw CSV file is treated as the single source of truth and is never modified or overwritten. All exploratory transformations (such as median BMI imputation for comparison) are performed on a separate copy (`eda_df`).
- **Verification notebook:** [01_data_understanding.ipynb](file:///home/alaar/Desktop/uni/pattern/Stroke-Prediction/notebooks/01_data_understanding.ipynb)

## 2. Dataset Dimensions

- **Rows (records):** 5,110
- **Columns (variables):** 12 (1 identifier, 10 input features, 1 binary target)

## 3. Data Dictionary

| Column | Dtype | Meaning | Range / Unique Values | Missing Count | Missing % | Role & Treatment |
|---|---|---|---|---:|---:|---|
| `id` | `int64` | Unique patient record identifier | `67` to `72940` | 0 | 0.00% | Identifier — **exclude from model features** |
| `gender` | `str` | Patient gender | `Male`, `Female`, `Other` | 0 | 0.00% | Categorical feature — encode |
| `age` | `float64` | Patient age in years (fractional for infants < 1 year) | `0.08` to `82.0` | 0 | 0.00% | Numerical feature — keep |
| `hypertension` | `int64` | Hypertension indicator (`0` = No, `1` = Yes) | `0`, `1` | 0 | 0.00% | Binary feature — validate & keep |
| `heart_disease` | `int64` | Heart disease indicator (`0` = No, `1` = Yes) | `0`, `1` | 0 | 0.00% | Binary feature — validate & keep |
| `ever_married` | `str` | Whether the patient has ever been married | `Yes`, `No` | 0 | 0.00% | Categorical feature — encode |
| `work_type` | `str` | Employment category | `Private`, `Self-employed`, `Govt_job`, `children`, `Never_worked` | 0 | 0.00% | Categorical feature — encode |
| `Residence_type` | `str` | Area of residence | `Urban`, `Rural` | 0 | 0.00% | Categorical feature — encode |
| `avg_glucose_level` | `float64` | Average blood glucose level (mg/dL) | `55.12` to `271.74` | 0 | 0.00% | Numerical feature — keep |
| `bmi` | `float64` | Body Mass Index (kg/m²) | `10.3` to `97.6` | 201 | 3.93% | Numerical feature — impute in training pipeline only |
| `smoking_status` | `str` | Smoking status | `never smoked`, `formerly smoked`, `smokes`, `Unknown` | 0 | 0.00% | Categorical feature — encode |
| `stroke` | `int64` | Target variable (`0` = No stroke, `1` = Stroke) | `0`, `1` | 0 | 0.00% | Binary target — **never a feature** |

## 4. Missing-Value Analysis

- **Only `bmi` has missing values:** 201 missing records out of 5,110 (**3.93%**).
- All other 11 columns have **0** missing values (0.00%).
- **Decision:** Rows with missing `bmi` are **not** dropped, and the raw dataset is **not** modified. In modeling, Member 3 must fit a `SimpleImputer(strategy="median")` inside a `scikit-learn` `Pipeline` using training folds only, preventing data leakage.

## 5. Duplicate Analysis

- **Exact duplicate rows:** 0 out of 5,110 records.
- No row deduplication is needed.

## 6. Identifier Analysis

- **Duplicate `id` values:** 0
- **Missing `id` values:** 0
- **Uniqueness:** `id` has 5,110 distinct values (`id.nunique() == len(raw_df)` is `True`), confirming it is a unique record key.
- **Decision:** Retain `id` only for record traceability in audits; explicitly **exclude `id` from all modeling features and correlation analyses**.

## 7. Invalid-Value Checks

- **Binary & Target columns (`hypertension`, `heart_disease`, `stroke`):** All contain strictly `{0, 1}`.
- **Categorical whitespace:** 0 leading or trailing whitespace issues across all 5 categorical columns.
- **Rare or special categorical labels:**
  - `gender`: `Female` (2,994), `Male` (2,115), `Other` (1). The single `Other` record is valid and kept; encoders should use `handle_unknown="ignore"` or explicit rare-category handling.
  - `work_type`: `Private` (2,925), `Self-employed` (819), `children` (687), `Govt_job` (657), `Never_worked` (22).
  - `smoking_status`: `never smoked` (1,892), `Unknown` (1,544 — **30.22%** of records), `formerly smoked` (885), `smokes` (789). `Unknown` represents unrecorded/unavailable smoking history and is preserved as an explicit category.
- **Numerical plausibility:**
  - `age`: 0 records `<= 0`; 43 records have `age < 1` year (minimum `0.08`, corresponding to ~1-month-old infants, which is valid in a general population dataset).
  - `avg_glucose_level`: 0 records `<= 0`; range `55.12` to `271.74` mg/dL (mean `106.15`, median `91.88`).
  - `bmi`: 0 records `<= 0`; range `10.30` to `97.60` kg/m² (mean `28.89`, median `28.10`). High BMI values (up to `97.6`) are extreme but not automatically deleted without clinical justification.

## 8. Outlier Analysis (and Reconciliation of BMI Counts)

Using the 1.5 × IQR rule (`[Q1 - 1.5 * IQR, Q3 + 1.5 * IQR]`):

| Feature / Basis | N | Q1 | Q3 | IQR | Lower Bound | Upper Bound | Outlier Count | Outlier % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `age` (raw) | 5,110 | 25.00 | 61.00 | 36.00 | -29.00 | 115.00 | 0 | 0.00% |
| `avg_glucose_level` (raw) | 5,110 | 77.25 | 114.09 | 36.84 | 21.98 | 169.36 | 627 | 12.27% |
| `bmi` (raw, non-imputed) | 4,909 | 23.50 | 33.10 | 9.60 | 9.10 | 47.50 | **110** | 2.24% |
| `bmi` (`eda_df`, median=28.1 imputed) | 5,110 | 23.80 | 32.80 | 9.00 | 10.30 | 46.30 | **126** | 2.47% |

**Reconciliation of the 110 vs. 126 BMI outlier discrepancy:**
- Calculating IQR on the **raw non-imputed `bmi` column** (N = 4,909) yields an upper bound of **47.50** and **110 outliers**.
- Calculating IQR on **`eda_df` after median imputation** (filling 201 missing values with `28.1`, N = 5,110) concentrates values at the center, narrowing the IQR from `9.60` to `9.00` and lowering the upper bound from `47.50` to **46.30**, which captures 16 additional observations (`46.30 < bmi <= 47.50`), resulting in **126 outliers**.
- **Decision:** Report **110** as the true raw BMI outlier count. Do **not** automatically delete IQR outliers, as elevated glucose and BMI values are clinically meaningful risk signals for stroke.

## 9. Target Distribution

| `stroke` | Label | Count | Percentage |
|---|---|---:|---:|
| `0` | No Stroke | 4,861 | 95.13% |
| `1` | Stroke | 249 | 4.87% |

- **Imbalance ratio:** `19.52 : 1` (No Stroke : Stroke).
- The target is **severely imbalanced**. Standard accuracy is misleading (a trivial majority-class classifier achieves 95.13% accuracy while catching 0 stroke cases). Downstream evaluation must prioritize Recall, Precision, F1-score, PR-AUC, and ROC-AUC.

## 10. Decisions and Recommendations for Preprocessing

1. **Source of truth:** Member 3 must load `data/raw/healthcare-dataset-stroke-data.csv` directly.
2. **Feature exclusion:** Drop `id` before modeling; never include `stroke` as a feature.
3. **Train/test split:** Perform a stratified train/test split before fitting any preprocessing step.
4. **Missing values:** Fit `SimpleImputer(strategy="median")` on `bmi` inside the training pipeline only.
5. **Encoding:** One-hot encode categorical features (`gender`, `ever_married`, `work_type`, `Residence_type`, `smoking_status`) with `handle_unknown="ignore"` so rare categories like `gender = Other` (1 row) are handled safely.
6. **Outliers:** Retain all observations; consider robust scaling or tree-based models rather than deleting valid high-risk records.

## 11. Limitations and Unresolved Data-Quality Questions

- **High `Unknown` smoking rate:** 30.22% (1,544 rows) have `smoking_status = "Unknown"`. It is unknown whether this reflects missing-at-random administrative gaps or specific subpopulations (e.g., children).
- **Rare category:** `gender = "Other"` appears only once (`id = 56156`), which cannot support reliable subgroup inference.
- **Extreme BMI values:** Values up to `97.6` kg/m² exist; without clinical source verification, we cannot confirm whether they represent severe obesity or data-entry artifacts, though retaining them avoids arbitrary data loss.
- **Non-clinical scope:** This dataset and any resulting model are strictly for academic machine-learning study, not clinical diagnosis.
