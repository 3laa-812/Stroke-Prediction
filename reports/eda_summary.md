# Exploratory Data Analysis Summary — Stroke Prediction Dataset

## 1. Dataset Overview

- **Source:** `data/raw/healthcare-dataset-stroke-data.csv` (5,110 records, 12 original columns).
- **EDA scope:** `id` is excluded from all feature-relationship and correlation analyses, leaving 10 predictor features (7 categorical/binary, 3 numerical) and 1 binary target (`stroke`).
- **Missingness:** Only `bmi` contains missing values — **201 rows (3.93%)** overall (`161` in `No Stroke`, `40` in `Stroke`). All `bmi` summaries and plots below use observed non-null values (`n = 4,909`) and explicitly disclose this missingness.
- **Verification notebook:** [02_eda.ipynb](file:///home/alaar/Desktop/uni/pattern/Stroke-Prediction/notebooks/02_eda.ipynb)

## 2. Target Imbalance

| Class | Count | Percentage |
|---|---:|---:|
| `No Stroke (0)` | 4,861 | 95.13% |
| `Stroke (1)` | 249 | 4.87% |

- The target is **severely imbalanced** (ratio `19.52 : 1`). Accuracy alone is misleading; downstream modeling must use stratified splitting and prioritize Recall, Precision, F1-score, PR-AUC, and ROC-AUC.
- Figure: [target_distribution.png](file:///home/alaar/Desktop/uni/pattern/Stroke-Prediction/reports/figures/target_distribution.png)

## 3. Numerical Feature Analysis

| Feature | Group | N (observed) | Missing | Mean | Median | Std | Min | Q1 (25%) | Q3 (75%) | Max |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `age` | No Stroke (0) | 4,861 | 0 | 41.97 | 43.00 | 22.29 | 0.08 | 24.00 | 59.00 | 82.00 |
| `age` | Stroke (1) | 249 | 0 | 67.73 | 71.00 | 12.73 | 1.32 | 59.00 | 78.00 | 82.00 |
| `avg_glucose_level` | No Stroke (0) | 4,861 | 0 | 104.80 | 91.47 | 43.85 | 55.12 | 77.12 | 112.83 | 267.76 |
| `avg_glucose_level` | Stroke (1) | 249 | 0 | 132.54 | 105.22 | 61.92 | 56.11 | 79.79 | 196.71 | 271.74 |
| `bmi` | No Stroke (0) | 4,700 | 161 | 28.82 | 28.00 | 7.91 | 10.30 | 23.40 | 33.10 | 97.60 |
| `bmi` | Stroke (1) | 209 | 40 | 30.47 | 29.70 | 6.33 | 16.90 | 26.40 | 33.70 | 56.60 |

- **`age`:** Strongest numerical separator; stroke patients are substantially older (median 71.00 vs. 43.00 years).
- **`avg_glucose_level`:** Right-skewed with a bimodal-like upper tail in the stroke group (Q3 = 196.71 vs. 112.83 mg/dL).
- **`bmi`:** Slightly higher in the stroke group (median 29.70 vs. 28.00 kg/m²), with substantial overlap and higher missingness in the stroke group (16.06% vs. 3.31%).

## 4. Categorical Feature Analysis

| Feature | Category | Total | Stroke Cases | Stroke Rate (%) | No-Stroke Rate (%) |
|---|---|---:|---:|---:|---:|
| `hypertension` | `1` (Yes) | 498 | 66 | **13.25%** | 86.75% |
| `hypertension` | `0` (No) | 4,612 | 183 | 3.97% | 96.03% |
| `heart_disease` | `1` (Yes) | 276 | 47 | **17.03%** | 82.97% |
| `heart_disease` | `0` (No) | 4,834 | 202 | 4.18% | 95.82% |
| `ever_married` | `Yes` | 3,353 | 220 | **6.56%** | 93.44% |
| `ever_married` | `No` | 1,757 | 29 | 1.65% | 98.35% |
| `work_type` | `Self-employed` | 819 | 65 | **7.94%** | 92.06% |
| `work_type` | `Private` | 2,925 | 149 | 5.09% | 94.91% |
| `work_type` | `Govt_job` | 657 | 33 | 5.02% | 94.98% |
| `work_type` | `children` | 687 | 2 | 0.29% | 99.71% |
| `work_type` | `Never_worked` | 22 | 0 | 0.00% | 100.00% |
| `smoking_status` | `formerly smoked` | 885 | 70 | **7.91%** | 92.09% |
| `smoking_status` | `smokes` | 789 | 42 | 5.32% | 94.68% |
| `smoking_status` | `never smoked` | 1,892 | 90 | 4.76% | 95.24% |
| `smoking_status` | `Unknown` | 1,544 | 47 | 3.04% | 96.96% |
| `Residence_type` | `Urban` | 2,596 | 135 | 5.20% | 94.80% |
| `Residence_type` | `Rural` | 2,514 | 114 | 4.53% | 95.47% |
| `gender` | `Male` | 2,115 | 108 | 5.11% | 94.89% |
| `gender` | `Female` | 2,994 | 141 | 4.71% | 95.29% |
| `gender` | `Other` | 1 | 0 | 0.00% | 100.00% |

## 5. Feature-versus-Target Comparisons (Visualizations)

- Target imbalance: [target_distribution.png](file:///home/alaar/Desktop/uni/pattern/Stroke-Prediction/reports/figures/target_distribution.png)
- Age distribution & vs. stroke: [age_distribution.png](file:///home/alaar/Desktop/uni/pattern/Stroke-Prediction/reports/figures/age_distribution.png), [age_vs_stroke.png](file:///home/alaar/Desktop/uni/pattern/Stroke-Prediction/reports/figures/age_vs_stroke.png)
- Glucose vs. stroke: [glucose_vs_stroke.png](file:///home/alaar/Desktop/uni/pattern/Stroke-Prediction/reports/figures/glucose_vs_stroke.png)
- BMI vs. stroke (with missingness disclosed): [bmi_vs_stroke.png](file:///home/alaar/Desktop/uni/pattern/Stroke-Prediction/reports/figures/bmi_vs_stroke.png)
- Categorical features overview & key clinical indicators: [categorical_features_vs_stroke.png](file:///home/alaar/Desktop/uni/pattern/Stroke-Prediction/reports/figures/categorical_features_vs_stroke.png), [hypertension_vs_stroke.png](file:///home/alaar/Desktop/uni/pattern/Stroke-Prediction/reports/figures/hypertension_vs_stroke.png), [heart_disease_vs_stroke.png](file:///home/alaar/Desktop/uni/pattern/Stroke-Prediction/reports/figures/heart_disease_vs_stroke.png), [smoking_status_vs_stroke.png](file:///home/alaar/Desktop/uni/pattern/Stroke-Prediction/reports/figures/smoking_status_vs_stroke.png)

## 6. Correlation Analysis (Excluding `id`)

| Feature | Pearson `r` with `stroke` | Spearman `ρ` with `stroke` |
|---|---:|---:|
| `age` | `0.2453` | `0.2495` |
| `heart_disease` | `0.1349` | `0.1349` |
| `avg_glucose_level` | `0.1319` | `0.0825` |
| `hypertension` | `0.1279` | `0.1279` |
| `bmi` | `0.0424` | `0.0554` |

- **Direction & strength:** All numeric correlations with `stroke` are positive and weak-to-moderate (`age` is strongest at `~0.25`).
- **Limitations:** Pairwise correlation only measures linear (Pearson) or monotonic (Spearman) bivariate association, cannot capture non-linear interactions or categorical variables, and **does not prove causation**.
- Figure: [correlation_heatmap.png](file:///home/alaar/Desktop/uni/pattern/Stroke-Prediction/reports/figures/correlation_heatmap.png)

## 7. Statistical Test Results

### Categorical Features vs. `stroke` (Chi-Square & 2×2 Fisher's Exact)
- **Research question:** Is stroke occurrence independent of each categorical feature?
- **Hypotheses:** $H_0$: Feature and `stroke` are independent; $H_1$: They are associated.

| Feature | Test | df | Statistic | p-value | Min Expected | Cells < 5 | 2×2 Fisher Check | Interpretation |
|---|---|---:|---:|---:|---:|---:|---|---|
| `hypertension` | Chi-square | 1 | 81.6054 | `1.66e-19` | 24.27 | 0 | OR=3.70, `p=4.55e-15` | Strong statistical association |
| `heart_disease` | Chi-square | 1 | 90.2596 | `2.09e-21` | 13.45 | 0 | OR=4.71, `p=7.28e-15` | Strong statistical association |
| `ever_married` | Chi-square | 1 | 58.9239 | `1.64e-14` | 85.62 | 0 | OR=4.18, `p=7.61e-17` | Strong association (likely confounded by age) |
| `work_type` | Chi-square | 4 | 49.1635 | `5.40e-10` | 1.07 | 1 | N/A | Associated (1 cell < 5 due to `Never_worked`; `children` drives low rate) |
| `smoking_status` | Chi-square | 3 | 29.1473 | `2.09e-06` | 38.45 | 0 | N/A | Significant association (`formerly smoked` highest at 7.91%) |
| `Residence_type` | Chi-square | 1 | 1.0816 | `2.98e-01` | 122.50 | 0 | OR=1.15, `p=2.98e-01` | No statistically significant association |
| `gender` | Chi-square | 2 | 0.4726 | `7.90e-01` | 0.05 | 2 | N/A | No statistically significant association (2 cells < 5 due to `Other=1`) |

### Numerical Features vs. `stroke` (Mann–Whitney U, two-sided)
- **Research question:** Do the distributions of numerical features differ between stroke and non-stroke groups?
- **Hypotheses:** $H_0$: The two groups have the same distribution; $H_1$: The distributions differ. (Non-parametric Mann–Whitney U is used due to skewed distributions and unequal group sizes.)

| Feature | N (0 / 1) | U Statistic | p-value | Rank-Biserial `r` | Interpretation |
|---|---:|---:|---:|---:|---|
| `age` | 4,861 / 249 | 200,263.5 | `3.73e-71` | 0.6691 | Large effect; stroke group is significantly older |
| `avg_glucose_level` | 4,861 / 249 | 471,239.0 | `3.64e-09` | 0.2213 | Small-to-moderate effect; higher glucose in stroke group |
| `bmi` | 4,700 / 209 | 413,278.5 | `1.03e-04` | 0.1585 | Small effect; slightly higher BMI in stroke group (201 NaNs omitted) |

## 8. Main Findings

1. **Severe imbalance:** Only 4.87% (249/5,110) of records are positive stroke cases.
2. **Age dominates bivariate signal:** Strongest correlation (`0.25`) and largest Mann–Whitney effect (`r = 0.67`).
3. **Clinical comorbidities matter:** `heart_disease` (17.03% vs. 4.18%) and `hypertension` (13.25% vs. 3.97%) carry high stroke rates.
4. **Glucose & BMI:** `avg_glucose_level` is notably higher in stroke cases; `bmi` shows a weaker difference and non-uniform missingness (16.06% missing in stroke vs. 3.31% in non-stroke).
5. **Confounding:** Apparent associations in `ever_married` and `work_type` are likely confounded by age.

## 9. Modeling Implications (Hypotheses for Member 3)

- **Hypothesis 1:** Stratified splitting and imbalance-aware training (`class_weight="balanced"`, threshold tuning, or fold-safe resampling) will be necessary to achieve useful Recall on the minority class.
- **Hypothesis 2:** `age`, `avg_glucose_level`, `hypertension`, and `heart_disease` are likely top predictors, while `gender` and `Residence_type` may contribute little on their own.
- **Hypothesis 3:** Adding a missingness indicator for `bmi` alongside train-only median imputation is worth testing because `bmi` missingness is higher in stroke cases.
- **Hypothesis 4:** One-hot encoding must handle rare categories (`gender = Other`, `work_type = Never_worked`) safely via `handle_unknown="ignore"`.

## 10. Limitations

- **Association vs. causation:** Statistical tests and correlations establish association only, not causal risk factors.
- **Cross-sectional snapshot:** No temporal follow-up or medication history is available.
- **Missingness & `Unknown`:** 30.22% `Unknown` in `smoking_status` and 3.93% missing `bmi` limit subgroup precision.
- **Academic scope:** Findings are for machine-learning coursework only and must not be used for clinical decision-making.
