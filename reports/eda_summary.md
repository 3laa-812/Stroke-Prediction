# EDA Summary — Stroke Prediction Dataset

Generated from `notebooks/02_eda.ipynb` on the raw dataset (5,110 rows × 12 columns).

## Key Findings

1. Severe class imbalance: 249 stroke cases (4.87%) vs 4,861 non-cases (95.13%). Accuracy is misleading; optimize for Recall on the stroke class.
2. Age is the strongest feature: stroke patients average 67.73 years vs 41.97 for non-stroke (correlation 0.25).
3. Clinical flags matter: stroke rate is 13.25% with hypertension (vs 3.97%) and 17.03% with heart disease (vs 4.18%).
4. Glucose is elevated in the stroke group: mean 132.54 vs 104.80; median 105.22 vs 91.47.
5. BMI is weak on its own (correlation 0.04); 201 missing values (3.93%) and 110 IQR outliers, not handled here.
6. `smoking_status = Unknown` is 30.2% of the data and has the lowest stroke rate (3.04%) — a missing-value category, not a real status.
7. Rare categories: `gender = Other` (1 row), `work_type = Never_worked` (22 rows) — their rates are not reliable.
8. `ever_married = Yes` has a 6.56% stroke rate vs 1.65% for No, but this is confounded with age.
9. Outliers (IQR): `avg_glucose_level` 627 rows, `bmi` 110 rows, `age` 0 rows — left in place.
10. No strong collinearity among numeric features (max pairwise correlation 0.33, age–bmi).

## Patterns by Group

- **Age:** stroke group mean 67.73 (median 71.0) vs 41.97 (median 43.0); distributions barely overlap.
- **Hypertension:** 13.25% stroke rate (66/498) vs 3.97% (183/4,612).
- **Heart disease:** 17.03% stroke rate (47/276) vs 4.18% (202/4,834).
- **Smoking status:** formerly smoked 7.91% (70/885), smokes 5.32% (42/789), never smoked 4.76% (90/1,892), Unknown 3.04% (47/1,544).
- **Work type:** Self-employed 7.94% (65/819), Private 5.09% (149/2,925), Govt_job 5.02% (33/657), children 0.29% (2/687), Never_worked 0% (0/22).
- **Gender:** Male 5.11% (108/2,115), Female 4.71% (141/2,994), Other 0% (0/1).
- **Residence type:** Urban 5.20% (135/2,596) vs Rural 4.53% (114/2,514).
- **Ever married:** Yes 6.56% (220/3,353) vs No 1.65% (29/1,757) — confounded with age.

## Data Issues Relevant for Modeling

- **Class imbalance:** 4.87% positives — needs class weighting, resampling, or threshold tuning.
- **BMI missing:** 201 rows (3.93%) — impute inside the pipeline after the split.
- **BMI / glucose outliers:** 110 and 627 IQR outliers — keep, cap, or transform inside the pipeline; do not delete rows in EDA.
- **`smoking_status = Unknown`:** 1,544 rows (30.2%) — decide whether to keep as a level or treat as missing.
- **Rare categories:** `gender = Other` (1), `work_type = Never_worked` (22) — merge or drop with documentation.
- **`id`:** identifier, drop before training.

## Recommendations for Member 3

- Drop `id`; use a stratified train/test split on `stroke` before any preprocessing.
- Impute `bmi` (median) and scale numeric features inside a `Pipeline` fit on the training fold only.
- Encode categoricals with a fitted encoder; handle `gender = Other` and `smoking_status = Unknown` explicitly.
- Handle the class imbalance and evaluate with Recall / F1 / ROC-AUC / PR-AUC, not accuracy.
- Consider age-based interactions (age drives work_type, ever_married, and stroke rate).
- Do not treat correlations as causal; validate with cross-validation.
- Figures are in `reports/figures/` (`eda_*.png`).

