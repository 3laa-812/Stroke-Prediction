# EDA Summary — Stroke Prediction Dataset

## Key Findings
1. Imbalance: 249 stroke cases (4.87%) vs 4,861 non-cases (95.13%).
2. Age is the strongest feature: mean 67.73 vs 41.97 (correlation 0.25).
3. Hypertension: 13.25% stroke rate vs 3.97%. Heart disease: 17.03% vs 4.18%.
4. Glucose higher in the stroke group: 132.54 vs 104.80.
5. BMI is weak (correlation 0.04); 201 missing values (3.93%).
6. `smoking_status = Unknown` is 30.2% of the data.
7. Rare categories: `gender = Other` (1 row), `work_type = Never_worked` (22 rows).
8. Outliers (IQR): glucose 627, bmi 110, age 0 — left in place.

## Patterns by Group
- Age: 67.73 vs 41.97 (mean).
- Hypertension: 13.25% (66/498) vs 3.97% (183/4,612).
- Heart disease: 17.03% (47/276) vs 4.18% (202/4,834).
- Smoking: formerly smoked 7.91%, smokes 5.32%, never smoked 4.76%, Unknown 3.04%.
- Work type: Self-employed 7.94%, Private 5.09%, Govt_job 5.02%, children 0.29%, Never_worked 0%.
- Gender: Male 5.11%, Female 4.71%, Other 0% (1 row).
- Residence: Urban 5.20% vs Rural 4.53%.
- Ever married: Yes 6.56% vs No 1.65% (confounded with age).

## Data Issues Relevant for Modeling
- Class imbalance: 4.87% positives.
- BMI missing: 201 rows (3.93%) — impute in the pipeline.
- BMI / glucose outliers: 110 and 627 — keep, cap, or transform in the pipeline.
- `smoking_status = Unknown`: 1,544 rows (30.2%).
- Rare categories: `gender = Other` (1), `work_type = Never_worked` (22).
- `id`: drop before training.

## Recommendations for Member 3
- Drop `id`; stratified train/test split before preprocessing.
- Impute `bmi` and scale numeric features inside a Pipeline.
- Encode categoricals; handle `gender = Other` and `smoking_status = Unknown` explicitly.
- Handle the imbalance; evaluate with Recall / F1 / ROC-AUC, not accuracy.
- Do not treat correlations as causal.
