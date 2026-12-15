# Data Quality Report

- Rows: 5110
- Columns: 12
- Duplicate rows: 0
- Duplicate ids: 0

## Missing Values

|     |   missing |   pct |
|:----|----------:|------:|
| bmi |       201 |  3.93 |

## Target Distribution

|   stroke |   count |   pct |
|---------:|--------:|------:|
|        0 |    4861 | 95.13 |
|        1 |     249 |  4.87 |

## Issues & Recommendations for Member 3

1. Drop `id` before training.
2. Split before preprocessing; use a stratified train/test split on `stroke`.
3. Impute `bmi` (201 missing, 3.93%) inside a Pipeline fit on the training fold only.
4. Encode categoricals; decide how to handle `gender = Other` and `smoking_status = Unknown`.
5. Handle class imbalance (249 positives, 4.87%); evaluate with Recall / F1 / ROC-AUC, not accuracy.
