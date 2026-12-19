# Member 1 — Data Understanding and Data Quality Implementation Plan

## 1. Responsibility

Member 1 owns the first stage of the project: understanding the original dataset, validating its structure, documenting data quality, and communicating reliable findings to the rest of the team.

The existing notebook already inspects dimensions, data types, missing values, duplicates, unique values, target distribution, numerical distributions, and potential outliers. The goal is to make that work complete, consistent, reproducible, and documented.

## 2. Current gaps to address

1. The data dictionary is incomplete or not maintained as a standalone artifact.
2. BMI median imputation is performed directly in the exploratory dataframe. That is acceptable for a clearly labelled EDA copy, but it must not become the modeling dataset.
3. BMI outlier counts differ between the notebook and EDA report: one reports 126 and another 110. The calculation basis must be reconciled.
4. The PR description suggests cleaning/encoding/export steps that are not fully represented in the current notebook.
5. There is no complete standalone data-quality report.
6. The notebook's execution order should be checked by restarting the kernel and running all cells.

## 3. Implementation tasks

### Task 1 — Establish the raw dataset as the source of truth

- Load the original CSV from `data/raw/`.
- Never overwrite or save changes back to the original raw file.
- Record the dataset filename, source, dimensions, and load date.
- Use a separate dataframe for any exploratory transformation.
- Make the notebook runnable from a clean kernel.

### Task 2 — Create a complete data dictionary

Document every original column:

| Column | Type | Description | Treatment |
|---|---|---|---|
| `id` | Integer | Record identifier | Exclude from model features |
| `gender` | Categorical | Gender category | Encode for modeling |
| `age` | Numerical | Age in years | Keep |
| `hypertension` | Binary | Hypertension indicator | Validate and keep |
| `heart_disease` | Binary | Heart disease indicator | Validate and keep |
| `ever_married` | Categorical | Marriage status | Encode |
| `work_type` | Categorical | Employment category | Encode |
| `Residence_type` | Categorical | Urban or rural | Encode |
| `avg_glucose_level` | Numerical | Average glucose level | Keep |
| `bmi` | Numerical | Body mass index | Impute in training pipeline |
| `smoking_status` | Categorical | Smoking category | Encode |
| `stroke` | Binary target | Stroke indicator | Target, never a feature |

For each column, include:
- Meaning.
- Data type.
- Unique values or valid range.
- Missing-value count and percentage.
- Whether it is an identifier, feature, or target.
- Any unexpected values discovered.

### Task 3 — Audit missing values

For every column, calculate:
- Missing count.
- Missing percentage.
- Data type.

For BMI:
- Report missingness on the original raw column.
- Do not silently remove rows.
- Do not replace missing values in the raw dataframe.
- Explain that Member 3 will fit the median imputer on the training split only.

If an imputed copy is useful for a plot, name it clearly (for example, `eda_df`) and explain the transformation.

### Task 4 — Audit duplicates and identifiers

Check:
- Exact duplicate rows.
- Duplicate `id` values.
- Missing identifiers.
- Whether IDs appear to be unique record keys.

Do not assume duplicate IDs and duplicate rows mean the same thing. Report both checks separately.

Keep `id` available for tracing records if needed, but explicitly mark it as excluded from modeling features.

### Task 5 — Validate values and data types

Check:
- Expected target values (`0` and `1`).
- Expected binary values in `hypertension` and `heart_disease`.
- Unexpected categorical labels.
- Negative or impossible values in numerical fields.
- Data types and conversion failures.

Do not silently coerce or drop invalid observations. Report the issue and explain any cleaning decision.

### Task 6 — Reconcile outlier analysis

The existing BMI outlier counts differ:
- One analysis reports 126.
- Another reports 110.

Recalculate outlier counts consistently using the original, non-imputed BMI column. If counts are also calculated after imputation, label them separately.

For each numerical column, report:
- Q1.
- Q3.
- IQR.
- Lower bound: `Q1 - 1.5 * IQR`.
- Upper bound: `Q3 + 1.5 * IQR`.
- Number of observations outside the bounds.

Do not automatically delete outliers. An IQR outlier is not necessarily an invalid observation.

### Task 7 — Document target distribution

Report:
- Number of records with `stroke = 0`.
- Number of records with `stroke = 1`.
- Percentage of each class.
- A clear statement that the target is highly imbalanced.

The dataset has approximately 4.87% positive stroke records. Recalculate the exact percentage from the actual CSV rather than hardcoding it.

### Task 8 — Create the data-quality report

Create:

`reports/data_quality_report.md`

Required sections:
1. Dataset source and description.
2. Dataset dimensions.
3. Data dictionary.
4. Missing-value analysis.
5. Duplicate analysis.
6. Identifier analysis.
7. Invalid-value checks.
8. Outlier analysis.
9. Target distribution.
10. Decisions and recommendations for preprocessing.
11. Limitations and unresolved data-quality questions.

All reported numbers must be traceable to notebook calculations.

## 4. Expected repository changes

```text
notebooks/
└── 01_data_understanding.ipynb

reports/
└── data_quality_report.md
```

## 5. Acceptance criteria

- [ ] Notebook runs from top to bottom after restarting the kernel.
- [ ] Original raw dataset is unchanged.
- [ ] Data dictionary covers every original column.
- [ ] Missing values are reported with counts and percentages.
- [ ] BMI imputation in EDA is clearly separated from modeling preprocessing.
- [ ] Duplicate rows and duplicate IDs are checked separately.
- [ ] `id` is explicitly excluded from model features.
- [ ] BMI outlier discrepancy is resolved and explained.
- [ ] Outliers are not automatically deleted without justification.
- [ ] Data-quality report agrees with notebook outputs.
- [ ] PR describes only work that is actually implemented.

## 6. Handoff to Members 2 and 3

Provide:
- Confirmed dataset schema.
- Data dictionary.
- Missing-value and duplicate findings.
- Raw-versus-EDA transformation explanation.
- Outlier analysis and decisions.
- Known data-quality limitations.

Member 3 must still implement its own train-only preprocessing pipeline. Member 1's exploratory dataframe is not the training input.
