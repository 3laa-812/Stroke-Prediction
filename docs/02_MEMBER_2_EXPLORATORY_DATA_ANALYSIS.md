# Member 2 — Exploratory Data Analysis Implementation Plan

## 1. Responsibility

Member 2 owns the exploratory analysis: describing the feature distributions, studying how features relate to the target, producing clear visualizations, and documenting statistically responsible conclusions.

The existing notebook already includes numerical and categorical distributions, some feature-versus-stroke plots, correlation analysis, saved figures, and an EDA summary. The remaining work is to make the analysis consistently target-focused and reproducible.

## 2. Current gaps to address

1. The correlation heatmap includes `id`, which is an identifier rather than a meaningful measurement.
2. Categorical relationships with stroke are incomplete; the analysis should cover every categorical feature.
3. The target class distribution needs a dedicated visualization.
4. Several numerical comparisons in the written report do not have corresponding reproducible calculation cells.
5. BMI missingness is not clearly communicated in plots.
6. Statistical depth and interpretation need improvement.
7. The report must distinguish association from causation.

## 3. Implementation tasks

### Task 1 — Prepare an EDA-only dataframe

- Load the original CSV independently.
- Preserve the raw data.
- Exclude `id` from correlation and feature-relationship analysis.
- If BMI is imputed for a particular visualization, explicitly label that as an EDA-only transformation.
- Report the number of BMI observations available for each plot.

### Task 2 — Analyze the target distribution

Calculate:
- Stroke and no-stroke counts.
- Percentages of both classes.

Create:
- A count bar chart.
- A percentage bar chart or clearly annotated equivalent.

Explain the severe imbalance. The positive class is approximately 4.87% of the dataset; recalculate the exact percentage.

Suggested figure:
`reports/figures/target_distribution.png`

### Task 3 — Analyze all categorical features against stroke

Required features:
- `gender`
- `hypertension`
- `heart_disease`
- `ever_married`
- `work_type`
- `Residence_type`
- `smoking_status`

For each category, calculate:
1. Total number of records.
2. Number of stroke cases.
3. Stroke rate within the category.
4. No-stroke rate within the category.

Example:

```python
stroke_rate = (
    df.groupby("hypertension")["stroke"]
      .agg(["count", "sum", "mean"])
)

stroke_rate["stroke_percentage"] = (
    stroke_rate["mean"] * 100
)
```

Use the percentage within each category rather than comparing raw stroke counts alone. Raw counts can be misleading when category sizes differ.

Create clear bar charts or compact summary plots. Avoid overloading one figure with unreadable labels.

### Task 4 — Analyze numerical features against stroke

Required features:
- `age`
- `avg_glucose_level`
- `bmi`

For each feature, calculate separately for stroke and no-stroke groups:
- Count.
- Mean.
- Median.
- Standard deviation.
- Minimum and maximum.
- First and third quartiles.

Create:
- Distribution plots by target class.
- Boxplots by target class.
- Clear labels, units where applicable, and legends.

For BMI:
- State how many values are missing.
- Do not silently omit missing observations without mentioning them.
- If an imputed EDA copy is used, disclose the method and keep it separate from the raw data.

### Task 5 — Improve correlation analysis

Exclude `id`:

```python
numeric_df = df.drop(columns=["id"], errors="ignore")

correlation_matrix = numeric_df.select_dtypes(
    include="number"
).corr()
```

Consider Pearson correlation for approximately linear relationships and Spearman correlation for monotonic relationships or when more appropriate.

Explain:
- Correlation direction.
- Correlation strength.
- Limitations of pairwise correlation.
- Why correlation does not prove causation.

Suggested figure:
`reports/figures/correlation_heatmap.png`

### Task 6 — Add appropriate statistical tests

For categorical feature versus binary stroke:
- Start with Chi-square tests of independence.
- Inspect expected cell frequencies.
- If assumptions are not satisfied, use an appropriate alternative such as Fisher's exact test where applicable.

For numerical feature versus stroke:
- Consider Mann–Whitney U when distributional assumptions support a non-parametric comparison.
- Consider an independent-samples t-test only when its assumptions are reasonably satisfied.

For each test, report:
- Research question.
- Null hypothesis.
- Alternative hypothesis.
- Test name.
- Test statistic.
- P-value.
- Interpretation.
- Any assumption or limitation.

Do not report only “significant” or “not significant.” Explain what the test does and does not establish. Statistical association is not causation.

### Task 7 — Make findings reproducible

Every numerical claim in `reports/eda_summary.md` must have a corresponding calculation in the notebook.

Avoid manually typing values into the report if they cannot be traced to a reproducible result.

Recommended output tables:
- Target counts and percentages.
- Numerical summary by target.
- Categorical stroke rates.
- Statistical test summary.
- Missingness summary.

### Task 8 — Organize visualizations

Save relevant figures under:

`reports/figures/`

Suggested names:

```text
target_distribution.png
age_distribution.png
age_vs_stroke.png
glucose_vs_stroke.png
bmi_vs_stroke.png
hypertension_vs_stroke.png
heart_disease_vs_stroke.png
smoking_status_vs_stroke.png
categorical_features_vs_stroke.png
correlation_heatmap.png
```

Use descriptive titles, readable labels, appropriate scales, and consistent formatting. Do not create duplicate figures that add no new information.

### Task 9 — Update the EDA report

Update:

`reports/eda_summary.md`

Required sections:
1. Dataset overview.
2. Target imbalance.
3. Numerical feature analysis.
4. Categorical feature analysis.
5. Feature-versus-target comparisons.
6. Correlation analysis.
7. Statistical test results.
8. Main findings.
9. Modeling implications.
10. Limitations.

Modeling implications should be framed as hypotheses for Member 3 to test, not as proof that a feature will improve a model.

## 4. Expected repository changes

```text
notebooks/
└── 02_eda.ipynb

reports/
├── eda_summary.md
└── figures/
    ├── target_distribution.png
    ├── age_vs_stroke.png
    ├── glucose_vs_stroke.png
    ├── bmi_vs_stroke.png
    └── correlation_heatmap.png
```

The actual figure set may contain additional charts where they add value.

## 5. Acceptance criteria

- [ ] Every categorical feature is analyzed against stroke.
- [ ] Every numerical feature is compared between target groups.
- [ ] Target imbalance has a dedicated visualization.
- [ ] `id` is excluded from correlation analysis.
- [ ] BMI missingness is disclosed.
- [ ] Statistical tests are appropriate and their assumptions are considered.
- [ ] Every numerical report claim is reproducible from notebook cells.
- [ ] Interpretations do not claim causation.
- [ ] Figures are readable and consistently named.
- [ ] Notebook runs from a fresh kernel.
- [ ] EDA report agrees with notebook outputs.

## 6. Handoff to Members 3 and 4

Provide:
- Target distribution.
- Numerical summaries by target.
- Categorical stroke-rate tables.
- Statistical test results.
- Figures.
- Main findings and limitations.

Member 3 should use these findings to define experiments, not to manually alter the test set or make unsupported feature-selection decisions.
