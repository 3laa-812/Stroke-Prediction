# Data Dictionary — Stroke Prediction Dataset

Source: Kaggle — fedesoriano/stroke-prediction-dataset (CC0: Public Domain)
File: `data/raw/healthcare-dataset-stroke-data.csv`
Shape: 5110 rows × 12 columns

| Column | Type | Description | Values / Range | Missing? | Notes |
| --- | --- | --- | --- | --- | --- |
| `id` | int64 | Patient identifier | 67 – 72,940 | No | Drop before training |
| `gender` | category | Gender | Female, Male, Other | No | `Other` = 1 row |
| `age` | float64 | Age in years | 0.08 – 82.0 | No | |
| `hypertension` | binary | Hypertension flag | 0 / 1 | No | |
| `heart_disease` | binary | Heart disease flag | 0 / 1 | No | |
| `ever_married` | category | Ever married | Yes / No | No | |
| `work_type` | category | Work type | Private, Self-employed, children, Govt_job, Never_worked | No | `Never_worked` = 22 rows |
| `Residence_type` | category | Residence area | Urban / Rural | No | |
| `avg_glucose_level` | float64 | Average glucose level | 55.12 – 271.74 | No | |
| `bmi` | float64 | Body mass index | 10.3 – 97.6 | Yes — 201 (3.93%) | Impute in pipeline |
| `smoking_status` | category | Smoking status | never smoked, Unknown, formerly smoked, smokes | No | `Unknown` = 30.2% |
| `stroke` | binary | Target — stroke occurred | 0 / 1 | No | 249 positives (4.87%) |
