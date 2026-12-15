# Data Dictionary — Stroke Prediction Dataset

Source: Kaggle — fedesoriano/stroke-prediction-dataset (CC0: Public Domain)
File: `data/raw/healthcare-dataset-stroke-data.csv`
Shape: 5110 rows × 12 columns

| Column | Type | Description | Allowed Values / Range (observed) | Missing? | Notes |
| --- | --- | --- | --- | --- | --- |
| `id` | int64 | Patient identifier | 67 – 72,940 (5110 unique) | No | Drop before training |
| `gender` | category (str) | Gender | Female (2,994), Male (2,115), Other (1) | No | `Other` is a 1-row rare category |
| `age` | float64 | Age in years | 0.08 – 82.0 | No | 43 rows < 1 year, 856 < 18 |
| `hypertension` | binary int | Hypertension flag | 0 (4,612), 1 (498) | No | Binary flag |
| `heart_disease` | binary int | Heart disease flag | 0 (4,834), 1 (276) | No | Binary flag |
| `ever_married` | category (str) | Ever married | Yes (3,353), No (1,757) | No | |
| `work_type` | category (str) | Work type | Private (2,925), Self-employed (819), children (687), Govt_job (657), Never_worked (22) | No | `Never_worked` is rare |
| `Residence_type` | category (str) | Residence area | Urban (2,596), Rural (2,514) | No | |
| `avg_glucose_level` | float64 | Average glucose level | 55.12 – 271.74 (mean 106.15) | No | Right-skewed, high outliers |
| `bmi` | float64 | Body mass index | 10.3 – 97.6 (mean 28.89) | Yes — 201 (3.93%) | Needs imputation inside the pipeline |
| `smoking_status` | category (str) | Smoking status | never smoked (1,892), Unknown (1,544), formerly smoked (885), smokes (789) | No | `Unknown` = 30.2% |
| `stroke` | binary int | Target — stroke occurred | 0 (4,861), 1 (249) | No | Imbalanced 95.13% / 4.87% |
