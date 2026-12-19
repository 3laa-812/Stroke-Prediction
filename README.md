# Stroke Prediction

A university team machine learning project that estimates the probability of a stroke
from basic demographic and health information, and presents the data, model, and
predictions in an interactive Streamlit web application.

> **Academic disclaimer:** This project was built for educational purposes only. The model
> is **not** a medical device, is **not** clinically validated, and must **not** be used to
> diagnose, treat, or make decisions about any person's health. Anyone with health concerns
> or stroke symptoms should contact a qualified healthcare professional or emergency services.

## Project Overview

- **Dataset:** [Healthcare Stroke Dataset](data/raw/healthcare-dataset-stroke-data.csv),
  5,110 records and 12 original columns (`id`, 10 predictor features, and the `stroke` target).
  Only about 4.9% of records are stroke cases, so the data is strongly imbalanced.
- **Model:** a scikit-learn `Pipeline` (preprocessing + `HistGradientBoostingClassifier`)
  saved in `models/best_model.joblib`.
- **Decision threshold:** `0.65`, stored in `models/model_metadata.json`. Probabilities at or
  above the threshold are classified as stroke (class 1).
- **Evaluation:** test-set metrics, curves, calibration, and explainability results are in
  `reports/` (see `reports/evaluation_report.md` and `reports/model_comparison.md`).

### Model input features

The model takes these 10 raw features (patient `id` and the `stroke` target are excluded).
Imputation, scaling, and one-hot encoding are performed inside the saved pipeline.

| Column | Type | Allowed values |
| --- | --- | --- |
| `age` | numeric | greater than 0, up to 120 years |
| `avg_glucose_level` | numeric | 30 to 400 mg/dL |
| `bmi` | numeric, optional | 10 to 100 kg/m², or unknown (imputed by the pipeline) |
| `gender` | categorical | `Female`, `Male`, `Other` |
| `ever_married` | categorical | `No`, `Yes` |
| `work_type` | categorical | `Govt_job`, `Never_worked`, `Private`, `Self-employed`, `children` |
| `Residence_type` | categorical | `Rural`, `Urban` |
| `smoking_status` | categorical | `Unknown`, `formerly smoked`, `never smoked`, `smokes` |
| `hypertension` | binary | `0` = No, `1` = Yes |
| `heart_disease` | binary | `0` = No, `1` = Yes |

## Streamlit Application Features

The app (`app/streamlit_app.py`) is a single scrolling page with these sections:

1. **Home** – project introduction, snapshot statistics, and key features.
2. **Data Overview** – dataset shape, sample rows, column types, missing values, and
   descriptive statistics.
3. **Data Analysis Dashboard** – eight charts: stroke class balance, age distribution,
   glucose by stroke status, stroke by hypertension, stroke by heart disease, smoking status,
   BMI by stroke status, and age by stroke status.
4. **Stroke Risk Prediction** – a form for the 10 input features with validation, an
   optional "BMI is unknown" option, and a result card showing the stroke probability,
   predicted class, and decision threshold from the saved model.
5. **Model Performance** – saved test-set metrics, confusion matrix, ROC / Precision-Recall
   curves, threshold analysis, calibration, and feature importance, loaded from `reports/`.
6. **About** – project summary, workflow, technologies, and disclaimer.

The app only **loads** saved artifacts. It never retrains the model or recomputes metrics.

## Demo Screenshots

Captured from the running app (`streamlit run app/streamlit_app.py`). The prediction example
uses age 80, average glucose 228 mg/dL, hypertension, and heart disease.

| Section | Screenshot |
| --- | --- |
| Home Page | [01_home_page.png](screenshots/01_home_page.png), [02_home_key_features.png](screenshots/02_home_key_features.png) |
| Data Overview | [03_data_overview.png](screenshots/03_data_overview.png) |
| Data Analysis Dashboard | [04_dashboard_part1.png](screenshots/04_dashboard_part1.png), [05_dashboard_part2.png](screenshots/05_dashboard_part2.png) |
| Prediction Page | [06_prediction_page.png](screenshots/06_prediction_page.png) |
| Prediction Results | [07_prediction_results.png](screenshots/07_prediction_results.png) |
| Model Performance | [08_model_performance_metrics.png](screenshots/08_model_performance_metrics.png), [09_model_performance_curves.png](screenshots/09_model_performance_curves.png) |
| About Page | [10_about_page.png](screenshots/10_about_page.png) |

![Prediction result example](screenshots/07_prediction_results.png)

## Technologies

Python 3.12, pandas, NumPy, scikit-learn, imbalanced-learn (used during model
experimentation in `src/train.py`), joblib, Matplotlib, seaborn, Streamlit, Jupyter, and pytest.

## Folder Structure

```text
Stroke-Prediction/
├── app/
│   ├── streamlit_app.py        # Streamlit web application
│   └── input_validation.py     # Validation rules for the prediction form
├── data/
│   └── raw/
│       └── healthcare-dataset-stroke-data.csv
├── models/
│   ├── best_model.joblib       # Saved preprocessing + classifier pipeline
│   └── model_metadata.json     # Model name, features, and decision threshold
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_eda.ipynb
│   └── 03_model_experimentation.ipynb
├── reports/                    # Evaluation reports, CSV results, and figures/
├── screenshots/                # Demo screenshots of the Streamlit app
├── src/
│   ├── data_loader.py          # Dataset loading and schema checks
│   ├── preprocessing.py        # Preprocessing pipeline and feature lists
│   ├── train.py                # Model training and selection
│   ├── evaluate.py             # Metric helpers
│   ├── run_evaluation.py       # Independent evaluation and explainability
│   └── predict.py              # predict_stroke() used by the app
├── tests/                      # pytest test suite
├── pyproject.toml              # pytest configuration
├── requirements.txt
└── README.md
```

## Installation and Environment Setup

Requirements: Python 3.12 and Git.

> **Platform note:** Installation from `requirements.txt` has been verified on **Windows only**
> (fresh virtual environment, `pip check` clean, full test suite passing). The file pins
> `pywinpty==3.1.2`, a Windows-only Jupyter terminal dependency with no Linux or macOS
> wheels, so `pip install -r requirements.txt` is expected to fail on those systems until the
> team agrees on a cross-platform dependency list. On Linux or macOS, the Streamlit app can be
> run by installing only its runtime packages:
>
> ```bash
> pip install streamlit==1.68.0 scikit-learn==1.10.0 joblib==1.6.0 pandas==3.1.2 numpy==2.5.5 matplotlib==3.11.2
> ```
>
> This reduced setup has not been tested on Linux or macOS.

```bash
git clone https://github.com/3laa-812/Stroke-Prediction.git
cd Stroke-Prediction
python -m venv .venv
```

Activate the virtual environment:

```bash
# Windows (PowerShell)
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate
```

Install the dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Running the Streamlit Application

Run this from the project root with the virtual environment activated:

```bash
streamlit run app/streamlit_app.py
```

Streamlit prints a local URL (usually <http://localhost:8501>). Open it in a browser,
scroll to **Stroke Risk Prediction**, fill in the form, and press **Predict**.

The app expects these files to exist (they are included in the repository):

- `data/raw/healthcare-dataset-stroke-data.csv`
- `models/best_model.joblib` and `models/model_metadata.json`
- `reports/experiment_results.json` and `reports/figures/*.png`

## Using the Prediction Function in Python

```python
from src.predict import predict_stroke

result = predict_stroke({
    "age": 67.0,
    "avg_glucose_level": 228.69,
    "bmi": None,  # unknown BMI is imputed by the pipeline
    "gender": "Male",
    "ever_married": "Yes",
    "work_type": "Private",
    "Residence_type": "Urban",
    "smoking_status": "formerly smoked",
    "hypertension": 0,
    "heart_disease": 1,
})
# {'stroke_probability': ..., 'predicted_class': 0 or 1, 'threshold': 0.65}
```

## Running the Tests

```bash
python -m pytest -v
```

## Disclaimer

This application and model were developed as a university team project for learning
purposes. Predictions are statistical model outputs based on a small, imbalanced public
dataset. They are **not** medical advice, **not** a diagnosis, and **not** a substitute for
professional medical evaluation.
