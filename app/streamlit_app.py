import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.input_validation import (
    BINARY_OPTIONS,
    EVER_MARRIED_OPTIONS,
    FEATURE_LABELS,
    GENDER_OPTIONS,
    RESIDENCE_OPTIONS,
    SMOKING_OPTIONS,
    WORK_TYPE_OPTIONS,
    out_of_observed_range,
    validate_patient_input,
)
from src.predict import predict_stroke

st.set_page_config(
    page_title="Stroke Prediction App",
    page_icon="🧠",
    layout="centered",
)

# Custom medical-themed styling using calm teal and slate tones
st.markdown(
    """
    <style>
        .block-container {
            padding-top: 2.2rem;
            padding-bottom: 2.5rem;
            max-width: 900px;
        }

        /* Hero banner */
        .hero-card {
            background: linear-gradient(135deg, #0f5c6e 0%, #1e8198 100%);
            color: #ffffff;
            padding: 2rem 2.2rem;
            border-radius: 16px;
            margin-bottom: 1.5rem;
            box-shadow: 0 6px 20px rgba(15, 92, 110, 0.14);
        }
        .hero-badge {
            display: inline-block;
            background-color: rgba(255, 255, 255, 0.18);
            color: #eef9fc;
            font-size: 0.78rem;
            font-weight: 600;
            letter-spacing: 0.05em;
            text-transform: uppercase;
            padding: 0.28rem 0.75rem;
            border-radius: 999px;
            margin-bottom: 0.9rem;
        }
        .hero-title {
            font-size: 2.15rem;
            font-weight: 700;
            line-height: 1.2;
            margin: 0 0 0.7rem 0;
            color: #ffffff;
        }
        .hero-subtitle {
            font-size: 1.02rem;
            line-height: 1.6;
            margin: 0;
            color: #e8f5f8;
            max-width: 680px;
        }

        /* Section headers */
        .section-title {
            color: #0f5c6e;
            font-size: 1.25rem;
            font-weight: 700;
            margin: 1.4rem 0 0.75rem 0;
            padding-bottom: 0.35rem;
            border-bottom: 2px solid #d5e8ed;
        }

        /* Snapshot stat cards */
        .stat-card {
            background-color: #f3f9fb;
            border: 1px solid #d3e6ec;
            border-radius: 12px;
            padding: 1rem 0.9rem;
            text-align: center;
            height: 100%;
            margin-bottom: 0.75rem;
        }
        .stat-value {
            color: #0f5c6e;
            font-size: 1.25rem;
            font-weight: 700;
            margin-bottom: 0.2rem;
            word-break: break-word;
        }
        .stat-label {
            color: #4f6473;
            font-size: 0.82rem;
            font-weight: 500;
        }

        /* Purpose & feature cards */
        .info-card {
            background-color: #ffffff;
            border: 1px solid #d8e8ed;
            border-left: 4px solid #1e8198;
            border-radius: 12px;
            padding: 1.15rem 1.25rem;
            margin-bottom: 0.9rem;
            height: 100%;
            box-shadow: 0 2px 8px rgba(15, 92, 110, 0.05);
        }
        .info-card-title {
            color: #163a46;
            font-size: 1.02rem;
            font-weight: 700;
            margin: 0 0 0.45rem 0;
        }
        .info-card-text {
            color: #455a69;
            font-size: 0.93rem;
            line-height: 1.55;
            margin: 0;
        }
        .status-tag {
            display: inline-block;
            background-color: #e6f3f7;
            color: #0f5c6e;
            font-size: 0.72rem;
            font-weight: 600;
            padding: 0.18rem 0.55rem;
            border-radius: 999px;
            margin-top: 0.65rem;
        }

        /* Disclaimer banner */
        .disclaimer-box {
            background-color: #fff9ec;
            border: 1px solid #edd294;
            border-left: 4px solid #d49b2a;
            border-radius: 10px;
            padding: 0.95rem 1.15rem;
            margin-top: 1.4rem;
            color: #5f4710;
            font-size: 0.9rem;
            line-height: 1.5;
        }
        .disclaimer-box strong {
            color: #4a3508;
        }

        /* Subtle footer spacing */
        .footer-note {
            text-align: center;
            color: #6b7f8c;
            font-size: 0.82rem;
            margin-top: 1.5rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# 1. Hero section: clear heading & plain-English introduction
st.markdown(
    """
    <div class="hero-card">
        <div class="hero-badge">University Machine Learning Project</div>
        <h1 class="hero-title">Stroke Prediction Project</h1>
        <p class="hero-subtitle">
            Welcome! This application explores how machine learning can analyze
            basic demographic and health information to estimate stroke risk.
            Our goal is to turn data into clear, understandable insights that
            support learning and awareness about stroke-related risk factors.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# 2. Quick project snapshot using verified repository details
st.markdown('<div class="section-title">Project Snapshot</div>', unsafe_allow_html=True)

stat_cols = st.columns(4)
snapshot_items = [
    ("5,110", "Dataset Records"),
    ("10", "Health Input Features"),
    ("HistGB", "Selected Model"),
    ("0.65", "Decision Threshold"),
]
for col, (value, label) in zip(stat_cols, snapshot_items):
    with col:
        st.markdown(
            f"""
            <div class="stat-card">
                <div class="stat-value">{value}</div>
                <div class="stat-label">{label}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

# 3. Project purpose section
st.markdown('<div class="section-title">Purpose of the Project</div>', unsafe_allow_html=True)

purpose_col1, purpose_col2 = st.columns(2)
with purpose_col1:
    st.markdown(
        """
        <div class="info-card">
            <div class="info-card-title">Why Stroke Prediction Matters</div>
            <p class="info-card-text">
                A stroke is a serious medical event that requires timely awareness
                and prevention. Studying patterns in age, blood glucose, BMI,
                cardiovascular history, and lifestyle factors helps highlight which
                characteristics are most associated with higher stroke risk.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

with purpose_col2:
    st.markdown(
        """
        <div class="info-card">
            <div class="info-card-title">What This Project Demonstrates</div>
            <p class="info-card-text">
                Built as a collaborative university team project, this repository
                connects data understanding, exploratory data analysis (EDA),
                leakage-free preprocessing, model training and evaluation, and an
                accessible Streamlit web interface in one cohesive workflow.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

# 4. Key features (all implemented in the sections below)
st.markdown('<div class="section-title">Key Features</div>', unsafe_allow_html=True)

feat_row1_col1, feat_row1_col2 = st.columns(2)
with feat_row1_col1:
    st.markdown(
        """
        <div class="info-card">
            <div class="info-card-title">Risk Estimation Interface</div>
            <p class="info-card-text">
                Enter patient demographic and health details to receive an estimated
                stroke probability and predicted class from the team's trained
                HistGradientBoosting pipeline at the 0.65 decision threshold, with
                input validation and support for unknown BMI.
            </p>
            <span class="status-tag">Available · Stroke Risk Prediction</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

with feat_row1_col2:
    st.markdown(
        """
        <div class="info-card">
            <div class="info-card-title">Exploratory Data Insights</div>
            <p class="info-card-text">
                Review visual summaries of the stroke dataset, including class
                imbalance (4.87% positive cases) and how age, glucose, BMI,
                hypertension, and heart disease relate to stroke outcomes.
            </p>
            <span class="status-tag">Available · Data Overview &amp; Dashboard</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

feat_row2_col1, feat_row2_col2 = st.columns(2)
with feat_row2_col1:
    st.markdown(
        """
        <div class="info-card">
            <div class="info-card-title">Model Evaluation &amp; Explainability</div>
            <p class="info-card-text">
                Inspect model quality through precision, recall, F1 score, ROC/PR
                curves, calibration checks, threshold analysis, and permutation
                feature importance—going beyond simple accuracy.
            </p>
            <span class="status-tag">Available · Model Performance</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

with feat_row2_col2:
    st.markdown(
        """
        <div class="info-card">
            <div class="info-card-title">Reliable &amp; Responsible Design</div>
            <p class="info-card-text">
                Built around a clean scikit-learn preprocessing pipeline with
                automatic imputation and encoding, explicit probability thresholds,
                and clear disclaimers emphasizing academic, non-clinical use.
            </p>
            <span class="status-tag">Core Principle</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

# 5. Brief overview of project data inputs
st.markdown('<div class="section-title">How It Works</div>', unsafe_allow_html=True)

step_cols = st.columns(3)
steps = [
    ("1. Data Understanding", "Explore and verify 5,110 health records across 10 predictor features (excluding patient ID)."),
    ("2. Model Pipeline", "Clean, impute, scale, and encode inputs inside a single trained HistGradientBoosting pipeline."),
    ("3. Clear Interpretation", "Present estimated probabilities alongside evaluation context and responsible academic framing."),
]
for col, (title, description) in zip(step_cols, steps):
    with col:
        st.markdown(
            f"""
            <div class="info-card">
                <div class="info-card-title">{title}</div>
                <p class="info-card-text">{description}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

# 6. Academic disclaimer (preserved & highlighted)
st.markdown(
    """
    <div class="disclaimer-box">
        <strong>Academic Disclaimer:</strong>
        Academic prediction model only; not a clinically validated diagnostic tool.
        This application is intended strictly for educational and research purposes
        and must not be used to diagnose, treat, or replace advice from a qualified
        healthcare professional.
    </div>
    """,
    unsafe_allow_html=True,
)

st.caption("Stroke Prediction Team Project — Home Page (Member 5: Streamlit Application & Integration)")

# ---------------------------------------------------------------------------
# Task 3: Data Overview
# ---------------------------------------------------------------------------
DATA_PATH = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "raw"
    / "healthcare-dataset-stroke-data.csv"
)


@st.cache_data
def load_stroke_dataset(file_path: Path) -> pd.DataFrame:
    """Load the raw stroke dataset CSV using pandas."""
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset file not found at: {file_path}")
    return pd.read_csv(file_path)


st.divider()
st.markdown('<div class="section-title">Data Overview</div>', unsafe_allow_html=True)
st.write(
    "This section provides a quick summary of the original stroke dataset "
    "(`data/raw/healthcare-dataset-stroke-data.csv`) before any modeling or preprocessing."
)

try:
    df = load_stroke_dataset(DATA_PATH)
except FileNotFoundError as exc:
    st.error(
        f"Could not find the dataset file. Please make sure it exists at "
        f"`data/raw/healthcare-dataset-stroke-data.csv`. Details: {exc}"
    )
    df = None
except pd.errors.EmptyDataError:
    st.error("The dataset file was found, but it appears to be empty.")
    df = None
except pd.errors.ParserError as exc:
    st.error(f"Could not parse the CSV dataset file. Details: {exc}")
    df = None
except Exception as exc:
    st.error(f"An unexpected error occurred while loading the dataset: {exc}")
    df = None

if df is not None:
    if df.empty:
        st.warning("The dataset loaded successfully, but it contains 0 rows.")
    else:
        n_rows, n_cols = df.shape
        total_missing = int(df.isna().sum().sum())

        # Dataset shape summary cards
        overview_cols = st.columns(3)
        overview_stats = [
            (f"{n_rows:,}", "Rows (Records)"),
            (f"{n_cols}", "Columns (Fields)"),
            (f"{total_missing:,}", "Total Missing Values"),
        ]
        for col, (value, label) in zip(overview_cols, overview_stats):
            with col:
                st.markdown(
                    f"""
                    <div class="stat-card">
                        <div class="stat-value">{value}</div>
                        <div class="stat-label">{label}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        # First 5 rows preview
        st.subheader("Sample Records (First 5 Rows)")
        st.dataframe(df.head(5), width="stretch")

        # Column names/types and missing values side by side
        info_col1, info_col2 = st.columns(2)

        with info_col1:
            st.subheader("Column Names & Data Types")
            dtypes_df = pd.DataFrame({
                "Column": df.columns,
                "Data Type": [str(dtype) for dtype in df.dtypes],
            })
            st.dataframe(dtypes_df, width="stretch", hide_index=True)

        with info_col2:
            st.subheader("Missing Values per Column")
            missing_counts = df.isna().sum()
            missing_df = pd.DataFrame({
                "Column": missing_counts.index,
                "Missing Count": missing_counts.values,
                "Missing (%)": (missing_counts.values / n_rows * 100).round(2),
            })
            st.dataframe(missing_df, width="stretch", hide_index=True)

        if total_missing > 0:
            missing_cols = missing_counts[missing_counts > 0]
            summary_parts = [f"`{col}` ({count})" for col, count in missing_cols.items()]
            st.info(f"Missing values detected in: {', '.join(summary_parts)}.")
        else:
            st.success("No missing values detected in any column.")

        # Basic descriptive statistics
        st.subheader("Descriptive Statistics")
        num_tab, cat_tab = st.tabs(["Numerical Columns", "Categorical Columns"])

        with num_tab:
            num_cols = df.select_dtypes(include="number")
            if not num_cols.empty:
                st.dataframe(num_cols.describe().round(2), width="stretch")
            else:
                st.info("No numerical columns found.")

        with cat_tab:
            cat_cols = df.select_dtypes(include=["object", "string", "category"])
            if not cat_cols.empty:
                st.dataframe(cat_cols.describe().astype(str), width="stretch")
            else:
                st.info("No categorical columns found.")

        st.caption("Stroke Prediction Team Project — Data Overview (Member 5)")

        # -------------------------------------------------------------------
        # Task 4: Data Analysis Dashboard (reuses `df` loaded in Task 3)
        # -------------------------------------------------------------------
        st.divider()
        st.markdown(
            '<div class="section-title">Data Analysis Dashboard</div>',
            unsafe_allow_html=True,
        )
        st.write(
            "Visual exploration of key features in the stroke dataset. "
            "Observed patterns show statistical associations in this sample "
            "and do **not** prove causation."
        )

        # Shared medical-themed chart palette (matches Home Page styling)
        COLOR_NO_STROKE = "#1e8198"
        COLOR_STROKE = "#d46a4c"
        COLOR_PRIMARY = "#0f5c6e"
        COLOR_MUTED = "#7fa7b3"
        COLOR_GRID = "#e1ecef"
        COLOR_TEXT = "#1f3440"

        def style_axes(ax: plt.Axes) -> None:
            """Apply consistent, readable medical-themed styling to a matplotlib axis."""
            ax.set_facecolor("#fbfdfe")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.spines["left"].set_color("#c4d8df")
            ax.spines["bottom"].set_color("#c4d8df")
            ax.tick_params(colors=COLOR_TEXT, labelsize=9)
            ax.grid(axis="y", color=COLOR_GRID, linestyle="--", linewidth=0.7, alpha=0.85)
            ax.set_axisbelow(True)

        def plot_stroke_by_binary(
            data: pd.DataFrame,
            col_name: str,
            title: str,
            x_labels: list[str],
        ) -> tuple[plt.Figure, dict[str, float]]:
            """Plot grouped counts of Stroke vs No Stroke for a binary (0/1) column."""
            subset = data[[col_name, "stroke"]].dropna()
            counts = (
                subset.groupby([col_name, "stroke"])
                .size()
                .unstack(fill_value=0)
                .reindex(index=[0, 1], columns=[0, 1], fill_value=0)
            )
            rates = {}
            for code, label in zip([0, 1], x_labels):
                total = counts.loc[code].sum()
                rates[label] = float(counts.loc[code, 1] / total * 100) if total > 0 else 0.0

            x = [0, 1]
            width = 0.36
            fig, ax = plt.subplots(figsize=(5.4, 3.9))
            bars_no = ax.bar(
                [i - width / 2 for i in x],
                counts[0].values,
                width=width,
                color=COLOR_NO_STROKE,
                label="No Stroke (0)",
            )
            bars_yes = ax.bar(
                [i + width / 2 for i in x],
                counts[1].values,
                width=width,
                color=COLOR_STROKE,
                label="Stroke (1)",
            )
            for bars in (bars_no, bars_yes):
                for bar in bars:
                    h = bar.get_height()
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        h + max(counts.values.max() * 0.015, 5),
                        f"{int(h):,}",
                        ha="center",
                        va="bottom",
                        fontsize=8,
                        color=COLOR_TEXT,
                    )
            ax.set_xticks(x)
            ax.set_xticklabels(
                [f"{label}\n(stroke rate: {rates[label]:.1f}%)" for label in x_labels]
            )
            ax.set_ylim(0, counts.values.max() * 1.15 if counts.values.max() > 0 else 1)
            ax.set_title(title, fontsize=11, fontweight="bold", color=COLOR_PRIMARY, pad=10)
            ax.set_ylabel("Number of Records", fontsize=9.5, color=COLOR_TEXT)
            ax.legend(frameon=False, fontsize=8.5, loc="upper right")
            style_axes(ax)
            fig.tight_layout()
            return fig, rates

        # Row 1: 1. Stroke vs No Stroke | 2. Age Distribution
        dash_r1_c1, dash_r1_c2 = st.columns(2)

        with dash_r1_c1:
            if "stroke" in df.columns:
                stroke_series = df["stroke"].dropna()
                if not stroke_series.empty:
                    stroke_counts = (
                        stroke_series.value_counts()
                        .reindex([0, 1], fill_value=0)
                    )
                    total_stroke_rows = int(stroke_counts.sum())
                    pct_no = stroke_counts[0] / total_stroke_rows * 100
                    pct_yes = stroke_counts[1] / total_stroke_rows * 100

                    fig, ax = plt.subplots(figsize=(5.4, 3.9))
                    labels = ["No Stroke (0)", "Stroke (1)"]
                    bars = ax.bar(
                        labels,
                        stroke_counts.values,
                        color=[COLOR_NO_STROKE, COLOR_STROKE],
                        width=0.52,
                    )
                    for bar, pct in zip(bars, [pct_no, pct_yes]):
                        h = bar.get_height()
                        ax.text(
                            bar.get_x() + bar.get_width() / 2,
                            h + max(stroke_counts.max() * 0.02, 10),
                            f"{int(h):,}\n({pct:.2f}%)",
                            ha="center",
                            va="bottom",
                            fontsize=8.5,
                            fontweight="bold",
                            color=COLOR_TEXT,
                        )
                    ax.set_ylim(0, stroke_counts.max() * 1.2 if stroke_counts.max() > 0 else 1)
                    ax.set_title(
                        "1. Stroke vs No Stroke Distribution",
                        fontsize=11,
                        fontweight="bold",
                        color=COLOR_PRIMARY,
                        pad=10,
                    )
                    ax.set_ylabel("Number of Records", fontsize=9.5, color=COLOR_TEXT)
                    ax.legend(
                        bars,
                        ["No Stroke (0)", "Stroke (1)"],
                        frameon=False,
                        fontsize=8.5,
                        loc="upper right",
                    )
                    style_axes(ax)
                    fig.tight_layout()
                    st.pyplot(fig, width="stretch")
                    plt.close(fig)

                    st.caption(
                        f"The target class is strongly imbalanced: **{pct_no:.2f}%** of records "
                        f"are No Stroke ({int(stroke_counts[0]):,}) and **{pct_yes:.2f}%** are "
                        f"Stroke ({int(stroke_counts[1]):,}). This is why accuracy alone is misleading."
                    )
                else:
                    st.info("No non-missing `stroke` values available to plot.")
            else:
                st.warning("Column `stroke` was not found in the dataset.")

        with dash_r1_c2:
            if "age" in df.columns:
                age_series = df["age"].dropna()
                if not age_series.empty:
                    mean_age = float(age_series.mean())
                    median_age = float(age_series.median())

                    fig, ax = plt.subplots(figsize=(5.4, 3.9))
                    ax.hist(
                        age_series,
                        bins=20,
                        color=COLOR_NO_STROKE,
                        edgecolor="#ffffff",
                        linewidth=0.7,
                        alpha=0.9,
                        label="Records",
                    )
                    ax.axvline(
                        mean_age,
                        color=COLOR_STROKE,
                        linestyle="--",
                        linewidth=1.7,
                        label=f"Mean ({mean_age:.1f} yrs)",
                    )
                    ax.axvline(
                        median_age,
                        color=COLOR_PRIMARY,
                        linestyle=":",
                        linewidth=1.7,
                        label=f"Median ({median_age:.1f} yrs)",
                    )
                    ax.set_title(
                        "2. Age Distribution",
                        fontsize=11,
                        fontweight="bold",
                        color=COLOR_PRIMARY,
                        pad=10,
                    )
                    ax.set_xlabel("Age (years)", fontsize=9.5, color=COLOR_TEXT)
                    ax.set_ylabel("Number of Records", fontsize=9.5, color=COLOR_TEXT)
                    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
                    style_axes(ax)
                    fig.tight_layout()
                    st.pyplot(fig, width="stretch")
                    plt.close(fig)

                    st.caption(
                        f"Ages span from **{age_series.min():.2f}** to **{age_series.max():.0f}** "
                        f"years, with a mean of **{mean_age:.1f}** and median of **{median_age:.1f}**. "
                        "A wide age range is represented across the dataset."
                    )
                else:
                    st.info("No non-missing `age` values available to plot.")
            else:
                st.warning("Column `age` was not found in the dataset.")

        # Row 2: 3. Average Glucose Level by Stroke | 4. Stroke by Hypertension
        dash_r2_c1, dash_r2_c2 = st.columns(2)

        with dash_r2_c1:
            if {"avg_glucose_level", "stroke"}.issubset(df.columns):
                gluc_df = df[["avg_glucose_level", "stroke"]].dropna()
                gluc_no = gluc_df.loc[gluc_df["stroke"] == 0, "avg_glucose_level"]
                gluc_yes = gluc_df.loc[gluc_df["stroke"] == 1, "avg_glucose_level"]
                if not gluc_no.empty and not gluc_yes.empty:
                    fig, ax = plt.subplots(figsize=(5.4, 3.9))
                    bp = ax.boxplot(
                        [gluc_no.values, gluc_yes.values],
                        tick_labels=["No Stroke (0)", "Stroke (1)"],
                        patch_artist=True,
                        widths=0.48,
                        medianprops={"color": "#ffffff", "linewidth": 2},
                        flierprops={"marker": "o", "markersize": 3, "alpha": 0.35},
                    )
                    for patch, color in zip(bp["boxes"], [COLOR_NO_STROKE, COLOR_STROKE]):
                        patch.set_facecolor(color)
                        patch.set_edgecolor(COLOR_TEXT)
                        patch.set_alpha(0.88)

                    ax.set_title(
                        "3. Avg Glucose Level by Stroke Status",
                        fontsize=11,
                        fontweight="bold",
                        color=COLOR_PRIMARY,
                        pad=10,
                    )
                    ax.set_ylabel("Average Glucose Level (mg/dL)", fontsize=9.5, color=COLOR_TEXT)
                    ax.legend(
                        bp["boxes"],
                        ["No Stroke (0)", "Stroke (1)"],
                        frameon=False,
                        fontsize=8.5,
                        loc="upper left",
                    )
                    style_axes(ax)
                    fig.tight_layout()
                    st.pyplot(fig, width="stretch")
                    plt.close(fig)

                    st.caption(
                        f"Average glucose levels tend to be higher in the Stroke group "
                        f"(median **{gluc_yes.median():.1f}**, mean **{gluc_yes.mean():.1f}**) "
                        f"than in the No Stroke group (median **{gluc_no.median():.1f}**, "
                        f"mean **{gluc_no.mean():.1f}**). This association does not prove causation."
                    )
                else:
                    st.info("Insufficient data to compare glucose levels across stroke groups.")
            else:
                st.warning("Columns `avg_glucose_level` and/or `stroke` were not found.")

        with dash_r2_c2:
            if {"hypertension", "stroke"}.issubset(df.columns):
                ht_subset = df[["hypertension", "stroke"]].dropna()
                if not ht_subset.empty:
                    fig, ht_rates = plot_stroke_by_binary(
                        ht_subset,
                        col_name="hypertension",
                        title="4. Stroke Distribution by Hypertension",
                        x_labels=["No Hypertension", "Hypertension"],
                    )
                    st.pyplot(fig, width="stretch")
                    plt.close(fig)

                    st.caption(
                        f"Observed stroke rate is **{ht_rates['Hypertension']:.2f}%** among records "
                        f"with hypertension compared to **{ht_rates['No Hypertension']:.2f}%** "
                        "without hypertension. Association does not establish causation."
                    )
                else:
                    st.info("No non-missing `hypertension` / `stroke` values available.")
            else:
                st.warning("Columns `hypertension` and/or `stroke` were not found.")

        # Row 3: 5. Stroke by Heart Disease | 6. Smoking Status Distribution
        dash_r3_c1, dash_r3_c2 = st.columns(2)

        with dash_r3_c1:
            if {"heart_disease", "stroke"}.issubset(df.columns):
                hd_subset = df[["heart_disease", "stroke"]].dropna()
                if not hd_subset.empty:
                    fig, hd_rates = plot_stroke_by_binary(
                        hd_subset,
                        col_name="heart_disease",
                        title="5. Stroke Distribution by Heart Disease",
                        x_labels=["No Heart Disease", "Heart Disease"],
                    )
                    st.pyplot(fig, width="stretch")
                    plt.close(fig)

                    st.caption(
                        f"Observed stroke rate is **{hd_rates['Heart Disease']:.2f}%** among records "
                        f"with heart disease compared to **{hd_rates['No Heart Disease']:.2f}%** "
                        "without heart disease. This reflects correlation, not direct causation."
                    )
                else:
                    st.info("No non-missing `heart_disease` / `stroke` values available.")
            else:
                st.warning("Columns `heart_disease` and/or `stroke` were not found.")

        with dash_r3_c2:
            if "smoking_status" in df.columns:
                smoke_series = df["smoking_status"].dropna()
                if not smoke_series.empty:
                    smoke_counts = smoke_series.value_counts().sort_values(ascending=True)
                    total_smoke = int(smoke_counts.sum())
                    bar_colors = [
                        COLOR_MUTED if str(cat).lower() == "unknown" else COLOR_NO_STROKE
                        for cat in smoke_counts.index
                    ]

                    fig, ax = plt.subplots(figsize=(5.4, 3.9))
                    bars = ax.barh(
                        smoke_counts.index.astype(str),
                        smoke_counts.values,
                        color=bar_colors,
                        height=0.58,
                    )
                    for bar in bars:
                        w = bar.get_width()
                        pct = w / total_smoke * 100
                        ax.text(
                            w + max(smoke_counts.max() * 0.015, 10),
                            bar.get_y() + bar.get_height() / 2,
                            f"{int(w):,} ({pct:.1f}%)",
                            va="center",
                            ha="left",
                            fontsize=8.2,
                            color=COLOR_TEXT,
                        )
                    ax.set_xlim(0, smoke_counts.max() * 1.28 if smoke_counts.max() > 0 else 1)
                    ax.set_title(
                        "6. Smoking Status Distribution",
                        fontsize=11,
                        fontweight="bold",
                        color=COLOR_PRIMARY,
                        pad=10,
                    )
                    ax.set_xlabel("Number of Records", fontsize=9.5, color=COLOR_TEXT)
                    ax.grid(axis="x", color=COLOR_GRID, linestyle="--", linewidth=0.7, alpha=0.85)
                    ax.set_facecolor("#fbfdfe")
                    ax.spines["top"].set_visible(False)
                    ax.spines["right"].set_visible(False)
                    ax.spines["left"].set_color("#c4d8df")
                    ax.spines["bottom"].set_color("#c4d8df")
                    ax.tick_params(colors=COLOR_TEXT, labelsize=9)
                    ax.set_axisbelow(True)
                    fig.tight_layout()
                    st.pyplot(fig, width="stretch")
                    plt.close(fig)

                    unknown_count = int((smoke_series.astype(str).str.lower() == "unknown").sum())
                    unknown_pct = unknown_count / total_smoke * 100
                    st.caption(
                        f"Most records report smoking status, while **Unknown** accounts for "
                        f"**{unknown_count:,}** records (**{unknown_pct:.1f}%**, shown in muted teal) "
                        "because smoking history was not available for those entries."
                    )
                else:
                    st.info("No non-missing `smoking_status` values available to plot.")
            else:
                st.warning("Column `smoking_status` was not found in the dataset.")

        # Row 4: 7. BMI by Stroke | 8. Age by Stroke
        dash_r4_c1, dash_r4_c2 = st.columns(2)

        with dash_r4_c1:
            if {"bmi", "stroke"}.issubset(df.columns):
                bmi_missing = int(df["bmi"].isna().sum())
                bmi_df = df[["bmi", "stroke"]].dropna()
                bmi_no = bmi_df.loc[bmi_df["stroke"] == 0, "bmi"]
                bmi_yes = bmi_df.loc[bmi_df["stroke"] == 1, "bmi"]
                if not bmi_no.empty and not bmi_yes.empty:
                    fig, ax = plt.subplots(figsize=(5.4, 3.9))
                    bp = ax.boxplot(
                        [bmi_no.values, bmi_yes.values],
                        tick_labels=["No Stroke (0)", "Stroke (1)"],
                        patch_artist=True,
                        widths=0.48,
                        medianprops={"color": "#ffffff", "linewidth": 2},
                        flierprops={"marker": "o", "markersize": 3, "alpha": 0.35},
                    )
                    for patch, color in zip(bp["boxes"], [COLOR_NO_STROKE, COLOR_STROKE]):
                        patch.set_facecolor(color)
                        patch.set_edgecolor(COLOR_TEXT)
                        patch.set_alpha(0.88)

                    ax.set_title(
                        "7. BMI by Stroke Status",
                        fontsize=11,
                        fontweight="bold",
                        color=COLOR_PRIMARY,
                        pad=10,
                    )
                    ax.set_ylabel("Body Mass Index (kg/m²)", fontsize=9.5, color=COLOR_TEXT)
                    ax.legend(
                        bp["boxes"],
                        ["No Stroke (0)", "Stroke (1)"],
                        frameon=False,
                        fontsize=8.5,
                        loc="upper left",
                    )
                    style_axes(ax)
                    fig.tight_layout()
                    st.pyplot(fig, width="stretch")
                    plt.close(fig)

                    st.caption(
                        f"Median BMI is **{bmi_yes.median():.1f}** in the Stroke group and "
                        f"**{bmi_no.median():.1f}** in the No Stroke group, a much smaller gap than "
                        f"for age or glucose. **{bmi_missing:,}** records with missing BMI are "
                        "excluded from this chart (the model pipeline imputes them instead)."
                    )
                else:
                    st.info("Insufficient data to compare BMI across stroke groups.")
            else:
                st.warning("Columns `bmi` and/or `stroke` were not found.")

        with dash_r4_c2:
            if {"age", "stroke"}.issubset(df.columns):
                age_df = df[["age", "stroke"]].dropna()
                age_no = age_df.loc[age_df["stroke"] == 0, "age"]
                age_yes = age_df.loc[age_df["stroke"] == 1, "age"]
                if not age_no.empty and not age_yes.empty:
                    fig, ax = plt.subplots(figsize=(5.4, 3.9))
                    age_bins = list(range(0, 90, 5))
                    ax.hist(
                        age_no,
                        bins=age_bins,
                        density=True,
                        color=COLOR_NO_STROKE,
                        alpha=0.6,
                        edgecolor="#ffffff",
                        linewidth=0.6,
                        label=f"No Stroke (0), n={len(age_no):,}",
                    )
                    ax.hist(
                        age_yes,
                        bins=age_bins,
                        density=True,
                        color=COLOR_STROKE,
                        alpha=0.6,
                        edgecolor="#ffffff",
                        linewidth=0.6,
                        label=f"Stroke (1), n={len(age_yes):,}",
                    )
                    ax.set_title(
                        "8. Age Distribution by Stroke Status",
                        fontsize=11,
                        fontweight="bold",
                        color=COLOR_PRIMARY,
                        pad=10,
                    )
                    ax.set_xlabel("Age (years)", fontsize=9.5, color=COLOR_TEXT)
                    ax.set_ylabel("Density (share per year)", fontsize=9.5, color=COLOR_TEXT)
                    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
                    style_axes(ax)
                    fig.tight_layout()
                    st.pyplot(fig, width="stretch")
                    plt.close(fig)

                    st.caption(
                        f"Stroke cases are concentrated at older ages (mean **{age_yes.mean():.1f}** "
                        f"vs **{age_no.mean():.1f}** years). Each group is normalized to its own "
                        "size so the small Stroke group stays visible. Association, not causation."
                    )
                else:
                    st.info("Insufficient data to compare age across stroke groups.")
            else:
                st.warning("Columns `age` and/or `stroke` were not found.")

        st.caption("Stroke Prediction Team Project — Data Analysis Dashboard (Member 5)")

# ---------------------------------------------------------------------------
# Task 5: Prediction Page (Input Form & Validation — Model Connected in Task 8)
# ---------------------------------------------------------------------------
st.divider()
st.markdown('<div class="section-title">Stroke Risk Prediction</div>', unsafe_allow_html=True)
st.write(
    "Enter the 10 demographic and health features below to prepare a patient record "
    "for the trained model pipeline. Patient `id` and target `stroke` are intentionally "
    "excluded. Inputs are passed as raw values—imputation, scaling, and encoding are "
    "handled automatically by the saved scikit-learn pipeline."
)

# Valid categorical and binary options matching the dataset and saved pipeline
WORK_TYPE_LABELS = {
    "Govt_job": "Government Job (Govt_job)",
    "Never_worked": "Never Worked (Never_worked)",
    "Private": "Private Sector (Private)",
    "Self-employed": "Self-employed",
    "children": "Children / Student (children)",
}
SMOKING_LABELS = {
    "Unknown": "Unknown",
    "formerly smoked": "Formerly smoked",
    "never smoked": "Never smoked",
    "smokes": "Currently smokes",
}

with st.form("stroke_prediction_form", border=True):
    st.subheader("1. Demographic Details")
    demo_col1, demo_col2, demo_col3 = st.columns(3)

    with demo_col1:
        age = st.number_input(
            "Age (years)",
            min_value=0.0,
            max_value=120.0,
            value=45.0,
            step=1.0,
            format="%.2f",
            help="Patient age in years (dataset observed range: 0.08 to 82.0).",
        )
        gender = st.selectbox(
            "Gender",
            options=GENDER_OPTIONS,
            index=0,
            help="Recorded gender category from the dataset.",
        )

    with demo_col2:
        ever_married = st.selectbox(
            "Ever Married",
            options=EVER_MARRIED_OPTIONS,
            index=1,
            help="Whether the patient has ever been married (No or Yes).",
        )
        residence_type = st.selectbox(
            "Residence Type",
            options=RESIDENCE_OPTIONS,
            index=1,
            help="Living area classification (Rural or Urban). Maps to `Residence_type`.",
        )

    with demo_col3:
        work_type = st.selectbox(
            "Work Type",
            options=WORK_TYPE_OPTIONS,
            index=2,
            format_func=lambda val: WORK_TYPE_LABELS[val],
            help="Primary employment or occupation category.",
        )
        smoking_status = st.selectbox(
            "Smoking Status",
            options=SMOKING_OPTIONS,
            index=2,
            format_func=lambda val: SMOKING_LABELS[val],
            help="Reported smoking history. Choose 'Unknown' if unavailable.",
        )

    st.subheader("2. Health Measurements & Medical History")
    health_col1, health_col2 = st.columns(2)

    with health_col1:
        avg_glucose_level = st.number_input(
            "Average Glucose Level (mg/dL)",
            min_value=30.0,
            max_value=400.0,
            value=100.0,
            step=0.5,
            format="%.2f",
            help="Average blood glucose level (dataset observed range: 55.12 to 271.74).",
        )
        bmi_is_missing = st.checkbox(
            "BMI is unknown / leave blank",
            value=False,
            help=(
                "In the original dataset, 201 records (3.93%) have missing BMI values. "
                "When left blank, the saved preprocessing pipeline imputes it automatically."
            ),
        )
        bmi_input = st.number_input(
            "Body Mass Index — BMI (kg/m²)",
            min_value=10.0,
            max_value=100.0,
            value=28.1,
            step=0.1,
            format="%.1f",
            help="Patient BMI (dataset observed range: 10.3 to 97.6; ignored if blank box is checked).",
        )

    with health_col2:
        hypertension = st.selectbox(
            "Hypertension",
            options=BINARY_OPTIONS,
            index=0,
            format_func=lambda val: "Yes (1)" if val == 1 else "No (0)",
            help="History of high blood pressure: 0 = No, 1 = Yes.",
        )
        heart_disease = st.selectbox(
            "Heart Disease",
            options=BINARY_OPTIONS,
            index=0,
            format_func=lambda val: "Yes (1)" if val == 1 else "No (0)",
            help="History of heart disease: 0 = No, 1 = Yes.",
        )
        st.caption(
            "Note: BMI can be missing in the original dataset. Checking "
            "**BMI is unknown / leave blank** passes `None` without manual imputation."
        )

    submitted = st.form_submit_button(
        "Predict",
        type="primary",
        width="stretch",
    )

if submitted:
    bmi_value = None if bmi_is_missing else float(bmi_input)

    # Raw input dictionary using exact model feature names (no scaling/encoding/imputation)
    patient_input = {
        "age": float(age),
        "avg_glucose_level": float(avg_glucose_level),
        "bmi": bmi_value,
        "gender": gender,
        "ever_married": ever_married,
        "work_type": work_type,
        "Residence_type": residence_type,
        "smoking_status": smoking_status,
        "hypertension": int(hypertension),
        "heart_disease": int(heart_disease),
    }

    validation_errors = validate_patient_input(patient_input)

    if validation_errors:
        st.error(
            "**The prediction was not run because some inputs are invalid.** "
            "Please correct the following and submit again:\n\n"
            + "\n".join(f"- {err}" for err in validation_errors)
        )
    else:
        for note in out_of_observed_range(patient_input):
            st.info(note)

        try:
            prediction = predict_stroke(patient_input)
        except FileNotFoundError as exc:
            st.error(
                f"Model artifacts could not be found: {exc}. "
                "Please ensure `models/best_model.joblib` and `models/model_metadata.json` exist."
            )
        except ValueError as exc:
            st.error(f"Input validation failed during prediction: {exc}")
        except Exception as exc:
            st.error(f"An unexpected error occurred while generating the prediction: {exc}")
        else:
            stroke_prob = float(prediction["stroke_probability"])
            predicted_class = int(prediction["predicted_class"])
            decision_threshold = float(prediction["threshold"])
            is_positive = predicted_class == 1
            margin_pts = (stroke_prob - decision_threshold) * 100

            accent = "#d46a4c" if is_positive else "#1e8198"
            result_title = (
                "Stroke Predicted (Class 1)" if is_positive else "No Stroke Predicted (Class 0)"
            )
            result_text = (
                f"The model's stroke probability of <strong>{stroke_prob:.1%}</strong> is "
                f"<strong>at or above</strong> the decision threshold of "
                f"<strong>{decision_threshold:.2f}</strong> ({margin_pts:+.1f} percentage points), "
                "so this record is classified as <strong>stroke</strong>."
                if is_positive
                else f"The model's stroke probability of <strong>{stroke_prob:.1%}</strong> is "
                f"<strong>below</strong> the decision threshold of "
                f"<strong>{decision_threshold:.2f}</strong> ({margin_pts:+.1f} percentage points), "
                "so this record is classified as <strong>no stroke</strong>."
            )

            st.markdown(
                """
                <style>
                    .result-card {
                        background-color: #ffffff;
                        border: 1px solid #d8e8ed;
                        border-radius: 12px;
                        padding: 1.15rem 1.25rem;
                        margin: 0.4rem 0 1rem 0;
                        box-shadow: 0 2px 8px rgba(15, 92, 110, 0.06);
                    }
                    .result-title {
                        font-size: 1.15rem;
                        font-weight: 700;
                        margin: 0 0 0.4rem 0;
                    }
                    .result-text {
                        color: #455a69;
                        font-size: 0.93rem;
                        line-height: 1.55;
                        margin: 0 0 0.9rem 0;
                    }
                    .prob-track {
                        position: relative;
                        height: 14px;
                        background-color: #e6f0f3;
                        border-radius: 999px;
                        overflow: visible;
                    }
                    .prob-fill {
                        height: 100%;
                        border-radius: 999px;
                    }
                    .prob-marker {
                        position: absolute;
                        top: -5px;
                        width: 2px;
                        height: 24px;
                        background-color: #1f3440;
                    }
                    .prob-scale {
                        display: flex;
                        justify-content: space-between;
                        color: #6b7f8c;
                        font-size: 0.75rem;
                        margin-top: 0.45rem;
                    }
                    .result-note {
                        color: #8a6516;
                        font-size: 0.8rem;
                        line-height: 1.45;
                        margin: 0.85rem 0 0 0;
                        padding-top: 0.6rem;
                        border-top: 1px dashed #e3d3a8;
                    }
                </style>
                """,
                unsafe_allow_html=True,
            )

            st.subheader("Prediction Result")
            st.markdown(
                f"""
                <div class="result-card" style="border-left: 5px solid {accent};">
                    <div class="result-title" style="color: {accent};">{result_title}</div>
                    <p class="result-text">{result_text}</p>
                    <div class="prob-track">
                        <div class="prob-fill"
                             style="width: {stroke_prob * 100:.1f}%; background-color: {accent};"></div>
                        <div class="prob-marker" style="left: {decision_threshold * 100:.1f}%;"
                             title="Decision threshold"></div>
                    </div>
                    <div class="prob-scale">
                        <span>0%</span>
                        <span>Threshold {decision_threshold:.0%} (black marker)</span>
                        <span>100%</span>
                    </div>
                    <p class="result-note">
                        Academic model output only — not a medical diagnosis and not clinically
                        validated. Anyone with health concerns or stroke symptoms should contact
                        a qualified healthcare professional or emergency services immediately.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            res_col1, res_col2, res_col3 = st.columns(3)
            with res_col1:
                st.metric(
                    label="Stroke Probability",
                    value=f"{stroke_prob:.1%}",
                    help=f"Exact predicted probability: {stroke_prob:.4f}",
                )
            with res_col2:
                st.metric(
                    label="Predicted Class",
                    value=f"{predicted_class} ({'Stroke' if is_positive else 'No Stroke'})",
                )
            with res_col3:
                st.metric(
                    label="Decision Threshold",
                    value=f"{decision_threshold:.2f}",
                    help="Frozen threshold from models/model_metadata.json.",
                )

            st.markdown(
                "**How to read this result**\n\n"
                "- **Stroke probability** is the score produced by the saved "
                "`HistGradientBoosting` pipeline for this record. It is a model output, "
                "not a clinically calibrated personal risk.\n"
                f"- **Decision threshold ({decision_threshold:.2f})** was selected by the team "
                "from training out-of-fold predictions. Scores at or above it are labelled "
                "class 1 (stroke); scores below it are labelled class 0 (no stroke).\n"
                "- The model was trained on 5,110 records with only ~4.9% stroke cases, so "
                "results can be unreliable for unusual input combinations."
            )

            summary_rows = []
            for feat, value in patient_input.items():
                if feat == "bmi" and value is None:
                    display_value = "Unknown (imputed by the saved pipeline)"
                elif feat in ("hypertension", "heart_disease"):
                    display_value = f"{'Yes' if value == 1 else 'No'} ({value})"
                elif isinstance(value, float):
                    display_value = f"{value:g}"
                else:
                    display_value = str(value)
                summary_rows.append(
                    {"Feature": FEATURE_LABELS[feat], "Column": feat, "Value": display_value}
                )

            with st.expander("Submitted patient inputs (10 features)"):
                st.dataframe(pd.DataFrame(summary_rows), width="stretch", hide_index=True)

st.markdown(
    """
    <div class="disclaimer-box">
        <strong>Academic Notice:</strong>
        This prediction form is part of a university academic project only and is
        <strong>not</strong> a medical diagnosis or clinically validated diagnostic tool.
        Always consult a qualified healthcare professional for medical advice or concerns.
    </div>
    """,
    unsafe_allow_html=True,
)
st.caption("Stroke Prediction Team Project — Prediction Page Input Form (Member 5)")

# ---------------------------------------------------------------------------
# Task 6: Model Performance (reads saved artifacts only — no retraining)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT_RESULTS_PATH = PROJECT_ROOT / "reports" / "experiment_results.json"
MODEL_METADATA_PATH = PROJECT_ROOT / "models" / "model_metadata.json"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
CONFUSION_MATRIX_FIG = FIGURES_DIR / "test_confusion_matrix.png"
ROC_PR_FIG = FIGURES_DIR / "test_roc_pr_curves.png"
THRESHOLD_FIG = FIGURES_DIR / "threshold_analysis.png"
CALIBRATION_FIG = FIGURES_DIR / "calibration_curve.png"
IMPORTANCE_FIG = FIGURES_DIR / "permutation_importance.png"


@st.cache_data
def load_json_artifact(file_path: Path) -> dict:
    """Load a saved JSON artifact safely."""
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")
    with open(file_path, "r", encoding="utf-8") as handle:
        return json.load(handle)


st.divider()
st.markdown('<div class="section-title">Model Performance</div>', unsafe_allow_html=True)
st.write(
    "This section displays the **saved evaluation results** generated from the team's "
    "independent evaluation pipeline. No model is retrained here, and all metrics are "
    "loaded directly from `reports/experiment_results.json` and `models/model_metadata.json`."
)

# Load saved JSON artifacts gracefully
try:
    exp_results = load_json_artifact(EXPERIMENT_RESULTS_PATH)
except FileNotFoundError:
    st.error(
        "Evaluation results file `reports/experiment_results.json` was not found. "
        "Performance metrics are currently unavailable."
    )
    exp_results = None
except (json.JSONDecodeError, Exception) as exc:
    st.error(f"Could not read `reports/experiment_results.json`. Details: {exc}")
    exp_results = None

try:
    model_meta = load_json_artifact(MODEL_METADATA_PATH)
except FileNotFoundError:
    st.warning("Model metadata file `models/model_metadata.json` was not found.")
    model_meta = {}
except (json.JSONDecodeError, Exception) as exc:
    st.warning(f"Could not read `models/model_metadata.json`. Details: {exc}")
    model_meta = {}

if exp_results is not None:
    split_info = exp_results.get("split_info", {})
    selected_model = exp_results.get("selected_model") or model_meta.get("model_name", "Unavailable")
    selected_params = exp_results.get("selected_params") or model_meta.get("best_params", {})
    selected_metrics = exp_results.get("test_metrics_selected_threshold", {})
    default_metrics = exp_results.get("test_metrics_default_0_5", {})
    dummy_metrics = exp_results.get("dummy_test_metrics", {})
    selected_threshold = exp_results.get("selected_threshold", model_meta.get("threshold"))

    # 1. Model identity, frozen threshold & evaluation split summary
    model_col1, model_col2 = st.columns(2)
    with model_col1:
        threshold_display = (
            f"{float(selected_threshold):.2f}" if selected_threshold is not None else "Unavailable"
        )
        params_text = (
            ", ".join(f"`{k.replace('classifier__', '')}={v}`" for k, v in selected_params.items())
            if selected_params
            else "Not recorded"
        )
        st.markdown(
            f"""
            <div class="info-card">
                <div class="info-card-title">Selected Model &amp; Threshold</div>
                <p class="info-card-text">
                    <strong>Model:</strong> {selected_model}<br>
                    <strong>Frozen Decision Threshold:</strong> {threshold_display}
                    (selected from training out-of-fold predictions maximizing F1,
                    not tuned on the test set)<br>
                    <strong>Parameters:</strong> {params_text}
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with model_col2:
        if split_info:
            total_rows = split_info.get("total_rows", 0)
            train_rows = split_info.get("train_rows", 0)
            train_pos = split_info.get("train_pos", 0)
            test_rows = split_info.get("test_rows", 0)
            test_pos = split_info.get("test_pos", 0)
            test_pos_pct = (test_pos / test_rows * 100) if test_rows else 0.0
            cv_folds = model_meta.get("cv_folds", 5)
            random_state = model_meta.get("random_state", "N/A")
            st.markdown(
                f"""
                <div class="info-card">
                    <div class="info-card-title">Evaluation Split &amp; Validation</div>
                    <p class="info-card-text">
                        <strong>Split:</strong> Stratified 80/20 on {total_rows:,} rows
                        (<code>random_state={random_state}</code>)<br>
                        <strong>Training set:</strong> {train_rows:,} rows ({train_pos:,} stroke cases)
                        with {cv_folds}-fold stratified CV<br>
                        <strong>Held-out test set:</strong> {test_rows:,} rows
                        ({test_pos:,} stroke cases, {test_pos_pct:.2f}%)
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.info("Evaluation split details are unavailable in `experiment_results.json`.")

    # 2. Core test-set metrics at frozen threshold (loaded dynamically)
    if selected_metrics:
        thr_label = f"{float(selected_metrics.get('threshold', selected_threshold)):.2f}"
        st.subheader(f"Held-Out Test Set Metrics (Threshold = {thr_label})")

        metric_cards_row1 = [
            ("accuracy", "Accuracy"),
            ("precision", "Precision"),
            ("recall", "Recall"),
        ]
        metric_cards_row2 = [
            ("f1", "F1-Score"),
            ("roc_auc", "ROC-AUC"),
            ("pr_auc", "PR-AUC (Avg Precision)"),
        ]

        for row_items in (metric_cards_row1, metric_cards_row2):
            m_cols = st.columns(3)
            for col, (key, label) in zip(m_cols, row_items):
                val = selected_metrics.get(key)
                display_val = f"{float(val):.4f}" if val is not None else "Unavailable"
                with col:
                    st.markdown(
                        f"""
                        <div class="stat-card">
                            <div class="stat-value">{display_val}</div>
                            <div class="stat-label">{label}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

        st.caption(
            "Source: `reports/experiment_results.json` (`test_metrics_selected_threshold`). "
            "PR-AUC reports scikit-learn `average_precision_score` (step-wise Average Precision)."
        )

        # Compact test-set comparison table (Dummy baseline vs 0.50 vs frozen threshold)
        comparison_rows = []
        for label, record in [
            ("DummyClassifier (majority baseline)", dummy_metrics),
            (f"{selected_model} (default threshold)", default_metrics),
            (f"{selected_model} (frozen threshold)", selected_metrics),
        ]:
            if record:
                comparison_rows.append({
                    "Model / Setting": label,
                    "Threshold": f"{float(record['threshold']):.2f}",
                    "Accuracy": f"{float(record['accuracy']):.4f}",
                    "Precision": f"{float(record['precision']):.4f}",
                    "Recall": f"{float(record['recall']):.4f}",
                    "F1-Score": f"{float(record['f1']):.4f}",
                    "ROC-AUC": f"{float(record['roc_auc']):.4f}",
                    "PR-AUC": f"{float(record['pr_auc']):.4f}",
                })

        if comparison_rows:
            st.subheader("Test-Set Comparison (Baseline vs. Thresholds)")
            st.dataframe(
                pd.DataFrame(comparison_rows),
                width="stretch",
                hide_index=True,
            )
    else:
        st.info("Selected-threshold test metrics are unavailable in `experiment_results.json`.")

    # 3. Saved Confusion Matrix and ROC / PR curve figures
    st.subheader("Evaluation Curves & Confusion Matrix")
    fig_col1, fig_col2 = st.columns(2)

    with fig_col1:
        st.markdown("**Confusion Matrix (Held-Out Test Set)**")
        if CONFUSION_MATRIX_FIG.exists():
            st.image(
                str(CONFUSION_MATRIX_FIG),
                caption="Saved figure: `reports/figures/test_confusion_matrix.png`",
                width="stretch",
            )
        else:
            st.info("Saved confusion matrix figure (`reports/figures/test_confusion_matrix.png`) is unavailable.")

        cm = selected_metrics.get("confusion_matrix", {})
        if cm:
            tn = int(cm.get("tn", 0))
            fp = int(cm.get("fp", 0))
            fn = int(cm.get("fn", 0))
            tp = int(cm.get("tp", 0))
            st.caption(
                f"At threshold {float(selected_threshold):.2f}: "
                f"**TN = {tn:,}**, **FP = {fp:,}** (false alarms), "
                f"**FN = {fn:,}** (missed stroke cases), **TP = {tp:,}** (detected stroke cases)."
            )

    with fig_col2:
        st.markdown("**ROC & Precision-Recall Curves (Held-Out Test Set)**")
        if ROC_PR_FIG.exists():
            st.image(
                str(ROC_PR_FIG),
                caption="Saved figure: `reports/figures/test_roc_pr_curves.png`",
                width="stretch",
            )
        else:
            st.info("Saved ROC/PR curves figure (`reports/figures/test_roc_pr_curves.png`) is unavailable.")

        if selected_metrics.get("roc_auc") is not None and selected_metrics.get("pr_auc") is not None:
            baseline_pr = (
                split_info.get("test_pos", 0) / split_info.get("test_rows", 1)
                if split_info.get("test_rows")
                else None
            )
            baseline_note = (
                f" (no-skill PR baseline ≈ {baseline_pr:.3f})"
                if baseline_pr is not None
                else ""
            )
            st.caption(
                f"ROC-AUC = **{float(selected_metrics['roc_auc']):.4f}**, "
                f"PR-AUC = **{float(selected_metrics['pr_auc']):.4f}**{baseline_note}."
            )

    # Optional cross-validation comparison from the same JSON artifact
    cv_comparison = exp_results.get("cv_comparison", [])
    if cv_comparison:
        with st.expander("View 5-Fold Stratified CV Model Comparison (Training Set)"):
            cv_rows = [
                {
                    "Model": row["model"],
                    "Accuracy": f"{float(row['accuracy_mean']):.4f}",
                    "Precision": f"{float(row['precision_mean']):.4f}",
                    "Recall": f"{float(row['recall_mean']):.4f}",
                    "F1-Score": f"{float(row['f1_mean']):.4f}",
                    "ROC-AUC": f"{float(row['roc_auc_mean']):.4f}",
                    "PR-AUC": f"{float(row['pr_auc_mean']):.4f}",
                }
                for row in cv_comparison
            ]
            st.dataframe(pd.DataFrame(cv_rows), width="stretch", hide_index=True)
            st.caption("Source: `reports/experiment_results.json` (`cv_comparison`, training set only).")

    # Optional saved Member 4 diagnostic figures
    extra_figures = [
        ("Threshold Analysis", THRESHOLD_FIG, "reports/figures/threshold_analysis.png"),
        ("Calibration Curve", CALIBRATION_FIG, "reports/figures/calibration_curve.png"),
        ("Permutation Importance", IMPORTANCE_FIG, "reports/figures/permutation_importance.png"),
    ]
    available_extras = [(label, path, rel) for label, path, rel in extra_figures if path.exists()]
    if available_extras:
        with st.expander("View Additional Saved Evaluation Figures"):
            extra_tabs = st.tabs([label for label, _, _ in available_extras])
            for tab, (label, path, rel) in zip(extra_tabs, available_extras):
                with tab:
                    st.image(str(path), caption=f"Saved figure: `{rel}`", width="stretch")

    # 4. Plain-English guide explaining what each metric means
    st.subheader("What Each Metric Means")
    metric_guide = pd.DataFrame([
        {
            "Metric": "Accuracy",
            "Meaning": "Share of all predictions (stroke and non-stroke) that are correct. Misleading on imbalanced datasets.",
        },
        {
            "Metric": "Precision",
            "Meaning": "Of all cases flagged as Stroke (1), the share that truly had a stroke. Low precision means more false alarms (FP).",
        },
        {
            "Metric": "Recall",
            "Meaning": "Of all actual Stroke (1) cases, the share the model successfully catches. Low recall means more missed cases (FN).",
        },
        {
            "Metric": "F1-Score",
            "Meaning": "Harmonic mean balancing Precision and Recall into a single score for the positive class.",
        },
        {
            "Metric": "ROC-AUC",
            "Meaning": "Measures how well predicted probabilities rank stroke cases above non-stroke cases across all thresholds (0.5 = random).",
        },
        {
            "Metric": "PR-AUC (Average Precision)",
            "Meaning": "Summarizes Precision vs. Recall trade-offs across all thresholds for the minority class. Baseline equals the positive rate.",
        },
    ])
    st.dataframe(metric_guide, width="stretch", hide_index=True)

    # 5. Clear note explaining why Recall and PR-AUC matter for this imbalanced dataset
    dummy_acc_text = (
        f"{float(dummy_metrics['accuracy']) * 100:.2f}%"
        if dummy_metrics.get("accuracy") is not None
        else "about 95%"
    )
    pos_rate_text = (
        f"{split_info['test_pos'] / split_info['test_rows'] * 100:.2f}%"
        if split_info.get("test_rows")
        else "about 4.9%"
    )
    st.info(
        f"**Why Recall and PR-AUC Matter Here:** In this imbalanced stroke dataset "
        f"(only **{pos_rate_text}** positive cases in the held-out test set), a naive "
        f"majority-class baseline achieves **{dummy_acc_text} accuracy** while catching "
        f"**zero** stroke cases (`Recall = 0.0000`, `F1 = 0.0000`). **Recall** tracks "
        f"how many actual stroke cases are detected versus missed (false negatives), "
        f"while **PR-AUC** focuses directly on minority-class performance without being "
        f"inflated by the large number of true negatives."
    )

# 6. Responsible-use disclaimer (loaded from metadata when available)
disclaimer_text = model_meta.get(
    "disclaimer",
    "Academic prediction model only; not a clinically validated diagnostic tool.",
)
st.markdown(
    f"""
    <div class="disclaimer-box">
        <strong>Responsible-Use Disclaimer:</strong>
        {disclaimer_text}
        These metrics describe an educational experiment on a small, imbalanced tabular
        dataset and must not be used for medical diagnosis or clinical decisions.
    </div>
    """,
    unsafe_allow_html=True,
)
st.caption("Stroke Prediction Team Project — Model Performance (Member 5)")

# ---------------------------------------------------------------------------
# Task 7: About Page
# ---------------------------------------------------------------------------
st.divider()
st.markdown(
    """
    <style>
        .tech-pill {
            display: inline-block;
            background-color: #e9f4f7;
            color: #0f5c6e;
            border: 1px solid #c9e1e8;
            border-radius: 999px;
            padding: 0.3rem 0.85rem;
            margin: 0.25rem 0.35rem 0.25rem 0;
            font-size: 0.86rem;
            font-weight: 600;
        }
        .workflow-item {
            background-color: #f7fbfc;
            border: 1px solid #d5e8ed;
            border-top: 3px solid #1e8198;
            border-radius: 10px;
            padding: 0.85rem 0.8rem;
            height: 100%;
            margin-bottom: 0.7rem;
        }
        .workflow-step-num {
            color: #1e8198;
            font-size: 0.74rem;
            font-weight: 700;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            margin-bottom: 0.2rem;
        }
        .workflow-step-title {
            color: #163a46;
            font-size: 0.94rem;
            font-weight: 700;
            margin-bottom: 0.3rem;
        }
        .workflow-step-desc {
            color: #4a606e;
            font-size: 0.82rem;
            line-height: 1.45;
            margin: 0;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="section-title">About — Stroke Prediction</div>', unsafe_allow_html=True)

# 1. Project summary & key specifications
about_col1, about_col2 = st.columns([3, 2])

with about_col1:
    st.markdown(
        """
        <div class="info-card">
            <div class="info-card-title">Stroke Prediction</div>
            <p class="info-card-text">
                This application demonstrates an end-to-end machine learning workflow
                for estimating stroke risk from structured demographic and health records.
                Its purpose is purely educational: turning tabular healthcare data into
                transparent visualizations, reproducible evaluation results, and a clear
                user interface for academic demonstration.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

with about_col2:
    st.markdown(
        """
        <div class="info-card">
            <div class="info-card-title">Core Specifications</div>
            <p class="info-card-text">
                <strong>Dataset:</strong> 5,110 records, 12 original columns<br>
                <strong>Model Inputs:</strong> 10 features (<code>id</code> excluded, <code>stroke</code> target)<br>
                <strong>Selected Model:</strong> HistGradientBoosting<br>
                <strong>Decision Threshold:</strong> 0.65
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

# 2. Concise 5-stage machine learning workflow
st.subheader("Machine Learning Workflow")
workflow_steps = [
    ("Step 1", "Data Exploration", "Inspect the dataset shape, missing values, class imbalance, and feature patterns."),
    ("Step 2", "Preprocessing", "Impute missing values, scale numbers, and encode categories inside a pipeline."),
    ("Step 3", "Model Training", "Compare candidate classifiers and tune the selected HistGradientBoosting model."),
    ("Step 4", "Evaluation", "Measure Recall, Precision, F1, ROC-AUC, PR-AUC, and confusion matrix on test data."),
    ("Step 5", "Prediction", "Collect raw patient inputs through this app for inference via the saved pipeline."),
]
wf_cols = st.columns(5)
for col, (step_label, step_title, step_desc) in zip(wf_cols, workflow_steps):
    with col:
        st.markdown(
            f"""
            <div class="workflow-item">
                <div class="workflow-step-num">{step_label}</div>
                <div class="workflow-step-title">{step_title}</div>
                <p class="workflow-step-desc">{step_desc}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

# 3. Technologies used & Team / Contributors
tech_col, team_col = st.columns(2)

with tech_col:
    technologies = [
        "Python",
        "Pandas",
        "NumPy",
        "Scikit-learn",
        "Streamlit",
        "Matplotlib",
        "Joblib",
    ]
    pills_html = "".join(f'<span class="tech-pill">{tech}</span>' for tech in technologies)
    st.markdown(
        f"""
        <div class="info-card">
            <div class="info-card-title">Technologies Used</div>
            <p class="info-card-text" style="margin-bottom: 0.45rem;">
                Core libraries and tools used across the project pipeline and application:
            </p>
            <div>{pills_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with team_col:
    st.markdown(
        """
        <div class="info-card">
            <div class="info-card-title">Team &amp; Contributors</div>
            <p class="info-card-text">
                Developed as a university team project, combining collaborative work
                across data understanding, exploratory data analysis, preprocessing
                and modeling, independent evaluation, and Streamlit web integration.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

# 4. Academic disclaimer
st.markdown(
    """
    <div class="disclaimer-box">
        <strong>Academic Disclaimer:</strong>
        This project is for academic and educational purposes only and is
        <strong>not</strong> a clinically validated diagnostic tool. It must not
        be used for medical diagnosis, treatment decisions, or as a substitute
        for professional healthcare advice.
    </div>
    """,
    unsafe_allow_html=True,
)
st.caption("Stroke Prediction Team Project — About (Member 5)")
