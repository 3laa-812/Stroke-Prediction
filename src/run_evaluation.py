"""Member 4 evaluation, explainability, and reporting for Stroke Prediction.

This script is read-only with respect to existing project artifacts (data,
models, Member 1-3 code and reports). It loads the raw dataset and the saved
pipeline, recreates the exact Member 3 test split, and writes Member 4 outputs:

- reports/test_predictions.csv
- reports/permutation_importance.csv
- reports/threshold_analysis.csv
- reports/subgroup_analysis.csv
- reports/bootstrap_confidence_intervals.csv
- reports/false_positives.csv
- reports/false_negatives.csv
- reports/figures/calibration_curve.png
- reports/figures/permutation_importance.png
- reports/figures/threshold_analysis.png
- reports/figures/subgroup_performance.png
- reports/evaluation_report.md

Run from the repository root with:  python -m src.run_evaluation
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import calibration_curve
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from src.data_loader import ID_COLUMN, load_dataset, split_features_target
from src.predict import load_model_and_metadata
from src.preprocessing import ALL_MODEL_FEATURES

ROOT_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
EXPERIMENT_RESULTS_PATH = REPORTS_DIR / "experiment_results.json"

TEST_SIZE = 0.20
RANDOM_STATE = 42
THRESHOLD_DEFAULT = 0.50
THRESHOLD_FROZEN = 0.65
N_BOOTSTRAP = 2000
PERMUTATION_REPEATS = 30
SMALL_POSITIVE_LIMIT = 10

DISCLAIMER = (
    "This project is for academic research and educational demonstration only. "
    "It is not a medical diagnostic tool and must not be used to make clinical decisions."
)


# ---------------------------------------------------------------------------
# Core metric helpers (also imported by tests)
# ---------------------------------------------------------------------------

def predict_at_threshold(y_prob: np.ndarray | pd.Series, threshold: float) -> np.ndarray:
    """Return hard class predictions using a fixed probability threshold."""
    probs = np.asarray(y_prob, dtype=float)
    return (probs >= float(threshold)).astype(int)


def confusion_counts(y_true: np.ndarray | pd.Series, y_pred: np.ndarray | pd.Series) -> Dict[str, int]:
    """Return TN, FP, FN, TP for binary labels with positive class 1."""
    yt = np.asarray(y_true).astype(int)
    yp = np.asarray(y_pred).astype(int)
    tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
    return {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def safe_roc_auc(y_true: np.ndarray | pd.Series, y_prob: np.ndarray | pd.Series) -> float:
    """ROC-AUC from probabilities; NaN when only one class is present."""
    yt = np.asarray(y_true).astype(int)
    yp = np.asarray(y_prob, dtype=float)
    if yt.size == 0 or len(np.unique(yt)) < 2:
        return float("nan")
    return float(roc_auc_score(yt, yp))


def safe_average_precision(y_true: np.ndarray | pd.Series, y_prob: np.ndarray | pd.Series) -> float:
    """PR-AUC (average precision) from probabilities; NaN with one class."""
    yt = np.asarray(y_true).astype(int)
    yp = np.asarray(y_prob, dtype=float)
    if yt.size == 0 or len(np.unique(yt)) < 2:
        return float("nan")
    return float(average_precision_score(yt, yp))


def compute_metrics(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray | pd.Series,
    threshold: float = THRESHOLD_DEFAULT,
) -> Dict[str, Any]:
    """Compute threshold metrics plus probability-based ROC-AUC and PR-AUC."""
    yt = np.asarray(y_true).astype(int)
    yp = np.asarray(y_prob, dtype=float)
    y_pred = predict_at_threshold(yp, threshold)
    counts = confusion_counts(yt, y_pred)
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(yt, y_pred)),
        "precision": float(precision_score(yt, y_pred, zero_division=0)),
        "recall": float(recall_score(yt, y_pred, zero_division=0)),
        "f1": float(f1_score(yt, y_pred, zero_division=0)),
        "roc_auc": safe_roc_auc(yt, yp),
        "pr_auc": safe_average_precision(yt, yp),
        **counts,
    }


def bootstrap_metric_cis(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray | pd.Series,
    threshold: float = THRESHOLD_FROZEN,
    n_boot: int = N_BOOTSTRAP,
    random_state: int = RANDOM_STATE,
) -> Dict[str, Dict[str, float]]:
    """95% bootstrap confidence intervals for test-set metrics.

    Invalid bootstrap samples are skipped per metric: samples without a
    positive class cannot define recall/precision/F1/ROC-AUC/PR-AUC; samples
    without a predicted positive cannot define precision/F1; samples without
    both classes cannot define ROC-AUC/PR-AUC.
    """
    yt = np.asarray(y_true).astype(int)
    yp = np.asarray(y_prob, dtype=float)
    n = len(yt)
    metric_names = ["precision", "recall", "f1", "roc_auc", "pr_auc"]
    values: Dict[str, List[float]] = {m: [] for m in metric_names}

    if n == 0:
        return {
            m: {"ci_low": float("nan"), "ci_high": float("nan"), "n_valid": 0, "n_boot": int(n_boot)}
            for m in metric_names
        }

    rng = np.random.default_rng(random_state)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt_b = yt[idx]
        yp_b = yp[idx]
        pred_b = predict_at_threshold(yp_b, threshold)
        has_pos = bool(np.any(yt_b == 1))
        has_neg = bool(np.any(yt_b == 0))
        has_pred_pos = bool(np.any(pred_b == 1))

        if has_pos:
            if has_pred_pos:
                values["precision"].append(float(precision_score(yt_b, pred_b, zero_division=0)))
                values["f1"].append(float(f1_score(yt_b, pred_b, zero_division=0)))
            values["recall"].append(float(recall_score(yt_b, pred_b, zero_division=0)))
        if has_pos and has_neg:
            values["roc_auc"].append(float(roc_auc_score(yt_b, yp_b)))
            values["pr_auc"].append(float(average_precision_score(yt_b, yp_b)))

    out: Dict[str, Dict[str, float]] = {}
    for metric in metric_names:
        arr = np.asarray(values[metric], dtype=float)
        out[metric] = {
            "ci_low": float(np.percentile(arr, 2.5)) if arr.size else float("nan"),
            "ci_high": float(np.percentile(arr, 97.5)) if arr.size else float("nan"),
            "n_valid": int(arr.size),
            "n_boot": int(n_boot),
        }
    return out


# ---------------------------------------------------------------------------
# Data and model loading
# ---------------------------------------------------------------------------

def recreate_test_split() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """Recreate the exact Member 3 stratified 80/20 train/test split."""
    raw_df = load_dataset()
    X, y = split_features_target(raw_df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    ids_test = raw_df.loc[X_test.index, ID_COLUMN].copy()
    return raw_df, X_train, X_test, y_train, y_test, ids_test


def load_saved_model() -> Tuple[Any, Dict[str, Any], List[str]]:
    """Load the saved pipeline and metadata, capturing version warnings."""
    version_warnings: List[str] = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pipeline, metadata = load_model_and_metadata()
        for item in caught:
            if isinstance(item.message, InconsistentVersionWarning) or "version" in str(item.message).lower():
                version_warnings.append(str(item.message))
    return pipeline, metadata, version_warnings


# ---------------------------------------------------------------------------
# Analysis builders
# ---------------------------------------------------------------------------

def build_threshold_table(y_true: np.ndarray | pd.Series, y_prob: np.ndarray | pd.Series) -> pd.DataFrame:
    """Precision, recall, and F1 from 0.05 to 0.95 (this is analysis only)."""
    yt = np.asarray(y_true).astype(int)
    yp = np.asarray(y_prob, dtype=float)
    rows = []
    for thr in np.round(np.arange(0.05, 0.951, 0.05), 2):
        pred = predict_at_threshold(yp, thr)
        rows.append({
            "threshold": float(thr),
            "precision": float(precision_score(yt, pred, zero_division=0)),
            "recall": float(recall_score(yt, pred, zero_division=0)),
            "f1": float(f1_score(yt, pred, zero_division=0)),
        })
    return pd.DataFrame(rows)


def evaluate_subgroup_mask(
    y_true: np.ndarray, y_pred: np.ndarray, mask: np.ndarray
) -> Dict[str, Any]:
    """Compute subgroup metrics on a boolean mask."""
    yt = y_true[mask]
    yp = y_pred[mask]
    n_samples = int(mask.sum())
    n_positive = int(yt.sum()) if n_samples else 0
    if n_samples == 0:
        return {
            "n_samples": 0, "n_positive": 0,
            "precision": float("nan"), "recall": float("nan"), "f1": float("nan"),
        }
    return {
        "n_samples": n_samples,
        "n_positive": n_positive,
        "precision": float(precision_score(yt, yp, zero_division=0)),
        "recall": float(recall_score(yt, yp, zero_division=0)),
        "f1": float(f1_score(yt, yp, zero_division=0)),
    }


def build_subgroup_table(
    X_test: pd.DataFrame,
    y_test: pd.Series,
    y_prob: np.ndarray,
    threshold: float = THRESHOLD_FROZEN,
) -> pd.DataFrame:
    """Subgroup metrics for age groups, gender, residence, smoking, comorbidity."""
    yt = np.asarray(y_test).astype(int)
    y_pred = predict_at_threshold(y_prob, threshold)

    age = X_test["age"].to_numpy()
    age_masks = [
        ("<30", age < 30),
        ("30-49", (age >= 30) & (age < 50)),
        ("50-69", (age >= 50) & (age < 70)),
        ("70+", age >= 70),
    ]

    group_defs: List[Tuple[str, str, List[Tuple[str, np.ndarray]]]] = [
        ("Age Group", "age", age_masks),
        ("Gender", "gender", [
            (str(v), X_test["gender"].to_numpy() == v)
            for v in sorted(X_test["gender"].dropna().unique().tolist())
        ]),
        ("Residence Type", "Residence_type", [
            (str(v), X_test["Residence_type"].to_numpy() == v)
            for v in sorted(X_test["Residence_type"].dropna().unique().tolist())
        ]),
        ("Smoking Status", "smoking_status", [
            (str(v), X_test["smoking_status"].to_numpy() == v)
            for v in ["never smoked", "formerly smoked", "smokes", "Unknown"]
            if (X_test["smoking_status"].to_numpy() == v).any()
        ]),
        ("Hypertension", "hypertension", [
            ("0 (No)", X_test["hypertension"].to_numpy() == 0),
            ("1 (Yes)", X_test["hypertension"].to_numpy() == 1),
        ]),
        ("Heart Disease", "heart_disease", [
            ("0 (No)", X_test["heart_disease"].to_numpy() == 0),
            ("1 (Yes)", X_test["heart_disease"].to_numpy() == 1),
        ]),
    ]

    rows = []
    for feature_label, feature_key, masks in group_defs:
        for label, mask in masks:
            stats = evaluate_subgroup_mask(yt, y_pred, np.asarray(mask, dtype=bool))
            flag = "Yes (few positives)" if stats["n_positive"] < SMALL_POSITIVE_LIMIT else "No"
            rows.append({
                "group_feature": feature_label,
                "feature_key": feature_key,
                "subgroup": label,
                **stats,
                "small_positive_warning": flag,
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def plot_calibration(y_true: np.ndarray, y_prob: np.ndarray, brier: float, path: Path) -> pd.DataFrame:
    """Save reliability diagram and return the binned calibration table."""
    prob_true, prob_pred = calibration_curve(
        y_true, y_prob, n_bins=10, strategy="quantile"
    )
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Perfect calibration")
    ax.plot(prob_pred, prob_true, marker="o", color="#4C72B0", lw=2,
            label=f"HistGradientBoosting (Brier = {brier:.4f})")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Fraction of actual positives")
    ax.set_title("Calibration Curve (Test Set, quantile bins)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return pd.DataFrame({"mean_predicted_probability": prob_pred, "fraction_positive": prob_true})


def plot_permutation(perm_df: pd.DataFrame, path: Path) -> None:
    """Save permutation importance bar chart with error bars."""
    ordered = perm_df.sort_values("importance_mean", ascending=True)
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.barh(
        ordered["feature"], ordered["importance_mean"], xerr=ordered["importance_std"],
        color="#4C72B0", capsize=3,
    )
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("Mean decrease in PR-AUC (Average Precision) when shuffled")
    ax.set_ylabel("Feature")
    ax.set_title("Permutation Importance on Test Set (PR-AUC scoring)")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_thresholds(thr_df: pd.DataFrame, path: Path) -> None:
    """Save precision/recall/F1 vs threshold figure."""
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(thr_df["threshold"], thr_df["precision"], marker="o", ms=4, label="Precision")
    ax.plot(thr_df["threshold"], thr_df["recall"], marker="s", ms=4, label="Recall")
    ax.plot(thr_df["threshold"], thr_df["f1"], marker="^", ms=4, label="F1-score")
    for thr in (THRESHOLD_DEFAULT, THRESHOLD_FROZEN):
        ax.axvline(thr, color="gray", linestyle="--", lw=1)
        ax.text(thr + 0.01, 0.98, f"thr={thr:.2f}", transform=ax.get_xaxis_transform(),
                va="top", fontsize=8, color="dimgray")
    ax.set_xlabel("Probability threshold")
    ax.set_ylabel("Score")
    ax.set_title("Threshold Analysis on Test Set (analysis only, no threshold selection)")
    ax.set_xlim(0.03, 0.97)
    ax.set_ylim(0, 1.02)
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_subgroups(sub_df: pd.DataFrame, path: Path) -> None:
    """Save subgroup precision/recall/F1 comparison figure."""
    features = sub_df["group_feature"].unique().tolist()
    n_cols = 2
    n_rows = int(np.ceil(len(features) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(13, 4 * n_rows))
    axes = np.atleast_1d(axes).ravel()

    for ax, feature in zip(axes, features):
        sub = sub_df[sub_df["group_feature"] == feature].copy()
        labels = [
            f"{row.subgroup}\n(n={int(row.n_samples)}, pos={int(row.n_positive)})"
            for row in sub.itertuples()
        ]
        x = np.arange(len(sub))
        width = 0.27
        ax.bar(x - width, sub["precision"], width, label="Precision")
        ax.bar(x, sub["recall"], width, label="Recall")
        ax.bar(x + width, sub["f1"], width, label="F1-score")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Score")
        ax.set_title(f"Subgroup Performance — {feature} (threshold 0.65)")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8)

    for ax in axes[len(features):]:
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Report helpers
# ---------------------------------------------------------------------------

def md_table(rows: List[List[Any]], header: List[str]) -> str:
    """Create a Markdown table from rows."""
    lines = ["| " + " | ".join(str(h) for h in header) + " |",
             "|" + "|".join("---" for _ in header) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(c) for c in row) + " |")
    return "\n".join(lines)


def fmt(x: Any, digits: int = 4) -> str:
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    try:
        v = float(x)
    except (TypeError, ValueError):
        return str(x)
    if np.isnan(v):
        return "NaN"
    return f"{v:.{digits}f}"


def compare_with_experiment_results(
    m050: Dict[str, Any], m065: Dict[str, Any], exp_path: Path
) -> Tuple[List[List[str]], bool]:
    """Compare computed metrics with stored Member 3 results."""
    rows: List[List[str]] = []
    if not exp_path.exists():
        return rows, False
    with open(exp_path, "r", encoding="utf-8") as f:
        exp = json.load(f)
    stored_map = {
        "0.50": exp.get("test_metrics_default_0_5"),
        "0.65": exp.get("test_metrics_selected_threshold"),
    }
    computed_map = {"0.50": m050, "0.65": m065}
    any_diff = False
    for thr_key, stored in stored_map.items():
        if not stored:
            continue
        comp = computed_map[thr_key]
        for metric in ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]:
            diff = abs(float(comp[metric]) - float(stored[metric]))
            match = diff <= 1e-9
            if not match:
                any_diff = True
            rows.append([thr_key, metric, fmt(comp[metric]), fmt(stored[metric]),
                         f"{diff:.2e}", "Match" if match else "Different"])
        for cm_key in ["tn", "fp", "fn", "tp"]:
            same = int(comp[cm_key]) == int(stored["confusion_matrix"][cm_key])
            if not same:
                any_diff = True
            rows.append([thr_key, f"cm_{cm_key}", int(comp[cm_key]),
                         int(stored["confusion_matrix"][cm_key]), "0" if same else "1",
                         "Match" if same else "Different"])
    return rows, any_diff


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run_evaluation() -> Dict[str, Any]:
    """Run all Member 4 evaluation, explainability, and report generation."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Recreate exact split
    raw_df, X_train, X_test, y_train, y_test, ids_test = recreate_test_split()
    if X_test.shape[0] != 1022 or int(y_test.sum()) != 50:
        raise RuntimeError(
            f"Unexpected test split: n={X_test.shape[0]}, positives={int(y_test.sum())}"
        )

    # 2. Load saved model (no fitting)
    pipeline, metadata, version_warnings = load_saved_model()
    threshold = float(metadata.get("threshold", THRESHOLD_FROZEN))

    # 3. Predictions on test set only (pipeline is already fitted)
    y_true = y_test.to_numpy().astype(int)
    y_prob = pipeline.predict_proba(X_test[ALL_MODEL_FEATURES])[:, 1]
    y_pred_050 = predict_at_threshold(y_prob, THRESHOLD_DEFAULT)
    y_pred_065 = predict_at_threshold(y_prob, THRESHOLD_FROZEN)

    # 4. Save test predictions
    pred_df = pd.DataFrame({
        "id": ids_test.to_numpy(),
        "y_true": y_true,
        "y_prob": y_prob,
        "y_pred_050": y_pred_050,
        "y_pred_065": y_pred_065,
    })
    pred_path = REPORTS_DIR / "test_predictions.csv"
    pred_df.to_csv(pred_path, index=False)

    # 5. Metrics
    m050 = compute_metrics(y_true, y_prob, THRESHOLD_DEFAULT)
    m065 = compute_metrics(y_true, y_prob, THRESHOLD_FROZEN)
    comparison_rows, any_diff = compare_with_experiment_results(m050, m065, EXPERIMENT_RESULTS_PATH)

    # 6. Calibration
    brier = float(brier_score_loss(y_true, y_prob))
    calib_df = plot_calibration(y_true, y_prob, brier, FIGURES_DIR / "calibration_curve.png")
    calib_df.to_csv(REPORTS_DIR / "calibration_bins.csv", index=False)

    # 7. Permutation importance
    perm = permutation_importance(
        pipeline,
        X_test[ALL_MODEL_FEATURES],
        y_test,
        scoring="average_precision",
        n_repeats=PERMUTATION_REPEATS,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    perm_df = pd.DataFrame({
        "feature": list(X_test[ALL_MODEL_FEATURES].columns),
        "importance_mean": perm.importances_mean,
        "importance_std": perm.importances_std,
    }).sort_values("importance_mean", ascending=False).reset_index(drop=True)
    perm_df.to_csv(REPORTS_DIR / "permutation_importance.csv", index=False)
    plot_permutation(perm_df, FIGURES_DIR / "permutation_importance.png")

    # 8. Threshold analysis (analysis only, no new threshold chosen)
    thr_df = build_threshold_table(y_true, y_prob)
    thr_df.to_csv(REPORTS_DIR / "threshold_analysis.csv", index=False)
    plot_thresholds(thr_df, FIGURES_DIR / "threshold_analysis.png")

    # 9. Subgroup analysis at 0.65
    sub_df = build_subgroup_table(X_test, y_test, y_prob, THRESHOLD_FROZEN)
    sub_df.to_csv(REPORTS_DIR / "subgroup_analysis.csv", index=False)
    plot_subgroups(sub_df, FIGURES_DIR / "subgroup_performance.png")

    # 10. Bootstrap confidence intervals
    boot = bootstrap_metric_cis(y_true, y_prob, THRESHOLD_FROZEN, N_BOOTSTRAP, RANDOM_STATE)
    boot_rows = []
    point = {"precision": m065["precision"], "recall": m065["recall"], "f1": m065["f1"],
             "roc_auc": m065["roc_auc"], "pr_auc": m065["pr_auc"]}
    for metric in ["precision", "recall", "f1", "roc_auc", "pr_auc"]:
        boot_rows.append({
            "metric": metric,
            "point_estimate": point[metric],
            "ci_low_2_5": boot[metric]["ci_low"],
            "ci_high_97_5": boot[metric]["ci_high"],
            "n_valid_bootstrap": boot[metric]["n_valid"],
            "n_bootstrap": boot[metric]["n_boot"],
        })
    boot_df = pd.DataFrame(boot_rows)
    boot_df.to_csv(REPORTS_DIR / "bootstrap_confidence_intervals.csv", index=False)

    # 11. Error analysis at 0.65
    base_cols = [ID_COLUMN] + list(ALL_MODEL_FEATURES)
    base_test = pd.concat([ids_test, X_test[ALL_MODEL_FEATURES]], axis=1)
    error_df = base_test.copy()
    error_df["y_true"] = y_true
    error_df["y_prob"] = y_prob
    error_df["y_pred_065"] = y_pred_065
    fp_df = error_df[(error_df["y_true"] == 0) & (error_df["y_pred_065"] == 1)].drop(columns=["y_pred_065"])
    fn_df = error_df[(error_df["y_true"] == 1) & (error_df["y_pred_065"] == 0)].drop(columns=["y_pred_065"])
    fp_df.to_csv(REPORTS_DIR / "false_positives.csv", index=False)
    fn_df.to_csv(REPORTS_DIR / "false_negatives.csv", index=False)

    # 12. Build report
    report_text = build_report(
        raw_df=raw_df,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        metadata=metadata,
        threshold=threshold,
        m050=m050,
        m065=m065,
        comparison_rows=comparison_rows,
        any_diff=any_diff,
        brier=brier,
        non_calibration_gap=float(np.mean(y_prob) - np.mean(y_true)),
        perm_df=perm_df,
        thr_df=thr_df,
        sub_df=sub_df,
        boot_df=boot_df,
        n_fp=len(fp_df),
        n_fn=len(fn_df),
        version_warnings=version_warnings,
    )
    report_path = REPORTS_DIR / "evaluation_report.md"
    report_path.write_text(report_text, encoding="utf-8")

    return {
        "test_rows": int(len(y_test)),
        "test_positives": int(y_test.sum()),
        "metrics_050": m050,
        "metrics_065": m065,
        "brier": brier,
        "any_diff_vs_experiment_results": any_diff,
        "version_warnings": version_warnings,
        "n_false_positives": int(len(fp_df)),
        "n_false_negatives": int(len(fn_df)),
        "outputs": [
            str(pred_path),
            str(REPORTS_DIR / "permutation_importance.csv"),
            str(REPORTS_DIR / "threshold_analysis.csv"),
            str(REPORTS_DIR / "subgroup_analysis.csv"),
            str(REPORTS_DIR / "bootstrap_confidence_intervals.csv"),
            str(REPORTS_DIR / "false_positives.csv"),
            str(REPORTS_DIR / "false_negatives.csv"),
            str(REPORTS_DIR / "calibration_bins.csv"),
            str(FIGURES_DIR / "calibration_curve.png"),
            str(FIGURES_DIR / "permutation_importance.png"),
            str(FIGURES_DIR / "threshold_analysis.png"),
            str(FIGURES_DIR / "subgroup_performance.png"),
            str(report_path),
        ],
    }


def build_report(
    raw_df: pd.DataFrame,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    metadata: Dict[str, Any],
    threshold: float,
    m050: Dict[str, Any],
    m065: Dict[str, Any],
    comparison_rows: List[List[str]],
    any_diff: bool,
    brier: float,
    non_calibration_gap: float,
    perm_df: pd.DataFrame,
    thr_df: pd.DataFrame,
    sub_df: pd.DataFrame,
    boot_df: pd.DataFrame,
    n_fp: int,
    n_fn: int,
    version_warnings: List[str],
) -> str:
    """Compose the Member 4 evaluation report in English Markdown."""
    lines: List[str] = []
    add = lines.append

    add("# Evaluation and Explainability Report — Stroke Prediction (Member 4)")
    add("")
    add(f"> {DISCLAIMER}")
    add("")

    # 1. Overview
    add("## 1. Project Evaluation Overview")
    add("")
    add("This report covers the independent evaluation and explainability of the "
        "Stroke Prediction model. It uses the raw dataset, the existing saved "
        f"`{metadata.get('model_name', 'HistGradientBoosting')}` pipeline in "
        "`models/best_model.joblib`, and the exact same stratified train/test split "
        "used during training. No model was retrained or modified. No new threshold "
        "was selected on test data. All outputs are generated by `python -m src.run_evaluation`.")
    add("")

    # 2. Dataset and test set
    add("## 2. Dataset and Test Set Description")
    add("")
    add(f"- Dataset: `data/raw/healthcare-dataset-stroke-data.csv`, {len(raw_df)} rows, "
        f"{len(raw_df.columns)} columns.")
    add(f"- Positive class (`stroke = 1`): {int((raw_df['stroke'] == 1).sum())} rows "
        f"({(raw_df['stroke'] == 1).mean() * 100:.2f}%), negative "
        f"{int((raw_df['stroke'] == 0).sum())} rows.")
    add(f"- Split: `train_test_split(test_size=0.2, random_state=42, stratify=y)`, "
        "created from the raw CSV before any preprocessing.")
    add(f"- Training set: {len(X_train)} rows, {int(y_train.sum())} positives.")
    add(f"- Test set: {len(X_test)} rows, {int(y_test.sum())} positives "
        f"({y_test.mean() * 100:.2f}%).")
    add("- `id` is excluded from features and kept only for record traceability in output CSVs.")
    add("")

    # 3. Model and preprocessing
    add("## 3. Model and Preprocessing Summary")
    add("")
    add(f"- Model: `{metadata.get('model_name')}` with parameters "
        f"`{metadata.get('best_params')}`.")
    add(f"- Frozen decision threshold: `{threshold:.2f}` (selected earlier from training "
        "out-of-fold probabilities by maximizing F1; not selected on test data).")
    add("- Pipeline: numerical features (`age`, `avg_glucose_level`, `bmi`) use median "
        "imputation and StandardScaler; categorical features (`gender`, `ever_married`, "
        "`work_type`, `Residence_type`, `smoking_status`) use most-frequent imputation "
        "and OneHotEncoder(handle_unknown='ignore'); binary features (`hypertension`, "
        "`heart_disease`) pass through unchanged.")
    add("- Imbalance handling: the final classifier uses `class_weight='balanced'`. "
        "SMOTE was tested earlier only on Logistic Regression and is not used in the "
        "final model.")
    add("- The full saved Pipeline is used for prediction. `fit` was never called on test data.")
    add("")

    # 4. Metrics comparison
    add("## 4. Evaluation Metrics Comparison")
    add("")
    rows = [
        ["0.50", fmt(m050["accuracy"]), fmt(m050["precision"]), fmt(m050["recall"]),
         fmt(m050["f1"]), fmt(m050["roc_auc"]), fmt(m050["pr_auc"])],
        ["0.65", fmt(m065["accuracy"]), fmt(m065["precision"]), fmt(m065["recall"]),
         fmt(m065["f1"]), fmt(m065["roc_auc"]), fmt(m065["pr_auc"])],
    ]
    add(md_table(rows, ["Threshold", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC"]))
    add("")
    add("ROC-AUC and PR-AUC (Average Precision) are calculated from predicted "
        "probabilities, not from hard class predictions. Accuracy is misleading because "
        "the dataset is imbalanced: a majority-class predictor already reaches about 95% accuracy.")
    add("")
    add("**Metric definition note:** the PR-AUC values in this report are Scikit-learn "
        "`average_precision_score` (step-wise Average Precision). They are not the "
        "trapezoidal area under the precision-recall curve (`auc(recall, precision)`). "
        "Both are often called PR-AUC in the literature. Only Average Precision is "
        "reported here.")
    add("")
    add("### Comparison with `reports/experiment_results.json`")
    add("")
    if comparison_rows:
        add(md_table(comparison_rows, ["Threshold", "Metric", "Computed", "Stored", "Abs diff", "Status"]))
        add("")
        if any_diff:
            add("**Discrepancy found:** some computed values differ from the stored "
                "Member 3 results. The most likely cause is the Scikit-learn version "
                "mismatch: the model was serialized with a newer Scikit-learn than the "
                f"local version `{sklearn.__version__}`. The stored model was not "
                "modified, and results were not forced to match.")
        else:
            add("All computed metrics and confusion-matrix counts match the stored "
                "Member 3 results within `1e-9`. Note: the model was serialized with a "
                f"newer Scikit-learn version than the local `{sklearn.__version__}`, "
                "which raises an `InconsistentVersionWarning` on load but produced "
                "identical results here.")
    else:
        add("`reports/experiment_results.json` was not found; comparison skipped.")
    add("")

    # 5. Confusion matrix
    add("## 5. Confusion Matrix Analysis")
    add("")
    rows = [
        ["0.50", m050["tn"], m050["fp"], m050["fn"], m050["tp"]],
        ["0.65", m065["tn"], m065["fp"], m065["fn"], m065["tp"]],
    ]
    add(md_table(rows, ["Threshold", "True Negatives", "False Positives",
                        "False Negatives", "True Positives"]))
    add("")
    add(f"At threshold 0.65 the model finds {m065['tp']} of {m065['tp'] + m065['fn']} "
        f"test positives and misses {m065['fn']}. It raises {m065['fp']} false alarms "
        f"out of {m065['fp'] + m065['tn']} negatives. At threshold 0.50 recall is higher "
        f"({fmt(m050['recall'])}) but false positives increase to {m050['fp']}.")
    add("")

    # 6. ROC and PR
    add("## 6. ROC and Precision-Recall Analysis")
    add("")
    add(f"- ROC-AUC (probabilities): `{fmt(m065['roc_auc'])}`. It measures ranking "
        "quality across all thresholds and is independent of any single threshold.")
    add(f"- PR-AUC / Average Precision (probabilities): `{fmt(m065['pr_auc'])}`. "
        f"This is `average_precision_score` (step-wise Average Precision), not a "
        f"trapezoidal precision-recall AUC. The no-skill baseline equals the positive "
        f"rate, about `{y_test.mean():.3f}` ({int(y_test.sum())} positives out of "
        f"{len(y_test)}). Average Precision is more informative than ROC-AUC for this "
        "imbalanced task.")
    add("- A high ROC-AUC does not mean high precision at a useful recall: with only "
        "about 4.9% positives, many false positives are expected at lower thresholds.")
    add("- Existing Member 3 test curves figure: ![ROC and PR curves](figures/test_roc_pr_curves.png)")
    add("")

    # 7. Calibration
    add("## 7. Calibration Analysis")
    add("")
    add(f"- Brier Score: `{fmt(brier)}` (lower is better; 0 is perfect).")
    add(f"- Mean predicted probability on test: `{float(np.mean(pd.read_csv(REPORTS_DIR / 'test_predictions.csv')['y_prob'])):.4f}` "
        f"versus observed positive rate `{y_test.mean():.4f}` (difference `{non_calibration_gap:+.4f}`).")
    add("- The final classifier uses `class_weight='balanced'`. Class weighting changes "
        "the training loss so the minority class gets more weight. This often pushes "
        "predicted probabilities upward and breaks calibration. A high ROC-AUC does "
        "not mean that predicted probabilities are well calibrated.")
    add("- No probability calibration (for example Platt scaling or isotonic regression) "
        "was applied, and the model was not retrained. Probabilities should be read as "
        "relative risk scores for this academic analysis, not as exact clinical risks.")
    add("")
    add("![Calibration curve](figures/calibration_curve.png)")
    add("")
    add("Binned reliability values are saved in `reports/calibration_bins.csv`.")
    add("")

    # 8. Permutation importance
    add("## 8. Permutation Feature Importance")
    add("")
    add("Permutation importance measures how much model performance changes when one "
        "original input feature is shuffled. A large drop in PR-AUC (Average Precision) "
        "means the model relies on that feature. The complete saved Pipeline receives a "
        "DataFrame with the 10 original feature names; shuffling happens on original "
        "columns before the ColumnTransformer and OneHotEncoder, so no encoded feature "
        f"names are shown. Settings: scoring=`average_precision`, n_repeats=`{PERMUTATION_REPEATS}`, "
        f"random_state=`{RANDOM_STATE}`, evaluated on the test set.")
    add("")
    rows = [
        [r.feature, fmt(r.importance_mean), fmt(r.importance_std)]
        for r in perm_df.itertuples()
    ]
    add(md_table(rows, ["Feature", "Mean PR-AUC decrease", "Std"]))
    add("")
    add("Permutation importance is computed on the same test set that is used for "
        "evaluation. It is an exploratory explanation of this evaluated model, not an "
        "independent validation of feature importance. A separate dataset would be "
        "needed to confirm feature importance. Permutation importance shows model "
        "dependence, not causation. Correlated features can share or hide importance.")
    add("")
    add("![Permutation importance](figures/permutation_importance.png)")
    add("")
    add("Full values: `reports/permutation_importance.csv`.")
    add("")

    # 9. Threshold analysis
    add("## 9. Threshold Analysis")
    add("")
    t50 = thr_df.loc[np.isclose(thr_df["threshold"], 0.50)].iloc[0]
    t65 = thr_df.loc[np.isclose(thr_df["threshold"], 0.65)].iloc[0]
    add("Metrics from threshold 0.05 to 0.95 (step 0.05) on the test set are computed "
        "for analysis only. No new threshold was selected from the test set; the frozen "
        "threshold 0.65 is retained.")
    add("")
    rows = [
        ["0.50", fmt(t50["precision"]), fmt(t50["recall"]), fmt(t50["f1"])],
        ["0.65", fmt(t65["precision"]), fmt(t65["recall"]), fmt(t65["f1"])],
    ]
    add(md_table(rows, ["Threshold", "Precision", "Recall", "F1-score"]))
    add("")
    add("Trade-off between 0.50 and 0.65: lowering the threshold to 0.50 catches more "
        "positives (higher recall) but increases false alarms (lower precision). Raising "
        "the threshold to 0.65 raises precision and F1 slightly but misses more true "
        "positives. Both operating points fail to detect a large share of positives or "
        "produce many false alarms; neither is clinically safe.")
    add("")
    add("![Threshold analysis](figures/threshold_analysis.png)")
    add("")
    add("Full values: `reports/threshold_analysis.csv`.")
    add("")

    # 10. FP / FN analysis
    add("## 10. False Positive and False Negative Analysis")
    add("")
    add(f"At threshold 0.65, the test set has **{n_fp} false positives** "
        f"(`reports/false_positives.csv`) and **{n_fn} false negatives** "
        f"(`reports/false_negatives.csv`). Each error file includes `id`, the original "
        "feature values, `y_true`, and `y_prob`.")
    add("")
    add("A false negative is a positive test case that the model did not flag. In a "
        "screening setting, a missed positive can delay further review, so recall "
        "matters. A false positive is a negative test case that the model flagged. "
        "In a screening setting, false alarms create extra follow-up workload and "
        "anxiety. In this academic project, the errors show the limits of a small, "
        "imbalanced tabular dataset. They do not describe any individual's health. "
        "No person is labeled healthy or sick based on these predictions.")
    add("")

    # 11. Subgroup analysis
    add("## 11. Subgroup Analysis")
    add("")
    add(f"Subgroup metrics are computed at the frozen threshold 0.65. Groups with fewer "
        f"than {SMALL_POSITIVE_LIMIT} positive cases are flagged. Small groups do not "
        "support strong fairness or demographic conclusions.")
    add("")
    rows = []
    for r in sub_df.itertuples():
        rows.append([
            r.group_feature, r.subgroup, int(r.n_samples), int(r.n_positive),
            fmt(r.precision), fmt(r.recall), fmt(r.f1), r.small_positive_warning,
        ])
    add(md_table(rows, ["Group feature", "Subgroup", "N samples", "N positives",
                        "Precision", "Recall", "F1", "Few positives?"]))
    add("")
    add("Rare categories (for example `gender = Other`) do not have enough records for "
        "reliable subgroup estimates. Subgroup differences here may come from small "
        "sample size and must not be read as fairness or clinical conclusions.")
    add("")
    add("![Subgroup performance](figures/subgroup_performance.png)")
    add("")
    add("Full values: `reports/subgroup_analysis.csv`.")
    add("")

    # 12. Bootstrap
    add("## 12. Bootstrap Confidence Intervals")
    add("")
    add(f"95% percentile bootstrap confidence intervals with {N_BOOTSTRAP} sample-level "
        f"resamples and fixed `random_state={RANDOM_STATE}`, using the frozen threshold "
        "0.65. Invalid resamples are excluded per metric: a resample with no positives "
        "cannot define recall, precision, F1, ROC-AUC, or PR-AUC; a resample with no "
        "predicted positives cannot define precision or F1; ROC-AUC and PR-AUC also "
        "need both classes. The test set has only 50 positive cases, so the intervals "
        "are wide and show real uncertainty.")
    add("")
    rows = []
    for r in boot_df.itertuples():
        rows.append([
            r.metric, fmt(r.point_estimate),
            f"[{fmt(r.ci_low_2_5)}, {fmt(r.ci_high_97_5)}]",
            f"{int(r.n_valid_bootstrap)}/{int(r.n_bootstrap)}",
        ])
    add(md_table(rows, ["Metric", "Point estimate", "95% CI", "Valid resamples"]))
    add("")
    add("Full values: `reports/bootstrap_confidence_intervals.csv`.")
    add("")

    # 13. Limitations
    add("## 13. Limitations")
    add("")
    add("- **Class imbalance:** the positive Stroke class represents approximately 4.87% "
        "of the dataset, so accuracy is misleading and precision is low.")
    add("- **Small test positives:** the test set contains only 50 positive cases. "
        "Metric estimates and bootstrap intervals are wide and unstable.")
    add("- **Imbalance handling:** the final model uses class weights, not SMOTE. "
        "Class weights can distort probability calibration.")
    add("- **Threshold origin:** the 0.65 threshold was previously selected using "
        "training out-of-fold probabilities, not test data. It was kept fixed here.")
    add("- **Missing BMI:** BMI contains missing values (201 rows, 3.93% overall, and "
        "16.06% of stroke cases versus 3.31% of non-stroke cases). Median imputation "
        "inside the pipeline may reduce or blur this signal.")
    add("- **Rare categories:** categories such as `gender = Other` (1 row) and "
        "`work_type = Never_worked` (22 rows) do not support reliable subgroup conclusions.")
    add("- **No clinical validation:** this is an academic dataset with no external "
        "validation and no temporal validation.")
    if version_warnings:
        add(f"- **Scikit-learn version mismatch:** the model was serialized with a newer "
            f"Scikit-learn than the local version `{sklearn.__version__}`. Loading emits "
            "an `InconsistentVersionWarning`. The model was not modified or re-saved.")
    else:
        add("- **Scikit-learn version check:** no version warning was raised when the "
            f"model was loaded with local Scikit-learn `{sklearn.__version__}`.")
    add("")

    # 14. Conclusion
    add("## 14. Final Conclusion")
    add("")
    add(f"The saved `{metadata.get('model_name')}` pipeline reaches ROC-AUC "
        f"`{fmt(m065['roc_auc'])}` and PR-AUC `{fmt(m065['pr_auc'])}` on the held-out "
        f"test set. At the frozen threshold 0.65 it has precision `{fmt(m065['precision'])}`, "
        f"recall `{fmt(m065['recall'])}`, and F1 `{fmt(m065['f1'])}`. Age and the other "
        "clinical features drive predictions, but probabilities are not well calibrated "
        "and subgroup estimates are uncertain because of small positive counts. "
        "The main value of the model is as an academic demonstration of a leakage-free, "
        "imbalance-aware pipeline, not as a diagnostic system.")
    add("")
    add(f"**Disclaimer:** {DISCLAIMER}")
    add("")
    return "\n".join(lines)


def main() -> None:
    result = run_evaluation()
    print("Member 4 evaluation complete.")
    print(f"Test set: {result['test_rows']} rows, {result['test_positives']} positives")
    for label, key in [("0.50", "metrics_050"), ("0.65", "metrics_065")]:
        m = result[key]
        print(
            f"Threshold {label} -> Accuracy={m['accuracy']:.4f}, "
            f"Precision={m['precision']:.4f}, Recall={m['recall']:.4f}, "
            f"F1={m['f1']:.4f}, ROC-AUC={m['roc_auc']:.4f}, PR-AUC={m['pr_auc']:.4f}, "
            f"TN={m['tn']}, FP={m['fp']}, FN={m['fn']}, TP={m['tp']}"
        )
    print(f"Brier score: {result['brier']:.4f}")
    print(f"False positives @0.65: {result['n_false_positives']} | "
          f"False negatives @0.65: {result['n_false_negatives']}")
    print(f"Matches experiment_results.json: {not result['any_diff_vs_experiment_results']}")
    if result["version_warnings"]:
        print("Warnings detected during model load:")
        for w in result["version_warnings"]:
            print(" -", w.replace("\n", " ")[:200])
    print("Generated files:")
    for path in result["outputs"]:
        print(" -", path)


if __name__ == "__main__":
    main()
