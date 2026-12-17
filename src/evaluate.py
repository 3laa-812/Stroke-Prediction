"""Evaluation metrics, threshold analysis, and diagnostic plots."""

from pathlib import Path
from typing import Any, Dict, Optional
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def compute_classification_metrics(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """Compute binary classification metrics at a given probability threshold."""
    y_true_arr = np.asarray(y_true)
    y_prob_arr = np.asarray(y_prob)
    y_pred = (y_prob_arr >= threshold).astype(int)

    has_both_classes = len(np.unique(y_true_arr)) == 2
    roc_auc = float(roc_auc_score(y_true_arr, y_prob_arr)) if has_both_classes else float("nan")
    pr_auc = float(average_precision_score(y_true_arr, y_prob_arr)) if has_both_classes else float("nan")

    cm = confusion_matrix(y_true_arr, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true_arr, y_pred)),
        "precision": float(precision_score(y_true_arr, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true_arr, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true_arr, y_pred, zero_division=0)),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "classification_report": classification_report(
            y_true_arr, y_pred, labels=[0, 1], target_names=["No Stroke (0)", "Stroke (1)"], zero_division=0
        ),
    }


def evaluate_thresholds(
    y_true: np.ndarray | pd.Series,
    oof_probabilities: np.ndarray,
    thresholds: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    """Evaluate precision, recall, and F1 across candidate probability thresholds."""
    if thresholds is None:
        thresholds = np.round(np.arange(0.10, 0.81, 0.05), 2)

    rows = []
    for thr in thresholds:
        preds = (oof_probabilities >= thr).astype(int)
        rows.append({
            "threshold": float(thr),
            "precision": float(precision_score(y_true, preds, zero_division=0)),
            "recall": float(recall_score(y_true, preds, zero_division=0)),
            "f1": float(f1_score(y_true, preds, zero_division=0)),
        })
    return pd.DataFrame(rows)


def select_best_threshold(threshold_df: pd.DataFrame) -> float:
    """Select the threshold that maximizes F1 on training out-of-fold predictions."""
    best_idx = threshold_df["f1"].idxmax()
    return float(threshold_df.loc[best_idx, "threshold"])


def plot_evaluation_curves(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray,
    threshold: float,
    model_name: str,
    save_dir: Path | str,
) -> None:
    """Save ROC curve, Precision-Recall curve, and Confusion Matrix for the final test set."""
    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    y_pred = (np.asarray(y_prob) >= threshold).astype(int)

    # 1. ROC & PR curves side-by-side
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = roc_auc_score(y_true, y_prob)
    prec, rec, _ = precision_recall_curve(y_true, y_prob)
    pr_auc = average_precision_score(y_true, y_prob)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(fpr, tpr, color="#4C72B0", lw=2, label=f"ROC-AUC = {roc_auc:.3f}")
    axes[0].plot([0, 1], [0, 1], "k--", lw=1, label="Random (0.500)")
    axes[0].set_title(f"ROC Curve — {model_name} (Test Set)")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate (Recall)")
    axes[0].legend(loc="lower right")

    baseline_pr = float(np.mean(y_true))
    axes[1].plot(rec, prec, color="#C44E52", lw=2, label=f"PR-AUC = {pr_auc:.3f}")
    axes[1].axhline(baseline_pr, color="k", linestyle="--", lw=1, label=f"Baseline ({baseline_pr:.3f})")
    axes[1].set_title(f"Precision-Recall Curve — {model_name} (Test Set)")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="upper right")

    plt.tight_layout()
    plt.savefig(out_dir / "test_roc_pr_curves.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 2. Confusion Matrix
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Pred: No Stroke (0)", "Pred: Stroke (1)"],
        yticklabels=["Actual: No Stroke (0)", "Actual: Stroke (1)"],
        ax=ax,
    )
    ax.set_title(f"Test Confusion Matrix — {model_name} (thr={threshold:.2f})")
    plt.tight_layout()
    plt.savefig(out_dir / "test_confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
