"""End-to-end leakage-free training, tuning, threshold selection, and evaluation script."""

import json
from pathlib import Path
from typing import Any, Dict, List
import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.data_loader import ID_COLUMN, TARGET_COLUMN, load_dataset, split_features_target
from src.evaluate import (
    compute_classification_metrics,
    evaluate_thresholds,
    plot_evaluation_curves,
    select_best_threshold,
)
from src.preprocessing import ALL_MODEL_FEATURES, build_preprocessor

ROOT_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

SCORING = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
}


def _summarize_cv(cv_res: Dict[str, np.ndarray]) -> Dict[str, float]:
    summary: Dict[str, float] = {}
    for metric in SCORING:
        vals = cv_res[f"test_{metric}"]
        summary[f"{metric}_mean"] = float(np.mean(vals))
        summary[f"{metric}_std"] = float(np.std(vals))
    return summary


def run_training_pipeline() -> Dict[str, Any]:
    """Run full Member 3 training, CV comparison, tuning, OOF threshold selection, and test evaluation."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load original CSV and separate features/target
    raw_df = load_dataset()
    X, y = split_features_target(raw_df)

    # 2. Stratified 80/20 train/test split (before any preprocessing)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    split_info = {
        "total_rows": int(len(raw_df)),
        "train_rows": int(len(X_train)),
        "train_pos": int(y_train.sum()),
        "train_neg": int((y_train == 0).sum()),
        "test_rows": int(len(X_test)),
        "test_pos": int(y_test.sum()),
        "test_neg": int((y_test == 0).sum()),
    }

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    # 3. Baseline: DummyClassifier
    dummy_pipe = Pipeline([
        ("preprocessor", build_preprocessor()),
        ("classifier", DummyClassifier(strategy="most_frequent")),
    ])
    dummy_cv = _summarize_cv(cross_validate(dummy_pipe, X_train, y_train, cv=cv, scoring=SCORING))

    # 4. Candidate models (class-weighted)
    candidates = {
        "DummyClassifier": dummy_pipe,
        "Logistic Regression": Pipeline([
            ("preprocessor", build_preprocessor()),
            ("classifier", LogisticRegression(class_weight="balanced", max_iter=2000, random_state=RANDOM_STATE)),
        ]),
        "Decision Tree": Pipeline([
            ("preprocessor", build_preprocessor()),
            ("classifier", DecisionTreeClassifier(class_weight="balanced", max_depth=5, min_samples_leaf=20, random_state=RANDOM_STATE)),
        ]),
        "Random Forest": Pipeline([
            ("preprocessor", build_preprocessor()),
            ("classifier", RandomForestClassifier(n_estimators=200, class_weight="balanced", max_depth=8, min_samples_leaf=10, random_state=RANDOM_STATE, n_jobs=-1)),
        ]),
        "SVM": Pipeline([
            ("preprocessor", build_preprocessor()),
            ("classifier", SVC(class_weight="balanced", probability=True, kernel="rbf", C=1.0, random_state=RANDOM_STATE)),
        ]),
        "HistGradientBoosting": Pipeline([
            ("preprocessor", build_preprocessor()),
            ("classifier", HistGradientBoostingClassifier(class_weight="balanced", max_iter=150, max_depth=4, learning_rate=0.05, random_state=RANDOM_STATE)),
        ]),
    }

    cv_comparison: List[Dict[str, Any]] = []
    for name, pipe in candidates.items():
        if name == "DummyClassifier":
            summary = dummy_cv
        else:
            summary = _summarize_cv(cross_validate(pipe, X_train, y_train, cv=cv, scoring=SCORING, n_jobs=-1))
        cv_comparison.append({"model": name, **summary})

    # 5. Imbalance strategy comparison on Logistic Regression (No handling vs Class-weight vs Fold-only SMOTE)
    imbalance_pipelines = {
        "No Imbalance Handling (LR)": Pipeline([
            ("preprocessor", build_preprocessor()),
            ("classifier", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)),
        ]),
        "Class-Weighted (LR, balanced)": candidates["Logistic Regression"],
        "Fold-Only SMOTE (LR + SMOTE)": ImbPipeline([
            ("preprocessor", build_preprocessor()),
            ("smote", SMOTE(random_state=RANDOM_STATE)),
            ("classifier", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)),
        ]),
    }
    imbalance_comparison: List[Dict[str, Any]] = []
    for strat_name, pipe in imbalance_pipelines.items():
        summary = _summarize_cv(cross_validate(pipe, X_train, y_train, cv=cv, scoring=SCORING, n_jobs=-1))
        imbalance_comparison.append({"strategy": strat_name, **summary})

    # 6. Hyperparameter tuning (GridSearchCV on training set only, optimizing PR-AUC)
    tuning_grids = {
        "Logistic Regression": (
            candidates["Logistic Regression"],
            {"classifier__C": [0.05, 0.1, 0.5, 1.0, 5.0]},
        ),
        "Random Forest": (
            candidates["Random Forest"],
            {"classifier__max_depth": [5, 8, 12], "classifier__min_samples_leaf": [5, 10, 20]},
        ),
        "SVM": (
            candidates["SVM"],
            {"classifier__C": [0.5, 1.0, 2.0], "classifier__gamma": ["scale", 0.05]},
        ),
        "HistGradientBoosting": (
            candidates["HistGradientBoosting"],
            {"classifier__max_depth": [3, 4, 5], "classifier__learning_rate": [0.03, 0.05, 0.1]},
        ),
    }

    tuned_results: List[Dict[str, Any]] = []
    best_model_name = ""
    best_pr_auc = -1.0
    best_estimator = None
    best_params: Dict[str, Any] = {}

    for name, (pipe, grid) in tuning_grids.items():
        gs = GridSearchCV(
            pipe,
            param_grid=grid,
            cv=cv,
            scoring=SCORING,
            refit="pr_auc",
            n_jobs=-1,
        )
        gs.fit(X_train, y_train)
        idx = gs.best_index_
        res_row = {
            "model": name,
            "best_params": gs.best_params_,
            "pr_auc_mean": float(gs.cv_results_["mean_test_pr_auc"][idx]),
            "pr_auc_std": float(gs.cv_results_["std_test_pr_auc"][idx]),
            "roc_auc_mean": float(gs.cv_results_["mean_test_roc_auc"][idx]),
            "recall_mean": float(gs.cv_results_["mean_test_recall"][idx]),
            "precision_mean": float(gs.cv_results_["mean_test_precision"][idx]),
            "f1_mean": float(gs.cv_results_["mean_test_f1"][idx]),
        }
        tuned_results.append(res_row)
        if res_row["pr_auc_mean"] > best_pr_auc:
            best_pr_auc = res_row["pr_auc_mean"]
            best_model_name = name
            best_estimator = gs.best_estimator_
            best_params = gs.best_params_

    # 7. Training-only out-of-fold threshold selection
    oof_probs = cross_val_predict(
        best_estimator, X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1
    )[:, 1]
    threshold_df = evaluate_thresholds(y_train, oof_probs)
    selected_threshold = select_best_threshold(threshold_df)

    # 8. Refit selected pipeline on all training data
    best_estimator.fit(X_train, y_train)

    # 9. Final one-time evaluation on untouched test set
    dummy_pipe.fit(X_train, y_train)
    dummy_test_probs = dummy_pipe.predict_proba(X_test)[:, 1]
    dummy_test_metrics = compute_classification_metrics(y_test, dummy_test_probs, threshold=0.5)

    test_probs = best_estimator.predict_proba(X_test)[:, 1]
    test_metrics_default = compute_classification_metrics(y_test, test_probs, threshold=0.5)
    test_metrics_selected = compute_classification_metrics(y_test, test_probs, threshold=selected_threshold)

    plot_evaluation_curves(
        y_test, test_probs, threshold=selected_threshold, model_name=best_model_name, save_dir=FIGURES_DIR
    )

    # 10. Save model and metadata
    model_path = MODELS_DIR / "best_model.joblib"
    joblib.dump(best_estimator, model_path)

    metadata = {
        "model_name": best_model_name,
        "best_params": best_params,
        "threshold": selected_threshold,
        "target_column": TARGET_COLUMN,
        "excluded_features": [ID_COLUMN],
        "feature_columns": ALL_MODEL_FEATURES,
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "cv_folds": CV_FOLDS,
        "positive_class": 1,
        "disclaimer": "Academic prediction model only; not a clinically validated diagnostic tool.",
    }
    metadata_path = MODELS_DIR / "model_metadata.json"
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    experiment_summary = {
        "split_info": split_info,
        "cv_comparison": cv_comparison,
        "imbalance_comparison": imbalance_comparison,
        "tuned_results": tuned_results,
        "selected_model": best_model_name,
        "selected_params": best_params,
        "selected_threshold": selected_threshold,
        "threshold_table": threshold_df.to_dict(orient="records"),
        "dummy_test_metrics": dummy_test_metrics,
        "test_metrics_default_0_5": test_metrics_default,
        "test_metrics_selected_threshold": test_metrics_selected,
    }
    with open(REPORTS_DIR / "experiment_results.json", "w", encoding="utf-8") as f:
        json.dump(experiment_summary, f, indent=2)

    return experiment_summary


if __name__ == "__main__":
    results = run_training_pipeline()
    print(f"Selected Model: {results['selected_model']} | Params: {results['selected_params']}")
    print(f"Selected Threshold (OOF F1-max): {results['selected_threshold']:.2f}")
    tm = results["test_metrics_selected_threshold"]
    print(
        f"Test Metrics -> Accuracy: {tm['accuracy']:.4f}, Precision: {tm['precision']:.4f}, "
        f"Recall: {tm['recall']:.4f}, F1: {tm['f1']:.4f}, ROC-AUC: {tm['roc_auc']:.4f}, PR-AUC: {tm['pr_auc']:.4f}"
    )
    print("Confusion Matrix:", tm["confusion_matrix"])
