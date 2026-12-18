"""Tests for Member 4 evaluation helpers (synthetic data, no model retraining)."""

import numpy as np
import pytest

from src.data_loader import load_dataset
from src.run_evaluation import (
    bootstrap_metric_cis,
    compute_metrics,
    confusion_counts,
    evaluate_subgroup_mask,
    predict_at_threshold,
    recreate_test_split,
    safe_average_precision,
    safe_roc_auc,
)


def test_predict_at_threshold_uses_greater_equal():
    probs = np.array([0.0, 0.49, 0.50, 0.65, 0.66, 1.0])
    preds = predict_at_threshold(probs, 0.50)
    assert preds.tolist() == [0, 0, 1, 1, 1, 1]
    preds65 = predict_at_threshold(probs, 0.65)
    assert preds65.tolist() == [0, 0, 0, 1, 1, 1]


def test_confusion_counts_and_metrics_on_known_data():
    # TN=2, FP=1, FN=1, TP=2
    y_true = np.array([0, 0, 0, 1, 1, 1])
    y_prob = np.array([0.1, 0.2, 0.8, 0.3, 0.7, 0.9])
    y_pred = predict_at_threshold(y_prob, 0.5)

    counts = confusion_counts(y_true, y_pred)
    assert counts == {"tn": 2, "fp": 1, "fn": 1, "tp": 2}

    m = compute_metrics(y_true, y_prob, threshold=0.5)
    assert m["threshold"] == 0.5
    assert m["accuracy"] == pytest.approx(4 / 6)
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["recall"] == pytest.approx(2 / 3)
    assert m["f1"] == pytest.approx(2 / 3)
    assert m["tn"] == 2 and m["fp"] == 1 and m["fn"] == 1 and m["tp"] == 2


def test_metrics_change_with_threshold():
    y_true = np.array([0, 0, 1, 1])
    y_prob = np.array([0.2, 0.7, 0.4, 0.9])
    m_low = compute_metrics(y_true, y_prob, threshold=0.3)
    m_high = compute_metrics(y_true, y_prob, threshold=0.7)
    # At 0.3: preds [0,1,1,1] -> TP=2, FP=1, FN=0, TN=1
    assert m_low["fp"] == 1 and m_low["fn"] == 0
    # At 0.7: preds [0,1,0,1] -> TP=1, FP=1, FN=1, TN=1
    assert m_high["fp"] == 1 and m_high["fn"] == 1
    assert m_low["recall"] >= m_high["recall"]


def test_roc_auc_and_average_precision_from_probabilities():
    from sklearn.metrics import average_precision_score, roc_auc_score

    y_true = np.array([0, 0, 1, 1, 0, 1])
    y_prob = np.array([0.05, 0.3, 0.6, 0.8, 0.2, 0.9])
    assert safe_roc_auc(y_true, y_prob) == pytest.approx(roc_auc_score(y_true, y_prob))
    assert safe_average_precision(y_true, y_prob) == pytest.approx(
        average_precision_score(y_true, y_prob)
    )
    # Metrics do not depend on hard threshold choices.
    m50 = compute_metrics(y_true, y_prob, threshold=0.5)
    m95 = compute_metrics(y_true, y_prob, threshold=0.95)
    assert m50["roc_auc"] == pytest.approx(m95["roc_auc"])
    assert m50["pr_auc"] == pytest.approx(m95["pr_auc"])


def test_single_class_returns_nan_auc():
    y_true = np.zeros(5, dtype=int)
    y_prob = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    assert np.isnan(safe_roc_auc(y_true, y_prob))
    assert np.isnan(safe_average_precision(y_true, y_prob))


def test_bootstrap_handles_invalid_samples():
    # Tiny set where some resamples have no positives or no predicted positives.
    y_true = np.array([0, 0, 0, 0, 1])
    y_prob = np.array([0.05, 0.1, 0.2, 0.3, 0.9])
    res = bootstrap_metric_cis(y_true, y_prob, threshold=0.65, n_boot=200, random_state=7)
    assert res["precision"]["n_boot"] == 200
    for metric in ["precision", "recall", "f1", "roc_auc", "pr_auc"]:
        assert 0 < res[metric]["n_valid"] <= 200
        assert 0.0 <= res[metric]["ci_low"] <= res[metric]["ci_high"] <= 1.0
    # Resamples with all-negative labels are invalid for AUC-based metrics.
    assert res["roc_auc"]["n_valid"] < 200


def test_bootstrap_all_negative_returns_no_valid_values():
    y_true = np.zeros(10, dtype=int)
    y_prob = np.linspace(0.01, 0.5, 10)
    res = bootstrap_metric_cis(y_true, y_prob, threshold=0.65, n_boot=50, random_state=1)
    for metric in ["precision", "recall", "f1", "roc_auc", "pr_auc"]:
        assert res[metric]["n_valid"] == 0
        assert np.isnan(res[metric]["ci_low"])
        assert np.isnan(res[metric]["ci_high"])


def test_subgroup_mask_metrics():
    y_true = np.array([0, 0, 1, 1, 0, 1])
    y_pred = np.array([0, 1, 0, 1, 1, 1])
    mask = np.array([True, True, True, True, False, False])
    stats = evaluate_subgroup_mask(y_true, y_pred, mask)
    # Masked rows: y_true [0,0,1,1], y_pred [0,1,0,1] -> TP=1, FP=1, FN=1
    assert stats["n_samples"] == 4
    assert stats["n_positive"] == 2
    assert stats["precision"] == pytest.approx(0.5)
    assert stats["recall"] == pytest.approx(0.5)
    assert stats["f1"] == pytest.approx(0.5)


def test_recreated_test_split_size_and_positives():
    # Uses the existing dataset file (read-only); does not load the model.
    raw_df = load_dataset()
    _, X_train, X_test, y_train, y_test, ids_test = recreate_test_split()
    assert len(X_test) == 1022
    assert int(y_test.sum()) == 50
    assert len(X_train) == len(raw_df) - len(X_test)
    assert len(ids_test) == len(X_test)
    assert ids_test.index.equals(X_test.index)
    assert "id" not in X_test.columns
    assert "stroke" not in X_test.columns
