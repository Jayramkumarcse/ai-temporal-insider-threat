import numpy as np
import pytest

from scripts.analyze_cert_r42_monthly_stability import (
    calculate_month_metrics,
)


def test_month_metrics_perfect_detection():
    result = calculate_month_metrics(
        np.array([0, 1, 0, 1]),
        np.array([0.1, 0.9, 0.2, 0.8]),
        0.5,
    )

    assert result["alerts"] == 2
    assert result["known_positive_alerts"] == 2
    assert result["known_label_precision"] == 1.0
    assert result["known_label_recall"] == 1.0
    assert result["known_label_f1"] == 1.0
    assert result["roc_auc"] == 1.0


def test_month_without_positive_labels_has_undefined_metrics():
    result = calculate_month_metrics(
        np.array([0, 0, 0, 0]),
        np.array([0.1, 0.8, 0.2, 0.9]),
        0.5,
    )

    assert result["positive_labels"] == 0
    assert result["alerts"] == 2
    assert result["known_label_recall"] != result["known_label_recall"]
    assert result["known_label_f1"] != result["known_label_f1"]
    assert result["roc_auc"] != result["roc_auc"]
    assert result["average_precision"] != result["average_precision"]


def test_month_with_no_alerts():
    result = calculate_month_metrics(
        np.array([0, 1, 0, 1]),
        np.array([0.1, 0.2, 0.3, 0.4]),
        0.9,
    )

    assert result["alerts"] == 0
    assert result["known_positive_alerts"] == 0
    assert result["known_label_recall"] == 0.0
    assert np.isnan(result["known_label_precision"])


def test_invalid_labels_rejected():
    with pytest.raises(ValueError):
        calculate_month_metrics(
            np.array([0, 2]),
            np.array([0.1, 0.9]),
            0.5,
        )


def test_invalid_scores_rejected():
    with pytest.raises(ValueError):
        calculate_month_metrics(
            np.array([0, 1]),
            np.array([0.1, np.nan]),
            0.5,
        )
