import numpy as np
import pytest

from scripts.evaluate_cert_r42_model_alert_budgets import (
    build_budget_rows,
    evaluate_predictions,
    select_exact_top_k,
)


def test_top_k_selects_exact_budget_and_deterministic_ties():
    scores = np.array([0.9, 0.8, 0.8, 0.8, 0.1])
    users = np.array(["u9", "u3", "u1", "u2", "u0"])
    dates = np.array(["2020-01-01"] * 5)
    selected, cutoff, info = select_exact_top_k(scores, users, dates, 3)

    assert selected.sum() == 3
    assert cutoff == 0.8
    # Among tied u1/u2/u3, lexicographically earliest user IDs win.
    assert selected.tolist() == [True, False, True, True, False]
    assert info["inclusive_alerts_at_cutoff"] == 4
    assert info["tie_excess_over_budget"] == 1


def test_top_k_uses_date_then_original_order_for_ties():
    selected, _, _ = select_exact_top_k(
        np.array([1.0, 1.0, 1.0]),
        np.array(["u1", "u1", "u1"]),
        np.array(["2020-02-02", "2020-01-01", "2020-01-01"]),
        1,
        row_order=np.array([0, 2, 1]),
    )
    assert selected.tolist() == [False, False, True]


@pytest.mark.parametrize("budget", [0, -1, 4])
def test_invalid_budget_rejected(budget):
    with pytest.raises(ValueError):
        select_exact_top_k(np.array([0.1, 0.2, 0.3]), np.array(["a", "b", "c"]),
                           np.array(["d", "d", "d"]), budget)


def test_non_finite_scores_rejected():
    with pytest.raises(ValueError):
        select_exact_top_k(np.array([0.1, np.nan]), np.array(["a", "b"]),
                           np.array(["d", "d"]), 1)


def test_metrics_use_selected_predictions():
    result = evaluate_predictions(
        np.array([0, 1, 0, 1]),
        np.array([0.1, 0.9, 0.8, 0.7]),
        np.array([0, 1, 0, 1]),
    )
    assert result["tp"] == 2
    assert result["fp"] == 0
    assert result["fn"] == 0
    assert result["alerts"] == 2
    assert result["f1"] == 1.0


def test_validation_threshold_transfer_can_report_alert_drift():
    validation = __import__("pandas").DataFrame({
        "user_id": ["u1", "u2", "u3", "u4"],
        "date": ["d1", "d1", "d1", "d1"],
        "ground_truth": [0, 1, 0, 1],
        "row_order": [0, 1, 2, 3],
    })
    test = __import__("pandas").DataFrame({
        "user_id": ["u5", "u6", "u7", "u8"],
        "date": ["d2", "d2", "d2", "d2"],
        "ground_truth": [0, 1, 0, 1],
        "row_order": [4, 5, 6, 7],
    })
    rows = build_budget_rows(
        "toy", 2, validation, test,
        np.array([0.9, 0.8, 0.7, 0.1]),
        np.array([0.95, 0.85, 0.82, 0.2]),
    )
    transferred_test = next(r for r in rows
                            if r["protocol"] == "validation_cutoff_transfer" and r["split"] == "test")
    assert transferred_test["applied_threshold"] == 0.8
    assert transferred_test["actual_alerts"] == 3
    assert transferred_test["alert_excess_over_budget"] == 1
