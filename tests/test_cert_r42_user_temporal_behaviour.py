import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_series_equal

from scripts.analyze_cert_r42_user_temporal_behaviour import (
    build_summary,
    calculate_personal_deviation,
)


FEATURES = ("event_count",)


def make_frame(users, dates, values, labels=None):
    frame = pd.DataFrame({
        "user_id": users,
        "date": dates,
        "event_count": values,
    })

    if labels is not None:
        frame["ground_truth"] = labels

    return frame


def get_score(result, user_id, date, window=2):
    column = f"personal_mean_deviation_{window}"
    date = pd.Timestamp(date)

    selected = result[
        (result["user_id"] == user_id) &
        (result["date"] == date)
    ]

    assert len(selected) == 1
    return selected.iloc[0][column]


def test_baseline_requires_complete_prior_history():
    frame = make_frame(
        ["A", "A", "A"],
        ["2011-01-01", "2011-01-02", "2011-01-03"],
        [1, 1, 9],
    )

    result = calculate_personal_deviation(
        frame,
        windows=(2,),
        features=FEATURES,
    )

    column = "personal_mean_deviation_2"

    assert result[column].iloc[:2].isna().all()
    assert np.isfinite(result[column].iloc[2])
    assert result[column].iloc[2] > 0

    assert result["history_rows_2"].tolist() == [0, 1, 2]


def test_future_observations_do_not_change_previous_scores():
    frame = make_frame(
        ["A"] * 4,
        [
            "2011-01-01",
            "2011-01-02",
            "2011-01-03",
            "2011-01-04",
        ],
        [1, 2, 8, 9],
    )

    modified = frame.copy()
    modified.loc[3, "event_count"] = 1000000

    original_result = calculate_personal_deviation(
        frame, windows=(2,), features=FEATURES
    )

    modified_result = calculate_personal_deviation(
        modified, windows=(2,), features=FEATURES
    )

    original_score = get_score(
        original_result, "A", "2011-01-03"
    )

    modified_score = get_score(
        modified_result, "A", "2011-01-03"
    )

    assert original_score == pytest.approx(modified_score)


def test_users_have_independent_historical_baselines():
    frame = make_frame(
        ["A", "A", "A", "B", "B", "B"],
        [
            "2011-01-01",
            "2011-01-02",
            "2011-01-03",
            "2011-01-01",
            "2011-01-02",
            "2011-01-03",
        ],
        [1, 1, 9, 100, 100, 100],
    )

    result = calculate_personal_deviation(
        frame, windows=(2,), features=FEATURES
    )

    score_a = get_score(result, "A", "2011-01-03")
    score_b = get_score(result, "B", "2011-01-03")

    assert score_a > 0
    assert score_b == pytest.approx(0.0)


def test_ground_truth_does_not_affect_personal_scores():
    frame = make_frame(
        ["A"] * 4,
        [
            "2011-01-01",
            "2011-01-02",
            "2011-01-03",
            "2011-01-04",
        ],
        [1, 2, 8, 9],
        [0, 1, 0, 1],
    )

    changed_labels = frame.copy()
    changed_labels["ground_truth"] = [1, 0, 1, 0]

    first = calculate_personal_deviation(
        frame, windows=(2,), features=FEATURES
    )

    second = calculate_personal_deviation(
        changed_labels, windows=(2,), features=FEATURES
    )

    column = "personal_mean_deviation_2"

    assert_series_equal(first[column], second[column])


def test_zero_mad_history_produces_finite_scores():
    frame = make_frame(
        ["A", "A", "A"],
        ["2011-01-01", "2011-01-02", "2011-01-03"],
        [0, 0, 10],
    )

    result = calculate_personal_deviation(
        frame, windows=(2,), features=FEATURES
    )

    score = result["personal_mean_deviation_2"].iloc[2]

    assert np.isfinite(score)
    assert score > 0


def test_missing_calendar_dates_are_not_filled_with_zero():
    frame = make_frame(
        ["A", "A", "A"],
        ["2011-01-01", "2011-01-15", "2011-03-01"],
        [1, 1, 5],
    )

    result = calculate_personal_deviation(
        frame, windows=(2,), features=FEATURES
    )

    assert result["history_rows_2"].tolist() == [0, 1, 2]
    assert np.isfinite(
        result["personal_mean_deviation_2"].iloc[2]
    )


def test_duplicate_user_date_records_are_rejected():
    frame = make_frame(
        ["A", "A"],
        ["2011-01-01", "2011-01-01"],
        [1, 2],
    )

    with pytest.raises(ValueError, match="Duplicate"):
        calculate_personal_deviation(
            frame, windows=(1,), features=FEATURES
        )


def test_negative_feature_values_are_rejected():
    frame = make_frame(
        ["A", "A"],
        ["2011-01-01", "2011-01-02"],
        [1, -1],
    )

    with pytest.raises(ValueError, match="Negative"):
        calculate_personal_deviation(
            frame, windows=(1,), features=FEATURES
        )


def test_invalid_history_window_is_rejected():
    frame = make_frame(
        ["A", "A"],
        ["2011-01-01", "2011-01-02"],
        [1, 2],
    )

    with pytest.raises(ValueError):
        calculate_personal_deviation(
            frame, windows=(0,), features=FEATURES
        )


def test_top_k_summary_uses_deterministic_tie_breaking():
    scores = pd.DataFrame({
        "user_id": ["B", "A", "C", "D"],
        "date": pd.to_datetime([
            "2011-01-01",
            "2011-01-01",
            "2011-01-01",
            "2011-01-01",
        ]),
        "ground_truth": [0, 1, 1, 0],
        "personal_mean_deviation_2": [0.9, 0.9, 0.2, 0.1],
    })

    result = build_summary(
        scores,
        windows=(2,),
        budgets=(2,),
    )

    row = result.iloc[0]

    assert row["actual_alerts"] == 2
    assert row["known_positive_alerts"] == 1
    assert row["known_label_precision"] == pytest.approx(0.5)
    assert row["known_label_recall"] == pytest.approx(0.5)
    assert row["known_label_f1"] == pytest.approx(0.5)
