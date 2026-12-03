#!/usr/bin/env python3
"""Analyse CERT r4.2 user-day deviations from each user's past behaviour.

This is a statistical historical-baseline experiment, not an ML training job.
Every baseline uses only earlier observed user-days for the same user.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = ROOT / "data/processed/cert_r42_5source_user_day.csv"

SUMMARY_FILE = (
    ROOT / "reports/experiment_results/"
    "cert_r42_user_temporal_behaviour.csv"
)

SCORES_FILE = (
    ROOT / "reports/experiment_results/"
    "cert_r42_user_temporal_behaviour_scores.csv"
)

# Keep the feature definition aligned with the existing CERT r4.2
# Isolation Forest and unsupervised model comparison experiments.
FEATURES = (
    "event_count",
    "logon_event_count",
    "login_count",
    "logout_count",
    "device_event_count",
    "device_connect_count",
    "device_disconnect_count",
    "file_event_count",
    "email_count",
    "email_bytes",
    "email_attachment_count",
    "http_event_count",
    "night_activity_count",
    "off_hours_activity_count",
    "weekend_activity_count",
    "active_span_seconds",
    "events_per_hour",
)

WINDOWS = (7, 14, 30)
BUDGETS = (100, 250, 500, 1000)


def median_absolute_deviation(values: np.ndarray) -> float:
    """Calculate MAD around the sample median."""
    values = np.asarray(values, dtype=np.float64)
    center = float(np.median(values))
    return float(np.median(np.abs(values - center)))


def calculate_personal_deviation(
    frame: pd.DataFrame,
    windows: tuple[int, ...] = WINDOWS,
    features: tuple[str, ...] = FEATURES,
) -> pd.DataFrame:
    """Calculate past-only per-user rolling median/MAD deviation scores.

    Missing dates are not generated or interpreted as zero-activity days.
    A window means previous observed user-day records.
    Ground-truth labels are not used by this function.
    """
    if not windows or any(w < 1 for w in windows):
        raise ValueError("All historical windows must be positive integers.")

    if len(set(windows)) != len(windows):
        raise ValueError("Historical windows must be unique.")

    required = {"user_id", "date", *features}
    missing = required - set(frame.columns)

    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    data = frame.copy()

    if data.empty:
        raise ValueError("Input dataset is empty.")

    if data[["user_id", "date"]].isna().any().any():
        raise ValueError("User IDs and dates must not be missing.")

    data["date"] = pd.to_datetime(data["date"], errors="raise")

    if data.duplicated(["user_id", "date"]).any():
        raise ValueError("Duplicate user-date records are not allowed.")

    data = data.sort_values(
        ["user_id", "date"],
        kind="mergesort",
    ).reset_index(drop=True)

    for feature in features:
        data[feature] = pd.to_numeric(
            data[feature],
            errors="raise",
        )

        values = data[feature].to_numpy(dtype=np.float64)

        if not np.isfinite(values).all():
            raise ValueError(f"Invalid numerical values in {feature}.")

        if (values < 0).any():
            raise ValueError(f"Negative values are not allowed in {feature}.")

    result = data[["user_id", "date"]].copy()

    if "ground_truth" in data.columns:
        result["ground_truth"] = data["ground_truth"].to_numpy()

    user_groups = data["user_id"]

    for window in windows:
        feature_scores = []

        print(
            f"Calculating personal baseline: "
            f"previous {window} observed user-days",
            flush=True,
        )

        for feature in features:
            current = np.log1p(
                data[feature].to_numpy(dtype=np.float64)
            )

            current_series = pd.Series(
                current,
                index=data.index,
            )

            groups = current_series.groupby(
                user_groups,
                sort=False,
            )

            # The shift is essential: the current observation is excluded.
            past_median = groups.transform(
                lambda series: (
                    series.rolling(
                        window,
                        min_periods=window,
                    )
                    .median()
                    .shift(1)
                )
            ).to_numpy(dtype=np.float64)

            past_mad = groups.transform(
                lambda series: (
                    series.rolling(
                        window,
                        min_periods=window,
                    )
                    .apply(
                        median_absolute_deviation,
                        raw=True,
                    )
                    .shift(1)
                )
            ).to_numpy(dtype=np.float64)

            # Robust normal-consistent scale with a 1.0 floor
            # in log1p feature units. Handles zero-MAD histories.
            scale = np.maximum(
                1.4826 * past_mad,
                1.0,
            )

            deviation = np.abs(current - past_median) / scale
            feature_scores.append(deviation)

        score_matrix = np.column_stack(feature_scores)

        valid = np.isfinite(score_matrix).all(axis=1)

        mean_score = np.full(len(data), np.nan)
        p90_score = np.full(len(data), np.nan)
        max_score = np.full(len(data), np.nan)

        mean_score[valid] = np.mean(
            score_matrix[valid],
            axis=1,
        )

        p90_score[valid] = np.quantile(
            score_matrix[valid],
            0.90,
            axis=1,
        )

        max_score[valid] = np.max(
            score_matrix[valid],
            axis=1,
        )

        result[f"history_rows_{window}"] = (
            data.groupby("user_id", sort=False)
            .cumcount()
            .clip(upper=window)
            .to_numpy()
        )

        result[f"personal_mean_deviation_{window}"] = mean_score
        result[f"personal_p90_deviation_{window}"] = p90_score
        result[f"personal_max_deviation_{window}"] = max_score

    return result


def build_summary(
    scores: pd.DataFrame,
    windows: tuple[int, ...] = WINDOWS,
    budgets: tuple[int, ...] = BUDGETS,
) -> pd.DataFrame:
    """Evaluate personal-deviation ranking against existing labels."""
    if "ground_truth" not in scores:
        raise ValueError("Ground-truth labels are required for evaluation.")

    labels_all = scores["ground_truth"].to_numpy(dtype=np.int8)

    if not np.isin(labels_all, [0, 1]).all():
        raise ValueError("Ground-truth labels must be binary.")

    rows = []

    for window in windows:
        score_column = f"personal_mean_deviation_{window}"

        eligible = scores.dropna(
            subset=[score_column]
        ).copy()

        labels = eligible["ground_truth"].to_numpy(dtype=np.int8)
        values = eligible[score_column].to_numpy(dtype=np.float64)

        positives = int(labels.sum())
        users = int(eligible["user_id"].nunique())

        auc = (
            float(roc_auc_score(labels, values))
            if np.unique(labels).size == 2
            else np.nan
        )

        average_precision = (
            float(average_precision_score(labels, values))
            if np.unique(labels).size == 2
            else np.nan
        )

        base = {
            "history_window_observed_days": window,
            "scoreable_rows": len(eligible),
            "scoreable_users": users,
            "positive_labels": positives,
            "unlabelled_rows": len(eligible) - positives,
            "positive_label_prevalence": (
                positives / len(eligible) if len(eligible) else np.nan
            ),
            "roc_auc": auc,
            "average_precision": average_precision,
            "mean_deviation_score": float(np.mean(values)),
            "median_deviation_score": float(np.median(values)),
            "p95_deviation_score": float(np.quantile(values, 0.95)),
            "p99_deviation_score": float(np.quantile(values, 0.99)),
            "mean_score_positive_labels": (
                float(values[labels == 1].mean())
                if positives else np.nan
            ),
            "mean_score_unlabelled_rows": (
                float(values[labels == 0].mean())
                if np.any(labels == 0) else np.nan
            ),
        }

        for budget in budgets:
            if budget < 1:
                raise ValueError("Alert budgets must be positive.")

            if len(eligible) < budget:
                top = eligible.iloc[0:0]
            else:
                # Deterministic tie-breaking without using labels.
                top = eligible.sort_values(
                    [score_column, "user_id", "date"],
                    ascending=[False, True, True],
                    kind="mergesort",
                ).head(budget)

            tp = int(top["ground_truth"].sum())
            alerts = len(top)
            fp_unlabelled = alerts - tp

            precision = tp / alerts if alerts else np.nan
            recall = tp / positives if positives else np.nan

            f1 = (
                2 * precision * recall / (precision + recall)
                if (
                    np.isfinite(precision)
                    and np.isfinite(recall)
                    and precision + recall > 0
                )
                else (
                    0.0
                    if positives > 0 and alerts > 0
                    else np.nan
                )
            )

            rows.append({
                **base,
                "alert_budget": budget,
                "actual_alerts": alerts,
                "known_positive_alerts": tp,
                "alerts_without_positive_label": fp_unlabelled,
                "known_label_precision": precision,
                "known_label_recall": recall,
                "known_label_f1": f1,
            })

    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("--data", type=Path, default=DATA_FILE)
    parser.add_argument("--summary-output", type=Path, default=SUMMARY_FILE)
    parser.add_argument("--scores-output", type=Path, default=SCORES_FILE)

    args = parser.parse_args()

    if not args.data.is_file():
        raise FileNotFoundError(args.data)

    print("Loading existing CERT r4.2 project data.")

    frame = pd.read_csv(args.data)

    print("Input rows:", len(frame))
    print("Unique users:", frame["user_id"].nunique())

    print("\n===== PERSONAL TEMPORAL BASELINES =====")

    scores = calculate_personal_deviation(frame)

    print("\n===== EVALUATING PERSONAL DEVIATIONS =====")

    summary = build_summary(scores)

    args.scores_output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    args.summary_output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    scores.to_csv(args.scores_output, index=False)
    summary.to_csv(args.summary_output, index=False)

    print("\n===== SUMMARY RESULTS =====")

    columns = [
        "history_window_observed_days",
        "scoreable_rows",
        "scoreable_users",
        "positive_labels",
        "roc_auc",
        "average_precision",
        "alert_budget",
        "known_positive_alerts",
        "known_label_precision",
        "known_label_recall",
    ]

    print(
        summary[columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.6f}",
        )
    )

    print("\nSaved summary:", args.summary_output)
    print("Saved row-level scores:", args.scores_output)

    print(
        "\nNo ML model was trained. "
        "All personal baselines use earlier observed user-days only."
    )

    print(
        "Unlabelled rows are not assumed to be confirmed benign activity."
    )


if __name__ == "__main__":
    main()
