#!/usr/bin/env python3
"""Evaluate monthly CERT r4.2 test-set stability using frozen validation cutoffs."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]

SCORES_FILE = ROOT / "reports/experiment_results/cert_r42_model_scores.csv"
THRESHOLDS_FILE = ROOT / "reports/experiment_results/cert_r42_model_alert_budget_comparison.csv"
OUTPUT_FILE = ROOT / "reports/experiment_results/cert_r42_monthly_temporal_stability.csv"

MODEL_COLUMNS = {
    "isolation_forest": "isolation_forest_score",
    "local_outlier_factor": "local_outlier_factor_score",
    "autoencoder": "autoencoder_score",
}


def calculate_month_metrics(labels, scores, threshold):
    labels = np.asarray(labels, dtype=np.int8)
    scores = np.asarray(scores, dtype=np.float64)

    if len(labels) == 0 or len(labels) != len(scores):
        raise ValueError("Labels and scores must have equal non-zero lengths.")

    if not np.isin(labels, [0, 1]).all():
        raise ValueError("Labels must be binary.")

    if not np.isfinite(scores).all() or not np.isfinite(threshold):
        raise ValueError("Scores and threshold must be finite.")

    predictions = scores >= threshold

    positives = int(labels.sum())
    alerts = int(predictions.sum())
    true_positive = int(np.sum(predictions & (labels == 1)))

    precision = true_positive / alerts if alerts else np.nan
    recall = true_positive / positives if positives else np.nan

    if positives and not np.isnan(precision):
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0.0
        )
    else:
        f1 = np.nan

    # Ranking metrics are undefined when a month has only one label class.
    if len(np.unique(labels)) == 2:
        roc_auc = float(roc_auc_score(labels, scores))
        average_precision = float(
            average_precision_score(labels, scores)
        )
    else:
        roc_auc = np.nan
        average_precision = np.nan

    return {
        "rows": len(labels),
        "positive_labels": positives,
        "label_prevalence": positives / len(labels),
        "validation_threshold": float(threshold),
        "alerts": alerts,
        "alert_rate": alerts / len(labels),
        "alerts_per_1000_rows": alerts / len(labels) * 1000,
        "known_positive_alerts": true_positive,
        "alerts_without_positive_label": alerts - true_positive,
        "positive_labels_not_alerted": positives - true_positive,
        "known_label_precision": precision,
        "known_label_recall": recall,
        "known_label_f1": f1,
        "roc_auc": roc_auc,
        "average_precision": average_precision,
        "score_mean": float(np.mean(scores)),
        "score_median": float(np.median(scores)),
        "score_p95": float(np.quantile(scores, 0.95)),
        "score_p99": float(np.quantile(scores, 0.99)),
    }


def main():
    for path in (SCORES_FILE, THRESHOLDS_FILE):
        if not path.is_file():
            raise FileNotFoundError(path)

    scores_df = pd.read_csv(SCORES_FILE)
    thresholds_df = pd.read_csv(THRESHOLDS_FILE)

    required_scores = {
        "split", "user_id", "date", "ground_truth", *MODEL_COLUMNS.values()
    }
    required_thresholds = {
        "model", "budget", "protocol", "split", "validation_cutoff"
    }

    if not required_scores.issubset(scores_df.columns):
        raise ValueError("Score CSV is missing required columns.")

    if not required_thresholds.issubset(thresholds_df.columns):
        raise ValueError("Alert-budget CSV is missing required columns.")

    test = scores_df[scores_df["split"] == "test"].copy()

    if test.empty:
        raise ValueError("No test observations found.")

    test["month"] = pd.to_datetime(
        test["date"], errors="raise"
    ).dt.to_period("M").astype(str)

    if not test["ground_truth"].isin([0, 1]).all():
        raise ValueError("Test labels must be binary.")

    cutoffs = thresholds_df[
        (thresholds_df["protocol"] == "validation_cutoff_transfer")
        & (thresholds_df["split"] == "validation")
    ].copy()

    if cutoffs.duplicated(["model", "budget"]).any():
        raise ValueError("Duplicate validation cutoffs found.")

    budgets = sorted(cutoffs["budget"].unique())
    rows = []

    print("===== MONTHLY TEMPORAL STABILITY =====")
    print("Test rows:", len(test))
    print("Models:", list(MODEL_COLUMNS))
    print("Alert budgets:", budgets)

    for month, month_df in test.groupby("month", sort=True):
        print(
            f"\nMonth: {month} | rows: {len(month_df):,} "
            f"| positive labels: {int(month_df['ground_truth'].sum()):,}"
        )

        for model, score_column in MODEL_COLUMNS.items():
            for budget in budgets:
                selected = cutoffs[
                    (cutoffs["model"] == model)
                    & (cutoffs["budget"] == budget)
                ]

                if len(selected) != 1:
                    raise ValueError(
                        f"Expected one cutoff for {model}, budget {budget}."
                    )

                threshold = float(selected.iloc[0]["validation_cutoff"])

                metrics = calculate_month_metrics(
                    month_df["ground_truth"].to_numpy(),
                    month_df[score_column].to_numpy(),
                    threshold,
                )

                rows.append({
                    "month": month,
                    "model": model,
                    "budget": int(budget),
                    **metrics,
                })

    results = pd.DataFrame(rows)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUTPUT_FILE, index=False)

    print("\n===== MONTHLY RESULTS =====")
    columns = [
        "month", "model", "budget", "rows",
        "positive_labels", "alerts", "known_positive_alerts",
        "known_label_precision", "known_label_recall",
        "roc_auc", "average_precision",
        "score_median", "score_p99",
    ]

    print(
        results[columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.5f}",
        )
    )

    print("\nSaved:", OUTPUT_FILE)
    print("Total result rows:", len(results))

    print(
        "\nNote: Alerts without positive labels are not necessarily "
        "confirmed benign activity or proven false positives."
    )

    print(
        "Months without positive labels have undefined recall, F1, "
        "ROC-AUC and Average Precision."
    )


if __name__ == "__main__":
    main()
