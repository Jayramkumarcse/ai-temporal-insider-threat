#!/usr/bin/env python3
"""Compare CERT r4.2 models under common, score-ranked alert budgets.

Protocols:
- exact_top_k: select exactly K observations independently in each split,
  ranking by score descending, then user_id/date/original row ascending.
- validation_cutoff_transfer: freeze the Kth validation score and apply the
  same inclusive score >= threshold rule to validation and test.

Labels are used only after predictions are fixed, for metric calculations.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.compare_cert_r42_models import (  # noqa: E402
    FEATURES,
    autoencoder_scores,
    lof_scores_in_batches,
    make_autoencoder,
)

DEFAULT_BUDGETS = (100, 250, 500, 1000)
SCORE_COLUMNS = {
    "isolation_forest": "isolation_forest_score",
    "local_outlier_factor": "local_outlier_factor_score",
    "autoencoder": "autoencoder_score",
}


def select_exact_top_k(
    scores: np.ndarray,
    user_ids: np.ndarray,
    dates: np.ndarray,
    budget: int,
    row_order: np.ndarray | None = None,
) -> tuple[np.ndarray, float, dict[str, int]]:
    """Select exactly K rows with deterministic, label-free tie-breaking."""
    values = np.asarray(scores, dtype=np.float64)
    users = np.asarray(user_ids, dtype=str)
    calendar_dates = np.asarray(dates, dtype=str)
    if values.ndim != 1 or len(values) == 0:
        raise ValueError("scores must be a non-empty one-dimensional array")
    if not np.isfinite(values).all():
        raise ValueError("scores must contain only finite values")
    if len(users) != len(values) or len(calendar_dates) != len(values):
        raise ValueError("scores, user_ids, and dates must have equal lengths")
    if not isinstance(budget, (int, np.integer)) or isinstance(budget, bool):
        raise TypeError("budget must be an integer")
    if budget < 1 or budget > len(values):
        raise ValueError(f"budget must be between 1 and {len(values)}")
    order = np.arange(len(values)) if row_order is None else np.asarray(row_order)
    if order.ndim != 1 or len(order) != len(values):
        raise ValueError("row_order must have the same length as scores")

    # lexsort uses its last key as the primary key.
    ranked = np.lexsort((order, calendar_dates, users, -values))
    selected = np.zeros(len(values), dtype=bool)
    selected[ranked[:budget]] = True
    cutoff = float(values[ranked[budget - 1]])
    above = int(np.count_nonzero(values > cutoff))
    tied = int(np.count_nonzero(values == cutoff))
    diagnostics = {
        "scores_above_cutoff": above,
        "scores_equal_cutoff": tied,
        "inclusive_alerts_at_cutoff": above + tied,
        "tie_excess_over_budget": max(0, above + tied - budget),
    }
    return selected, cutoff, diagnostics


def evaluate_predictions(
    labels: np.ndarray, scores: np.ndarray, predictions: np.ndarray
) -> dict[str, float | int]:
    """Calculate metrics after an alert-selection protocol has fixed predictions."""
    y = np.asarray(labels, dtype=np.int8)
    values = np.asarray(scores, dtype=np.float64)
    predicted = np.asarray(predictions, dtype=np.int8)
    if y.ndim != 1 or values.ndim != 1 or predicted.ndim != 1:
        raise ValueError("labels, scores, and predictions must be one-dimensional")
    if len(y) == 0 or not (len(y) == len(values) == len(predicted)):
        raise ValueError("labels, scores, and predictions must have equal non-zero lengths")
    if not np.isin(y, [0, 1]).all() or not np.isin(predicted, [0, 1]).all():
        raise ValueError("labels and predictions must be binary")
    if np.unique(y).size != 2:
        raise ValueError("ROC-AUC and Average Precision require both label classes")
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    return {
        "roc_auc": float(roc_auc_score(y, values)),
        "average_precision": float(average_precision_score(y, values)),
        "precision": float(precision_score(y, predicted, zero_division=0)),
        "recall": float(recall_score(y, predicted, zero_division=0)),
        "f1": float(f1_score(y, predicted, zero_division=0)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "alerts": int(predicted.sum()),
        "alert_rate": float(predicted.mean()),
        "rows": int(len(y)),
        "positives": int(y.sum()),
    }


def build_budget_rows(
    model_name: str,
    budget: int,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    validation_scores: np.ndarray,
    test_scores: np.ndarray,
) -> list[dict[str, Any]]:
    """Create exact-top-K and frozen-validation-cutoff rows for one model."""
    val_top, val_cutoff, val_diag = select_exact_top_k(
        validation_scores,
        validation["user_id"].astype(str).to_numpy(),
        validation["date"].astype(str).to_numpy(),
        budget,
        validation["row_order"].to_numpy(),
    )
    test_top, test_cutoff, test_diag = select_exact_top_k(
        test_scores,
        test["user_id"].astype(str).to_numpy(),
        test["date"].astype(str).to_numpy(),
        budget,
        test["row_order"].to_numpy(),
    )
    common = {
        "model": model_name,
        "budget": budget,
        "validation_cutoff": val_cutoff,
        "validation_scores_above_cutoff": val_diag["scores_above_cutoff"],
        "validation_scores_equal_cutoff": val_diag["scores_equal_cutoff"],
        "validation_inclusive_alerts_at_cutoff": val_diag["inclusive_alerts_at_cutoff"],
        "validation_tie_excess_over_budget": val_diag["tie_excess_over_budget"],
    }
    rows: list[dict[str, Any]] = []

    # Retrospective capacity-constrained ranking in each partition.
    for split, frame, scores, predictions, cutoff, diag in (
        ("validation", validation, validation_scores, val_top, val_cutoff, val_diag),
        ("test", test, test_scores, test_top, test_cutoff, test_diag),
    ):
        metrics = evaluate_predictions(
            frame["ground_truth"].to_numpy(dtype=np.int8), scores, predictions
        )
        rows.append({
            **common, "protocol": "exact_top_k", "split": split,
            "applied_threshold": cutoff,
            "actual_alerts": metrics["alerts"],
            "alert_excess_over_budget": metrics["alerts"] - budget,
            "split_scores_above_cutoff": diag["scores_above_cutoff"],
            "split_scores_equal_cutoff": diag["scores_equal_cutoff"],
            "split_inclusive_alerts_at_cutoff": diag["inclusive_alerts_at_cutoff"],
            "split_tie_excess_over_budget": diag["tie_excess_over_budget"],
            **metrics,
        })

    # Deployable-style transfer: one cutoff derived only from validation scores.
    for split, frame, scores in (
        ("validation", validation, validation_scores),
        ("test", test, test_scores),
    ):
        predictions = scores >= val_cutoff
        metrics = evaluate_predictions(
            frame["ground_truth"].to_numpy(dtype=np.int8), scores, predictions
        )
        above = int(np.count_nonzero(scores > val_cutoff))
        tied = int(np.count_nonzero(scores == val_cutoff))
        rows.append({
            **common, "protocol": "validation_cutoff_transfer", "split": split,
            "applied_threshold": val_cutoff,
            "actual_alerts": metrics["alerts"],
            "alert_excess_over_budget": metrics["alerts"] - budget,
            "split_scores_above_cutoff": above,
            "split_scores_equal_cutoff": tied,
            "split_inclusive_alerts_at_cutoff": metrics["alerts"],
            "split_tie_excess_over_budget": max(0, metrics["alerts"] - budget),
            **metrics,
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path,
        default=ROOT / "data/processed/cert_r42_5source_user_day.csv")
    parser.add_argument("--output", type=Path,
        default=ROOT / "reports/experiment_results/cert_r42_model_alert_budget_comparison.csv")
    parser.add_argument("--scores-output", type=Path,
        default=ROOT / "reports/experiment_results/cert_r42_model_scores.csv")
    parser.add_argument("--budgets", type=int, nargs="+", default=list(DEFAULT_BUDGETS))
    parser.add_argument("--lof-sample-size", type=int, default=5000)
    parser.add_argument("--lof-neighbors", type=int, default=35)
    parser.add_argument("--lof-batch-size", type=int, default=512)
    parser.add_argument("--ae-epochs", type=int, default=20)
    parser.add_argument("--ae-batch-size", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not args.budgets or any(k < 1 for k in args.budgets):
        parser.error("--budgets must contain positive integers")
    if len(set(args.budgets)) != len(args.budgets):
        parser.error("--budgets must not contain duplicates")
    if args.lof_sample_size < 2 or min(args.lof_neighbors, args.lof_batch_size) < 1:
        parser.error("LOF sample size, neighbors, and batch size must be positive")
    if min(args.ae_epochs, args.ae_batch_size) < 1:
        parser.error("Autoencoder epochs and batch size must be positive")
    if not args.data.is_file():
        raise FileNotFoundError(f"Feature dataset not found: {args.data}")

    frame = pd.read_csv(args.data, usecols=["user_id", "date", "ground_truth", *FEATURES],
        dtype={"user_id": "string", "date": "string", "ground_truth": "int8"})
    if frame.empty or frame[["user_id", "date", "ground_truth"]].isna().any().any():
        raise ValueError("Dataset must be non-empty with user_id, date, and labels present")
    labels = frame["ground_truth"].to_numpy(dtype=np.int8)
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("ground_truth must contain only 0 and 1")

    # Same chronological date split and fixed log1p transform as the existing study.
    dates = sorted(frame["date"].unique().tolist())
    if len(dates) < 10:
        raise ValueError("At least 10 distinct dates are required")
    train_end = dates[int(len(dates) * 0.70) - 1]
    validation_end = dates[int(len(dates) * 0.85) - 1]
    row_dates = frame["date"].to_numpy(dtype=str)
    train_mask = row_dates <= train_end
    val_mask = (row_dates > train_end) & (row_dates <= validation_end)
    test_mask = row_dates > validation_end
    raw = frame.loc[:, FEATURES].to_numpy(dtype=np.float64)
    if not np.isfinite(raw).all() or (raw < 0).any():
        raise ValueError("Features must be finite and non-negative before log1p")
    transformed = np.log1p(raw)
    normal_train = train_mask & (labels == 0)
    x_train = transformed[normal_train]
    x_val, x_test = transformed[val_mask], transformed[test_mask]
    y_val, y_test = labels[val_mask], labels[test_mask]
    if min(len(x_train), len(x_val), len(x_test)) == 0:
        raise ValueError("Training, validation, and test partitions must be non-empty")
    if max(args.budgets) > min(len(x_val), len(x_test)):
        raise ValueError("Each budget must fit in both validation and test partitions")
    if np.unique(y_val).size != 2 or np.unique(y_test).size != 2:
        raise ValueError("Validation and test partitions must each contain both classes")

    validation = frame.loc[val_mask, ["user_id", "date", "ground_truth"]].copy()
    test = frame.loc[test_mask, ["user_id", "date", "ground_truth"]].copy()
    validation["row_order"] = np.flatnonzero(val_mask)
    test["row_order"] = np.flatnonzero(test_mask)
    print(f"Train: {dates[0]} to {train_end} ({len(x_train):,} normal rows)")
    print(f"Validation: {len(validation):,} rows; positives={int(y_val.sum()):,}")
    print(f"Test: {len(test):,} rows; positives={int(y_test.sum()):,}")
    print(f"Budgets: {args.budgets}; models use labels only for metric calculation")

    scaler = StandardScaler().fit(x_train)
    x_val_scaled = scaler.transform(x_val).astype(np.float32)
    x_test_scaled = scaler.transform(x_test).astype(np.float32)
    model_scores: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    print("\n===== ISOLATION FOREST =====", flush=True)
    started = time.perf_counter()
    isolation_forest = IsolationForest(n_estimators=200, contamination="auto",
        random_state=args.seed, n_jobs=-1).fit(x_train)
    print(f"Fit: {time.perf_counter() - started:.1f}s", flush=True)
    started = time.perf_counter()
    model_scores["isolation_forest"] = (
        -isolation_forest.score_samples(x_val), -isolation_forest.score_samples(x_test))
    print(f"Scoring: {time.perf_counter() - started:.1f}s", flush=True)
    del isolation_forest

    print("\n===== LOCAL OUTLIER FACTOR =====", flush=True)
    sample_size = min(args.lof_sample_size, len(x_train))
    rng = np.random.default_rng(args.seed)
    sample_indices = rng.choice(len(x_train), size=sample_size, replace=False)
    reference = scaler.transform(x_train[sample_indices]).astype(np.float32)
    neighbors = min(args.lof_neighbors, sample_size - 1)
    lof = LocalOutlierFactor(n_neighbors=neighbors, novelty=True,
        metric="minkowski", p=2, n_jobs=-1)
    started = time.perf_counter()
    lof.fit(reference)
    print(f"Fit: {time.perf_counter() - started:.1f}s; reference={sample_size:,}; neighbors={neighbors}", flush=True)
    started = time.perf_counter()
    model_scores["local_outlier_factor"] = (
        lof_scores_in_batches(lof, x_val_scaled, args.lof_batch_size),
        lof_scores_in_batches(lof, x_test_scaled, args.lof_batch_size))
    print(f"Scoring: {time.perf_counter() - started:.1f}s", flush=True)
    del lof, reference

    print("\n===== DEEP AUTOENCODER =====", flush=True)
    try:
        import torch
        from torch.utils.data import DataLoader, TensorDataset
    except ImportError as exc:
        raise RuntimeError("PyTorch is required for this experiment") from exc
    torch.manual_seed(args.seed)
    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))
    train_tensor = torch.from_numpy(scaler.transform(x_train).astype(np.float32))
    generator = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(TensorDataset(train_tensor), batch_size=args.ae_batch_size,
        shuffle=True, num_workers=0, generator=generator)
    autoencoder = make_autoencoder(torch, len(FEATURES))
    optimizer = torch.optim.AdamW(autoencoder.parameters(), lr=1e-3, weight_decay=1e-5)
    started = time.perf_counter()
    for epoch in range(1, args.ae_epochs + 1):
        autoencoder.train()
        total_loss = 0.0
        for (batch,) in loader:
            optimizer.zero_grad(set_to_none=True)
            reconstruction = autoencoder(batch)
            loss = torch.nn.functional.mse_loss(reconstruction, batch)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(batch)
        print(f"Epoch {epoch:02d}/{args.ae_epochs}: loss={total_loss / len(train_tensor):.6f}", flush=True)
    print(f"Fit: {time.perf_counter() - started:.1f}s", flush=True)
    started = time.perf_counter()
    model_scores["autoencoder"] = (
        autoencoder_scores(autoencoder, x_val_scaled, torch, args.ae_batch_size),
        autoencoder_scores(autoencoder, x_test_scaled, torch, args.ae_batch_size))
    print(f"Scoring: {time.perf_counter() - started:.1f}s", flush=True)

    result_rows: list[dict[str, Any]] = []
    score_frame = pd.DataFrame({
        "split": ["validation"] * len(validation) + ["test"] * len(test),
        "user_id": pd.concat([validation["user_id"], test["user_id"]], ignore_index=True).astype(str),
        "date": pd.concat([validation["date"], test["date"]], ignore_index=True).astype(str),
        "row_order": np.concatenate([validation["row_order"], test["row_order"]]),
        "ground_truth": np.concatenate([validation["ground_truth"], test["ground_truth"]]).astype(np.int8),
    })
    for model_name, (val_scores, test_scores) in model_scores.items():
        if not np.isfinite(val_scores).all() or not np.isfinite(test_scores).all():
            raise ValueError(f"{model_name} produced non-finite scores")
        score_frame[SCORE_COLUMNS[model_name]] = np.concatenate([val_scores, test_scores])
        for budget in args.budgets:
            result_rows.extend(build_budget_rows(
                model_name, budget, validation, test, val_scores, test_scores))

    args.scores_output.parent.mkdir(parents=True, exist_ok=True)
    score_frame.to_csv(args.scores_output, index=False)
    results = pd.DataFrame(result_rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output, index=False)
    view = ["model", "budget", "protocol", "split", "actual_alerts", "precision",
        "recall", "f1", "tp", "fp", "fn", "applied_threshold", "alert_excess_over_budget"]
    print("\n===== COMMON ALERT-BUDGET RESULTS =====")
    print(results[view].to_string(index=False, float_format=lambda x: f"{x:.6f}"))
    print(f"\nSaved metrics: {args.output}")
    print(f"Saved row-level scores: {args.scores_output}")
    print("exact_top_k is a per-split capacity-ranking diagnostic; it uses test scores to rank test rows.")
    print("validation_cutoff_transfer freezes the validation Kth-score threshold for test deployment.")
    print("Inclusive ties can produce more than K alerts; inspect tie_excess_over_budget.")
    print("ground_truth is a scenario-interval user-day label; unlabelled does not prove benign activity.")


if __name__ == "__main__":
    main()
