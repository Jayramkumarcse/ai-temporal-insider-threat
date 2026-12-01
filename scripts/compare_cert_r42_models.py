#!/usr/bin/env python3
"""Compare Isolation Forest, Local Outlier Factor, and an autoencoder on CERT r4.2.

The experiment reuses the chronological 70/15/15 date split and the 17
numeric features from scripts/evaluate_cert_r42.py. All models train only
on normal-labelled training rows. Each model's alert threshold is selected
on validation labels by maximum F1 (ties choose the highest threshold) and
is then applied unchanged to the held-out test partition.

LOF uses a deterministic normal-only reference sample because its
neighbourhood scoring is much more expensive than Isolation Forest.
"""

from __future__ import annotations

import argparse
import json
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
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]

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


def choose_threshold(
    labels: np.ndarray,
    scores: np.ndarray,
) -> tuple[float, float]:
    """Choose maximum validation F1; on ties choose the highest threshold."""
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    if thresholds.size == 0:
        raise ValueError("No validation thresholds are available.")

    denominator = precision[:-1] + recall[:-1]
    f1_values = np.divide(
        2.0 * precision[:-1] * recall[:-1],
        denominator,
        out=np.zeros_like(denominator),
        where=denominator > 0,
    )
    best_f1 = float(f1_values.max())
    tied = np.flatnonzero(np.isclose(f1_values, best_f1))
    best_index = int(tied[-1])
    return float(thresholds[best_index]), best_f1


def evaluate_scores(
    labels: np.ndarray,
    scores: np.ndarray,
    threshold: float,
) -> dict[str, float | int]:
    predictions = (scores >= threshold).astype(np.int8)
    tn, fp, fn, tp = confusion_matrix(
        labels,
        predictions,
        labels=[0, 1],
    ).ravel()

    return {
        "roc_auc": float(roc_auc_score(labels, scores)),
        "average_precision": float(average_precision_score(labels, scores)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "alerts": int(predictions.sum()),
        "alert_rate": float(predictions.mean()),
        "rows": int(len(labels)),
        "positives": int(labels.sum()),
    }


def lof_scores_in_batches(
    model: LocalOutlierFactor,
    values: np.ndarray,
    batch_size: int,
) -> np.ndarray:
    """Return novelty scores; larger scores indicate greater anomaly."""
    scores = np.empty(len(values), dtype=np.float64)
    for start in range(0, len(values), batch_size):
        stop = min(start + batch_size, len(values))
        # LOF's score_samples is higher for more normal observations.
        scores[start:stop] = -model.score_samples(values[start:stop])
    return scores


def make_autoencoder(torch: Any, input_dim: int):
    """Build a compact fully connected reconstruction model."""
    nn = torch.nn

    class Autoencoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.network = nn.Sequential(
                nn.Linear(input_dim, 12),
                nn.ReLU(),
                nn.Linear(12, 6),
                nn.ReLU(),
                nn.Linear(6, 3),
                nn.ReLU(),
                nn.Linear(3, 6),
                nn.ReLU(),
                nn.Linear(6, 12),
                nn.ReLU(),
                nn.Linear(12, input_dim),
            )

        def forward(self, values):
            return self.network(values)

    return Autoencoder()


def autoencoder_scores(
    model: Any,
    values: np.ndarray,
    torch: Any,
    batch_size: int,
) -> np.ndarray:
    """Mean squared reconstruction error for each row."""
    model.eval()
    result = np.empty(len(values), dtype=np.float64)
    with torch.no_grad():
        for start in range(0, len(values), batch_size):
            stop = min(start + batch_size, len(values))
            batch = torch.from_numpy(values[start:stop].astype(np.float32))
            reconstructed = model(batch)
            errors = torch.mean((reconstructed - batch) ** 2, dim=1)
            result[start:stop] = errors.cpu().numpy()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=ROOT / "data/processed/cert_r42_5source_user_day.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "reports/experiment_results/cert_r42_model_comparison.csv",
    )
    parser.add_argument("--lof-sample-size", type=int, default=5000)
    parser.add_argument("--lof-neighbors", type=int, default=35)
    parser.add_argument("--lof-batch-size", type=int, default=512)
    parser.add_argument("--ae-epochs", type=int, default=20)
    parser.add_argument("--ae-batch-size", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.lof_sample_size < 2:
        parser.error("--lof-sample-size must be at least 2")
    if args.lof_neighbors < 1 or args.lof_batch_size < 1:
        parser.error("--lof-neighbors and --lof-batch-size must be positive")
    if args.ae_epochs < 1 or args.ae_batch_size < 1:
        parser.error("--ae-epochs and --ae-batch-size must be positive")
    if not args.data.is_file():
        raise FileNotFoundError(f"Feature dataset not found: {args.data}")

    print(f"Loading: {args.data}", flush=True)
    frame = pd.read_csv(
        args.data,
        usecols=["date", "ground_truth", *FEATURES],
        dtype={"date": "string", "ground_truth": "int8"},
    )
    if frame.empty:
        raise ValueError("Feature dataset is empty.")
    if frame["ground_truth"].isna().any():
        raise ValueError("Ground-truth labels contain missing values.")
    if not frame["ground_truth"].isin([0, 1]).all():
        raise ValueError("Ground-truth labels must be binary.")

    # Match the baseline: split by whole sorted calendar dates, not rows.
    dates = sorted(frame["date"].dropna().unique().tolist())
    if len(dates) < 10:
        raise ValueError("At least 10 distinct dates are required.")
    train_end = dates[int(len(dates) * 0.70) - 1]
    validation_end = dates[int(len(dates) * 0.85) - 1]

    row_dates = frame["date"].to_numpy()
    train_mask = row_dates <= train_end
    validation_mask = (row_dates > train_end) & (row_dates <= validation_end)
    test_mask = row_dates > validation_end

    labels = frame["ground_truth"].to_numpy(dtype=np.int8)
    raw = frame.loc[:, FEATURES].to_numpy(dtype=np.float64)
    if not np.isfinite(raw).all():
        raise ValueError("Feature matrix contains NaN or infinite values.")
    if (raw < 0).any():
        raise ValueError("All features must be non-negative before log1p.")

    # Same fixed transform as the existing Isolation Forest baseline.
    features = np.log1p(raw)
    normal_train_mask = train_mask & (labels == 0)
    x_train_normal = features[normal_train_mask]
    x_validation = features[validation_mask]
    x_test = features[test_mask]
    y_validation = labels[validation_mask]
    y_test = labels[test_mask]

    if min(len(x_train_normal), len(x_validation), len(x_test)) == 0:
        raise ValueError("Training, validation, or test partition is empty.")
    if np.unique(y_validation).size != 2 or np.unique(y_test).size != 2:
        raise ValueError("Validation and test partitions must each contain both classes.")

    print("\n===== CHRONOLOGICAL SPLIT =====")
    print(f"Train dates:      {dates[0]} to {train_end}")
    print(f"Validation dates: {dates[dates.index(train_end) + 1]} to {validation_end}")
    print(f"Test dates:       {dates[dates.index(validation_end) + 1]} to {dates[-1]}")
    print(f"Total rows:       {len(frame):,}")
    print(f"Training rows:    {int(train_mask.sum()):,}")
    print(f"Normal train:     {len(x_train_normal):,}")
    print(f"Validation rows:  {len(x_validation):,} (positives={int(y_validation.sum()):,})")
    print(f"Test rows:        {len(x_test):,} (positives={int(y_test.sum()):,})")
    print(f"Numeric features: {len(FEATURES)}")
    print("Label:            ground_truth (scenario-interval user-day labels)")

    # Scaling is learned only from normal training rows.
    scaler = StandardScaler()
    scaler.fit(x_train_normal)
    x_validation_scaled = scaler.transform(x_validation).astype(np.float32)
    x_test_scaled = scaler.transform(x_test).astype(np.float32)

    rows: list[dict[str, Any]] = []

    def record(
        model_name: str,
        validation_scores: np.ndarray,
        test_scores: np.ndarray,
        fit_seconds: float,
        score_seconds: float,
        settings: str,
        reference_rows: int,
    ) -> None:
        threshold, validation_f1 = choose_threshold(y_validation, validation_scores)
        common = {
            "model": model_name,
            "threshold": threshold,
            "validation_selected_f1": validation_f1,
            "fit_seconds": fit_seconds,
            "scoring_seconds": score_seconds,
            "training_rows": len(x_train_normal),
            "reference_rows": reference_rows,
            "settings": settings,
            "seed": args.seed,
            "feature_count": len(FEATURES),
            "transform": "log1p",
            "scaler": "none" if model_name == "isolation_forest" else "StandardScaler fitted on normal train only",
            "threshold_rule": "maximize validation F1; highest threshold on ties",
            "train_start": dates[0],
            "train_end": train_end,
            "validation_start": dates[dates.index(train_end) + 1],
            "validation_end": validation_end,
            "test_start": dates[dates.index(validation_end) + 1],
            "test_end": dates[-1],
            "label_definition": "ground_truth scenario-interval user-day label",
        }
        rows.append({
            **common,
            "split": "validation",
            **evaluate_scores(y_validation, validation_scores, threshold),
        })
        rows.append({
            **common,
            "split": "test",
            **evaluate_scores(y_test, test_scores, threshold),
        })

    # 1. Isolation Forest: preserve existing baseline settings and inputs.
    print("\n===== ISOLATION FOREST =====", flush=True)
    started = time.perf_counter()
    isolation_forest = IsolationForest(
        n_estimators=200,
        contamination="auto",
        random_state=args.seed,
        n_jobs=-1,
    )
    isolation_forest.fit(x_train_normal)
    if_fit_seconds = time.perf_counter() - started

    started = time.perf_counter()
    if_validation = -isolation_forest.score_samples(x_validation)
    if_test = -isolation_forest.score_samples(x_test)
    if_score_seconds = time.perf_counter() - started
    record(
        "isolation_forest",
        if_validation,
        if_test,
        if_fit_seconds,
        if_score_seconds,
        "200 estimators; contamination=auto; n_jobs=-1",
        len(x_train_normal),
    )
    print(f"Fit: {if_fit_seconds:.1f}s; scoring: {if_score_seconds:.1f}s", flush=True)
    del isolation_forest, if_validation, if_test

    # 2. LOF: deterministic, normal-only reference sample; novelty=True for held-out rows.
    print("\n===== LOCAL OUTLIER FACTOR =====", flush=True)
    sample_size = min(args.lof_sample_size, len(x_train_normal))
    rng = np.random.default_rng(args.seed)
    sampled_indices = rng.choice(len(x_train_normal), size=sample_size, replace=False)
    x_lof_reference = scaler.transform(x_train_normal[sampled_indices]).astype(np.float32)
    neighbors = min(args.lof_neighbors, sample_size - 1)

    lof = LocalOutlierFactor(
        n_neighbors=neighbors,
        novelty=True,
        metric="minkowski",
        p=2,
        n_jobs=-1,
    )
    started = time.perf_counter()
    lof.fit(x_lof_reference)
    lof_fit_seconds = time.perf_counter() - started

    started = time.perf_counter()
    lof_validation = lof_scores_in_batches(lof, x_validation_scaled, args.lof_batch_size)
    lof_test = lof_scores_in_batches(lof, x_test_scaled, args.lof_batch_size)
    lof_score_seconds = time.perf_counter() - started
    record(
        "local_outlier_factor",
        lof_validation,
        lof_test,
        lof_fit_seconds,
        lof_score_seconds,
        f"novelty=True; neighbors={neighbors}; deterministic normal-only sample; sample_size={sample_size}",
        sample_size,
    )
    print(f"Reference rows: {sample_size:,}; neighbors: {neighbors}", flush=True)
    print(f"Fit: {lof_fit_seconds:.1f}s; scoring: {lof_score_seconds:.1f}s", flush=True)
    del lof, x_lof_reference, lof_validation, lof_test

    # 3. Autoencoder: fit scaler and model only on normal training rows.
    print("\n===== DEEP AUTOENCODER =====", flush=True)
    try:
        import torch
        from torch.utils.data import DataLoader, TensorDataset
    except ImportError as exc:
        raise RuntimeError("PyTorch is required for this experiment.") from exc

    torch.manual_seed(args.seed)
    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))
    train_scaled = scaler.transform(x_train_normal).astype(np.float32)
    train_tensor = torch.from_numpy(train_scaled)
    generator = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(
        TensorDataset(train_tensor),
        batch_size=args.ae_batch_size,
        shuffle=True,
        num_workers=0,
        generator=generator,
    )

    autoencoder = make_autoencoder(torch, len(FEATURES))
    optimizer = torch.optim.AdamW(
        autoencoder.parameters(),
        lr=1e-3,
        weight_decay=1e-5,
    )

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
        mean_loss = total_loss / len(train_tensor)
        print(
            f"Epoch {epoch:02d}/{args.ae_epochs}: reconstruction_loss={mean_loss:.6f}",
            flush=True,
        )
    ae_fit_seconds = time.perf_counter() - started

    started = time.perf_counter()
    ae_validation = autoencoder_scores(
        autoencoder, x_validation_scaled, torch, args.ae_batch_size
    )
    ae_test = autoencoder_scores(
        autoencoder, x_test_scaled, torch, args.ae_batch_size
    )
    ae_score_seconds = time.perf_counter() - started
    record(
        "autoencoder",
        ae_validation,
        ae_test,
        ae_fit_seconds,
        ae_score_seconds,
        f"17-12-6-3-6-12-17; epochs={args.ae_epochs}; batch_size={args.ae_batch_size}; AdamW",
        len(x_train_normal),
    )
    print(f"Fit: {ae_fit_seconds:.1f}s; scoring: {ae_score_seconds:.1f}s", flush=True)

    output = args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    result_frame = pd.DataFrame(rows)
    result_frame.to_csv(output, index=False)

    summary_columns = [
        "model", "split", "roc_auc", "average_precision", "precision",
        "recall", "f1", "alerts", "fp", "tp", "threshold",
        "fit_seconds", "scoring_seconds",
    ]
    print("\n===== COMPARISON RESULTS =====")
    print(
        result_frame[summary_columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.6f}",
        )
    )
    print(f"\nSaved: {output}")
    print(
        "Interpretation note: model thresholds were selected on validation "
        "and applied unchanged to test."
    )
    print(
        "LOF uses a sampled normal-only reference set; this is not an exact "
        "full-training-set LOF comparison."
    )
    print(
        "The autoencoder uses a fixed 20-epoch default without test-based "
        "early stopping or hyperparameter tuning."
    )


if __name__ == "__main__":
    main()
