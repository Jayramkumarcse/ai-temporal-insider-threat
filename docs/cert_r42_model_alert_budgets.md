# CERT r4.2: Common Alert-Budget Model Comparison

## Objective

Compare Isolation Forest, Local Outlier Factor (LOF), and the deep autoencoder
at shared alert capacities of 100, 250, 500, and 1,000 user-day observations.
This addresses a limitation of comparing each model at its own validation-F1
threshold: the resulting alert volumes are not operationally comparable.

## Models and feature preparation

The experiment reuses `scripts/compare_cert_r42_models.py` and its 17 numeric
behavioral features, chronological 70/15/15 date split, `log1p` transform,
normal-only training, random seed 42, Isolation Forest settings, LOF settings,
and autoencoder architecture/training defaults. StandardScaler is fit only on
normal training rows for LOF and the autoencoder.

## Alert selection protocols

### 1. Exact top-K ranking

Within each split and model, select exactly K rows by descending anomaly score.
Ties are resolved deterministically by `user_id` ascending, `date` ascending,
and original input row order ascending. Labels do not participate in ranking.

This is a capacity-constrained ranking diagnostic. In particular, selecting
the test top-K uses test scores to rank the test population; it is not a frozen
threshold deployment simulation.

### 2. Validation-cutoff transfer

For each model and K, identify the Kth highest validation anomaly score and
freeze that numeric value as the threshold. Apply `score >= threshold` to both
validation and test. Test labels are never used to choose the threshold.

An inclusive threshold can produce more than K alerts when multiple scores
tie at the validation cutoff. The result CSV records the number above/equal to
the cutoff, actual alert counts, and alert excess over budget. On test, score
distribution shift can also cause the transferred threshold to produce fewer
or more than K alerts. This is an important operational finding, not an error.

## Metrics and outputs

After alert decisions are fixed, calculate ROC-AUC, Average Precision,
precision, recall, F1, TN, FP, FN, TP, alert count, and alert rate.

- `reports/experiment_results/cert_r42_model_alert_budget_comparison.csv`
  contains one row per model, budget, protocol, and split.
- `reports/experiment_results/cert_r42_model_scores.csv` contains validation
  and test row-level scores for all three models, with user ID, date, and
  ground-truth label for reproducibility and subsequent analysis.

## Reproduction

```bash
python scripts/evaluate_cert_r42_model_alert_budgets.py
```

Optional arguments include `--budgets 100 250 500 1000`, `--lof-sample-size`,
`--lof-neighbors`, `--lof-batch-size`, `--ae-epochs`, `--ae-batch-size`, and
`--seed`. The processed CERT r4.2 user-day feature file and PyTorch must be
available locally.

## Interpretation and limitations

The target is `ground_truth`, a scenario-interval user-day label; it is not an
exact malicious-event label. An unlabelled user-day should not automatically
be interpreted as confirmed benign activity. LOF uses the deterministic
normal-only reference sample configured by `--lof-sample-size` (default 5,000).
Results are conditional on the fixed feature set, split, seed, model settings,
and label definition. Exact top-K and validation-cutoff transfer answer
different questions and should be reported separately.

## Experimental Results

### Test-set composition

The test split contains 45,460 user-day rows, including 119 positive
scenario-interval labels (approximately 0.262%). These labels represent
the dataset's scenario-interval ground truth; an unlabelled row should
not automatically be interpreted as a proven benign activity.

### Exact Top-K ranking

The following table reports retrospective test-set ranking performance.
For each model and budget, exactly K test rows were selected by anomaly
score, and the labels were used only to evaluate the selected rows.

| Model | Alert budget | TP | FP | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Isolation Forest | 100 | 0 | 100 | 0.000 | 0.000000 | 0.000000 |
| Isolation Forest | 250 | 1 | 249 | 0.004 | 0.008403 | 0.005420 |
| Isolation Forest | 500 | 2 | 498 | 0.004 | 0.016807 | 0.006462 |
| Isolation Forest | 1000 | 2 | 998 | 0.002 | 0.016807 | 0.003575 |
| Local Outlier Factor | 100 | 3 | 97 | 0.030 | 0.025210 | 0.027397 |
| Local Outlier Factor | 250 | 4 | 246 | 0.016 | 0.033613 | 0.021680 |
| Local Outlier Factor | 500 | 5 | 495 | 0.010 | 0.042017 | 0.016155 |
| Local Outlier Factor | 1000 | 9 | 991 | 0.009 | 0.075630 | 0.016086 |
| Autoencoder | 100 | 0 | 100 | 0.000 | 0.000000 | 0.000000 |
| Autoencoder | 250 | 0 | 250 | 0.000 | 0.000000 | 0.000000 |
| Autoencoder | 500 | 0 | 500 | 0.000 | 0.000000 | 0.000000 |
| Autoencoder | 1000 | 0 | 1000 | 0.000 | 0.000000 | 0.000000 |

Under this retrospective top-K evaluation, Local Outlier Factor retrieved
the largest number of positive labels at every tested alert budget. At
a budget of 1,000, it retrieved 9 positives, compared with 2 for
Isolation Forest and 0 for the autoencoder.

This finding concerns ranking performance in the extreme score tail. It
does not establish that Local Outlier Factor is the best model across all
operating thresholds or evaluation criteria.

### Validation-cutoff transfer to the test split

For this protocol, each model's cutoff was selected using the validation
split and then held fixed when applied to the test split. The number of
test alerts can therefore differ from the requested budget.

| Model | Budget | Actual alerts | TP | FP | Precision | Recall |
|---|---:|---:|---:|---:|---:|---:|
| Isolation Forest | 100 | 105 | 0 | 105 | 0.000000 | 0.000000 |
| Isolation Forest | 250 | 238 | 1 | 237 | 0.004202 | 0.008403 |
| Isolation Forest | 500 | 469 | 2 | 467 | 0.004264 | 0.016807 |
| Isolation Forest | 1000 | 932 | 2 | 930 | 0.002146 | 0.016807 |
| Local Outlier Factor | 100 | 73 | 3 | 70 | 0.041096 | 0.025210 |
| Local Outlier Factor | 250 | 231 | 4 | 227 | 0.017316 | 0.033613 |
| Local Outlier Factor | 500 | 474 | 5 | 469 | 0.010549 | 0.042017 |
| Local Outlier Factor | 1000 | 978 | 9 | 969 | 0.009202 | 0.075630 |
| Autoencoder | 100 | 80 | 0 | 80 | 0.000000 | 0.000000 |
| Autoencoder | 250 | 223 | 0 | 223 | 0.000000 | 0.000000 |
| Autoencoder | 500 | 500 | 0 | 500 | 0.000000 | 0.000000 |
| Autoencoder | 1000 | 985 | 0 | 985 | 0.000000 | 0.000000 |

The validation-cutoff transfer experiment shows that alert counts can
change between validation and test when a fixed threshold is transferred.
This is an important operational distinction from selecting exactly K
rows directly from the test scores.

### Interpretation and limitations

1. Local Outlier Factor performed best among the three models for the
   tested extreme top-K ranking budgets.
2. The autoencoder did not retrieve a positive label in any of the
   tested top-K budgets. This is an observed result for this split and
   configuration, not proof that the model cannot detect anomalies.
3. Exact test top-K selection is a retrospective ranking diagnostic.
   It uses the test score distribution to select K rows and should not
   be presented as a fixed-threshold deployment result.
4. Validation-cutoff transfer is the more deployment-oriented protocol
   because its cutoffs are selected on validation and applied unchanged
   to test.
5. These findings should be interpreted alongside the previous
   whole-distribution metrics. Top-K performance and global ROC-AUC or
   average precision measure different aspects of model behaviour.

### Reproducibility artifacts

- Metrics: `reports/experiment_results/cert_r42_model_alert_budget_comparison.csv`
- Row-level scores: `reports/experiment_results/cert_r42_model_scores.csv`

The row-level score file is intentionally excluded from version control.
