# CERT r4.2: Temporal Insider-Threat Detection

## 1. Objective
Evaluate an Isolation Forest baseline for ranking suspicious user-day
activity using the CERT r4.2 synthetic enterprise dataset.

## 2. Dataset
- Sources: logon, device, file, email, and HTTP.
- Total events: 32,770,222.
- User-day records: 330,452.
- Unique users: 1,000.
- Date range: 2010-01-02 to 2011-05-17.
- Preparation script: `scripts/prepare_cert_r42.py`.
- Feature file: `data/processed/cert_r42_5source_user_day.csv`.

Raw data and derived datasets remain local. Verify the dataset licence
before distributing any data or derived artefacts.

## 3. Chronological Split
| Split | Date range | Records |
|---|---|---:|
| Train | 2010-01-02 to 2010-12-17 | 239,854 |
| Validation | 2010-12-18 to 2011-03-02 | 45,138 |
| Test | 2011-03-03 to 2011-05-17 | 45,460 |

## 4. Label Caveats
Two label definitions were evaluated: scenario-interval labels and
target-insider event-day labels. The answer-key audit matched 7,323 event
IDs to source events, with no missing IDs or timestamp/type mismatches.
Fifty rows had an event user different from the scenario target and were
excluded from target-insider event-day labels.

Labels represent known incident evidence, not exhaustive ground truth.
An unlabelled user-day must not automatically be treated as benign.

## 5. Baseline Method
- Model: Isolation Forest with 200 trees.
- Random seed: `42`.
- Input: 17 numeric features transformed using `log1p`.
- Training uses records labelled normal in the training period.
- Validation data is used for threshold selection.
- Alert-budget thresholds are selected on validation and applied unchanged
  to the test set.
- User IDs, dates, labels, and scenario metadata are excluded from features.

## 6. Test Results

### Scenario-interval labels
| Metric | Result |
|---|---:|
| ROC-AUC | 0.8363 |
| Average precision | 0.00821 |
| Test prevalence | 0.2618% |
| Recall | 85.71% |
| Precision | 1.055% |
| True positives | 102 |
| False positives | 9,564 |

### Target-insider event-day labels
| Metric | Result |
|---|---:|
| ROC-AUC | 0.8446 |
| Average precision | 0.00576 |
| Test prevalence | 0.1408% |
| Recall | 89.06% |
| Precision | 0.556% |
| True positives | 57 |
| False positives | 10,194 |

Both experiments show a high-recall, high-false-alert trade-off.
ROC-AUC alone is insufficient to establish operational usefulness.
Precision, average precision, and analyst alert capacity must also be considered.

## 7. Single-Feature Ranking Baselines
| Method | ROC-AUC | Average precision |
|---|---:|---:|
| Isolation Forest, 17 features | 0.8363 | 0.00821 |
| Off-hours count | 0.6227 | 0.00345 |
| Event count | 0.5895 | 0.00313 |
| Email count | 0.5026 | 0.00270 |
| HTTP count | 0.5147 | 0.00269 |

The multifeature baseline outperformed these single-feature ranking baselines
in this experiment. Further evaluation is needed before claiming generalisation
to real-world insider-threat activity.

## 8. Reproduction Commands

Run from the repository root using the virtual environment:

- `.venv/bin/python scripts/prepare_cert_r42.py`
- `.venv/bin/python scripts/evaluate_cert_r42.py`
- `.venv/bin/python scripts/evaluate_cert_r42_alert_budgets.py`
- `.venv/bin/python scripts/compare_cert_r42_ranking_baselines.py`
- `.venv/bin/python scripts/evaluate_cert_r42_target_eventday.py`
- `.venv/bin/python scripts/evaluate_cert_r42_target_eventday_alert_budgets.py`

Re-running data preparation requires the local CERT r4.2 source logs.
Check the dataset licence before publishing dataset-derived artefacts.

## 9. Experiment Outputs

CSV reports are stored under `reports/experiment_results/`:

- `cert_r42_isolation_forest.csv`
- `cert_r42_alert_budget_sensitivity.csv`
- `cert_r42_ranking_baselines.csv`
- `cert_r42_target_eventday_isolation_forest.csv`
- `cert_r42_target_eventday_alert_budget_sensitivity.csv`
- `cert_r42_label_definition_comparison.csv`

## 10. Limitations and Next Steps

- Labels may not capture every malicious user-day.
- The false-alert volume is high.
- Synthetic-data results do not establish effectiveness in real enterprises.
- Compare additional anomaly-detection and supervised baselines.
- Evaluate precision-recall curves and practical alert budgets.
- Investigate user-specific behaviour and temporal drift.
- Confirm dataset licensing before publishing derived artefacts.

## 11. Monthly Temporal Stability Analysis

### Objective

Investigate whether Isolation Forest, Local Outlier Factor (LOF), and
the deep autoencoder maintain consistent detection behaviour across
successive calendar periods in the CERT r4.2 test split.

This analysis reuses previously generated validation and test anomaly
scores. No model retraining or test-based threshold selection is performed.

### Monthly test-set composition

| Month | User-day records | Positive labels |
|---|---:|---:|
| March 2011 | 18,422 | 97 |
| April 2011 | 17,490 | 22 |
| May 2011 | 9,548 | 0 |
| Total | 45,460 | 119 |

The first and last calendar months are partial test-period segments.

### Evaluation methodology

- Reuse the three models' previously generated anomaly scores.
- Reuse validation-selected thresholds for each model and alert budget.
- Apply the same numeric threshold unchanged to every test month.
- Evaluate budgets of 100, 250, 500, and 1,000 alerts.
- Calculate monthly alert counts, known-positive detections, precision,
  recall, F1, ROC-AUC, and Average Precision where applicable.
- Record monthly score medians and 99th percentiles.

No test labels are used for threshold selection.

### Monthly alert volume and known-positive detections

The following entries show results at budgets of 100, 250, 500,
and 1,000, respectively.

| Month | Model | Actual alerts | Known positives alerted |
|---|---|---|---|
| March | Isolation Forest | 52, 102, 209, 390 | 0, 0, 1, 1 |
| March | LOF | 33, 93, 200, 411 | 3, 4, 5, 9 |
| March | Autoencoder | 33, 87, 185, 351 | 0, 0, 0, 0 |
| April | Isolation Forest | 32, 83, 160, 320 | 0, 1, 1, 1 |
| April | LOF | 27, 84, 168, 342 | 0, 0, 0, 0 |
| April | Autoencoder | 30, 88, 200, 403 | 0, 0, 0, 0 |
| May | Isolation Forest | 21, 53, 100, 222 | 0, 0, 0, 0 |
| May | LOF | 13, 54, 106, 225 | 0, 0, 0, 0 |
| May | Autoencoder | 17, 48, 115, 231 | 0, 0, 0, 0 |

### Monthly ranking performance

| Month | Model | ROC-AUC | Average Precision |
|---|---|---:|---:|
| March | Isolation Forest | 0.81966 | 0.01487 |
| March | LOF | 0.58040 | 0.01175 |
| March | Autoencoder | 0.69352 | 0.00956 |
| April | Isolation Forest | 0.90541 | 0.00748 |
| April | LOF | 0.62359 | 0.00164 |
| April | Autoencoder | 0.75111 | 0.00277 |
| May | All three models | Undefined | Undefined |

May contains no positive labels. Consequently, positive-detection
sensitivity and F1 are undefined, and ROC-AUC cannot be calculated
because only one label class is present. These metrics are not reported
as evidence of zero model performance.

### Findings

1. LOF detected the largest number of known positive user-days in March
   at all four validation-derived alert budgets.
2. Isolation Forest achieved the strongest ROC-AUC in both March and April.
3. Isolation Forest detected one labelled positive in April at budgets
   of 250, 500, and 1,000, while LOF and the autoencoder detected none.
4. The autoencoder did not retrieve a labelled positive under the
   evaluated validation-derived thresholds in these monthly segments.
5. The results show that model behaviour differs across time periods
   and that top-K ranking performance should not be confused with
   overall ranking quality.
6. Average Precision also varies with the positive-label prevalence,
   which differs substantially between March and April.

### Label and interpretation limitations

The `ground_truth` field represents scenario-interval user-day labels,
not exhaustive malicious-event ground truth.

An alert without a positive label is not necessarily a verified
false positive. Similarly, May's absence of positive labels does not
establish that every May user-day was benign.

Monthly results are conditional on the existing chronological split,
feature representation, model configurations, random seed, and
validation-derived thresholds.

The three-month analysis is exploratory. Additional temporal periods,
scenario-level evaluation, and more representative labelled telemetry
are required before making operational generalisation claims.

### Reproducibility artifacts

- `scripts/analyze_cert_r42_monthly_stability.py`
- `tests/test_cert_r42_monthly_stability.py`
- `reports/experiment_results/cert_r42_monthly_temporal_stability.csv`

The underlying row-level score file is retained locally and excluded
from version control.

To reproduce the analysis, regenerate the model scores if necessary
and run:

    python scripts/evaluate_cert_r42_model_alert_budgets.py
    python scripts/analyze_cert_r42_monthly_stability.py
