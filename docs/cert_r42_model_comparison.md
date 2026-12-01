# CERT r4.2: Unsupervised Model Comparison

## 1. Objective

Compare three unsupervised anomaly-detection approaches on the CERT r4.2
user-day dataset:

- Isolation Forest
- Local Outlier Factor (LOF)
- Deep Autoencoder

All three models use the same chronological train, validation, and test
periods and the same 17 numeric behavioral features.

## 2. Dataset and chronological split

Dataset: `data/processed/cert_r42_5source_user_day.csv`

- Total user-day rows: 330,452
- Numeric behavioral features: 17
- Normal training rows: 238,878
- Label: `ground_truth`, representing scenario-interval user-day labels

| Split | Date range | Rows | Positive rows |
|---|---|---:|---:|
| Training | 2010-01-02 to 2010-12-17 | 239,854 | Normal-only model fitting |
| Validation | 2010-12-18 to 2011-03-02 | 45,138 | 269 |
| Test | 2011-03-03 to 2011-05-17 | 45,460 | 119 |

The test positive prevalence is approximately 0.262%.

## 3. Methodology

### Shared evaluation protocol

- Chronological date-based splitting prevents random mixing of future and
  past user-day records.
- All models use the same 17 behavioral features.
- A fixed `log1p` feature transformation is used.
- Models are trained using normal training data only.
- Thresholds are selected on validation data by maximizing F1.
- Ties in validation F1 are resolved by selecting the highest threshold.
- The selected threshold is applied unchanged to the test set.
- Test labels are not used for model fitting or threshold selection.

### Isolation Forest

- 200 trees
- Contamination: automatic
- Random seed: 42
- No feature standardization
- Trained on normal training rows

### Local Outlier Factor

- Novelty detection mode enabled
- StandardScaler fitted on normal training data only
- Reference sample: 5,000 normal training rows
- Number of neighbors: 35
- Validation and test scoring performed in batches

**Limitation:** LOF uses a 5,000-row reference sample rather than the complete
normal training dataset.

### Deep Autoencoder

- Architecture: 17-12-6-3-6-12-17
- StandardScaler fitted on normal training data only
- Optimizer: AdamW
- Learning rate: 0.001
- Weight decay: 0.00001
- Batch size: 1,024
- Training epochs: 20
- Random seed: 42

The epoch count is fixed; the test set is not used for early stopping.

## 4. Validation results

| Model | ROC-AUC | Average Precision | Precision | Recall | F1 | Alerts |
|---|---:|---:|---:|---:|---:|---:|
| Isolation Forest | 0.817050 | 0.016647 | 0.023288 | 0.862454 | 0.045352 | 9,962 |
| LOF | 0.530259 | 0.007086 | 0.016408 | 0.066914 | 0.026354 | 1,097 |
| Autoencoder | 0.695521 | 0.010969 | 0.015038 | 0.460967 | 0.029125 | 8,246 |

## 5. Test results

| Model | ROC-AUC | Average Precision | Precision | Recall | F1 | Alerts |
|---|---:|---:|---:|---:|---:|---:|
| Isolation Forest | 0.836347 | 0.008207 | 0.010552 | 0.857143 | 0.020848 | 9,666 |
| LOF | 0.586908 | 0.004839 | 0.008499 | 0.075630 | 0.015280 | 1,059 |
| Autoencoder | 0.705843 | 0.004877 | 0.006932 | 0.470588 | 0.013662 | 8,079 |

### Test confusion matrix counts

| Model | True Positives | False Positives | True Negatives | False Negatives |
|---|---:|---:|---:|---:|
| Isolation Forest | 102 | 9,564 | 35,777 | 17 |
| LOF | 9 | 1,050 | 44,291 | 110 |
| Autoencoder | 56 | 8,023 | 37,318 | 63 |

## 6. Selected validation thresholds

| Model | Selected threshold |
|---|---:|
| Isolation Forest | 0.475417 |
| LOF | 2.112301 |
| Autoencoder | 0.209707 |

Each threshold is specific to its model's anomaly-score scale.

## 7. Findings

1. Isolation Forest achieved the strongest test ROC-AUC and Average Precision
   among the three evaluated models.
2. Isolation Forest also achieved the highest test recall and F1 at its
   validation-selected threshold.
3. The Autoencoder detected 56 of the 119 positive test rows, giving it
   higher recall than LOF but lower recall than Isolation Forest.
4. LOF generated the fewest alerts, but detected only 9 of the 119 positive
   test rows at its selected threshold.
5. All three models produced substantial false-positive alert volumes.

The results indicate that Isolation Forest is the strongest of these three
approaches under the current evaluation protocol. They do not establish that
it is the best model at every operational alert budget.

## 8. Reproducibility check

The Isolation Forest test results were compared against the previously
recorded baseline CSV.

All seven checks passed:

- ROC-AUC
- Average Precision
- Precision
- Recall
- F1
- True Positives
- False Positives

This confirms that the Isolation Forest comparison run reproduces the
previous baseline on these test metrics.

## 9. Limitations

- The positive class is highly imbalanced.
- `ground_truth` identifies user-day records overlapping scenario incident
  intervals; it is not an exact malicious-event label.
- Unlabelled user-day activity should not automatically be interpreted as
  confirmed benign activity.
- Each model uses its own validation-selected threshold, so alert volumes
  are not matched across models.
- LOF uses a sampled reference set of 5,000 normal training rows.
- The Autoencoder uses a fixed 20-epoch training schedule.
- Results use a single fixed random seed and do not measure variation across
  repeated runs.

## 10. Output artifact

Detailed machine-readable results:

`reports/experiment_results/cert_r42_model_comparison.csv`

Experiment script:

`scripts/compare_cert_r42_models.py`
