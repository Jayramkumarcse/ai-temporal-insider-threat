# CERT r4.2 User Temporal Behaviour Analysis

## 1. Objective

This experiment evaluates a past-only, per-user temporal baseline using the
existing CERT r4.2 project dataset.

For each user, the current observed day is compared with that user's previous
observed days. The purpose is to identify activity patterns that deviate from
the user's own recent history.

This is a statistical analysis. It does not train a machine-learning model.

## 2. Dataset

Input file:

`data/processed/cert_r42_5source_user_day.csv`

The dataset contains 330,452 observed user-day rows for 1,000 users across
501 unique dates, from 2010-01-02 through 2011-05-17.

The analysis uses the existing numerical activity features in this file.
No external datasets or synthetic training records are introduced.

## 3. Data interpretation and limitations

The input contains observed user-day records, not a complete calendar grid
for every user.

A missing user-date row therefore does not mean that the user had zero
activity. The analysis does not fill missing dates or create zero-event rows.

The data has no duplicate user-date records, no zero-event rows, and no
missing values in the numerical features used by this analysis.

The `ground_truth` field represents known scenario overlap with a user-day.
An unlabelled record is not automatically confirmed benign.

## 4. Features and transformation

The analysis uses the 17 numerical activity features used by the project's
global Isolation Forest feature set, excluding identifiers, dates, labels,
and scenario metadata.

Each feature is transformed using `log1p` before historical comparisons.
This reduces the influence of highly skewed count and duration values.

## 5. Past-only per-user baseline

Three historical windows are evaluated:

- Previous 7 observed user-days
- Previous 14 observed user-days
- Previous 30 observed user-days

These are counts of prior observed records for the same user, not calendar
days.

For each user and feature, the historical median and median absolute
deviation (MAD) are calculated using only earlier observations. The current
record is excluded from its own baseline.

For each feature, the deviation is:

`abs(current_log_value - historical_median) / max(1.4826 * MAD, 1.0)`

The composite temporal deviation score is the arithmetic mean of the
feature-level deviations.

A higher score indicates a larger deviation from the user's own historical
activity profile. It is not a probability of malicious activity.

## 6. Historical Baseline Coverage

| History window | Scoreable records | Scoreable users | Dataset coverage |
|---:|---:|---:|---:|
| 7 observed user-days | 323,452 | 1,000 | 97.88% |
| 14 observed user-days | 316,452 | 1,000 | 95.76% |
| 30 observed user-days | 300,464 | 995 | 90.93% |

The initial observations for each user are excluded until sufficient
historical records are available.

The historical windows count previously observed user-days, not calendar
days.

## 7. Experimental Results

### 7.1 Overall ranking performance

The following results evaluate all eligible records retrospectively.

| History window | ROC-AUC | Average Precision |
|---:|---:|---:|
| 7 observations | 0.816997 | 0.013477 |
| 14 observations | 0.820580 | 0.014126 |
| 30 observations | 0.824807 | 0.015269 |

The 30-observation configuration achieved the highest ROC-AUC and Average
Precision among the three evaluated configurations.

### 7.2 Alert-budget evaluation

Records are ranked globally by personal mean-deviation score. The top-K
records are selected at each evaluated alert budget.

| History window | Budget | Known positives | Precision | Recall |
|---:|---:|---:|---:|---:|
| 7 | 100 | 0 | 0.000 | 0.000000 |
| 7 | 250 | 0 | 0.000 | 0.000000 |
| 7 | 500 | 6 | 0.012 | 0.004399 |
| 7 | 1,000 | 22 | 0.022 | 0.016129 |
| 14 | 100 | 0 | 0.000 | 0.000000 |
| 14 | 250 | 0 | 0.000 | 0.000000 |
| 14 | 500 | 7 | 0.014 | 0.005132 |
| 14 | 1,000 | 22 | 0.022 | 0.016129 |
| 30 | 100 | 0 | 0.000 | 0.000000 |
| 30 | 250 | 0 | 0.000 | 0.000000 |
| 30 | 500 | 9 | 0.018 | 0.006598 |
| 30 | 1,000 | 22 | 0.022 | 0.016129 |

The scoreable observations contain 1,364 positive scenario-interval labels
for each evaluated history configuration.

### 7.3 Main findings

1. The 30-observation baseline achieved the strongest overall ranking
   metrics among the evaluated configurations.
2. At a 500-record alert budget, the 30-observation configuration retrieved
   9 known positive records, compared with 7 for the 14-observation
   configuration and 6 for the 7-observation configuration.
3. All three configurations retrieved 22 known positive records at the
   1,000-record alert budget.
4. None retrieved a known positive record among the top 100 or 250 alerts.
5. Longer historical windows reduced scoreable coverage because more
   previous observations were required.

These are exploratory retrospective findings. They do not establish
that longer personal histories will always improve detection.

## 8. Interpretation and Limitations

The evaluation uses the complete existing project dataset rather than
a separate held-out test partition.

Consequently, the reported ROC-AUC, Average Precision and top-K results
must not be interpreted as held-out future detection performance or
compared directly with the earlier test-only model results.

The temporal baseline itself uses only observations preceding the
user-day being scored. Ground-truth labels do not influence score
construction.

Other limitations include:

- The available labels are scenario-interval user-day labels, not
  exhaustive malicious-event ground truth.
- Unlabelled observations are not necessarily confirmed benign.
- The MAD scale floor of 1.0 is a fixed experimental choice.
- Sparse features and zero-variation histories may affect the relative
  contribution of individual features.
- Alert precision remains low at the evaluated budgets.
- The top-K analysis is retrospective and does not establish a
  deployment-ready alert threshold.
- The experiment does not yet establish whether personalised
  baselines outperform global models on an identical held-out cohort.

A high deviation score represents unusual activity relative to a user's
observed history. It does not prove malicious intent.

## 9. Reproducibility and Outputs

Analysis script:

`scripts/analyze_cert_r42_user_temporal_behaviour.py`

Automated tests:

`tests/test_cert_r42_user_temporal_behaviour.py`

Summary CSV:

`reports/experiment_results/cert_r42_user_temporal_behaviour.csv`

Detailed local score CSV:

`reports/experiment_results/cert_r42_user_temporal_behaviour_scores.csv`

The detailed score file contains user identifiers and daily behavioural
scores. It is excluded from Git using `.gitignore` and must remain local.

Reproduce the experiment from the repository root:

    source .venv/bin/activate
    python scripts/analyze_cert_r42_user_temporal_behaviour.py

Run the focused tests:

    python -m pytest -q tests/test_cert_r42_user_temporal_behaviour.py

Run the complete project test suite:

    python -m pytest -q

The complete project test suite passed with 338 tests in the recorded
experiment run.

## 10. Future Research

Further investigation should examine:

1. Chronological held-out evaluation of personalised baselines.
2. Direct comparison with the existing Isolation Forest baseline on
   identical scoreable records.
3. Individual feature-level deviation contributions.
4. Repeated suspicious activity across consecutive observations.
5. User-level alert concentration and detection delay.
6. Sensitivity to the MAD scaling floor and alternative robust statistics.
7. Hybrid global and personalised anomaly scoring.

This experiment is an exploratory research contribution, not a
production-ready insider-threat detection system.
