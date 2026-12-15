# Classification track — IsCanceled

Primary metric: **PR-AUC (average precision)**. Secondary: ROC-AUC, F1, precision, recall,
log loss, Brier score, ECE. Model selection uses the mean CV PR-AUC over chronological
expanding folds; the holdout is scored once. The decision threshold is the F1-maximising
threshold on **pooled out-of-fold** training probabilities and is then frozen for holdout.

## Protocol actually used

- Rows: 79,330; train 63,263 / holdout 16,067.
- Class balance: 0.4173 positive overall, 0.4132 train, 0.4332 holdout (moderate imbalance; accuracy is still reported but not used).
- Train arrival window: 2015-07-01 → 2017-04-25.
- Holdout arrival window: 2017-04-26 → 2017-08-31.
- CV: 3 expanding folds, sizes [(31628, 10546), (42174, 10545), (52719, 10544)].
- Seed: 42; Optuna trials: 8 (scored on folds only).
- Excluded: ReservationStatus, ReservationStatusDate, BookingChanges, DaysInWaitingList, AssignedRoomType.

## Model comparison

| Model | CV PR-AUC | CV PR-AUC std | CV ROC-AUC | Holdout PR-AUC | Holdout ROC-AUC | Holdout F1 | Precision | Recall | Log loss | ECE | Threshold |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LightGBM_tuned | 0.8694 | 0.0295 | 0.8960 | 0.8674 | 0.8887 | 0.7507 | 0.6194 | 0.9524 | 0.4037 | 0.0410 | 0.1800 |
| LightGBM_no_DepositType | 0.8576 | 0.0221 | 0.8866 | 0.8652 | 0.8844 | 0.7457 | 0.6145 | 0.9483 | 0.4236 | 0.0597 | 0.1200 |
| RandomForest | 0.8526 | 0.0386 | 0.8809 | 0.8594 | 0.8797 | 0.7531 | 0.6516 | 0.8921 | 0.4162 | 0.0345 | 0.2400 |
| LightGBM | 0.8499 | 0.0498 | 0.8795 | 0.8670 | 0.8858 | 0.7200 | 0.5680 | 0.9829 | 0.4195 | 0.0570 | 0.0600 |
| LogisticRegression | 0.8482 | 0.0131 | 0.8691 | 0.8501 | 0.8649 | 0.7101 | 0.5647 | 0.9563 | 0.4420 | 0.0336 | 0.1900 |
| LightGBM+SelectKBest | 0.8291 | 0.0547 | 0.8599 | 0.8570 | 0.8794 | 0.7018 | 0.5433 | 0.9911 | 0.4363 | 0.0732 | 0.0500 |
| Dummy(prior) | 0.4097 | 0.0245 | 0.5000 | 0.4332 | 0.5000 | 0.6045 | 0.4332 | 1.0000 | 0.6850 | 0.0200 | 0.0500 |

## Selected model

**LightGBM_tuned** at threshold **0.18** — holdout PR-AUC **0.8674**, ROC-AUC **0.8887**, F1 **0.7507**, precision 0.6194, recall 0.9524, log loss 0.4037.

### Confusion matrix at the frozen threshold

|  | pred 0 | pred 1 |
| --- | --- | --- |
| actual 0 | 5034 | 4073 |
| actual 1 | 331 | 6629 |

### Calibration

ECE **0.0410**, Brier **0.1364**, log loss **0.4037**. Reliability bins are in `results/reliability_table.csv`.

## Threshold trade-off (holdout)

| threshold | f1 | precision | recall | balanced_accuracy |
| --- | --- | --- | --- | --- |
| 0.1000 | 0.7147 | 0.5598 | 0.9881 | 0.6971 |
| 0.3000 | 0.7723 | 0.7100 | 0.8467 | 0.7912 |
| 0.5000 | 0.7421 | 0.8024 | 0.6902 | 0.7802 |
| 0.7000 | 0.6726 | 0.8515 | 0.5559 | 0.7409 |
| 0.9000 | 0.4803 | 0.9995 | 0.3161 | 0.6580 |

## Feature importance

Permutation importance of each original input column on the CV validation folds
(`scoring=average_precision`, 3 repeats per fold).

| feature | importance_mean | importance_std |
| --- | --- | --- |
| DepositType | 0.2167 | 0.0046 |
| TotalOfSpecialRequests | 0.0598 | 0.0021 |
| Country | 0.0556 | 0.0012 |
| Agent | 0.0523 | 0.0012 |
| MarketSegment | 0.0275 | 0.0012 |
| LeadTime | 0.0255 | 0.0013 |
| RequiredCarParkingSpaces | 0.0101 | 0.0004 |
| PreviousCancellations | 0.0097 | 0.0007 |
| CustomerType | 0.0086 | 0.0011 |
| PreviousBookingsNotCanceled | 0.0035 | 0.0002 |
| DistributionChannel | 0.0026 | 0.0004 |
| ADR | 0.0018 | 0.0004 |

## DepositType ablation

`DepositType` has a 99.8% cancellation rate for `Non Refund`, so it is a near-proxy for the
label even though it is recorded at booking. It is retained in the main model but the
ablation isolates how much of the score it carries.

- With DepositType: CV PR-AUC 0.8499.
- Without DepositType: CV PR-AUC 0.8576.
- PR-AUC change: -0.0077.

## Caveats

- Class balance is 41.7% positive, so ROC-AUC is still informative; PR-AUC is primary because
  the positive class is the operationally costly one.
- Baseline rows previously used a fixed 0.5 threshold while tuned rows used an OOF-tuned one
  (audit finding M4). Every row in this table reports F1 at its own OOF-tuned threshold, so
  the comparison is like-for-like.
- Thresholds and hyperparameters never see the holdout; the holdout is scored once.

Reproduce: `python experiments/classification/run_classification.py`
