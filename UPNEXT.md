# Up Next — Improvement Backlog

Prioritised, repo-grounded ideas for the hotel-booking ML project. Items are
ordered by risk: **P0** breaks a fresh clone or ships a false instruction,
**P1** is a missing deliverable or a measurement that cannot be trusted, **P2**
is modelling upside, **P3** is engineering polish.

Status legend: `[ ]` open, `[x]` done, `[~]` partially done.

## P0 — Correctness (do first)

- [x] **Declare the runtime dependencies.** `mlflow`, `optuna` and `scipy` are now
  in `[project].dependencies`, with a `boosting` extra for `xgboost` /
  `lightgbm`.
- [x] **Fix the stale reproduce command** in the reports. The CLI accepts
  `analyze | validate | run | leaderboard | eda | verify`, and the reports use
  `python main.py run --task <task>`.
- [x] **Document the optional boosting install** in `README.md`.
- [x] **Commit the imports the runners need.** `hotel_booking.experiment.tracing`
  and the `utils` helpers were untracked, so a fresh clone could not import the
  pipeline. Committed, and the import is now checked against `git archive HEAD`.
- [x] **Commit the remediation code itself.** The chronological splitter, the
  MAE/PR-AUC selection and the coverage-gated clustering score were only in the
  working tree while the committed reports described them.

## P1 — Missing deliverables and untrustworthy measurements

- [x] **Duplicate-aware CV and holdout.** Duplicate rows are hashed into groups,
  the CV splitter is group-aware, and the holdout uses `near_duplicate_groups`,
  so no duplicate group spans two sides.
- [x] **Make duplicate handling a pipeline option.** `--duplicate-handling`
  selects `group_folds` (default), `deduplicate_train` or
  `deduplicate_and_group`; the sensitivity study needs no side script.
- [x] **Stop swallowing pipeline errors.** `cli._handle_run` prints the traceback
  for an unexpected failure and still exits non-zero.
- [x] **Refresh `TASK.md`.** It now records the three modelling tracks and the
  applied remediation.
- [ ] **Inference bundle.** Persist the fitted pipeline, feature list, decision
  threshold, task and a dataset hash with `joblib`; add `python main.py predict`
  for a single JSON record and a batch CSV; test that a saved model reproduces
  the holdout predictions.
- [ ] **Record the run inputs next to the numbers.** `docs/reports/*_summary.csv`
  are committed, but the seed, trial count and data hash that produced them are
  only in the untracked run store. Write them into the report contract table.
- [ ] **One holdout block, no interval.** Every holdout number is a single
  chronological block with no confidence interval. Bootstrap the holdout metric,
  and add a second later block once more data arrives.

## P2 — Modelling upside

- [x] **Clustering promotion.** The coverage gate now rejects a partition with
  more than 20% noise or any cluster under 5% of the sample; tuned `KMeans`
  ranks first (composite 0.6463).
- [ ] **Say that clustering runs on a sample.** `clustering/runner.py` analyses
  `ANALYSIS_SAMPLE = 8000` rows (train 5,999). The segment report describes about
  a tenth of the data and scores no holdout. State the limit in the report, or
  run the promoted model on all rows.
- [ ] **Explain the CV/holdout gap for ADR.** CV MAE 16.60 against holdout MAE
  20.68. Diagnose the forward drift (seasonality, rate level) rather than only
  caveat it.
- [ ] **Widen the tuning budgets.** Each family got 8 trials with a 300 s cap, so
  a tuned model is not its best fit; the ranking between close models may change.

## P3 — Engineering

- [ ] **`app.py` is a bare scaffold.** It shows row counts, one bar chart and the
  column profile. Wire it to `services/analysis.py` with caching, and add
  comparison and prediction views once the inference bundle exists.
  `use_container_width` is deprecated in current Streamlit.
- [ ] **`set_global_seed` sets `PYTHONHASHSEED` at runtime**, which cannot affect
  the running process; set it in the launcher or CI instead.
- [x] **Run CI on the working branch.** `.github/workflows/ci.yml` now triggers on
  pushes to any branch.
