# Up Next — Improvement Backlog

Prioritised, repo-grounded ideas for the hotel-booking ML project. Items are
ordered by risk: **P0** breaks a fresh clone or ships a false instruction,
**P1** is a missing deliverable or a measurement that cannot be trusted, **P2**
is modelling upside, **P3** is engineering polish.

Status legend: `[ ]` open, `[x]` done, `[~]` partially done.

## P0 — Correctness (do first)

- [x] **Declare the runtime dependencies.** `src/` imports `mlflow`, `optuna`
  and `scipy` unconditionally on the pipeline paths, and `xgboost` /
  `lightgbm` optionally in the model zoo, but `pyproject.toml` listed none of
  them. `requirements.txt` is `-e .[dev]`, so CI (`pip install -r
  requirements.txt`) could not import the package it just installed. Fixed by
  adding `mlflow`, `optuna`, `scipy` to `[project].dependencies` and a
  `boosting` extra for `xgboost`/`lightgbm`.
- [x] **Fix the stale reproduce command** in `docs/reports/regression_report.md`
  (`python main.py regression ...` is not a subcommand; the CLI only accepts
  `analyze | validate | run | leaderboard | eda | verify`). Now
  `python main.py run --task regression --n-trials 8 --timeout 120`. Grepped
  `docs/` for other stale invocations — the clustering report already uses the
  unified `run --task` form.
- [x] **Document the optional boosting install** in `README.md` so a fresh clone
  knows how to reproduce the leaderboards that contain XGBoost/LightGBM rows.

## P1 — Missing deliverables and untrustworthy measurements

- [x] **Duplicate-aware CV.** `H2.csv` has 25,902 exact duplicate rows out of
  79,330, and plain `StratifiedKFold`/`KFold` put identical rows on both sides
  of a fold, making every CV score optimistic. `leakage.duplicate_groups` now
  hashes rows into groups, `get_cv_splitter(..., group_aware=True)` returns
  `StratifiedGroupKFold`/`GroupKFold`, and both supervised runners compute the
  training-row groups once and thread them through baseline, tuning, promotion
  guard, ensembles and the ADR sensitivity run. `tests/test_duplicate_cv.py`
  asserts no group spans two folds. Follow-up done: the 20% holdout is now also
  group-aware (`group_holdout_indices`), i.e. one fold of a stratified group
  K-fold split, so duplicates cannot cross train/holdout either.
- [ ] **Make deduplication a pipeline option.** Today dedup exists only in
  `scripts/clean_data.py` and as an ad-hoc `--data data/processed/H2_dedup.csv`
  run. Add `deduplicate: bool` to `PipelineConfig` (+ CLI flag) so the
  sensitivity study is a documented switch instead of a manual side script.
- [ ] **Inference bundle.** Persist the fitted pipeline, feature list, decision
  threshold, task and a dataset hash via `joblib`; add `python main.py predict`
  for a single JSON record and a batch CSV; round-trip test that a saved model
  reproduces the holdout predictions.
- [ ] **Stop swallowing pipeline errors.** `cli._handle_run` catches bare
  `Exception` and reports success-shaped output; unexpected failures should
  surface a non-zero exit code.
- [ ] **Refresh `TASK.md` / `MEMORY.md`.** Both still describe modelling and
  experiments as future work although three leaderboards and reports exist.

## P2 — Modelling upside

- [ ] **Fix the clustering promotion result.** The promoted `KMeans_k5` puts
  96.6% of rows in one cluster; the composite score (0.4·silhouette + 0.4·CH −
  0.2·DB, min-max normalised per run set) rewards that degenerate split. Add a
  minimum cluster-size / balance penalty and prefer `k` by elbow + stability.
- [ ] **Report HDBSCAN noise honestly.** HDBSCAN ranks first partly because 19%
  of rows are labelled noise and excluded from scoring. Score noise as its own
  segment or report coverage alongside the metric.
- [ ] **Collapse duplicate leaderboard rows.** Classification ranks 4 and 5 are
  the same RandomForest metrics, because a tuned config promoted as
  `default_params` is logged twice.
- [ ] **Explain the CV/holdout gap for ADR.** CV RMSE ≈ 20 vs holdout ≈ 11.7 with
  std ≈ 14.4. The heavy tail (max ADR 5,400) needs either a log target, a
  quantile/robust objective, or a per-fold tail diagnostic, not just a caveat.
- [ ] **Widen the tuning budgets** once the metric is trustworthy (currently 8
  trials / 120 s per family) and re-check the promotion guard.

## P3 — Engineering

- [ ] **`app.py` is a bare scaffold** (row counts, one bar chart, column
  profile). Wire it to `services/analysis.py` with caching and add prediction
  views once the inference bundle exists. `use_container_width` is deprecated
  in current Streamlit.
- [ ] **`set_global_seed` sets `PYTHONHASHSEED` at runtime**, which has no effect
  on the current process; set it in the launcher/CI instead. The LightGBM seed
  hook swallows failures silently.
- [ ] **Track report inputs.** `docs/reports/*_summary.csv` are committed but the
  configs that produced them are only in the gitignored `artifacts/`; record
  seed, n_trials and data hash next to the numbers.
