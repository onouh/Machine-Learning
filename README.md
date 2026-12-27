# City Hotel Booking — Applied Machine Learning

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/onouh/Machine-Learning/blob/main/notebooks/colab_full_benchmark.ipynb)

Production-structured, leakage-hardened Python ML suite for the **City Hotel (`H2.csv`)** booking demand dataset (António et al., 2019 — 79,330 bookings, 31 columns). Covers **ADR Regression**, **Cancellation Classification (`IsCanceled`)**, **Booking-Segment Clustering**, a **shared inference layer & CLI**, and an interactive **Streamlit workbench**.

All model training, hyperparameter tuning, cross-validation, clustering, and chronological holdout evaluations are executed and reproducible on **Google Colab** (zero local training runs required).

---

## Runnable Google Colab Notebooks

| Workflow | Notebook | Open in Colab |
|---|---|---|
| **Full Benchmark Suite (Recommended)** — Regression + Classification + Clustering | `notebooks/colab_full_benchmark.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/onouh/Machine-Learning/blob/main/notebooks/colab_full_benchmark.ipynb) |
| **ADR Regression** — Booking-date split, OTB pace, recency weighting, `DummyRegressor` baseline | `notebooks/colab_regression.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/onouh/Machine-Learning/blob/main/notebooks/colab_regression.ipynb) |
| **Cancellation Classification** — `IsCanceled`, leak-free OOF ensembles, calibration & ROC/PR plots | `notebooks/colab_classification.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/onouh/Machine-Learning/blob/main/notebooks/colab_classification.ipynb) |
| **Booking Clustering** — Unsupervised segments, post-split `ArrivalDateYear` drop, stability audit | `notebooks/colab_clustering.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/onouh/Machine-Learning/blob/main/notebooks/colab_clustering.ipynb) |

---

## Architecture & Pipeline Overview

```text
City Hotel H2.csv (79,330 rows × 31 cols)
  │
  ├── Strict Booking-Date Chronological Split  (booking_date = arrival_date − LeadTime)
  │     ├── Supervised Checkout Embargo        (checkout_date < cutoff on training rows)
  │     └── Near-Duplicate Stay Grouping       (14-column BOOKING_KEY_COLUMNS, disjoint splits)
  │
  ├── Fold-Local sklearn Pipeline / ColumnTransformer
  │     ├── Imputation, scaling, rarity-folded OneHotEncoding, QuantileClipper
  │     ├── FeatureEngineeringTransformer, FoldSafeTargetEncoder, CausalBookingPaceTransformer
  │     └── Optional PCA / LDA / SelectKBest (strictly inside training folds)
  │
  ├── Tasks (src/hotel_booking/)
  │     ├── regression/runner.py       → ADR (EUR/night); DummyRegressor + linear/tree/GBDT/MLP + OOF ensembles
  │     ├── classification/runner.py   → IsCanceled; DummyClassifier + linear/tree/GBDT/MLP + OOF ensembles
  │     └── clustering/runner.py       → Booking segments; KMeans, GMM, Agglomerative, HDBSCAN, DBSCAN + consensus
  │
  ├── Experiment Tracking & Reporting
  │     ├── MLflow SQLite tracking & nested Optuna trials (experiment/ + tuning/)
  │     ├── Automated leaderboards, split audits, metrics JSON/CSV & diagnostic PNGs
  │     └── Colab artifact bundle exporter (utils/colab.py → Drive + downloadable .zip)
  │
  └── Serving & UI
        ├── Inference CLI (`python main.py infer --list-models`)
        └── Streamlit Workbench (`app.py`, hosted demo: https://city-hotel-ml-workbench.vercel.app)
```

---

## Chronological Split Methodology

1. **Booking-date ordering:** Because `H2.csv` has no explicit booking timestamp, the split reconstructs `booking_date = arrival_date - LeadTime` as split/audit metadata (never passed as a raw feature).
2. **Checkout-date label-availability embargo:** In both **ADR Regression** and **Cancellation Classification**, every training row in the holdout split and every expanding-window CV fold satisfies both `booking_date < cutoff` and `checkout_date < cutoff` (`arrival_date + total_nights < cutoff`). In-flight stays whose final outcomes are unknown at the cutoff are embargoed from training.
3. **Expanding-window CV with burn-in:** `ForwardChainingSplit` evaluates strictly future blocks with a 365-day minimum settled-checkout burn-in (`min_train_checkout_days=365`, falling back cleanly on short synthetic frames). `OptunaTuner._supervised_cv_objective` enforces the same forward-chaining splitter rather than random shuffling.
4. **Near-duplicate group isolation:** `near_duplicate_groups` hashes the 14-column stay key (`BOOKING_KEY_COLUMNS`), and `assert_disjoint_splits` rejects any overlap between training, validation, and holdout sets.
5. **Single-shot holdout & threshold freezing:** Model selection uses CV mean only (`MAE` for regression, `avg_precision` / PR-AUC for classification, unsupervised `composite` score for clustering). Classification decision thresholds are tuned exclusively on out-of-fold training probabilities.

---

## Leakage-Prevention Summary

| Task | Excluded Columns | Fold-Local & Split Guards |
|---|---|---|
| **ADR Regression** | `ADR` (target), `IsCanceled`, `ReservationStatus`, `ReservationStatusDate`, `BookingChanges`, `DaysInWaitingList`, `AssignedRoomType`, `DepositType`, `Company` | Booking-date holdout + checkout embargo; `near_duplicate_groups`; `FeatureEngineeringTransformer`, `CausalBookingPaceTransformer`, `FoldSafeTargetEncoder`, and `LogTargetRegressor` fit inside training folds; fold-local `_ForwardChainingOOFStacking` / `ShrunkL1SimplexBlender`. |
| **Cancellation Classification** | `IsCanceled` (target), `ReservationStatus`, `ReservationStatusDate`, `BookingChanges`, `DaysInWaitingList`, `AssignedRoomType`, `DepositType`, `Company` | Booking-date holdout + checkout embargo; `near_duplicate_groups` aligned across split & CV; per-base-model `Pipeline`s inside `VotingClassifier`, `_ForwardChainingOOFStackingClassifier`, and `_ForwardChainingOOFBlenderClassifier`; OOF-only decision threshold tuning. |
| **Booking Clustering** | `IsCanceled`, `ReservationStatus`, `ReservationStatusDate`, `ADR`, `BookingChanges`, `DaysInWaitingList`, `AssignedRoomType`, `DepositType` (+ `ArrivalDateYear` dropped **post-split**) | Chronological `booking_date` holdout + `near_duplicate_groups`; optional deduplication on `X_train` only; `ArrivalDateYear` removed before fitting unified `Pipeline([preprocessor, PCA])` on `X_train` only; unsupervised-only selection; `CustomerType` used in place of `DepositType` in segment profiles. |

See [docs/leakage_audit.md](docs/leakage_audit.md) for full details and the `H2.csv` day-before-arrival snapshot limitation.

---

## Verified Google Colab Runtime Environment

All benchmark metrics, reports, and figures below were generated end-to-end on Google Colab from commit `8fe3377` (`main`). Full provenance is tracked in [docs/reports/colab_runtime_metadata.json](docs/reports/colab_runtime_metadata.json) and [docs/reports/benchmark_summary.json](docs/reports/benchmark_summary.json).

| Field | Value |
|---|---|
| **Git Commit / Branch** | `8fe3377` (`main`) |
| **Execution Window (UTC)** | `2026-12-26T23:19:53Z` → `2026-12-27T04:10:17Z` (`in_colab: true`) |
| **Accelerator / Compute** | `Tesla T4` (`15360 MiB`, `torch_cuda: true`), `2` vCPU, `12.67 GiB` RAM |
| **Platform / Python** | `Linux-6.6.159+-x86_64-with-glibc2.39`, Python `3.13.18` |
| **Core Libraries** | `scikit-learn 1.6.1`, `lightgbm 4.6.0`, `xgboost 3.4.1`, `catboost 1.2.10`, `optuna 4.9.0`, `mlflow 3.19.0`, `numpy 2.4.6`, `pandas 2.2.3`, `scipy 1.16.3`, `matplotlib 3.10.0` |

---

## Chronological Holdout Benchmark Results

Every number below traces directly to exported artifacts under [`docs/reports/`](docs/reports/) generated on Google Colab from `main` (`8fe3377`). Earlier arrival-date-split reports (which retained `DepositType`) were removed.

| Task | Winning Model | Split (Cutoff / Window) | CV (Selection Metric) | Chronological Holdout Metrics |
|---|---|---|---|---|
| **ADR Regression** (`EUR/night`) | `VotingRegressor` (`LogXGBTE100`, `LogLGBM`, `XGB`, `LogTrendCatBoost`, `LogXGB`) | `n_train=51,411`, `embargoed=11,004`, `n_holdout=15,707` (cutoff `2017-01-11`) | 4-fold MAE: `15.7469 ± 0.9274` · RMSE: `22.5803 ± 1.4808` · R²: `0.6272 ± 0.0648` | **MAE `17.6211`** · **RMSE `24.6543`** · MedAE `12.9569` · **R² `0.6745`** · MAPE `16.20%` · P95 `49.0875` |
| **Cancellation Classification** (`IsCanceled`) | `VotingClassifier` (soft-voting `XGB`, `HistGradientBoosting`, `RandomForest`) | `n_train=52,347`, `embargoed=11,035`, `n_holdout=15,948` (cutoff `2017-01-11`) | 4-fold PR-AUC: `0.6708 ± 0.0228` · ROC-AUC: `0.8336 ± 0.0115` · Brier: `0.1626 ± 0.0183` | **ROC-AUC `0.8657`** · **PR-AUC `0.7759`** · Log-Loss `0.4464` · **Brier `0.1452`** · **ECE `0.0687`** · **F1 `0.6745`** (@ `0.50`) / `0.6379` (@ `0.19`) |
| **Booking Clustering** (unsupervised) | `GaussianMixture` (`k=2`, `ArrivalDateYear` dropped post-split) | `n_train=5,989` (`2014-10-17..2016-12-11`), `n_holdout=2,011` (`2016-12-12..2017-08-30`) | Composite: `0.7717` · Bootstrap ARI: `0.4038` | **Silhouette `0.2343`** · **Davies-Bouldin `1.8003`** · Calinski-Harabasz `547.40` · Sizes `{0: 1,079, 1: 932}` · TVD `0.0966` |

### Baseline & Single-Model Comparisons (Chronological Holdout)

#### ADR Regression (EUR/night)

| Model | Stage | Holdout MAE | Holdout RMSE | Holdout R² | Notes |
|---|---|---:|---:|---:|---|
| **`VotingRegressor`** *(winner)* | Ensemble | **`17.6211`** | **`24.6543`** | **`0.6745`** | **−55.7% MAE** vs `DummyRegressor`, **−14.6%** vs `Ridge` |
| `LogXGBTE100Regressor` *(best single tuned)* | Optimized | `18.1920` | `25.2029` | `0.6598` | CV MAE `15.8248 ± 1.1964` |
| `Ridge` | Baseline | `20.6263` | `27.4682` | `0.5959` | Linear baseline |
| `DummyRegressor` *(median)* | Baseline | `39.8082` | `53.9328` | `-0.5578` | Naive floor |
| *Prior v2 `LogLGBMRegressor` archive* | Optimized | `17.7772` | `24.8977` | `0.6680` | [regression_locked_holdout.json](colab_runs/booking_split_v2_final/reports/regression_locked_holdout.json) |

#### Cancellation Classification (`IsCanceled`)

| Model / Threshold | ROC-AUC | PR-AUC | F1 | Precision | Recall | Accuracy | Bal. Acc | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`VotingClassifier`** *(@ `0.50`)* | **`0.8657`** | **`0.7759`** | **`0.6745`** | `0.7181` | `0.6358` | `0.7878` | `0.7520` | **`0.1452`** | `0.0687` |
| `VotingClassifier` *(@ OOF high-recall `0.19`)* | `0.8657` | `0.7759` | `0.6379` | `0.4744` | `0.9732` | `0.6180` | `0.7017` | `0.1452` | `0.0687` |
| `XGBClassifier` *(best single tuned, CV PR-AUC `0.6669 ± 0.0229`)* | `0.8639` | `0.7699` | `0.642` | `0.478` | `0.975` | `0.624` | `0.707` | `0.1578` | `0.112` |
| `LogisticRegression` *(baseline)* | `0.8054` | `0.6952` | `0.5797` | `0.4161` | `0.9554` | `0.5210` | `0.6234` | `0.1793` | `0.1032` |
| `DummyClassifier` *(prior)* | `0.5000` | `0.3457` | `0.5138` | `0.3457` | `1.0000` | `0.3457` | `0.5000` | `0.2307` | `0.0672` |

#### Interpretable Booking Segment Profiles (`GaussianMixture`, `k=2`)

| Cluster | Segment Profile | Train Size (Share) | Holdout Size (Share) | Mean Lead Time | Week / Weekend Nights | Mean Adults | Prev. Cancels | Special Requests | Top Segment (`Channel` / `Type`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`0`** | **Long-Lead Group / Low-Request Bookings** | `3,792` (`63.32%`) | `1,079` (`53.65%`) | `136.6 d` | `2.06` / `0.71` | `1.78` | `0.136` | `0.00` | `Groups` (`TA/TO` / `Transient`) |
| **`1`** | **Shorter-Lead Online-TA / High-Request Bookings** | `2,197` (`36.68%`) | `932` (`46.35%`) | `104.3 d` | `2.31` / `0.89` | `1.95` | `0.030` | `1.38` | `Online TA` (`TA/TO` / `Transient`) |

*Train metrics: Silhouette `0.2151`, Davies-Bouldin `1.7968`, Calinski-Harabasz `1,516.74`. Holdout metrics: Silhouette `0.2343`, Davies-Bouldin `1.8003`, Calinski-Harabasz `547.40`, size distribution TVD `0.0966`.*

---

## Diagnostic Plots & Audit Artifacts

### ADR Regression

| Predicted vs Actual ADR | Residuals & Error Distribution |
|---|---|
| ![ADR Predicted vs Actual](docs/figures/regression_pred_vs_actual.png) | ![ADR Residuals](docs/figures/regression_residuals.png) |

### Cancellation Classification

| ROC & Precision-Recall Curves | Calibration Curve |
|---|---|
| ![Classification ROC and PR Curves](docs/figures/classification_roc_pr_curves.png) | ![Classification Calibration Curve](docs/figures/classification_calibration_curve.png) |

Additional figure: [classification_confusion_matrix.png](docs/figures/classification_confusion_matrix.png).

### Booking-Segment Clustering

![Clustering Model Comparison](docs/figures/clustering_model_comparison.png)

Additional figures: [clustering_pca_scatter.png](docs/figures/clustering_pca_scatter.png) and [clustering_size_distribution.png](docs/figures/clustering_size_distribution.png).

### Key Audited Reports

- **Unified Summary & Runtime:** [benchmark_summary.json](docs/reports/benchmark_summary.json), [colab_runtime_metadata.json](docs/reports/colab_runtime_metadata.json), [ensemble_breakdown.csv](docs/reports/ensemble_breakdown.csv), [final_recommendation.md](docs/reports/final_recommendation.md)
- **Regression:** [regression_leaderboard.md](docs/reports/regression_leaderboard.md), [regression_holdout_metrics.json](docs/reports/regression_holdout_metrics.json), [regression_holdout_diagnostics.md](docs/reports/regression_holdout_diagnostics.md), [regression_split_audit.json](docs/reports/regression_split_audit.json), [regression_summary.csv](docs/reports/regression_summary.csv)
- **Classification:** [classification_leaderboard.md](docs/reports/classification_leaderboard.md), [classification_holdout_metrics.json](docs/reports/classification_holdout_metrics.json), [classification_split_audit.json](docs/reports/classification_split_audit.json), [classification_summary.csv](docs/reports/classification_summary.csv)
- **Clustering:** [clustering_leaderboard.md](docs/reports/clustering_leaderboard.md), [clustering_holdout_metrics.json](docs/reports/clustering_holdout_metrics.json), [clustering_segments.md](docs/reports/clustering_segments.md), [clustering_segment_profiles.csv](docs/reports/clustering_segment_profiles.csv), [clustering_cluster_stability.csv](docs/reports/clustering_cluster_stability.csv), [clustering_summary.csv](docs/reports/clustering_summary.csv)

---

## Run in Google Colab

1. Click the **Open In Colab** badge above for [`notebooks/colab_full_benchmark.ipynb`](notebooks/colab_full_benchmark.ipynb) (or an individual task notebook).
2. Set the runtime: **`Runtime > Change runtime type > T4 GPU`** (CPU also works for clustering).
3. Click **`Runtime > Run all`**. Every notebook is self-contained:
   - **Cell 1** clones/syncs `https://github.com/onouh/Machine-Learning.git` (`main`) and installs `requirements.txt` + `requirements-colab.txt` (LightGBM, XGBoost, CatBoost).
   - **Cell 2** logs Colab hardware and software metadata (`python_version`, CPU count, RAM GiB, GPU, package versions) into `colab_runtime_metadata.json`.
   - **Cell 3** automatically loads and schema-validates `H2.csv` (79,330 rows × 31 columns) using a 4-tier resolver: existing `data/raw/H2.csv` → optional Google Drive (`/content/drive/MyDrive/hotel_booking/H2.csv`) → pinned public TidyTuesday mirror of António et al. (2019) → Colab file upload prompt.
   - **Cell 4** runs the hardened chronological pipeline(s) and exports JSON/CSV metrics plus diagnostic PNG plots.
   - **Cell 5** displays summary JSON and plots, syncs outputs to Google Drive (`/content/drive/MyDrive/hotel_booking_runs/<run_name>/`) when mounted, and downloads the self-contained `.zip` archive (`colab_benchmark_artifacts.zip` or task-specific archive) so nothing is lost when Colab disconnects.

### Where Outputs Are Saved

- **Committed Reference Artifacts:** [`docs/reports/`](docs/reports/) (metrics JSON/CSV, leaderboards, split audits) and [`docs/figures/`](docs/figures/) (8 diagnostic PNG plots).
- **Inside Google Drive (when mounted):** `/content/drive/MyDrive/hotel_booking_runs/main_benchmark/` (`reports/`, `figures/`, `colab_runtime_metadata.json`, `colab_benchmark_artifacts.zip`).
- **Downloadable Archive:** `benchmark_summary.json`, `regression_holdout_metrics.json`, `classification_holdout_metrics.json`, `clustering_holdout_metrics.json`, split audit JSON/CSVs, `clustering_segment_profiles.csv`, `clustering_cluster_stability.csv`, and all diagnostic PNG charts.

---

## Repository Layout

- `notebooks/` — Self-contained Google Colab notebooks (`colab_full_benchmark.ipynb`, `colab_regression.ipynb`, `colab_classification.ipynb`, `colab_clustering.ipynb`).
- `colab_*.py` — Colab-compatible CLI launchers for each task and the unified benchmark suite.
- `src/hotel_booking/` — Core modules (`preprocessing/`, `regression/`, `classification/`, `clustering/`, `tuning/`, `experiment/`, `reporting/`, `serving/`, `ui/`, `utils/colab.py`).
- `docs/reports/` — Verified Colab metrics JSON/CSV, leaderboards, split audits, segment profiles, runtime metadata, and `dataset_profile.json`.
- `docs/figures/` — 8 verified diagnostic PNG plots generated on Google Colab.
- `colab_runs/` — Archived prior Colab v2 regression reference (`booking_split_v2_cv/`, `booking_split_v2_final/`).
- `docs/` — Leakage audit, data dictionary, experiment protocol, and workbench guide.
- `tests/` — Automated tests using synthetic data (verified via GitHub Actions CI).
- `main.py` & `app.py` — Inference/validation CLI and Streamlit workbench.

## Data Citation

Nuno António, Ana de Almeida, and Luís Nunes. “Hotel booking demand datasets.” *Data in Brief*, Volume 22, 2019, pp. 41–49. <https://pmc.ncbi.nlm.nih.gov/articles/PMC6297060/>.
