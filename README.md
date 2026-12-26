# City Hotel Booking — Applied Machine Learning

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/onouh/Machine-Learning/blob/main/notebooks/colab_full_benchmark.ipynb)

Production-structured, leakage-hardened Python ML suite for the **City Hotel (`H2.csv`)** booking demand dataset (António et al., 2019 — 79,330 bookings, 31 columns). Covers **ADR Regression**, **Cancellation Classification (`IsCanceled`)**, **Booking-Segment Clustering**, a **shared inference layer & CLI**, and an interactive **Streamlit workbench**.

All model training, hyperparameter tuning, cross-validation, clustering, and evaluation runs are designed to execute cleanly and reproducibly on **Google Colab** (zero local training runs required).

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

## Chronological Holdout Benchmark Results

> **Strict provenance policy:** Only numbers directly exported from executed **Google Colab** runs on the clean booking-date split are shown below. Earlier arrival-date-split reports (which retained `DepositType`) have been removed from `docs/reports/`.

| Task | Model | Status / Provenance | Primary Holdout Metrics | Runtime / Environment |
|---|---|---|---|---|
| **ADR Regression** (prior v2 Colab reference) | `LogLGBMRegressor` (tuned, OTB + 365d recency) | **Prior v2 Colab T4 run** ([regression_locked_holdout.json](colab_runs/booking_split_v2_final/reports/regression_locked_holdout.json), run `20430234979b4094848d273d5126ceb5`, `n_train=51,411`, `n_holdout=15,707`, cutoff `2017-01-11`) — *awaiting consolidated `main` re-run with `DummyRegressor` baseline & plots* | CV MAE: `15.8653 ± 0.9039` · Holdout MAE: **`17.7772`** · RMSE: **`24.8977`** · MedAE: `12.8624` · R²: **`0.6680`** · P95: `50.0364` | Python `3.13.18` · Tesla T4 GPU · 2 vCPU |
| **ADR Regression** (consolidated `main`) | *Pending Colab run* | Run [`colab_full_benchmark.ipynb`](notebooks/colab_full_benchmark.ipynb) (or [`colab_regression.ipynb`](notebooks/colab_regression.ipynb)) | MAE, RMSE, R², MedAE, `DummyRegressor` & `Ridge` baselines *(pending Colab export)* | Pending Google Colab |
| **Cancellation Classification** (`IsCanceled`) | *Pending Colab run* | Run [`colab_full_benchmark.ipynb`](notebooks/colab_full_benchmark.ipynb) (or [`colab_classification.ipynb`](notebooks/colab_classification.ipynb)) | ROC-AUC, PR-AUC, F1, Brier, ECE, `DummyClassifier` baseline *(pending Colab export)* | Pending Google Colab |
| **Booking Clustering** (unsupervised) | *Pending Colab run* | Run [`colab_full_benchmark.ipynb`](notebooks/colab_full_benchmark.ipynb) (or [`colab_clustering.ipynb`](notebooks/colab_clustering.ipynb)) | Train & Holdout Silhouette, Davies-Bouldin, cluster sizes, segment profiles *(pending Colab export)* | Pending Google Colab |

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

- **Inside Google Drive (when mounted):** `/content/drive/MyDrive/hotel_booking_runs/main_benchmark/` (`reports/`, `figures/`, `colab_runtime_metadata.json`, `colab_benchmark_artifacts.zip`).
- **Downloadable Archive:** `benchmark_summary.json`, `regression_holdout_metrics.json`, `classification_holdout_metrics.json`, `clustering_holdout_metrics.json`, split audit JSON/CSVs, `clustering_segment_profiles.csv`, `clustering_cluster_stability.csv`, and all diagnostic PNG charts.

---

## Repository Layout

- `notebooks/` — Self-contained Google Colab notebooks (`colab_full_benchmark.ipynb`, `colab_regression.ipynb`, `colab_classification.ipynb`, `colab_clustering.ipynb`).
- `colab_*.py` — Colab-compatible CLI launchers for each task and the unified benchmark suite.
- `src/hotel_booking/` — Core modules (`preprocessing/`, `regression/`, `classification/`, `clustering/`, `tuning/`, `experiment/`, `reporting/`, `serving/`, `ui/`, `utils/colab.py`).
- `colab_runs/` — Archived Colab run outputs (`booking_split_v2_cv/`, `booking_split_v2_final/`).
- `docs/` — Leakage audit, data dictionary, experiment protocol, workbench guide, and `docs/reports/dataset_profile.json`.
- `tests/` — Automated tests using synthetic data (verified via GitHub Actions CI).
- `main.py` & `app.py` — Inference/validation CLI and Streamlit workbench.

## Data Citation

Nuno António, Ana de Almeida, and Luís Nunes. “Hotel booking demand datasets.” *Data in Brief*, Volume 22, 2019, pp. 41–49. <https://pmc.ncbi.nlm.nih.gov/articles/PMC6297060/>.
