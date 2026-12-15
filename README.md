# City Hotel Booking Machine Learning

A reproducible Python project for the City Hotel H2 booking dataset. It provides
three ML modes over one shared workflow — ADR regression, cancellation
classification, and booking-level clustering — with leakage-free preprocessing,
Optuna tuning, ensembles/consensus, MLflow tracking, leaderboards, a CLI, and a
Streamlit analysis interface.

Track progress in [MEMORY.md](MEMORY.md) and durable decisions in [TASK.md](TASK.md).

## Requirements

- Python 3.14 or newer (see `pyproject.toml`).
- The assignment's City Hotel `H2.csv` dataset, placed locally at `data/raw/H2.csv`.
- Git for the required repository history and collaboration workflow.

## Setup

Create and activate a virtual environment, then install the project and development checks:

```bash
uv venv --python 3.15 .venv
source .venv/bin/activate  # Windows PowerShell: .venv\\Scripts\\Activate.ps1
uv pip install --python .venv/bin/python -r requirements.txt
```

`mlflow`, `optuna` and `scipy` are installed above because the pipeline needs
them. The boosted-tree families (`xgboost`, `lightgbm`, `catboost`) are an
optional extra — install them to reproduce the full leaderboards, which include
those models:

```bash
uv pip install --python .venv/bin/python -e '.[boosting]'
```

See [data/README.md](data/README.md) for dataset provenance and placement. Raw data,
processed data, generated outputs, and fitted model artifacts are ignored by
Git by default.

## Streamlit workbench

[Open the hosted workbench](https://city-hotel-ml-workbench.vercel.app)
to explore tracked reports and aggregate dataset statistics. Hosted predictions
use labeled demo rules. Use synthetic bookings only. The hosted app excludes
the raw H2 data, trained models, filesystem inputs and local logging.

For trained inference, run the app locally from the repository root with the
Python environment active.

```bash
npm ci --ignore-scripts  # optional canvas engine, also used by the full test suite
streamlit run app.py --server.address 127.0.0.1
```

The Python-only app uses a fallback loading indicator. Keep the workbench local
and load only trusted model directories. The app reads local CSV files and
deserializes fitted pipelines.

- **Rankings & Leaderboard** shows filtered cross-validation and holdout scores.
  Choose **Predict with leader** or **Compare top 3** when matching models are
  available. Expand **Full Leaderboard** to sort runs and export the filtered CSV.
- **Reports & Diagnostics** shows split dates, grouping, task-specific plots and
  downloadable reports. Clustering currently supports analysis only.
- **Live Inference** estimates ADR or cancellation risk from a guided form, JSON
  or **Batch CSV**. Download the template for your selected models, replace the
  examples with up to 100 bookings (UTF-8 CSV, 2 MB maximum) and fix any row
  errors before scoring. The export has one result per booking and model, with
  booking numbers starting at 1. Only the single-booking log button writes
  inputs and predictions to `outputs/live_inference_log.jsonl`.
- **Dataset Health & EDA** profiles the local H2 file, including cancellations,
  duplicate rows and missing values, and displays saved EDA figures.

If no fitted models are available, Live Inference uses labeled demo predictions.
Tracked reports remain available independently. Use **Artifact & demo settings**
to preview sample reports or choose a different artifact folder.

### Deploy the hosted workbench

Run these commands from the repository root. The preparation step copies only
the UI, its Python dependencies from this repository, and aggregate reports
into the ignored deployment bundle. Vercel installs Streamlit and pandas
separately using `deploy/vercel/requirements.txt`.

```bash
python scripts/prepare_vercel.py
vercel deploy --cwd deploy/vercel
```

The ASGI entry point in `deploy/vercel/api/workbench.py` sets hosted mode.
Deploy only the prepared directory. A fresh checkout needs the preparation
step before deployment.

## Commands

All modelling goes through one unified pipeline. The `--task` (alias `--mode`)
value is the model selection and decides which pipeline runs.

```bash
# Run one mode (classification | regression | clustering)
python main.py run --task regression --n-trials 20

# Run all three modes in sequence
python main.py run --task all

# Useful switches
python main.py run --task classification --data /path/to/H2.csv --no-ensemble
python main.py run --task clustering --seed 7 --output-dir outputs --report-dir docs/reports

# Visualise the dataset (writes PNGs + a column summary)
python main.py eda --data data/raw/H2.csv --out outputs/eda

# Regenerate a leaderboard from the MLflow store
python main.py leaderboard regression

# Verify the MLflow tracking store is reachable
python main.py verify
```

Each mode runs the same stages: deterministic split, baseline sweep, Optuna tuning,
optional ensemble/consensus, and tracked reports under `docs/reports/`.

### MLflow tracking store

Every run logs to a local SQLite store by default — no server required:

- Tracking URI: `sqlite:///mlflow.db` (repository root)
- Artifacts: `mlartifacts/` (repository root)
- Experiments: one per mode (`hotel-booking-classification`, `-regression`,
  `-clustering`)

Override with `MLFLOW_TRACKING_URI` / `MLFLOW_ARTIFACT_ROOT` or the CLI's
`--uri` / `--artifact-root` flags. Initialize the store and experiments, then
open the UI:

```bash
python scripts/init_mlflow.py
mlflow ui --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlartifacts
# then open http://127.0.0.1:5000
```

### MLflow tracing

To send workflow traces and model runs to the configured local MLflow experiment,
export these settings before running the CLI:

```bash
export MLFLOW_TRACKING_URI=http://127.0.0.1:5001
export MLFLOW_EXPERIMENT_ID=1
python main.py run --task regression --n-trials 20
```

Open the experiment's **Traces** tab to see one trace per task, including the
major training stages. Trace inputs and outputs summarize the workflow without
recording booking rows or fitted models. When `MLFLOW_EXPERIMENT_ID` is unset,
the CLI uses the existing per-task model-run experiments and skips tracing.

Read-only data commands:

```bash
python main.py validate            # schema and IsCanceled label checks
python main.py analyze             # compact JSON data profile
python main.py eda                 # EDA figures + column summary -> outputs/eda/
python scripts/clean_data.py       # writes data/processed/H2_cleaned.csv
```

## Project organization

- `src/hotel_booking/pipeline.py`: unified dispatcher that selects the
  classification, regression, or clustering pipeline from the task name.
- `src/hotel_booking/cli.py`: thin CLI over the pipeline and analysis services.
- `src/hotel_booking/{classification,regression,clustering}/runner.py`: the three
  task pipelines (baseline → tuned → ensemble → report).
- `src/hotel_booking/data/`: loading, schema validation, profiling, and the EDA report.
- `src/hotel_booking/preprocessing/`: leakage-free preprocessors and splitters.
- `src/hotel_booking/experiment/`: MLflow tracker, run schema, reproducibility.
- `src/hotel_booking/tuning/`: Optuna tuning wrapper with nested run logging.
- `src/hotel_booking/reporting/`: leaderboard + summary table generation.
- `src/hotel_booking/services/`: shared services used by the CLI and app.
- `src/hotel_booking/utils/`: project-root paths, centralized MLflow helpers,
  and the seed-sensitivity sweep.
- `main.py` / `app.py`: CLI entry point and Streamlit presentation layer.
- `scripts/`: one-off data-cleaning script (not part of the package).
- `notebooks/`: optional exploratory work; notebooks are not the submitted solution.
- `docs/`: data dictionary, experiment protocol, leakage audit, and reports.
- `tests/`: lightweight, deterministic automated checks using synthetic data.
- `data/`, `artifacts/`, `outputs/`: local or generated files, ignored by default.

## Reports

Tracked experiment write-ups live in `docs/reports/`:

- [Classification report](docs/reports/classification_report.md) +
  [leaderboard](docs/reports/classification_leaderboard.md)
- [ADR regression report](docs/reports/regression_report.md) +
  [leaderboard](docs/reports/regression_leaderboard.md)
- [Clustering report](docs/reports/clustering_report.md) +
  [leaderboard](docs/reports/clustering_leaderboard.md) and
  [segment profiles](docs/reports/clustering_segments.md)
- [Ensemble membership](docs/reports/ensemble_breakdown.csv)
- [Final recommendation per mode](docs/reports/final_recommendation.md)

All of these are generated from the same MLflow run store. Each one states the
primary metric and the split protocol its numbers were produced under, and none
of them are edited by hand. The pre-fix versions of the narrative reports are
kept, labelled, in `outputs/quarantine/legacy_docs/`.

## Clean Booking-Date ADR Regression Benchmark (`v1` → `v2`)

The leak-remediated ADR regression pipeline lives in
`src/hotel_booking/regression/runner.py` (with clean exports in
`src/hotel_booking/regression/__init__.py`). It permanently excludes `DepositType`
and all post-booking columns (`22` raw booking-time inputs, `78,122` rows with
`ADR > 0`) and enforces a strict **booking-date holdout with checkout
label-availability embargo**:

- **Fixed Sealed Holdout Protocol (`booking_date >= 2017-01-11`):**
  - Chronological cutoff `2017-01-11` over `78,122` rows (`62,415` pre-cutoff;
    `11,004` embargoed stays with `checkout_date >= 2017-01-11` excluded from
    training labels; **`51,411`** post-embargo train rows
    [`2014-10-17..2017-01-09`, checkout `2015-07-03..2017-01-10`]; **`15,707`**
    holdout rows [`2017-01-11..2017-08-30`, checkout `2017-01-12..2017-09-11`]),
    disjoint across both exact duplicates and `near_duplicate_booking_key`.
- **v2 Improvements Over v1 (`v2`, strict zero-leakage):**
  1. **12-Month Seasonality Burn-In CV (`ForwardChainingSplit`, `min_train_checkout_days=365`, `n_splits=4`)**:
     Places Fold 1 cutoff at `2016-07-04` (`30,971`–`44,055` post-embargo train
     rows per fold; `366`–`478` days checkout span per fold), eliminating v1 Fold 1's
     21-day summer starvation (`957` rows).
  2. **100% Causal On-the-Books Booking Pace (`CausalBookingPaceTransformer`)**:
     Computes 10 gross booking-pace / pickup-velocity features (`otb_*`) strictly
     from prior bookings created on `booking_date_other < booking_date_row` with
     zero target (`ADR`) or cancellation (`IsCanceled`) usage.
  3. **Exponential Recency Weighting (`compute_recency_weights`, `365d` half-life)**:
     Fits models with recency decay strictly inside `fit()` while scoring
     validation and holdout ground-truth EUR MAE unweighted.
  4. **Expanded Log-Target & L1/Huber Tuning (`--n-trials 30 --tune-top-k 7`)**:
     Enables Optuna search over log-target GBDTs (`LogLGBMRegressor`,
     `LogXGBTE100Regressor`, `LogXGBRegressor`) alongside `ExtraTreesRegressor`,
     `CatBoostRegressor`, `LGBMRegressor`, `HistGradientBoostingRegressor`, and `XGBRegressor`.

### Three-Way Progression Summary (`H2.csv` ADR Regression)

| Benchmark Iteration | Split & Embargo Protocol | Locked Champion (CV #1) | CV MAE (mean ± std) | Sealed Holdout MAE | Holdout MedAE | Holdout RMSE | Holdout R² | Holdout P95 | Holdout Max |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Legacy Arrival-Date (Superseded, Leaked)** | Arrival-date `2017-04-27` (retained `DepositType`, 72.4% pre-cutoff overlap, 221 in-flight stays) | `TrimmedMeanVotingRegressor` | `13.9865 ± 2.2787` | `15.9135` | — | — | — | — | — |
| **Clean Booking-Date v1 (Baseline)** | Booking-date `2017-01-11` + checkout embargo (5-fold CV, 3 trials, 22 raw features) | `XGBRegressor` (`optimized`) | `21.1728 ± 4.2785` | `21.7820` | `17.2774` | `29.1074` | `0.5463` | `59.0239` | `398.8459` |
| **Clean Booking-Date v2 (Improved)** | Booking-date `2017-01-11` + checkout embargo (4-fold `365d` burn-in CV, 30 trials, OTB + `365d` recency) | **`LogLGBMRegressor`** (`optimized`) | **`15.8653 ± 0.9039`** | **`17.7772`** | **`12.8624`** | **`24.8977`** | **`0.6680`** | **`50.0364`** | **`383.4751`** |
| **Delta (v2 vs. v1 Clean Baseline)** | Identical `51,411` train / `15,707` holdout population | — | **`-5.3075` (`-25.1%`)** | **`-4.0048` (`-18.4%`)** | **`-4.4150` (`-25.6%`)** | **`-4.2097` (`-14.5%`)** | **`+0.1217`** | **`-8.9875` (`-15.2%`)** | **`-15.3708`** |

### Phase A1 CV-Only Ablation Ladder (`booking_split_v2_ablation`, Holdout Sealed)

Every v2 lever was first tested strictly on the 4-fold 365-day burn-in CV (`--cv-only`,
holdout sealed) before running Phase A2:

| Rung | Configuration | `XGBRegressor` CV MAE ± std | `LGBMRegressor` CV MAE ± std | Decision & Findings |
|---|---|---:|---:|---|
| `0a_v1_l2_baseline` | 22 raw features (L2 objective) on 4-fold burn-in CV | `18.9854 ± 3.7591` | `20.1356 ± 3.3822` | Baseline under burn-in alone (`-2.19` vs v1 5-fold XGB) |
| `0b_v1_l1_baseline` | 22 raw features (L1 objective) on 4-fold burn-in CV | `19.0881 ± 3.7120` | `19.1024 ± 2.8004` | L1 cuts LGBM burn-in baseline by `-1.03` MAE |
| `1_plus_otb` | `+ CausalBookingPaceTransformer` (strict `< b` gross OTB) | **`17.8602 ± 2.1830`** | **`18.0226 ± 1.5895`** | **Kept (`--use-otb`)** — `-1.23` XGB / `-1.08` LGBM MAE, std nearly halved |
| `2_plus_season_priors` | `+ SettledSeasonPriorTransformer` (with OTB) | `18.2880 ± 2.8572` | `19.2311 ± 3.1972` | **Pruned (`--no-use-season-priors`)** — un-detrended 2015–16 anchors degraded Fold 1 (`+5.8` MAE) |
| `3a_clean_log_trend` | `LogTrendDetrendedRegressor` (OTB-only, Stage-2 L1) | `19.3448 ± 1.4966` (`LogTrendXGB`) | `18.6543 ± 0.7690` (`LogTrendLGBM`) | Kept as baseline family only; direct `LogLGBMRegressor` (`16.354`) outperformed |
| `3b_clean_recency_365d` | `+ compute_recency_weights` (`365d` half-life, OTB-only) | **`17.5639 ± 2.7498`** | **`17.4989 ± 1.5142`** | **Kept (`--recency-half-life 365`)** — improved both XGB (`-0.30`) and LGBM (`-0.52`) |
| `4_pseudohuber` / `4_clean_huber_lgbm` | Huber (`alpha=15.0`, LGBM) vs XGB `reg:pseudohubererror` | `4105.6888 ± 531.5056` *(diverged)* | **`17.3698 ± 2.1525`** *(LGBM Huber)* | **Pruned XGB `reg:pseudohubererror`** from codebase; **kept LGBM `huber` + `regression_l1`** |

### Phase A2 CV-Only Benchmark → Phase B Single-Shot Holdout (`booking_split_v2_cv` → `booking_split_v2_final`)

| Rank (CV) | Stage | Model | 4-Fold Burn-In CV MAE (mean ± std) | CV RMSE | CV R² | Sealed Holdout (Single-Shot) |
|---:|---|---|---:|---:|---:|---|
| **1 (Locked Winner)** | `optimized` | **`LogLGBMRegressor`** | **`15.8653 ± 0.9039`** | `23.2144` | `0.6072` | **MAE `17.7772`**, RMSE `24.8977`, MedAE `12.8624`, R² `0.6680`, P95 `50.0364` |
| 2 | `ensemble` | `TrimmedMeanVotingRegressor` | `16.1666 ± 1.0555` | `23.5827` | `0.5966` | *Sealed (not evaluated)* |
| 3 | `ensemble` | `VotingRegressor` | `16.1793 ± 1.0235` | `23.4944` | `0.5993` | *Sealed (not evaluated)* |
| 4 | `ensemble` | `MedianVotingRegressor` | `16.2224 ± 1.0668` | `23.6788` | `0.5937` | *Sealed (not evaluated)* |
| 5 | `baseline` | `LogLGBMRegressor` | `16.3540 ± 1.0796` | `23.7136` | `0.5902` | *Sealed (not evaluated)* |
| 6 | `ensemble` | `WeightedBlending` | `16.3743 ± 1.0241` | `23.5796` | `0.5954` | *Sealed (not evaluated)* |

- **Promoted v2 Deployment Artifact (Strictly CV-Governed):** `LogLGBMRegressor`
  (`optimized` stage, Phase A2 run `1585f28f780a42d790dbbee49c5ddb15`, locked
  holdout run `20430234979b4094848d273d5126ceb5`) — selected solely by Rank #1
  CV MAE (`15.8653 ± 0.9039`, RMSE `23.2144`, R² `0.6072`) without any holdout-based
  tuning or override.
- **Honest Holdout Provenance:** Phase A1 (`booking_split_v2_ablation`) and Phase A2
  (`booking_split_v2_cv`, `36` promoted runs) executed strictly with `--cv-only`
  (`0` holdout evaluations). The `v2` candidate was locked solely from Phase A2 CV
  rankings and evaluated **once** in Phase B (`booking_split_v2_final`) on the
  `2017-01-11` booking-date holdout (`n=15,707`)—the same split previously
  evaluated once by the v1 baseline benchmark (`XGBRegressor`, `21.7820` MAE) and
  never inspected during feature, burn-in, hyperparameter, or model selection.
- **v1 Clean Baseline Artifact (Historical Reference):** `XGBRegressor` (`optimized`
  stage, run `dbb0a765a0ac437a999249e8f45f611a`, locked holdout run
  `2fdb3f57d3da4423915f19cee0cb271c`) preserved in `colab_runs/booking_split_clean_cv/reports/`
  and `colab_runs/booking_split_clean_final/reports/`.

Verified v2 artifacts from the Google Colab Tesla T4 runs are preserved in
`colab_runs/booking_split_v2_ablation/`, `colab_runs/booking_split_v2_cv/reports/`,
and `colab_runs/booking_split_v2_final/reports/`:

```bash
# Phase A1 — CV-Only Ablation Ladder (Holdout Sealed)
python scripts/cv_ablation_v2.py --data-path data/raw/H2.csv \
    --output-dir colab_runs/booking_split_v2_ablation

# Phase A2 — CV-Only Selection (30 Optuna Trials, 4-Fold 365d Burn-In, Holdout Sealed)
python colab_regression.py --stage all --n-trials 30 --n-splits 4 \
    --min-train-checkout-days 365 --tune-top-k 7 --timeout 600 --cv-only --resume \
    --no-sensitivity --use-otb --no-use-season-priors --recency-half-life 365 \
    --data-path data/raw/H2.csv --output-root colab_runs/booking_split_v2_cv

# Phase B — Single-Shot Locked Holdout Evaluation (CV #1 Winner Only)
python colab_regression.py --locked-model LogLGBMRegressor \
    --locked-artifact <phase_a2_rank1_joblib> \
    --locked-cv-mae 15.865344972735855 --locked-cv-std 0.9038994693257971 \
    --n-splits 4 --min-train-checkout-days 365 --use-otb --no-use-season-priors \
    --recency-half-life 365 --data-path data/raw/H2.csv \
    --output-root colab_runs/booking_split_v2_final
```

### Dataset Scope & Limitations

While `DepositType` is permanently excluded and strict booking-date splits with
checkout label-availability embargoes (`checkout_date < cutoff`) are enforced,
`H2.csv` (António et al., 2019) captures **day-before-arrival PMS snapshots**
rather than immutable booking-creation snapshots. Consequently, retained
reservation attributes such as `ReservedRoomType`, `Meal`, `Adults`,
`Children`, and `Babies` may still reflect pre-arrival amendments made between
booking creation and arrival (and similarly, the gross OTB ledger aggregates those
snapshot room types and arrival dates across bookings created strictly before
`booking_date`). This benchmark should therefore be interpreted as *a
booking-creation ADR approximation bounded by `H2.csv` snapshot semantics*.

### Legacy Arrival-Date Split (Superseded)

> **Superseded:** Historical `exp0_baseline` / `exp1_final_promoted` runs
> (`colab_runs/exp0_baseline/reports/`, `colab_runs/exp1_final_promoted/reports/`)
> retained `DepositType`, split on `arrival_date` (`2017-04-27..2017-08-31`,
> allowing 72.4% of holdout bookings to predate the cutoff and 221 in-flight
> training stays to check out on/after the cutoff), and reported CV MAE
> `13.9865 ± 2.2787` / holdout MAE `15.9135` (`TrimmedMeanVotingRegressor`,
> with a holdout-based override recommending `MedianVotingRegressor` at
> `15.4493`). Those figures are retained only as historical reference and are
> superseded by the clean booking-date benchmark above.

## Reproducibility and leakage

The workflow splits data before fitting preprocessing, feature selection,
dimensionality reduction, or tuning. The final supervised test set is never used
for model selection. See the [leakage audit](docs/leakage_audit.md) for
task-specific feature timing and leakage decisions.

## Development checks

```bash
pytest
ruff check src tests main.py app.py
```

GitHub Actions runs focused tests and lint on pull requests; it does not download
the dataset or run expensive model searches.

## GitHub collaboration

All project work should be made in the team GitHub repository using each student's
own account and meaningful incremental commits. Use short-lived branches and pull
requests into `main`. The repository owner must configure GitHub branch protection
separately to require pull requests, one approval, resolved review conversations,
and the named passing CI checks. See [TASK.md](TASK.md) for the project checklist.

For each milestone submission, record the repository URL and submitted commit SHA
here. The team and repository URL have not yet been supplied.

## Dataset citation

Nuno António, Ana de Almeida, and Luís Nunes. “Hotel booking demand datasets.”
*Data in Brief*, Volume 22, 2019, pp. 41–49.
<https://pmc.ncbi.nlm.nih.gov/articles/PMC6297060/>.
