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
streamlit run app.py               # analysis UI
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

## Promoted ADR Regression Benchmark (`exp0_baseline` → `exp1_final_promoted`)

The consolidated leak-free ADR regression pipeline lives in
`src/hotel_booking/regression/runner.py` (with clean exports in
`src/hotel_booking/regression/__init__.py`). It evaluates 19 baseline models —
including linear/SVR baselines, tree ensembles, promoted Log-Duan
(`LogTargetRegressor`) and Huber-detrended (`DetrendedGBDTRegressor`) GBDT
wrappers, and the `MLPRegressor` neural baseline (kept in the baseline/candidate
catalog with fold-local `RobustScaler`/`StandardScaler` preprocessing and
inner-fold early stopping, and intentionally excluded from champion ensemble
pools `PROMOTED_POOL_B_NAMES` and `PROMOTED_POOL_C_NAMES`) — followed by
Optuna tuning and balanced voting/blending ensembles under the strict
chronological holdout (`2017-04-27..2017-08-31`) and 5-fold forward-chaining,
near-duplicate group-disjoint CV protocol (`78,122` rows; `62,430` train /
`15,692` holdout).

- **Rank #1 CV:** `TrimmedMeanVotingRegressor` (`Pool C`: `LogXGBRegressor`,
  `LogXGBTE100Regressor`, `LogLGBMRegressor`, `DetrendedLGBMRegressor`,
  `DetrendedXGBRegressor`) — CV MAE **`13.9865 ± 2.2787`** (`-0.4283` vs. `exp0`
  `14.4148`), Holdout MAE **`15.9135`** (`-0.7562` vs. `exp0` `16.6697`).
- **Recommended Deployment Artifact (Best CV Stability & Holdout Generalization):**
  `MedianVotingRegressor` (`Pool B`: `Pool C` + `DetrendedXGBPHubRegressor`) —
  CV MAE **`14.0042 ± 2.0917`** (`-0.3475` CV std vs. `exp0` `2.4392`), Holdout
  MAE **`15.4493`** (`-1.2204` vs. `exp0`), Holdout RMSE **`21.968`**,
  R² **`0.6866`**, P95 **`43.518`**.
- **Notable Single Models:** `LogXGBRegressor` (best single CV MAE
  `14.3803 ± 2.2669`), `DetrendedLGBMRegressor` (`14.7114 ± 1.8684`, Holdout
  `15.7437`), `DetrendedXGBPHubRegressor` (best single Holdout MAE `14.4823`,
  R² `0.7225`), and `MLPRegressor` (neural baseline retained in `runner.py`, CV
  MAE `19.2853 ± 2.6467`, Holdout MAE `18.0453`, R² `0.6336`).

Verified benchmark artifacts are preserved in `colab_runs/exp0_baseline/reports/`
and `colab_runs/exp1_final_promoted/reports/` (Colab Drive path:
`/content/drive/MyDrive/hotel_booking_runs/exp1_final_promoted`):

```bash
python colab_regression.py --stage all --n-trials 20 \
    --data-path /content/drive/MyDrive/hotel_booking/H2.csv \
    --output-root /content/drive/MyDrive/hotel_booking_runs/exp1_final_promoted
```

*(Note: `colab_runs/exp1_final_promoted/run.log` records `n_trials=3` for the
Colab T4 run that generated the locked `exp1_final_promoted` benchmark reports.)*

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
