# City Hotel Booking — Machine Learning

Python project that works with the City Hotel H2 booking dataset. It plans to predict the average daily rate (ADR), classify cancellations and group bookings into clusters.

## What works now

- `python main.py validate` — checks the expected columns and cancellation labels.
- `python main.py analyze` — prints a short data profile.
- `streamlit run app.py` — opens an analysis page with data loading, schema checks and basic profiling.

The model training and prediction parts are not built yet.

## Planned

- ADR regression, cancellation classification and booking clustering.
- PCA and LDA comparison, hyperparameter tuning and saved inference pipelines.
- Command line and Streamlit pages for predictions.

## Setup

1. Use Python 3.10 or newer.
2. Put the dataset file at `data/raw/H2.csv`.
3. Install the packages: `pip install -r requirements.txt` (or with uv: `uv venv` then `uv pip install -r requirements.txt`).
4. Run the checks: `pytest` and `ruff check src tests main.py app.py`.

## Layout

- `src/hotel_booking/` — data, task, evaluation and inference modules.
- `main.py` — command line. `app.py` — Streamlit page.
- `docs/` — data dictionary, experiment plan and leakage audit.
- `tests/` — small automated checks that use synthetic data.

## Data source

Nuno António, Ana de Almeida and Luís Nunes, “Hotel booking demand datasets”, Data in Brief 22 (2019), 41–49.
