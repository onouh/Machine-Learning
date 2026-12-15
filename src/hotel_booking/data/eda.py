"""Exploratory data analysis (EDA) report for the City Hotel H2 dataset.

Produces a small, reviewable set of figures plus a per-column summary table::

    python main.py eda --data data/raw/H2.csv --out outputs/eda

Every figure is skipped (rather than failing) when the columns it needs are
absent, so the report also works on partial datasets.

.. warning::
   These are **full-population diagnostics** (audit M11). They include rows the
   models exclude — ``ADR = 0`` complimentary stays, and the leakage columns
   (``ReservationStatus``, ``ReservationStatusDate``, ...). They describe the
   raw export, not the analysis population. Every table written here carries a
   ``population`` column saying so; do not cite these figures as evidence about
   the modelling sample without recomputing them on that sample.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype

from hotel_booking.data.load import load_dataset
from hotel_booking.data.validate import validate_schema
from hotel_booking.utils.paths import default_data_path, default_output_dir

TARGET = "IsCanceled"
DPI = 140
MONTHS = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _save(fig: plt.Figure, path: Path) -> Path:
    """Tighten the layout, write the PNG, and release the figure."""
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path


def _numeric_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Return numeric columns as plain ``float64`` (nullable dtypes -> NaN)."""
    return frame.select_dtypes(include="number").astype("float64")


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def missing_values_figure(frame: pd.DataFrame, path: Path) -> Path:
    """Horizontal bars of the percentage of missing rows per column."""
    missing = frame.isna().mean().mul(100.0).sort_values(ascending=False)
    missing = missing[missing > 0]

    fig, ax = plt.subplots(figsize=(8, max(3.0, 0.3 * len(missing) + 1.5)))
    if missing.empty:
        # A blank axis is clearer than an empty chart.
        ax.axis("off")
        ax.text(0.5, 0.5, "No missing values in the dataset", ha="center", va="center")
    else:
        values = missing.values[::-1]
        ax.barh(missing.index[::-1], values, color="#c0392b")
        ax.set_xlabel("% of rows missing")
        for position, value in enumerate(values):
            # Avoid printing a non-zero share (e.g. 4 of 79,330 rows) as "0.0%".
            label = f"{value:.1f}%" if value >= 0.1 else "<0.1%"
            ax.text(value, position, f" {label}", va="center", fontsize=8)
    ax.set_title("Missing values by column")
    return _save(fig, path)


def target_balance_figure(frame: pd.DataFrame, path: Path) -> Path | None:
    """Bar chart of the IsCanceled class counts and shares."""
    if TARGET not in frame:
        return None

    counts = frame[TARGET].value_counts().sort_index()
    total = max(int(counts.sum()), 1)
    labels = ["Not canceled", "Canceled"]

    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(labels[: len(counts)], counts.values, color=["#2e86c1", "#c0392b"])
    for bar, value in zip(bars, counts.values, strict=False):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value,
            f"{value:,}\n({value / total:.1%})",
            ha="center",
            va="bottom",
        )
    ax.set_ylabel("Bookings")
    ax.set_title("Cancellation label balance")
    ax.set_ylim(0, float(counts.max()) * 1.18)
    return _save(fig, path)


def distributions_figure(
    frame: pd.DataFrame, path: Path, max_columns: int = 12
) -> Path | None:
    """Grid of histograms for the first non-constant numeric columns."""
    numeric = _numeric_frame(frame)
    columns = [name for name in numeric.columns if numeric[name].nunique(dropna=True) > 1]
    columns = columns[:max_columns]
    if not columns:
        return None

    ncols = 3
    nrows = int(np.ceil(len(columns) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 2.6 * nrows), squeeze=False)
    for ax, column in zip(axes.ravel(), columns, strict=False):
        ax.hist(numeric[column].dropna(), bins=40, color="#2e86c1")
        ax.set_title(column, fontsize=9)
        ax.tick_params(labelsize=7)
    # Hide the unused cells of the last row.
    for ax in axes.ravel()[len(columns) :]:
        ax.axis("off")
    fig.suptitle("Numeric distributions", y=1.0)
    return _save(fig, path)


def correlation_figure(
    frame: pd.DataFrame, path: Path, max_columns: int = 18
) -> Path | None:
    """Heatmap of Pearson correlations between numeric columns."""
    numeric = _numeric_frame(frame)
    numeric = numeric.loc[:, numeric.nunique(dropna=True) > 1]
    numeric = numeric.iloc[:, :max_columns]
    if numeric.shape[1] < 2:
        return None

    correlation = numeric.corr()
    size = max(6.0, 0.5 * len(correlation))
    fig, ax = plt.subplots(figsize=(size, size))
    image = ax.imshow(correlation.values, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(correlation)), correlation.columns, rotation=90, fontsize=7)
    ax.set_yticks(range(len(correlation)), correlation.columns, fontsize=7)
    fig.colorbar(image, ax=ax, shrink=0.8, label="Pearson r")
    ax.set_title("Numeric feature correlations")
    return _save(fig, path)


def adr_by_segment_figure(
    frame: pd.DataFrame, path: Path, top_n: int = 6
) -> Path | None:
    """ADR spread for the most common market segments (outliers hidden)."""
    if "ADR" not in frame or "MarketSegment" not in frame:
        return None

    segments = frame["MarketSegment"].astype("string")
    top = segments.value_counts().head(top_n).index.tolist()
    pairs = [
        (name, frame.loc[segments == name, "ADR"].astype("float64").dropna())
        for name in top
    ]
    pairs = [(name, values) for name, values in pairs if not values.empty]
    if not pairs:
        return None

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.boxplot([values for _, values in pairs], vert=False, showfliers=False)
    ax.set_yticks(range(1, len(pairs) + 1), [name for name, _ in pairs])
    ax.set_xlabel("ADR")
    ax.set_title("ADR by market segment (outliers hidden)")
    return _save(fig, path)


def monthly_demand_figure(frame: pd.DataFrame, path: Path) -> Path | None:
    """Bookings per arrival month with the cancellation rate overlaid."""
    if "ArrivalDateMonth" not in frame:
        return None

    months = frame["ArrivalDateMonth"].astype("string")
    counts = months.value_counts().reindex(MONTHS).fillna(0)

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.bar(MONTHS, counts.values, color="#2e86c1")
    ax.set_ylabel("Bookings")
    ax.set_title("Bookings by arrival month")
    ax.tick_params(axis="x", rotation=45)

    if TARGET in frame:
        # A second axis keeps counts and rates readable in one view.
        rate = frame.groupby(months)[TARGET].mean().reindex(MONTHS) * 100
        twin = ax.twinx()
        twin.plot(MONTHS, rate.values, color="#c0392b", marker="o")
        twin.set_ylabel("Cancellation rate (%)")
        twin.set_ylim(0, 100)
        ax.set_title("Bookings (bars) and cancellation rate (line) by arrival month")
    return _save(fig, path)


def lead_time_figure(frame: pd.DataFrame, path: Path) -> Path | None:
    """Lead-time distribution split by cancellation outcome."""
    if "LeadTime" not in frame or TARGET not in frame:
        return None

    groups = [
        frame.loc[frame[TARGET] == value, "LeadTime"].astype("float64").dropna()
        for value in (0, 1)
    ]
    if any(group.empty for group in groups):
        return None

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.boxplot(groups, showfliers=False)
    ax.set_xticks([1, 2], ["Not canceled", "Canceled"])
    ax.set_ylabel("Lead time (days)")
    ax.set_title("Lead time by cancellation outcome (outliers hidden)")
    return _save(fig, path)


# ---------------------------------------------------------------------------
# Tabular summary
# ---------------------------------------------------------------------------


def write_summary(frame: pd.DataFrame, path: Path) -> Path:
    """Write one row per column: dtype, missingness, cardinality, numeric stats."""
    rows: list[dict[str, Any]] = []
    for column in frame.columns:
        series = frame[column]
        row: dict[str, Any] = {
            # Explicit provenance (audit M11): this is the raw export, including
            # ADR=0 rows and leakage columns the models do not train on.
            "population": "full_dataset_including_excluded_rows",
            "population_rows": int(len(frame)),
            "column": column,
            "dtype": str(series.dtype),
            "missing": int(series.isna().sum()),
            "missing_pct": round(float(series.isna().mean() * 100), 2),
            "unique": int(series.nunique(dropna=True)),
        }
        if is_numeric_dtype(series):
            numeric = series.astype("float64")
            row.update(
                {
                    "mean": numeric.mean(),
                    "std": numeric.std(),
                    "min": numeric.min(),
                    "median": numeric.median(),
                    "max": numeric.max(),
                }
            )
        rows.append(row)

    pd.DataFrame(rows).to_csv(path, index=False)
    return path


# ---------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------


def run_eda(
    data_path: str | Path,
    output_dir: str | Path = default_output_dir() / "eda",
) -> dict[str, Path]:
    """Build the EDA report for *data_path* and return the written files."""
    frame = load_dataset(data_path)

    # Validate once: the figures rely on the documented H2 schema.
    issues = validate_schema(frame)
    if issues:
        raise ValueError(f"Schema validation failed: {issues}")

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    written: dict[str, Path] = {"column_summary": write_summary(frame, out / "column_summary.csv")}
    figures = (
        ("missing_values", missing_values_figure, out / "01_missing_values.png"),
        ("target_balance", target_balance_figure, out / "02_target_balance.png"),
        ("distributions", distributions_figure, out / "03_distributions.png"),
        ("correlations", correlation_figure, out / "04_correlations.png"),
        ("adr_by_segment", adr_by_segment_figure, out / "05_adr_by_segment.png"),
        ("monthly_demand", monthly_demand_figure, out / "06_monthly_demand.png"),
        ("lead_time", lead_time_figure, out / "07_lead_time_by_outcome.png"),
    )
    for name, plot, path in figures:
        result = plot(frame, path)
        if result is not None:
            written[name] = result
    return written


def main() -> int:
    """CLI for ``python -m hotel_booking.data.eda``."""
    parser = argparse.ArgumentParser(description="Write EDA figures for the H2 dataset.")
    parser.add_argument("--data", type=Path, default=default_data_path())
    parser.add_argument("--out", type=Path, default=default_output_dir() / "eda")
    args = parser.parse_args()

    try:
        written = run_eda(args.data, args.out)
    except (OSError, ValueError) as exc:
        print(f"EDA failed: {exc}")
        return 1

    for name, path in written.items():
        print(f"  {name}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
