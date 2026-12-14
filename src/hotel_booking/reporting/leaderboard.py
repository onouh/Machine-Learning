"""Automated leaderboard generator producing raw CSV logs and PR-ready Markdown rankings.

Reads all promoted runs (``is_trial=False``) from the MLflow store (with CSV
fallback) and produces:

* ``outputs/<task>_all_runs.csv`` — full raw run table sorted by rank.
* ``docs/reports/<task>_leaderboard.md`` — PR-ready Markdown with:
    * Stage comparison summary (best baseline vs. best optimized vs. best ensemble).
    * Top-10 overall leaderboard.
    * Model-family breakdown.
    * Baseline delta calculation.

Ranking logic is task-aware:

* **Classification & Regression**: rank by the **cross-validated mean** of the
  primary metric (tie-break by lower CV std, then lower inference_time_sec).
  The holdout metric is reported in its own column and never ranks a run, so the
  untouched test set cannot influence model selection.
* **Clustering**: composite rank across silhouette (higher), calinski_harabasz
  (higher), davies_bouldin (lower), then mean composite rank; degenerate runs
  (single cluster / excessive noise) are flagged.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from hotel_booking.experiment.config import TaskType
from hotel_booking.experiment.tracing import trace_stage
from hotel_booking.experiment.tracker import ExperimentTracker
from hotel_booking.utils.paths import default_output_dir, default_report_dir

# Metrics that already have their own column or are tuning bookkeeping, so they
# are left out of the secondary-metrics cell in the stage summary.
_SECONDARY_METRIC_EXCLUDED = frozenset(
    {"inference_time_sec", "train_time_sec", "n_trials", "study_best_rmse"}
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _parse_metrics(metrics_json: str) -> dict[str, float]:
    """Parse the serialized metrics dict stored in the run row."""
    if not metrics_json:
        return {}
    try:
        return json.loads(metrics_json)
    except Exception:
        return {}


def _parse_params(params_json: str) -> dict[str, Any]:
    """Parse the serialized hyperparameters dict."""
    if not params_json:
        return {}
    try:
        return json.loads(params_json)
    except Exception:
        return {}


def _primary_metric_for_task(task: str) -> str:
    # PR-AUC (average precision) is primary for cancellation: the positive class
    # is the costly one, and ROC-AUC is prior-insensitive (audit §2.1).
    if task == TaskType.CLASSIFICATION.value:
        return "avg_precision"
    # MAE is primary for ADR: RMSE is dominated by one ADR=5400 row that carries
    # 20.4% of ADR variance and swung a CV fold from ~20 to 52 RMSE (audit C2).
    if task == TaskType.REGRESSION.value:
        return "mae"
    # Clustering has no single primary metric; the composite score is the key.
    return "composite"


def composite_scores(metrics_frame: pd.DataFrame) -> pd.Series:
    """Rank clustering runs on one weighted, normalised score.

    Each component is min-max normalised across the candidate set and then
    combined as::

        composite = 0.4·silhouette
                  + 0.4·Calinski-Harabasz
                  + 0.2·(1 − normalised Davies-Bouldin)

    (Davies-Bouldin is lower-is-better, so it enters inverted. The old docstring
    wrote "− 0.2·DB", which described an operation the code never performed —
    audit L4.) This is the *only* clustering ranking rule: the leaderboard rank
    and the promoted partition both come from it.

    **Coverage gate (audit C5).** A partition is ineligible when
    ``noise_share > 0.20`` or ``min_cluster_share < 0.05``, and an ineligible run
    scores ``-inf`` regardless of geometry. The previous scorer had no noise term
    at all, so a partition leaving 55% of bookings unassigned ranked first and
    was then scored on only the rows it kept.

    When a run reports ``min_cluster_share``, the score is additionally scaled by
    ``min(1, min_cluster_share / 0.10)`` so a near-trivial split cannot win on
    Calinski-Harabasz alone.
    """
    ineligible = pd.Series(False, index=metrics_frame.index)
    if "noise_share" in metrics_frame.columns:
        noise = metrics_frame["noise_share"].astype("float64").fillna(1.0)
        ineligible |= noise > 0.20
    if "min_cluster_share" in metrics_frame.columns:
        share = metrics_frame["min_cluster_share"].astype("float64").fillna(0.0)
        ineligible |= share < 0.05


    def _norm(series: pd.Series, higher_is_better: bool) -> pd.Series:
        values = series.astype("float64").replace([float("inf"), float("-inf")], float("nan"))
        if values.notna().sum() == 0:
            return pd.Series(0.0, index=series.index)
        fill = values.min() if higher_is_better else values.max()
        values = values.fillna(fill)
        span = values.max() - values.min()
        if span < 1e-12:
            return pd.Series(0.5, index=series.index)
        scaled = (values - values.min()) / span
        return scaled if higher_is_better else 1.0 - scaled

    score = (
        0.4 * _norm(metrics_frame["silhouette"], True)
        + 0.4 * _norm(metrics_frame["calinski_harabasz"], True)
        + 0.2 * _norm(metrics_frame["davies_bouldin"], False)
    )
    if "min_cluster_share" in metrics_frame.columns:
        shares = metrics_frame["min_cluster_share"].astype("float64").fillna(0.0)
        penalty = (shares / 0.10).clip(upper=1.0).clip(lower=0.0)
        score = score * penalty
    return score.where(~ineligible, float("-inf"))


# ---------------------------------------------------------------------------
# Main generator
# ---------------------------------------------------------------------------


@trace_stage
def generate_leaderboard(
    task: TaskType | str,
    primary_metric: str | None = None,
    higher_is_better: bool | None = None,
    raw_output_dir: Path | str = str(default_output_dir()),
    report_dir: Path | str = str(default_report_dir()),
) -> tuple[pd.DataFrame, Path, Path]:
    """Generate raw CSV and Markdown leaderboard for *task*.

    Parameters
    ----------
    task : TaskType | str
        One of ``classification``, ``regression``, ``clustering``.
    primary_metric : str, optional
        Override the default primary metric for ranking. If None, uses the
        task's canonical metric.
    higher_is_better : bool, optional
        Whether higher primary-metric values are better. If None, inferred from
        the task. For clustering, composite ranking is used instead.
    raw_output_dir : Path | str
        Directory for ``<task>_all_runs.csv``.
    report_dir : Path | str
        Directory for ``<task>_leaderboard.md``.

    Returns
    -------
    df : pd.DataFrame
        The full run table sorted by rank.
    csv_path : Path
        Path to the written CSV.
    md_path : Path
        Path to the written Markdown report.
    """
    task = TaskType(task).value
    primary_metric = primary_metric or _primary_metric_for_task(task)
    if task == TaskType.CLUSTERING.value:
        # Clustering ranks and promotes on the composite score; a component
        # metric such as silhouette must not silently become the ranking key.
        primary_metric = "composite"
    higher_is_better = (
        higher_is_better if higher_is_better is not None else _higher_is_better_for(task)
    )

    df = ExperimentTracker.fetch_runs_df(task)

    if df.empty:
        # Create an empty scaffold with the right columns so downstream tests
        # can still assert the schema exists.
        df = pd.DataFrame(
            columns=[
                "run_id",
                "timestamp",
                "git_commit",
                "branch",
                "task",
                "stage",
                "model_family",
                "model_name",
                "is_trial",
                "params",
                "metrics",
                "start_time",
                "end_time",
            ]
        )

    # Parse metrics column into per-run dicts.
    #
    # Selection value = the cross-validated mean, never the holdout metric.
    # Ranking on the holdout would make the "untouched" test set the model
    # selector, which is exactly the split-first rule this project enforces.
    # The holdout value is kept in ``holdout_value`` for reporting only.
    df["_metrics"] = df["metrics"].apply(_parse_metrics)
    df["_primary_value"] = df["_metrics"].apply(
        lambda m: m.get(f"{primary_metric}_cv_mean") if m else None
    )
    df["_holdout_value"] = df["_metrics"].apply(
        lambda m: m.get(primary_metric) if m else None
    )
    df["_cv_mean"] = df["_metrics"].apply(
        lambda m: m.get(f"{primary_metric}_cv_mean") if m else None
    )
    df["_cv_std"] = df["_metrics"].apply(
        lambda m: m.get(f"{primary_metric}_cv_std") if m else None
    )
    df["_inference_time"] = df["_metrics"].apply(
        lambda m: m.get("inference_time_sec") if m else None
    )
    df["_train_time"] = df["_metrics"].apply(
        lambda m: m.get("train_time_sec") if m else None
    )

    # Filter to promoted runs only (is_trial=False)
    promoted = df[df["is_trial"].astype(str).str.lower() == "false"].copy()

    # Compute ranks
    if task == TaskType.CLUSTERING.value:
        promoted = _compute_clustering_ranks(promoted)
    else:
        promoted = _compute_supervised_ranks(promoted, primary_metric, higher_is_better)

    # Attach baseline deltas
    promoted = _compute_baseline_deltas(promoted, primary_metric, higher_is_better)

    # Sort by rank (NaNs last)
    promoted = promoted.sort_values(
        ["rank", "model_name"], na_position="last"
    ).reset_index(drop=True)

    # Write raw CSV
    raw_output_dir = Path(raw_output_dir)
    raw_output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = raw_output_dir / f"{task}_all_runs.csv"
    # Keep only the columns we need for the raw dump
    dump_cols = [
        "run_id",
        "timestamp",
        "git_commit",
        "branch",
        "task",
        "stage",
        "model_family",
        "model_name",
        "is_trial",
        "params",
        "metrics",
        "rank",
        "delta_vs_best_baseline",
        "delta_pct_vs_best_baseline",
    ]
    if "composite" in promoted.columns:
        dump_cols.append("composite")
    promoted[dump_cols].to_csv(csv_path, index=False)

    # Write Markdown
    report_dir = Path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    md_path = report_dir / f"{task}_leaderboard.md"
    md = _build_markdown_report(task, primary_metric, promoted, higher_is_better)
    md_path.write_text(md, encoding="utf-8")

    return promoted, csv_path, md_path


def write_summary_csv(task: str, df: pd.DataFrame, report_dir: str | Path) -> Path:
    """Write the tracked promoted-run summary table for PR review.

    Shared by the classification, regression, and clustering pipelines so all
    three modes emit the same ``docs/reports/<task>_summary.csv`` schema.
    """
    report_dir = Path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    target = report_dir / f"{task}_summary.csv"
    if df.empty:
        target.write_text("", encoding="utf-8")
        return target

    # Flatten the promoted-run table (rank + metadata + parsed metrics).
    rows: list[dict[str, Any]] = []
    for _, row in df.sort_values("rank").iterrows():
        metrics = row.get("_metrics") or {}
        # In-sample fit quality, reported under an explicit `in_sample_` name so
        # it cannot be read as comparable to CV or the holdout (audit M8). The
        # derived gap/overfit columns were removed: they measured fold
        # composition, not generalisation (audit M2/L3).
        # The runners log in-sample fit with an explicit `in_sample_` prefix so
        # it cannot be confused with CV or holdout scores; older stores nested it
        # under `in_sample_metrics` (audit M8).
        train_metrics = {
            key[len("in_sample_"):]: value
            for key, value in metrics.items()
            if key.startswith("in_sample_")
        }
        if not train_metrics:
            train_metrics = metrics.get("in_sample_metrics") or {}
        record: dict[str, Any] = {
            "rank": row.get("rank"),
            "stage": row.get("stage"),
            "model_family": row.get("model_family"),
            "model_name": row.get("model_name"),
            # primary_value is the CV mean used for ranking; holdout_value is
            # reported for the final generalisation check only.
            "primary_value": row.get("_primary_value"),
            "holdout_value": row.get("_holdout_value"),
            "in_sample_rmse": train_metrics.get("rmse") if train_metrics else None,
            "in_sample_mae": train_metrics.get("mae") if train_metrics else None,
            "in_sample_r2": train_metrics.get("r2") if train_metrics else None,
            "delta_vs_best_baseline": row.get("delta_vs_best_baseline"),
            "run_id": row.get("run_id"),
            "timestamp": row.get("timestamp"),
            "git_commit": row.get("git_commit"),
            "branch": row.get("branch"),
        }
        for key, value in sorted(metrics.items()):
            if key not in ("train_metrics", "in_sample_metrics"):
                record[key] = value
        record["params"] = row.get("params")
        rows.append(record)

    summary = pd.DataFrame(rows)
    summary.to_csv(target, index=False)
    # Keep the human-facing documents in step with the table they cite.
    write_task_report(task, summary, report_dir)
    write_ensemble_breakdown(report_dir)
    write_final_recommendation(report_dir)
    return target


_TASK_TITLES = {
    "regression": "Regression (ADR)",
    "classification": "Classification (is_Canceled)",
    "clustering": "Clustering (Booking Segments)",
}

_TASK_PRIMARY = {
    "regression": "mae",
    "classification": "avg_precision",
    "clustering": "composite",
}


_ENCODING_WIDTH: dict[str, Any] = {}


def _encoded_width() -> int | None:
    """Measured width of the supervised design matrix after rarity folding.

    The reports must state the width the runs were trained on, and no run stores
    it as an MLflow parameter, so it is measured from the same preprocessor the
    runners build (audit M6). The result is cached: fitting it costs one data
    load. When the dataset is absent (synthetic fixtures, CI), it returns None
    and the report says so instead of quoting a number it did not measure.
    """
    if "value" in _ENCODING_WIDTH:
        return _ENCODING_WIDTH["value"]
    width: int | None = None
    try:
        from pathlib import Path as _Path

        from hotel_booking.preprocessing.leakage import build_preprocessor
        from hotel_booking.regression.runner import (
            load_and_prepare_data,
            split_data,
            split_feature_types,
        )

        data_path = _Path("data/raw/H2.csv")
        if data_path.exists():
            X, y, feature_cols = load_and_prepare_data(data_path)
            X_train, _X_test, y_train, _y_test = split_data(X, y)
            numeric, categorical = split_feature_types(X_train, feature_cols)
            pipe = build_preprocessor(
                numeric, categorical, numeric_scaler="robust", min_frequency=50
            )
            pipe.fit(X_train, y_train)
            width = len(pipe.get_feature_names_out())
    except Exception:
        width = None
    _ENCODING_WIDTH["value"] = width
    return width


def _protocol_of(row: pd.Series | None) -> dict[str, Any]:
    if row is None:
        return {}
    raw = row.get("params")
    if isinstance(raw, dict):
        return raw
    return _parse_params(raw) if isinstance(raw, str) else {}


def _stage_breakdown(table: pd.DataFrame) -> str:
    counts = table["stage"].value_counts()
    return ", ".join(
        f"{int(counts[stage])} {stage}"
        for stage in ("baseline", "optimized", "ensemble")
        if stage in counts.index
    )


def _constituents(params: dict[str, Any]) -> list[str]:
    names = params.get("estimators")
    if not names and params.get("base_model"):
        names = [params["base_model"]]
    return [str(name) for name in names or []]


def _ensemble_role(params: dict[str, Any]) -> str:
    if params.get("final_estimator"):
        return f"{params['final_estimator']} (stacked on OOF)"
    if params.get("optimization") == "nnls_on_oof":
        return "NNLS weights on OOF"
    if params.get("voting"):
        return f"{params['voting']} voting"
    if params.get("linkage"):
        return f"{params['linkage']}-linkage consensus"
    return "—"


def _best_single(table: pd.DataFrame, constituents: list[str], metric: str) -> float | None:
    values = pd.to_numeric(
        table[table["model_name"].isin(constituents)]["primary_value"], errors="coerce"
    ).dropna()
    if values.empty:
        return None
    return float(values.min() if metric == "mae" else values.max())


def write_task_report(
    task: str,
    table: pd.DataFrame | None = None,
    report_dir: str | Path = "docs/reports",
) -> Path | None:
    """Write ``<task>_report.md`` from the task's summary table.

    This is the narrative companion to the leaderboard: it states the contract
    the numbers obey (primary metric, ranking column, split, CV, duplicate
    grouping, encoded width, in-sample naming) and lists the stage results and
    the ensemble membership. Every figure is read from ``<task>_summary.csv``,
    so the page cannot drift from the run the way the retired hand-written
    reports did (audit M5).
    """
    report_dir = Path(report_dir)
    if table is None:
        path = report_dir / f"{task}_summary.csv"
        if not path.exists() or path.stat().st_size == 0:
            return None
        table = pd.read_csv(path)
    if table is None or table.empty:
        return None
    table = table.sort_values("rank")
    best = table.iloc[0]
    params = _protocol_of(best)
    metric = _TASK_PRIMARY[task]
    lower_better = metric == "mae"
    direction = "lower is better" if lower_better else "higher is better"
    std_col = f"{metric}_cv_std"
    width = _encoded_width()

    rows: list[tuple[str, str]] = [
        ("Primary metric", f"`{metric}` ({direction})"),
        (
            "Ranking metric",
            f"cross-validated mean (`{metric}_cv_mean`); the holdout column is a "
            "generalisation check only and never ranks a run",
        ),
        ("Split policy", f"`{params.get('split_policy', 'not recorded')}`"),
        ("Cross-validation", f"`{params.get('cv_policy', 'not recorded')}`"),
        ("Duplicate grouping", f"`{params.get('grouping', 'not recorded')}`"),
        (
            "Rows",
            f"{params.get('data_rows', '—')} (train {params.get('train_rows', '—')}, "
            f"holdout {params.get('holdout_rows', '—')})",
        ),
        (
            "Booking windows"
            if str(params.get("split_policy", "")).startswith("booking_date")
            else "Arrival windows",
            f"train `{params.get('train_window', '—')}`, "
            f"holdout `{params.get('holdout_window', '—')}`",
        ),
        (
            "Encoded width (H2)",
            (
                f"`{width}` columns after rarity folding (`min_frequency=50`)"
                if width
                else "not measured here (dataset absent); rarity folding is `min_frequency=50`"
            ),
        ),
        *(
            [
                (
                    "In-sample fit",
                    "stored as `in_sample_metrics`, written as `in_sample_*`; never ranked",
                )
            ]
            if task != TaskType.CLUSTERING.value
            else []
        ),
        ("Runs ranked", f"{len(table)} ({_stage_breakdown(table)})"),
        ("Commit", f"`{best.get('git_commit', '—')}`"),
    ]
    if task == TaskType.CLASSIFICATION.value:
        rows.insert(
            3,
            (
                "Decision threshold",
                "tuned per run on its own out-of-fold probabilities, baselines included",
            ),
        )
    if task == TaskType.CLUSTERING.value:
        rows.insert(
            3,
            (
                "Ranking score",
                "composite = 0.4·silhouette + 0.4·CH + 0.2·(1 − normalised DB); "
                "noise_share > 0.20 or min_cluster_share < 0.05 is ineligible",
            ),
        )

    lines = [
        f"# {_TASK_TITLES[task]} — Run Report",
        "",
        f"Generated from `docs/reports/{task}_summary.csv`, which the pipeline writes",
        "from its MLflow runs. Every value below is read from that table.",
        "Do not edit by hand: re-run the pipeline to refresh this page.",
        "",
        "## Contract",
        "",
        "| Item | Value |",
        "|------|-------|",
    ]
    lines.extend(f"| {label} | {value} |" for label, value in rows)

    # Clustering runs log no in-sample metrics (the score is a property of the
    # partition, not of a fit), so the column would be a row of dashes.
    show_in_sample = task != TaskType.CLUSTERING.value
    in_sample_head = f"| In-sample `{metric}` " if show_in_sample else ""
    lines += [
        "",
        "## Stage results",
        "",
        f"| Stage | Model | CV mean | CV std | Holdout {in_sample_head}| \u0394 vs best baseline |",
        "|-------|-------|---------|--------|---------|---------------|---------------------|",
    ]
    for stage in ("baseline", "optimized", "ensemble"):
        subset = table[table["stage"] == stage]
        if subset.empty:
            lines.append(f"| {stage} | — | — | — | — | — | — |")
            continue
        row = subset.iloc[0]
        delta = row.get("delta_vs_best_baseline")
        try:
            delta_text = f"{float(delta):+.4f}" if np.isfinite(float(delta)) else "—"
        except (TypeError, ValueError):
            delta_text = "—"
        in_sample_cell = (
            f"| {_fmt(row.get(f'in_sample_{metric}'))} " if show_in_sample else ""
        )
        lines.append(
            f"| {stage} | {row.get('model_name')} | {_fmt(row.get('primary_value'))} "
            f"| {_fmt(row.get(std_col))} | {_fmt(row.get('holdout_value'))} "
            f"{in_sample_cell}| {delta_text} |"
        )

    ensembles = table[table["stage"] == "ensemble"]
    lines += ["", "## Ensemble membership", ""]
    if ensembles.empty:
        lines.append("No ensemble runs in this sweep.")
    else:
        lines += [
            "| Ensemble | Base models | Meta-learner | CV mean | Holdout | \u0394 vs best single |",
            "|----------|-------------|--------------|---------|---------|-------------------|",
        ]
        for _, row in ensembles.iterrows():
            members = _constituents(_protocol_of(row))
            reference = _best_single(table, members, metric)
            try:
                value = float(row.get("primary_value"))
                diff = None if reference is None else value - reference
            except (TypeError, ValueError):
                diff = None
            diff_text = "—" if diff is None else f"{diff:+.4f}"
            lines.append(
                f"| {row.get('model_name')} | {', '.join(members) or '—'} "
                f"| {_ensemble_role(_protocol_of(row))} | {_fmt(row.get('primary_value'))} "
                f"| {_fmt(row.get('holdout_value'))} | {diff_text} |"
            )

    lines += [
        "",
        "## Reading these numbers",
        "",
        "- The holdout is one chronological block. It is reported, never used to rank.",
        *(
            [
                "- `in_sample_*` columns describe the fit on the training rows; they are",
                "  not comparable to the CV mean or the holdout.",
            ]
            if show_in_sample
            else []
        ),
        f"- The full metric set for every row is in `docs/reports/{task}_leaderboard.md`",
        "  and `docs/reports/ensemble_breakdown.csv`.",
        "",
    ]

    target = report_dir / f"{task}_report.md"
    target.write_text("\n".join(lines), encoding="utf-8")
    return target


def write_ensemble_breakdown(report_dir: str | Path = "docs/reports") -> Path | None:
    """Write ``ensemble_breakdown.csv`` from the per-task summary tables.

    One row per ensemble run, with the constituents and meta-learner the run
    logged, its CV mean and holdout value, and the difference from its best
    single constituent. The previous table listed constituents that never formed
    an ensemble, so it is rebuilt from the run records (audit M5).
    """
    report_dir = Path(report_dir)
    records: list[dict[str, Any]] = []
    for task in _TASK_TITLES:
        path = report_dir / f"{task}_summary.csv"
        if not path.exists() or path.stat().st_size == 0:
            continue
        table = pd.read_csv(path).sort_values("rank")
        metric = _TASK_PRIMARY[task]
        for _, row in table[table["stage"] == "ensemble"].iterrows():
            params = _protocol_of(row)
            members = _constituents(params)
            reference = _best_single(table, members, metric)
            try:
                value = float(row.get("primary_value"))
                diff = None if reference is None else value - reference
            except (TypeError, ValueError):
                diff = None
            records.append(
                {
                    "task": task,
                    "ensemble": row.get("model_name"),
                    "constituents": "; ".join(members) or "—",
                    "meta_learner": _ensemble_role(params),
                    "primary_metric": metric,
                    "cv_mean": row.get("primary_value"),
                    "cv_std": row.get(f"{metric}_cv_std"),
                    "holdout": row.get("holdout_value"),
                    "delta_vs_best_single": diff,
                    "rank": row.get("rank"),
                    "run_id": row.get("run_id"),
                    "git_commit": row.get("git_commit"),
                }
            )
    if not records:
        return None
    target = report_dir / "ensemble_breakdown.csv"
    pd.DataFrame(records).to_csv(target, index=False)
    return target


def _fmt(value: Any, digits: int = 4) -> str:
    """Format a number for the recommendation page; '—' when not available."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    if not np.isfinite(number):
        return "—"
    return f"{number:.{digits}f}"


def write_final_recommendation(report_dir: str | Path = "docs/reports") -> Path | None:
    """Write ``final_recommendation.md`` from the tracked summary tables.

    Every number is read back from ``<task>_summary.csv``, which the same run
    wrote from its own MLflow records. Nothing is typed in by hand, so this page
    can no longer drift from the leaderboards (audit C4 / M5).
    """
    report_dir = Path(report_dir)
    tables: dict[str, pd.DataFrame] = {}
    for task in _TASK_TITLES:
        path = report_dir / f"{task}_summary.csv"
        if path.exists() and path.stat().st_size > 0:
            table = pd.read_csv(path)
            if not table.empty:
                tables[task] = table.sort_values("rank")
    if not tables:
        return None

    lines = [
        "# Final Recommendation per Mode",
        "",
        "Generated from the tracked summary tables (`docs/reports/<task>_summary.csv`).",
        "Every value below is read back from those files. Do not edit by hand:",
        "re-run the pipeline to refresh this page.",
        "",
        "| Mode | Winner | Stage | Ranking metric | CV mean (selection) | CV std | "
        "Holdout | Δ vs best baseline (metric units) |",
        "|------|--------|-------|----------------|---------------------|--------|---------|------------------------------------|",
    ]
    for task, table in tables.items():
        best = table.iloc[0]
        metric = _TASK_PRIMARY[task]
        std = best.get(f"{metric}_cv_std")
        # The summary stores this delta in primary-metric units (MAE, PR-AUC,
        # composite), not as a percentage; the leaderboard shows the percentage.
        delta = best.get("delta_vs_best_baseline")
        try:
            delta_text = f"{float(delta):+.4f}" if np.isfinite(float(delta)) else "—"
        except (TypeError, ValueError):
            delta_text = "—"
        lines.append(
            "| {mode} | {model} | {stage} | `{metric}` | {cv} | {std} | {holdout} | "
            "{delta} |".format(
                mode=_TASK_TITLES[task],
                model=best.get("model_name"),
                stage=best.get("stage"),
                metric=metric,
                cv=_fmt(best.get("primary_value")),
                std=_fmt(std),
                holdout=_fmt(best.get("holdout_value")),
                delta=delta_text,
            )
        )

    for task, table in tables.items():
        best = table.iloc[0]
        protocol: dict[str, Any] = {}
        raw_params = best.get("params")
        if isinstance(raw_params, str) and raw_params:
            try:
                protocol = json.loads(raw_params)
            except json.JSONDecodeError:
                protocol = {}
        lines += [
            "",
            f"## {_TASK_TITLES[task]}",
            "",
            f"- Winner: **{best.get('model_name')}** ({best.get('stage')} stage, "
            f"run `{best.get('run_id')}`, commit `{best.get('git_commit')}`).",
            f"- Ranking metric: `{_TASK_PRIMARY[task]}`. The cross-validated mean ranks "
            "the runs; the holdout value is a generalisation check only.",
            f"- Split: `{protocol.get('split_policy', 'not recorded')}`, "
            f"CV: `{protocol.get('cv_policy', 'not recorded')}`.",
        ]
        if task == "clustering":
            lines.append(
                "- Partitions above 20% noise or with any cluster under 5% of the "
                "sample are ineligible and rank last (see the leaderboard)."
            )

    missing = [task for task in _TASK_TITLES if task not in tables]
    if missing:
        lines += ["", "No fresh summary table for: " + ", ".join(f"`{t}`" for t in missing) + "."]

    lines.append("")
    target = report_dir / "final_recommendation.md"
    target.write_text("\n".join(lines), encoding="utf-8")
    return target


# ---------------------------------------------------------------------------
# Rank computation
# ---------------------------------------------------------------------------


def _higher_is_better_for(task: str) -> bool:
    if task == TaskType.CLASSIFICATION.value:
        return True
    if task == TaskType.REGRESSION.value:
        # Primary metric for ADR regression is MAE (lower is better).
        return False
    # Clustering: silhouette and CH are higher-better; DB is lower-better.
    # The composite rank handles this mix explicitly.
    return True


def _compute_supervised_ranks(
    df: pd.DataFrame,
    primary_metric: str,
    higher_is_better: bool,
) -> pd.DataFrame:
    """Rank by primary metric (tie-break by CV std, then inference time)."""
    # Direction-aware sort key: higher-is-better -> descending; else ascending.
    # For tie-breaking, lower CV std and lower inference time win.
    df = df.copy()

    # Replace NaNs in primary value with -inf / +inf depending on direction
    fill = -float("inf") if higher_is_better else float("inf")
    df["_primary_sort"] = df["_primary_value"].fillna(fill)
    df["_cv_std_sort"] = df["_cv_std"].fillna(float("inf"))
    df["_inference_sort"] = df["_inference_time"].fillna(float("inf"))

    # Compute rank: for higher-is-better, rank ascending=False; else ascending=True
    ascending = not higher_is_better
    df["rank"] = df["_primary_sort"].rank(ascending=ascending, method="min")

    # Tie-break: among equal primary ranks, prefer lower CV std, then lower inference time
# tie_break_cols = ["_cv_std_sort", "_inference_sort"]  # unused
    # For a proper tie-break, we rank within each primary rank group
    df["rank_cv"] = df.groupby("rank")["_cv_std_sort"].rank(method="min")
    df["rank_inf"] = df.groupby("rank")["_inference_sort"].rank(method="min")

    # Composite rank: primary rank + tie-break ranks (normalized)
    df["rank"] = df["rank"] + df["rank_cv"] * 0.01 + df["rank_inf"] * 0.0001
    df["rank"] = df["rank"].rank(method="min").astype(int)

    return df


def _compute_clustering_ranks(df: pd.DataFrame) -> pd.DataFrame:
    """Rank clustering runs by the composite score used for promotion.

    The composite blends silhouette, Calinski-Harabasz and Davies-Bouldin, so a
    partition cannot win on one component while losing the others. The rank-1
    row is what the pipeline promotes. Runs without any internal metric are
    flagged degenerate and pushed to the bottom.
    """
    df = df.copy()

    # Extract per-run unsupervised metrics
    df["_silhouette"] = df["_metrics"].apply(lambda m: m.get("silhouette") if m else None)
    df["_ch"] = df["_metrics"].apply(lambda m: m.get("calinski_harabasz") if m else None)
    df["_db"] = df["_metrics"].apply(lambda m: m.get("davies_bouldin") if m else None)

    # One score for ranking AND promotion.
    components = pd.DataFrame(
        {
            "silhouette": df["_silhouette"],
            "calinski_harabasz": df["_ch"],
            "davies_bouldin": df["_db"],
        }
    )
    # Coverage inputs must travel with the geometry, or the gate in
    # ``composite_scores`` has nothing to test and a 55%-noise partition wins on
    # silhouette alone (audit C5).
    components["noise_share"] = df["_metrics"].apply(
        lambda m: m.get("noise_share") if m else None
    )
    components["min_cluster_share"] = df["_metrics"].apply(
        lambda m: m.get("min_cluster_share") if m else None
    )
    df["composite"] = composite_scores(components).astype("float64")

    # Expose the score with the run metrics so the summary CSV and the markdown
    # report show exactly the number that was ranked.
    df["_metrics"] = [
        {**metrics, "composite": float(score)}
        for metrics, score in zip(df["_metrics"], df["composite"], strict=False)
    ]

    # Degenerate = no internal validity metric at all.
    degenerate_mask = df["_silhouette"].isna() & df["_ch"].isna() & df["_db"].isna()
    df["degenerate"] = degenerate_mask

    # Higher composite is better; the rank-1 row is the promoted partition.
    df["_primary_value"] = df["composite"]
    df["_holdout_value"] = df["_metrics"].apply(lambda m: m.get("silhouette_test") if m else None)
    df["rank"] = df["composite"].rank(ascending=False, method="min").astype(int)
    df.loc[degenerate_mask, "rank"] = 999999
    return df


def _compute_baseline_deltas(
    df: pd.DataFrame,
    primary_metric: str,
    higher_is_better: bool,
) -> pd.DataFrame:
    """Compute delta vs. best baseline run for each run."""
    df = df.copy()

    baselines = df[df["stage"] == "baseline"]
    if baselines.empty:
        df["best_baseline_value"] = float("nan")
        df["delta_vs_best_baseline"] = float("nan")
        df["delta_pct_vs_best_baseline"] = float("nan")
        return df

    best_baseline_row = baselines.sort_values("rank").iloc[0]
    best_baseline_value = best_baseline_row["_primary_value"]  # CV mean
    if best_baseline_value is None or pd.isna(best_baseline_value):
        df["best_baseline_value"] = float("nan")
        df["delta_vs_best_baseline"] = float("nan")
        df["delta_pct_vs_best_baseline"] = float("nan")
        return df

    df["best_baseline_value"] = best_baseline_value
    df["delta_vs_best_baseline"] = df["_primary_value"] - best_baseline_value

    # Percentage delta: relative to baseline, handle zero baseline
    if best_baseline_value == 0:
        df["delta_pct_vs_best_baseline"] = float("nan")
    else:
        df["delta_pct_vs_best_baseline"] = (
            (df["_primary_value"] - best_baseline_value) / abs(best_baseline_value) * 100
        )

    return df


# ---------------------------------------------------------------------------
# Markdown report builder
# ---------------------------------------------------------------------------


# Parameters each run carries that describe how its numbers were produced.
_PROTOCOL_KEYS: tuple[tuple[str, str], ...] = (
    ("split_policy", "Split policy"),
    ("cv_policy", "CV policy"),
    ("cv_n_splits", "CV folds"),
    ("min_train_checkout_days", "Burn-in min checkout span (days)"),
    ("grouping", "Duplicate grouping"),
    ("cutoff_booking_date", "Holdout booking cutoff"),
    ("data_rows", "Rows evaluated"),
    ("pre_cutoff_train_rows", "Pre-cutoff train rows"),
    ("embargoed_train_rows", "Embargoed train rows (checkout >= cutoff)"),
    ("train_rows", "Training rows (post-embargo)"),
    ("holdout_rows", "Holdout rows"),
    ("train_window", "Training window"),
    ("train_checkout_window", "Training checkout window"),
    ("holdout_window", "Holdout window"),
    ("holdout_checkout_window", "Holdout checkout window"),
)


def _protocol_lines(df: pd.DataFrame) -> list[str]:
    """Render the split protocol the runs recorded, or nothing if they did not.

    Audit M5: a leaderboard is only trustworthy if it says which split produced
    it. The runners attach these parameters to every logged run.
    """
    if df.empty or "params" not in df.columns:
        return []
    for raw in df["params"]:
        params = raw if isinstance(raw, dict) else _parse_params(raw)
        if not params:
            continue
        present = [(label, params[key]) for key, label in _PROTOCOL_KEYS if key in params]
        if not present:
            continue
        lines = ["", "**Protocol these numbers were produced under**", ""]
        lines.extend(f"- {label}: `{value}`" for label, value in present)
        if "stage" in df.columns:
            counts = df["stage"].value_counts()
            breakdown = ", ".join(
                f"{int(counts[stage])} {stage}"
                for stage in ("baseline", "optimized", "ensemble")
                if stage in counts.index
            )
            suffix = f" ({breakdown})" if breakdown else ""
            lines.append(f"- Runs ranked: {len(df)}{suffix}")
        return lines
    return []


def _build_markdown_report(
    task: str,
    primary_metric: str,
    df: pd.DataFrame,
    higher_is_better: bool = True,
) -> str:
    """Build the PR-ready Markdown report from the ranked DataFrame."""
    lines: list[str] = []
    lines.append(f"# {task.title()} Leaderboard")
    lines.append("")
    lines.append(f"Primary metric: **{primary_metric}**")
    lines.append("")
    lines.append(
        "Selection metric: **cross-validated mean** of the primary metric. "
        "The holdout column is reported for the final generalisation check and "
        "never ranks a run."
    )
    if task == TaskType.CLUSTERING.value:
        lines.append(
            "Ranking score: composite = 0.4·silhouette + 0.4·Calinski-Harabasz "
            "+ 0.2·(1 − normalised Davies-Bouldin), min-max normalised across "
            "runs. Partitions with noise_share > 0.20 or "
            "min_cluster_share < 0.05 are ineligible and rank last."
        )
    protocol = _protocol_lines(df)
    if protocol:
        lines.extend(protocol)
        lines.append("")
    # Timestamped in UTC, and labelled UTC: earlier this printed local time.
    lines.append(f"Generated: {pd.Timestamp.now(tz='UTC').strftime('%Y-%m-%d %H:%M UTC')}")
    lines.append("")

    # Section 1: Stage Comparison Summary
    lines.append("## Stage Comparison Summary")
    lines.append("")
    lines.append(
        "| Stage | Model | CV Mean (selection) | Holdout | Secondary Metrics | "
        "% Gain over Baseline | Train Time | Inference Time |"
    )
    lines.append("|-------|-------|---------------------|---------|--------------------|----------------------|------------|----------------|")

    for stage in ["baseline", "optimized", "ensemble"]:
        stage_df = df[df["stage"] == stage].sort_values("rank")
        if stage_df.empty:
            lines.append(f"| {stage} | — | — | — | — | — | — |")
            continue

        best = stage_df.iloc[0]
        model_name = best.get("model_name", "—")
        primary_val = best["_primary_value"]
        if primary_val is None or pd.isna(primary_val):
            primary_str = "—"
        else:
            primary_str = f"{primary_val:.4f}"
        holdout_val = best.get("_holdout_value")
        if holdout_val is None or pd.isna(holdout_val):
            holdout_str = "—"
        else:
            holdout_str = f"{holdout_val:.4f}"

        # Secondary metrics: every metric except the primary, its CV variants,
        # the timing columns and tuning bookkeeping. The primary metric's CV
        # mean ± std is appended so the report keeps the cross-validation
        # spread instead of hiding it behind the point estimate.
        m = best["_metrics"]
        secondary = {
            k: v
            for k, v in m.items()
            if k != primary_metric
            and k not in _SECONDARY_METRIC_EXCLUDED
            and not k.endswith("_cv_mean")
            and not k.endswith("_cv_std")
            and isinstance(v, (int, float))
        }
        parts = [f"{k}={v:.3f}" for k, v in sorted(secondary.items())]
        cv_mean = m.get(f"{primary_metric}_cv_mean")
        cv_std = m.get(f"{primary_metric}_cv_std")
        if isinstance(cv_mean, (int, float)) and isinstance(cv_std, (int, float)):
            parts.append(f"{primary_metric}_cv={cv_mean:.3f} ± {cv_std:.3f}")
        secondary_str = ", ".join(parts) if parts else "—"

        # Delta vs baseline
        delta_pct = best.get("delta_pct_vs_best_baseline")
        if delta_pct is None or pd.isna(delta_pct):
            delta_str = "—"
        else:
            delta_str = f"{delta_pct:+.2f}%"

        train_time = best.get("_train_time")
        inference_time = best.get("_inference_time")
        train_str = f"{train_time:.2f}s" if train_time and not pd.isna(train_time) else "—"
        inference_str = (
            f"{inference_time:.3f}s" if inference_time and not pd.isna(inference_time) else "—"
        )

        lines.append(
            f"| {stage} | {model_name} | {primary_str} | {holdout_str} | {secondary_str} | "
            f"{delta_str} | {train_str} | {inference_str} |"
        )

    lines.append("")

    # Section 2: Top 10 Overall Leaderboard
    lines.append("## Top 10 Overall Leaderboard")
    lines.append("")
    lines.append(
        "| Rank | Run ID | Commit | Stage | Model | CV Mean | CV Std | Holdout | Inference |"
    )
    lines.append("|------|--------|--------|-------|-------|---------|--------|---------|-----------|")

    top10 = df.sort_values("rank").head(10)
    for _, row in top10.iterrows():
        rank = int(row["rank"]) if not pd.isna(row["rank"]) else "—"
        run_id = row.get("run_id", "—")[:12]
        commit = row.get("git_commit", "unknown")[:8]
        stage = row.get("stage", "—")
        model = row.get("model_name", "—")
        primary_val = row["_primary_value"]
        if primary_val is None or pd.isna(primary_val):
            primary_str = "—"
        else:
            primary_str = f"{primary_val:.4f}"
        holdout_val = row.get("_holdout_value")
        holdout_cell = (
            f"{holdout_val:.4f}"
            if holdout_val is not None and not pd.isna(holdout_val)
            else "—"
        )
        cv_std = row["_cv_std"]
        cv_std_str = f"{cv_std:.4f}" if cv_std and not pd.isna(cv_std) else "—"
        inference = row["_inference_time"]
        inference_str = f"{inference:.3f}s" if inference and not pd.isna(inference) else "—"

        lines.append(
            f"| {rank} | {run_id} | {commit} | {stage} | {model} | "
            f"{primary_str} | {cv_std_str} | {holdout_cell} | {inference_str} |"
        )

    lines.append("")

    # Section 3: Model Family Breakdown
    lines.append("## Model Family Breakdown")
    lines.append("")
    lines.append("| Model Family | Best Primary Metric | Best Model | Stage |")
    lines.append("|--------------|---------------------|------------|-------|")

    family_best: dict[str, dict[str, Any]] = {}
    for _, row in df.iterrows():
        family = row.get("model_family", "other")
        if family not in family_best:
            family_best[family] = {
                "primary": row["_primary_value"],
                "model": row.get("model_name", "—"),
                "stage": row.get("stage", "—"),
                "rank": row["rank"],
            }
        else:
            existing = family_best[family]["primary"]
            candidate = row["_primary_value"]
            if candidate is None:
                continue
            if existing is None or pd.isna(existing):
                family_best[family] = {
                    "primary": candidate,
                    "model": row.get("model_name", "—"),
                    "stage": row.get("stage", "—"),
                    "rank": row["rank"],
                }
            elif higher_is_better and candidate > existing:
                family_best[family] = {
                    "primary": candidate,
                    "model": row.get("model_name", "—"),
                    "stage": row.get("stage", "—"),
                    "rank": row["rank"],
                }
            elif not higher_is_better and candidate < existing:
                family_best[family] = {
                    "primary": candidate,
                    "model": row.get("model_name", "—"),
                    "stage": row.get("stage", "—"),
                    "rank": row["rank"],
                }

    for family in sorted(family_best.keys()):
        info = family_best[family]
        primary = info["primary"]
        primary_str = f"{primary:.4f}" if primary and not pd.isna(primary) else "—"
        model = info["model"]
        stage = info["stage"]
        lines.append(f"| {family} | {primary_str} | {model} | {stage} |")

    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("*Generated by the hotel-booking ML leaderboard generator.*")

    return "\n".join(lines)


def higher_is_better_for(task: str) -> bool:
    """Public helper: whether higher primary-metric values are better for *task*."""
    return _higher_is_better_for(task)


