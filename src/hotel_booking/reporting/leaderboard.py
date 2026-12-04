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

* **Classification & Regression**: rank by primary metric (tie-break by lower CV
  std, then lower inference_time_sec).
* **Clustering**: composite rank across silhouette (higher), calinski_harabasz
  (higher), davies_bouldin (lower), then mean composite rank; degenerate runs
  (single cluster / excessive noise) are flagged.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from hotel_booking.experiment.config import TaskType
from hotel_booking.experiment.tracker import ExperimentTracker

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
    if task == TaskType.CLASSIFICATION.value:
        return "roc_auc"
    if task == TaskType.REGRESSION.value:
        return "rmse"
    # Clustering has no single primary metric; the composite score is the key.
    return "composite"


def composite_scores(metrics_frame: pd.DataFrame) -> pd.Series:
    """Rank clustering runs on one weighted, normalised score.

    ``composite = 0.4·silhouette + 0.4·Calinski-Harabasz − 0.2·Davies-Bouldin``
    with each component min-max normalised across the candidate runs (NaN is
    treated as the worst value). This is the *only* clustering ranking rule:
    the leaderboard rank and the promoted partition both come from it.
    """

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

    return (
        0.4 * _norm(metrics_frame["silhouette"], True)
        + 0.4 * _norm(metrics_frame["calinski_harabasz"], True)
        + 0.2 * _norm(metrics_frame["davies_bouldin"], False)
    )


# ---------------------------------------------------------------------------
# Main generator
# ---------------------------------------------------------------------------


def generate_leaderboard(
    task: TaskType | str,
    primary_metric: str | None = None,
    higher_is_better: bool | None = None,
    raw_output_dir: Path | str = "outputs",
    report_dir: Path | str = "docs/reports",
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

    # Parse metrics column into per-run dicts
    df["_metrics"] = df["metrics"].apply(_parse_metrics)
    df["_primary_value"] = df["_metrics"].apply(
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
        record: dict[str, Any] = {
            "rank": row.get("rank"),
            "stage": row.get("stage"),
            "model_family": row.get("model_family"),
            "model_name": row.get("model_name"),
            "primary_value": row.get("_primary_value"),
            "delta_vs_best_baseline": row.get("delta_vs_best_baseline"),
            "run_id": row.get("run_id"),
            "timestamp": row.get("timestamp"),
            "git_commit": row.get("git_commit"),
            "branch": row.get("branch"),
        }
        for key, value in sorted(metrics.items()):
            record[key] = value
        record["params"] = row.get("params")
        rows.append(record)

    pd.DataFrame(rows).to_csv(target, index=False)
    return target


# ---------------------------------------------------------------------------
# Rank computation
# ---------------------------------------------------------------------------


def _higher_is_better_for(task: str) -> bool:
    if task == TaskType.CLASSIFICATION.value:
        return True
    if task == TaskType.REGRESSION.value:
        # Primary metric for ADR regression is RMSE (lower is better).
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
    best_baseline_value = best_baseline_row["_primary_value"]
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
    if task == TaskType.CLUSTERING.value:
        lines.append(
            "Ranking score: composite = 0.4·silhouette + 0.4·Calinski-Harabasz "
            "− 0.2·Davies-Bouldin, min-max normalised across runs."
        )
    lines.append(f"Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')} UTC")
    lines.append("")

    # Section 1: Stage Comparison Summary
    lines.append("## Stage Comparison Summary")
    lines.append("")
    lines.append(
        "| Stage | Model | Primary Metric | Secondary Metrics | "
        "% Gain over Baseline | Train Time | Inference Time |"
    )
    lines.append("|-------|-------|----------------|--------------------|----------------------|------------|----------------|")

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
            f"| {stage} | {model_name} | {primary_str} | {secondary_str} | "
            f"{delta_str} | {train_str} | {inference_str} |"
        )

    lines.append("")

    # Section 2: Top 10 Overall Leaderboard
    lines.append("## Top 10 Overall Leaderboard")
    lines.append("")
    lines.append(
        "| Rank | Run ID | Commit | Stage | Model | Primary Metric | CV Mean | CV Std | Inference |"
    )
    lines.append("|------|--------|--------|-------|-------|----------------|---------|--------|-----------|")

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
        cv_mean = row["_cv_mean"]
        cv_mean_str = f"{cv_mean:.4f}" if cv_mean and not pd.isna(cv_mean) else "—"
        cv_std = row["_cv_std"]
        cv_std_str = f"{cv_std:.4f}" if cv_std and not pd.isna(cv_std) else "—"
        inference = row["_inference_time"]
        inference_str = f"{inference:.3f}s" if inference and not pd.isna(inference) else "—"

        lines.append(
            f"| {rank} | {run_id} | {commit} | {stage} | {model} | "
            f"{primary_str} | {cv_mean_str} | {cv_std_str} | {inference_str} |"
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


