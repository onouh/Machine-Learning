"""Find saved model artifacts and the report files that describe them.

Artifacts are the self-contained ``Pipeline`` joblibs the runners write via
``ExperimentTracker.log_model_artifact`` (``<task>_<Model>_<suffix>.joblib``)
plus the phase-2 ``experiments/<task>/artifacts/best_model.joblib`` files.
Ranks, CV/holdout metrics and decision thresholds are joined from the tracked
``docs/reports/<task>_summary.csv`` and ``outputs/classification_thresholds.json``.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from hotel_booking.serving.schemas import PRIMARY_METRIC_BY_TASK, TASKS, ModelArtifact
from hotel_booking.utils.paths import PROJECT_ROOT

STAGE_SUFFIXES: dict[str, str] = {
    "baseline": "baseline",
    "tuned": "optimized",
    "optimized": "optimized",
    "ensemble": "ensemble",
}
STAGE_ORDER = {"ensemble": 0, "optimized": 1, "baseline": 2, "experiment": 3, "custom": 4}


def default_artifact_dirs() -> list[Path]:
    return [PROJECT_ROOT / "artifacts", PROJECT_ROOT / "mlartifacts"]


def default_report_dir() -> Path:
    return PROJECT_ROOT / "docs" / "reports"


def default_output_dir() -> Path:
    return PROJECT_ROOT / "outputs"


# ---------------------------------------------------------------------------
# Filename parsing
# ---------------------------------------------------------------------------


def parse_artifact_filename(path: Path) -> tuple[str | None, str, str]:
    """Return ``(task, model_name, stage)`` for an artifact path.

    ``regression_XGBRegressor_tuned.joblib`` -> ``("regression", "XGBRegressor",
    "optimized")``. ``experiments/classification/artifacts/best_model.joblib``
    -> ``("classification", <name from model_metadata.joblib>, "experiment")``.
    Unrecognised names return ``(None, stem, "custom")``.
    """
    stem = path.stem
    if stem == "best_model":
        task = next((p for p in reversed(path.parts) if p in TASKS), None)
        name = "best_model"
        meta = path.with_name("model_metadata.joblib")
        if meta.is_file():
            try:
                import joblib

                data = joblib.load(meta)
                name = str(data.get("model_name") or name)
            except Exception:
                pass
        return task, name, "experiment"

    parts = stem.split("_")
    if len(parts) >= 3 and parts[0] in TASKS and parts[-1] in STAGE_SUFFIXES:
        return parts[0], "_".join(parts[1:-1]), STAGE_SUFFIXES[parts[-1]]
    if len(parts) >= 2 and parts[0] in TASKS:
        return parts[0], "_".join(parts[1:]), "custom"
    return None, stem, "custom"


def _iter_joblibs(root: Path, *, recursive_fallback: bool) -> list[Path]:
    if not root.is_dir():
        return []
    files = sorted(p for p in root.glob("*.joblib") if "metadata" not in p.name)
    if not files and recursive_fallback:
        files = sorted(p for p in root.rglob("*.joblib") if "metadata" not in p.name)
    return files


# ---------------------------------------------------------------------------
# Report metadata
# ---------------------------------------------------------------------------


def _safe_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _read_csv(path: Path) -> pd.DataFrame | None:
    if not path.is_file() or path.stat().st_size == 0:
        return None
    try:
        return pd.read_csv(path)
    except Exception:
        return None


def _summary_index(report_dir: Path) -> dict[tuple[str, str, str], dict[str, Any]]:
    index: dict[tuple[str, str, str], dict[str, Any]] = {}
    for task in TASKS:
        frame = _read_csv(report_dir / f"{task}_summary.csv")
        if frame is None or "model_name" not in frame.columns:
            continue
        for row in frame.to_dict(orient="records"):
            key = (task, str(row.get("model_name")), str(row.get("stage")))
            if key in index:
                continue
            threshold = None
            params = row.get("params")
            if isinstance(params, str) and params.strip().startswith("{"):
                try:
                    threshold = _safe_float(json.loads(params).get("decision_threshold"))
                except (ValueError, AttributeError):
                    threshold = None
            if threshold is None:
                threshold = _safe_float(row.get("decision_threshold"))
            rank = _safe_float(row.get("rank"))
            index[key] = {
                "rank": int(rank) if rank is not None else None,
                "primary_metric_cv": _safe_float(row.get("primary_value")),
                "primary_metric_holdout": _safe_float(row.get("holdout_value")),
                "decision_threshold": threshold,
                "run_id": str(row["run_id"]) if row.get("run_id") else None,
                "git_commit": str(row["git_commit"]) if row.get("git_commit") else None,
                "model_family": row.get("model_family"),
            }
    return index


def _threshold_lookup(output_dir: Path) -> dict[str, float]:
    path = output_dir / "classification_thresholds.json"
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {
        name: float(info["threshold"])
        for name, info in data.items()
        if isinstance(info, dict) and _safe_float(info.get("threshold")) is not None
    }


# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------


def discover_artifacts(
    artifact_dirs: Sequence[str | Path] | None = None,
    report_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
    task: str | None = None,
) -> list[ModelArtifact]:
    """Return every loadable-looking artifact, best-ranked first within each task."""
    explicit = artifact_dirs is not None and len(artifact_dirs) > 0
    roots: list[tuple[Path, str]] = []
    if explicit:
        roots = [(Path(d).expanduser().resolve(), "custom") for d in artifact_dirs or []]
    else:
        roots = [(d, d.name) for d in default_artifact_dirs()]

    candidates: list[tuple[Path, str]] = []
    for root, source in roots:
        for path in _iter_joblibs(root, recursive_fallback=explicit):
            candidates.append((path, source if source != "custom" else str(root)))
    if not explicit:
        for name in TASKS:
            best = PROJECT_ROOT / "experiments" / name / "artifacts" / "best_model.joblib"
            if best.is_file():
                candidates.append((best, f"experiments/{name}"))

    summaries = _summary_index(Path(report_dir) if report_dir else default_report_dir())
    thresholds = _threshold_lookup(Path(output_dir) if output_dir else default_output_dir())

    seen: set[tuple[str, str, str]] = set()
    artifacts: list[ModelArtifact] = []
    for path, source in candidates:
        parsed_task, model_name, stage = parse_artifact_filename(path)
        if parsed_task is None:
            continue
        if task and parsed_task != task:
            continue
        key = (parsed_task, model_name, stage)
        if key in seen:
            continue
        seen.add(key)
        meta = dict(summaries.get(key, {}))
        extra: dict[str, Any] = {}
        if meta.get("model_family"):
            extra["model_family"] = meta.pop("model_family")
        else:
            meta.pop("model_family", None)
        threshold = meta.pop("decision_threshold", None)
        if parsed_task == "classification" and threshold is None:
            threshold = thresholds.get(model_name)
            if threshold is None and stage == "experiment":
                threshold = _experiment_threshold(path)
        stat = path.stat()
        artifacts.append(
            ModelArtifact(
                model_id=f"{parsed_task}/{model_name}/{stage}",
                task=parsed_task,
                model_name=model_name,
                stage=stage,
                path=path,
                source=source,
                size_bytes=stat.st_size,
                modified_at=datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).strftime(
                    "%Y-%m-%d %H:%M UTC"
                ),
                rank=meta.get("rank"),
                primary_metric_name=PRIMARY_METRIC_BY_TASK.get(parsed_task),
                primary_metric_cv=meta.get("primary_metric_cv"),
                primary_metric_holdout=meta.get("primary_metric_holdout"),
                decision_threshold=threshold if parsed_task == "classification" else None,
                run_id=meta.get("run_id"),
                git_commit=meta.get("git_commit"),
                extra_metadata=extra,
            )
        )

    artifacts.sort(
        key=lambda a: (
            TASKS.index(a.task) if a.task in TASKS else 9,
            a.rank is None,
            a.rank if a.rank is not None else 9999,
            STAGE_ORDER.get(a.stage, 9),
            a.model_name,
        )
    )
    return artifacts


def _experiment_threshold(path: Path) -> float | None:
    meta = path.with_name("model_metadata.joblib")
    if not meta.is_file():
        return None
    try:
        import joblib

        return _safe_float(joblib.load(meta).get("decision_threshold"))
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Reports bundle (read-only, never raises on missing files)
# ---------------------------------------------------------------------------


def _first_csv(paths: Iterable[Path]) -> pd.DataFrame | None:
    for path in paths:
        frame = _read_csv(path)
        if frame is not None:
            return frame
    return None


def load_reports_bundle(
    report_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
    experiments_dir: str | Path | None = None,
    colab_runs_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Collect every existing pipeline report into one dict for the UI and CI summary."""
    reports = Path(report_dir) if report_dir else default_report_dir()
    outputs = Path(output_dir) if output_dir else default_output_dir()
    experiments = Path(experiments_dir) if experiments_dir else PROJECT_ROOT / "experiments"
    colab = Path(colab_runs_dir) if colab_runs_dir else PROJECT_ROOT / "colab_runs"

    summaries = {t: f for t in TASKS if (f := _read_csv(reports / f"{t}_summary.csv")) is not None}
    colab_summaries: dict[str, pd.DataFrame] = {}
    prod = _read_csv(colab / "run-v2-prod" / "reports" / "regression_summary.csv")
    if prod is not None:
        colab_summaries["regression_v2_prod"] = prod

    markdown: dict[str, str] = {}
    if reports.is_dir():
        for md in sorted(reports.glob("*.md")):
            try:
                markdown[md.name] = md.read_text(encoding="utf-8")
            except OSError:
                continue

    reg_results = experiments / "regression" / "results"
    clf_results = experiments / "classification" / "results"
    clu_results = experiments / "clustering" / "results"
    thresholds_json: dict[str, Any] = {}
    thresholds_path = outputs / "classification_thresholds.json"
    if thresholds_path.is_file():
        try:
            thresholds_json = json.loads(thresholds_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            thresholds_json = {}

    diagnostics: dict[str, dict[str, Any]] = {
        "regression": {
            "permutation_importance": _read_csv(reg_results / "permutation_importance.csv"),
            "residual_slices": _read_csv(reg_results / "residual_slices.csv"),
            "holdout_diagnostics": _first_csv(
                [
                    reports / "regression_holdout_diagnostics.csv",
                    colab / "run-v2-prod" / "reports" / "regression_holdout_diagnostics.csv",
                ]
            ),
            "cv_folds": _read_csv(reg_results / "cv_folds.csv"),
        },
        "classification": {
            "permutation_importance": _read_csv(clf_results / "permutation_importance.csv"),
            "threshold_analysis": _read_csv(clf_results / "threshold_analysis.csv"),
            "reliability_table": _read_csv(clf_results / "reliability_table.csv"),
            "cv_folds": _read_csv(clf_results / "cv_folds.csv"),
            "thresholds_json": thresholds_json,
        },
        "clustering": {
            "segment_profiles": _first_csv(
                [outputs / "clustering_segment_profiles.csv", clu_results / "cluster_profiles.csv"]
            ),
            "cluster_stability": _first_csv(
                [outputs / "clustering_cluster_stability.csv", clu_results / "stability.csv"]
            ),
            "feature_dominance": _first_csv(
                [
                    outputs / "clustering_feature_dominance.csv",
                    clu_results / "feature_dominance.csv",
                ]
            ),
            "composite_scores": _first_csv(
                [outputs / "clustering_composite_scores.csv", clu_results / "candidate_metrics.csv"]
            ),
        },
    }

    eda_dir = outputs / "eda"
    return {
        "is_demo": False,
        "report_dir": str(reports),
        "summaries": summaries,
        "colab_summaries": colab_summaries,
        "ensemble_breakdown": _read_csv(reports / "ensemble_breakdown.csv"),
        "markdown_reports": markdown,
        "diagnostics": diagnostics,
        "eda_images": sorted(eda_dir.glob("*.png")) if eda_dir.is_dir() else [],
        "eda_column_summary": _read_csv(eda_dir / "column_summary.csv"),
        "has_real_reports": bool(summaries),
    }


def build_demo_reports_bundle() -> dict[str, Any]:
    """Small, clearly-labelled sample bundle so the UI renders on an empty checkout."""
    split = json.dumps(
        {
            "split_policy": "chronological_holdout",
            "cv_policy": "forward_chaining_group_disjoint",
            "grouping": "near_duplicate_booking_key",
            "train_window": "2015-07-01..2017-04-26",
            "holdout_window": "2017-04-27..2017-08-31",
            "train_rows": 1000,
            "holdout_rows": 250,
            "note": "DEMO SAMPLE DATA",
        }
    )

    def frame(rows: list[tuple]) -> pd.DataFrame:
        records = []
        for rank, (stage, family, name, cv, hold, delta) in enumerate(rows, start=1):
            records.append(
                {
                    "rank": rank, "stage": stage, "model_family": family, "model_name": name,
                    "primary_value": cv, "holdout_value": hold, "delta_vs_best_baseline": delta,
                    "run_id": f"demo-{rank:02d}", "git_commit": "demo", "params": split,
                }
            )
        return pd.DataFrame.from_records(records)

    summaries = {
        "regression": frame(
            [
                ("ensemble", "stacking", "StackingRegressor", 16.6, 20.7, -0.6),
                ("optimized", "forest", "RandomForestRegressor", 16.9, 23.7, -0.2),
                ("baseline", "linear", "LinearSVR", 17.2, 18.5, 0.0),
                ("baseline", "gbdt", "HistGradientBoostingRegressor", 17.9, 18.6, 0.8),
                ("baseline", "other", "Ridge", 18.4, 17.7, 1.2),
            ]
        ),
        "classification": frame(
            [
                ("ensemble", "other", "WeightedBlending", 0.873, 0.864, 0.005),
                ("optimized", "forest", "RandomForestClassifier", 0.870, 0.860, 0.003),
                ("baseline", "other", "ExtraTreesClassifier", 0.868, 0.856, 0.0),
                ("baseline", "linear", "LogisticRegression", 0.840, 0.850, -0.027),
            ]
        ),
        "clustering": frame(
            [
                ("optimized", "density", "KMeans", 0.646, None, 0.143),
                ("optimized", "other", "GaussianMixture", 0.576, None, 0.072),
                ("baseline", "density", "KMeans_k3", 0.504, None, 0.0),
            ]
        ),
    }
    diagnostics = {
        "regression": {
            "permutation_importance": pd.DataFrame(
                {"feature": ["ReservedRoomType", "Agent", "LeadTime", "Meal", "Adults"],
                 "importance_mean": [4.6, 4.3, 2.2, 2.1, 1.4],
                 "importance_std": [0.05, 0.08, 0.06, 0.03, 0.04]}
            ),
            "holdout_diagnostics": pd.DataFrame(
                {"slice": ["<=75", "75-125", "125-200", "200-500"],
                 "dimension": ["adr_band"] * 4, "n": [320, 7300, 7200, 870],
                 "mae": [32.7, 9.6, 21.4, 45.8], "bias": [-32.7, 1.8, 19.5, 45.6]}
            ),
            "residual_slices": None,
            "cv_folds": None,
        },
        "classification": {
            "permutation_importance": pd.DataFrame(
                {"feature": ["DepositType", "TotalOfSpecialRequests", "Country", "Agent"],
                 "importance_mean": [0.217, 0.060, 0.056, 0.052],
                 "importance_std": [0.005, 0.002, 0.001, 0.001]}
            ),
            "threshold_analysis": pd.DataFrame(
                {"threshold": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
                 "f1": [0.71, 0.76, 0.77, 0.76, 0.73, 0.68],
                 "precision": [0.56, 0.64, 0.70, 0.75, 0.79, 0.83],
                 "recall": [0.99, 0.94, 0.86, 0.78, 0.68, 0.58],
                 "balanced_accuracy": [0.70, 0.77, 0.79, 0.79, 0.77, 0.74]}
            ),
            "reliability_table": pd.DataFrame(
                {"bin": [0, 1, 2, 3, 4], "mean_predicted": [0.05, 0.25, 0.45, 0.65, 0.85],
                 "observed_rate": [0.03, 0.30, 0.48, 0.62, 0.88], "n": [400, 300, 200, 150, 100]}
            ),
            "cv_folds": None,
            "thresholds_json": {"WeightedBlending": {"threshold": 0.38, "stage": "ensemble"}},
        },
        "clustering": {
            "segment_profiles": pd.DataFrame(
                {"cluster": [0, 1], "bookings": [2870, 3130], "share": [0.48, 0.52],
                 "mean_LeadTime": [135.5, 73.7], "mean_TotalOfSpecialRequests": [0.02, 0.95],
                 "top_MarketSegment": ["Offline TA/TO", "Online TA"]}
            ),
            "cluster_stability": None,
            "feature_dominance": pd.DataFrame(
                {"feature": ["MarketSegment", "Agent", "TotalOfSpecialRequests"],
                 "mutual_info": [0.53, 0.39, 0.30], "mutual_info_share": [0.22, 0.16, 0.12]}
            ),
            "composite_scores": None,
        },
    }
    return {
        "is_demo": True,
        "report_dir": "(demo)",
        "summaries": summaries,
        "colab_summaries": {},
        "ensemble_breakdown": pd.DataFrame(
            {"task": ["regression"], "ensemble": ["StackingRegressor"],
             "constituents": ["RandomForestRegressor; ExtraTreesRegressor; XGBRegressor"],
             "meta_learner": ["Ridge (stacked on OOF)"], "cv_mean": [16.6], "holdout": [20.7]}
        ),
        "markdown_reports": {
            "final_recommendation.md": "# Demo report\n\n**DEMO SAMPLE DATA** — run "
            "`python main.py run --task all` to produce real reports.\n"
        },
        "diagnostics": diagnostics,
        "eda_images": [],
        "eda_column_summary": None,
        "has_real_reports": False,
    }
