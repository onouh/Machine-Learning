#!/usr/bin/env python3
"""Validated on-demand pipeline runner for `.github/workflows/run-models.yml` and local CLI.

Supports all repository tasks (`regression`, `classification`, `clustering`, `eda`,
`evaluate`, `infer`, `all`), execution modes (`smoke`, `fast`, `full`, `ensemble`),
model subsetting, checkpoint resumption, strict input/flag sanitization,
`$GITHUB_STEP_SUMMARY` Markdown output, and structured logs.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from hotel_booking.data.validate import EXPECTED_COLUMNS, validate_schema  # noqa: E402
from hotel_booking.serving import InferenceService  # noqa: E402
from hotel_booking.utils.paths import default_data_path, default_report_dir  # noqa: E402

VALID_TASKS: tuple[str, ...] = (
    "regression",
    "classification",
    "clustering",
    "eda",
    "evaluate",
    "infer",
    "all",
)
VALID_MODES: tuple[str, ...] = ("smoke", "fast", "full", "ensemble")

SHELL_META_CHARS = frozenset({";", "|", "&", "$", "`", ">", "<", "\n", "\r"})
ALLOWED_DUPE_MODES = ("group_folds", "deduplicate_train", "deduplicate_and_group")
ALLOWED_STAGES = ("baseline", "optimize", "ensemble", "all")

ALLOWED_EXTRA_FLAGS: dict[str, str] = {
    "--n-trials": "int",
    "--timeout": "int",
    "--seed": "int",
    "--tune-top-k": "int",
    "--n-splits": "int",
    "--n-rows": "int",
    "--duplicate-handling": "dupe",
    "--stage": "stage",
    "--quick": "bool",
    "--no-ensemble": "bool",
    "--no-sensitivity": "bool",
}


@dataclass(frozen=True)
class DispatchConfig:
    """Validated inputs for one on-demand workflow or local CI run."""

    task: str
    models: list[str]
    models_raw: str
    mode: str
    dataset_path: Path | None
    resume: bool
    extra_args_raw: str
    extra_options: dict[str, Any] = field(default_factory=dict)
    run_dir: Path = Path("outputs/ci_runs/local")


# ---------------------------------------------------------------------------
# Logging helpers
# ---------------------------------------------------------------------------


def _in_gha() -> bool:
    return os.getenv("GITHUB_ACTIONS", "").lower() == "true"


def log_group(title: str) -> None:
    if _in_gha():
        print(f"::group::{title}", flush=True)
    else:
        print(f"\n=== {title} ===", flush=True)


def end_group() -> None:
    if _in_gha():
        print("::endgroup::", flush=True)


def log_info(msg: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
    print(f"[{ts}] [info] {msg}", flush=True)


def log_error(msg: str) -> None:
    if _in_gha():
        print(f"::error::{msg}", file=sys.stderr, flush=True)
    else:
        print(f"[error] {msg}", file=sys.stderr, flush=True)


# ---------------------------------------------------------------------------
# Registry & input validation
# ---------------------------------------------------------------------------


def _known_models_by_task() -> dict[str, list[str]]:
    from hotel_booking.classification.runner import available_model_factories as clf_factories
    from hotel_booking.clustering.runner import baseline_candidates as clu_candidates
    from hotel_booking.regression.runner import available_model_factories as reg_factories

    reg = list(reg_factories().keys()) + [
        "VotingRegressor",
        "StackingRegressor",
        "WeightedBlending",
    ]
    clf = list(clf_factories().keys()) + [
        "VotingClassifier",
        "StackingClassifier",
        "WeightedBlending",
    ]
    clu = [c[0] for c in clu_candidates()] + [
        "KMeans",
        "GaussianMixture",
        "ConsensusKMeans",
    ]
    return {
        "regression": list(dict.fromkeys(reg)),
        "classification": list(dict.fromkeys(clf)),
        "clustering": list(dict.fromkeys(clu)),
    }


def _check_safe_text(label: str, raw: str) -> None:
    if any(ch in SHELL_META_CHARS for ch in raw) or "\x00" in raw:
        raise ValueError(
            f"Unsafe characters detected in {label!r}. Shell metacharacters "
            "(`; | & $ ` > <`) are forbidden."
        )


def parse_extra_args(raw: str) -> dict[str, Any]:
    """Safely parse and validate optional ``extra_args`` against an explicit allowlist."""
    cleaned = raw.strip()
    if not cleaned:
        return {}
    _check_safe_text("extra_args", cleaned)
    try:
        tokens = shlex.split(cleaned)
    except ValueError as exc:
        raise ValueError(f"Could not parse extra_args ({exc})") from exc

    parsed: dict[str, Any] = {}
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if "=" in tok and tok.startswith("--"):
            flag, val = tok.split("=", 1)
            inline = True
        else:
            flag, val = tok, None
            inline = False

        if flag not in ALLOWED_EXTRA_FLAGS:
            allowed = ", ".join(sorted(ALLOWED_EXTRA_FLAGS))
            raise ValueError(
                f"Unsupported flag {flag!r} in extra_args. Allowed flags: {allowed}"
            )

        kind = ALLOWED_EXTRA_FLAGS[flag]
        key = flag.lstrip("-").replace("-", "_")
        if kind == "bool":
            if inline:
                raise ValueError(f"Flag {flag} does not take a value.")
            parsed[key] = True
            i += 1
            continue

        if not inline:
            if i + 1 >= len(tokens):
                raise ValueError(f"Flag {flag} requires a value.")
            val = tokens[i + 1]
            i += 2
        else:
            i += 1

        assert val is not None
        if kind == "int":
            try:
                num = int(val)
            except ValueError as exc:
                raise ValueError(f"Flag {flag} expects an integer, got {val!r}.") from exc
            if num < 1 and flag != "--tune-top-k":
                raise ValueError(f"Flag {flag} must be >= 1, got {num}.")
            if flag == "--tune-top-k" and num < 0:
                raise ValueError(f"Flag {flag} must be >= 0, got {num}.")
            parsed[key] = num
        elif kind == "dupe":
            if val not in ALLOWED_DUPE_MODES:
                raise ValueError(
                    f"Invalid value {val!r} for {flag}; expected {ALLOWED_DUPE_MODES}."
                )
            parsed[key] = val
        elif kind == "stage":
            if val not in ALLOWED_STAGES:
                raise ValueError(
                    f"Invalid value {val!r} for {flag}; expected {ALLOWED_STAGES}."
                )
            parsed[key] = val
    return parsed


def validate_inputs(
    *,
    task: str,
    models: str,
    mode: str,
    dataset_path: str = "",
    resume: bool = False,
    extra_args: str = "",
    run_dir: str | Path | None = None,
) -> DispatchConfig:
    """Validate every workflow input early and fail fast on invalid choices."""
    task_norm = task.strip().lower()
    if task_norm not in VALID_TASKS:
        raise ValueError(f"Unsupported task {task!r}. Expected one of: {', '.join(VALID_TASKS)}.")

    mode_norm = mode.strip().lower()
    if mode_norm not in VALID_MODES:
        raise ValueError(f"Unsupported mode {mode!r}. Expected one of: {', '.join(VALID_MODES)}.")

    _check_safe_text("models", models)
    models_raw = models.strip() or "all"
    requested_models: list[str] = []
    if models_raw.lower() != "all":
        requested_models = [m.strip() for m in models_raw.split(",") if m.strip()]
        if not requested_models:
            raise ValueError("models cannot be empty; pass 'all' or comma-separated model names.")

        registry = _known_models_by_task()
        if task_norm in registry:
            valid_set = set(registry[task_norm])
            scope_label = task_norm
        else:
            valid_set = set().union(*registry.values())
            if task_norm == "infer":
                for art in InferenceService().list_artifacts():
                    valid_set.add(art.model_name)
                    valid_set.add(art.model_id)
            scope_label = task_norm

        # Allow exact model_id or model_name (case-insensitive canonicalisation).
        canonical_map = {v.lower(): v for v in valid_set}
        resolved_models: list[str] = []
        unknown: list[str] = []
        for req in requested_models:
            if req in valid_set:
                resolved_models.append(req)
            elif req.lower() in canonical_map:
                resolved_models.append(canonical_map[req.lower()])
            else:
                unknown.append(req)
        if unknown:
            sample_valid = ", ".join(sorted(valid_set))
            raise ValueError(
                f"Unknown model(s) {unknown} for task={scope_label!r}. "
                f"Supported models: {sample_valid}"
            )
        requested_models = list(dict.fromkeys(resolved_models))

    _check_safe_text("dataset_path", dataset_path)
    ds_clean = dataset_path.strip()
    resolved_dataset: Path | None = None
    if ds_clean:
        candidate = Path(ds_clean).expanduser()
        if not candidate.is_absolute():
            candidate = REPO_ROOT / candidate
        if not candidate.is_file():
            raise FileNotFoundError(
                f"Specified dataset_path does not exist: {candidate}. "
                "Provide a valid CSV path or leave dataset_path empty in smoke mode."
            )
        resolved_dataset = candidate
    else:
        default_ds = default_data_path()
        if default_ds.is_file():
            resolved_dataset = default_ds
        elif task_norm in {"regression", "classification", "clustering", "eda", "all"}:
            if mode_norm != "smoke":
                raise FileNotFoundError(
                    f"Dataset not found at {default_ds} and dataset_path was not provided. "
                    f"Non-smoke mode {mode_norm!r} requires a real dataset."
                )

    extra_options = parse_extra_args(extra_args)
    resolved_run_dir = Path(run_dir) if run_dir else REPO_ROOT / "outputs" / "ci_runs" / (
        f"{task_norm}-{mode_norm}"
    )
    if not resolved_run_dir.is_absolute():
        resolved_run_dir = REPO_ROOT / resolved_run_dir

    return DispatchConfig(
        task=task_norm,
        models=requested_models,
        models_raw=models_raw,
        mode=mode_norm,
        dataset_path=resolved_dataset,
        resume=bool(resume),
        extra_args_raw=extra_args.strip(),
        extra_options=extra_options,
        run_dir=resolved_run_dir,
    )


# ---------------------------------------------------------------------------
# Synthetic smoke dataset & checkpointing
# ---------------------------------------------------------------------------


def generate_synthetic_h2_csv(dest: Path, n_rows: int = 600, seed: int = 42) -> Path:
    """Create a deterministic H2-schema CSV for CI smoke verification."""
    rng = np.random.default_rng(seed)
    lead_time = rng.integers(0, 320, n_rows)
    nights = rng.integers(1, 8, n_rows)
    adults = rng.integers(1, 4, n_rows)
    deposit = rng.choice(["No Deposit", "Non Refund"], n_rows, p=[0.82, 0.18])
    month = rng.choice(
        ["January", "March", "May", "July", "August", "October", "December"], n_rows
    )
    # Chronological years so forward-chaining CV and holdout both have valid blocks.
    year = rng.choice([2015, 2016, 2017], n_rows, p=[0.25, 0.45, 0.30])
    segment = rng.choice(["Online TA", "Direct", "Groups", "Corporate"], n_rows)
    room = rng.choice(["A", "D", "E", "F"], n_rows)
    special_req = rng.integers(0, 4, n_rows)

    cancel_prob = np.clip(
        0.15
        + 0.45 * (deposit == "Non Refund")
        + 0.0012 * lead_time
        - 0.08 * special_req,
        0.03,
        0.95,
    )
    is_canceled = (rng.random(n_rows) < cancel_prob).astype(int)
    adr = np.round(
        np.clip(
            62.0
            + 0.08 * lead_time
            + 6.0 * nights
            + 10.0 * adults
            + 22.0 * np.isin(month, ["July", "August"])
            + 18.0 * (room == "E")
            + 30.0 * (room == "F")
            + rng.normal(0, 6.0, n_rows),
            20.0,
            420.0,
        ),
        2,
    )

    frame = pd.DataFrame(
        {
            "IsCanceled": is_canceled,
            "LeadTime": lead_time,
            "ArrivalDateYear": year,
            "ArrivalDateMonth": month,
            "ArrivalDateWeekNumber": rng.integers(1, 52, n_rows),
            "ArrivalDateDayOfMonth": rng.integers(1, 28, n_rows),
            "StaysInWeekendNights": rng.integers(0, 3, n_rows),
            "StaysInWeekNights": nights,
            "Adults": adults,
            "Children": rng.integers(0, 2, n_rows),
            "Babies": rng.integers(0, 2, n_rows),
            "Meal": rng.choice(["BB", "HB", "SC"], n_rows),
            "Country": rng.choice(["PRT", "GBR", "FRA", "DEU", "ESP"], n_rows),
            "MarketSegment": segment,
            "DistributionChannel": rng.choice(["TA/TO", "Direct", "Corporate"], n_rows),
            "IsRepeatedGuest": rng.integers(0, 2, n_rows),
            "PreviousCancellations": rng.integers(0, 3, n_rows),
            "PreviousBookingsNotCanceled": rng.integers(0, 4, n_rows),
            "ReservedRoomType": room,
            "AssignedRoomType": room,
            "BookingChanges": rng.integers(0, 3, n_rows),
            "DepositType": deposit,
            "Agent": rng.choice(["9", "1", "14", "7", "240"], n_rows),
            "Company": pd.NA,
            "DaysInWaitingList": rng.integers(0, 10, n_rows),
            "CustomerType": rng.choice(["Transient", "Transient-Party", "Contract"], n_rows),
            "ADR": adr,
            "RequiredCarParkingSpaces": rng.integers(0, 2, n_rows),
            "TotalOfSpecialRequests": special_req,
            "ReservationStatus": np.where(is_canceled == 1, "Canceled", "Check-Out"),
            "ReservationStatusDate": "2017-01-01",
        }
    )[list(EXPECTED_COLUMNS)]

    dest.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(dest, index=False)
    issues = validate_schema(frame)
    if issues:
        raise RuntimeError(f"Generated synthetic dataset failed validation: {issues}")
    return dest


def _mode_profile(mode: str, extra: dict[str, Any]) -> dict[str, Any]:
    profiles: dict[str, dict[str, Any]] = {
        "smoke": {
            "stage": "baseline",
            "quick": True,
            "n_trials": 2,
            "timeout_sec": 300,
            "n_splits": 2,
            "tuning_folds": 2,
            "tune_top_k": 2,
            "run_ensemble": False,
            "run_sensitivity": False,
            "n_rows": 500,
            "seed": 42,
            "duplicate_handling": "group_folds",
        },
        "fast": {
            "stage": "all",
            "quick": True,
            "n_trials": 3,
            "timeout_sec": 600,
            "n_splits": 3,
            "tuning_folds": 3,
            "tune_top_k": 3,
            "run_ensemble": False,
            "run_sensitivity": False,
            "n_rows": 3000,
            "seed": 42,
            "duplicate_handling": "group_folds",
        },
        "full": {
            "stage": "all",
            "quick": False,
            "n_trials": 20,
            "timeout_sec": 900,
            "n_splits": 5,
            "tuning_folds": 3,
            "tune_top_k": 6,
            "run_ensemble": True,
            "run_sensitivity": True,
            "n_rows": 8000,
            "seed": 42,
            "duplicate_handling": "group_folds",
        },
        "ensemble": {
            "stage": "ensemble",
            "quick": False,
            "n_trials": 10,
            "timeout_sec": 900,
            "n_splits": 4,
            "tuning_folds": 3,
            "tune_top_k": 4,
            "run_ensemble": True,
            "run_sensitivity": False,
            "n_rows": 8000,
            "seed": 42,
            "duplicate_handling": "group_folds",
        },
    }
    opts = dict(profiles[mode])
    if extra.get("no_ensemble"):
        opts["run_ensemble"] = False
    if extra.get("no_sensitivity"):
        opts["run_sensitivity"] = False
    for key in (
        "n_trials",
        "timeout",
        "seed",
        "tune_top_k",
        "n_splits",
        "n_rows",
        "duplicate_handling",
        "stage",
        "quick",
    ):
        if key in extra:
            target_key = "timeout_sec" if key == "timeout" else key
            opts[target_key] = extra[key]
    return opts


def _checkpoint_path(run_dir: Path, task: str, mode: str) -> Path:
    return run_dir / f".checkpoint_{task}_{mode}.done"


# ---------------------------------------------------------------------------
# Task executors
# ---------------------------------------------------------------------------


def _run_supervised_or_clustering(
    subtask: str,
    config: DispatchConfig,
    opts: dict[str, Any],
    data_path: Path,
) -> dict[str, Any]:
    mlflow_uri = f"sqlite:///{(config.run_dir / 'mlflow.db').resolve()}"
    artifact_root = str((config.run_dir / "artifacts").resolve())
    output_dir = str((config.run_dir / "outputs").resolve())
    report_dir = str((config.run_dir / "reports").resolve())
    os.environ["MLFLOW_TRACKING_URI"] = mlflow_uri
    os.environ["MLFLOW_ARTIFACT_ROOT"] = artifact_root

    ckpt = _checkpoint_path(config.run_dir, subtask, config.mode)
    if config.resume and ckpt.is_file():
        log_info(f"[resume] Skipping {subtask} (checkpoint exists: {ckpt.name})")
        return {"status": "resumed_from_checkpoint", "report_dir": report_dir}

    if subtask == "regression":
        from hotel_booking.regression.runner import (
            TUNING_SPACES,
            available_model_factories,
            run_regression_pipeline,
        )

        factories = available_model_factories()
        baseline_models = (
            {m: factories[m] for m in config.models if m in factories}
            if config.models
            else None
        )
        if config.mode == "smoke" and not config.models:
            # Fast, diverse baseline sweep in smoke mode.
            smoke_names = [
                n for n in ("Ridge", "LinearSVR", "RandomForestRegressor") if n in factories
            ]
            baseline_models = {n: factories[n] for n in smoke_names}
        tuning_names = (
            [m for m in config.models if m in TUNING_SPACES] if config.models else None
        )
        if config.models and baseline_models is not None and not baseline_models:
            baseline_models = None
        result = run_regression_pipeline(
            data_path=str(data_path),
            mlflow_uri=mlflow_uri,
            artifact_root=artifact_root,
            output_dir=output_dir,
            report_dir=report_dir,
            n_trials=opts["n_trials"],
            timeout_sec=opts["timeout_sec"],
            seed=opts["seed"],
            n_splits=opts["n_splits"],
            tuning_folds=opts["tuning_folds"],
            baseline_models=baseline_models,
            tuning_model_names=tuning_names,
            run_ensemble=opts["run_ensemble"],
            run_sensitivity=opts["run_sensitivity"],
            duplicate_handling=opts["duplicate_handling"],
            stage=opts["stage"],
            quick=opts["quick"],
            tune_top_k=opts["tune_top_k"],
            resume=config.resume,
        )
    elif subtask == "classification":
        from hotel_booking.classification.runner import (
            TUNING_SPACES,
            available_model_factories,
            run_classification_pipeline,
        )

        factories = available_model_factories()
        baseline_models = (
            {m: factories[m] for m in config.models if m in factories}
            if config.models
            else None
        )
        if config.mode == "smoke" and not config.models:
            smoke_names = [
                n for n in ("LogisticRegression", "RandomForestClassifier") if n in factories
            ]
            baseline_models = {n: factories[n] for n in smoke_names}
        tuning_names = (
            [m for m in config.models if m in TUNING_SPACES] if config.models else None
        )
        if config.models and baseline_models is not None and not baseline_models:
            baseline_models = None
        if config.mode == "smoke":
            # In smoke mode skip expensive tuning unless optimize/all stage explicitly requested.
            if config.extra_options.get("stage") in (None, "baseline"):
                tuning_names = []
        result = run_classification_pipeline(
            data_path=str(data_path),
            mlflow_uri=mlflow_uri,
            artifact_root=artifact_root,
            output_dir=output_dir,
            report_dir=report_dir,
            n_trials=opts["n_trials"],
            timeout_sec=opts["timeout_sec"],
            seed=opts["seed"],
            n_splits=opts["n_splits"],
            tuning_folds=opts["tuning_folds"],
            baseline_models=baseline_models,
            tuning_model_names=tuning_names,
            run_ensemble=opts["run_ensemble"],
            run_sensitivity=opts["run_sensitivity"],
            duplicate_handling=opts["duplicate_handling"],
        )
    else:  # clustering
        from hotel_booking.clustering.runner import baseline_candidates, run_clustering_pipeline

        candidates = baseline_candidates()
        if config.models:
            selected = [c for c in candidates if c[0] in config.models]
            candidates_override = selected or None
        elif config.mode == "smoke":
            candidates_override = [
                c for c in candidates if c[0] in {"KMeans_k3", "GaussianMixture_k3"}
            ]
        else:
            candidates_override = None
        result = run_clustering_pipeline(
            data_path=str(data_path),
            mlflow_uri=mlflow_uri,
            artifact_root=artifact_root,
            output_dir=output_dir,
            report_dir=report_dir,
            n_trials=opts["n_trials"],
            timeout_sec=opts["timeout_sec"],
            seed=opts["seed"],
            n_rows=opts["n_rows"],
            baseline_candidates_override=candidates_override,
            run_consensus=opts["run_ensemble"],
            duplicate_handling=opts["duplicate_handling"],
        )

    ckpt.write_text(datetime.now(timezone.utc).isoformat() + "\n", encoding="utf-8")
    return {"status": "completed", "report_dir": report_dir, "result": result}


def _run_eda_task(config: DispatchConfig, data_path: Path) -> dict[str, Any]:
    from hotel_booking.data.eda import run_eda
    from hotel_booking.services.analysis import analyze_dataset

    _, profile, issues = analyze_dataset(data_path)
    if issues:
        raise RuntimeError(f"Dataset schema checks failed: {issues}")
    out_dir = config.run_dir / "eda"
    written = run_eda(data_path, out_dir)
    return {
        "status": "completed",
        "profile": profile,
        "written": {k: str(v) for k, v in written.items()},
    }


def _run_evaluate_task(config: DispatchConfig) -> dict[str, Any]:
    from hotel_booking.reporting.leaderboard import generate_leaderboard, write_summary_csv

    report_dir = config.run_dir / "reports"
    output_dir = config.run_dir / "outputs"
    report_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    run_db = config.run_dir / "mlflow.db"
    if run_db.is_file():
        os.environ["MLFLOW_TRACKING_URI"] = f"sqlite:///{run_db.resolve()}"
        evaluated: dict[str, str] = {}
        for task, metric, higher in (
            ("regression", "mae", False),
            ("classification", "avg_precision", True),
            ("clustering", "composite", True),
        ):
            promoted, _, _ = generate_leaderboard(
                task=task,
                primary_metric=metric,
                higher_is_better=higher,
                raw_output_dir=output_dir,
                report_dir=report_dir,
            )
            if not promoted.empty:
                summary = write_summary_csv(task, promoted, report_dir)
                evaluated[task] = str(summary)
        return {"status": "completed", "evaluated_summaries": evaluated}

    # No run-specific MLflow DB: verify & collect tracked docs/reports summaries.
    tracked = default_report_dir()
    copied: dict[str, str] = {}
    for task in ("regression", "classification", "clustering"):
        src = tracked / f"{task}_summary.csv"
        if src.is_file() and src.stat().st_size > 0:
            dst = report_dir / src.name
            dst.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
            copied[task] = str(dst)
    return {"status": "completed", "evaluated_summaries": copied}


def _run_infer_task(
    config: DispatchConfig, opts: dict[str, Any], data_path: Path | None
) -> dict[str, Any]:
    art_dir = config.run_dir / "artifacts"
    search_dirs = [art_dir] if (art_dir.is_dir() and any(art_dir.glob("*.joblib"))) else None
    service = InferenceService(artifact_dirs=search_dirs)
    artifacts = service.list_artifacts()

    if not artifacts and config.mode == "smoke":
        log_info(
            "No saved artifacts found for infer smoke test; training tiny Ridge baseline first."
        )
        smoke_ds = data_path or generate_synthetic_h2_csv(config.run_dir / "synthetic_h2.csv")
        smoke_cfg = DispatchConfig(
            task="regression",
            models=["Ridge"],
            models_raw="Ridge",
            mode="smoke",
            dataset_path=smoke_ds,
            resume=False,
            extra_args_raw="",
            extra_options={},
            run_dir=config.run_dir,
        )
        _run_supervised_or_clustering("regression", smoke_cfg, opts, smoke_ds)
        service = InferenceService(artifact_dirs=[config.run_dir / "artifacts"])
        artifacts = service.list_artifacts()

    if not artifacts:
        raise FileNotFoundError(
            "No runnable model artifacts found for `infer`. Run training first or use mode=smoke."
        )

    if config.models:
        targets = [service.get_artifact(m) for m in config.models]
    else:
        # Pick the top artifact per available task.
        targets = []
        for t in ("regression", "classification"):
            t_arts = [a for a in artifacts if a.task == t]
            if t_arts:
                targets.append(t_arts[0])

    rows: list[dict[str, Any]] = []
    for artifact in targets:
        schema = service.get_schema(artifact)
        for preset_name, payload in schema.sample_presets().items():
            result = service.predict(artifact, payload)
            rows.append(
                {
                    "model_id": result.model_id,
                    "task": result.task,
                    "preset": preset_name,
                    "prediction": result.prediction,
                    "prediction_label": result.prediction_label,
                    "probability": result.probability,
                    "latency_ms": result.latency_ms,
                }
            )

    out_dir = config.run_dir / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "inference_results.json"
    csv_path = out_dir / "inference_results.csv"
    json_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    return {"status": "completed", "rows": rows, "json_path": str(json_path)}


# ---------------------------------------------------------------------------
# Summary writer
# ---------------------------------------------------------------------------


def build_markdown_summary(
    config: DispatchConfig,
    *,
    status: str,
    elapsed_sec: float,
    details: dict[str, Any],
    dataset_label: str,
) -> str:
    """Render a clean Markdown report for ``$GITHUB_STEP_SUMMARY`` and ``summary.md``."""
    git_ref = os.getenv("GITHUB_REF_NAME", "local")
    git_sha = os.getenv("GITHUB_SHA", "local")[:8]
    lines: list[str] = [
        f"## On-Demand ML Run — `{config.task}` ({config.mode})",
        "",
        "| Setting | Value |",
        "|---|---|",
        f"| Status | **{status}** |",
        f"| Task | `{config.task}` |",
        f"| Mode | `{config.mode}` |",
        f"| Models | `{config.models_raw}` |",
        f"| Dataset | `{dataset_label}` |",
        f"| Resume | `{str(config.resume).lower()}` |",
        f"| Extra args | `{config.extra_args_raw or '—'}` |",
        f"| Git ref / SHA | `{git_ref}` @ `{git_sha}` |",
        f"| Duration | `{elapsed_sec:.2f}s` |",
        "",
    ]

    report_dir = config.run_dir / "reports"
    if not report_dir.is_dir() or not any(report_dir.glob("*_summary.csv")):
        report_dir = default_report_dir()

    for task_name in ("regression", "classification", "clustering"):
        summary_csv = report_dir / f"{task_name}_summary.csv"
        if not summary_csv.is_file() or summary_csv.stat().st_size == 0:
            continue
        is_single_model_task = config.task in {"regression", "classification", "clustering"}
        if is_single_model_task and config.task != task_name:
            continue
        df = pd.read_csv(summary_csv)
        if df.empty:
            continue
        lines.extend(
            [
                f"### {task_name.title()} Rankings (Top 10)",
                "",
                "| Rank | Model | Stage | CV Metric | Holdout | Δ vs Baseline |",
                "|---:|---|---|---:|---:|---:|",
            ]
        )
        for _, row in df.sort_values("rank").head(10).iterrows():
            rank = int(row["rank"]) if pd.notna(row.get("rank")) else "—"
            cv = f"{float(row['primary_value']):.4f}" if pd.notna(row.get("primary_value")) else "—"
            hold = (
                f"{float(row['holdout_value']):.4f}" if pd.notna(row.get("holdout_value")) else "—"
            )
            delta = (
                f"{float(row['delta_vs_best_baseline']):+.4f}"
                if pd.notna(row.get("delta_vs_best_baseline"))
                else "—"
            )
            lines.append(
                f"| {rank} | `{row.get('model_name', '')}` | `{row.get('stage', '')}` "
                f"| {cv} | {hold} | {delta} |"
            )
        lines.append("")

    infer_rows = (details.get("infer") or {}).get("rows")
    if infer_rows:
        lines.extend(
            [
                "### Inference Results",
                "",
                "| Model | Preset | Prediction | Probability | Latency (ms) |",
                "|---|---|---|---:|---:|",
            ]
        )
        for row in infer_rows:
            prob = f"{row['probability']:.3f}" if row.get("probability") is not None else "—"
            lines.append(
                f"| `{row['model_id']}` | {row['preset']} | **{row['prediction_label']}** "
                f"| {prob} | {row['latency_ms']:.2f} |"
            )
        lines.append("")

    eda_profile = (details.get("eda") or {}).get("profile")
    if eda_profile:
        lines.extend(
            [
                "### Dataset Profile",
                "",
                f"- Rows: `{eda_profile.get('rows')}` | Columns: `{eda_profile.get('columns')}` "
                f"| Exact duplicates: `{eda_profile.get('exact_duplicate_rows')}`",
                "",
            ]
        )

    return "\n".join(lines).rstrip() + "\n"


def write_step_summary(markdown: str, run_dir: Path) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "summary.md").write_text(markdown, encoding="utf-8")
    gha_summary = os.getenv("GITHUB_STEP_SUMMARY")
    if gha_summary:
        with Path(gha_summary).open("a", encoding="utf-8") as handle:
            handle.write(markdown + "\n")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def execute_dispatch(config: DispatchConfig) -> tuple[int, dict[str, Any]]:
    """Run the validated dispatch configuration and write summary + outputs."""
    config.run_dir.mkdir(parents=True, exist_ok=True)
    opts = _mode_profile(config.mode, config.extra_options)
    data_path = config.dataset_path
    dataset_label = str(data_path) if data_path else "synthetic_smoke"

    if data_path is None and config.task in {
        "regression",
        "classification",
        "clustering",
        "eda",
        "all",
    }:
        data_path = generate_synthetic_h2_csv(
            config.run_dir / "synthetic_h2.csv", seed=opts["seed"]
        )
        dataset_label = f"{data_path} (generated smoke CSV)"
        log_info(f"Generated deterministic synthetic H2 CSV at {data_path}")

    started = time.perf_counter()
    details: dict[str, Any] = {}
    status = "SUCCESS"
    exit_code = 0

    try:
        if config.task == "all":
            for sub in ("regression", "classification", "clustering"):
                log_group(f"Running {sub} ({config.mode})")
                assert data_path is not None
                details[sub] = _run_supervised_or_clustering(sub, config, opts, data_path)
                end_group()
            log_group("Running inference check")
            details["infer"] = _run_infer_task(config, opts, data_path)
            end_group()
        elif config.task in {"regression", "classification", "clustering"}:
            log_group(f"Running {config.task} ({config.mode})")
            assert data_path is not None
            details[config.task] = _run_supervised_or_clustering(
                config.task, config, opts, data_path
            )
            end_group()
        elif config.task == "eda":
            log_group("Running EDA & validation")
            assert data_path is not None
            details["eda"] = _run_eda_task(config, data_path)
            end_group()
        elif config.task == "evaluate":
            log_group("Generating evaluation leaderboards")
            details["evaluate"] = _run_evaluate_task(config)
            end_group()
        elif config.task == "infer":
            log_group("Running batch inference check")
            details["infer"] = _run_infer_task(config, opts, data_path)
            end_group()
    except Exception as exc:
        status = f"FAILED ({type(exc).__name__}: {exc})"
        exit_code = 1
        log_error(str(exc))

    elapsed = time.perf_counter() - started
    markdown = build_markdown_summary(
        config, status=status, elapsed_sec=elapsed, details=details, dataset_label=dataset_label
    )
    write_step_summary(markdown, config.run_dir)
    print(markdown, flush=True)
    return exit_code, details


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="regression")
    parser.add_argument("--models", default="all")
    parser.add_argument("--mode", default="smoke")
    parser.add_argument("--dataset-path", default="")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--extra-args", default="")
    parser.add_argument("--run-dir", default="")
    parser.add_argument("--from-env", action="store_true", help="Read INPUT_* env vars.")
    parser.add_argument("--validate-only", action="store_true", help="Validate inputs and exit.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.from_env:
        task = os.getenv("INPUT_TASK", args.task)
        models = os.getenv("INPUT_MODELS", args.models)
        mode = os.getenv("INPUT_MODE", args.mode)
        dataset_path = os.getenv("INPUT_DATASET_PATH", args.dataset_path)
        resume = os.getenv("INPUT_RESUME", "false").strip().lower() in {"1", "true", "yes"}
        extra_args = os.getenv("INPUT_EXTRA_ARGS", args.extra_args)
        run_dir = os.getenv("RUN_DIR", args.run_dir)
    else:
        task = args.task
        models = args.models
        mode = args.mode
        dataset_path = args.dataset_path
        resume = args.resume
        extra_args = args.extra_args
        run_dir = args.run_dir

    try:
        config = validate_inputs(
            task=task,
            models=models,
            mode=mode,
            dataset_path=dataset_path,
            resume=resume,
            extra_args=extra_args,
            run_dir=run_dir or None,
        )
    except (ValueError, FileNotFoundError) as exc:
        log_error(str(exc))
        return 2

    log_info(
        f"Validated dispatch config: task={config.task} mode={config.mode} "
        f"models={config.models or ['all']} resume={config.resume} run_dir={config.run_dir}"
    )
    if args.validate_only:
        return 0

    exit_code, _ = execute_dispatch(config)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
