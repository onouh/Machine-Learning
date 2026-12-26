#!/usr/bin/env python3
"""Run all three hardened Hotel Booking ML benchmarks sequentially on Google Colab.

Produces a unified ``benchmark_summary.json``, per-task metrics JSON/CSV files,
diagnostic PNG plots, ``colab_runtime_metadata.json``, and a single downloadable
``colab_benchmark_artifacts.zip`` (also synced to Google Drive when mounted).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from hotel_booking.utils.colab import (  # noqa: E402
    collect_runtime_metadata,
    ensure_h2_dataset,
    export_colab_bundle,
    try_mount_drive,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Unified ADR regression + cancellation + clustering benchmark for Colab."
    )
    parser.add_argument("--data-path", default="", help="Optional explicit path to H2.csv.")
    parser.add_argument(
        "--output-root",
        default=str(PROJECT_ROOT / "colab_runs" / "main_benchmark"),
        help="Root directory for outputs, reports, figures, and export zip.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Global random seed.")
    parser.add_argument("--reg-trials", type=int, default=30, help="Regression Optuna trials.")
    parser.add_argument("--clf-trials", type=int, default=20, help="Classification Optuna trials.")
    parser.add_argument("--clu-trials", type=int, default=20, help="Clustering Optuna trials.")
    parser.add_argument("--clu-rows", type=int, default=8000, help="Clustering sample size.")
    parser.add_argument("--timeout", type=int, default=600, help="Per-family Optuna timeout (s).")
    parser.add_argument("--quick", action="store_true", help="Fast smoke profile (2-3 trials).")
    parser.add_argument("--mount-drive", action="store_true", help="Mount Google Drive in Colab.")
    parser.add_argument(
        "--drive-root",
        default="/content/drive/MyDrive/hotel_booking_runs",
        help="Google Drive root directory when Drive is mounted.",
    )
    parser.add_argument("--run-name", default="main_benchmark", help="Archive / Drive folder name.")
    return parser.parse_args(argv)


def _load_json_if_exists(path: Path) -> dict[str, Any]:
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    output_root = Path(args.output_root).expanduser()
    report_dir = output_root / "reports"
    figure_dir = output_root / "figures"
    for directory in (output_root, report_dir, figure_dir):
        directory.mkdir(parents=True, exist_ok=True)

    if args.mount_drive:
        try_mount_drive()

    meta = collect_runtime_metadata()
    print("=" * 70)
    print("HOTEL BOOKING ML — FULL CHRONOLOGICAL BENCHMARK SUITE")
    print("=" * 70)
    print("[env]", json.dumps(meta, indent=2))

    data_path = ensure_h2_dataset(
        args.data_path or None,
        mount_drive=args.mount_drive,
        cache_path=PROJECT_ROOT / "data" / "raw" / "H2.csv",
    )

    reg_trials = min(args.reg_trials, 3) if args.quick else args.reg_trials
    clf_trials = min(args.clf_trials, 2) if args.quick else args.clf_trials
    clu_trials = min(args.clu_trials, 2) if args.quick else args.clu_trials

    # Task 1: ADR Regression (booking-date split + checkout embargo + OTB + recency weights)
    reg_root = output_root / "regression"
    reg_out = reg_root / "outputs"
    reg_art = reg_root / "mlartifacts"
    for d in (reg_root, reg_out, reg_art):
        d.mkdir(parents=True, exist_ok=True)
    reg_uri = f"sqlite:///{(reg_root / 'mlflow.db').resolve()}"
    os.environ["MLFLOW_TRACKING_URI"] = reg_uri
    os.environ["MLFLOW_ARTIFACT_ROOT"] = str(reg_art.resolve())

    from hotel_booking.regression.runner import run_regression_pipeline

    run_regression_pipeline(
        data_path=str(data_path),
        mlflow_uri=reg_uri,
        artifact_root=str(reg_art),
        output_dir=str(reg_out),
        report_dir=str(report_dir),
        figure_dir=str(figure_dir),
        n_trials=reg_trials,
        timeout_sec=args.timeout,
        seed=args.seed,
        n_splits=4,
        tuning_folds=4,
        min_train_checkout_days=365,
        use_otb=True,
        use_season_priors=False,
        recency_half_life_days=365.0,
        run_ensemble=True,
        run_sensitivity=not args.quick,
        quick=args.quick,
        tune_top_k=7,
    )

    # Task 2: Cancellation Classification (booking-date split + embargo + leak-free ensembles)
    clf_root = output_root / "classification"
    clf_out = clf_root / "outputs"
    clf_art = clf_root / "mlartifacts"
    for d in (clf_root, clf_out, clf_art):
        d.mkdir(parents=True, exist_ok=True)
    clf_uri = f"sqlite:///{(clf_root / 'mlflow.db').resolve()}"
    os.environ["MLFLOW_TRACKING_URI"] = clf_uri
    os.environ["MLFLOW_ARTIFACT_ROOT"] = str(clf_art.resolve())

    from hotel_booking.classification.runner import run_classification_pipeline

    run_classification_pipeline(
        data_path=str(data_path),
        mlflow_uri=clf_uri,
        artifact_root=str(clf_art),
        output_dir=str(clf_out),
        report_dir=str(report_dir),
        figure_dir=str(figure_dir),
        n_trials=clf_trials,
        timeout_sec=args.timeout,
        seed=args.seed,
        n_splits=4,
        tuning_folds=3,
        run_ensemble=True,
        run_sensitivity=not args.quick,
    )

    # Task 3: Booking-Segment Clustering (chronological booking-date split, ArrivalDateYear dropped)
    clu_root = output_root / "clustering"
    clu_out = clu_root / "outputs"
    clu_art = clu_root / "mlartifacts"
    for d in (clu_root, clu_out, clu_art):
        d.mkdir(parents=True, exist_ok=True)
    clu_uri = f"sqlite:///{(clu_root / 'mlflow.db').resolve()}"
    os.environ["MLFLOW_TRACKING_URI"] = clu_uri
    os.environ["MLFLOW_ARTIFACT_ROOT"] = str(clu_art.resolve())

    from hotel_booking.clustering.runner import run_clustering_pipeline

    run_clustering_pipeline(
        data_path=str(data_path),
        mlflow_uri=clu_uri,
        artifact_root=str(clu_art),
        output_dir=str(clu_out),
        report_dir=str(report_dir),
        figure_dir=str(figure_dir),
        n_trials=clu_trials,
        timeout_sec=args.timeout,
        seed=args.seed,
        n_rows=args.clu_rows,
        pca_components=10,
        run_consensus=True,
    )

    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "run_name": args.run_name,
        "runtime_metadata": meta,
        "regression": _load_json_if_exists(report_dir / "regression_holdout_metrics.json"),
        "classification": _load_json_if_exists(report_dir / "classification_holdout_metrics.json"),
        "clustering": _load_json_if_exists(report_dir / "clustering_holdout_metrics.json"),
    }
    summary_path = report_dir / "benchmark_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    export_colab_bundle(
        output_root=output_root,
        report_dir=report_dir,
        figure_dir=figure_dir,
        run_name="colab_benchmark",
        drive_root=args.drive_root,
        metadata=meta,
    )
    print(f"[done] Unified summary -> {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
