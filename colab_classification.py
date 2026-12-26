#!/usr/bin/env python3
"""Run the hardened cancellation classification pipeline on Google Colab."""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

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
        description="IsCanceled classification pipeline (Colab-compatible launcher)."
    )
    parser.add_argument("--data-path", default="", help="Optional explicit path to H2.csv.")
    parser.add_argument(
        "--output-root",
        default=str(PROJECT_ROOT / "colab_runs" / "classification_latest"),
        help="Persistent directory for MLflow DB, outputs, reports, figures, and export zip.",
    )
    parser.add_argument("--n-trials", type=int, default=20, help="Optuna trials per family.")
    parser.add_argument("--timeout", type=int, default=900, help="Optuna timeout (s) per family.")
    parser.add_argument("--n-splits", type=int, default=4, help="Forward-chaining CV folds.")
    parser.add_argument(
        "--tuning-folds", type=int, default=3, help="CV folds during Optuna tuning."
    )
    parser.add_argument("--seed", type=int, default=42, help="Global random seed.")
    parser.add_argument("--quick", action="store_true", help="Cap trials to 2 for smoke runs.")
    parser.add_argument("--no-ensemble", action="store_true", help="Skip ensemble evaluation.")
    parser.add_argument("--no-sensitivity", action="store_true", help="Skip OOF sensitivity sweep.")
    parser.add_argument(
        "--duplicate-handling",
        choices=("group_folds", "deduplicate_train", "deduplicate_and_group"),
        default="group_folds",
    )
    parser.add_argument("--mount-drive", action="store_true", help="Mount Google Drive in Colab.")
    parser.add_argument(
        "--drive-root",
        default="/content/drive/MyDrive/hotel_booking_runs",
        help="Google Drive root directory when Drive is mounted.",
    )
    parser.add_argument(
        "--run-name", default="classification_main", help="Run folder / archive prefix."
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    output_root = Path(args.output_root).expanduser()
    output_dir = output_root / "outputs"
    report_dir = output_root / "reports"
    figure_dir = output_root / "figures"
    artifact_root = output_root / "mlartifacts"
    for directory in (output_root, output_dir, report_dir, figure_dir, artifact_root):
        directory.mkdir(parents=True, exist_ok=True)

    mlflow_uri = f"sqlite:///{(output_root / 'mlflow.db').resolve()}"
    os.environ["MLFLOW_TRACKING_URI"] = mlflow_uri
    os.environ["MLFLOW_ARTIFACT_ROOT"] = str(artifact_root.resolve())

    if args.mount_drive:
        try_mount_drive()

    meta = collect_runtime_metadata()
    print("[env]", json.dumps(meta, indent=2))
    data_path = ensure_h2_dataset(
        args.data_path or None,
        mount_drive=args.mount_drive,
        cache_path=PROJECT_ROOT / "data" / "raw" / "H2.csv",
    )

    from hotel_booking.classification.runner import run_classification_pipeline

    n_trials = min(args.n_trials, 2) if args.quick else args.n_trials
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    (output_root / "run_manifest.txt").write_text(
        "\n".join(
            [
                f"stamp={stamp}",
                f"run_name={args.run_name}",
                f"data_path={data_path}",
                f"n_trials={n_trials} n_splits={args.n_splits} tuning_folds={args.tuning_folds}",
                f"duplicate_handling={args.duplicate_handling}",
                f"git_commit={meta.get('git_commit')} python={meta.get('python_version')}",
                "",
            ]
        ),
        encoding="utf-8",
    )

    run_classification_pipeline(
        data_path=str(data_path),
        mlflow_uri=mlflow_uri,
        artifact_root=str(artifact_root),
        output_dir=str(output_dir),
        report_dir=str(report_dir),
        figure_dir=str(figure_dir),
        n_trials=n_trials,
        timeout_sec=args.timeout,
        seed=args.seed,
        n_splits=args.n_splits,
        tuning_folds=args.tuning_folds,
        run_ensemble=not args.no_ensemble,
        run_sensitivity=not args.no_sensitivity,
        duplicate_handling=args.duplicate_handling,
    )

    export_colab_bundle(
        output_root=output_root,
        report_dir=report_dir,
        figure_dir=figure_dir,
        run_name=args.run_name,
        drive_root=args.drive_root,
        metadata=meta,
        extra_files=[output_root / "run_manifest.txt"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
