"""Command-line interface for the hotel-booking project.

The interface is deliberately thin: data inspection lives in
``hotel_booking.services.analysis`` and every modelling mode is dispatched by
``hotel_booking.pipeline.run_pipeline``, which selects the pipeline from the
``--task``/``--mode`` value (classification, regression, clustering, or all).
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

from hotel_booking.experiment.config import TaskType
from hotel_booking.pipeline import (
    ALL_TASKS,
    DEFAULT_DATA_PATH,
    DEFAULT_MLFLOW_URI,
    TASKS,
    PipelineConfig,
    run_pipeline,
)
from hotel_booking.reporting.leaderboard import generate_leaderboard
from hotel_booking.services.analysis import analyze_dataset

DATASET_HELP = "Path to the H2 CSV (default: data/raw/H2.csv)."


def _add_pipeline_args(parser: argparse.ArgumentParser) -> None:
    """Add the arguments accepted by every modelling mode."""
    # Model selection: this single value decides which pipeline runs.
    parser.add_argument(
        "--task",
        "--mode",
        dest="task",
        choices=[*TASKS, ALL_TASKS],
        default="regression",
        help="Model selection: which pipeline to run (default: regression).",
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH, help=DATASET_HELP)
    parser.add_argument("--n-trials", type=int, default=20, help="Optuna trials per family.")
    parser.add_argument(
        "--timeout", type=int, default=900, help="Optuna timeout in seconds per family."
    )
    parser.add_argument("--uri", type=str, default=DEFAULT_MLFLOW_URI, help="MLflow URI.")
    parser.add_argument("--artifact-root", type=str, default="artifacts", help="Artifact dir.")
    parser.add_argument("--output-dir", type=str, default="outputs", help="Raw run dir.")
    parser.add_argument("--report-dir", type=str, default="docs/reports", help="Report dir.")
    parser.add_argument("--seed", type=int, default=42, help="Global random seed.")
    parser.add_argument(
        "--duplicate-handling",
        choices=["group_folds", "deduplicate_train", "deduplicate_and_group"],
        default="group_folds",
        help=(
            "Duplicate-handling mode: group_folds (default), deduplicate_train, "
            "deduplicate_and_group."
        ),
    )
    parser.add_argument(
        "--stage",
        choices=["baseline", "optimize", "ensemble", "all"],
        default="all",
        help="Regression stage(s) to run (default: all). Ignored by other tasks.",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Smoke profile: cap Optuna trials per family (regression only).",
    )
    parser.add_argument(
        "--tune-top-k",
        type=int,
        default=6,
        help="Regression: tune only the top-k diverse baseline families (default: 6).",
    )
    parser.add_argument(
        "--no-ensemble",
        action="store_true",
        help="Skip the ensemble/consensus stage.",
    )
    parser.add_argument(
        "--cv-only",
        action="store_true",
        help="Regression: seal holdout completely (evaluate CV only, never touch holdout).",
    )
    parser.add_argument(
        "--locked-model",
        type=str,
        default=None,
        help="Regression Phase B: evaluate this single locked CV #1 model once on sealed holdout.",
    )
    parser.add_argument(
        "--locked-artifact",
        type=str,
        default=None,
        help="Optional .joblib path for --locked-model to clone and refit on post-embargo train.",
    )
    parser.add_argument(
        "--n-splits",
        type=int,
        default=4,
        help="Regression forward-chaining CV folds (default: 4).",
    )
    parser.add_argument(
        "--min-train-checkout-days",
        type=int,
        default=365,
        help="Regression Fold-1 minimum checkout span in days (default: 365).",
    )
    parser.add_argument(
        "--no-otb",
        action="store_true",
        help="Disable CausalBookingPaceTransformer OTB features.",
    )
    parser.add_argument(
        "--no-season-priors",
        action="store_true",
        help="Disable SettledSeasonPriorTransformer features.",
    )
    parser.add_argument(
        "--recency-half-life",
        type=float,
        default=None,
        help="Optional exponential recency weighting half-life in days.",
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the command parser."""
    parser = argparse.ArgumentParser(
        prog="hotel-booking",
        description="Analyze the City Hotel H2 dataset and run ML pipelines.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Read-only data commands.
    for name, help_text in (
        ("analyze", "Print a compact data-quality profile."),
        ("validate", "Check the dataset schema and target labels."),
    ):
        command = subparsers.add_parser(name, help=help_text)
        command.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH, help=DATASET_HELP)

    # Single modelling entry point; the pipeline is chosen from --task.
    run = subparsers.add_parser(
        "run",
        help="Run the classification, regression, clustering, or all pipelines.",
    )
    _add_pipeline_args(run)

    # Reporting utilities operate on the MLflow store written by the pipelines.
    leaderboard = subparsers.add_parser("leaderboard", help="Regenerate a task leaderboard.")
    leaderboard.add_argument(
        "task", choices=[task.value for task in TaskType], help="Task to rank."
    )
    leaderboard.add_argument("--metric", default=None, help="Override the primary metric.")
    leaderboard.add_argument(
        "--higher-is-better",
        action="store_true",
        default=None,
        help="Override the ranking direction.",
    )
    leaderboard.add_argument("--output-dir", default="outputs", help="Raw run dir.")
    leaderboard.add_argument("--report-dir", default="docs/reports", help="Report dir.")

    eda = subparsers.add_parser("eda", help="Write EDA figures and a column summary.")
    eda.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH, help=DATASET_HELP)
    eda.add_argument("--out", type=Path, default=Path("outputs/eda"), help="Output directory.")

    verify = subparsers.add_parser("verify", help="Verify the MLflow store is reachable.")
    verify.add_argument("--uri", default=DEFAULT_MLFLOW_URI, help="MLflow tracking URI.")

    from hotel_booking.serving.cli_app import add_infer_arguments

    infer = subparsers.add_parser(
        "infer",
        help="Run interactive or JSON live-data inference and model comparison.",
    )
    add_infer_arguments(infer)

    return parser


def main() -> int:
    """Run a CLI command and return a process exit code."""
    args = build_parser().parse_args()

    if args.command in {"analyze", "validate"}:
        return _handle_data_command(args)
    if args.command == "run":
        return _handle_run(args)
    if args.command == "leaderboard":
        return _handle_leaderboard(args)
    if args.command == "eda":
        return _handle_eda(args)
    if args.command == "verify":
        return _verify_mlflow(args.uri)
    if args.command == "infer":
        from hotel_booking.serving.cli_app import handle_infer_args

        return handle_infer_args(args)
    return 0


def _handle_data_command(args: argparse.Namespace) -> int:
    """Profile or validate the dataset without fitting anything."""
    if not args.data.is_file():
        print(f"Dataset not found: {args.data}. See data/README.md for setup instructions.")
        return 2

    # One load/validate/profile pass shared by both read-only commands.
    _, profile, issues = analyze_dataset(args.data)
    if args.command == "analyze":
        print(json.dumps(profile, indent=2))
        return 0

    if issues:
        print("Schema validation failed:")
        for issue in issues:
            print(f"- {issue}")
        return 1
    print(f"Schema validation passed for {args.data}.")
    print(json.dumps({"rows": profile["rows"], "columns": profile["columns"]}, indent=2))
    return 0


def _handle_run(args: argparse.Namespace) -> int:
    """Translate CLI flags into a PipelineConfig and dispatch the pipeline."""
    config = PipelineConfig(
        task=args.task,
        data_path=args.data,
        mlflow_uri=args.uri,
        artifact_root=args.artifact_root,
        output_dir=args.output_dir,
        report_dir=args.report_dir,
        n_trials=args.n_trials,
        timeout_sec=args.timeout,
        seed=args.seed,
        run_ensemble=not args.no_ensemble,
        duplicate_handling=args.duplicate_handling,
        stage=args.stage,
        quick=args.quick,
        tune_top_k=args.tune_top_k if args.tune_top_k and args.tune_top_k > 0 else None,
        cv_only=args.cv_only,
        locked_model=args.locked_model,
        locked_artifact=args.locked_artifact,
        n_splits=args.n_splits,
        min_train_checkout_days=args.min_train_checkout_days,
        use_otb=not args.no_otb,
        use_season_priors=not args.no_season_priors,
        recency_half_life_days=args.recency_half_life,
    )

    # A missing dataset is a user error (exit 2), not a crash.
    try:
        results = run_pipeline(config)
    except FileNotFoundError as exc:
        print(exc)
        return 2
    except RuntimeError as exc:  # raised by pipeline when --task all and some tasks failed
        print(exc)
        return 1
    except Exception as exc:  # unexpected: show the cause, still exit non-zero
        print(f"{args.task} pipeline failed: {exc}", file=sys.stderr)
        traceback.print_exc()
        return 1

    # ``all`` returns one result per task; single modes return their own dict.
    if args.task == ALL_TASKS:
        for name, result in results.items():
            print(f"[{name}] stages={', '.join(k for k in result if k != 'paths')}")
    print(f"Completed pipeline: {args.task}")
    return 0


def _handle_eda(args: argparse.Namespace) -> int:
    """Write the EDA figures and column summary."""
    # Imported here so matplotlib only loads for this command.
    from hotel_booking.data.eda import run_eda

    if not args.data.is_file():
        print(f"Dataset not found: {args.data}. See data/README.md for setup instructions.")
        return 2

    try:
        written = run_eda(args.data, args.out)
    except (OSError, ValueError) as exc:
        print(f"EDA failed: {exc}")
        return 1

    for name, path in written.items():
        print(f"  {name}: {path}")
    return 0


def _handle_leaderboard(args: argparse.Namespace) -> int:
    """Regenerate the raw CSV and Markdown leaderboard for one task."""
    higher_is_better = True if args.higher_is_better else None
    try:
        frame, csv_path, md_path = generate_leaderboard(
            task=args.task,
            primary_metric=args.metric,
            higher_is_better=higher_is_better,
            raw_output_dir=args.output_dir,
            report_dir=args.report_dir,
        )
    except Exception as exc:
        print(f"Leaderboard generation failed: {exc}")
        return 1

    print(f"Leaderboard for {args.task}:")
    print(f"  Raw CSV: {csv_path}")
    print(f"  Markdown: {md_path}")
    print(f"  Promoted runs: {len(frame)}")
    if not frame.empty:
        top = frame.sort_values("rank").iloc[0]
        print(f"  Top run: {top.get('model_name')} (rank {int(top['rank'])})")
    return 0


def _verify_mlflow(uri: str) -> int:
    """Verify the MLflow tracking URI is reachable and list its experiments."""
    import os

    from mlflow.tracking import MlflowClient

    os.environ["MLFLOW_TRACKING_URI"] = uri
    try:
        client = MlflowClient(tracking_uri=uri)
        experiments = client.search_experiments()
        print(f"MLflow tracking URI: {uri}")
        print(f"Experiments: {len(experiments)}")
        for experiment in experiments:
            print(f"  - {experiment.name} (id={experiment.experiment_id})")
        print("MLflow setup: OK")
        return 0
    except Exception as exc:
        print(f"MLflow setup: FAILED — {exc}")
        return 1
