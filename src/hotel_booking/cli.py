"""Command-line entry point for the hotel-booking project."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from hotel_booking.experiment.config import TaskType
from hotel_booking.reporting.leaderboard import generate_leaderboard
from hotel_booking.services.analysis import analyze_dataset


def build_parser() -> argparse.ArgumentParser:
    """Build the command parser."""
    parser = argparse.ArgumentParser(
        prog="hotel-booking",
        description="Analyze, validate, and track ML experiments for the City Hotel H2 dataset.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Existing data commands
    for name, help_text in (
        ("analyze", "Print a compact data-quality profile."),
        ("validate", "Check the dataset schema and target labels."),
    ):
        command = subparsers.add_parser(name, help=help_text)
        command.add_argument(
            "--data",
            type=Path,
            default=Path("data/raw/H2.csv"),
            help="Path to H2 CSV (default: data/raw/H2.csv).",
        )

    # New ML infra commands
    infra = subparsers.add_parser(
        "ml-infra",
        help="Verify MLflow/Optuna setup and manage leaderboards.",
    )
    infra_sub = infra.add_subparsers(dest="ml_command", required=True)

    verify = infra_sub.add_parser("verify", help="Verify MLflow/Optuma setup is reachable.")
    verify.add_argument(
        "--uri",
        type=str,
        default="sqlite:///artifacts/metrics.db",
        help="MLflow tracking URI to verify (default: sqlite:///artifacts/metrics.db).",
    )

    ldb = infra_sub.add_parser("leaderboard", help="Regenerate a task leaderboard.")
    ldb.add_argument(
        "task",
        type=str,
        choices=[t.value for t in TaskType],
        help="Task to regenerate leaderboard for.",
    )
    ldb.add_argument(
        "--metric",
        type=str,
        default=None,
        help="Primary metric to rank by (default: task canonical metric).",
    )
    ldb.add_argument(
        "--higher-is-better",
        action="store_true",
        default=None,
        help="Whether higher metric values are better (default: inferred per task).",
    )

    # Regression task runner
    regress = subparsers.add_parser(
        "regression",
        help="Run the ADR regression benchmark (baseline, tuned, ensembles).",
    )
    regress.add_argument(
        "--data", type=Path, default=Path("data/raw/H2.csv"), help="Path to H2 CSV."
    )
    regress.add_argument(
        "--n-trials", type=int, default=20, help="Optuna trials per tuned family."
    )
    regress.add_argument(
        "--timeout", type=int, default=900, help="Optuna timeout (seconds) per family."
    )
    regress.add_argument(
        "--uri",
        type=str,
        default="sqlite:///artifacts/metrics.db",
        help="MLflow tracking URI.",
    )
    regress.add_argument(
        "--artifact-root", type=str, default="artifacts", help="Artifact directory."
    )
    regress.add_argument(
        "--output-dir", type=str, default="outputs", help="Raw run CSV directory."
    )
    regress.add_argument(
        "--report-dir", type=str, default="docs/reports", help="Tracked report directory."
    )
    regress.add_argument("--seed", type=int, default=42, help="Global random seed.")
    regress.add_argument(
        "--no-ensemble", action="store_true", help="Skip ensemble models."
    )

    return parser


def main() -> int:
    """Run a CLI command and return a process exit code."""
    args = build_parser().parse_args()

    if args.command in ("analyze", "validate"):
        if not args.data.is_file():
            print(f"Dataset not found: {args.data}. See data/README.md for setup instructions.")
            return 2

        _, profile, issues = analyze_dataset(args.data)
        if args.command == "analyze":
            print(json.dumps(profile, indent=2))
        else:
            if issues:
                print("Schema validation failed:")
                for issue in issues:
                    print(f"- {issue}")
                return 1
            print(f"Schema validation passed for {args.data}.")
            print(json.dumps({"rows": profile["rows"], "columns": profile["columns"]}, indent=2))
        return 0

    if args.command == "ml-infra":
        return _handle_ml_infra(args)

    if args.command == "regression":
        from hotel_booking.regression.runner import run_regression_pipeline

        if not args.data.is_file():
            print(f"Dataset not found: {args.data}. See data/README.md for setup instructions.")
            return 2
        run_regression_pipeline(
            data_path=str(args.data),
            mlflow_uri=args.uri,
            artifact_root=args.artifact_root,
            output_dir=args.output_dir,
            report_dir=args.report_dir,
            n_trials=args.n_trials,
            timeout_sec=args.timeout,
            seed=args.seed,
            run_ensemble=not args.no_ensemble,
        )
        return 0

    return 0


def _handle_ml_infra(args) -> int:
    """Handle the ml-infra subcommand."""
    if args.ml_command == "verify":
        return _verify_mlflow(args.uri)

    if args.ml_command == "leaderboard":
        higher_is_better = True if args.higher_is_better else None
        try:
            df, csv_path, md_path = generate_leaderboard(
                task=args.task,
                primary_metric=args.metric,
                higher_is_better=higher_is_better,
            )
            print(f"Leaderboard for {args.task}:")
            print(f"  Raw CSV: {csv_path}")
            print(f"  Markdown: {md_path}")
            print(f"  Promoted runs: {len(df)}")
            if not df.empty:
                top = df.sort_values("rank").iloc[0]
                print(f"  Top run: {top.get('model_name')} (rank {int(top['rank'])})")
            return 0
        except Exception as exc:
            print(f"Leaderboard generation failed: {exc}")
            return 1

    return 0


def _verify_mlflow(uri: str) -> int:
    """Verify MLflow tracking URI is reachable and writable."""
    import os

    from mlflow.tracking import MlflowClient

    os.environ["MLFLOW_TRACKING_URI"] = uri
    try:
        client = MlflowClient(tracking_uri=uri)
        experiments = client.search_experiments()
        print(f"MLflow tracking URI: {uri}")
        print(f"Experiments: {len(experiments)}")
        for exp in experiments:
            print(f"  - {exp.name} (id={exp.experiment_id})")
        print("MLflow setup: OK")
        return 0
    except Exception as exc:
        print(f"MLflow setup: FAILED — {exc}")
        return 1
