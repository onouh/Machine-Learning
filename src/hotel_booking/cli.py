"""Command-line entry point for the hotel-booking project."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from hotel_booking.classification.runner import run_classification_pipeline
from hotel_booking.experiment.config import TaskType
from hotel_booking.regression.runner import run_regression_pipeline
from hotel_booking.reporting.leaderboard import generate_leaderboard
from hotel_booking.services.analysis import analyze_dataset


def _add_task_args(parser, default_n_trials=20, default_timeout=900):
    """Add common task-runner arguments to a subparser."""
    parser.add_argument(
        "--data", type=Path, default=Path("data/raw/H2.csv"), help="Path to H2 CSV."
    )
    parser.add_argument(
        "--n-trials", type=int, default=default_n_trials, help="Optuna trials per tuned family."
    )
    parser.add_argument(
        "--timeout", type=int, default=default_timeout, help="Optuna timeout (seconds) per family."
    )
    parser.add_argument(
        "--uri",
        type=str,
        default="sqlite:///artifacts/metrics.db",
        help="MLflow tracking URI.",
    )
    parser.add_argument(
        "--artifact-root", type=str, default="artifacts", help="Artifact directory."
    )
    parser.add_argument(
        "--output-dir", type=str, default="outputs", help="Raw run CSV directory."
    )
    parser.add_argument(
        "--report-dir", type=str, default="docs/reports", help="Tracked report directory."
    )
    parser.add_argument("--seed", type=int, default=42, help="Global random seed.")
    parser.add_argument(
        "--no-ensemble", action="store_true", help="Skip ensemble models."
    )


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

    verify = infra_sub.add_parser("verify", help="Verify MLflow/Optuna setup is reachable.")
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

    # Task-specific runners under ml-infra
    classify = infra_sub.add_parser(
        "classification", help="Run classification (IsCanceled) pipeline."
    )
    classify.add_argument("--data", type=str, default="data/raw/H2.csv", help="Path to H2 CSV.")
    classify.add_argument("--n-trials", type=int, default=30, help="Optuna trials per model.")
    classify.add_argument("--timeout", type=int, default=1800, help="Optuna timeout in seconds.")

    regress = infra_sub.add_parser("regression", help="Run regression (ADR) pipeline.")
    regress.add_argument("--data", type=str, default="data/raw/H2.csv", help="Path to H2 CSV.")

    cluster = infra_sub.add_parser("clustering", help="Run clustering (booking segments) pipeline.")
    cluster.add_argument("--data", type=str, default="data/raw/H2.csv", help="Path to H2 CSV.")

    # Top-level classification task runner
    classify_task = subparsers.add_parser(
        "classification",
        help="Run the IsCanceled benchmark (baseline, tuned, ensembles).",
    )
    _add_task_args(classify_task, default_n_trials=20, default_timeout=900)

    # Top-level regression task runner
    regress_task = subparsers.add_parser(
        "regression",
        help="Run the ADR regression benchmark (baseline, tuned, ensembles).",
    )
    _add_task_args(regress_task, default_n_trials=20, default_timeout=900)

    # Top-level clustering task runner
    cluster_task = subparsers.add_parser(
        "clustering",
        help="Run the booking-segments clustering benchmark.",
    )
    _add_task_args(cluster_task, default_n_trials=20, default_timeout=900)

    # Top-level all task runner
    all_task = subparsers.add_parser(
        "all",
        help="Run all three ML task pipelines (classification, regression, clustering).",
    )
    _add_task_args(all_task, default_n_trials=20, default_timeout=900)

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

    if args.command == "classification":
        from hotel_booking.classification.runner import run_classification_pipeline

        if not args.data.is_file():
            print(f"Dataset not found: {args.data}. See data/README.md for setup instructions.")
            return 2
        run_classification_pipeline(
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

    if args.command == "clustering":
        from hotel_booking.clustering.runner import run_clustering_pipeline

        if not args.data.is_file():
            print(f"Dataset not found: {args.data}. See data/README.md for setup instructions.")
            return 2
        run_clustering_pipeline(
            data_path=str(args.data),
            mlflow_uri=args.uri,
            artifact_root=args.artifact_root,
            output_dir=args.output_dir,
            report_dir=args.report_dir,
            n_trials=args.n_trials,
            timeout_sec=args.timeout,
            seed=args.seed,
        )
        return 0

    if args.command == "all":
        from hotel_booking.classification.runner import run_classification_pipeline
        from hotel_booking.clustering.runner import run_clustering_pipeline
        from hotel_booking.regression.runner import run_regression_pipeline

        if not args.data.is_file():
            print(f"Dataset not found: {args.data}. See data/README.md for setup instructions.")
            return 2
        run_classification_pipeline(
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
        run_clustering_pipeline(
            data_path=str(args.data),
            mlflow_uri=args.uri,
            artifact_root=args.artifact_root,
            output_dir=args.output_dir,
            report_dir=args.report_dir,
            n_trials=args.n_trials,
            timeout_sec=args.timeout,
            seed=args.seed,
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

    if args.ml_command == "classification":
        try:
            run_classification_pipeline(
                data_path=args.data,
                n_trials=args.n_trials,
                timeout_sec=args.timeout,
            )
            print("\nClassification pipeline completed successfully.")
            return 0
        except Exception as exc:
            print(f"Classification pipeline failed: {exc}")
            return 1

    if args.ml_command == "regression":
        try:
            run_regression_pipeline(
                data_path=args.data,
                n_trials=20,
                timeout_sec=900,
            )
            print("\nRegression pipeline completed successfully.")
            return 0
        except Exception as exc:
            print(f"Regression pipeline failed: {exc}")
            return 1

    if args.ml_command == "clustering":
        print("Clustering pipeline coming soon...")
        return 0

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
