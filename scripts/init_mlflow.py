"""Initialize the local MLflow tracking store.

Creates the SQLite database at ``<repo>/mlflow.db`` (or ``MLFLOW_TRACKING_URI``),
the artifact directory, and one experiment per modelling mode::

    python scripts/init_mlflow.py
    mlflow ui --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlartifacts
"""

from __future__ import annotations

import argparse
from pathlib import Path

from hotel_booking.utils.mlflow_utils import (
    configure_mlflow,
    ensure_experiment,
    experiment_name_for_task,
    list_experiments,
)
from hotel_booking.utils.paths import PROJECT_ROOT


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--uri",
        default=None,
        help="Tracking URI (default: MLFLOW_TRACKING_URI or sqlite:///<repo>/mlflow.db).",
    )
    parser.add_argument(
        "--artifact-root",
        default=None,
        help="Artifact directory (default: MLFLOW_ARTIFACT_ROOT or <repo>/mlartifacts).",
    )
    args = parser.parse_args()

    settings = configure_mlflow(args.uri, args.artifact_root)
    for task in ("classification", "regression", "clustering"):
        experiment_id = ensure_experiment(experiment_name_for_task(task), settings)
        print(f"  experiment {experiment_name_for_task(task)} (id={experiment_id})")

    print(f"Tracking URI: {settings.tracking_uri}")
    print(f"Artifacts:    {settings.artifact_root}")
    print(f"Experiments:  {len(list_experiments(settings.tracking_uri))}")
    print("Local UI:     mlflow ui --backend-store-uri " + settings.tracking_uri)
    print(f"Open:         http://127.0.0.1:5000  (run from {Path(PROJECT_ROOT)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
