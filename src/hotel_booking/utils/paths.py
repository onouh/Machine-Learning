"""Filesystem locations shared by every CLI, runner and script.

Defaults are absolute paths anchored at the repository root, so commands behave
the same regardless of the working directory they are launched from. Set
``HOTEL_BOOKING_ROOT`` to point the whole project at another checkout (CI, a
copied tree); individual commands keep their own flags for data/output paths.
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT_ENV_VAR = "HOTEL_BOOKING_ROOT"


def detect_project_root() -> Path:
    """Return the repository root, honouring ``HOTEL_BOOKING_ROOT``.

    Walks up from this module until a ``pyproject.toml`` is found so editable
    installs and plain ``PYTHONPATH=src`` checkouts resolve identically.
    """
    override = os.getenv(ROOT_ENV_VAR)
    if override:
        return Path(override).expanduser().resolve()

    module_path = Path(__file__).resolve()
    for parent in module_path.parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    # src/hotel_booking/utils/paths.py -> repository root.
    return module_path.parents[3]


PROJECT_ROOT = detect_project_root()


def resolve_path(path: str | Path, *, base: Path | None = None) -> Path:
    """Resolve *path* against *base* (default: the project root) if relative."""
    candidate = Path(path).expanduser()
    if candidate.is_absolute():
        return candidate
    return (base or PROJECT_ROOT) / candidate


def default_data_path() -> Path:
    """The City Hotel H2 CSV used by every modelling mode."""
    return PROJECT_ROOT / "data" / "raw" / "H2.csv"


def default_output_dir() -> Path:
    """Directory for raw run dumps (ignored by Git)."""
    return PROJECT_ROOT / "outputs"


def default_report_dir() -> Path:
    """Directory for the tracked Markdown/CSV report deliverables."""
    return PROJECT_ROOT / "docs" / "reports"


def default_artifact_root() -> Path:
    """Default MLflow artifact store (ignored by Git)."""
    return PROJECT_ROOT / "mlartifacts"


def default_tracking_uri() -> str:
    """Default local MLflow tracking store at ``<repo>/mlflow.db``."""
    return f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}"
