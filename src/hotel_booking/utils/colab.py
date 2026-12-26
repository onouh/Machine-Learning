"""Google Colab runtime metadata, dataset bootstrapping, and artifact export helpers."""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import urllib.request
import zipfile
from datetime import datetime, timezone
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any

import pandas as pd

from hotel_booking.data.validate import EXPECTED_COLUMNS, validate_schema

REPO_URL = "https://github.com/onouh/Machine-Learning.git"
TIDYTUESDAY_URL = (
    "https://raw.githubusercontent.com/rfordatascience/tidytuesday/"
    "d75aaa0d31596ad6487ae0db20138067d301e031/data/2020/2020-02-11/hotels.csv"
)
EXPECTED_H2_ROWS = 79330

# Exact 1-to-1 rename map from TidyTuesday snake_case columns to H2.csv PascalCase headers.
TIDYTUESDAY_TO_H2_COLUMNS: dict[str, str] = {
    "is_canceled": "IsCanceled",
    "lead_time": "LeadTime",
    "arrival_date_year": "ArrivalDateYear",
    "arrival_date_month": "ArrivalDateMonth",
    "arrival_date_week_number": "ArrivalDateWeekNumber",
    "arrival_date_day_of_month": "ArrivalDateDayOfMonth",
    "stays_in_weekend_nights": "StaysInWeekendNights",
    "stays_in_week_nights": "StaysInWeekNights",
    "adults": "Adults",
    "children": "Children",
    "babies": "Babies",
    "meal": "Meal",
    "country": "Country",
    "market_segment": "MarketSegment",
    "distribution_channel": "DistributionChannel",
    "is_repeated_guest": "IsRepeatedGuest",
    "previous_cancellations": "PreviousCancellations",
    "previous_bookings_not_canceled": "PreviousBookingsNotCanceled",
    "reserved_room_type": "ReservedRoomType",
    "assigned_room_type": "AssignedRoomType",
    "booking_changes": "BookingChanges",
    "deposit_type": "DepositType",
    "agent": "Agent",
    "company": "Company",
    "days_in_waiting_list": "DaysInWaitingList",
    "customer_type": "CustomerType",
    "adr": "ADR",
    "required_car_parking_spaces": "RequiredCarParkingSpaces",
    "total_of_special_requests": "TotalOfSpecialRequests",
    "reservation_status": "ReservationStatus",
    "reservation_status_date": "ReservationStatusDate",
}

_TRACKED_PACKAGES: tuple[str, ...] = (
    "numpy",
    "pandas",
    "scikit-learn",
    "scipy",
    "lightgbm",
    "xgboost",
    "catboost",
    "optuna",
    "mlflow",
    "matplotlib",
    "joblib",
)


def _read_ram_gb() -> float | None:
    """Return total system RAM in GiB from /proc/meminfo or os.sysconf."""
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("MemTotal:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    return round(int(parts[1]) / (1024 * 1024), 2)
    if hasattr(os, "sysconf"):
        try:
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            if isinstance(pages, int) and isinstance(page_size, int) and pages > 0:
                return round((pages * page_size) / (1024**3), 2)
        except (ValueError, OSError):
            return None
    return None


def _git_info() -> dict[str, str]:
    info = {"git_commit": "unknown", "git_branch": "unknown"}
    for key, args in (
        ("git_commit", ["git", "rev-parse", "--short", "HEAD"]),
        ("git_branch", ["git", "rev-parse", "--abbrev-ref", "HEAD"]),
    ):
        try:
            out = subprocess.run(args, capture_output=True, text=True, timeout=5, check=False)
            if out.returncode == 0 and out.stdout.strip():
                info[key] = out.stdout.strip()
        except Exception:
            pass
    return info


def collect_runtime_metadata() -> dict[str, Any]:
    """Capture Colab/host hardware, Python, git, and key package versions."""
    packages: dict[str, str | None] = {}
    for pkg in _TRACKED_PACKAGES:
        try:
            packages[pkg] = importlib_metadata.version(pkg)
        except importlib_metadata.PackageNotFoundError:
            packages[pkg] = None

    gpu_name: str | None = None
    gpu_memory_mb: str | None = None
    nvidia = shutil.which("nvidia-smi")
    if nvidia:
        try:
            proc = subprocess.run(
                [nvidia, "--query-gpu=name,memory.total", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            line = (proc.stdout or "").strip().splitlines()
            if proc.returncode == 0 and line:
                parts = [p.strip() for p in line[0].split(",", 1)]
                gpu_name = parts[0]
                gpu_memory_mb = parts[1] if len(parts) > 1 else None
        except Exception:
            pass

    torch_cuda: bool | str = False
    try:
        import torch  # type: ignore[import-not-found]

        torch_cuda = bool(torch.cuda.is_available())
    except Exception as exc:
        torch_cuda = f"unavailable ({exc.__class__.__name__})"

    meta: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        **_git_info(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "ram_gb": _read_ram_gb(),
        "gpu_name": gpu_name,
        "gpu_memory": gpu_memory_mb,
        "torch_cuda": torch_cuda,
        "in_colab": _is_colab(),
        "packages": packages,
    }
    return meta


def _is_colab() -> bool:
    try:
        import google.colab  # type: ignore[import-not-found]  # noqa: F401

        return True
    except Exception:
        return False


def try_mount_drive(mount_point: str = "/content/drive") -> bool:
    """Mount Google Drive when running inside Google Colab; no-op otherwise."""
    if not _is_colab():
        print("[drive] Not running on Google Colab; skipping Drive mount.")
        return False
    from google.colab import drive  # type: ignore[import-not-found]

    drive.mount(mount_point)
    return (Path(mount_point) / "MyDrive").is_dir()


def normalize_tidytuesday_to_h2(frame: pd.DataFrame) -> pd.DataFrame:
    """Filter TidyTuesday hotel_bookings table to City Hotel and rename to H2 schema."""
    if "hotel" in frame.columns:
        city = frame.loc[frame["hotel"].astype(str).str.strip() == "City Hotel"].copy()
        city = city.drop(columns=["hotel"])
    else:
        city = frame.copy()
    missing_src = sorted(set(TIDYTUESDAY_TO_H2_COLUMNS) - set(city.columns))
    if missing_src:
        raise ValueError(f"Downloaded dataset is missing expected columns: {missing_src}")
    city = city.rename(columns=TIDYTUESDAY_TO_H2_COLUMNS)
    ordered = city[list(EXPECTED_COLUMNS)].reset_index(drop=True)
    return ordered


def _download_h2_from_tidytuesday(dest: Path, url: str = TIDYTUESDAY_URL) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_raw = dest.with_suffix(".tidytuesday.tmp.csv")
    print(f"[data] Downloading pinned António et al. (2019) dataset from {url}")
    urllib.request.urlretrieve(url, tmp_raw)
    try:
        raw = pd.read_csv(tmp_raw, na_values=["NA", "NULL", "null", ""], keep_default_na=True)
        h2 = normalize_tidytuesday_to_h2(raw)
        if len(h2) != EXPECTED_H2_ROWS:
            raise ValueError(
                f"Expected {EXPECTED_H2_ROWS} City Hotel rows from TidyTuesday, got {len(h2)}"
            )
        issues = validate_schema(h2)
        if issues:
            raise ValueError(f"Converted H2 dataset failed schema validation: {issues}")
        h2.to_csv(dest, index=False)
    finally:
        if tmp_raw.exists():
            tmp_raw.unlink()
    print(f"[data] Saved verified City Hotel H2.csv ({len(h2):,} rows, 31 cols) -> {dest}")
    return dest


def ensure_h2_dataset(
    preferred_path: str | Path | None = None,
    *,
    mount_drive: bool = False,
    drive_path: str = "/content/drive/MyDrive/hotel_booking/H2.csv",
    cache_path: str | Path = "data/raw/H2.csv",
    allow_download: bool = True,
    allow_upload: bool = True,
) -> Path:
    """Resolve H2.csv cleanly in a fresh Colab runtime or local repo checkout.

    Resolution order:
    1. Explicit ``preferred_path`` or repo-relative ``data/raw/H2.csv``.
    2. Optional Google Drive mount + ``drive_path`` (when ``mount_drive=True``).
    3. Public download from the pinned TidyTuesday mirror of António et al. (2019),
       filtered to ``City Hotel``, renamed 1-to-1 to ``EXPECTED_COLUMNS``, and validated.
    4. Interactive ``google.colab.files.upload()`` fallback if running inside Colab.
    """
    cache = Path(cache_path)
    candidates: list[Path] = []
    if preferred_path:
        candidates.append(Path(preferred_path).expanduser())
    candidates.extend([cache, Path.cwd() / "H2.csv", Path("/content") / "H2.csv"])

    for cand in candidates:
        if cand.is_file():
            print(f"[data] Using existing H2.csv: {cand}")
            return cand

    if mount_drive and try_mount_drive():
        d_path = Path(drive_path)
        if d_path.is_file():
            print(f"[data] Using Google Drive H2.csv: {d_path}")
            return d_path

    if allow_download:
        try:
            return _download_h2_from_tidytuesday(cache)
        except Exception as exc:
            print(f"[data] Public TidyTuesday download failed ({exc}); checking upload fallback.")

    if allow_upload and _is_colab():
        from google.colab import files  # type: ignore[import-not-found]

        print("[data] Upload H2.csv now:")
        uploaded = files.upload()
        first_name = next(iter(uploaded))
        cache.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(first_name, cache)
        return cache

    raise FileNotFoundError(
        "Could not locate or download H2.csv. Place it at data/raw/H2.csv, pass --data-path, "
        "or mount Google Drive containing hotel_booking/H2.csv."
    )


def export_colab_bundle(
    output_root: str | Path,
    report_dir: str | Path,
    figure_dir: str | Path | None,
    run_name: str,
    *,
    drive_root: str = "/content/drive/MyDrive/hotel_booking_runs",
    metadata: dict[str, Any] | None = None,
    extra_files: list[Path] | None = None,
) -> Path:
    """Persist metrics, plots, and runtime metadata outside Colab's ephemeral storage."""
    out = Path(output_root)
    rep = Path(report_dir)
    fig = Path(figure_dir) if figure_dir is not None else rep / "figures"
    export_dir = out / "export"
    export_reports = export_dir / "reports"
    export_figures = export_dir / "figures"
    export_reports.mkdir(parents=True, exist_ok=True)
    export_figures.mkdir(parents=True, exist_ok=True)

    meta = metadata if metadata is not None else collect_runtime_metadata()
    meta_path = export_dir / "colab_runtime_metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    (rep / "colab_runtime_metadata.json").parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(meta_path, rep / "colab_runtime_metadata.json")

    if rep.is_dir():
        for item in sorted(rep.iterdir()):
            if item.is_file() and item.suffix.lower() in {".json", ".csv", ".md", ".txt"}:
                shutil.copy2(item, export_reports / item.name)
    if fig.is_dir():
        for item in sorted(fig.rglob("*.png")):
            if item.is_file():
                shutil.copy2(item, export_figures / item.name)
    for item in extra_files or []:
        if item.is_file():
            shutil.copy2(item, export_dir / item.name)

    archive = out / f"{run_name}_artifacts.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zf:
        for item in sorted(export_dir.rglob("*")):
            if item.is_file():
                zf.write(item, item.relative_to(export_dir))

    print(f"[export] Wrote artifact bundle: {archive} ({archive.stat().st_size:,} bytes)")

    drive_base = Path(drive_root)
    if drive_base.parent.is_dir() and str(drive_base).startswith("/content/drive/MyDrive"):
        dest_dir = drive_base / run_name
        dest_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(archive, dest_dir / archive.name)
        shutil.copy2(meta_path, dest_dir / meta_path.name)
        for sub_name, sub_dir in (("reports", export_reports), ("figures", export_figures)):
            target_sub = dest_dir / sub_name
            target_sub.mkdir(parents=True, exist_ok=True)
            for item in sorted(sub_dir.glob("*")):
                if item.is_file():
                    shutil.copy2(item, target_sub / item.name)
        print(f"[export] Synced outputs to Google Drive: {dest_dir}")

    return archive
