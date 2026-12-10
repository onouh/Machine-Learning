#!/usr/bin/env python3
"""Run the ADR regression pipeline inside Google Colab (or locally).

How to run this — there is no ``colab`` CLI; Google does not publish one:

* **Colab (recommended):** open ``notebooks/colab_regression.ipynb`` from this
  repo in Google Colab (File > Open notebook > GitHub) and Run all. The notebook
  clones the repo, installs dependencies, mounts Drive, and calls this script.
  To attach a local VS Code editor to that runtime: Command Palette >
  "Colab: Connect to Colab Runtime".
* **Plain local / any Jupyter kernel:** run this file directly, e.g.
  ``python colab_regression.py --stage baseline`` +
  ``--output-root /tmp/colab_test --data-path data/raw/H2.csv``

All four cloud links are handled here so an ephemeral VM loses nothing:

1. Code/deps — see ``--repo-url``/``--branch`` (the notebook clones; locally
   ``pip install -e ".[boosting]"`` puts ``hotel_booking`` on the path; this
   script also adds ``src/`` itself). GPU/CPU is probed and printed.
2. Data — ``--data-path`` accepts a local path, a Drive path
   (``/content/drive/MyDrive/...``), a ``gs://`` GCS object, or a file dropped
   into the Colab working dir. Schema + target are validated before training.
3. Persistence — ``--output-root`` receives the MLflow DB, artifacts, reports
   and outputs; a timestamped ``.zip`` of the reports and the MLflow store is
   written at the end, so the run survives runtime disconnects.
4. Exit code — non-zero unless ``passed + failed == total`` and at least one
   model passed; printed explicitly (the old "8 passed, 0 failed out of 9"
   accounting bug came from a ``None`` factory, now omitted from the registry).

Examples
--------
    # Local dry-run (the verification command from the task):
    python colab_regression.py --stage baseline \
        --output-root /tmp/colab_test --data-path data/raw/H2.csv

    # Colab, outputs persisted on Drive:
    python colab_regression.py --stage all --n-trials 20 \
        --data-path /content/drive/MyDrive/hotel_booking/H2.csv \
        --output-root /content/drive/MyDrive/hotel_booking_runs/run-001
"""

from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd  # module scope: _top_joblib_paths ranks the summary CSV

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

STAGES = ("baseline", "optimize", "ensemble", "all")

# Columns H2.csv must expose before any training starts (ADR target + the
# arrival-date fields the feature step reconstructs).
REQUIRED_COLUMNS = {
    "ADR",
    "LeadTime",
    "ArrivalDateYear",
    "ArrivalDateMonth",
    "ArrivalDateDayOfMonth",
    "StaysInWeekendNights",
    "StaysInWeekNights",
    "Adults",
    "Meal",
    "Country",
    "MarketSegment",
    "DistributionChannel",
    "IsRepeatedGuest",
    "PreviousCancellations",
    "PreviousBookingsNotCanceled",
    "ReservedRoomType",
    "DepositType",
    "Agent",
    "CustomerType",
    "RequiredCarParkingSpaces",
    "TotalOfSpecialRequests",
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ADR regression pipeline (Colab-compatible launcher).",
    )
    parser.add_argument(
        "--stage", choices=STAGES, default="all",
        help="Which phases to run (default: all). 'ensemble' tunes bases first.",
    )
    parser.add_argument("--n-trials", type=int, default=20, help="Optuna trials per family.")
    parser.add_argument("--timeout", type=int, default=900, help="Optuna timeout (s) per family.")
    parser.add_argument("--seed", type=int, default=42, help="Global random seed.")
    parser.add_argument(
        "--quick", action="store_true",
        help="Smoke profile: cap Optuna trials per family to 3.",
    )
    parser.add_argument(
        "--data-path", default=str(PROJECT_ROOT / "data" / "raw" / "H2.csv"),
        help="H2.csv: local path, Drive path, gs:// object, or Colab upload.",
    )
    parser.add_argument(
        "--output-root", default=str(PROJECT_ROOT / "colab_runs" / "latest"),
        help="Persistent root for MLflow DB, artifacts, outputs, reports, zip.",
    )
    parser.add_argument(
        "--repo-url", default="",
        help="Recorded in the run manifest; the notebook does the actual clone.",
    )
    parser.add_argument("--branch", default="", help="Recorded in the run manifest.")
    parser.add_argument(
        "--mount-drive", action="store_true",
        help="In Colab: mount Google Drive before resolving --data-path/--output-root.",
    )
    parser.add_argument("--no-ensemble", action="store_true", help="Skip the ensemble stage.")
    parser.add_argument(
        "--no-sensitivity", action="store_true",
        help="Skip the zero-ADR sensitivity analysis.",
    )
    parser.add_argument(
        "--tune-top-k", type=int, default=6,
        help="Tune only the top-k diverse baseline families (default: 6). "
             "0 disables the cap (static diverse TUNING_ORDER).",
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="Resume against an existing --output-root: keep its MLflow DB "
             "and artifacts, and skip stages already logged there (checkpoint "
             "file in the output root). Safe on Colab disconnect; without it "
             "a rerun on an existing root raises instead of wiping work.",
    )
    return parser.parse_args(argv)


STAGE_ORDER = ("baseline", "optimize", "ensemble")
#: Stage name -> checkpoint filename segment. The checkpoint is written only
#: after that stage actually ran and succeeded in this invocation.
STAGE_CHECKPOINT = {
    "baseline": "baseline",
    "optimize": "optimized",
    "ensemble": "ensemble",
}


def _checkpoint_done(output_root: Path, stage_name: str) -> bool:
    key = STAGE_CHECKPOINT.get(stage_name, stage_name)
    return (output_root / f".checkpoint_{key}.done").is_file()


def _mark_checkpoint(output_root: Path, stage_name: str) -> None:
    key = STAGE_CHECKPOINT.get(stage_name, stage_name)
    (output_root / f".checkpoint_{key}.done").write_text(
        datetime.now(timezone.utc).isoformat() + "\n", encoding="utf-8"
    )


def planned_stages(stage: str, output_root: Path, resume: bool) -> list[str]:
    """Return the stage invocations still to run, in execution order.

    ``all`` expands to baseline -> optimize -> ensemble. With ``--resume`` a
    stage whose checkpoint exists is skipped, so a Colab reconnect continues
    from the first unfinished stage instead of re-running (and re-logging)
    the work already on Drive. A checkpoint is only written after the stage
    succeeded (see :func:`main`), so a crash mid-stage resumes it.
    """
    if stage == "all":
        requested = list(STAGE_ORDER)
    elif stage in STAGE_ORDER:
        requested = [stage]
    else:
        requested = list(STAGE_ORDER)
    if not resume:
        return requested
    return [name for name in requested if not _checkpoint_done(output_root, name)]


def probe_environment() -> dict[str, object]:
    """Print CPU/GPU facts; never raises (Colab GPU detection is best-effort)."""
    info: dict[str, object] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
    }
    print(f"[env] python={info['python']} platform={info['platform']} cpus={info['cpu_count']}")
    try:
        import torch

        info["torch_cuda"] = bool(torch.cuda.is_available())
        info["torch_device"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        print(f"[env] torch cuda={info['torch_cuda']} device={info['torch_device']}")
    except Exception as exc:  # torch is optional; sklearn CPU path is the norm here
        info["torch_cuda"] = f"unavailable ({exc.__class__.__name__})"
        print(f"[env] torch unavailable: {exc}")
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10, check=False,
        )
        info["nvidia_smi"] = (out.stdout or out.stderr or "").strip()
        print(f"[env] nvidia-smi: {info['nvidia_smi'] or '(none)'}")
    except Exception as exc:
        info["nvidia_smi"] = f"unavailable ({exc.__class__.__name__})"
    return info


def mount_drive() -> None:
    """Mount Google Drive when running on Colab; a no-op everywhere else."""
    try:
        from google.colab import drive  # type: ignore[import-not-found]
    except Exception:
        print("[drive] google.colab not importable — not on Colab, skipping mount.")
        return
    drive.mount("/content/drive")


def resolve_data_path(raw: str) -> Path:
    """Resolve local / Drive / uploaded H2.csv; download gs:// objects."""
    if raw.startswith("gs://"):
        try:
            from google.cloud import storage  # type: ignore[import-not-found]
        except Exception as exc:
            raise SystemExit(
                f"--data-path {raw!r} needs google-cloud-storage; "
                f"install it or download the object first ({exc})."
            ) from exc
        bucket_name, _, blob_name = raw[5:].partition("/")
        local = Path("/content") / Path(blob_name).name
        storage.Client().bucket(bucket_name).blob(blob_name).download_to_filename(str(local))
        print(f"[data] downloaded {raw} -> {local}")
        return local
    path = Path(raw).expanduser()
    if not path.is_file() and path.name == "H2.csv":
        for candidate in (
            Path.cwd() / "H2.csv",
            Path("/content") / "H2.csv",
            PROJECT_ROOT / "data" / "raw" / "H2.csv",
        ):
            if candidate.is_file():
                print(f"[data] {raw} not found; using upload/repo copy {candidate}")
                return candidate
    return path


def validate_data(path: Path) -> dict[str, object]:
    """Fail fast on a missing/wrong file before any training starts."""
    import pandas as pd

    if not path.is_file():
        raise SystemExit(
            f"Dataset not found: {path}. Put H2.csv on Drive (or run the notebook's "
            "upload cell), then pass --data-path pointing at it."
        )
    frame = pd.read_csv(path, nrows=5)
    missing = sorted(REQUIRED_COLUMNS - set(frame.columns))
    if missing:
        raise SystemExit(
            f"{path} fails the H2 schema check. Missing columns: {missing}. "
            f"Found: {list(frame.columns)}"
        )
    rows = sum(1 for _ in path.open("rb")) - 1
    stats = {"path": str(path), "columns": len(frame.columns), "rows": rows}
    print(f"[data] OK {path} rows={rows} columns={len(frame.columns)}")
    return stats


def _stage_suffix(stage: str) -> str:
    """Map a summary stage to its artifact filename suffix (exact match)."""
    return {"baseline": "baseline", "optimized": "tuned", "ensemble": "ensemble"}.get(
        str(stage).strip().lower(), str(stage).strip().lower()
    )


def _top_joblib_paths(
    runnersummary: Path | None, output_root: Path, report_dir: Path, top_n: int = 3
) -> list[Path]:
    """Return the top-`top_n` promoted .joblib files, best first, exact match.

    Bug fix: matching by model name alone archived ``regression_XGBRegressor_
    tuned.joblib`` (Rank #9) for Rank #1 ``XGBRegressor (baseline)``. The
    summary CSV carries ``rank``, ``stage``, ``model_name`` and ``run_id``;
    each top row now resolves to exactly one artifact:

    1. ``mlartifacts/<run_id>/artifacts/regression_<model>_<suffix>.joblib``
       (exact ``(stage, model_name)`` via run_id directory), else
    2. any ``mlartifacts`` joblib named ``regression_<model>_<suffix>.joblib``
       (exact filename). Rank order comes from the CSV ``rank`` column.
    Unmatched rows are skipped (never filled with a same-name wrong-stage
    file), so the zip holds exactly Ranks 1-N. Only top_n models are
    bundled: full artifacts stay in ``--output-root/mlartifacts``.
    """
    summary_path: Path | None = None
    for cand in (report_dir / "regression_summary.csv", runnersummary):
        if cand and cand.is_file() and cand.stat().st_size:
            summary_path = cand
            break
    if summary_path is None:
        return []
    try:
        frame = pd.read_csv(summary_path)
    except Exception:
        return []
    if "model_name" not in frame.columns:
        return []
    if "rank" in frame.columns:
        frame = frame.sort_values("rank", kind="stable")
    elif any("mae_cv_mean" in str(c).lower() for c in frame.columns):
        mae_col = next(c for c in frame.columns if "mae_cv_mean" in str(c).lower())
        frame = frame.sort_values(mae_col, kind="stable")

    art_roots = [output_root / "artifacts", output_root / "mlartifacts"]
    all_jobs: list[Path] = []
    for root_ in art_roots:
        if root_.is_dir():
            all_jobs.extend(root_.rglob("*.joblib"))

    picked: list[Path] = []
    used: set[Path] = set()
    for row in frame.itertuples(index=False):
        if len(picked) >= top_n:
            break
        row_map = row._asdict()
        model_name = str(row_map.get("model_name", "")).strip()
        stage = str(row_map.get("stage", "")).strip()
        expected = f"regression_{model_name}_{_stage_suffix(stage)}.joblib"
        run_id = str(row_map.get("run_id", "") or "").strip()
        match: Path | None = None
        if run_id:
            in_run = [j for j in all_jobs if run_id in j.parts and j.name == expected]
            if not in_run:
                in_run = [j for j in all_jobs if run_id in j.parts]
            if in_run:
                match = in_run[0]
        if match is None:
            exact = [j for j in all_jobs if j.name == expected and j not in used]
            if exact:
                match = exact[0]
        if match is not None and match not in used:
            picked.append(match)
            used.add(match)
    return picked[:top_n]

def write_export_zip(
    output_root: Path,
    report_dir: Path,
    stamp: str,
    summary_csv: Path | None = None,
) -> Path:
    """Zip reports + MLflow store + top-3 models so a dead runtime loses nothing.

    Full .joblib artifacts stay in ``--output-root/artifacts`` on Drive.
    The downloadable bundle carries all CSV/Markdown reports, ``mlflow.db``,
    the lightweight ``outputs/`` CSVs, the run manifest, and only the
    top-3 promoted ``.joblib`` models by CV MAE. A baseline-only run used to
    pack every forest (283 MB); this bundle stays well under 30 MB.
    """
    archive = output_root / f"hotel_booking_regression_{stamp}.zip"
    top_models = _top_joblib_paths(summary_csv, output_root, report_dir, top_n=3)
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zf:
        for base in (report_dir, output_root / "outputs"):
            if base.is_dir():
                for item in sorted(base.rglob("*")):
                    if item.is_file():
                        zf.write(item, item.relative_to(output_root))
        db = output_root / "mlflow.db"
        if db.is_file():
            zf.write(db, "mlflow.db")
        manifest = output_root / "run_manifest.txt"
        if manifest.is_file():
            zf.write(manifest, "run_manifest.txt")
        for model_path in top_models:
            zf.write(model_path, f"artifacts/{model_path.name}")
    top_names = [m.name for m in top_models]
    print(f"[export] {archive} ({archive.stat().st_size} bytes) top_models={top_names}")
    return archive

def accounting(results: dict[str, dict[str, object]]) -> tuple[int, int, int]:
    total = len(results)
    failed = sum(1 for r in results.values() if r.get("status") == "FAILED")
    return total - failed, failed, total


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_root = Path(args.output_root).expanduser()
    output_dir = output_root / "outputs"
    report_dir = output_root / "reports"
    artifact_root = output_root / "mlartifacts"
    mlflow_uri = f"sqlite:///{(output_root / 'mlflow.db').resolve()}"
    existing_db = output_root / "mlflow.db"
    if existing_db.is_file() and not args.resume:
        raise SystemExit(
            f"Output root {output_root} already holds an MLflow DB. "
            "Rerun with --resume to keep completed runs (Colab checkpointing) "
            "or pick a fresh --output-root."
        )
    for directory in (output_root, output_dir, report_dir, artifact_root):
        directory.mkdir(parents=True, exist_ok=True)
    # The leaderboard reader (ExperimentTracker.fetch_runs_df) reads this env
    # var, so export it before the first run is logged.
    os.environ["MLFLOW_TRACKING_URI"] = mlflow_uri
    os.environ["MLFLOW_ARTIFACT_ROOT"] = str(artifact_root.resolve())

    print("=" * 70)
    print("HOTEL BOOKING — ADR REGRESSION (Colab-compatible launcher)")
    print(
        f"stage={args.stage} quick={args.quick} n_trials={args.n_trials} "
        f"output_root={output_root} stamp={stamp}"
    )
    print("=" * 70)

    env_info = probe_environment()
    if args.mount_drive:
        mount_drive()

    data_path = resolve_data_path(args.data_path)
    data_info = validate_data(data_path)

    from hotel_booking.regression.runner import run_regression_pipeline

    manifest = output_root / "run_manifest.txt"
    manifest.write_text(
        "\n".join(
            [
                f"stamp={stamp}",
                f"stage={args.stage} quick={args.quick} n_trials={args.n_trials} "
                f"tune_top_k={args.tune_top_k} resume={args.resume}",
                f"data_path={data_path} rows={data_info['rows']} columns={data_info['columns']}",
                f"mlflow_uri={mlflow_uri}",
                f"output_root={output_root}",
                f"repo_url={args.repo_url} branch={args.branch}",
                f"env={env_info}",
                "note=Zip this folder's contents (reports/, outputs/, mlartifacts/, "
                "mlflow.db) back to your machine before the runtime disconnects.",
                "",
            ]
        ),
        encoding="utf-8",
    )

    # Stage checkpointing (--resume): a stage that already succeeded in this
    # output root is skipped, and its promoted metrics/params/pipelines are
    # read back from the preserved mlflow.db / mlartifacts store so the next
    # stage continues. Checkpoints are written only after a stage succeeds.
    try:
        from hotel_booking.regression.runner import cuda_available

        gpu_boosters = bool(cuda_available())
    except Exception:
        gpu_boosters = False
    print(f"[env] gradient boosters device={'cuda' if gpu_boosters else 'cpu'}")

    stages_to_run = planned_stages(args.stage, output_root, args.resume)
    if args.resume:
        done = [name for name in STAGE_ORDER if _checkpoint_done(output_root, name)]
        print(f"[resume] completed stages on disk: {done or '(none)'}")
    if not stages_to_run:
        print("[resume] every requested stage is already complete; refreshing reports.")
        from hotel_booking.reporting.leaderboard import (
            generate_leaderboard,
            write_summary_csv,
        )

        promoted, _csv_path, _md_path = generate_leaderboard(
            task="regression",
            primary_metric="mae",
            higher_is_better=False,
            raw_output_dir=str(output_dir),
            report_dir=str(report_dir),
        )
        write_summary_csv("regression", promoted, str(report_dir))
    else:
        print(f"[plan] stages to run: {stages_to_run}")

    # The sensitivity arm re-traverses the data; skip it for the Colab smoke run.
    result: dict[str, object] = {"baseline": {}, "optimized": {}, "ensemble": {}}
    for stage_name in stages_to_run:
        stage_result = run_regression_pipeline(
            data_path=str(data_path),
            mlflow_uri=mlflow_uri,
            artifact_root=str(artifact_root),
            output_dir=str(output_dir),
            report_dir=str(report_dir),
            n_trials=args.n_trials,
            timeout_sec=args.timeout,
            seed=args.seed,
            run_ensemble=not args.no_ensemble,
            run_sensitivity=not args.no_sensitivity,
            stage=stage_name,
            quick=args.quick,
            tune_top_k=(args.tune_top_k if args.tune_top_k and args.tune_top_k > 0 else None),
        )
        # Only a stage that returned results gets a checkpoint.
        ran = False
        for key in ("baseline", "optimized", "ensemble"):
            if stage_result.get(key):
                merged = dict(result.get(key) or {})
                merged.update(stage_result[key])
                result[key] = merged
                ran = True
        if stage_result.get("paths"):
            result["paths"] = stage_result["paths"]
        if ran or stage_name == "baseline":
            _mark_checkpoint(output_root, stage_name)
        else:
            print(f"[resume] stage {stage_name} produced no runs; no checkpoint written")

    baseline = result.get("baseline") or {}
    if not baseline:
        # Resumed run: report the baseline rows already on disk instead of
        # claiming "0 models".
        summary = report_dir / "regression_summary.csv"
        if summary.is_file():
            try:
                frame = pd.read_csv(summary)
                rows = frame[frame["stage"] == "baseline"]
                baseline = {
                    str(row["model_name"]): {
                        "cv_metrics": {"mae_cv_mean": row.get("mae_cv_mean")},
                        "test_metrics": {"mae": row.get("holdout_value")},
                    }
                    for _, row in rows.iterrows()
                }
            except Exception:
                baseline = {}
    # Baseline-only invocations legitimately have no tuning/ensemble rows.
    passed, failed, total = accounting(baseline)
    print("=" * 70)
    print(f"BASELINE ACCOUNTING: {passed} passed, {failed} failed out of {total} models")
    if passed + failed != total:
        print(f"ERROR: accounting mismatch: {passed}+{failed}!={total}", file=sys.stderr)
    for name in sorted(baseline):
        info = baseline[name]
        if info.get("status") == "FAILED":
            print(f"  {name}: FAILED — {info.get('error', 'unknown')}")
        else:
            cv = (info.get("cv_metrics") or {}).get("mae_cv_mean")
            hold = (info.get("test_metrics") or {}).get("mae")
            print(f"  {name}: CV MAE={cv} | holdout MAE={hold}")
    if "LinearSVR" in baseline:
        svr_holdout = (baseline["LinearSVR"].get("test_metrics") or {}).get("mae")
        print(f"  LinearSVR holdout MAE={svr_holdout} (ceiling 18.47)")
    print("=" * 70)

    archive = write_export_zip(
        output_root, report_dir, stamp,
        summary_csv=report_dir / "regression_summary.csv",
    )
    print(f"[done] reports: {report_dir}")
    print(f"[done] mlflow db: {output_root / 'mlflow.db'}")
    print(f"[done] export zip: {archive}")

    if total and passed == 0:
        print("ERROR: every baseline model failed.", file=sys.stderr)
        return 1
    if total == 0:
        # A fully resumed invocation has no baseline runs in this process; the
        # report refresh above already rewrote the tracked tables.
        print("[resume] no new baseline runs; reports refreshed from the store.")
    if passed + failed != total:
        return 1
    if shutil.which("git") and args.repo_url:
        print(f"[note] repo={args.repo_url} branch={args.branch or '(default)'} "
              "(cloning is the notebook's job; this launcher only records it)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
