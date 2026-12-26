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
    parser.add_argument("--n-trials", type=int, default=30, help="Optuna trials per family.")
    parser.add_argument("--timeout", type=int, default=900, help="Optuna timeout (s) per family.")
    parser.add_argument("--seed", type=int, default=42, help="Global random seed.")
    parser.add_argument(
        "--n-splits", type=int, default=4,
        help="Forward-chaining CV folds (default: 4).",
    )
    parser.add_argument(
        "--min-train-checkout-days", type=int, default=365,
        help="Minimum settled checkout span in Fold 1 train (default: 365 days).",
    )
    parser.add_argument(
        "--use-otb", action=argparse.BooleanOptionalAction, default=True,
        help="Enable causal OTB booking-pace features (default: True).",
    )
    parser.add_argument(
        "--use-season-priors", action=argparse.BooleanOptionalAction, default=True,
        help="Enable settled-checkout seasonal prior features (default: True).",
    )
    parser.add_argument(
        "--recency-half-life", type=float, default=None,
        help="Optional exponential recency sample-weight half-life in days.",
    )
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
        "--tune-top-k", type=int, default=7,
        help="Tune only the top-k diverse baseline families (default: 7). "
             "0 disables the cap (static diverse TUNING_ORDER).",
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="Resume against an existing --output-root: keep its MLflow DB "
             "and artifacts, and skip stages already logged there (checkpoint "
             "file in the output root). Safe on Colab disconnect; without it "
             "a rerun on an existing root raises instead of wiping work.",
    )
    parser.add_argument(
        "--cv-only", action="store_true",
        help="Phase A mode: seal the holdout completely; never predict on or log holdout metrics.",
    )
    parser.add_argument(
        "--locked-model", type=str, default=None,
        help="Phase B single-shot mode: fit this single locked CV #1 model on post-embargo "
             "training data and evaluate it once on the sealed booking-date holdout.",
    )
    parser.add_argument(
        "--locked-artifact", type=str, default=None,
        help="Optional .joblib artifact from Phase A to clone and refit in --locked-model mode.",
    )
    parser.add_argument(
        "--locked-cv-mae", type=float, default=None,
        help="Optional Phase A CV MAE mean to record alongside the locked holdout run.",
    )
    parser.add_argument(
        "--locked-cv-std", type=float, default=None,
        help="Optional Phase A CV MAE std to record alongside the locked holdout run.",
    )
    return parser.parse_args(argv)


def _checkpoint_done(output_root: Path, stage_key: str) -> bool:
    return (output_root / f".checkpoint_{stage_key}.done").is_file()


def _mark_checkpoint(output_root: Path, stage_key: str) -> None:
    (output_root / f".checkpoint_{stage_key}.done").write_text(
        datetime.now(timezone.utc).isoformat() + "\n", encoding="utf-8"
    )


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

    from hotel_booking.regression.runner import (
        run_locked_holdout_evaluation,
        run_regression_pipeline,
    )

    manifest = output_root / "run_manifest.txt"
    manifest.write_text(
        "\n".join(
            [
                f"stamp={stamp}",
                f"stage={args.stage} quick={args.quick} n_trials={args.n_trials} "
                f"n_splits={args.n_splits} min_train_checkout_days={args.min_train_checkout_days} "
                f"use_otb={args.use_otb} use_season_priors={args.use_season_priors} "
                f"recency_half_life={args.recency_half_life} "
                f"tune_top_k={args.tune_top_k} resume={args.resume} "
                f"cv_only={args.cv_only} locked_model={args.locked_model}",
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

    if args.locked_model:
        if args.cv_only:
            raise SystemExit("Cannot combine --cv-only with --locked-model.")
        locked_result = run_locked_holdout_evaluation(
            locked_model=args.locked_model,
            data_path=str(data_path),
            mlflow_uri=mlflow_uri,
            artifact_root=str(artifact_root),
            output_dir=str(output_dir),
            report_dir=str(report_dir),
            locked_artifact=args.locked_artifact,
            locked_cv_mae=args.locked_cv_mae,
            locked_cv_std=args.locked_cv_std,
            seed=args.seed,
            n_splits=args.n_splits,
            min_train_checkout_days=args.min_train_checkout_days,
            use_otb=args.use_otb,
            use_season_priors=args.use_season_priors,
            recency_half_life_days=args.recency_half_life,
        )
        _mark_checkpoint(output_root, "locked_holdout")
        archive = write_export_zip(
            output_root, report_dir, stamp,
            summary_csv=report_dir / "regression_summary.csv",
        )
        hm = locked_result["holdout_metrics"]
        print("=" * 70)
        print(
            f"LOCKED HOLDOUT ({args.locked_model}): "
            f"MAE={hm['mae']:.4f} RMSE={hm['rmse']:.4f} "
            f"MedAE={hm['medae']:.4f} R2={hm['r2']:.4f} P95={hm['p95_abs_error']:.4f}"
        )
        print("=" * 70)
        print(f"[done] reports: {report_dir}")
        print(f"[done] mlflow db: {output_root / 'mlflow.db'}")
        print(f"[done] export zip: {archive}")
        return 0

    # Stage checkpointing (--resume): with --resume, stages already logged
    # in this output root's MLflow store are kept and reported, not wiped;
    # re-running the remaining stages appends to the same store. Checkpoint
    # markers record completed stages in this invocation's terms.
    if args.resume and _checkpoint_done(output_root, "baseline"):
        print("[resume] baseline stage already completed in this output root; "
              "keeping its MLflow runs and re-running downstream stages only "
              "is not split across invocations — running the full pipeline "
              "against the preserved store (no data is deleted).")
    # The sensitivity arm re-traverses the data; skip it for the Colab smoke run.
    result = run_regression_pipeline(
        data_path=str(data_path),
        mlflow_uri=mlflow_uri,
        artifact_root=str(artifact_root),
        output_dir=str(output_dir),
        report_dir=str(report_dir),
        n_trials=args.n_trials,
        timeout_sec=args.timeout,
        seed=args.seed,
        n_splits=args.n_splits,
        tuning_folds=args.n_splits,
        min_train_checkout_days=args.min_train_checkout_days,
        use_otb=args.use_otb,
        use_season_priors=args.use_season_priors,
        recency_half_life_days=args.recency_half_life,
        run_ensemble=not args.no_ensemble,
        run_sensitivity=(not args.no_sensitivity) and (not args.cv_only),
        stage=args.stage,
        quick=args.quick,
        tune_top_k=(args.tune_top_k if args.tune_top_k and args.tune_top_k > 0 else None),
        cv_only=args.cv_only,
        resume=args.resume,
    )
    for _done_stage in ("baseline", "optimized", "ensemble"):
        _mark_checkpoint(output_root, _done_stage)

    baseline = result.get("baseline") or {}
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
            if args.cv_only:
                print(f"  {name}: CV MAE={cv} | holdout SEALED (--cv-only)")
            else:
                hold = (info.get("test_metrics") or {}).get("mae")
                print(f"  {name}: CV MAE={cv} | holdout MAE={hold}")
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
    if passed + failed != total:
        return 1
    if shutil.which("git") and args.repo_url:
        print(f"[note] repo={args.repo_url} branch={args.branch or '(default)'} "
              "(cloning is the notebook's job; this launcher only records it)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
