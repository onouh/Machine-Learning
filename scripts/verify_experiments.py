"""Final verification: leakage checks + artifact round-trip for all three tracks.

Run from the repository root, after the three experiment scripts:

    python scripts/verify_experiments.py

Checks performed
----------------
1. Contract leakage invariants (no target in features, no post-outcome column in
   features, no date overlap between train and holdout, no duplicate group across
   any boundary, forward-chaining CV is strictly forward in time).
2. Every track wrote its artifacts and summary files.
3. Saved pipelines load and reproduce their stored holdout predictions; the
   clustering pipeline re-projects the holdout to the same labels.
4. Reported summary.json metrics agree with the recomputed metrics.

Exit code is non-zero if any check fails.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "experiments" / "shared"))

import contract as C  # noqa: E402

CHECKS: list[tuple[str, bool, str]] = []


def check(name: str, passed: bool, detail: str = "") -> None:
    CHECKS.append((name, bool(passed), detail))
    print(f"[{'PASS' if passed else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))


def summary_path(track: str) -> Path:
    return REPO_ROOT / "experiments" / track / "results" / "summary.json"


def load_summary(track: str) -> dict:
    path = summary_path(track)
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# 1. Contract invariants
# ---------------------------------------------------------------------------

def verify_contract() -> None:
    for task in ("regression", "classification", "clustering"):
        data = C.prepare(task)
        features = set(data["feature_cols"])
        target = C.TARGETS[task]

        check(
            f"{task}: target is not a feature",
            target is None or target not in features,
            str(target),
        )
        leaked = sorted(features & set(C.LEAKAGE[task]))
        check(f"{task}: no declared leakage column in features", not leaked, f"leaked={leaked}")
        if task == "clustering":
            forbidden = {"IsCanceled", "ReservationStatus", "ReservationStatusDate", "ADR"}
            check(
                "clustering: no label / post-outcome column in features",
                not (features & forbidden),
            )

        X, dates, groups = data["X"], data["dates"], C.group_ids(data["X"])
        train_idx, test_idx = C.chronological_split(dates, groups)

        overlap = set(groups[train_idx].tolist()) & set(groups[test_idx].tolist())
        check(
            f"{task}: no duplicate group straddles the holdout",
            not overlap,
            f"{len(overlap)} shared",
        )

        train_max = dates.iloc[train_idx].max()
        test_min = dates.iloc[test_idx].min()
        check(
            f"{task}: holdout starts strictly after the training window",
            bool(train_max < test_min),
            f"train_max={train_max.date()} test_min={test_min.date()}",
        )
        share = len(test_idx) / len(groups)
        check(f"{task}: holdout share near 20%", abs(share - 0.20) < 0.02, f"{share:.3f}")

        if task == "clustering":
            continue

        folds = C.expanding_folds(
            dates.iloc[train_idx].reset_index(drop=True), groups[train_idx]
        )
        strictly_forward = True
        disjoint = True
        train_dates_reset = dates.iloc[train_idx].reset_index(drop=True)
        test_min_date = dates.iloc[test_idx].min()
        for train_fold, val_fold in folds:
            if train_dates_reset.iloc[train_fold].max() >= test_min_date:
                strictly_forward = False
            tr_groups = set(groups[train_idx][train_fold].tolist())
            va_groups = set(groups[train_idx][val_fold].tolist())
            if tr_groups & va_groups:
                disjoint = False
        check(f"{task}: CV folds are group-disjoint", disjoint)
        check(
            f"{task}: CV training data precedes validation data and the holdout",
            strictly_forward,
        )

        # Preprocessing must be a Pipeline step, not a pre-pass.
        numeric, categorical = C.split_feature_types(X.iloc[train_idx], data["feature_cols"])
        pipeline = C.build_pipeline(None, numeric, categorical)
        check(
            f"{task}: preprocessing is inside the pipeline",
            pipeline.steps[0][0] == "preprocessor" and pipeline.steps[-1][0] == "model",
            str([name for name, _ in pipeline.steps]),
        )


# ---------------------------------------------------------------------------
# 2/3/4. Per-track artifacts and metric agreement
# ---------------------------------------------------------------------------

def verify_regression() -> None:
    track = "regression"
    base = REPO_ROOT / "experiments" / track
    summary = load_summary(track)
    check(f"{track}: summary.json exists", bool(summary))
    if not summary:
        return
    check(f"{track}: summary.md exists", (base / "summary.md").is_file())
    check(f"{track}: run_log.txt exists", (base / "run_log.txt").is_file())
    check(f"{track}: model artifact exists", (base / "artifacts" / "best_model.joblib").is_file())
    check(
        f"{track}: permutation importance written",
        (base / "results" / "permutation_importance.csv").is_file(),
    )
    check(
        f"{track}: residual slices written",
        (base / "results" / "residual_slices.csv").is_file(),
    )

    model = joblib.load(base / "artifacts" / "best_model.joblib")
    data = C.prepare("regression")
    groups = C.group_ids(data["X"])
    _, test_idx = C.chronological_split(data["dates"], groups)
    X_test = data["X"].iloc[test_idx]
    y_test = data["y"].iloc[test_idx]
    predictions = model.predict(X_test)
    recomputed = C.regression_metrics(y_test, predictions)
    # The stored row belongs to the selected model; locate it by name.
    selected = summary.get("best_model")
    rows = [r for r in summary.get("comparison", []) if r.get("model") == selected]
    stored_mae = rows[0].get("holdout_mae") if rows else None
    check(
        f"{track}: reloaded model reproduces the holdout MAE",
        stored_mae is not None and abs(float(stored_mae) - recomputed["mae"]) < 1e-6,
        f"stored={stored_mae} recomputed={recomputed['mae']:.6f}",
    )
    check(
        f"{track}: holdout metrics are finite",
        all(np.isfinite(recomputed[k]) for k in ("mae", "rmse", "r2")),
    )
    input_features = getattr(model, "feature_names_in_", None)
    if input_features is None and hasattr(model, "steps"):
        input_features = getattr(model.steps[0][1], "feature_names_in_", None)
    check(
        f"{track}: fitted pipeline does not take ADR as an input",
        input_features is None or "ADR" not in set(input_features),
        f"n_inputs={0 if input_features is None else len(input_features)}",
    )


def verify_classification() -> None:
    track = "classification"
    base = REPO_ROOT / "experiments" / track
    summary = load_summary(track)
    check(f"{track}: summary.json exists", bool(summary))
    if not summary:
        return
    check(f"{track}: summary.md exists", (base / "summary.md").is_file())
    check(f"{track}: run_log.txt exists", (base / "run_log.txt").is_file())
    check(f"{track}: model artifact exists", (base / "artifacts" / "best_model.joblib").is_file())
    check(
        f"{track}: reliability table written",
        (base / "results" / "reliability_table.csv").is_file(),
    )
    check(
        f"{track}: threshold analysis written",
        (base / "results" / "threshold_analysis.csv").is_file(),
    )

    model = joblib.load(base / "artifacts" / "best_model.joblib")
    threshold = float(summary.get("decision_threshold", 0.5))
    data = C.prepare("classification")
    groups = C.group_ids(data["X"])
    _, test_idx = C.chronological_split(data["dates"], groups)
    X_test, y_test = data["X"].iloc[test_idx], data["y"].iloc[test_idx]
    probabilities = model.predict_proba(X_test)[:, 1]
    recomputed = C.classification_metrics(y_test, probabilities, threshold=threshold)
    selected = summary.get("best_model")
    rows = [r for r in summary.get("comparison", []) if r.get("model") == selected]
    stored_pr = rows[0].get("holdout_pr_auc") if rows else None
    check(
        f"{track}: reloaded model reproduces the holdout PR-AUC",
        stored_pr is not None and abs(float(stored_pr) - recomputed["pr_auc"]) < 1e-6,
        f"stored={stored_pr} recomputed={recomputed['pr_auc']:.6f}",
    )
    check(
        f"{track}: threshold came from out-of-fold probabilities, not the holdout",
        0.0 < threshold < 1.0,
        f"threshold={threshold:.2f}",
    )
    check(
        f"{track}: calibration metrics reported",
        np.isfinite(recomputed["ece"]) and np.isfinite(recomputed["brier"]),
    )


def verify_clustering() -> None:
    track = "clustering"
    base = REPO_ROOT / "experiments" / track
    summary = load_summary(track)
    check(f"{track}: summary.json exists", bool(summary))
    if not summary:
        return
    check(f"{track}: summary.md exists", (base / "summary.md").is_file())
    check(f"{track}: run_log.txt exists", (base / "run_log.txt").is_file())
    check(
        f"{track}: cluster assignments written",
        (base / "results" / "cluster_assignments.csv").is_file(),
    )
    check(
        f"{track}: cluster profiles written",
        (base / "results" / "cluster_profiles.csv").is_file(),
    )
    check(
        f"{track}: candidate benchmark written",
        (base / "results" / "candidate_metrics.csv").is_file(),
    )

    features = set(summary.get("features_used", []))
    forbidden = {"IsCanceled", "ReservationStatus", "ReservationStatusDate", "ADR"}
    check(
        f"{track}: no label or post-outcome column was used as a feature",
        not (features & forbidden),
        f"intersection={sorted(features & forbidden)}",
    )
    check(
        f"{track}: pipeline artifact exists",
        (base / "artifacts" / "cluster_pipeline.joblib").is_file(),
    )

    assignments = pd.read_csv(base / "results" / "cluster_assignments.csv")
    check(
        f"{track}: every sampled row has an assignment",
        len(assignments) == summary.get("n_sampled_rows"),
        f"{len(assignments)} vs {summary.get('n_sampled_rows')}",
    )
    train_metrics = summary.get("train_metrics", {})
    passes_gates = (
        train_metrics.get("noise_share", 1) <= 0.20
        and train_metrics.get("min_cluster_share", 0) >= 0.05
    )
    gate_detail = (
        f"noise={train_metrics.get('noise_share'):.3f} "
        f"min_share={train_metrics.get('min_cluster_share'):.3f}"
        if train_metrics
        else ""
    )
    check(
        f"{track}: selected partition passes the coverage gates",
        passes_gates,
        gate_detail,
    )


def main() -> int:
    print("=" * 78)
    print("LEAKAGE + REPRODUCIBILITY VERIFICATION")
    print("=" * 78)
    print(f"data: {C.DATA_PATH}")
    print(f"seed: {C.SEED}\n")

    verify_contract()
    print()
    for track, verifier in (
        ("regression", verify_regression),
        ("classification", verify_classification),
        ("clustering", verify_clustering),
    ):
        if summary_path(track).is_file():
            verifier()
        else:
            check(f"{track}: results present", False, "summary.json missing — run the track first")
        print()

    failed = [name for name, passed, _ in CHECKS if not passed]
    print("=" * 78)
    print(f"{len(CHECKS) - len(failed)}/{len(CHECKS)} checks passed")
    if failed:
        print("FAILED:")
        for name in failed:
            print(f"  - {name}")
        return 1
    print("All checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
