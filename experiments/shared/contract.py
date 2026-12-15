"""Shared leakage-free data contract for the three Phase-2 benchmark tracks.

This module is the executable form of ``reports/data_contract.md``. Every track
(regression, classification, clustering) imports it so that the target
definition, leakage exclusions, split rule, CV folds and metric definitions are
identical and auditable in one place.

Design decisions that come directly from ``reports/audit_report.md``:

1. **Time-ordered, group-aware holdout.** The previous code used a shuffled
   ``GroupKFold`` holdout. H2's arrival dates span 2015-07-01 -> 2017-08-31, so
   a shuffled split trains on 2017 bookings to predict 2015/2016 bookings
   (99.9% of the old holdout rows predated the training maximum date). The
   holdout here is the chronologically *last* 20% of bookings, with duplicate
   groups assigned to the side of their earliest arrival date, so no group can
   straddle the boundary.
2. **Forward-chaining CV.** Folds expand over contiguous time blocks. No fold
   trains on data that is later than its validation block.
3. **Duplicate grouping.** Exact feature-vector duplicates share one group id;
   the id is used for both the holdout and every CV fold.
4. **All learned transforms live inside the pipeline**, so they are refit on
   each training fold only.
5. **Targets and leakage columns** are declared once, per task, including the
   columns this audit found to be post-outcome or target-adjacent.
"""

from __future__ import annotations

import calendar
import json
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterable, Literal, Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    calinski_harabasz_score,
    confusion_matrix,
    davies_bouldin_score,
    f1_score,
    log_loss,
    mean_absolute_error,
    median_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
    silhouette_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, QuantileTransformer, RobustScaler

# ---------------------------------------------------------------------------
# Paths and global constants
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = REPO_ROOT / "data" / "raw" / "H2.csv"

SEED = 42
N_SPLITS = 3          # forward-chaining validation folds
N_BLOCKS = 6          # contiguous time blocks over the training period
HOLDOUT_SIZE = 0.20
MIN_FREQUENCY = 50    # one-hot rare-level folding threshold

# Rounding used in the tracked summaries so numbers are readable and stable.
ROUND = 4

# ---------------------------------------------------------------------------
# Task definitions
# ---------------------------------------------------------------------------

Task = Literal["regression", "classification", "clustering"]

TARGETS: dict[str, str | None] = {
    "regression": "ADR",
    "classification": "IsCanceled",
    "clustering": None,
}

# Columns dropped from every task: 75,641 / 79,330 (95.3%) missing in H2, so
# one-hot encoding it mostly creates a constant "missing" dummy.
DROP_ALWAYS: frozenset[str] = frozenset({"Company"})

# Documented leakage / post-outcome exclusions, per task.
LEAKAGE: dict[str, frozenset[str]] = {
    # ADR is the target; ReservationStatus/ReservationStatusDate are recorded
    # after the stay; IsCanceled is a second, later outcome label; the three
    # accrual fields change after booking creation.
    "regression": frozenset(
        {
            "ADR",
            "ReservationStatus",
            "ReservationStatusDate",
            "IsCanceled",
            "BookingChanges",
            "DaysInWaitingList",
            "AssignedRoomType",
        }
    ),
    # ReservationStatus agrees exactly with IsCanceled in H2 (Check-Out -> 0,
    # Canceled/No-Show -> 1): direct target leakage.
    "classification": frozenset(
        {
            "IsCanceled",
            "ReservationStatus",
            "ReservationStatusDate",
            "BookingChanges",
            "DaysInWaitingList",
            "AssignedRoomType",
        }
    ),
    # Strictly unsupervised: no labels, no post-outcome fields, and no ADR
    # (ADR is the supervised regression target, so reusing it would make the
    # "unsupervised" partition partly a rediscovery of the other track's label).
    "clustering": frozenset(
        {
            "IsCanceled",
            "ReservationStatus",
            "ReservationStatusDate",
            "ADR",
            "BookingChanges",
            "DaysInWaitingList",
            "AssignedRoomType",
        }
    ),
}

# Columns that are post-outcome and may only be used for profiling/reporting,
# never as model inputs.
PROFILE_ONLY = frozenset({"ADR", "IsCanceled", "ReservationStatus", "ReservationStatusDate"})

_MISSING_TOKENS = {"NULL", "NA", "N/A", ""}
_MONTHS = {name: index for index, name in enumerate(calendar.month_name) if name}


# ---------------------------------------------------------------------------
# Loading and preparation
# ---------------------------------------------------------------------------

def load_raw(path: Path | str = DATA_PATH) -> pd.DataFrame:
    """Load H2 exactly as the repo's ``load_dataset`` does.

    Whitespace is stripped from text columns and the ``NULL``/``NA``/``N/A``
    sentinels become missing values. This mirrors
    ``src/hotel_booking/data/load.py::load_dataset`` so that both the existing
    pipelines and these tracks see the same data.
    """
    frame = pd.read_csv(path, dtype_backend="numpy_nullable")
    for column in frame.select_dtypes(include=["object", "string"]).columns:
        values = frame[column].astype("string").str.strip()
        frame[column] = values.mask(values.str.upper().isin(_MISSING_TOKENS))
    return frame


def arrival_dates(frame: pd.DataFrame) -> pd.Series:
    """Return the stay (arrival) date; the chronological axis for every split."""
    month = (
        frame["ArrivalDateMonth"]
        .astype("string")
        .str.strip()
        .str.title()
        .map(_MONTHS)
    )
    parts = pd.DataFrame(
        {
            "year": frame["ArrivalDateYear"].astype("Int64"),
            "month": month.astype("Int64"),
            "day": frame["ArrivalDateDayOfMonth"].astype("Int64"),
        }
    )
    dates = pd.to_datetime(parts.astype("Int64").astype("int64"), errors="coerce")
    return pd.Series(dates, index=frame.index, name="arrival_date")


def _numeric(series: pd.Series) -> pd.Series:
    values = series.astype("Float64").to_numpy(dtype="float64", na_value=np.nan)
    return pd.Series(values, index=series.index, name=series.name)


def _categorical(series: pd.Series) -> pd.Series:
    values = series.astype("string").to_numpy(dtype=object, na_value=np.nan)
    return pd.Series(values, index=series.index, name=series.name)


def prepare(
    task: Task,
    *,
    path: Path | str = DATA_PATH,
    drop_zero_adr: bool = True,
) -> dict[str, Any]:
    """Return ``X, y, dates, feature_cols`` for *task* under the contract.

    * Rows with a missing/non-positive ADR are excluded from the regression
      task only (documented primary population: 78,122 of 79,330 rows). Pass
      ``drop_zero_adr=False`` for the ADR = 0 sensitivity arm.
    * Clustering has no target (``y=None``) and never filters on ADR.
    """
    frame = load_raw(path)
    dates = arrival_dates(frame)
    target = TARGETS[task]
    excluded = set(LEAKAGE[task]) | set(DROP_ALWAYS)
    feature_cols = [c for c in frame.columns if c not in excluded and c != target]

    X = pd.DataFrame(index=frame.index)
    for column in feature_cols:
        series = frame[column]
        X[column] = _numeric(series) if pd.api.types.is_numeric_dtype(series) else _categorical(series)

    y: pd.Series | None
    if target is None:
        y = None
        keep = pd.Series(True, index=frame.index)
    else:
        y = _numeric(frame[target])
        keep = y.notna() & np.isfinite(y)
        if task == "regression" and drop_zero_adr:
            keep &= y > 0

    X = X.loc[keep].reset_index(drop=True)
    dates = dates.loc[keep].reset_index(drop=True)
    y = y.loc[keep].reset_index(drop=True) if y is not None else None
    if dates.isna().any():
        raise ValueError("arrival_dates produced missing values; schema changed?")
    return {"X": X, "y": y, "dates": dates, "feature_cols": feature_cols, "frame": frame}


def split_feature_types(X: pd.DataFrame, feature_cols: Sequence[str]) -> tuple[list[str], list[str]]:
    numeric = [c for c in feature_cols if pd.api.types.is_numeric_dtype(X[c])]
    categorical = [c for c in feature_cols if c not in numeric]
    return numeric, categorical


# ---------------------------------------------------------------------------
# Grouping and splitting
# ---------------------------------------------------------------------------

def group_ids(frame: pd.DataFrame) -> np.ndarray:
    """One integer id per row, shared by every exact duplicate feature vector."""
    hashed = pd.util.hash_pandas_object(frame, index=False)
    codes, _ = pd.factorize(hashed, sort=False)
    return np.asarray(codes, dtype=np.int64)


def _ordered_groups(dates: pd.Series, groups: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(group_order, group_sizes)`` sorted by each group's min date."""
    table = pd.DataFrame({"g": groups, "d": dates.to_numpy()})
    minimum = table.groupby("g")["d"].min()
    order = minimum.sort_values(kind="mergesort").index.to_numpy()
    sizes = table.groupby("g").size().reindex(order).to_numpy()
    return order, sizes


def chronological_split(
    dates: pd.Series,
    groups: np.ndarray,
    test_size: float = HOLDOUT_SIZE,
) -> tuple[np.ndarray, np.ndarray]:
    """Chronological, group-aware holdout.

    Groups are ordered by their earliest arrival date and the last
    ``test_size`` share of *rows* becomes the holdout. Every duplicate group
    therefore lands wholly on one side, and the holdout is strictly later in
    calendar time than the training set.
    """
    order, sizes = _ordered_groups(dates, groups)
    cumulative = np.cumsum(sizes) / float(len(groups))
    cut = int(np.searchsorted(cumulative, 1.0 - test_size)) + 1
    cut = max(1, min(cut, len(order) - 1))
    # Snap the boundary to a calendar date so the holdout starts strictly after
    # the last training arrival day, rather than splitting one arrival day.
    minimum = pd.Series(dates.to_numpy()).groupby(groups).min()
    boundary = minimum.loc[order[cut]]
    train_groups = {g for g in order if minimum.loc[g] < boundary}
    is_train = np.fromiter((g in train_groups for g in groups), dtype=bool, count=len(groups))
    train_idx = np.flatnonzero(is_train)
    test_idx = np.flatnonzero(~is_train)
    overlap = set(groups[train_idx].tolist()) & set(groups[test_idx].tolist())
    if overlap:
        raise AssertionError(f"{len(overlap)} duplicate groups straddle the holdout boundary")
    return train_idx, test_idx


def expanding_folds(
    dates: pd.Series,
    groups: np.ndarray,
    n_splits: int = N_SPLITS,
    n_blocks: int = N_BLOCKS,
    min_train_blocks: int = 3,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Forward-chaining folds over contiguous, group-respecting time blocks.

    The training rows of fold *i* are every block before block *i*; the
    validation rows are block *i*. Training data therefore always precedes
    validation data in arrival time.
    """
    order, sizes = _ordered_groups(dates, groups)
    cumulative = np.cumsum(sizes) / float(len(groups))
    edges = [int(np.searchsorted(cumulative, k / n_blocks)) for k in range(1, n_blocks)]
    edges = [0, *edges, len(order)]
    blocks = [order[edges[i]: edges[i + 1]] for i in range(len(edges) - 1)]

    fold_block = max(min_train_blocks, len(blocks) - n_splits)
    folds: list[tuple[np.ndarray, np.ndarray]] = []
    for index in range(fold_block, len(blocks)):
        train_groups = set(np.concatenate(blocks[:index]).tolist())
        val_groups = set(blocks[index].tolist())
        if not train_groups or not val_groups:
            continue
        train_idx = np.flatnonzero(np.isin(groups, list(train_groups)))
        val_idx = np.flatnonzero(np.isin(groups, list(val_groups)))
        if set(groups[train_idx].tolist()) & set(groups[val_idx].tolist()):
            raise AssertionError("duplicate group straddles a CV fold")
        folds.append((train_idx, val_idx))
    if not folds:
        raise RuntimeError("expanding_folds produced no usable fold")
    return folds


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------

def build_preprocessor(
    numeric_cols: Sequence[str],
    categorical_cols: Sequence[str],
    *,
    min_frequency: int | float | None = MIN_FREQUENCY,
    scale: bool = True,
    numeric_scaler: str = "robust",
) -> ColumnTransformer:
    """Median-impute + scale numerics; mode-impute + one-hot categoricals.

    ``numeric_scaler``
        ``"robust"`` (default) for supervised models: IQR scaling is robust to
        H2's heavy tails. ``"quantile"`` for distance-based clustering: several
        numeric columns have a zero IQR (``PreviousBookingsNotCanceled`` is 98.2%
        zero with a maximum of 72), which RobustScaler leaves unscaled and which
        then dominates every Euclidean distance.

    Every statistic is learned inside ``fit``; the object is intended to be the
    first step of a scikit-learn ``Pipeline`` so it is refit per CV fold and
    never sees validation data.
    """
    numeric_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        if numeric_scaler == "quantile":
            numeric_steps.append(
                (
                    "scaler",
                    QuantileTransformer(
                        n_quantiles=1000,
                        output_distribution="normal",
                        subsample=100_000,
                        random_state=0,
                    ),
                )
            )
        else:
            numeric_steps.append(("scaler", RobustScaler()))
    numeric = Pipeline(steps=numeric_steps)

    categorical = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", min_frequency=min_frequency),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric, list(numeric_cols)),
            ("cat", categorical, list(categorical_cols)),
        ],
        # Dense output so HistGradientBoosting / MLP estimators accept it. The
        # rare-level folding above keeps the width (~170 columns) manageable.
        sparse_threshold=0,
    )


class BlockVarianceBalancer(BaseEstimator, TransformerMixin):
    """Equalise the total variance of the numeric and categorical blocks.

    After one-hot encoding, a block of many dummies (Country/Agent) can carry far
    more total variance than the 14 scaled numeric columns, so Euclidean distance
    collapses onto that block and k-means isolates a handful of rare-category
    rows. Weights are learned on the fitting data only.
    """

    def __init__(self, n_numeric: int = 0):
        self.n_numeric = n_numeric

    def fit(self, X: Any, y: Any = None) -> "BlockVarianceBalancer":
        values = np.asarray(X, dtype="float64")
        n_features = values.shape[1]
        if 0 < self.n_numeric < n_features:
            blocks = [np.arange(0, self.n_numeric), np.arange(self.n_numeric, n_features)]
        else:
            blocks = [np.arange(n_features)]
        weights = np.ones(n_features, dtype="float64")
        for index in blocks:
            total = float(np.nansum(np.nanvar(values[:, index], axis=0)))
            if total > 1e-12:
                weights[index] = 1.0 / np.sqrt(total)
        self.weights_ = weights
        self.n_features_in_ = n_features
        return self

    def transform(self, X: Any) -> np.ndarray:
        return np.asarray(X, dtype="float64") * self.weights_


def build_pipeline(
    estimator: Any,
    numeric_cols: Sequence[str],
    categorical_cols: Sequence[str],
    *,
    selector: Any | None = None,
    min_frequency: int | float | None = MIN_FREQUENCY,
) -> Pipeline:
    """Preprocessor -> optional in-fold feature selector -> estimator."""
    steps: list[tuple[str, Any]] = [
        ("preprocessor", build_preprocessor(numeric_cols, categorical_cols, min_frequency=min_frequency))
    ]
    if selector is not None:
        steps.append(("selector", selector))
    steps.append(("model", estimator))
    return Pipeline(steps=steps)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def regression_metrics(y_true: Iterable[float], y_pred: Iterable[float]) -> dict[str, float]:
    """Regression metrics in original ADR currency units.

    ``rmse`` is reported but is dominated by the single ADR=5400 row (20.4% of
    total ADR variance), so ``mae``/``medae`` are the contract's primary
    metrics. ``rmse_core`` restricts to stays priced <= 500 to show tail
    sensitivity, and ``p95_abs_error`` reports the error distribution's tail.
    """
    yt = np.asarray(y_true, dtype="float64")
    yp = np.asarray(y_pred, dtype="float64")
    absolute = np.abs(yt - yp)
    non_zero = yt != 0
    core = yt <= 500
    return {
        "n": float(len(yt)),
        "rmse": float(root_mean_squared_error(yt, yp)),
        "mae": float(mean_absolute_error(yt, yp)),
        "medae": float(median_absolute_error(yt, yp)),
        "r2": float(r2_score(yt, yp)),
        "mape": float(np.mean(absolute[non_zero] / yt[non_zero]) * 100.0) if non_zero.any() else float("nan"),
        "rmse_core": float(np.sqrt(np.mean((yt[core] - yp[core]) ** 2))) if core.any() else float("nan"),
        "mae_core": float(np.mean(absolute[core])) if core.any() else float("nan"),
        "p95_abs_error": float(np.quantile(absolute, 0.95)),
        "max_abs_error": float(absolute.max()),
    }


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, bins: int = 10) -> float:
    """Binned expected calibration error (confidence vs accuracy)."""
    yt = np.asarray(y_true, dtype="float64")
    yp = np.asarray(y_prob, dtype="float64")
    edges = np.linspace(0.0, 1.0, bins + 1)
    index = np.clip(np.digitize(yp, edges[1:-1]), 0, bins - 1)
    total = 0.0
    for bucket in range(bins):
        mask = index == bucket
        if not mask.any():
            continue
        total += mask.mean() * abs(yt[mask].mean() - yp[mask].mean())
    return float(total)


def reliability_table(y_true: np.ndarray, y_prob: np.ndarray, bins: int = 10) -> pd.DataFrame:
    yt = np.asarray(y_true, dtype="float64")
    yp = np.asarray(y_prob, dtype="float64")
    edges = np.linspace(0.0, 1.0, bins + 1)
    index = np.clip(np.digitize(yp, edges[1:-1]), 0, bins - 1)
    rows = []
    for bucket in range(bins):
        mask = index == bucket
        rows.append(
            {
                "bin": bucket,
                "lower": edges[bucket],
                "upper": edges[bucket + 1],
                "n": int(mask.sum()),
                "mean_predicted": float(yp[mask].mean()) if mask.any() else float("nan"),
                "observed_rate": float(yt[mask].mean()) if mask.any() else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def classification_metrics(
    y_true: Iterable[int],
    y_prob: Iterable[float],
    threshold: float = 0.5,
) -> dict[str, float]:
    """Threshold-free + thresholded classification metrics.

    ``pr_auc`` (average precision) is the contract's primary metric: the
    positive class is 41.7% of rows and the business cost is a missed
    cancellation, so ranking the minority class matters more than raw accuracy.
    """
    yt = np.asarray(y_true, dtype="int64")
    yp = np.asarray(y_prob, dtype="float64")
    pred = (yp >= float(threshold)).astype("int64")
    clipped = np.clip(yp, 1e-15, 1 - 1e-15)
    tn, fp, fn, tp = confusion_matrix(yt, pred, labels=[0, 1]).ravel()
    return {
        "n": float(len(yt)),
        "pr_auc": float(average_precision_score(yt, yp)),
        "roc_auc": float(roc_auc_score(yt, yp)),
        "f1": float(f1_score(yt, pred, zero_division=0)),
        "precision": float(precision_score(yt, pred, zero_division=0)),
        "recall": float(recall_score(yt, pred, zero_division=0)),
        "accuracy": float(accuracy_score(yt, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(yt, pred)),
        "log_loss": float(log_loss(yt, clipped)),
        "brier": float(brier_score_loss(yt, yp)),
        "ece": expected_calibration_error(yt, yp),
        "threshold": float(threshold),
        "tn": float(tn),
        "fp": float(fp),
        "fn": float(fn),
        "tp": float(tp),
    }


def clustering_metrics(
    points: np.ndarray,
    labels: np.ndarray,
    *,
    seed: int = SEED,
    silhouette_sample: int = 4000,
) -> dict[str, float]:
    """Internal validity + coverage metrics for one partition.

    ``noise_share`` and ``min_cluster_share`` are first-class outputs: a
    partition that labels half the data as noise can post a flattering
    silhouette, so eligibility is decided with coverage, not silhouette alone.
    """
    labels = np.asarray(labels)
    points = np.asarray(points, dtype="float64")
    assigned = labels >= 0
    unique = np.unique(labels[assigned])
    out: dict[str, float] = {
        "n": float(len(labels)),
        "n_clusters": float(unique.size),
        "noise_share": float(1.0 - assigned.mean()),
        "coverage": float(assigned.mean()),
    }
    if unique.size:
        counts = np.array([np.sum(labels == label) for label in unique], dtype="float64")
        shares = counts / max(assigned.sum(), 1)
        out["min_cluster_share"] = float(shares.min())
        out["max_cluster_share"] = float(shares.max())
    else:
        out["min_cluster_share"] = float("nan")
        out["max_cluster_share"] = float("nan")

    if unique.size < 2 or assigned.sum() < 10:
        out.update({"silhouette": float("nan"), "davies_bouldin": float("nan"), "calinski_harabasz": float("nan")})
        return out

    pts = points[assigned]
    lab = labels[assigned]
    rng = np.random.default_rng(seed)
    if len(pts) > silhouette_sample:
        take = rng.choice(len(pts), silhouette_sample, replace=False)
        pts_s, lab_s = pts[take], lab[take]
    else:
        pts_s, lab_s = pts, lab
    out["silhouette"] = float(silhouette_score(pts_s, lab_s))
    out["davies_bouldin"] = float(davies_bouldin_score(pts, lab))
    out["calinski_harabasz"] = float(calinski_harabasz_score(pts, lab))
    return out


# ---------------------------------------------------------------------------
# Reproducibility logging
# ---------------------------------------------------------------------------

def environment_versions(packages: Sequence[str] = ()) -> dict[str, str]:
    versions = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
    }
    for name in packages:
        try:
            module = __import__(name)
            versions[name] = getattr(module, "__version__", "unknown")
        except Exception:
            versions[name] = "not installed"
    return versions


def git_commit() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        return result.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def write_run_log(path: Path | str, *, command: str, seed: int, versions: dict[str, str], extra: dict[str, Any] | None = None) -> Path:
    """Write a plain-text reproducibility record next to the run's artifacts."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "=== experiment run log ===",
        f"command      : {command}",
        f"cwd          : {REPO_ROOT}",
        f"git_commit   : {git_commit()}",
        f"seed         : {seed}",
        f"data_path    : {DATA_PATH}",
    ]
    for key, value in versions.items():
        lines.append(f"{key:<13}: {value}")
    if extra:
        lines += [f"{key:<13}: {value}" for key, value in extra.items()]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def save_json(path: Path | str, payload: Any) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=float), encoding="utf-8")
    return path
