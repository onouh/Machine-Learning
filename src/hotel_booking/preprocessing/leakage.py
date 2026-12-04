"""Leakage-free preprocessing & deterministic split utilities.

Implementation follows the documented leakage audit in ``docs/leakage_audit.md``
and the experiment protocol in ``docs/experiment_protocol.md``:

* Supervised tasks never include outcome/status fields (``ReservationStatus``,
  ``ReservationStatusDate``) or post-booking accrual fields without a documented
  timing justification.
* All learned transforms (imputers, scalers, encoders) are fit strictly inside a
  scikit-learn Pipeline per training fold — never on the full dataset before CV.
* Clustering is tuned only with unsupervised criteria; labels are never used for
  clustering parameter search.

This module exposes:

* documented leakage columns per task (for downstream feature-exclusion hooks),
* ``duplicate_groups`` / ``group_holdout_indices`` to keep exact duplicate rows
  inside one CV fold and one side of the holdout split,
* ``build_preprocessor``, and
* ``get_cv_splitter`` for classification / regression / clustering.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import (
    GroupKFold,
    KFold,
    StratifiedGroupKFold,
    StratifiedKFold,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler

# ---------------------------------------------------------------------------
# Documented leakage columns (mirrors docs/leakage_audit.md)
# ---------------------------------------------------------------------------

CLASSIFICATION_LEAKAGE_COLUMNS = frozenset(
    {
        # Direct outcome leakage: in the H2 CSV this agrees exactly with IsCanceled.
        "ReservationStatus",
        # Recorded after the booking-creation prediction point.
        "ReservationStatusDate",
        # Fields that can accrue/change after creation unless timing proves otherwise.
        "BookingChanges",
        "DaysInWaitingList",
        "AssignedRoomType",
    }
)

REGRESSION_LEAKAGE_COLUMNS = frozenset(
    {
        # The regression target itself (never a predictor).
        "ADR",
        # Post-booking outcome/status fields.
        "ReservationStatus",
        "ReservationStatusDate",
    }
)

CLUSTERING_LEAKAGE_COLUMNS = frozenset(
    {
        # Unsupervised discovery: never include outcome labels.
        "IsCanceled",
        "ReservationStatus",
        "ReservationStatusDate",
    }
)


def leakage_columns_for_task(
    task: Literal["classification", "regression", "clustering"],
) -> frozenset[str]:
    """Return the documented leakage columns to exclude for *task*."""
    if task == "classification":
        return CLASSIFICATION_LEAKAGE_COLUMNS
    if task == "regression":
        return REGRESSION_LEAKAGE_COLUMNS
    # clustering
    return CLUSTERING_LEAKAGE_COLUMNS


# ---------------------------------------------------------------------------
# Duplicate detection (group-aware CV)
# ---------------------------------------------------------------------------


def duplicate_groups(frame: pd.DataFrame) -> np.ndarray:
    """Return one integer group id per row, shared by every identical row.

    The H2 export contains many exact duplicate bookings (25,902 of 79,330 rows
    in ``data/raw/H2.csv``). A shuffled K-fold split can place a duplicate in the
    training *and* the validation fold, so the validation score partly measures
    memorisation. Grouping on a hash of the whole row lets
    ``StratifiedGroupKFold`` / ``GroupKFold`` keep each duplicate set inside a
    single fold.

    The returned array is positionally aligned with *frame* (row ``i`` of the
    result belongs to row ``i`` of the frame), so slice it with the same indices
    used to slice the frame. Non-duplicate rows get their own single-row group.
    """
    hashed = pd.util.hash_pandas_object(frame, index=False)
    codes, _ = pd.factorize(hashed, sort=False)
    return codes.astype("int64")


def group_holdout_indices(
    groups: np.ndarray,
    test_size: float = 0.2,
    seed: int = 42,
    y: pd.Series | np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return positional ``(train_idx, test_idx)`` with whole groups on each side.

    The test part is one fold of a shuffled group K-fold CV, so it holds
    approximately *test_size* of the rows (``round(1 / test_size)`` folds) and no
    group appears in both parts. Passing *y* stratifies the fold on the label
    (classification); without it the split is unstratified (regression).
    """
    n_groups = len(np.unique(groups))
    n_splits = max(2, int(round(1.0 / test_size)))
    features = np.zeros((len(groups), 1))
    if y is not None:
        labels = np.asarray(y)
        _, class_counts = np.unique(labels, return_counts=True)
        n_splits = max(2, min(n_splits, n_groups, int(class_counts.min())))
        splitter: object = StratifiedGroupKFold(
            n_splits=n_splits, shuffle=True, random_state=seed
        )
        y_arg: np.ndarray | None = labels
    else:
        n_splits = max(2, min(n_splits, n_groups))
        splitter = GroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        y_arg = None

    train_idx, test_idx = next(iter(splitter.split(features, y_arg, groups)))
    return np.asarray(train_idx), np.asarray(test_idx)


# ---------------------------------------------------------------------------
# Preprocessor construction
# ---------------------------------------------------------------------------

NumericScaler = Literal["standard", "robust"]


def _resolve_numeric_scaler(scaler: NumericScaler) -> type:
    if scaler == "robust":
        return RobustScaler
    return StandardScaler


def build_preprocessor(
    numeric_cols: list[str],
    categorical_cols: list[str],
    numeric_scaler: NumericScaler = "robust",
    encode_categorical: Literal["onehot"] = "onehot",
) -> ColumnTransformer:
    """Return a leakage-safe ``ColumnTransformer`` for mixed numeric/categorical data.

    Design choices mirror the experiment protocol:

    * Missing numerics are imputed with the **median** (robust to ADR outliers).
    * Missing categoricals are imputed with the **most frequent** value.
    * Numerics are scaled with ``RobustScaler`` by default (outlier-tolerant for
      ADR / lead time), switchable to ``StandardScaler``.
    * Categoricals are one-hot encoded with ``handle_unknown="ignore"`` so
      inference on new levels does not crash.

    The returned transformer is intentionally *not* fitted here. Fitting must
    happen inside a training-fold ``Pipeline`` to avoid leakage; see the CV
    helpers in each task runner.

    .. note::

        When *numeric_cols* and *categorical_cols* are passed as column name
        strings, the caller must supply a pandas DataFrame to ``fit``/
        ``transform``. For numpy arrays, pass integer column indices instead.
    """
    numeric_transformer: Pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", _resolve_numeric_scaler(numeric_scaler)()),
        ]
    )

    if encode_categorical == "onehot":
        categorical_transformer: Pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                (
                    "encoder",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ),
            ]
        )
    else:
        raise ValueError(f"Unsupported categorical encoding: {encode_categorical!r}")

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols),
        ],
        remainder="drop",
    )


# ---------------------------------------------------------------------------
# Deterministic splitters
# ---------------------------------------------------------------------------


def _make_group_splitter(
    task: Literal["classification", "regression"],
    n_splits: int,
    seed: int,
    stratify: bool,
) -> object:
    """Return a shuffled group-aware splitter for a supervised task."""
    kfold_cls = StratifiedGroupKFold if (task == "classification" and stratify) else GroupKFold
    return kfold_cls(n_splits=n_splits, shuffle=True, random_state=seed)


def get_cv_splitter(
    task: Literal["classification", "regression", "clustering"],
    n_splits: int = 5,
    seed: int = 42,
    classification_stratify: bool = True,
    group_aware: bool = False,
) -> object:
    """Return a deterministic CV splitter aligned with the task type.

    * **classification** → ``StratifiedKFold(shuffle=True, random_state=seed)``
      (with a documented hook for time-aware splitting when the protocol requires
      it; controlled via *classification_stratify*).
    * **regression** → ``KFold(shuffle=True, random_state=seed)``.
    * **clustering** → a deterministic bootstrap/subsampling index generator that
      yields *n_splits* subsamples at ~80% rows for stability evaluation (ARI) —
      not a label-aware splitter.

    With *group_aware* the supervised splitters become ``StratifiedGroupKFold`` /
    ``GroupKFold`` so that no group (see :func:`duplicate_groups`) spans a
    training and a validation fold; callers must then pass ``groups=`` to
    ``split``.
    """
    if group_aware:
        if task == "clustering":
            raise ValueError("Group-aware CV is only defined for supervised tasks")
        return _make_group_splitter(task, n_splits, seed, classification_stratify)

    if task == "classification":
        if not classification_stratify:
            return KFold(n_splits=n_splits, shuffle=True, random_state=seed)
        return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    if task == "regression":
        return KFold(n_splits=n_splits, shuffle=True, random_state=seed)

    # clustering: deterministic subsampling for stability evaluation
    return _DeterministicSubsamplingSplitter(n_splits=n_splits, sample_frac=0.80, seed=seed)


class _DeterministicSubsamplingSplitter:
    """Deterministic bootstrap-style index generator for clustering stability.

    Yields *n_splits* subsamples (without label awareness) at the configured
    fraction of rows. Accepts a ``y`` argument for API compatibility with sklearn
    splitters but ignores it (consistent with the clustering leakage rules).
    """

    def __init__(self, n_splits: int = 5, sample_frac: float = 0.80, seed: int = 42) -> None:
        self.n_splits = n_splits
        self.sample_frac = sample_frac
        self.seed = seed

    def split(self, X, y=None):
        rng = np.random.default_rng(self.seed)
        n_samples = X.shape[0] if hasattr(X, "shape") else len(X)
        n_sub = max(2, int(n_samples * self.sample_frac))

        for _ in range(self.n_splits):
            indices = rng.choice(np.arange(n_samples), size=n_sub, replace=False)
            yield indices, np.setdiff1d(np.arange(n_samples), indices)

    def get_n_splits(self, X=None, y=None, groups=None) -> int:
        return self.n_splits
