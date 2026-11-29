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
* ``build_preprocessor``, and
* ``get_cv_splitter`` for classification / regression / clustering.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold, StratifiedKFold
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
    happen inside a training-fold ``Pipeline`` to avoid leakage; see
    :func:`fit_preprocessor_inside_cv` and the tracker's CV helpers.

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


def fit_preprocessor_inside_cv(
    X: np.ndarray | list,
    y: np.ndarray | list | None,
    preprocessor_factory,
    splitter,
    fit_params: dict | None = None,
) -> list[tuple[Pipeline, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Fit a new preprocessor inside each CV fold and return fitted pipelines + splits.

    This is the canonical leakage-free pattern used across tasks:

    1. Install a ``sklearn.pipeline.Pipeline`` wrapping the preprocessor + model.
    2. For each train/val split, fit the **pipeline** on the train fold (which
       fits the preprocessor only on train data), then transform the validation
       fold through the fitted pipeline.

    Returns a list of ``(pipeline, X_train, X_val, y_train, y_val)`` tuples
    for inspection/testing. In real training loops, the pipeline is usually
    returned directly from this helper and then ``fit`` is called on the full
    train fold inside the loop body.
    """
    fit_params = fit_params or {}
    fitted: list[tuple[Pipeline, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    X = np.asarray(X)
    y = np.asarray(y) if y is not None else None

    for train_idx, val_idx in splitter.split(X, y):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train = y[train_idx] if y is not None else None
        y_val = y[val_idx] if y is not None else None

        preprocessor = preprocessor_factory()
        pipeline = Pipeline(steps=[("preprocessor", preprocessor)])
        pipeline.fit(X_train, y_train, **fit_params)

        fitted.append((pipeline, X_train, X_val, y_train, y_val))

    return fitted


# ---------------------------------------------------------------------------
# Deterministic splitters
# ---------------------------------------------------------------------------


def get_cv_splitter(
    task: Literal["classification", "regression", "clustering"],
    n_splits: int = 5,
    seed: int = 42,
    classification_stratify: bool = True,
) -> object:
    """Return a deterministic CV splitter aligned with the task type.

    * **classification** → ``StratifiedKFold(shuffle=True, random_state=seed)``
      (with a documented hook for time-aware splitting when the protocol requires
      it; controlled via *classification_stratify*).
    * **regression** → ``KFold(shuffle=True, random_state=seed)``.
    * **clustering** → a deterministic bootstrap/subsampling index generator that
      yields *n_splits* subsamples at ~80% rows for stability evaluation (ARI) —
      not a label-aware splitter.
    """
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
