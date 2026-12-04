"""Leakage-free preprocessing & deterministic split utilities.

Implementation follows the documented leakage audit in ``docs/leakage_audit.md``
and the experiment protocol in ``docs/experiment_protocol.md``:

* Supervised tasks never include outcome/status fields (``ReservationStatus``,
  ``ReservationStatusDate``) or post-booking accrual fields without a documented
  timing justification.
* All learned transforms (imputers, scalers, encoders, PCA, LDA, feature selection)
  are fit strictly inside a scikit-learn Pipeline per training fold — never on the
  full dataset before CV.
* Clustering is tuned only with unsupervised criteria; labels are never used for
  clustering parameter search.

This module exposes:

* documented leakage columns per task (for downstream feature-exclusion hooks),
* ``duplicate_groups`` / ``group_holdout_indices`` to keep exact duplicate rows
  inside one CV fold and one side of the holdout split,
* ``build_preprocessor``, ``build_pca_transformer``, ``build_lda_transformer``,
  ``select_k_best_features``, and
* ``get_cv_splitter`` for classification / regression / clustering.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.feature_selection import (
    SelectKBest,
    mutual_info_classif,
    f_classif,
    f_regression,
)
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
        n_unique = len(np.unique(labels))
        # Use StratifiedGroupKFold for classification (discrete labels), GroupKFold for regression (continuous)
        if n_unique <= 20 and n_unique < len(labels) / 2:  # discrete target -> classification
            n_splits = max(2, min(n_splits, n_groups, int(class_counts.min())))
            splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        else:  # continuous target -> regression
            splitter = GroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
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

def build_preprocessor(
    numeric_cols: list[str],
    categorical_cols: list[str],
    numeric_scaler: str = "robust",
) -> Pipeline:
    """Build a leakage-free ColumnTransformer preprocessor.

    Creates a ``Pipeline`` with a ``ColumnTransformer`` that:

    1. Imputes missing numeric values using the *median*.
    2. Scales numeric features with *RobustScaler* (or *StandardScaler* if
       *numeric_scaler* is ``"standard"``).
    3. One-hot encodes categorical features with ``OneHotEncoder`` (handle
       unknown categories by ignoring them).

    The returned ``Pipeline`` is ready to be the first step of a model pipeline:
    ``Pipeline(steps=[("preprocessor", build_preprocessor(...)), ("classifier", model)])``.
    """
    # Numeric pipeline: impute + scale
    if numeric_scaler == "standard":
        numeric_steps = [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    else:  # "robust" (default)
        numeric_steps = [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),
        ]

    numeric_transformer = Pipeline(steps=numeric_steps)

    # Categorical pipeline: impute + one-hot encode
    categorical_steps = [
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ]
    categorical_transformer = Pipeline(steps=categorical_steps)

    # Combine using ColumnTransformer
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols),
        ]
    )

    return preprocessor


# ---------------------------------------------------------------------------
# Feature selection (SelectKBest)
# ---------------------------------------------------------------------------


def select_k_best_features(
    X: pd.DataFrame | np.ndarray,
    y: pd.Series | np.ndarray,
    k: int,
    score_func: Literal["f_regression", "mutual_info_classif"] = "f_regression",
) -> SelectKBest:
    """Select *k* best features using the given scoring function.

    Fits strictly inside a CV fold — never on the full dataset.

    Parameters
    ----------
    X : pd.DataFrame or np.ndarray
        Feature matrix.
    y : pd.Series or np.ndarray
        Target vector (class labels for ``mutual_info_classif``, numeric for
        ``f_regression``).
    k : int
        Number of top features to select. Must be in ``[1, X.shape[1]]``.
    score_func : {"f_regression", "mutual_info_classif"}
        Scoring function to determine feature importance.

    Returns
    -------
    SelectKBest
        Fitted ``SelectKBest`` instance that keeps the top-*k* features.

    Raises
    ------
    ValueError
        If ``k`` is not in ``[1, X.shape[1]]``.
    """
    if not (1 <= k <= X.shape[1]):
        raise ValueError(
            f"k must be in [1, {X.shape[1]}], got k={k}"
        )

    if score_func == "f_regression":
        _score_func = f_regression
    elif score_func == "mutual_info_classif":
        _score_func = mutual_info_classif
    else:
        raise ValueError(f"Unknown score_func: {score_func!r}")

    return SelectKBest(score_func=_score_func, k=k)


# ---------------------------------------------------------------------------
# PCA transformer
# ---------------------------------------------------------------------------


def build_pca_transformer(
    n_components: float | int = 0.95,
) -> PCA:
    """Build a PCA transformer fitted inside CV folds only.

    Parameters
    ----------
    n_components : float or int
        If float, fraction of variance to retain (e.g. 0.95).
        If int, number of components.

    Returns
    -------
    PCA
        Fitted (or unfitted -- fit inside Pipeline) PCA transformer.
    """
    return PCA(n_components=n_components)


# ---------------------------------------------------------------------------
# LDA transformer
# ---------------------------------------------------------------------------


def build_lda_transformer(
    n_components: int | None = None,
) -> LinearDiscriminantAnalysis:
    """Build a (supervised) LDA transformer fitted inside CV folds only.

    Parameters
    ----------
    n_components : int or None
        Number of LDA components. If None, auto-determined by LDA (n_classes - 1).

    Returns
    -------
    LinearDiscriminantAnalysis
        Fitted (or unfitted -- fit inside Pipeline) LDA transformer.
    """
    return LinearDiscriminantAnalysis(n_components=n_components)


# ---------------------------------------------------------------------------
# Leakage columns per task
# ---------------------------------------------------------------------------


CLASSIFICATION_LEAKAGE_COLUMNS = frozenset(
    {
        "ReservationStatus",
        "ReservationStatusDate",
        "BookingChanges",
        "DaysInWaitingList",
        "AssignedRoomType",
    }
)

REGRESSION_LEAKAGE_COLUMNS = frozenset(
    {"ADR", "ReservationStatus", "ReservationStatusDate"}
)

CLUSTERING_LEAKAGE_COLUMNS = frozenset({"IsCanceled", "ReservationStatus", "ReservationStatusDate"})

# ---------------------------------------------------------------------------
# CV splitters
# ---------------------------------------------------------------------------

def get_cv_splitter(
    task: Literal["classification", "regression", "clustering"],
    n_splits: int = 5,
    shuffle: bool = True,
    seed: int = 42,
    groups: ... = None,
) -> object:
    """Return the appropriate CV splitter for the given task.

    Uses leakage-aware splitting to prevent outcome leakage.

    Parameters
    ----------
    task : {"classification", "regression", "clustering"}
    n_splits : int
        Number of folds.
    shuffle : bool
        Whether to shuffle the data before splitting.
    random_state : int
        Random seed for reproducibility.
    groups : np.ndarray or None
        Group labels for group-aware splitting.

    Returns
    -------
    object
        A sklearn CV splitter instance.
    """
    from sklearn.model_selection import GroupKFold, KFold, StratifiedGroupKFold, StratifiedKFold

    if task == "classification":
        return StratifiedGroupKFold(
            n_splits=n_splits, shuffle=shuffle, random_state=seed
        )
    elif task == "regression":
        return GroupKFold(
            n_splits=n_splits, shuffle=shuffle, random_state=seed
        )
    else:  # clustering
        return KFold(n_splits=n_splits, shuffle=shuffle, random_state=seed)

