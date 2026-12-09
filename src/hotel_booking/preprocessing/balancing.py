"""Fold-internal class balancing for imbalanced binary classifiers.

``imblearn`` is not a project dependency, so the two standard resampling
strategies are implemented here as a scikit-learn compatible wrapper.

Why a wrapper and not a preprocessing call: the wrapper is the **last step of
the model ``Pipeline``**, so ``Pipeline.fit`` resamples only the transformed
training fold it was given. Validation folds, the holdout test set and the
tuning objective therefore never see a synthesised or duplicated row, and
``clone`` keeps every fold independent.

Strategies
----------
* ``"none"`` — no resampling (the unbalanced baseline).
* ``"oversample"`` — duplicate random minority rows with replacement until the
  minority:majority ratio reaches ``sampling_strategy``.
* ``"undersample"`` — drop random majority rows until the ratio reaches
  ``sampling_strategy``.

``sampling_strategy`` is the desired minority/majority ratio after resampling
(``1.0`` = balanced, ``0.5`` = minority at half the majority count).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone

STRATEGIES: tuple[str, ...] = ("none", "oversample", "undersample")


def resample_indices(
    labels: Any,
    strategy: str = "none",
    sampling_strategy: float = 1.0,
    random_state: int = 42,
) -> np.ndarray:
    """Return row indices to keep for *strategy* (positional, sorted).

    Shared by :class:`ResampledClassifier` and the neural-network arms so both
    use exactly the same resampling rule. Index selection is deterministic for a
    given ``random_state``.
    """
    y = np.asarray(labels).ravel()
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown strategy {strategy!r}; expected one of {STRATEGIES}.")
    if strategy == "none":
        return np.arange(y.size)

    classes, counts = np.unique(y, return_counts=True)
    if classes.size != 2:
        return np.arange(y.size)
    minority = classes[int(np.argmin(counts))]
    majority = classes[int(np.argmax(counts))]
    idx_minority = np.flatnonzero(y == minority)
    idx_majority = np.flatnonzero(y == majority)
    rng = np.random.default_rng(random_state)

    if strategy == "oversample":
        target = int(round(len(idx_majority) * float(sampling_strategy)))
        if target <= len(idx_minority):
            return np.arange(y.size)
        extra = rng.choice(idx_minority, target - len(idx_minority), replace=True)
        keep = np.concatenate([np.arange(y.size), extra])
    else:  # undersample
        target = int(round(len(idx_minority) / float(sampling_strategy)))
        keep_majority = (
            rng.choice(idx_majority, target, replace=False)
            if target < len(idx_majority)
            else idx_majority
        )
        keep = np.concatenate([idx_minority, keep_majority])
    return np.sort(keep.astype(np.int64))


class ResampledClassifier(ClassifierMixin, BaseEstimator):
    """Resample the training fold, then fit the wrapped classifier."""

    def __init__(
        self,
        estimator: Any = None,
        strategy: str = "oversample",
        sampling_strategy: float = 1.0,
        random_state: int = 42,
    ) -> None:
        self.estimator = estimator
        self.strategy = strategy
        self.sampling_strategy = sampling_strategy
        self.random_state = random_state

    # -- internals ---------------------------------------------------------
    def _take(self, X: Any, indices: np.ndarray) -> Any:
        """Row-select *indices* from a DataFrame, sparse matrix or ndarray.

        The preprocessor can hand this step a scipy sparse matrix (one-hot output
        above ``sparse_threshold``). ``np.asarray`` on a sparse matrix produces a
        0-d object array rather than the data, so it must be sliced natively;
        otherwise the row indices are out of bounds for an array of size 1.
        """
        if isinstance(X, pd.DataFrame):
            return X.iloc[indices]
        if hasattr(X, "tocsr"):  # scipy sparse: slice rows directly
            return X.tocsr()[indices]
        return np.take(np.asarray(X), indices, axis=0)

    def _resample(self, X: Any, y: Any) -> tuple[Any, np.ndarray]:
        labels = np.asarray(y).ravel()
        keep = resample_indices(
            labels,
            strategy=self.strategy,
            sampling_strategy=self.sampling_strategy,
            random_state=self.random_state,
        )
        if keep.size == labels.size:
            return X, labels
        return self._take(X, keep), labels[keep]

    # -- estimator API -----------------------------------------------------
    def fit(self, X: Any, y: Any) -> ResampledClassifier:
        self.estimator_ = clone(self.estimator)
        # Record the pre-resampling row count under the name that says so; the
        # value used to be taken after resampling.
        self.n_rows_before_resampling_ = int(np.asarray(y).ravel().size)
        rows, labels = self._resample(X, y)
        self.estimator_.fit(rows, labels)
        self.classes_ = np.asarray(self.estimator_.classes_)
        self.resampled_class_balance_ = {
            float(label): float(np.mean(labels == label)) for label in np.unique(labels)
        }
        self.n_rows_after_resampling_ = int(labels.size)
        return self

    def predict(self, X: Any) -> np.ndarray:
        return self.estimator_.predict(X)

    def predict_proba(self, X: Any) -> np.ndarray:
        return self.estimator_.predict_proba(X)

    def decision_function(self, X: Any) -> np.ndarray:
        return self.estimator_.decision_function(X)
