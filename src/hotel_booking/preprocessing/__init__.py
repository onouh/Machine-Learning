"""Leakage-free preprocessing & deterministic split utilities.

Mirrors the documented leakage audit in ``docs/leakage_audit.md`` and the
experiment protocol in ``docs/experiment_protocol.md``:

* Supervised transformers are fit strictly inside a ``Pipeline`` per training
  fold — never on the full dataset before CV.
* Clustering is tuned only with unsupervised criteria; labels are never used.

Exports ``build_preprocessor``, ``get_cv_splitter``, and the documented
leakage-column sets per task.
"""

from hotel_booking.preprocessing.leakage import (
    CLASSIFICATION_LEAKAGE_COLUMNS,
    CLUSTERING_LEAKAGE_COLUMNS,
    REGRESSION_LEAKAGE_COLUMNS,
    ForwardChainingSplit,
    arrival_dates_from_features,
    build_preprocessor,
    chronological_holdout_indices,
    get_cv_splitter,
    group_holdout_indices,
    leakage_columns_for_task,
    near_duplicate_groups,
)

__all__ = [
    "build_preprocessor",
    "get_cv_splitter",
    "leakage_columns_for_task",
    "ForwardChainingSplit",
    "arrival_dates_from_features",
    "chronological_holdout_indices",
    "group_holdout_indices",
    "near_duplicate_groups",
    "CLASSIFICATION_LEAKAGE_COLUMNS",
    "REGRESSION_LEAKAGE_COLUMNS",
    "CLUSTERING_LEAKAGE_COLUMNS",
]
