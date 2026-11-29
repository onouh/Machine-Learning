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
    build_preprocessor,
    fit_preprocessor_inside_cv,
    get_cv_splitter,
    leakage_columns_for_task,
)

__all__ = [
    "build_preprocessor",
    "get_cv_splitter",
    "fit_preprocessor_inside_cv",
    "leakage_columns_for_task",
    "CLASSIFICATION_LEAKAGE_COLUMNS",
    "REGRESSION_LEAKAGE_COLUMNS",
    "CLUSTERING_LEAKAGE_COLUMNS",
]
