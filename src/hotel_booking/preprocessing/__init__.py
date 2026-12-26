"""Leakage-free preprocessing & deterministic split utilities.

Mirrors the documented leakage audit in ``docs/leakage_audit.md`` and the
experiment protocol in ``docs/experiment_protocol.md``:

* Supervised transformers are fit strictly inside a ``Pipeline`` per training
  fold — never on the full dataset before CV.
* Clustering is tuned only with unsupervised criteria; labels are never used.

Exports ``build_preprocessor``, ``get_cv_splitter``, and the documented
leakage-column sets per task.
"""

from __future__ import annotations

from hotel_booking.preprocessing.leakage import (
    CLASSIFICATION_LEAKAGE_COLUMNS,
    CLUSTERING_LEAKAGE_COLUMNS,
    CLUSTERING_NON_STATIONARY_COLUMNS,
    OTB_FEATURE_COLUMNS,
    REGRESSION_LEAKAGE_COLUMNS,
    SETTLED_PRIOR_FEATURE_COLUMNS,
    CausalBookingLedger,
    CausalBookingPaceTransformer,
    ForwardChainingSplit,
    SettledSeasonPriorTransformer,
    arrival_dates_from_features,
    booking_dates_from_features,
    build_causal_booking_ledger,
    build_preprocessor,
    checkout_dates_from_features,
    chronological_holdout_indices,
    compute_recency_weights,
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
    "CausalBookingLedger",
    "CausalBookingPaceTransformer",
    "SettledSeasonPriorTransformer",
    "build_causal_booking_ledger",
    "compute_recency_weights",
    "OTB_FEATURE_COLUMNS",
    "SETTLED_PRIOR_FEATURE_COLUMNS",
    "arrival_dates_from_features",
    "booking_dates_from_features",
    "checkout_dates_from_features",
    "chronological_holdout_indices",
    "group_holdout_indices",
    "near_duplicate_groups",
    "CLASSIFICATION_LEAKAGE_COLUMNS",
    "REGRESSION_LEAKAGE_COLUMNS",
    "CLUSTERING_LEAKAGE_COLUMNS",
    "CLUSTERING_NON_STATIONARY_COLUMNS",
]
