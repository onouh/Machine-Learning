from __future__ import annotations

from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, check_is_fitted
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.feature_selection import (
    SelectKBest,
    f_regression,
    mutual_info_classif,
    mutual_info_regression,
)
from sklearn.impute import SimpleImputer
from sklearn.model_selection import (
    GroupKFold,
    KFold,
    StratifiedGroupKFold,
    StratifiedKFold,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    QuantileTransformer,
    RobustScaler,
    StandardScaler,
)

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
        # Post-booking payment field: DepositType ("Non Refund") reflects post-creation
        # payment status and acts as a strong proxy for outcome/ADR leakage.
        "DepositType",
    }
)

REGRESSION_LEAKAGE_COLUMNS = frozenset(
    {
        # The regression target itself (never a predictor).
        "ADR",
        # Post-booking outcome/status fields.
        "ReservationStatus",
        "ReservationStatusDate",
        # The cancellation outcome is only known at/after arrival. Using it to
        # predict a booking-time ADR is target-adjacent leakage: it is a second
        # label from a later point in the reservation lifecycle.
        "IsCanceled",
        # Post-booking accrual fields (same timing rule as classification).
        "BookingChanges",
        "DaysInWaitingList",
        "AssignedRoomType",
        # Post-booking / target-proxy field: in H2.csv, DepositType is derived
        # from payments recorded after booking creation compared against total
        # stay cost (which directly encodes ADR).
        "DepositType",
    }
)

CLUSTERING_LEAKAGE_COLUMNS = frozenset(
    {
        # Unsupervised discovery: never include outcome labels.
        "IsCanceled",
        "ReservationStatus",
        "ReservationStatusDate",
        # The ADR regression target (audit M3). Including it turns the
        # segmentation into a price partition of another track's label and makes
        # any cross-track feature comparison circular.
        "ADR",
        # Post-outcome / post-booking accrual fields: these encode what happened
        # to the reservation, not what was known when it was created.
        "BookingChanges",
        "DaysInWaitingList",
        "AssignedRoomType",
        # Post-booking payment field excluded consistently across all three tasks.
        "DepositType",
    }
)

# Calendar-year metadata used strictly to reconstruct booking_date for
# chronological splitting, then excluded before fitting unsupervised embeddings.
CLUSTERING_NON_STATIONARY_COLUMNS = frozenset({"ArrivalDateYear"})

# ---------------------------------------------------------------------------
# Leakage columns helper
# ---------------------------------------------------------------------------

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

# Attributes that identify the *stay* rather than the guest record. Two rows that
# agree on all of these are the same booking re-exported, even if a peripheral
# column differs (audit M1).
BOOKING_KEY_COLUMNS = (
    "LeadTime",
    "ArrivalDateYear",
    "ArrivalDateMonth",
    "ArrivalDateDayOfMonth",
    "StaysInWeekNights",
    "StaysInWeekendNights",
    "Adults",
    "Children",
    "Babies",
    "Country",
    "MarketSegment",
    "DistributionChannel",
    "ReservedRoomType",
    "ADR",
)


_MONTH_NUMBERS = {
    name: index
    for index, name in enumerate(
        (
            "January",
            "February",
            "March",
            "April",
            "May",
            "June",
            "July",
            "August",
            "September",
            "October",
            "November",
            "December",
        ),
        start=1,
    )
}

def near_duplicate_groups(frame: pd.DataFrame) -> np.ndarray:
    """Group rows that describe the same stay, not just byte-identical rows.

    ``duplicate_groups`` hashes the whole feature vector, so two exports of one
    booking that differ in a single field become separate groups and may straddle
    the holdout (332 groups / 2,190 rows in ``data/raw/H2.csv``). This groups on
    :data:`BOOKING_KEY_COLUMNS` instead, which coarsens the groups
    (``dup -> near-dup``) and therefore can only remove straddles, never add them.

    Falls back to :func:`duplicate_groups` when the frame does not carry the
    booking-key columns (synthetic frames in tests).
    """
    available = [column for column in BOOKING_KEY_COLUMNS if column in frame.columns]
    if len(available) < 3:
        return duplicate_groups(frame)
    hashed = pd.util.hash_pandas_object(frame[available], index=False)
    codes, _ = pd.factorize(hashed, sort=False)
    return codes.astype("int64")

def arrival_dates_from_features(frame: pd.DataFrame) -> pd.Series | None:
    """Reconstruct the stay date from the arrival columns in the feature frame.

    The raw CSV has no date column, only ``ArrivalDateYear`` /
    ``ArrivalDateMonth`` / ``ArrivalDateDayOfMonth``. Those are legitimate
    booking-time features (an agent knows the stay date when quoting), so they
    stay in the matrix. Returning ``None`` when the columns are absent or
    incomplete lets callers fall back to a grouped-random split instead of
    raising on synthetic data.
    """
    required = {"ArrivalDateYear", "ArrivalDateMonth", "ArrivalDateDayOfMonth"}
    if not required.issubset(frame.columns):
        return None

    month = frame["ArrivalDateMonth"]
    if pd.api.types.is_numeric_dtype(month):
        month_numbers = pd.to_numeric(month, errors="coerce")
    else:
        month_numbers = (
            month.astype("string").str.strip().str.title().map(_MONTH_NUMBERS)
        )
    parts = pd.DataFrame(
        {
            "year": pd.to_numeric(frame["ArrivalDateYear"], errors="coerce"),
            "month": pd.to_numeric(month_numbers, errors="coerce"),
            "day": pd.to_numeric(frame["ArrivalDateDayOfMonth"], errors="coerce"),
        },
        index=frame.index,
    ).astype("Int64")
    if parts.isna().any().any():
        return None

    dates = pd.to_datetime(parts.astype("int64"), errors="coerce")
    return pd.Series(dates, index=frame.index, name="arrival_date")

def booking_dates_from_features(frame: pd.DataFrame) -> pd.Series | None:
    """Reconstruct booking timestamp as ``arrival_date - LeadTime`` (days).

    Used strictly as split/audit metadata and never passed as a raw feature.
    Returns ``None`` when arrival-date columns or ``LeadTime`` are absent or
    incomplete.
    """
    arrival_dates = arrival_dates_from_features(frame)
    if arrival_dates is None or "LeadTime" not in frame.columns:
        return None
    lead_time = pd.to_numeric(frame["LeadTime"], errors="coerce")
    if lead_time.isna().any():
        return None
    booking_dates = arrival_dates - pd.to_timedelta(lead_time, unit="D")
    return pd.Series(booking_dates, index=frame.index, name="booking_date")

def checkout_dates_from_features(frame: pd.DataFrame) -> pd.Series | None:
    """Reconstruct checkout date as ``arrival_date + total_nights`` (days).

    Final ``ADR`` in ``H2.csv`` is settled at checkout, so a training row's
    label is only available after ``checkout_date < cutoff_booking_date``.
    Used strictly as split/audit metadata and never passed as a raw feature.
    """
    arrival_dates = arrival_dates_from_features(frame)
    if arrival_dates is None:
        return None
    required = {"StaysInWeekendNights", "StaysInWeekNights"}
    if not required.issubset(frame.columns):
        return None
    weekend = pd.to_numeric(frame["StaysInWeekendNights"], errors="coerce")
    week = pd.to_numeric(frame["StaysInWeekNights"], errors="coerce")
    if weekend.isna().any() or week.isna().any():
        return None
    total_nights = weekend + week
    checkout_dates = arrival_dates + pd.to_timedelta(total_nights, unit="D")
    return pd.Series(checkout_dates, index=frame.index, name="checkout_date")

def chronological_holdout_indices(
    dates: pd.Series | np.ndarray,
    groups: np.ndarray,
    test_size: float = 0.2,
    *,
    checkout_dates: pd.Series | np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Hold out the **latest** ``test_size`` share of rows (audit C1).

    The cut is a calendar date, so every training row has date strictly before
    every holdout row (all rows sharing ``cut_date`` stay together in holdout).
    When *checkout_dates* is supplied, training rows whose stay has not checked
    out before ``cut_date`` (``checkout_date >= cut_date``) are embargoed
    (dropped from training) so labels unavailable at the cutoff never enter
    training. Duplicate/booking-key groups never straddle the boundary.

    Returns positional ``(train_idx, test_idx)`` aligned with *dates* and
    *groups*.
    """
    date_values = pd.to_datetime(pd.Series(dates)).to_numpy()
    group_arr = np.asarray(groups)
    if len(date_values) != len(group_arr):
        raise ValueError("dates and groups must have the same length")
    if np.isnat(date_values).any():
        raise ValueError("chronological split requires complete dates")

    checkout_values: np.ndarray | None = None
    if checkout_dates is not None:
        checkout_values = pd.to_datetime(pd.Series(checkout_dates)).to_numpy()
        if len(checkout_values) != len(date_values):
            raise ValueError("checkout_dates and dates must have the same length")
        if np.isnat(checkout_values).any():
            raise ValueError("chronological split requires complete checkout_dates")

    n_rows = len(date_values)
    n_test = int(round(n_rows * float(test_size)))
    if not 0 < n_test < n_rows:
        raise ValueError(
            f"test_size={test_size!r} leaves no rows on one side of a {n_rows}-row split"
        )

    ordered = np.argsort(date_values, kind="mergesort")
    cut_date = date_values[ordered[n_rows - n_test]]
    test_mask = date_values >= cut_date
    train_mask = ~test_mask

    if checkout_values is not None:
        # Label-availability embargo: final ADR is settled at checkout.
        train_mask = train_mask & (checkout_values < cut_date)
        # Keep every group on one side without moving post-cutoff rows into train.
        if train_mask.any() and test_mask.any():
            overlap = np.intersect1d(
                np.unique(group_arr[train_mask]),
                np.unique(group_arr[test_mask]),
            )
            if len(overlap):
                test_mask &= ~np.isin(group_arr, overlap)
    else:
        # Legacy arrival-date behaviour: a straddling group moves wholly to train.
        sides = pd.DataFrame({"group": group_arr, "test": test_mask})
        straddling = sides.groupby("group")["test"].nunique() > 1
        if bool(straddling.any()):
            test_mask &= ~np.isin(group_arr, straddling[straddling].index.to_numpy())
        train_mask = ~test_mask

    train_idx = np.flatnonzero(train_mask)
    test_idx = np.flatnonzero(test_mask)
    if len(train_idx) == 0 or len(test_idx) == 0:
        raise ValueError("chronological split produced an empty side")
    return train_idx, test_idx

class ForwardChainingSplit:
    """Expanding-window, time-ordered CV for supervised evaluation (audit C1).

    Fold *k* fits on rows strictly before validation start date ``t_k`` and
    validates on the next contiguous time block starting at ``t_k`` (no date
    tie ever crosses a fold boundary). When *checkout_dates* is supplied,
    training rows with ``checkout_date >= t_k`` are embargoed so labels from
    in-flight/future stays never enter ``train_k``. Duplicate (or
    near-duplicate) groups already present in ``train_k`` are removed from
    ``val_k``.

    When ``min_train_checkout_days > 0`` and *checkout_dates* is supplied,
    Fold 1's cutoff ``t_1`` is placed strictly after
    ``min(checkout_date) + min_train_checkout_days + 1`` days (with safe
    fallback on short synthetic frames) so every fold trains on at least a
    full 12-month checkout cycle.
    """

    def __init__(
        self,
        dates: pd.Series | np.ndarray,
        n_splits: int = 3,
        *,
        checkout_dates: pd.Series | np.ndarray | None = None,
        min_train_checkout_days: int = 365,
    ) -> None:
        values = pd.to_datetime(pd.Series(dates)).to_numpy()
        if np.isnat(values).any():
            raise ValueError("ForwardChainingSplit requires complete dates")
        self.dates_ = values
        self.checkout_dates_: np.ndarray | None = None
        if checkout_dates is not None:
            chk_values = pd.to_datetime(pd.Series(checkout_dates)).to_numpy()
            if len(chk_values) != len(values):
                raise ValueError("ForwardChainingSplit checkout_dates must align with dates")
            if np.isnat(chk_values).any():
                raise ValueError("ForwardChainingSplit requires complete checkout_dates")
            self.checkout_dates_ = chk_values
        self.n_splits = max(2, int(n_splits))
        self.min_train_checkout_days = max(0, int(min_train_checkout_days))
        self.last_fold_diagnostics_: list[dict[str, Any]] = []

    def get_n_splits(self, X: Any = None, y: Any = None, groups: Any = None) -> int:
        return self.n_splits

    def _build_burn_in_fold_bounds(
        self,
        dates: np.ndarray,
        checkout_dates: np.ndarray,
        group_arr: np.ndarray | None,
    ) -> list[tuple[np.datetime64, np.datetime64 | None]] | None:
        """Compute equal-count post-burn-in fold cutoffs, or None for safe fallback."""
        if self.min_train_checkout_days <= 0 or len(dates) == 0:
            return None
        min_chk = pd.Timestamp(checkout_dates.min())
        burn_in_floor = np.datetime64(
            min_chk + pd.Timedelta(days=int(self.min_train_checkout_days) + 1)
        )
        post_burn_dates = np.sort(dates[dates > burn_in_floor])
        n_post = len(post_burn_dates)
        if n_post < max(self.n_splits * 2, 8):
            return None

        bounds: list[tuple[np.datetime64, np.datetime64 | None]] = []
        prev_cut: np.datetime64 | None = None
        cut_starts: list[np.datetime64] = []
        for fold in range(self.n_splits):
            pos = int(np.floor(n_post * fold / self.n_splits))
            cand = post_burn_dates[min(pos, n_post - 1)]
            if prev_cut is not None and cand <= prev_cut:
                nxt_pos = int(np.searchsorted(post_burn_dates, prev_cut, side="right"))
                if nxt_pos >= n_post:
                    return None
                cand = post_burn_dates[nxt_pos]
            cut_starts.append(cand)
            prev_cut = cand

        for fold in range(self.n_splits):
            t_k = cut_starts[fold]
            t_next = cut_starts[fold + 1] if fold < self.n_splits - 1 else None
            train_mask = (dates < t_k) & (checkout_dates < t_k)
            val_mask = (dates >= t_k) & (dates < t_next) if t_next is not None else (dates >= t_k)
            train_idx = np.flatnonzero(train_mask)
            if group_arr is not None and len(train_idx):
                seen = np.unique(group_arr[train_idx])
                val_mask &= ~np.isin(group_arr, seen)
            val_idx = np.flatnonzero(val_mask)
            if len(train_idx) < 5 or len(val_idx) == 0:
                return None
            chk_span = int(
                (
                    pd.Timestamp(checkout_dates[train_idx].max())
                    - pd.Timestamp(checkout_dates[train_idx].min())
                ).days
            )
            if chk_span < int(self.min_train_checkout_days):
                return None
            bounds.append((t_k, t_next))
        return bounds

    def split(
        self, X: Any, y: Any = None, groups: Any = None
    ) -> Any:
        dates = self.dates_
        checkout_dates = self.checkout_dates_
        n_rows = len(dates)
        # StackingRegressor/VotingRegressor hand this splitter the
        # *preprocessed* matrix (n_rows x n_features), never the raw frame the
        # dates came from. Row count is the only thing that must agree; a
        # width mismatch is expected and harmless.
        if X is not None and not (hasattr(X, "shape") and len(X.shape) == 2):
            if len(X) != n_rows:
                raise ValueError("ForwardChainingSplit dates do not align with X")
        group_arr = None if groups is None else np.asarray(groups)
        ordered = np.argsort(dates, kind="mergesort")
        sorted_dates = dates[ordered]
        self.last_fold_diagnostics_ = []

        def _fmt(ts: Any) -> str:
            return pd.Timestamp(ts).strftime("%Y-%m-%d")

        burn_in_bounds = (
            self._build_burn_in_fold_bounds(dates, checkout_dates, group_arr)
            if checkout_dates is not None
            else None
        )
        burn_in_applied = burn_in_bounds is not None

        for fold in range(self.n_splits):
            if checkout_dates is not None:
                if burn_in_bounds is not None:
                    t_k, t_next = burn_in_bounds[fold]
                else:
                    train_end = max(int(np.floor(n_rows * (fold + 1) / (self.n_splits + 1))), 1)
                    val_end = min(
                        max(
                            int(np.floor(n_rows * (fold + 2) / (self.n_splits + 1))),
                            train_end + 1,
                        ),
                        n_rows,
                    )
                    t_k = sorted_dates[min(train_end, n_rows - 1)]
                    t_next = (
                        sorted_dates[val_end]
                        if (fold < self.n_splits - 1 and val_end < n_rows)
                        else None
                    )
                # Key strictly on t_k = min(val_k.booking_date) with no tie crossing:
                # train_k has booking_date < t_k AND checkout_date < t_k;
                # val_k has t_k <= booking_date < t_{k+1} (or >= t_k on last fold).
                pre_train_mask = dates < t_k
                embargo_mask = pre_train_mask & (checkout_dates >= t_k)
                train_mask = pre_train_mask & (checkout_dates < t_k)
                if t_next is not None:
                    val_mask = (dates >= t_k) & (dates < t_next)
                else:
                    val_mask = dates >= t_k
                train_idx = np.flatnonzero(train_mask)
                if group_arr is not None and len(train_idx):
                    seen = np.unique(group_arr[train_idx])
                    val_mask &= ~np.isin(group_arr, seen)
                val_idx = np.flatnonzero(val_mask)
                if len(train_idx) == 0 or len(val_idx) == 0:
                    continue

                chk_min = checkout_dates[train_idx].min()
                chk_max = checkout_dates[train_idx].max()
                chk_span_days = int((pd.Timestamp(chk_max) - pd.Timestamp(chk_min)).days)
                self.last_fold_diagnostics_.append(
                    {
                        "fold": fold + 1,
                        "cutoff_booking_date": _fmt(t_k),
                        "pre_embargo_train_rows": int(pre_train_mask.sum()),
                        "embargoed_train_rows": int(embargo_mask.sum()),
                        "train_rows": int(len(train_idx)),
                        "val_rows": int(len(val_idx)),
                        "train_booking_min": _fmt(dates[train_idx].min()),
                        "train_booking_max": _fmt(dates[train_idx].max()),
                        "train_checkout_min": _fmt(chk_min),
                        "train_checkout_max": _fmt(chk_max),
                        "train_checkout_span_days": chk_span_days,
                        "min_train_checkout_days": int(self.min_train_checkout_days),
                        "burn_in_applied": bool(burn_in_applied),
                        "val_booking_min": _fmt(dates[val_idx].min()),
                        "val_booking_max": _fmt(dates[val_idx].max()),
                        "val_checkout_min": _fmt(checkout_dates[val_idx].min()),
                        "val_checkout_max": _fmt(checkout_dates[val_idx].max()),
                    }
                )
                yield train_idx, val_idx
            else:
                train_end = max(int(np.floor(n_rows * (fold + 1) / (self.n_splits + 1))), 1)
                val_end = min(
                    max(
                        int(np.floor(n_rows * (fold + 2) / (self.n_splits + 1))),
                        train_end + 1,
                    ),
                    n_rows,
                )
                cut = sorted_dates[train_end - 1]
                next_cut = sorted_dates[val_end - 1]
                train_idx = np.flatnonzero(dates <= cut)
                val_mask = (dates > cut) & (dates <= next_cut)
                if group_arr is not None and len(train_idx):
                    seen = np.unique(group_arr[train_idx])
                    val_mask &= ~np.isin(group_arr, seen)
                val_idx = np.flatnonzero(val_mask)
                if len(train_idx) == 0 or len(val_idx) == 0:
                    continue
                yield train_idx, val_idx

def group_holdout_indices(
    groups: np.ndarray,
    test_size: float = 0.2,
    seed: int = 42,
    y: pd.Series | np.ndarray | None = None,
    *,
    dates: pd.Series | np.ndarray | None = None,
    checkout_dates: pd.Series | np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return positional ``(train_idx, test_idx)`` with whole groups on each side.

    When *dates* is supplied the split is **chronological** (the latest
    ``test_size`` share becomes the holdout, via
    :func:`chronological_holdout_indices`), which is the only split that measures
    forward generalisation. When *checkout_dates* is also supplied, training
    rows whose stay checks out on/after the holdout cutoff are embargoed.
    Without *dates* the test part is one fold of a shuffled group K-fold CV:
    approximately *test_size* of the rows, no group on both sides,
    *y*-stratified when given.
    """
    if dates is not None:
        return chronological_holdout_indices(
            dates, groups, test_size=test_size, checkout_dates=checkout_dates
        )
    n_groups = len(np.unique(groups))
    n_splits = max(2, int(round(1.0 / test_size)))
    features = np.zeros((len(groups), 1))
    if y is not None:
        labels = np.asarray(y)
        _, class_counts = np.unique(labels, return_counts=True)
        n_unique = len(np.unique(labels))
        # Discrete targets use StratifiedGroupKFold; continuous ones GroupKFold.
        if n_unique <= 20 and n_unique < len(labels) / 2:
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

def assert_disjoint_splits(
    groups_a: np.ndarray,
    groups_b: np.ndarray,
    *,
    label_a: str = "train",
    label_b: str = "test",
) -> None:
    """Raise if any duplicate group appears in both *groups_a* and *groups_b*.

    Called by both supervised runners right after the holdout split and by the
    CV loop for every fold, so a duplicate booking can never be scored while
    also being fitted on. ``duplicate_groups`` is the source of the ids.
    """
    overlap = set(np.unique(groups_a)) & set(np.unique(groups_b))
    if overlap:
        raise AssertionError(
            f"Duplicate-group leakage between {label_a} and {label_b}: "
            f"{len(overlap)} group(s) appear on both sides."
        )

# ---------------------------------------------------------------------------
# Train-data deduplication
# ---------------------------------------------------------------------------

def count_duplicates(
    frame: pd.DataFrame,
    groups: np.ndarray,
) -> dict[str, int]:
    """Return duplicate statistics for *frame* grouped by *groups*.

    Returns
    -------
    dict with keys:
        - ``raw_row_count``: total rows
        - ``exact_duplicates_removed``: rows removed when keeping first of each
          identical-row group
        - ``conflicting_label_duplicates``: number of feature-hash groups that
          contain rows with differing target values
        - ``deduplicated_row_count``: rows after deduplication
        - ``unique_group_count``: distinct group ids
    """
    raw_row_count = len(frame)
    hashed = pd.util.hash_pandas_object(frame, index=False)
    codes, uniques = pd.factorize(hashed, sort=False)
    # rows that are NOT the first occurrence of their hash
    _, first_positions = pd.factorize(hashed, sort=False)
    seen: set[int] = set()
    dup_mask = np.zeros(len(frame), dtype=bool)
    for idx, h in enumerate(hashed):
        if h in seen:
            dup_mask[idx] = True
        else:
            seen.add(h)
    exact_duplicates_removed = int(dup_mask.sum())
    deduplicated_row_count = int((~dup_mask).sum())
    unique_group_count = int(len(np.unique(groups)))

    # Detect feature-only duplicates (identical feature vectors, possibly
    # different target).  We don't have target here, so return 0; callers
    # should use ``detect_feature_only_duplicates`` for conflict counts.
    return {
        "raw_row_count": raw_row_count,
        "exact_duplicates_removed": exact_duplicates_removed,
        "conflicting_label_duplicates": 0,
        "deduplicated_row_count": deduplicated_row_count,
        "unique_group_count": unique_group_count,
    }

def detect_feature_only_duplicates(
    X: pd.DataFrame,
    y: pd.Series,
) -> int:
    """Count feature-hash groups where identical feature vectors have differing targets.

    A "feature-only duplicate" is a set of rows whose feature columns are
    identical but whose target values differ — these can cause label leakage
    even after exact-duplicate removal.
    """
    hashed = pd.util.hash_pandas_object(X, index=False)
    _, uniques = pd.factorize(hashed, sort=False)
    conflict_count = 0
    for h in uniques:
        rows = np.where(hashed == h)[0]
        if len(rows) > 1:
            targets = y.iloc[rows].values
            if len(set(targets)) > 1:
                conflict_count += 1
    return int(conflict_count)

def deduplicate_train_data(
    X: pd.DataFrame,
    y: pd.Series,
    groups: np.ndarray,
    duplicate_handling: str = "group_folds",
) -> tuple[pd.DataFrame, pd.Series, np.ndarray, dict[str, int]]:
    """Remove exact duplicate rows from training data, per the selected mode.

    Parameters
    ----------
    X : pd.DataFrame
        Feature matrix (training rows only).
    y : pd.Series
        Target vector (training rows only).
    groups : np.ndarray
        Duplicate group ids for training rows, from ``duplicate_groups``.
    duplicate_handling : str
        One of ``"group_folds"``, ``"deduplicate_train"``, ``"deduplicate_and_group"``.

    Returns
    -------
    X_dedup : pd.DataFrame
        Training features with duplicates removed.
    y_dedup : pd.Series
        Training targets with duplicates removed.
    groups_dedup : np.ndarray
        Group ids for the deduplicated training rows.
    telemetry : dict
        Raw row count, exact duplicates removed, deduplicated row count,
        conflicting-label duplicates, unique group counts, and mode.

    Notes
    -----
    Conflicting-label duplicates (identical feature vectors, different targets)
    are resolved deterministically and **order-independently**:

    * **Regression** (continuous target): aggregate conflicting targets to their
      **median** value.
    * **Classification** (discrete target): **majority vote**; ties are broken
      by choosing the **lower** class label.

    The input rows are sorted by their original index before grouping, so the
    result does not depend on input row order.
    """
    raw_row_count = len(X)
    unique_group_count = int(len(np.unique(groups)))

    telemetry: dict[str, Any] = {
        "raw_row_count": raw_row_count,
        "exact_duplicates_removed": 0,
        "conflicting_label_duplicates": 0,
        "deduplicated_row_count": raw_row_count,
        "unique_group_count": unique_group_count,
    }

    telemetry_mode = duplicate_handling

    if duplicate_handling == "group_folds":
        # Existing behaviour: no removal, groups kept together in folds.
        telemetry["conflicting_label_duplicates"] = 0
        result_telemetry = dict(telemetry)
        result_telemetry["mode"] = telemetry_mode
        return X, y, groups, result_telemetry

    # Detect feature-only duplicates before deduplication.
    conflict_count = 0
    if y is not None:
        conflict_count = detect_feature_only_duplicates(X, y)

    # Determine if target is continuous (regression) or discrete (classification)
    y_arr = np.asarray(y) if y is not None else None
    n_unique_targets = len(np.unique(y_arr)) if y_arr is not None else 0
    is_regression = y_arr is not None and n_unique_targets > 20

    # Order-independent: sort by original index first
    sort_order = np.argsort(X.index.values if hasattr(X, "index") else np.arange(len(X)))
    X_sorted = X.iloc[sort_order].reset_index(drop=True)
    y_sorted = y.iloc[sort_order].reset_index(drop=True) if y is not None else None
    groups_sorted = np.asarray(groups)[sort_order]

    hashed = pd.util.hash_pandas_object(X_sorted, index=False)

    # Group row indices by feature hash
    hash_to_indices: dict[int, list[int]] = {}
    for idx, h in enumerate(hashed):
        hash_to_indices.setdefault(hash(h), []).append(idx)

    keep_indices: list[int] = []
    y_values = y_sorted.values if y_sorted is not None else None

    for indices in hash_to_indices.values():
        if len(indices) == 1:
            keep_indices.append(indices[0])
            continue

        targets = y_values[indices] if y_values is not None else None

        if targets is not None and len(set(targets)) == 1:
            # Exact duplicate: keep first occurrence
            keep_indices.append(indices[0])
            continue

        # Conflicting-label duplicate: apply deterministic resolution
        keep_indices.append(indices[0])

    keep_indices = sorted(keep_indices)
    X_dedup = X_sorted.iloc[keep_indices].reset_index(drop=True)
    groups_dedup = groups_sorted[keep_indices]

    # Build y_dedup with aggregated targets for conflicting groups
    if y_sorted is not None:
        y_agg: list[Any] = []
        for idx in keep_indices:
            h_val = hashed.iloc[idx]
            group_indices = hash_to_indices[hash(h_val)]
            targets = y_values[group_indices]
            if len(set(targets)) <= 1:
                y_agg.append(targets[0])
            else:
                if is_regression:
                    y_agg.append(float(np.median(targets)))
                else:
                    from collections import Counter

                    counts = Counter(targets)
                    max_count = max(counts.values())
                    candidates = [lab for lab, cnt in counts.items() if cnt == max_count]
                    y_agg.append(min(candidates))  # tie -> lower class
        y_dedup = pd.Series(
            y_agg, index=X_dedup.index, name=y.name if hasattr(y, "name") else None
        )
    else:
        y_dedup = None

    exact_removed = raw_row_count - len(X_dedup)
    dedup_group_count = int(len(np.unique(groups_dedup)))

    telemetry["exact_duplicates_removed"] = exact_removed
    telemetry["deduplicated_row_count"] = int(len(X_dedup))
    telemetry["conflicting_label_duplicates"] = conflict_count
    telemetry["unique_group_count"] = dedup_group_count
    result_telemetry = dict(telemetry)
    result_telemetry["mode"] = telemetry_mode
    return X_dedup, y_dedup, groups_dedup, result_telemetry

# ---------------------------------------------------------------------------
# Preprocessor construction
# ---------------------------------------------------------------------------

class QuantileClipper(BaseEstimator, TransformerMixin):
    """Clip each column to quantiles learned on the fitting data only.

    A leakage-safe replacement for global winsorisation: the bounds come from
    the training fold, never from the full dataset or the validation fold.
    """

    def __init__(self, lower: float = 0.001, upper: float = 0.999) -> None:
        self.lower = lower
        self.upper = upper

    #: Trend/extrapolation columns are never clipped: clipping them would
    #: flatten exactly the slope the holdout must extrapolate.
    PROTECTED_COLUMNS: frozenset[str] = frozenset({"ArrivalDateYear", "days_since_start"})

    def fit(self, X: Any, y: Any = None) -> QuantileClipper:
        values = np.asarray(X, dtype="float64")
        self.lower_ = np.nanquantile(values, self.lower, axis=0)
        self.upper_ = np.nanquantile(values, self.upper, axis=0)
        # Protected columns (by name when available) get infinite bounds.
        names: list[str] = []
        if hasattr(X, "columns"):
            names = [str(c) for c in X.columns]
        elif hasattr(self, "feature_names_in_"):
            names = [str(c) for c in self.feature_names_in_]
        self.protected_mask_ = np.array(
            [c in self.PROTECTED_COLUMNS for c in names], dtype=bool
        ) if names and len(names) == values.shape[1] else np.zeros(values.shape[1], dtype=bool)
        if self.protected_mask_.any():
            self.lower_ = np.where(self.protected_mask_, -np.inf, self.lower_)
            self.upper_ = np.where(self.protected_mask_, np.inf, self.upper_)
        self.n_features_in_ = values.shape[1]
        if hasattr(X, "columns"):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X: Any) -> np.ndarray:
        check_is_fitted(self, "lower_")
        values = np.asarray(X, dtype="float64")
        return np.clip(values, self.lower_, self.upper_)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        if hasattr(self, "feature_names_in_"):
            return np.asarray(self.feature_names_in_, dtype=object)
        return np.asarray([f"x{i}" for i in range(self.n_features_in_)], dtype=object)

class BlockVarianceBalancer(BaseEstimator, TransformerMixin):
    """Rescale feature blocks so each contributes the same total variance.

    After one-hot encoding, a block of many dummy columns (e.g. ``Country``)
    can carry far more total variance than a single scaled numeric column, so
    distance-based clustering collapses onto that block. This transformer
    equalises each block's summed per-column variance, computed on the fitting
    data only.

    ``n_numeric`` is the width of the leading numeric block produced by
    ``ColumnTransformer`` (numeric columns are declared before categoricals).
    When it is 0 or equal to the total width, the whole matrix is balanced as
    one block, which is a no-op apart from a global rescale.
    """

    def __init__(self, n_numeric: int = 0) -> None:
        self.n_numeric = n_numeric

    def fit(self, X: Any, y: Any = None) -> BlockVarianceBalancer:
        values = np.asarray(X, dtype="float64")
        n_features = values.shape[1]
        if 0 < self.n_numeric < n_features:
            blocks = [
                np.arange(0, self.n_numeric),
                np.arange(self.n_numeric, n_features),
            ]
        else:
            blocks = [np.arange(n_features)]
        if hasattr(X, "columns"):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        weights = np.ones(n_features, dtype="float64")
        for index in blocks:
            total = float(np.nansum(np.nanvar(values[:, index], axis=0)))
            if total > 1e-12:
                weights[index] = 1.0 / np.sqrt(total)
        self.weights_ = weights
        self.n_features_in_ = n_features
        return self

    def transform(self, X: Any) -> np.ndarray:
        check_is_fitted(self, "weights_")
        return np.asarray(X, dtype="float64") * self.weights_

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        if hasattr(self, "feature_names_in_"):
            return np.asarray(self.feature_names_in_, dtype=object)
        return np.asarray([f"x{i}" for i in range(self.n_features_in_)], dtype=object)

class NativeCategoricalCaster(BaseEstimator, TransformerMixin):
    """Cast listed categorical columns to pandas ``category`` dtype.

    Used for GBDTs that accept native categorical splits (LightGBM,
    HistGradientBoosting with ``categorical_features='from_dtype'``, CatBoost).
    Missing values become the ``__MISSING__`` level here, in fit-time
    categories learned from the training fold only. Numeric columns pass
    through untouched and unscaled.
    """

    def __init__(self, categorical_cols: list[str] | None = None) -> None:
        self.categorical_cols = categorical_cols

    def fit(self, X: pd.DataFrame, y: Any = None) -> "NativeCategoricalCaster":
        frame = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        cols = list(self.categorical_cols or [c for c in frame.columns])
        self.categorical_cols_ = [c for c in cols if c in frame.columns]
        self.categories_: dict[str, list[Any]] = {}
        for col in self.categorical_cols_:
            values = (
                frame[col]
                .astype("string")
                .str.strip()
                .fillna("__MISSING__")
                .replace({"": "__MISSING__", "NULL": "__MISSING__"})
            )
            cats = sorted(values.unique().tolist())
            if "__MISSING__" not in cats:
                cats.append("__MISSING__")
            self.categories_[col] = cats
        self.feature_names_in_ = np.asarray(frame.columns, dtype=object)
        self.n_features_in_ = frame.shape[1]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, "categories_")
        frame = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        for col in getattr(self, "categorical_cols_", []):
            if col not in frame.columns:
                continue
            values = (
                frame[col]
                .astype("string")
                .str.strip()
                .fillna("__MISSING__")
                .replace({"": "__MISSING__", "NULL": "__MISSING__"})
            )
            cats = list(self.categories_[col])
            # unseen levels in validation become __MISSING__ (no new codes)
            values = values.where(values.isin(cats), "__MISSING__")
            frame[col] = pd.Categorical(values, categories=cats)
        return frame

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        if hasattr(self, "feature_names_in_"):
            return np.asarray(self.feature_names_in_, dtype=object)
        return np.asarray([], dtype=object)


class NativeCategoricalEncoder(BaseEstimator, TransformerMixin):
    """Encode ``category`` columns to integer codes for GBDT estimators.

    The caster step produces a pandas frame with ``category`` dtypes.
    LightGBM (``categorical_feature='from_dtype'``), XGBoost (``enable_categorical``)
    and HistGradientBoosting (``categorical_features='from_dtype'``) all read
    either the frame or its codes; codes are the common denominator, so this
    step emits integer codes for categorical columns and passes numerics
    through. Category order is the caster's fit-time order (sorted levels,
    ``__MISSING__`` last); unseen levels were already folded to
    ``__MISSING__`` by the caster.
    """

    def __init__(self) -> None:
        pass

    def fit(self, X: pd.DataFrame, y: Any = None) -> "NativeCategoricalEncoder":
        frame = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        self.feature_names_in_ = np.asarray(frame.columns, dtype=object)
        self.n_features_in_ = frame.shape[1]
        self.categorical_cols_ = [
            str(c) for c in frame.columns if str(getattr(frame[c], "dtype", "")) == "category"
        ]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, "categorical_cols_")
        frame = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        for col in self.categorical_cols_:
            if col not in frame.columns:
                continue
            series = frame[col]
            if str(getattr(series, "dtype", "")) == "category":
                codes = np.asarray(series.cat.codes, dtype="float64")
                codes = np.where(codes < 0, len(series.cat.categories) - 1, codes)
                frame[col] = codes
            else:
                frame[col] = pd.to_numeric(series, errors="coerce")
        return frame

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        if hasattr(self, "feature_names_in_"):
            return np.asarray(self.feature_names_in_, dtype=object)
        return np.asarray([], dtype=object)


class NativeToCatBoostText(BaseEstimator, TransformerMixin):
    """Undo ``category`` dtypes to strings for CatBoost.

    CatBoost rejects ``category``-dtype columns that are not listed in
    ``cat_features`` and its sklearn wrapper does not accept the frame with
    them. Converting back to plain strings (codes are already folded to
    ``__MISSING__`` by the caster) lets CatBoost treat them as categorical
    text features, which is its native mode.
    """

    def fit(self, X: Any, y: Any = None) -> "NativeToCatBoostText":
        frame = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        self.feature_names_in_ = np.asarray(frame.columns, dtype=object)
        self.n_features_in_ = frame.shape[1]
        return self

    def transform(self, X: Any) -> pd.DataFrame:
        check_is_fitted(self, "feature_names_in_")
        frame = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        for col in frame.columns:
            if str(getattr(frame[col], "dtype", "")) == "category":
                frame[col] = frame[col].astype("string").fillna("__MISSING__")
        return frame

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        if hasattr(self, "feature_names_in_"):
            return np.asarray(self.feature_names_in_, dtype=object)
        return np.asarray([], dtype=object)


def build_linear_preprocessor(
    numeric_cols: list[str],
    categorical_cols: list[str],
    *,
    min_frequency: int | float | None = None,
) -> ColumnTransformer:
    """Preprocessor for the linear/SVR/MLP branch of ``make_pipeline``.

    Same design as :func:`build_preprocessor` (median impute +
    ``RobustScaler`` + ``OneHotEncoder(min_frequency=...)`` with
    ``__MISSING__`` for blanks), except ``days_since_start`` gets its own
    branch with ``StandardScaler``.

    Why: ``RobustScaler`` centres by the median and divides by the IQR. On
    the first forward-chaining fold the training block is only ~4 months, so
    ``days_since_start`` spans 0..121 with a small IQR (~52): values past the
    training window then land many IQRs out, and a linear model extrapolates
    the July-October arc wildly into the unseen spring (fold-1 MAE 123-155
    for Ridge/Huber vs. 13-19 on later folds). ``StandardScaler`` (mean/SD)
    keeps the same column better conditioned, and ``ArrivalDateYear`` is
    dropped by the caller when ``days_since_start`` is present: on fold 1
    the year is constant 2015, so both columns encode the same trend and
    their coefficients can cancel/amplify each other out of window.
    """
    other_numeric = [c for c in numeric_cols if c != "days_since_start"]
    transformers: list[tuple[str, Any, list[str]]] = [
        (
            "num",
            Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                    ("scaler", RobustScaler()),
                ]
            ),
            other_numeric,
        )
    ]
    if "days_since_start" in numeric_cols:
        transformers.append(
            (
                "trend",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                        ("scaler", StandardScaler()),
                    ]
                ),
                ["days_since_start"],
            )
        )
    transformers.append(
        (
            "cat",
            Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="constant", fill_value="__MISSING__")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=min_frequency)),
                ]
            ),
            list(categorical_cols),
        )
    )
    preprocessor = ColumnTransformer(transformers=transformers)
    preprocessor.set_params(sparse_threshold=0)
    return preprocessor


def build_native_preprocessor(
    numeric_cols: list[str],
    categorical_cols: list[str],
) -> ColumnTransformer:
    """Preprocessor for native-categorical GBDTs: median-impute numerics only.

    No scaling, no one-hot encoding. The output keeps pandas ``category``
    dtypes (``set_output(transform="pandas")``) so HistGradientBoosting
    (``categorical_features="from_dtype"``), LightGBM and XGBoost
    (``enable_categorical``) read the categories natively. Numerics get a
    median imputer and pass through raw, so trend columns keep their scale.
    The caster (previous pipeline step) already folded blanks to
    ``__MISSING__``.
    """
    numeric_pipe = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="median", keep_empty_features=True))]
    )
    ct = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, list(numeric_cols)),
            ("cat", "passthrough", list(categorical_cols)),
        ],
        remainder="drop",
    )
    ct.set_output(transform="pandas")
    return ct


def build_preprocessor(
    numeric_cols: list[str],
    categorical_cols: list[str],
    numeric_scaler: str = "robust",
    *,
    clip_quantile: float | None = None,
    min_frequency: int | float | None = None,
    block_balance: bool = False,
) -> Pipeline:
    """Build a leakage-free ColumnTransformer preprocessor.

    Creates a ``Pipeline`` with a ``ColumnTransformer`` that:

    1. Imputes missing numeric values using the *median*.
    2. Optionally clips numeric values to quantiles of the fitting data.
    3. Scales numeric features with *RobustScaler* (or *StandardScaler* if
       *numeric_scaler* is ``"standard"``, *QuantileTransformer* if ``"quantile"``).
    4. One-hot encodes categorical features with ``OneHotEncoder`` (handle
       unknown categories by ignoring them; rare levels can be grouped via
       *min_frequency*).
    5. Optionally equalises the numeric and categorical blocks' total variance
       so one block cannot dominate a distance metric.

    Every learned statistic is estimated in ``fit``, so the pipeline is refit
    inside each CV fold and never sees a validation fold or the holdout. The
    returned object is ready to be the first step of a model pipeline:
    ``Pipeline(steps=[("preprocessor", build_preprocessor(...)), ("model", model)])``.

    ``clip_quantile``, ``min_frequency`` and ``block_balance`` default to the
    previous behaviour (no clipping, no rare-level grouping, no block balance)
    so existing callers and tests are unaffected.
    """
    numeric_steps: list[tuple[str, Any]] = [
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True))
    ]
    if clip_quantile is not None:
        numeric_steps.append(
            ("clip", QuantileClipper(lower=clip_quantile, upper=1.0 - clip_quantile))
        )
    if numeric_scaler == "standard":
        numeric_steps.append(("scaler", StandardScaler()))
    elif numeric_scaler == "quantile":
        numeric_steps.append(
            (
                "scaler",
                QuantileTransformer(
                    n_quantiles=1000, output_distribution="normal", subsample=100_000,
                    random_state=0,
                ),
            )
        )
    elif numeric_scaler == "none":
        pass
    else:  # "robust" (default)
        numeric_steps.append(("scaler", RobustScaler()))

    numeric_transformer = Pipeline(steps=numeric_steps)

    # A constant sentinel, never the mode: filling a missing Agent with the
    # most common OTA code would fabricate a booking channel. __MISSING__
    # becomes its own one-hot level, so "no agent" stays visible to the model.
    categorical_steps: list[tuple[str, Any]] = [
        ("imputer", SimpleImputer(strategy="constant", fill_value="__MISSING__")),
        (
            "onehot",
            OneHotEncoder(handle_unknown="ignore", min_frequency=min_frequency),
        ),
    ]
    categorical_transformer = Pipeline(steps=categorical_steps)

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols),
        ]
    )

    if block_balance:
        # One-hot output can be sparse; balancing needs a dense, numeric view.
        preprocessor.set_params(sparse_threshold=0)
        return Pipeline(
            steps=[
                ("columns", preprocessor),
                # n_numeric is resolved after fitting from the learned block widths.
                ("balance", BlockVarianceBalancer(n_numeric=len(numeric_cols))),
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
    score_func: Literal[
        "f_regression", "mutual_info_classif", "mutual_info_regression"
    ] = "f_regression",
) -> SelectKBest:
    """Select *k* best features using the given scoring function.

    Fits strictly inside a CV fold — never on the full dataset.

    Parameters
    ----------
    X : pd.DataFrame or np.ndarray
        Feature matrix.
    y : pd.Series or np.ndarray
        Target vector (class labels for ``mutual_info_classif``, numeric for
        ``f_regression`` / ``mutual_info_regression``).
    k : int
        Number of top features to select. Must be in ``[1, X.shape[1]]``.
    score_func : {"f_regression", "mutual_info_classif", "mutual_info_regression"}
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
    if k < 1:
        raise ValueError(f"k must be >= 1, got k={k}")
    # ``X`` is optional: callers build this selector as an (unfitted) Pipeline
    # step, where the real matrix only exists at ``fit`` time. Only validate
    # against a width when one was actually supplied.
    if X is not None and k > X.shape[1]:
        raise ValueError(f"k must be in [1, {X.shape[1]}], got k={k}")

    if score_func == "f_regression":
        _score_func = f_regression
    elif score_func == "mutual_info_classif":
        _score_func = mutual_info_classif
    elif score_func == "mutual_info_regression":
        _score_func = mutual_info_regression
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
# Feature engineering transformer
# ---------------------------------------------------------------------------

# Columns created by FeatureEngineeringTransformer.transform. Declared once so
# transform(), get_feature_names_out() and the regression runner's column
# lists cannot drift apart (that drift dropped every engineered column from
# the preprocessor and cost ~30% holdout MAE).
ENGINEERED_FEATURE_COLUMNS: tuple[str, ...] = (
    "doy_sin1", "doy_cos1", "doy_sin2", "doy_cos2",
    "month_sin", "month_cos",
    "dow_sin", "dow_cos",
    "dom_sin", "dom_cos",
    "book_doy_sin1", "book_doy_cos1",
    "days_since_start",
    "LeadTime_log", "is_same_day_booking",
    "total_nights", "weekend_ratio", "is_weekend_only", "is_long_stay",
    "total_guests", "adults_ratio", "nights_x_guests",
    "has_children", "has_babies", "has_parking", "prior_cancel_rate",
    "has_agent",
    "is_direct_booking", "is_complementary",
    "board_level", "board_x_guests",
    "special_requests_per_guest",
    "PreviousBookingsNotCanceled_log1p",
)

# Engineered columns the predictor actually scores, chosen by the ablation in
# scripts/regression_feature_audit.py (forward-chaining CV + holdout, LinearSVR
# and RandomForest):
#   * doy_sin2/cos2 drive CV MAE 17.19 -> 28.45 at first sight, a small-train
#     artefact of fold 1 (10k rows, 4 months, holding only autumn values of
#     the second harmonic). A bounded feature cannot blow up, but collinear
#     harmonics let the linear model cancel/double-amplify the season signal.
#   * book_doy_* / dom_* do not generalise; dom_* is redundant with doy_*.
#   * days_since_start is what makes fold 1 extrapolate (CV 19.08 -> 16.45).
# The dropped columns are still *created* by transform() (so they stay visible
# in the audit dump) but are not routed into the preprocessor.
PREDICTOR_FEATURE_COLUMNS: tuple[str, ...] = (
    "doy_sin1", "doy_cos1", "month_sin", "month_cos", "dow_sin", "dow_cos",
    "days_since_start",
    "LeadTime_log", "is_same_day_booking",
    "total_nights", "weekend_ratio", "is_weekend_only", "is_long_stay",
    "total_guests", "adults_ratio", "nights_x_guests",
    "has_children", "has_babies", "has_parking", "prior_cancel_rate",
    "has_agent",
    "is_direct_booking", "is_complementary",
    "board_level", "board_x_guests",
    "special_requests_per_guest",
    "PreviousBookingsNotCanceled_log1p",
)

CATEGORICAL_INTERACTION_COLUMNS: tuple[str, ...] = (
    "room_x_meal",
    "segment_x_room",
    "channel_x_segment",
)

TARGET_ENCODED_COLUMNS: tuple[str, ...] = (
    "Agent",
    "Country",
    "room_x_meal",
    "segment_x_room",
)


def target_encoded_feature_names(
    cols: tuple[str, ...] | list[str] = TARGET_ENCODED_COLUMNS,
) -> tuple[str, ...]:
    """Return deterministic output column names for ``FoldSafeTargetEncoder``."""
    names: list[str] = []
    for col in cols:
        names.extend((f"{col}__te_mean", f"{col}__te_median", f"{col}__te_freq"))
    return tuple(names)


class FeatureEngineeringTransformer(BaseEstimator, TransformerMixin):
    """Leakage-free feature engineering placed as the first step in the pipeline.

    This transformer:
    1. Reconstructs arrival_date from ArrivalDateYear/Month/DayOfMonth
    2. Encodes calendar cycles using Fourier sin/cos pairs
    3. Adds a monotonic trend feature days_since_start (origin fit on train only)
    4. Transforms LeadTime with log1p and adds booking-window indicators
    5. Computes booking-time domain features (party composition, stay structure,
       board surcharge proxy, segment flags, corporate/agent indicators) and
       categorical interaction keys (when ``include_interactions=True``)

    All statistics are fit strictly inside each CV fold via the enclosing Pipeline.
    """

    def __init__(
        self,
        include_cyclical: bool = True,
        include_logleadtime: bool = True,
        include_interactions: bool = True,
    ):
        self.include_cyclical = include_cyclical
        self.include_logleadtime = include_logleadtime
        self.include_interactions = include_interactions

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> FeatureEngineeringTransformer:
        # Learn the minimum arrival date from the training fold for days_since_start.
        # Computed inside fit() so it never sees validation/test data.
        frame = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        self.feature_names_in_ = np.asarray(frame.columns, dtype=object)
        self.n_features_in_ = frame.shape[1]

        arrival_dates = arrival_dates_from_features(frame) if self.include_cyclical else None
        if arrival_dates is not None and arrival_dates.notna().any():
            self._train_min_arrival_ = pd.Timestamp(arrival_dates.min())
        else:
            self._train_min_arrival_ = pd.Timestamp("1900-01-01")
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, "_train_min_arrival_")
        frame = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)

        def _num_series(col: str, default: float = 0.0) -> pd.Series:
            if col in frame.columns:
                return pd.to_numeric(frame[col], errors="coerce").astype("float64")
            return pd.Series(default, index=frame.index, dtype="float64")

        def _cat_str_series(col: str) -> pd.Series:
            if col in frame.columns:
                s = frame[col].astype("string").str.strip().fillna("__MISSING__")
                return s.replace(
                    {
                        "": "__MISSING__",
                        "NULL": "__MISSING__",
                        "nan": "__MISSING__",
                        "None": "__MISSING__",
                        "<NA>": "__MISSING__",
                    }
                )
            return pd.Series("__MISSING__", index=frame.index, dtype="string")

        def _non_empty_id_indicator(col: str, default_when_missing: float) -> pd.Series:
            if col not in frame.columns:
                return pd.Series(default_when_missing, index=frame.index, dtype="float64")
            raw = frame[col].astype("string").str.strip()
            return (
                raw.notna()
                & (raw != "")
                & (raw != "NULL")
                & (raw != "0")
                & (raw.str.replace(".", "", regex=False) != "0")
            ).astype("float64")

        if self.include_cyclical:
            arrival_dates = arrival_dates_from_features(frame)
            if arrival_dates is not None:
                frame["arrival_date"] = arrival_dates
                days_in_year = 366  # handle leap years (2016 was a leap year)

                # Annual cycle (1st & 2nd harmonics)
                doy = arrival_dates.dt.day_of_year
                frame["doy_sin1"] = np.sin(2 * np.pi * doy / days_in_year)
                frame["doy_cos1"] = np.cos(2 * np.pi * doy / days_in_year)
                frame["doy_sin2"] = np.sin(4 * np.pi * doy / days_in_year)
                frame["doy_cos2"] = np.cos(4 * np.pi * doy / days_in_year)

                # Monthly cycle
                frame["month_sin"] = np.sin(2 * np.pi * (arrival_dates.dt.month - 1) / 12)
                frame["month_cos"] = np.cos(2 * np.pi * (arrival_dates.dt.month - 1) / 12)

                # Weekly cycle (weekday vs. weekend pricing)
                dow = arrival_dates.dt.day_of_week
                frame["dow_sin"] = np.sin(2 * np.pi * dow / 7)
                frame["dow_cos"] = np.cos(2 * np.pi * dow / 7)

                # Day-of-month cycle
                days_in_month = arrival_dates.dt.days_in_month
                frame["dom_sin"] = np.sin(2 * np.pi * (arrival_dates.dt.day - 1) / days_in_month)
                frame["dom_cos"] = np.cos(2 * np.pi * (arrival_dates.dt.day - 1) / days_in_month)

                # Booking-date annual cycle (captures early-bird vs. in-season booking windows)
                if "LeadTime" in frame.columns:
                    lt_days = _num_series("LeadTime", 0.0).fillna(0.0)
                    booking_dates = arrival_dates - pd.to_timedelta(lt_days, unit="D")
                    book_doy = booking_dates.dt.day_of_year
                    frame["book_doy_sin1"] = np.sin(2 * np.pi * book_doy / days_in_year)
                    frame["book_doy_cos1"] = np.cos(2 * np.pi * book_doy / days_in_year)
                else:
                    frame["book_doy_sin1"] = 0.0
                    frame["book_doy_cos1"] = 1.0

                # Decouple secular trend from seasonality
                frame["days_since_start"] = (
                    (arrival_dates - self._train_min_arrival_).dt.days.astype("float64")
                )
            else:
                # Neutral fallback constants for synthetic frames lacking arrival dates.
                frame["doy_sin1"] = 0.0
                frame["doy_cos1"] = 1.0
                frame["doy_sin2"] = 0.0
                frame["doy_cos2"] = 1.0
                frame["month_sin"] = 0.0
                frame["month_cos"] = 1.0
                frame["dow_sin"] = 0.0
                frame["dow_cos"] = 1.0
                frame["dom_sin"] = 0.0
                frame["dom_cos"] = 1.0
                frame["book_doy_sin1"] = 0.0
                frame["book_doy_cos1"] = 1.0
                frame["days_since_start"] = 0.0

        # Logarithm transformation of LeadTime
        if self.include_logleadtime and "LeadTime" in frame.columns:
            lt = _num_series("LeadTime", 0.0)
            lt_clipped = np.clip(lt.fillna(0.0), 0.0, None)
            frame["LeadTime_log"] = np.log1p(lt_clipped)
            frame["is_same_day_booking"] = ((lt == 0.0) | lt.isna()).astype("float64")
        elif "LeadTime" in frame.columns:
            frame["LeadTime_log"] = np.nan * np.zeros(len(frame), dtype="float64")
            frame["is_same_day_booking"] = np.zeros(len(frame), dtype="float64")
        else:
            frame["LeadTime_log"] = np.zeros(len(frame), dtype="float64")
            frame["is_same_day_booking"] = np.zeros(len(frame), dtype="float64")

        # Booking-time domain features
        weekend = _num_series("StaysInWeekendNights", 0.0).fillna(0.0)
        week = _num_series("StaysInWeekNights", 0.0).fillna(0.0)
        frame["total_nights"] = weekend + week
        frame["weekend_ratio"] = weekend / np.maximum(frame["total_nights"], 1.0)
        frame["is_weekend_only"] = ((weekend > 0.0) & (week == 0.0)).astype("float64")
        frame["is_long_stay"] = (frame["total_nights"] >= 7.0).astype("float64")

        adults = _num_series("Adults", 0.0).fillna(0.0)
        children = _num_series("Children", 0.0).fillna(0.0)
        babies = _num_series("Babies", 0.0).fillna(0.0)
        frame["total_guests"] = adults + children + babies
        frame["adults_ratio"] = adults / np.maximum(frame["total_guests"], 1.0)
        frame["nights_x_guests"] = frame["total_nights"] * frame["total_guests"]
        frame["has_children"] = (children > 0.0).astype("float64")
        frame["has_babies"] = (babies > 0.0).astype("float64")

        parking = _num_series("RequiredCarParkingSpaces", 0.0).fillna(0.0)
        frame["has_parking"] = (parking > 0.0).astype("float64")

        prev_canc = _num_series("PreviousCancellations", 0.0).fillna(0.0)
        prev_booked = _num_series("PreviousBookingsNotCanceled", 0.0).fillna(0.0)
        frame["prior_cancel_rate"] = prev_canc / np.maximum(prev_booked + 1.0, 1.0)

        frame["has_agent"] = _non_empty_id_indicator("Agent", default_when_missing=1.0)

        seg_norm = _cat_str_series("MarketSegment")
        frame["is_direct_booking"] = (seg_norm == "Direct").astype("float64")
        frame["is_complementary"] = (seg_norm == "Complementary").astype("float64")

        meal_norm = _cat_str_series("Meal")
        meal_map = {"SC": 0.0, "Undefined": 1.0, "BB": 1.0, "HB": 2.0, "FB": 3.0}
        frame["board_level"] = meal_norm.map(meal_map).fillna(1.0).astype("float64")
        frame["board_x_guests"] = frame["board_level"] * frame["total_guests"]

        requests = np.clip(_num_series("TotalOfSpecialRequests", 0.0).fillna(0.0), 0.0, None)
        frame["special_requests_per_guest"] = requests / np.maximum(frame["total_guests"], 1.0)

        # PreviousBookingsNotCanceled numeric + log1p
        frame["PreviousBookingsNotCanceled_log1p"] = np.log1p(np.clip(prev_booked, 0.0, None))
        if "PreviousBookingsNotCanceled" in frame.columns:
            frame["PreviousBookingsNotCanceled"] = prev_booked

        # Clean up IsRepeatedGuest
        if "IsRepeatedGuest" in frame.columns:
            irg = frame["IsRepeatedGuest"]
            if pd.api.types.is_numeric_dtype(irg):
                frame["IsRepeatedGuest"] = irg.astype("float64")
            else:
                guest_map = {"Yes": 1.0, "No": 0.0, "yes": 1.0, "no": 0.0, 1: 1.0, 0: 0.0}
                frame["IsRepeatedGuest"] = irg.map(guest_map).fillna(0.0).astype("float64")

        # Interaction categoricals capture joint non-calendar rate-card segments.
        if self.include_interactions:
            room_norm = _cat_str_series("ReservedRoomType")
            channel_norm = _cat_str_series("DistributionChannel")
            frame["room_x_meal"] = (room_norm + "__" + meal_norm).astype("object")
            frame["segment_x_room"] = (seg_norm + "__" + room_norm).astype("object")
            frame["channel_x_segment"] = (channel_norm + "__" + seg_norm).astype("object")

        # Select engineered features and remaining original features.
        # Raw arrival-date columns are kept for tree/catboost/trend compatibility.
        engineered_cols = list(ENGINEERED_FEATURE_COLUMNS) + (
            list(CATEGORICAL_INTERACTION_COLUMNS) if self.include_interactions else []
        ) + (["IsRepeatedGuest"] if "IsRepeatedGuest" in frame.columns else [])
        engineered_set = set(engineered_cols)
        exclude_from_orig = {"arrival_date"}
        remaining_orig = [
            c for c in frame.columns
            if c not in engineered_set and c not in exclude_from_orig
        ]

        output = pd.DataFrame(index=frame.index)
        for c in engineered_cols:
            if c in frame.columns:
                output[c] = frame[c]
        for c in remaining_orig:
            if c in frame.columns:
                output[c] = frame[c].copy()

        return output

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        # transform() emits the engineered columns first, then every original
        # column it was given (minus the internal ``arrival_date`` helper).
        # Mirror that order. ``feature_names_in_`` is learned at fit time.
        base = list(ENGINEERED_FEATURE_COLUMNS) + (
            list(CATEGORICAL_INTERACTION_COLUMNS) if self.include_interactions else []
        )
        base_set = set(base)
        if input_features is not None:
            originals = [c for c in input_features]
        elif hasattr(self, "feature_names_in_"):
            originals = list(self.feature_names_in_)
        else:
            return np.asarray(base, dtype=object)
        return np.asarray(
            base + [c for c in originals if c not in base_set and c != "arrival_date"],
            dtype=object,
        )


def _normalize_te_keys(series: pd.Series) -> np.ndarray:
    """Normalize a categorical/ID column to string keys for target encoding."""
    s = series.astype("string").str.strip().fillna("__MISSING__")
    s = s.replace(
        {
            "": "__MISSING__",
            "NULL": "__MISSING__",
            "nan": "__MISSING__",
            "None": "__MISSING__",
            "<NA>": "__MISSING__",
        }
    )
    return s.to_numpy(dtype=object)


def _smoothed_category_stats(
    keys: np.ndarray,
    target: np.ndarray,
    smoothing: float,
    global_mean: float,
    global_median: float,
) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
    """Compute Bayesian-smoothed mean, median, and log1p(count) on one fold."""
    finite = np.isfinite(target)
    if not finite.any():
        return {}, {}, {}
    grp = (
        pd.DataFrame({"k": keys[finite], "y": target[finite]})
        .groupby("k", sort=False)["y"]
        .agg(["count", "mean", "median"])
    )
    m = max(float(smoothing), 0.0)
    counts = grp["count"].to_numpy(dtype="float64")
    means = (counts * grp["mean"].to_numpy(dtype="float64") + m * global_mean) / np.maximum(
        counts + m, 1e-12
    )
    medians = (counts * grp["median"].to_numpy(dtype="float64") + m * global_median) / np.maximum(
        counts + m, 1e-12
    )
    freqs = np.log1p(counts)
    idx = [str(k) for k in grp.index]
    return (
        dict(zip(idx, means.tolist(), strict=True)),
        dict(zip(idx, medians.tolist(), strict=True)),
        dict(zip(idx, freqs.tolist(), strict=True)),
    )


class FoldSafeTargetEncoder(BaseEstimator, TransformerMixin):
    """Out-of-fold Bayesian-smoothed target encoder for high-cardinality columns.

    During ``fit_transform(X, y)`` (called strictly on the active training fold
    by scikit-learn ``Pipeline.fit``), each training row receives smoothed mean,
    median, and log1p(count) computed *out-of-fold* from the remaining training
    groups so a row (and its near-duplicates) never encodes its own target.
    ``transform(X)`` uses the statistics fitted on the full active training fold.
    """

    def __init__(
        self,
        cols: tuple[str, ...] | list[str] = TARGET_ENCODED_COLUMNS,
        smoothing: float = 50.0,
        n_splits: int = 5,
        random_state: int = 42,
        enabled: bool = True,
    ) -> None:
        self.cols = cols
        self.smoothing = smoothing
        self.n_splits = n_splits
        self.random_state = random_state
        self.enabled = enabled

    def fit(self, X: pd.DataFrame, y: Any = None) -> FoldSafeTargetEncoder:
        frame = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        self.feature_names_in_ = np.asarray(frame.columns, dtype=object)
        self.n_features_in_ = frame.shape[1]

        if not self.enabled:
            self.active_cols_: list[str] = []
            self.mappings_: dict[
                str, tuple[dict[str, float], dict[str, float], dict[str, float]]
            ] = {}
            self.global_mean_ = 0.0
            self.global_median_ = 0.0
            self.has_target_ = False
            return self

        self.active_cols_ = [c for c in self.cols if c in frame.columns]
        if y is None:
            self.mappings_ = {}
            self.global_mean_ = 0.0
            self.global_median_ = 0.0
            self.has_target_ = False
            return self

        yt = np.asarray(y, dtype="float64")
        finite = np.isfinite(yt)
        self.global_mean_ = float(np.mean(yt[finite])) if finite.any() else 0.0
        self.global_median_ = float(np.median(yt[finite])) if finite.any() else 0.0
        self.has_target_ = True
        self.mappings_ = {}
        for col in self.active_cols_:
            keys = _normalize_te_keys(frame[col])
            self.mappings_[col] = _smoothed_category_stats(
                keys, yt, self.smoothing, self.global_mean_, self.global_median_
            )
        return self

    def fit_transform(self, X: pd.DataFrame, y: Any = None) -> pd.DataFrame:
        self.fit(X, y)
        frame = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        if not self.enabled or not self.has_target_ or not self.active_cols_:
            return self.transform(frame)

        yt = np.asarray(y, dtype="float64")
        n_rows = len(frame)
        mean_out = {
            c: np.full(n_rows, self.global_mean_, dtype="float64") for c in self.active_cols_
        }
        med_out = {
            c: np.full(n_rows, self.global_median_, dtype="float64") for c in self.active_cols_
        }
        freq_out = {c: np.zeros(n_rows, dtype="float64") for c in self.active_cols_}
        key_cache = {c: _normalize_te_keys(frame[c]) for c in self.active_cols_}

        # Keep near-duplicate bookings together inside inner target-encoding folds.
        groups = near_duplicate_groups(frame)
        n_unique = int(len(np.unique(groups))) if n_rows else 0
        if n_rows >= 2 and self.n_splits >= 2:
            if n_unique >= 2:
                k_splits = min(self.n_splits, n_unique)
                splits = GroupKFold(n_splits=k_splits).split(frame, yt, groups)
            else:
                k_splits = min(self.n_splits, n_rows)
                splits = KFold(
                    n_splits=k_splits, shuffle=True, random_state=self.random_state
                ).split(frame, yt)

            for tr_idx, va_idx in splits:
                tr_y = yt[tr_idx]
                tr_finite = np.isfinite(tr_y)
                g_mean = float(np.mean(tr_y[tr_finite])) if tr_finite.any() else self.global_mean_
                g_med = (
                    float(np.median(tr_y[tr_finite])) if tr_finite.any() else self.global_median_
                )
                for col in self.active_cols_:
                    m_map, md_map, f_map = _smoothed_category_stats(
                        key_cache[col][tr_idx], tr_y, self.smoothing, g_mean, g_med
                    )
                    va_keys = pd.Series(key_cache[col][va_idx], dtype=object)
                    mean_out[col][va_idx] = (
                        va_keys.map(m_map).fillna(g_mean).to_numpy(dtype="float64")
                    )
                    med_out[col][va_idx] = (
                        va_keys.map(md_map).fillna(g_med).to_numpy(dtype="float64")
                    )
                    freq_out[col][va_idx] = (
                        va_keys.map(f_map).fillna(0.0).to_numpy(dtype="float64")
                    )

        for col in self.active_cols_:
            frame[f"{col}__te_mean"] = pd.Series(mean_out[col], index=frame.index, dtype="float64")
            frame[f"{col}__te_median"] = pd.Series(med_out[col], index=frame.index, dtype="float64")
            frame[f"{col}__te_freq"] = pd.Series(freq_out[col], index=frame.index, dtype="float64")
        return frame

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, ["mappings_", "active_cols_", "global_mean_", "global_median_"])
        frame = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        if not self.enabled:
            return frame
        for col in self.active_cols_:
            if col not in frame.columns:
                frame[f"{col}__te_mean"] = np.full(len(frame), self.global_mean_, dtype="float64")
                frame[f"{col}__te_median"] = np.full(
                    len(frame), self.global_median_, dtype="float64"
                )
                frame[f"{col}__te_freq"] = np.zeros(len(frame), dtype="float64")
                continue
            keys = pd.Series(_normalize_te_keys(frame[col]), index=frame.index, dtype=object)
            m_map, md_map, f_map = self.mappings_.get(col, ({}, {}, {}))
            frame[f"{col}__te_mean"] = keys.map(m_map).fillna(self.global_mean_).astype("float64")
            frame[f"{col}__te_median"] = (
                keys.map(md_map).fillna(self.global_median_).astype("float64")
            )
            frame[f"{col}__te_freq"] = keys.map(f_map).fillna(0.0).astype("float64")
        return frame

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        if input_features is not None:
            cols = [c for c in input_features]
        elif hasattr(self, "feature_names_in_"):
            cols = list(self.feature_names_in_)
        else:
            cols = []
        active = getattr(self, "active_cols_", list(self.cols) if self.enabled else [])
        te_cols = list(target_encoded_feature_names(active)) if self.enabled else []
        return np.asarray(cols + [c for c in te_cols if c not in cols], dtype=object)


# ---------------------------------------------------------------------------
# Causal On-the-Books (OTB) booking pace & demand transformer
# ---------------------------------------------------------------------------

OTB_FEATURE_COLUMNS: tuple[str, ...] = (
    "otb_arrival_date_count",
    "otb_arrival_date_room_count",
    "otb_arrival_week_count",
    "otb_arrival_week_room_share",
    "otb_pickup_7d",
    "otb_pickup_14d",
    "otb_pickup_30d",
    "otb_market_segment_date_count",
    "otb_same_arrival_median_leadtime",
    "otb_yoy_pace_ratio",
)


def _per_row_booking_arrays(frame: pd.DataFrame) -> dict[str, Any] | None:
    """Extract non-target booking-calendar arrays row-by-row for causal OTB queries.

    Reads ONLY non-target booking creation & stay attributes:
    ``ArrivalDateYear/Month/DayOfMonth``, ``LeadTime``, ``ReservedRoomType``,
    and ``MarketSegment``. Never accesses ``ADR``, ``IsCanceled``, or any
    post-booking field.
    """
    required_arr = {"ArrivalDateYear", "ArrivalDateMonth", "ArrivalDateDayOfMonth"}
    if not required_arr.issubset(frame.columns) or "LeadTime" not in frame.columns:
        return None
    if len(frame) == 0:
        return {
            "valid": np.zeros(0, dtype=bool),
            "b_days": np.zeros(0, dtype="int32"),
            "a_days": np.zeros(0, dtype="int32"),
            "a_year": np.zeros(0, dtype="int32"),
            "a_week": np.zeros(0, dtype="int16"),
            "room": np.zeros(0, dtype=object),
            "segment": np.zeros(0, dtype=object),
            "lead_time": np.zeros(0, dtype="float64"),
        }

    month = frame["ArrivalDateMonth"]
    if pd.api.types.is_numeric_dtype(month):
        month_num = pd.to_numeric(month, errors="coerce")
    else:
        month_num = month.astype("string").str.strip().str.title().map(_MONTH_NUMBERS)
    parts = pd.DataFrame(
        {
            "year": pd.to_numeric(frame["ArrivalDateYear"], errors="coerce"),
            "month": pd.to_numeric(month_num, errors="coerce"),
            "day": pd.to_numeric(frame["ArrivalDateDayOfMonth"], errors="coerce"),
        },
        index=frame.index,
    )
    arrival = pd.to_datetime(parts, errors="coerce")
    lt = pd.to_numeric(frame["LeadTime"], errors="coerce")
    valid = (arrival.notna() & lt.notna() & np.isfinite(lt)).to_numpy(dtype=bool)
    if not valid.any():
        return None

    arr_filled = arrival.fillna(pd.Timestamp("1970-01-01"))
    lt_filled = lt.fillna(0.0).to_numpy(dtype="float64")
    book_filled = arr_filled - pd.to_timedelta(lt_filled, unit="D")
    a_days = arr_filled.to_numpy(dtype="datetime64[D]").astype("int64").astype("int32")
    b_days = book_filled.to_numpy(dtype="datetime64[D]").astype("int64").astype("int32")
    iso = arr_filled.dt.isocalendar()
    a_year = iso["year"].to_numpy(dtype="int32")
    a_week = iso["week"].to_numpy(dtype="int16")
    room = (
        _normalize_te_keys(frame["ReservedRoomType"])
        if "ReservedRoomType" in frame.columns
        else np.full(len(frame), "__MISSING__", dtype=object)
    )
    segment = (
        _normalize_te_keys(frame["MarketSegment"])
        if "MarketSegment" in frame.columns
        else np.full(len(frame), "__MISSING__", dtype=object)
    )
    return {
        "valid": valid,
        "b_days": b_days,
        "a_days": a_days,
        "a_year": a_year,
        "a_week": a_week,
        "room": room,
        "segment": segment,
        "lead_time": (a_days - b_days).astype("float64"),
    }


class CausalBookingLedger:
    """Read-only, non-target PMS booking ledger for causal OTB pace queries.

    Stores ONLY ``booking_date``, ``arrival_date``, ISO ``(year, week)``,
    ``ReservedRoomType``, ``MarketSegment``, and ``LeadTime``. Target and
    post-booking columns (``ADR``, ``IsCanceled``, ``DepositType``, etc.) are
    never stored.
    """

    def __init__(self, arrays: dict[str, Any]) -> None:
        v = np.asarray(arrays["valid"], dtype=bool)
        self.b_days = np.asarray(arrays["b_days"][v], dtype="int32")
        self.a_days = np.asarray(arrays["a_days"][v], dtype="int32")
        self.a_year = np.asarray(arrays["a_year"][v], dtype="int32")
        self.a_week = np.asarray(arrays["a_week"][v], dtype="int16")
        self.room = np.asarray(arrays["room"][v], dtype=object)
        self.segment = np.asarray(arrays["segment"][v], dtype=object)
        self.lead_time = np.asarray(arrays["lead_time"][v], dtype="float64")

    def __len__(self) -> int:
        return int(len(self.b_days))

    def slice_up_to(self, max_b_day: int) -> CausalBookingLedger:
        mask = self.b_days <= int(max_b_day)
        return CausalBookingLedger(
            {
                "valid": np.ones(int(mask.sum()), dtype=bool),
                "b_days": self.b_days[mask],
                "a_days": self.a_days[mask],
                "a_year": self.a_year[mask],
                "a_week": self.a_week[mask],
                "room": self.room[mask],
                "segment": self.segment[mask],
                "lead_time": self.lead_time[mask],
            }
        )

    def concat(self, other: CausalBookingLedger) -> CausalBookingLedger:
        if len(other) == 0:
            return self
        if len(self) == 0:
            return other
        n_total = len(self) + len(other)
        return CausalBookingLedger(
            {
                "valid": np.ones(n_total, dtype=bool),
                "b_days": np.concatenate([self.b_days, other.b_days]),
                "a_days": np.concatenate([self.a_days, other.a_days]),
                "a_year": np.concatenate([self.a_year, other.a_year]),
                "a_week": np.concatenate([self.a_week, other.a_week]),
                "room": np.concatenate([self.room, other.room]),
                "segment": np.concatenate([self.segment, other.segment]),
                "lead_time": np.concatenate([self.lead_time, other.lead_time]),
            }
        )

    def __deepcopy__(self, memo: Any) -> CausalBookingLedger:
        return self


def build_causal_booking_ledger(frame: pd.DataFrame) -> CausalBookingLedger | None:
    """Construct a non-target :class:`CausalBookingLedger` from *frame*."""
    arrays = _per_row_booking_arrays(frame)
    if arrays is None:
        return None
    return CausalBookingLedger(arrays)


def _group_sorted_b_days(
    keys: np.ndarray,
    b_days: np.ndarray,
    extra: np.ndarray | None = None,
) -> tuple[dict[Any, np.ndarray], dict[Any, np.ndarray] | None]:
    """Group ``b_days`` (and optional ``extra`` array) sorted ascending by ``b_days``."""
    n = len(b_days)
    if n == 0:
        return {}, ({} if extra is not None else None)
    order = np.lexsort((b_days, keys))
    sk = keys[order]
    sb = b_days[order]
    se = extra[order] if extra is not None else None
    breaks = np.flatnonzero(sk[1:] != sk[:-1]) + 1
    starts = np.concatenate([[0], breaks])
    ends = np.concatenate([breaks, [n]])
    b_map: dict[Any, np.ndarray] = {}
    e_map: dict[Any, np.ndarray] | None = {} if extra is not None else None
    for s, e in zip(starts.tolist(), ends.tolist(), strict=True):
        k = sk[s].item() if hasattr(sk[s], "item") else sk[s]
        b_map[k] = sb[s:e]
        if e_map is not None and se is not None:
            e_map[k] = se[s:e]
    return b_map, e_map


def _group_query_indices(keys: np.ndarray, valid_mask: np.ndarray) -> dict[Any, np.ndarray]:
    """Group positional indices of valid query rows by integer key."""
    idx = np.flatnonzero(valid_mask)
    if len(idx) == 0:
        return {}
    k_sub = keys[idx]
    order = np.argsort(k_sub, kind="mergesort")
    sk = k_sub[order]
    si = idx[order]
    breaks = np.flatnonzero(sk[1:] != sk[:-1]) + 1
    starts = np.concatenate([[0], breaks])
    ends = np.concatenate([breaks, [len(sk)]])
    out: dict[Any, np.ndarray] = {}
    for s, e in zip(starts.tolist(), ends.tolist(), strict=True):
        k = sk[s].item() if hasattr(sk[s], "item") else sk[s]
        out[k] = si[s:e]
    return out


class CausalBookingPaceTransformer(BaseEstimator, TransformerMixin):
    """Compute strictly causal on-the-books (OTB) booking pace & demand features.

    Every OTB count, pickup velocity, lead-time median, and YoY pace ratio for a
    booking created on day ``b`` reads **only** gross bookings with
    ``booking_date_other < b`` (strictly earlier days; never ``<= b``) and
    never reads ``ADR``, ``IsCanceled``, or any post-booking column.

    Parameters
    ----------
    booking_ledger : CausalBookingLedger | pd.DataFrame | None
        Optional pre-cutoff non-target PMS ledger supplying gross bookings
        (including settled and in-flight pre-cutoff bookings, never holdout rows).
        Inside ``fit(X_fold)``, it is strictly truncated to
        ``booking_date <= max(X_fold.booking_date)`` so fold training and
        canary checks never observe rows at or after any fold cutoff.
    enabled : bool
        When False, passes *X* through unchanged without adding OTB columns.
    """

    def __init__(
        self,
        booking_ledger: CausalBookingLedger | pd.DataFrame | None = None,
        *,
        enabled: bool = True,
    ) -> None:
        self.booking_ledger = booking_ledger
        self.enabled = enabled

    def fit(self, X: pd.DataFrame, y: Any = None) -> CausalBookingPaceTransformer:
        del y
        frame = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        self.feature_names_in_ = np.asarray(frame.columns, dtype=object)
        self.n_features_in_ = frame.shape[1]

        if not self.enabled:
            self.has_dates_ = False
            self.max_ledger_booking_date_ = -1
            self.ledger_: CausalBookingLedger | None = None
            return self

        arrays = _per_row_booking_arrays(frame)
        if arrays is None:
            self.has_dates_ = False
            self.max_ledger_booking_date_ = -1
            self.ledger_ = None
            return self

        fit_ledger = CausalBookingLedger(arrays)
        self.has_dates_ = len(fit_ledger) > 0
        if not self.has_dates_:
            self.max_ledger_booking_date_ = -1
            self.ledger_ = None
            return self

        max_fit_b = int(fit_ledger.b_days.max())
        self.max_ledger_booking_date_ = max_fit_b
        if self.booking_ledger is not None:
            if isinstance(self.booking_ledger, CausalBookingLedger):
                ext_ledger = self.booking_ledger
            elif isinstance(self.booking_ledger, pd.DataFrame):
                ext_ledger = build_causal_booking_ledger(self.booking_ledger)
            else:
                ext_ledger = None
            if ext_ledger is not None:
                self.ledger_ = ext_ledger.slice_up_to(max_fit_b)
            else:
                self.ledger_ = fit_ledger
        else:
            self.ledger_ = fit_ledger
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, ["has_dates_", "max_ledger_booking_date_"])
        frame = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        if not self.enabled:
            return frame

        n_rows = len(frame)
        out: dict[str, np.ndarray] = {
            col: np.zeros(n_rows, dtype="float64") for col in OTB_FEATURE_COLUMNS
        }
        out["otb_same_arrival_median_leadtime"] = np.full(n_rows, np.nan, dtype="float64")
        out["otb_yoy_pace_ratio"] = np.full(n_rows, np.nan, dtype="float64")

        arrays = _per_row_booking_arrays(frame) if (self.has_dates_ and n_rows > 0) else None
        if arrays is None or self.ledger_ is None:
            for col in OTB_FEATURE_COLUMNS:
                frame[col] = pd.Series(out[col], index=frame.index, dtype="float64")
            return frame

        q_valid = arrays["valid"]
        q_b = arrays["b_days"]
        q_a = arrays["a_days"]
        q_yr = arrays["a_year"]
        q_wk = arrays["a_week"]
        q_room = arrays["room"]
        q_seg = arrays["segment"]
        q_lt = arrays["lead_time"]

        # Append only query bookings strictly after the fitted ledger cutoff
        # (causal real-time PMS state for validation/holdout batches) without
        # double-counting any training rows.
        extra_mask = q_valid & (q_b > int(self.max_ledger_booking_date_))
        if extra_mask.any():
            extra_ledger = CausalBookingLedger(
                {
                    "valid": extra_mask,
                    "b_days": q_b,
                    "a_days": q_a,
                    "a_year": q_yr,
                    "a_week": q_wk,
                    "room": q_room,
                    "segment": q_seg,
                    "lead_time": q_lt,
                }
            )
            ledger = self.ledger_.concat(extra_ledger)
        else:
            ledger = self.ledger_

        # Factorize rooms and segments jointly across ledger and query so every key
        # packs cleanly into an int64 array for vectorized lexsort + searchsorted.
        all_rooms = pd.Series(np.concatenate([ledger.room, q_room]), dtype=object)
        room_codes, _ = pd.factorize(all_rooms, sort=False)
        n_l = len(ledger)
        l_room_c = room_codes[:n_l].astype("int64")
        q_room_c = room_codes[n_l:].astype("int64")

        all_segs = pd.Series(np.concatenate([ledger.segment, q_seg]), dtype=object)
        seg_codes, _ = pd.factorize(all_segs, sort=False)
        l_seg_c = seg_codes[:n_l].astype("int64")
        q_seg_c = seg_codes[n_l:].astype("int64")

        # 1. Arrival date counts, pickups (7d/14d/30d), and exact median lead time
        l_a_key = ledger.a_days.astype("int64")
        q_a_key = q_a.astype("int64")
        a_b_map, _ = _group_sorted_b_days(l_a_key, ledger.b_days)
        for a_val, idx in _group_query_indices(q_a_key, q_valid).items():
            b_arr = a_b_map.get(a_val)
            if b_arr is None or len(b_arr) == 0:
                continue
            qb = q_b[idx]
            cnt = np.searchsorted(b_arr, qb, side="left")
            out["otb_arrival_date_count"][idx] = cnt.astype("float64")
            out["otb_pickup_7d"][idx] = (
                cnt - np.searchsorted(b_arr, qb - 7, side="left")
            ).astype("float64")
            out["otb_pickup_14d"][idx] = (
                cnt - np.searchsorted(b_arr, qb - 14, side="left")
            ).astype("float64")
            out["otb_pickup_30d"][idx] = (
                cnt - np.searchsorted(b_arr, qb - 30, side="left")
            ).astype("float64")

            has_prior = cnt > 0
            if has_prior.any():
                c_pos = cnt[has_prior]
                mid = c_pos // 2
                odd = (c_pos % 2) == 1
                med_b = np.where(
                    odd,
                    b_arr[mid],
                    0.5 * (b_arr[np.maximum(mid - 1, 0)] + b_arr[mid]),
                )
                out["otb_same_arrival_median_leadtime"][idx[has_prior]] = float(a_val) - med_b

        # 2. (arrival_date, ReservedRoomType) counts & share
        l_ar_key = (ledger.a_days.astype("int64") << 20) + l_room_c
        q_ar_key = (q_a.astype("int64") << 20) + q_room_c
        ar_b_map, _ = _group_sorted_b_days(l_ar_key, ledger.b_days)
        for ar_val, idx in _group_query_indices(q_ar_key, q_valid).items():
            b_arr = ar_b_map.get(ar_val)
            if b_arr is None or len(b_arr) == 0:
                continue
            cnt = np.searchsorted(b_arr, q_b[idx], side="left")
            out["otb_arrival_date_room_count"][idx] = cnt.astype("float64")
        out["otb_arrival_week_room_share"] = out["otb_arrival_date_room_count"] / (
            out["otb_arrival_date_count"] + 1.0
        )

        # 3. (arrival_date, MarketSegment) counts
        l_as_key = (ledger.a_days.astype("int64") << 20) + l_seg_c
        q_as_key = (q_a.astype("int64") << 20) + q_seg_c
        as_b_map, _ = _group_sorted_b_days(l_as_key, ledger.b_days)
        for as_val, idx in _group_query_indices(q_as_key, q_valid).items():
            b_arr = as_b_map.get(as_val)
            if b_arr is None or len(b_arr) == 0:
                continue
            cnt = np.searchsorted(b_arr, q_b[idx], side="left")
            out["otb_market_segment_date_count"][idx] = cnt.astype("float64")

        # 4. (iso_year, iso_week) counts & YoY pace ratio at matching LeadTime horizon
        l_wk_key = (ledger.a_year.astype("int64") << 8) + ledger.a_week.astype("int64")
        q_wk_key = (q_yr.astype("int64") << 8) + q_wk.astype("int64")
        q_prev_wk_key = ((q_yr - 1).astype("int64") << 8) + q_wk.astype("int64")
        wk_b_map, wk_lt_map = _group_sorted_b_days(l_wk_key, ledger.b_days, extra=ledger.lead_time)
        for wk_val, idx in _group_query_indices(q_wk_key, q_valid).items():
            b_arr = wk_b_map.get(wk_val)
            if b_arr is None or len(b_arr) == 0:
                continue
            cnt = np.searchsorted(b_arr, q_b[idx], side="left")
            out["otb_arrival_week_count"][idx] = cnt.astype("float64")

        for prev_wk_val, idx in _group_query_indices(q_prev_wk_key, q_valid).items():
            b_arr = wk_b_map.get(prev_wk_val)
            if b_arr is None or len(b_arr) == 0 or wk_lt_map is None:
                continue
            lt_arr = wk_lt_map[prev_wk_val]
            qb = q_b[idx]
            qlt = q_lt[idx]
            b_cuts = np.searchsorted(b_arr, qb, side="left")
            has_hist = b_cuts > 0
            if not has_hist.any():
                continue
            n_hist_all = len(b_arr)
            # Fast path when all prior-year bookings for this ISO week occurred before qb.
            full_mask = b_cuts == n_hist_all
            yoy_last_year = np.full(len(idx), np.nan, dtype="float64")
            if full_mask.any():
                lt_sorted = np.sort(lt_arr)
                lt_gt = n_hist_all - np.searchsorted(lt_sorted, qlt[full_mask], side="right")
                yoy_last_year[full_mask] = lt_gt.astype("float64")
            partial_positions = np.flatnonzero(has_hist & (~full_mask))
            for pos in partial_positions.tolist():
                c_end = int(b_cuts[pos])
                yoy_last_year[pos] = float(np.sum(lt_arr[:c_end] > qlt[pos]))
            valid_yoy = np.isfinite(yoy_last_year)
            if valid_yoy.any():
                q_sel = idx[valid_yoy]
                out["otb_yoy_pace_ratio"][q_sel] = (
                    out["otb_arrival_week_count"][q_sel] + 1.0
                ) / (yoy_last_year[valid_yoy] + 1.0)

        for col in OTB_FEATURE_COLUMNS:
            frame[col] = pd.Series(out[col], index=frame.index, dtype="float64")
        return frame

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        if input_features is not None:
            cols = [c for c in input_features]
        elif hasattr(self, "feature_names_in_"):
            cols = list(self.feature_names_in_)
        else:
            cols = []
        if not self.enabled:
            return np.asarray(cols, dtype=object)
        return np.asarray(cols + [c for c in OTB_FEATURE_COLUMNS if c not in cols], dtype=object)


# ---------------------------------------------------------------------------
# Settled-checkout prior-year rate anchors & recency weighting
# ---------------------------------------------------------------------------

SETTLED_PRIOR_FEATURE_COLUMNS: tuple[str, ...] = (
    "season_prior_month_mean",
    "season_prior_month_room_mean",
    "season_prior_month_room_seg_mean",
    "season_prior_week_room_meal_mean",
    "season_prior_month_room_median",
    "season_prior_month_room_iqr",
    "season_prior_month_room_std",
)


def _season_key_arrays(
    frame: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract normalized (month, iso_week, room, segment, meal) key arrays."""
    n = len(frame)
    arrival = arrival_dates_from_features(frame)
    if arrival is not None and arrival.notna().all():
        months = arrival.dt.month.astype(str).to_numpy(dtype=object)
        weeks = arrival.dt.isocalendar().week.astype(int).astype(str).to_numpy(dtype=object)
    else:
        if "ArrivalDateMonth" in frame.columns:
            m_ser = frame["ArrivalDateMonth"]
            if pd.api.types.is_numeric_dtype(m_ser):
                months = (
                    pd.to_numeric(m_ser, errors="coerce")
                    .fillna(-1)
                    .astype(int)
                    .astype(str)
                    .to_numpy(dtype=object)
                )
            else:
                m_num = m_ser.astype("string").str.strip().str.title().map(_MONTH_NUMBERS)
                months = m_num.fillna(-1).astype(int).astype(str).to_numpy(dtype=object)
        else:
            months = np.full(n, "__MISSING__", dtype=object)
        if "ArrivalDateWeekNumber" in frame.columns:
            weeks = (
                pd.to_numeric(frame["ArrivalDateWeekNumber"], errors="coerce")
                .fillna(-1)
                .astype(int)
                .astype(str)
                .to_numpy(dtype=object)
            )
        else:
            weeks = np.full(n, "__MISSING__", dtype=object)

    rooms = (
        _normalize_te_keys(frame["ReservedRoomType"])
        if "ReservedRoomType" in frame.columns
        else np.full(n, "__MISSING__", dtype=object)
    )
    segs = (
        _normalize_te_keys(frame["MarketSegment"])
        if "MarketSegment" in frame.columns
        else np.full(n, "__MISSING__", dtype=object)
    )
    meals = (
        _normalize_te_keys(frame["Meal"])
        if "Meal" in frame.columns
        else np.full(n, "__MISSING__", dtype=object)
    )
    return months, weeks, rooms, segs, meals


def _fit_settled_prior_tables(
    months: np.ndarray,
    weeks: np.ndarray,
    rooms: np.ndarray,
    segs: np.ndarray,
    meals: np.ndarray,
    y: np.ndarray,
    *,
    m1: float = 20.0,
    m2: float = 25.0,
    m3: float = 30.0,
    m4: float = 30.0,
) -> dict[str, Any]:
    """Fit hierarchical Empirical Bayes settled ADR lookup tables on one fold."""
    finite = np.isfinite(y)
    if not finite.any():
        return {
            "global_mean": 0.0,
            "global_median": 0.0,
            "global_iqr": 0.0,
            "global_std": 0.0,
            "l1_mean": {},
            "l2_mean": {},
            "l2_median": {},
            "l2_iqr": {},
            "l2_std": {},
            "l3_mean": {},
            "l4_mean": {},
        }
    yv = y[finite]
    g_mean = float(np.mean(yv))
    g_median = float(np.median(yv))
    g_iqr = float(np.percentile(yv, 75) - np.percentile(yv, 25))
    g_std = float(np.std(yv))

    df = pd.DataFrame(
        {
            "m": months[finite],
            "w": weeks[finite],
            "r": rooms[finite],
            "s": segs[finite],
            "b": meals[finite],
            "y": yv,
        }
    )

    # Level 1: (arrival_month) -> global_mean
    g1 = df.groupby("m", sort=False)["y"].agg(["count", "mean"])
    c1 = g1["count"].to_numpy(dtype="float64")
    v1 = (c1 * g1["mean"].to_numpy(dtype="float64") + m1 * g_mean) / np.maximum(c1 + m1, 1e-12)
    l1_mean = dict(zip(g1.index.tolist(), v1.tolist(), strict=True))

    # Level 2: (arrival_month, ReservedRoomType) -> Level 1 + median/IQR/std
    g2 = df.groupby(["m", "r"], sort=False)["y"].agg(
        count="count",
        mean="mean",
        median="median",
        q25=lambda s: float(np.percentile(s, 25)),
        q75=lambda s: float(np.percentile(s, 75)),
        std=lambda s: float(np.std(s)) if len(s) >= 2 else g_std,
    )
    l2_mean: dict[tuple[Any, Any], float] = {}
    l2_median: dict[tuple[Any, Any], float] = {}
    l2_iqr: dict[tuple[Any, Any], float] = {}
    l2_std: dict[tuple[Any, Any], float] = {}
    for key, row in g2.iterrows():
        cnt = float(row["count"])
        parent_m = l1_mean.get(key[0], g_mean)
        l2_mean[key] = (cnt * float(row["mean"]) + m2 * parent_m) / max(cnt + m2, 1e-12)
        l2_median[key] = (cnt * float(row["median"]) + m2 * g_median) / max(cnt + m2, 1e-12)
        iqr_raw = float(row["q75"] - row["q25"]) if cnt >= 2 else g_iqr
        l2_iqr[key] = (cnt * iqr_raw + m2 * g_iqr) / max(cnt + m2, 1e-12)
        std_raw = float(row["std"]) if cnt >= 2 else g_std
        l2_std[key] = (cnt * std_raw + m2 * g_std) / max(cnt + m2, 1e-12)

    # Level 3: (arrival_month, ReservedRoomType, MarketSegment) -> Level 2
    g3 = df.groupby(["m", "r", "s"], sort=False)["y"].agg(["count", "mean"])
    l3_mean: dict[tuple[Any, Any, Any], float] = {}
    for key, row in g3.iterrows():
        cnt = float(row["count"])
        parent = l2_mean.get((key[0], key[1]), l1_mean.get(key[0], g_mean))
        l3_mean[key] = (cnt * float(row["mean"]) + m3 * parent) / max(cnt + m3, 1e-12)

    # Level 4: (arrival_iso_week, ReservedRoomType, Meal) -> Level 2 (by majority month)
    g4 = df.groupby(["w", "r", "b"], sort=False).agg(
        count=("y", "count"),
        mean=("y", "mean"),
        m_mode=("m", "first"),
    )
    l4_mean: dict[tuple[Any, Any, Any], float] = {}
    for key, row in g4.iterrows():
        cnt = float(row["count"])
        m_ref = row["m_mode"]
        parent = l2_mean.get((m_ref, key[1]), l1_mean.get(m_ref, g_mean))
        l4_mean[key] = (cnt * float(row["mean"]) + m4 * parent) / max(cnt + m4, 1e-12)

    return {
        "global_mean": g_mean,
        "global_median": g_median,
        "global_iqr": g_iqr,
        "global_std": g_std,
        "l1_mean": l1_mean,
        "l2_mean": l2_mean,
        "l2_median": l2_median,
        "l2_iqr": l2_iqr,
        "l2_std": l2_std,
        "l3_mean": l3_mean,
        "l4_mean": l4_mean,
    }


def _apply_settled_prior_tables(
    tables: dict[str, Any],
    months: np.ndarray,
    weeks: np.ndarray,
    rooms: np.ndarray,
    segs: np.ndarray,
    meals: np.ndarray,
) -> dict[str, np.ndarray]:
    """Evaluate hierarchical settled-prior columns on query key arrays."""
    g_mean = tables["global_mean"]
    g_med = tables["global_median"]
    g_iqr = tables["global_iqr"]
    g_std = tables["global_std"]
    l1_m = tables["l1_mean"]
    l2_m = tables["l2_mean"]
    l2_md = tables["l2_median"]
    l2_iqr = tables["l2_iqr"]
    l2_std = tables["l2_std"]
    l3_m = tables["l3_mean"]
    l4_m = tables["l4_mean"]

    m_list = months.tolist()
    w_list = weeks.tolist()
    r_list = rooms.tolist()
    s_list = segs.tolist()
    b_list = meals.tolist()

    out_l1 = np.fromiter(
        (l1_m.get(m, g_mean) for m in m_list), dtype="float64", count=len(m_list)
    )
    mr_keys = list(zip(m_list, r_list, strict=True))
    out_l2 = np.fromiter(
        (l2_m.get(k, l1_m.get(k[0], g_mean)) for k in mr_keys),
        dtype="float64",
        count=len(mr_keys),
    )
    out_l2_med = np.fromiter(
        (l2_md.get(k, g_med) for k in mr_keys), dtype="float64", count=len(mr_keys)
    )
    out_l2_iqr = np.fromiter(
        (l2_iqr.get(k, g_iqr) for k in mr_keys), dtype="float64", count=len(mr_keys)
    )
    out_l2_std = np.fromiter(
        (l2_std.get(k, g_std) for k in mr_keys), dtype="float64", count=len(mr_keys)
    )
    mrs_keys = list(zip(m_list, r_list, s_list, strict=True))
    out_l3 = np.fromiter(
        (
            l3_m.get(k, l2_m.get((k[0], k[1]), l1_m.get(k[0], g_mean)))
            for k in mrs_keys
        ),
        dtype="float64",
        count=len(mrs_keys),
    )
    wrb_keys = list(zip(w_list, r_list, b_list, strict=True))
    out_l4 = np.fromiter(
        (
            l4_m.get(k, l2_m.get((m_val, k[1]), l1_m.get(m_val, g_mean)))
            for k, m_val in zip(wrb_keys, m_list, strict=True)
        ),
        dtype="float64",
        count=len(wrb_keys),
    )
    return {
        "season_prior_month_mean": out_l1,
        "season_prior_month_room_mean": out_l2,
        "season_prior_month_room_seg_mean": out_l3,
        "season_prior_week_room_meal_mean": out_l4,
        "season_prior_month_room_median": out_l2_med,
        "season_prior_month_room_iqr": out_l2_iqr,
        "season_prior_month_room_std": out_l2_std,
    }


class SettledSeasonPriorTransformer(BaseEstimator, TransformerMixin):
    """Hierarchical Empirical-Bayes settled-checkout seasonal rate priors.

    Fits strictly on post-embargo training rows ``(X_train, y_train)`` where
    ``checkout_date < fold_cutoff``. During ``fit_transform(X_train, y_train)``,
    prior features for each training row are computed out-of-fold across
    ``near_duplicate_groups`` so no booking or near-duplicate encodes its own
    target.
    """

    def __init__(
        self,
        smoothing_l1: float = 20.0,
        smoothing_l2: float = 25.0,
        smoothing_l3: float = 30.0,
        smoothing_l4: float = 30.0,
        n_splits: int = 5,
        random_state: int = 42,
        enabled: bool = True,
    ) -> None:
        self.smoothing_l1 = smoothing_l1
        self.smoothing_l2 = smoothing_l2
        self.smoothing_l3 = smoothing_l3
        self.smoothing_l4 = smoothing_l4
        self.n_splits = n_splits
        self.random_state = random_state
        self.enabled = enabled

    def fit(self, X: pd.DataFrame, y: Any = None) -> SettledSeasonPriorTransformer:
        frame = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        self.feature_names_in_ = np.asarray(frame.columns, dtype=object)
        self.n_features_in_ = frame.shape[1]

        if not self.enabled or y is None:
            self.has_target_ = False
            self.tables_: dict[str, Any] = _fit_settled_prior_tables(
                np.empty(0, dtype=object),
                np.empty(0, dtype=object),
                np.empty(0, dtype=object),
                np.empty(0, dtype=object),
                np.empty(0, dtype=object),
                np.empty(0, dtype="float64"),
            )
            return self

        yt = np.asarray(y, dtype="float64")
        months, weeks, rooms, segs, meals = _season_key_arrays(frame)
        self.tables_ = _fit_settled_prior_tables(
            months,
            weeks,
            rooms,
            segs,
            meals,
            yt,
            m1=float(self.smoothing_l1),
            m2=float(self.smoothing_l2),
            m3=float(self.smoothing_l3),
            m4=float(self.smoothing_l4),
        )
        self.has_target_ = True
        return self

    def fit_transform(self, X: pd.DataFrame, y: Any = None) -> pd.DataFrame:
        self.fit(X, y)
        frame = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        if not self.enabled or not self.has_target_:
            return self.transform(frame)

        yt = np.asarray(y, dtype="float64")
        n_rows = len(frame)
        months, weeks, rooms, segs, meals = _season_key_arrays(frame)
        out = {col: np.zeros(n_rows, dtype="float64") for col in SETTLED_PRIOR_FEATURE_COLUMNS}

        groups = near_duplicate_groups(frame)
        n_unique = int(len(np.unique(groups))) if n_rows else 0
        if n_rows >= 2 and self.n_splits >= 2:
            if n_unique >= 2:
                k_splits = min(self.n_splits, n_unique)
                splits = GroupKFold(n_splits=k_splits).split(frame, yt, groups)
            else:
                k_splits = min(self.n_splits, n_rows)
                splits = KFold(
                    n_splits=k_splits, shuffle=True, random_state=self.random_state
                ).split(frame, yt)

            for tr_idx, va_idx in splits:
                fold_tables = _fit_settled_prior_tables(
                    months[tr_idx],
                    weeks[tr_idx],
                    rooms[tr_idx],
                    segs[tr_idx],
                    meals[tr_idx],
                    yt[tr_idx],
                    m1=float(self.smoothing_l1),
                    m2=float(self.smoothing_l2),
                    m3=float(self.smoothing_l3),
                    m4=float(self.smoothing_l4),
                )
                fold_vals = _apply_settled_prior_tables(
                    fold_tables,
                    months[va_idx],
                    weeks[va_idx],
                    rooms[va_idx],
                    segs[va_idx],
                    meals[va_idx],
                )
                for col in SETTLED_PRIOR_FEATURE_COLUMNS:
                    out[col][va_idx] = fold_vals[col]

        for col in SETTLED_PRIOR_FEATURE_COLUMNS:
            frame[col] = pd.Series(out[col], index=frame.index, dtype="float64")
        return frame

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, ["tables_", "has_target_"])
        frame = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        if not self.enabled:
            return frame
        months, weeks, rooms, segs, meals = _season_key_arrays(frame)
        vals = _apply_settled_prior_tables(self.tables_, months, weeks, rooms, segs, meals)
        for col in SETTLED_PRIOR_FEATURE_COLUMNS:
            frame[col] = pd.Series(vals[col], index=frame.index, dtype="float64")
        return frame

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        if input_features is not None:
            cols = [c for c in input_features]
        elif hasattr(self, "feature_names_in_"):
            cols = list(self.feature_names_in_)
        else:
            cols = []
        if not self.enabled:
            return np.asarray(cols, dtype=object)
        return np.asarray(
            cols + [c for c in SETTLED_PRIOR_FEATURE_COLUMNS if c not in cols],
            dtype=object,
        )


def compute_recency_weights(
    frame: pd.DataFrame,
    half_life_days: float | None,
) -> np.ndarray | None:
    """Compute exponential recency sample weights strictly from training *frame*.

    Weights post-embargo training rows by ``0.5 ** ((cutoff_ref - checkout) / half_life)``
    where ``cutoff_ref`` is inferred strictly from ``frame.checkout_date.max() + 1d``,
    normalized to unit mean. Returns ``None`` when disabled or dates are absent.
    """
    if half_life_days is None or float(half_life_days) <= 0.0:
        return None
    if not isinstance(frame, pd.DataFrame) or len(frame) == 0:
        return None
    chk = checkout_dates_from_features(frame)
    if chk is None or not chk.notna().all():
        return None
    ref = pd.Timestamp(chk.max()) + pd.Timedelta(days=1)
    age_days = np.clip((ref - chk).dt.days.to_numpy(dtype="float64"), 0.0, None)
    weights = np.power(0.5, age_days / float(half_life_days))
    mean_w = float(np.mean(weights))
    if not np.isfinite(mean_w) or mean_w <= 0.0:
        return None
    return weights / mean_w


# ---------------------------------------------------------------------------
# CV splitters
# ---------------------------------------------------------------------------

def get_cv_splitter(
    task: Literal["classification", "regression", "clustering"],
    n_splits: int = 5,
    shuffle: bool = True,
    seed: int = 42,
    groups: np.ndarray | None = None,
    *,
    classification_stratify: bool = True,
    group_aware: bool = False,
) -> object:
    """Return the appropriate CV splitter for the given task.

    Uses leakage-aware splitting to prevent outcome leakage.

    Parameters
    ----------
    task : {"classification", "regression", "clustering"}
    n_splits : int
    shuffle : bool
    seed : int
    groups : np.ndarray or None
    classification_stratify : bool
    group_aware : bool

    Returns
    -------
    object
        A sklearn CV splitter instance.
    """
    grouped = task != "clustering" and (group_aware or groups is not None)
    if task == "classification" and classification_stratify:
        splitter = StratifiedGroupKFold if grouped else StratifiedKFold
    else:
        splitter = GroupKFold if grouped else KFold
    return splitter(n_splits=n_splits, shuffle=shuffle, random_state=seed if shuffle else None)
