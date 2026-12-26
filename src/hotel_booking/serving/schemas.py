"""Typed contracts shared by the CLI, the Streamlit UI and the CI runner.

Everything that describes *what a model expects* (``InputSchema`` /
``FeatureSpec``), *what a model is* (``ModelArtifact``) and *what a model
returned* (``PredictionResult``) lives here, so no front end keeps its own
feature list. ``H2_FEATURE_HINTS`` only supplies human-facing metadata
(descriptions, groups, sane bounds); the authoritative column list, dtypes,
defaults and category levels are read from the fitted pipeline by
``hotel_booking.serving.loader.extract_schema``.
"""

from __future__ import annotations

import calendar
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

TASKS: tuple[str, ...] = ("regression", "classification", "clustering")

PRIMARY_METRIC_BY_TASK: dict[str, str] = {
    "regression": "mae",
    "classification": "avg_precision",
    "clustering": "composite",
}
HIGHER_IS_BETTER_BY_TASK: dict[str, bool] = {
    "regression": False,
    "classification": True,
    "clustering": True,
}

MONTHS: tuple[str, ...] = tuple(calendar.month_name[1:])
NULL_TOKENS = frozenset({"", "null", "none", "na", "n/a", "nan", "<na>"})
INTERNAL_CATEGORY_SENTINELS = frozenset({"__MISSING__", "infrequent_sklearn", "nan", "<NA>"})

GROUP_ORDER: tuple[str, ...] = (
    "Stay & Timing",
    "Guest Party",
    "Booking Channel & Origin",
    "Rates & Requests",
    "Guest History",
    "Additional Features",
)


# ---------------------------------------------------------------------------
# Human-facing metadata for H2 columns (never the source of the column list)
# ---------------------------------------------------------------------------

H2_FEATURE_HINTS: dict[str, dict[str, Any]] = {
    "LeadTime": {"group": "Stay & Timing", "dtype": "int", "min": 0, "max": 737,
                 "desc": "Days between booking and arrival."},
    "ArrivalDateYear": {"group": "Stay & Timing", "dtype": "int", "min": 2015, "max": 2030,
                        "desc": "Arrival year."},
    "ArrivalDateMonth": {"group": "Stay & Timing", "dtype": "categorical",
                         "values": list(MONTHS), "desc": "Arrival month (full English name)."},
    "ArrivalDateWeekNumber": {"group": "Stay & Timing", "dtype": "int", "min": 1, "max": 53,
                              "desc": "ISO-style week number of arrival."},
    "ArrivalDateDayOfMonth": {"group": "Stay & Timing", "dtype": "int", "min": 1, "max": 31,
                              "desc": "Day of month of arrival."},
    "StaysInWeekendNights": {"group": "Stay & Timing", "dtype": "int", "min": 0, "max": 30,
                             "desc": "Saturday/Sunday nights booked."},
    "StaysInWeekNights": {"group": "Stay & Timing", "dtype": "int", "min": 0, "max": 60,
                          "desc": "Monday-Friday nights booked."},
    "Adults": {"group": "Guest Party", "dtype": "int", "min": 0, "max": 10,
               "desc": "Number of adults."},
    "Children": {"group": "Guest Party", "dtype": "int", "min": 0, "max": 10, "nullable": True,
                 "desc": "Number of children."},
    "Babies": {"group": "Guest Party", "dtype": "int", "min": 0, "max": 10,
               "desc": "Number of babies."},
    "Meal": {"group": "Rates & Requests", "dtype": "categorical",
             "values": ["BB", "FB", "HB", "SC", "Undefined"],
             "desc": "Board basis: BB bed & breakfast, HB half, FB full, SC none."},
    "Country": {"group": "Booking Channel & Origin", "dtype": "categorical", "nullable": True,
                "allow_unseen": True, "high_cardinality": True,
                "desc": "Guest country (ISO 3166-1 alpha-3, e.g. PRT, FRA, GBR)."},
    "MarketSegment": {"group": "Booking Channel & Origin", "dtype": "categorical",
                      "values": ["Aviation", "Complementary", "Corporate", "Direct", "Groups",
                                 "Offline TA/TO", "Online TA", "Undefined"],
                      "desc": "Market segment designation."},
    "DistributionChannel": {"group": "Booking Channel & Origin", "dtype": "categorical",
                            "values": ["Corporate", "Direct", "GDS", "TA/TO", "Undefined"],
                            "desc": "Booking distribution channel."},
    "IsRepeatedGuest": {"group": "Guest History", "dtype": "binary", "min": 0, "max": 1,
                        "desc": "1 if the guest has stayed before."},
    "PreviousCancellations": {"group": "Guest History", "dtype": "int", "min": 0, "max": 50,
                              "desc": "Prior bookings this guest cancelled."},
    "PreviousBookingsNotCanceled": {"group": "Guest History", "dtype": "int", "min": 0,
                                    "max": 100, "desc": "Prior bookings not cancelled."},
    "ReservedRoomType": {"group": "Rates & Requests", "dtype": "categorical",
                         "values": ["A", "B", "C", "D", "E", "F", "G", "P"],
                         "desc": "Reserved room type code."},
    "DepositType": {"group": "Rates & Requests", "dtype": "categorical",
                    "values": ["No Deposit", "Non Refund", "Refundable"],
                    "desc": "Deposit policy on the booking."},
    "Agent": {"group": "Booking Channel & Origin", "dtype": "categorical", "nullable": True,
              "allow_unseen": True, "high_cardinality": True,
              "desc": "Travel agency ID (blank = no agent)."},
    "Company": {"group": "Booking Channel & Origin", "dtype": "categorical", "nullable": True,
                "allow_unseen": True, "high_cardinality": True,
                "desc": "Company ID (95% missing; legacy pipelines only)."},
    "CustomerType": {"group": "Booking Channel & Origin", "dtype": "categorical",
                     "values": ["Contract", "Group", "Transient", "Transient-Party"],
                     "desc": "Contract / Group / Transient / Transient-Party."},
    "ADR": {"group": "Rates & Requests", "dtype": "float", "min": 0, "max": 5400,
            "desc": "Average daily rate in EUR (input for cancellation models)."},
    "RequiredCarParkingSpaces": {"group": "Rates & Requests", "dtype": "int", "min": 0,
                                 "max": 10, "desc": "Car parking spaces requested."},
    "TotalOfSpecialRequests": {"group": "Rates & Requests", "dtype": "int", "min": 0, "max": 10,
                               "desc": "Number of special requests."},
}

#: Booking-time predictor columns in H2 order (target/leakage columns excluded).
#: Used only when a pipeline exposes no ``feature_names_in_`` at all.
REFERENCE_FEATURES: tuple[str, ...] = (
    "LeadTime", "ArrivalDateYear", "ArrivalDateMonth", "ArrivalDateWeekNumber",
    "ArrivalDateDayOfMonth", "StaysInWeekendNights", "StaysInWeekNights", "Adults",
    "Children", "Babies", "Meal", "Country", "MarketSegment", "DistributionChannel",
    "IsRepeatedGuest", "PreviousCancellations", "PreviousBookingsNotCanceled",
    "ReservedRoomType", "DepositType", "Agent", "CustomerType", "ADR",
    "RequiredCarParkingSpaces", "TotalOfSpecialRequests",
)

#: Columns that may be present in a legacy pipeline but are not prompted for.
HIDDEN_OPTIONAL_FEATURES = frozenset({"Company"})

_BASE_PRESETS: dict[str, dict[str, Any]] = {
    "Summer Leisure (Online TA)": {
        "LeadTime": 45, "ArrivalDateYear": 2017, "ArrivalDateMonth": "July",
        "ArrivalDateWeekNumber": 28, "ArrivalDateDayOfMonth": 15, "StaysInWeekendNights": 1,
        "StaysInWeekNights": 3, "Adults": 2, "Children": 0, "Babies": 0, "Meal": "BB",
        "Country": "PRT", "MarketSegment": "Online TA", "DistributionChannel": "TA/TO",
        "IsRepeatedGuest": 0, "PreviousCancellations": 0, "PreviousBookingsNotCanceled": 0,
        "ReservedRoomType": "A", "DepositType": "No Deposit", "Agent": "9",
        "CustomerType": "Transient", "ADR": 118.0, "RequiredCarParkingSpaces": 0,
        "TotalOfSpecialRequests": 1,
    },
    "Last-Minute Corporate Direct": {
        "LeadTime": 2, "ArrivalDateYear": 2017, "ArrivalDateMonth": "March",
        "ArrivalDateWeekNumber": 11, "ArrivalDateDayOfMonth": 14, "StaysInWeekendNights": 0,
        "StaysInWeekNights": 2, "Adults": 1, "Children": 0, "Babies": 0, "Meal": "BB",
        "Country": "PRT", "MarketSegment": "Corporate", "DistributionChannel": "Corporate",
        "IsRepeatedGuest": 1, "PreviousCancellations": 0, "PreviousBookingsNotCanceled": 3,
        "ReservedRoomType": "A", "DepositType": "No Deposit", "Agent": None,
        "CustomerType": "Transient", "ADR": 82.0, "RequiredCarParkingSpaces": 1,
        "TotalOfSpecialRequests": 0,
    },
    "High-Risk Group (Non-Refund)": {
        "LeadTime": 210, "ArrivalDateYear": 2016, "ArrivalDateMonth": "October",
        "ArrivalDateWeekNumber": 42, "ArrivalDateDayOfMonth": 12, "StaysInWeekendNights": 0,
        "StaysInWeekNights": 2, "Adults": 2, "Children": 0, "Babies": 0, "Meal": "BB",
        "Country": "PRT", "MarketSegment": "Groups", "DistributionChannel": "TA/TO",
        "IsRepeatedGuest": 0, "PreviousCancellations": 1, "PreviousBookingsNotCanceled": 0,
        "ReservedRoomType": "A", "DepositType": "Non Refund", "Agent": "1",
        "CustomerType": "Transient", "ADR": 75.0, "RequiredCarParkingSpaces": 0,
        "TotalOfSpecialRequests": 0,
    },
}


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class ModelArtifact:
    """A discovered, not-yet-loaded model file plus the report metadata joined to it."""

    model_id: str
    task: str
    model_name: str
    stage: str
    path: Path
    source: str
    size_bytes: int = 0
    modified_at: str = ""
    rank: int | None = None
    primary_metric_name: str | None = None
    primary_metric_cv: float | None = None
    primary_metric_holdout: float | None = None
    decision_threshold: float | None = None
    run_id: str | None = None
    git_commit: str | None = None
    extra_metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def is_demo(self) -> bool:
        return bool(self.extra_metadata.get("is_demo"))

    def label(self) -> str:
        """Short human label, e.g. ``#1 StackingRegressor · ensemble``."""
        rank = f"#{self.rank} " if self.rank is not None else ""
        return f"{rank}{self.model_name} · {self.stage}"

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["path"] = str(self.path)
        return data


@dataclass
class FeatureSpec:
    """One raw input column a model expects."""

    name: str
    dtype: str  # int | float | binary | categorical
    category_group: str = "Additional Features"
    required: bool = True
    nullable: bool = False
    default: Any = None
    allowed_values: list[str] | None = None
    allow_unseen: bool = False
    min_value: float | None = None
    max_value: float | None = None
    description: str = ""
    high_cardinality: bool = False

    @property
    def is_numeric(self) -> bool:
        return self.dtype in {"int", "float", "binary"}

    def hint(self) -> str:
        """Compact constraint description for prompts and form help text."""
        if self.dtype == "categorical":
            if self.allowed_values:
                shown = ", ".join(self.allowed_values[:8])
                more = (
                    f", … (+{len(self.allowed_values) - 8})"
                    if len(self.allowed_values) > 8
                    else ""
                )
                extra = "; other codes accepted" if self.allow_unseen else ""
                return f"one of: {shown}{more}{extra}"
            return "text code"
        if self.dtype == "binary":
            return "0 or 1"
        low = "-∞" if self.min_value is None else _fmt_num(self.min_value)
        high = "∞" if self.max_value is None else _fmt_num(self.max_value)
        kind = "integer" if self.dtype == "int" else "number"
        return f"{kind} in [{low}, {high}]"


@dataclass
class InputSchema:
    """The raw input contract of one fitted model (or a merged set of models)."""

    task: str
    model_id: str
    features: list[FeatureSpec]
    raw_feature_names: list[str]
    hidden_optional_features: list[str] = field(default_factory=list)

    # -- lookups -----------------------------------------------------------
    def feature(self, name: str) -> FeatureSpec:
        for spec in self.features:
            if spec.name == name:
                return spec
        raise KeyError(f"Unknown feature {name!r}")

    @property
    def feature_names(self) -> list[str]:
        return [spec.name for spec in self.features]

    def default_payload(self) -> dict[str, Any]:
        return {spec.name: spec.default for spec in self.features}

    def grouped_features(self) -> dict[str, list[FeatureSpec]]:
        grouped: dict[str, list[FeatureSpec]] = {}
        for group in GROUP_ORDER:
            members = [s for s in self.features if s.category_group == group]
            if members:
                grouped[group] = members
        leftovers = [s for s in self.features if s.category_group not in GROUP_ORDER]
        if leftovers:
            grouped.setdefault("Additional Features", []).extend(leftovers)
        return grouped

    def sample_presets(self) -> dict[str, dict[str, Any]]:
        presets: dict[str, dict[str, Any]] = {}
        for name, base in _BASE_PRESETS.items():
            payload = self.default_payload()
            for key, value in base.items():
                if key in payload:
                    payload[key] = value
            presets[name] = payload
        return presets

    # -- validation ---------------------------------------------------------
    def validate_field(self, name: str, raw_value: Any) -> tuple[bool, Any, str | None]:
        """Parse and validate one value. Returns ``(ok, coerced_value, error)``."""
        try:
            spec = self.feature(name)
        except KeyError:
            if name in self.hidden_optional_features:
                return True, _normalise_category(raw_value), None
            return False, None, f"{name}: not an input of this model"
        return validate_value(spec, raw_value)

    def validate_payload(
        self,
        payload: Mapping[str, Any],
        *,
        fill_defaults_for_missing: bool = False,
    ) -> tuple[dict[str, Any], list[str]]:
        """Validate every feature; returns ``(coerced_payload, errors)``."""
        coerced: dict[str, Any] = {}
        errors: list[str] = []
        known = set(self.feature_names) | set(self.hidden_optional_features)
        unknown = sorted(k for k in payload if k not in known)
        for key in unknown:
            errors.append(f"{key}: not an input of this model")
        for spec in self.features:
            if spec.name not in payload:
                if fill_defaults_for_missing or spec.nullable:
                    coerced[spec.name] = spec.default if fill_defaults_for_missing else None
                    continue
                errors.append(f"{spec.name}: missing required field ({spec.hint()})")
                continue
            ok, value, error = validate_value(spec, payload[spec.name])
            if ok:
                coerced[spec.name] = value
            else:
                errors.append(error or f"{spec.name}: invalid value")
        for name in self.hidden_optional_features:
            if name in payload:
                coerced[name] = _normalise_category(payload[name])
        date_error = check_calendar_date(coerced)
        if date_error:
            errors.append(date_error)
        return coerced, errors


@dataclass
class PredictionResult:
    """One model's answer for one payload."""

    model_id: str
    model_name: str
    stage: str
    task: str
    prediction: float | int | None
    prediction_label: str
    probability: float | None = None
    probabilities: dict[str, float] | None = None
    decision_threshold: float | None = None
    uncertainty: dict[str, float] | None = None
    latency_ms: float = 0.0
    artifact_path: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Value validation helpers
# ---------------------------------------------------------------------------


def _fmt_num(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else f"{value:g}"


def is_null(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    return isinstance(value, str) and value.strip().lower() in NULL_TOKENS


def _normalise_category(value: Any) -> str | None:
    if is_null(value):
        return None
    if isinstance(value, bool):
        return str(int(value))
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value).strip()


def validate_value(spec: FeatureSpec, raw_value: Any) -> tuple[bool, Any, str | None]:
    """Validate *raw_value* against *spec* (used by both CLI prompts and the UI form)."""
    if is_null(raw_value):
        if spec.nullable or not spec.required:
            return True, None, None
        return False, None, f"{spec.name}: value is required ({spec.hint()})"

    if spec.dtype == "categorical":
        text = _normalise_category(raw_value)
        assert text is not None
        if spec.allowed_values:
            lookup = {v.lower(): v for v in spec.allowed_values}
            canonical = lookup.get(text.lower())
            if canonical is not None:
                return True, canonical, None
            if not spec.allow_unseen:
                return False, None, f"{spec.name}: {text!r} is not valid; {spec.hint()}"
        return True, text, None

    if spec.dtype == "binary":
        text = str(raw_value).strip().lower()
        mapping = {"1": 1, "0": 0, "true": 1, "false": 0, "yes": 1, "no": 0, "y": 1, "n": 0,
                   "1.0": 1, "0.0": 0}
        if isinstance(raw_value, (int, float)) and not isinstance(raw_value, bool):
            text = _fmt_num(float(raw_value))
        if isinstance(raw_value, bool):
            return True, int(raw_value), None
        if text in mapping:
            return True, mapping[text], None
        return False, None, f"{spec.name}: {raw_value!r} is not valid; expected 0 or 1"

    try:
        number = (
            float(str(raw_value).strip())
            if not isinstance(raw_value, (int, float))
            else float(raw_value)
        )
    except (TypeError, ValueError):
        return False, None, f"{spec.name}: {raw_value!r} is not a number; expected {spec.hint()}"
    if not math.isfinite(number):
        return False, None, f"{spec.name}: must be a finite number"
    if spec.dtype == "int":
        if not number.is_integer():
            return False, None, f"{spec.name}: {raw_value!r} must be a whole number"
        number = int(number)
    if spec.min_value is not None and number < spec.min_value:
        return False, None, f"{spec.name}: {_fmt_num(number)} is below the minimum ({spec.hint()})"
    if spec.max_value is not None and number > spec.max_value:
        return False, None, f"{spec.name}: {_fmt_num(number)} is above the maximum ({spec.hint()})"
    return True, number, None


def check_calendar_date(payload: Mapping[str, Any]) -> str | None:
    """Reject impossible arrival dates such as 30 February."""
    year = payload.get("ArrivalDateYear")
    month = payload.get("ArrivalDateMonth")
    day = payload.get("ArrivalDateDayOfMonth")
    if year is None or month is None or day is None:
        return None
    if isinstance(month, str):
        lookup = {m.lower(): i for i, m in enumerate(MONTHS, start=1)}
        month_number = lookup.get(month.strip().lower())
    else:
        month_number = int(month)
    if not month_number:
        return None
    try:
        last_day = calendar.monthrange(int(year), month_number)[1]
    except (ValueError, TypeError):
        return None
    if int(day) > last_day:
        return (
            f"ArrivalDateDayOfMonth: {MONTHS[month_number - 1]} {int(year)} has only "
            f"{last_day} days (got {int(day)})"
        )
    return None


def spec_from_hints(
    name: str,
    *,
    dtype: str | None = None,
    default: Any = None,
    allowed_values: list[str] | None = None,
) -> FeatureSpec:
    """Build a ``FeatureSpec`` from fitted-pipeline facts, decorated with H2 hints."""
    hints = H2_FEATURE_HINTS.get(name, {})
    resolved_dtype = hints.get("dtype") or dtype or "float"
    if dtype == "categorical":
        resolved_dtype = "categorical"
    elif dtype in {"int", "float"} and resolved_dtype == "categorical":
        # The pipeline treats this column numerically; trust the pipeline.
        resolved_dtype = dtype
    values = allowed_values or hints.get("values")
    if resolved_dtype != "categorical":
        values = None
    nullable = bool(hints.get("nullable", False))
    if default is None and not nullable:
        default = _fallback_default(name, resolved_dtype, values, hints)
    if resolved_dtype == "int" and isinstance(default, float) and math.isfinite(default):
        default = int(round(default))
    if resolved_dtype == "binary" and default is not None:
        default = int(round(float(default)))
    return FeatureSpec(
        name=name,
        dtype=resolved_dtype,
        category_group=hints.get("group", "Additional Features"),
        required=not nullable,
        nullable=nullable,
        default=default,
        allowed_values=sorted_values(name, values) if values else None,
        allow_unseen=bool(hints.get("allow_unseen", name not in H2_FEATURE_HINTS)),
        min_value=hints.get("min"),
        max_value=hints.get("max"),
        description=hints.get("desc", ""),
        high_cardinality=bool(hints.get("high_cardinality", bool(values and len(values) > 30))),
    )


def sorted_values(name: str, values: list[str]) -> list[str]:
    cleaned = [str(v) for v in values if str(v) not in INTERNAL_CATEGORY_SENTINELS]
    unique = list(dict.fromkeys(cleaned))
    if name == "ArrivalDateMonth":
        order = {m: i for i, m in enumerate(MONTHS)}
        return sorted(unique, key=lambda v: order.get(v, 99))
    if all(v.isdigit() for v in unique):
        return sorted(unique, key=int)
    return sorted(unique)


def _fallback_default(name: str, dtype: str, values: list[str] | None, hints: dict) -> Any:
    preset = _BASE_PRESETS["Summer Leisure (Online TA)"].get(name)
    if preset is not None:
        return preset
    if dtype == "categorical":
        return values[0] if values else None
    return hints.get("min", 0)


def build_reference_schema(task: str, model_id: str = "reference") -> InputSchema:
    """Schema built from H2 hints alone (demo mode / models without metadata)."""
    if task == "regression":
        # DepositType is excluded from all tasks as a post-booking / target-proxy field.
        excluded = {"ADR", "DepositType"}
    elif task == "classification":
        excluded = {"DepositType"}
    else:
        excluded = {"ADR", "DepositType"}
    names = [n for n in REFERENCE_FEATURES if n not in excluded]
    features = [spec_from_hints(n) for n in names]
    return InputSchema(task=task, model_id=model_id, features=features, raw_feature_names=names)
