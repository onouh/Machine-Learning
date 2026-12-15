"""Load fitted pipelines, read their input schema, and build inference frames.

The saved artifacts are complete scikit-learn ``Pipeline`` objects: feature
engineering, imputation, scaling and encoding were fitted at training time and
live inside the pickle. Serving therefore only has to (1) rebuild the raw
feature frame exactly like ``prepare_feature_frame`` in the runners did and
(2) call the pipeline. Nothing here re-implements a preprocessing step, which
is what keeps the CLI and the UI free of train/serve skew.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from hotel_booking.data.load import MISSING_TOKENS
from hotel_booking.serving.schemas import (
    HIDDEN_OPTIONAL_FEATURES,
    INTERNAL_CATEGORY_SENTINELS,
    REFERENCE_FEATURES,
    InputSchema,
    ModelArtifact,
    spec_from_hints,
)


class ModelLoadError(RuntimeError):
    """A model file exists but cannot be served; the message says why and what to do."""

    def __init__(self, message: str, hint: str = "") -> None:
        super().__init__(message if not hint else f"{message}\n  Hint: {hint}")
        self.reason = message
        self.hint = hint


@dataclass
class LoadedModel:
    artifact: ModelArtifact
    estimator: Any
    schema: InputSchema
    warnings: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Unpickling compatibility
# ---------------------------------------------------------------------------


def _install_sklearn_unpickle_shims() -> None:
    """Register private sklearn names that older pickles reference (1.6 -> 1.9)."""
    try:
        import sklearn.compose._column_transformer as column_transformer
    except Exception:  # pragma: no cover - sklearn always present
        return
    if not hasattr(column_transformer, "_RemainderColsList"):

        class _RemainderColsList(list):  # noqa: N801 - mirrors the sklearn private name
            pass

        column_transformer._RemainderColsList = _RemainderColsList


def _children(obj: Any) -> list[Any]:
    """Nested estimators of a pipeline / ensemble / wrapper."""
    found: list[Any] = []
    if hasattr(obj, "steps"):
        found.extend(step for _, step in obj.steps)
    for attr in ("estimators_", "estimators"):
        members = getattr(obj, attr, None)
        if isinstance(members, (list, tuple)):
            for member in members:
                est = member[1] if isinstance(member, tuple) and len(member) >= 2 else member
                if est is not None and not isinstance(est, str):
                    found.append(est)
            if found and attr == "estimators_":
                break
    named = getattr(obj, "named_estimators_", None)
    if named is not None and hasattr(named, "values"):
        found.extend(v for v in named.values() if v is not None and not isinstance(v, str))
    for attr in ("final_estimator_", "estimator", "model_", "model", "stage2_", "stage1_"):
        inner = getattr(obj, attr, None)
        if inner is not None and hasattr(inner, "fit") and not isinstance(inner, type):
            found.append(inner)
    if hasattr(obj, "transformers_"):
        found.extend(t for _, t, _ in obj.transformers_ if hasattr(t, "fit"))
    return found


def _walk(obj: Any, _seen: set[int] | None = None):
    seen = _seen if _seen is not None else set()
    if id(obj) in seen:
        return
    seen.add(id(obj))
    yield obj
    for child in _children(obj):
        yield from _walk(child, seen)


def _patch_unpickled_estimator(obj: Any) -> Any:
    """Give pickled transformers attributes added after they were trained."""
    from hotel_booking.preprocessing.leakage import FeatureEngineeringTransformer

    for node in _walk(obj):
        if isinstance(node, FeatureEngineeringTransformer) and not hasattr(
            node, "include_interactions"
        ):
            # Pipelines saved before interactions existed never produced them.
            node.include_interactions = False
    return obj


# ---------------------------------------------------------------------------
# Schema extraction
# ---------------------------------------------------------------------------


def _first_feature_names(estimator: Any) -> list[str] | None:
    names = getattr(estimator, "feature_names_in_", None)
    if names is not None and len(names):
        return [str(n) for n in names]
    if hasattr(estimator, "steps") and estimator.steps:
        first = estimator.steps[0][1]
        names = getattr(first, "feature_names_in_", None)
        if names is not None and len(names):
            return [str(n) for n in names]
    if not hasattr(estimator, "steps"):
        # Bare ensemble: every member was fitted on the same raw frame.
        for child in _children(estimator)[:1]:
            nested = _first_feature_names(child)
            if nested:
                return nested
    return None


def _column_facts(estimator: Any) -> tuple[dict[str, str], dict[str, Any], dict[str, list[str]]]:
    """Return ``(dtype_by_col, default_by_col, categories_by_col)`` from fitted transformers."""
    from sklearn.compose import ColumnTransformer

    from hotel_booking.preprocessing.leakage import NativeCategoricalCaster

    dtypes: dict[str, str] = {}
    defaults: dict[str, Any] = {}
    categories: dict[str, list[str]] = {}
    for node in _walk(estimator):
        if isinstance(node, NativeCategoricalCaster) and hasattr(node, "categories_"):
            for col, levels in node.categories_.items():
                dtypes.setdefault(col, "categorical")
                categories.setdefault(col, [str(v) for v in levels])
        if not isinstance(node, ColumnTransformer) or not hasattr(node, "transformers_"):
            continue
        for name, transformer, cols in node.transformers_:
            if isinstance(transformer, str) or not isinstance(cols, (list, tuple, np.ndarray)):
                continue
            cols = [str(c) for c in cols]
            steps = dict(getattr(transformer, "named_steps", {}) or {})
            imputer = steps.get("imputer")
            onehot = steps.get("onehot")
            stats = getattr(imputer, "statistics_", None) if imputer is not None else None
            string_stats = stats is not None and any(isinstance(v, str) for v in stats)
            is_cat = (
                name.startswith("cat")
                or onehot is not None
                or string_stats
                or isinstance(getattr(imputer, "fill_value", None), str)
            )
            for col in cols:
                dtypes.setdefault(col, "categorical" if is_cat else "float")
            if stats is not None and len(stats) == len(cols):
                for col, value in zip(cols, stats, strict=True):
                    if isinstance(value, str) and value in INTERNAL_CATEGORY_SENTINELS:
                        continue
                    if isinstance(value, float) and not math.isfinite(value):
                        continue
                    defaults.setdefault(col, value.item() if hasattr(value, "item") else value)
            levels = getattr(onehot, "categories_", None) if onehot is not None else None
            if levels is not None and len(levels) == len(cols):
                for col, values in zip(cols, levels, strict=True):
                    cleaned = [str(v) for v in values if not (isinstance(v, float) and np.isnan(v))]
                    categories.setdefault(col, cleaned)
    return dtypes, defaults, categories


def _has_feature_step(estimator: Any) -> bool:
    from hotel_booking.preprocessing.leakage import FeatureEngineeringTransformer

    return any(isinstance(node, FeatureEngineeringTransformer) for node in _walk(estimator))


def extract_schema(estimator: Any, artifact: ModelArtifact | None = None) -> InputSchema:
    """Read the raw input contract (columns, dtypes, defaults, levels) from a fitted model."""
    task = artifact.task if artifact else "regression"
    model_id = artifact.model_id if artifact else "model"
    raw_names = _first_feature_names(estimator)
    dtypes, defaults, categories = _column_facts(estimator)

    if not raw_names and artifact is not None:
        meta = artifact.path.with_name("model_metadata.joblib")
        if artifact.stage == "experiment" and meta.is_file():
            try:
                import joblib

                raw_names = [str(c) for c in joblib.load(meta).get("feature_cols", [])]
            except Exception:
                raw_names = None
    if not raw_names:
        from hotel_booking.preprocessing.leakage import (
            CATEGORICAL_INTERACTION_COLUMNS,
            ENGINEERED_FEATURE_COLUMNS,
            OTB_FEATURE_COLUMNS,
            SETTLED_PRIOR_FEATURE_COLUMNS,
            target_encoded_feature_names,
        )

        engineered = (
            set(ENGINEERED_FEATURE_COLUMNS)
            | set(CATEGORICAL_INTERACTION_COLUMNS)
            | set(OTB_FEATURE_COLUMNS)
            | set(SETTLED_PRIOR_FEATURE_COLUMNS)
            | set(target_encoded_feature_names())
        )
        seen_cols = [c for c in dtypes if c not in engineered]
        if _has_feature_step(estimator):
            # The feature step reads booking columns that never reach the
            # ColumnTransformer by name (arrival date parts, flags), so feed the
            # full booking-time column set it was trained on.
            base = [c for c in REFERENCE_FEATURES if task == "classification" or c != "ADR"]
            raw_names = list(dict.fromkeys([*base, *seen_cols]))
        else:
            raw_names = seen_cols
    if not raw_names:
        raise ModelLoadError(
            f"Could not determine the input columns of {model_id}.",
            "Re-train the model with the current pipeline so feature names are stored.",
        )

    hidden = [n for n in raw_names if n in HIDDEN_OPTIONAL_FEATURES]
    features = []
    for name in raw_names:
        if name in hidden:
            continue
        default = defaults.get(name)
        dtype = dtypes.get(name)
        if isinstance(default, str) and dtype is None:
            dtype = "categorical"
        features.append(
            spec_from_hints(
                name,
                dtype=dtype,
                default=default,
                allowed_values=categories.get(name),
            )
        )
    return InputSchema(
        task=task,
        model_id=model_id,
        features=features,
        raw_feature_names=list(raw_names),
        hidden_optional_features=hidden,
    )


def merge_schemas(schemas: Sequence[InputSchema], model_id: str = "compare") -> InputSchema:
    """Union of several models' inputs (first schema wins on per-feature metadata)."""
    if not schemas:
        raise ValueError("merge_schemas needs at least one schema")
    features: dict[str, Any] = {}
    raw: list[str] = []
    hidden: list[str] = []
    for schema in schemas:
        for spec in schema.features:
            if spec.name in features:
                existing = features[spec.name]
                if existing.allowed_values and spec.allowed_values:
                    existing.allowed_values = list(
                        dict.fromkeys([*existing.allowed_values, *spec.allowed_values])
                    )
            else:
                features[spec.name] = spec
        raw.extend(n for n in schema.raw_feature_names if n not in raw)
        hidden.extend(n for n in schema.hidden_optional_features if n not in hidden)
    hidden = [h for h in hidden if h not in features]
    return InputSchema(
        task=schemas[0].task,
        model_id=model_id,
        features=list(features.values()),
        raw_feature_names=raw,
        hidden_optional_features=hidden,
    )


# ---------------------------------------------------------------------------
# Frame preparation (parity with runner.prepare_feature_frame)
# ---------------------------------------------------------------------------


def prepare_inference_frame(
    payloads: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    schema: InputSchema,
) -> pd.DataFrame:
    """Build the raw feature frame exactly as the runners did before ``fit``.

    Mirrors ``load_dataset`` (strip + ``MISSING_TOKENS`` -> NA) followed by
    ``prepare_feature_frame`` (numeric -> ``float64``, other -> ``object`` with
    ``np.nan``), and orders columns as ``feature_names_in_``.
    """
    rows = [payloads] if isinstance(payloads, Mapping) else list(payloads)
    numeric = {spec.name for spec in schema.features if spec.is_numeric}
    data: dict[str, list[Any]] = {}
    for name in schema.raw_feature_names:
        values: list[Any] = []
        for row in rows:
            value = row.get(name)
            if isinstance(value, str):
                value = value.strip()
                if value.upper() in MISSING_TOKENS:
                    value = None
            values.append(value)
        if name in numeric:
            data[name] = pd.to_numeric(pd.Series(values, dtype="object"), errors="coerce").astype(
                "float64"
            ).tolist()
        else:
            data[name] = [
                np.nan if v is None or (isinstance(v, float) and np.isnan(v))
                else (str(int(v)) if isinstance(v, float) and v.is_integer() else str(v))
                for v in values
            ]
    frame = pd.DataFrame(data, columns=schema.raw_feature_names)
    for name in schema.raw_feature_names:
        if name in numeric:
            frame[name] = frame[name].astype("float64")
        else:
            frame[name] = frame[name].astype("object").where(frame[name].notna(), np.nan)
    return frame


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def load_model(artifact: ModelArtifact | Path | str, *, probe: bool = True) -> LoadedModel:
    """Load, patch, introspect and smoke-probe one artifact."""
    import joblib
    from sklearn.exceptions import InconsistentVersionWarning

    if not isinstance(artifact, ModelArtifact):
        from hotel_booking.serving.discovery import parse_artifact_filename

        path = Path(artifact)
        task, name, stage = parse_artifact_filename(path)
        artifact = ModelArtifact(
            model_id=f"{task or 'regression'}/{name}/{stage}",
            task=task or "regression",
            model_name=name,
            stage=stage,
            path=path,
            source=str(path.parent),
        )
    path = artifact.path
    if not path.is_file():
        raise ModelLoadError(f"Artifact not found: {path}", "Run discovery again or re-train.")

    notes: list[str] = []
    _install_sklearn_unpickle_shims()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", InconsistentVersionWarning)
        try:
            estimator = joblib.load(path)
        except Exception as exc:
            raise ModelLoadError(
                f"Could not unpickle {path.name}: {type(exc).__name__}: {exc}",
                "The file may be corrupt or need a library that is not installed "
                "(pip install -e '.[boosting]').",
            ) from exc
    if any(issubclass(w.category, InconsistentVersionWarning) for w in caught):
        notes.append("Saved with a different scikit-learn version; predictions may differ.")
    if not hasattr(estimator, "predict"):
        raise ModelLoadError(f"{path.name} does not contain a predictive model.")

    _patch_unpickled_estimator(estimator)
    schema = extract_schema(estimator, artifact)
    loaded = LoadedModel(artifact=artifact, estimator=estimator, schema=schema, warnings=notes)

    if probe:
        frame = prepare_inference_frame(schema.default_payload(), schema)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                estimator.predict(frame)
        except Exception as exc:
            raise ModelLoadError(
                f"{artifact.model_id} cannot score its own input schema "
                f"({type(exc).__name__}: {exc}).",
                "It was likely trained on another branch or pipeline version; re-train it "
                "with `python main.py run --task " + artifact.task + "`.",
            ) from exc
    return loaded
