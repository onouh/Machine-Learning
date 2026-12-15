"""Shared serving layer: artifact discovery, model loading, schemas and inference.

Used by the terminal CLI (``hotel_booking.serving.cli_app``), the Streamlit
workbench (``app.py`` / ``hotel_booking.ui``) and ``scripts/ci_run_models.py``.
"""

from hotel_booking.serving.discovery import (
    build_demo_reports_bundle,
    discover_artifacts,
    load_reports_bundle,
    parse_artifact_filename,
)
from hotel_booking.serving.loader import (
    LoadedModel,
    ModelLoadError,
    extract_schema,
    load_model,
    merge_schemas,
    prepare_inference_frame,
)
from hotel_booking.serving.schemas import (
    FeatureSpec,
    InputSchema,
    ModelArtifact,
    PredictionResult,
    build_reference_schema,
)
from hotel_booking.serving.service import (
    InferenceService,
    InputValidationError,
    demo_artifacts,
    summarize_results,
)

__all__ = [
    "FeatureSpec",
    "InferenceService",
    "InputSchema",
    "InputValidationError",
    "LoadedModel",
    "ModelArtifact",
    "ModelLoadError",
    "PredictionResult",
    "build_demo_reports_bundle",
    "build_reference_schema",
    "demo_artifacts",
    "discover_artifacts",
    "extract_schema",
    "load_model",
    "load_reports_bundle",
    "merge_schemas",
    "parse_artifact_filename",
    "prepare_inference_frame",
    "summarize_results",
]
