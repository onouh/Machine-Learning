"""Streamlit workbench for model rankings, diagnostics and live booking inference."""

from __future__ import annotations

import os
from pathlib import Path

import streamlit as st

from hotel_booking.serving import InferenceService, ModelArtifact, demo_artifacts
from hotel_booking.serving.schemas import TASKS
from hotel_booking.ui.theme import (
    TASK_LABELS,
    inject_theme_css,
    render_brand,
    render_status_ribbon,
)
from hotel_booking.ui.views_dataset import render_dataset_view
from hotel_booking.ui.views_inference import render_inference_view
from hotel_booking.ui.views_rankings import render_rankings_view
from hotel_booking.ui.views_reports import render_reports_view

VIEW_OPTIONS: tuple[str, ...] = (
    "Rankings & Leaderboard",
    "Reports & Diagnostics",
    "Live Inference",
    "Dataset Health & EDA",
)


@st.cache_resource
def _get_service(artifact_dir_override: str, demo_mode: bool) -> InferenceService:
    dirs = [Path(artifact_dir_override)] if artifact_dir_override.strip() else None
    return InferenceService(artifact_dirs=dirs, demo=demo_mode)


def main() -> None:
    st.set_page_config(
        page_title="Hotel Booking ML Workbench",
        page_icon=":material/apartment:",
        layout="wide",
    )
    inject_theme_css()
    hosted = os.environ.get("HOTEL_BOOKING_HOSTED") == "1"

    with st.sidebar:
        render_brand()
        icons = dict(zip(VIEW_OPTIONS, ("leaderboard", "monitoring", "bolt", "database")))
        view_mode = st.radio(
            "Workspace",
            options=list(VIEW_OPTIONS),
            format_func=lambda view: f":material/{icons[view]}:  {view}",
            key="sidebar_view",
        )
        st.divider()
        task = st.radio(
            "Task track",
            options=list(TASKS),
            format_func=lambda t: TASK_LABELS.get(t, t),
            key="sidebar_task",
        )
        controls = st.container()
        artifact_dir_override = ""
        if hosted:
            demo_toggle = st.checkbox("Preview demo reports", key="sidebar_demo_toggle")
        else:
            with st.expander("Artifact & demo settings"):
                artifact_dir_override = st.text_input(
                    "Custom artifact directory",
                    value="",
                    placeholder="Default: artifacts/ & mlartifacts/",
                    key="sidebar_artifact_dir",
                )
                demo_toggle = st.checkbox(
                    "Preview demo data",
                    value=False,
                    key="sidebar_demo_toggle",
                )

    service = _get_service(artifact_dir_override, demo_toggle)
    all_task_artifacts = [] if hosted else service.list_artifacts(task)

    # Graceful empty-artifact fallback for Live Inference (badged clearly as Demo).
    effective_demo = demo_toggle or (
        len(all_task_artifacts) == 0 and task in {"regression", "classification"}
    )
    if not all_task_artifacts and task in {"regression", "classification"}:
        selector_pool: list[ModelArtifact] = demo_artifacts(task)
    else:
        selector_pool = all_task_artifacts

    inference_mode = "Single Model"
    with controls:
        if selector_pool:
            st.divider()
            inference_mode = st.radio(
                "Inference mode",
                options=["Single Model", "Multi-Model Compare"],
                key="sidebar_infer_mode",
            )
            if effective_demo and view_mode != "Live Inference":
                st.caption("Demo models for live inference")
            by_id = {a.model_id: a for a in selector_pool}
            ids = list(by_id.keys())
            pool_tag = "demo" if effective_demo else "live"
            if inference_mode == "Multi-Model Compare":
                multi_key = f"model_multi_{task}_{pool_tag}"
                st.session_state.setdefault(multi_key, ids[:3])
                chosen_ids = st.multiselect(
                    "Models to compare",
                    options=ids,
                    format_func=lambda mid: by_id[mid].label(),
                    key=multi_key,
                )
                selected_artifacts = [by_id[mid] for mid in chosen_ids]
            else:
                chosen_id = st.selectbox(
                    "Active model",
                    options=ids,
                    index=0,
                    format_func=lambda mid: by_id[mid].label(),
                    key=f"model_single_{task}_{pool_tag}",
                )
                selected_artifacts = [by_id[chosen_id]] if chosen_id else []
        else:
            selected_artifacts = []

    reports_bundle = service.reports() if view_mode != "Live Inference" else {}
    is_report = view_mode in VIEW_OPTIONS[:2]
    is_demo = (
        bool(reports_bundle.get("is_demo"))
        if is_report
        else (view_mode == "Live Inference" and effective_demo)
    )
    render_status_ribbon(
        task=task,
        view_mode=view_mode,
        inference_mode=inference_mode,
        selected_labels=(
            [a.model_name for a in selected_artifacts] if is_demo == effective_demo else []
        ),
        is_demo=is_demo,
        n_artifacts=0 if effective_demo else len(all_task_artifacts),
        hosted=hosted,
    )

    if view_mode == "Rankings & Leaderboard":
        render_rankings_view(
            task=task,
            reports_bundle=reports_bundle,
            selected_artifacts=selected_artifacts,
            available_artifacts=selector_pool if is_demo == effective_demo else [],
        )
    elif view_mode == "Reports & Diagnostics":
        render_reports_view(task=task, reports_bundle=reports_bundle)
    elif view_mode == "Live Inference":
        render_inference_view(
            service=service,
            task=task,
            inference_mode=inference_mode,
            selected_artifacts=selected_artifacts,
            demo_mode=effective_demo,
            hosted=hosted,
        )
    else:
        render_dataset_view(reports_bundle, hosted=hosted)


if __name__ == "__main__":
    main()
