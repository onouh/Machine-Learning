"""Live Inference Intake view wired directly to ``InferenceService``."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

from hotel_booking.serving import (
    FeatureSpec,
    InferenceService,
    InputSchema,
    ModelArtifact,
    ModelLoadError,
    PredictionResult,
    summarize_results,
)
from hotel_booking.serving.schemas import is_null
from hotel_booking.ui.batch import render_batch
from hotel_booking.ui.theme import PALETTE, badge_html
from hotel_booking.ui.thinking_orb import render_thinking_orb
from hotel_booking.utils.paths import PROJECT_ROOT


def _sync_widget_state(task: str, schema: InputSchema, payload: dict[str, Any]) -> None:
    st.session_state[f"inf_payload_{task}"] = dict(payload)
    st.session_state[f"inf_json_{task}"] = json.dumps(payload, indent=2)
    for spec in schema.features:
        val = payload.get(spec.name, spec.default)
        key = f"fld_{task}_{spec.name}"
        if spec.dtype == "categorical":
            st.session_state[key] = "" if val is None else str(val)
        elif spec.dtype == "binary":
            st.session_state[key] = int(val or 0)
        elif spec.dtype == "int":
            st.session_state[key] = int(val) if val is not None else 0
        else:
            st.session_state[key] = float(val) if val is not None else 0.0


def _render_feature_input(task: str, spec: FeatureSpec, current_value: Any) -> Any:
    key = f"fld_{task}_{spec.name}"
    label = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", spec.name)
    help_text = f"{spec.description} ({spec.hint()})" if spec.description else spec.hint()

    if spec.dtype == "categorical":
        if spec.allowed_values and not spec.high_cardinality:
            options = list(spec.allowed_values)
            if spec.nullable and "" not in options:
                options = [""] + options
            cur = "" if current_value is None else str(current_value)
            if cur not in options:
                options.append(cur)
            if key not in st.session_state or st.session_state[key] not in options:
                st.session_state[key] = cur
            chosen = st.selectbox(
                label,
                options=options,
                format_func=lambda v: "(none / null)" if v == "" else v,
                help=help_text,
                key=key,
            )
            return None if chosen == "" else chosen
        cur = "" if current_value is None else str(current_value)
        if key not in st.session_state:
            st.session_state[key] = cur
        entered = st.text_input(label, help=help_text, key=key)
        return None if is_null(entered) else entered.strip()

    if spec.dtype == "binary":
        cur = int(current_value) if current_value is not None else 0
        if key not in st.session_state:
            st.session_state[key] = 1 if cur else 0
        return int(
            st.selectbox(
                label,
                options=[0, 1],
                format_func=lambda v: "1 · Yes" if v == 1 else "0 · No",
                help=help_text,
                key=key,
            )
        )

    if spec.dtype == "int":
        min_v = int(spec.min_value) if spec.min_value is not None else 0
        max_v = int(spec.max_value) if spec.max_value is not None else 10000
        cur = int(current_value) if current_value is not None else min_v
        cur = max(min_v, min(max_v, cur))
        if key not in st.session_state:
            st.session_state[key] = cur
        return int(
            st.number_input(
                label,
                min_value=min_v,
                max_value=max_v,
                step=1,
                help=help_text,
                key=key,
            )
        )

    min_f = float(spec.min_value) if spec.min_value is not None else 0.0
    max_f = float(spec.max_value) if spec.max_value is not None else 10000.0
    cur_f = float(current_value) if current_value is not None else min_f
    cur_f = max(min_f, min(max_f, cur_f))
    if key not in st.session_state:
        st.session_state[key] = cur_f
    return float(
        st.number_input(
            label,
            min_value=min_f,
            max_value=max_f,
            step=1.0,
            format="%.2f",
            help=help_text,
            key=key,
        )
    )


def _render_single_result_card(result: PredictionResult, artifact: ModelArtifact) -> None:
    if not result.ok:
        st.error(f"Prediction failed for `{result.model_id}`: {result.error}")
        return

    badge = (
        badge_html("DEMO SAMPLE", "demo")
        if result.metadata.get("is_demo")
        else badge_html("LIVE ARTIFACT", "live")
    )
    st.markdown(
        f"""
        <div class="hb-result-card">
            <div class="hb-result-kicker">{artifact.task.upper()} FORECAST · {badge}</div>
            <div class="hb-result-value">{result.prediction_label}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    m1, m2, m3 = st.columns(3)
    m1.metric("Latency", f"{result.latency_ms:.2f} ms")
    m2.metric("Stage", result.stage)
    m3.metric(
        "Rank",
        f"#{artifact.rank}" if artifact.rank is not None else "—",
    )

    if result.probability is not None:
        st.write(
            f"**Cancellation probability:** `{result.probability:.1%}` "
            f"(active decision threshold: `{result.decision_threshold:.2f}`)"
        )
        st.progress(min(max(float(result.probability), 0.0), 1.0))

    if result.uncertainty:
        u = result.uncertainty
        spread = (
            f"**Range across {int(u['n_members'])} members**  "
            f"{u['min']:.2f} to {u['max']:.2f} (std {u['std']:.2f})"
        )
        if "p10" in u and "p90" in u:
            spread += f" · 10th–90th percentile {u['p10']:.2f}–{u['p90']:.2f}"
        st.markdown(spread)

    with st.expander("Model Metadata & Artifact Provenance"):
        meta_rows = [
            {"Field": "Model ID", "Value": result.model_id},
            {"Field": "Artifact Path", "Value": result.artifact_path},
            {
                "Field": f"CV {artifact.primary_metric_name or 'Metric'}",
                "Value": (
                    f"{artifact.primary_metric_cv:.4f}"
                    if artifact.primary_metric_cv is not None
                    else "—"
                ),
            },
            {
                "Field": "Holdout Check",
                "Value": (
                    f"{artifact.primary_metric_holdout:.4f}"
                    if artifact.primary_metric_holdout is not None
                    else "—"
                ),
            },
        ]
        st.dataframe(pd.DataFrame(meta_rows), width="stretch", hide_index=True)


def _render_compare_panel(
    results: list[PredictionResult],
    artifacts_by_id: dict[str, ModelArtifact],
) -> None:
    good = [r for r in results if r.ok]
    errors = [r for r in results if not r.ok]
    for err in errors:
        st.warning(f"Skipped `{err.model_id}`: {err.error}")
    if not good:
        st.error("All selected models failed to produce a prediction.")
        return

    summary = summarize_results(good)
    task = good[0].task
    if "majority_label" in summary:
        c1, c2, c3 = st.columns(3)
        c1.metric("Consensus Label", summary["majority_label"])
        c2.metric("Canceled", f"{summary['votes_canceled']} / {summary['n_models']}")
        c3.metric("Mean risk", f"{summary['mean_probability']:.1%}")
    else:
        c1, c2, c3 = st.columns(3)
        c1.metric("Mean ADR", f"€{summary['mean']:.2f}")
        c2.metric("Median ADR", f"€{summary['median']:.2f}")
        c3.metric("Model Spread", f"€{summary['spread']:.2f}")

    rows = []
    for r in good:
        art = artifacts_by_id.get(r.model_id)
        rows.append(
            {
                "Rank": f"#{art.rank}" if art and art.rank is not None else "—",
                "Model": r.model_name,
                "Stage": r.stage,
                "Prediction": r.prediction_label,
                "Numeric": r.probability if task == "classification" else r.prediction,
                "CV Score": (
                    round(art.primary_metric_cv, 4)
                    if art and art.primary_metric_cv is not None
                    else None
                ),
                "Latency (ms)": r.latency_ms,
            }
        )
    comp_df = pd.DataFrame(rows)
    comp_df["Run"] = comp_df["Model"] + " · " + comp_df["Stage"]
    x_field = "Numeric"
    x_title = "P(Canceled)" if task == "classification" else "Predicted ADR (€)"
    chart = (
        alt.Chart(comp_df)
        .mark_bar(cornerRadiusEnd=4, color=PALETTE["terracotta"])
        .encode(
            y=alt.Y("Run:N", sort="-x", title=None, axis=alt.Axis(labelLimit=190)),
            x=alt.X(f"{x_field}:Q", title=x_title),
            tooltip=["Rank:N", "Model:N", "Stage:N", "Prediction:N", "Latency (ms):Q"],
        )
        .properties(height=max(160, len(comp_df) * 34))
    )
    st.altair_chart(chart, width="stretch")
    st.dataframe(comp_df.drop(columns=["Numeric", "Run"]), width="stretch", hide_index=True)


def _execute_inference_with_orb(
    *,
    service: InferenceService,
    selected_artifacts: list[ModelArtifact],
    payload: dict[str, Any],
    inference_mode: str,
    threshold: float | None,
    thinking_slot: Any,
    min_visual_sec: float = 0.0,
) -> list[PredictionResult]:
    is_compare = inference_mode == "Multi-Model Compare" and len(selected_artifacts) > 1
    if is_compare:
        orb_state = "weaving"
        orb_label = f"Comparing {len(selected_artifacts)} models…"
        orb_sub = "Scoring each model and calculating agreement"
    else:
        orb_state = "solving"
        orb_label = f"{selected_artifacts[0].model_name} is thinking…"
        orb_sub = "Preparing and scoring the booking"

    started = time.perf_counter()
    render_thinking_orb(
        thinking_slot,
        state=orb_state,
        size=64,
        label=orb_label,
        sublabel=orb_sub,
    )
    try:
        # compare() also handles a single artifact and returns per-model failures.
        results = service.compare(selected_artifacts, payload, threshold=threshold)
        elapsed = time.perf_counter() - started
        if min_visual_sec > elapsed:
            time.sleep(min_visual_sec - elapsed)
        return results
    finally:
        thinking_slot.empty()


def render_inference_view(
    *,
    service: InferenceService,
    task: str,
    inference_mode: str,
    selected_artifacts: list[ModelArtifact],
    demo_mode: bool,
    hosted: bool = False,
) -> None:
    """Render schema-driven intake (presets + form + raw JSON) and live predictions."""
    if task == "clustering":
        st.info(
            "Clustering currently saves segment profiles only. Open Reports & Diagnostics "
            "to explore them, or choose regression or classification to score bookings."
        )
        st.button(
            "View segment reports",
            key="open_segments",
            on_click=st.session_state.update,
            kwargs={"sidebar_view": "Reports & Diagnostics"},
        )
        return
    if not selected_artifacts:
        st.info("Choose at least one model in the sidebar to score a booking.")
        return

    is_demo_active = demo_mode or any(a.is_demo for a in selected_artifacts)
    if hosted:
        st.warning(
            "**DEMO SAMPLE DATA** — Hosted predictions use example rules. "
            "Use synthetic bookings only. Trained models run in the local app."
        )
    elif is_demo_active:
        st.warning(
            "**DEMO SAMPLE DATA** — Predictions use example rules. "
            "Choose a saved model or train one with "
            f"`python main.py run --task {task} --quick`."
        )

    loader_slot = st.empty()
    render_thinking_orb(
        loader_slot,
        state="connecting",
        size=64,
        label="Loading fitted pipeline…",
        sublabel="Extracting preprocessing & feature schema",
    )
    try:
        schema = (
            service.get_shared_schema(selected_artifacts)
            if len(selected_artifacts) > 1
            else service.get_schema(selected_artifacts[0])
        )
    except (ModelLoadError, ValueError, OSError) as exc:
        st.error(f"Could not initialize model schema: {exc}")
        return
    finally:
        loader_slot.empty()

    payload_key = f"inf_payload_{task}"
    json_key = f"inf_json_{task}"
    if payload_key not in st.session_state:
        first_preset = next(iter(schema.sample_presets().values()), schema.default_payload())
        _sync_widget_state(task, schema, first_preset)

    intake_mode = st.radio(
        "Input method",
        options=["Guided Form", "Raw JSON", "Batch CSV"],
        horizontal=True,
        key=f"intake_mode_{task}",
    )
    models = tuple((a.model_id, str(a.path), a.modified_at) for a in selected_artifacts)
    threshold = None
    if task == "classification":
        default = selected_artifacts[0].decision_threshold or 0.5
        threshold = st.slider(
            "Cancellation threshold for all selected models",
            min_value=0.05,
            max_value=0.95,
            step=0.01,
            value=min(0.95, max(0.05, round(default, 2))),
            key=f"thresh_{models[0][0]}_{is_demo_active}",
        )

    context = (inference_mode, models, is_demo_active, threshold)
    if intake_mode == "Batch CSV":
        render_batch(service, schema, selected_artifacts, threshold, context)
        return

    col_in, col_out = st.columns([1.2, 1.0], gap="large")
    with col_in:
        st.subheader("Booking details")
        with st.container(horizontal=True, gap="small"):
            for idx, (name, vals) in enumerate(schema.sample_presets().items()):
                label = (
                    name.split("(")[0].strip().replace("Last-Minute Corporate Direct", "Corporate")
                )
                if st.button(label, help=name, key=f"preset_{task}_{idx}"):
                    _sync_widget_state(task, schema, vals)
            if st.button("Reset", key=f"preset_reset_{task}"):
                _sync_widget_state(task, schema, schema.default_payload())

        errors = []
        if intake_mode == "Raw JSON":
            if json_key not in st.session_state:
                st.session_state[json_key] = json.dumps(st.session_state[payload_key], indent=2)
            raw_text = st.text_area(
                "JSON Payload",
                height=380,
                key=json_key,
                help="Omitted fields use the active schema’s defaults.",
            )
            try:
                parsed = json.loads(raw_text)
                if not isinstance(parsed, dict):
                    raise ValueError("Payload must be a JSON object.")
                coerced, errors = schema.validate_payload(schema.default_payload() | parsed)
                if not errors:
                    st.session_state[payload_key] = dict(coerced)
            except (ValueError, OverflowError, RecursionError) as exc:
                errors = [f"JSON parse error: {exc}"]
                coerced = {}
        else:
            candidate_payload = dict(st.session_state[payload_key])
            for idx, (group_name, specs) in enumerate(schema.grouped_features().items()):
                with st.expander(group_name, expanded=idx == 0):
                    cols = st.columns(2)
                    for i, spec in enumerate(specs):
                        with cols[i % 2]:
                            candidate_payload[spec.name] = _render_feature_input(
                                task, spec, candidate_payload.get(spec.name, spec.default)
                            )
            st.session_state[payload_key] = candidate_payload
            st.session_state[json_key] = json.dumps(candidate_payload, indent=2)
            coerced, errors = schema.validate_payload(candidate_payload)

    with col_out:
        st.subheader("Prediction results")
        for err in errors:
            st.error(err)
        run_clicked = st.button(
            "Run Inference",
            type="primary",
            disabled=bool(errors),
            key=f"run_infer_{task}",
            width="stretch",
        )
        if errors:
            return

        result_key = f"last_results_{task}"
        previous = st.session_state.get(result_key)
        # Preview on first load or model switch. Edits require explicit submission.
        if run_clicked or previous is None or previous[0][:3] != context[:3]:
            results = _execute_inference_with_orb(
                service=service,
                selected_artifacts=selected_artifacts,
                payload=coerced,
                inference_mode=inference_mode,
                threshold=threshold,
                thinking_slot=st.empty(),
                min_visual_sec=0.45 if run_clicked else 0.0,
            )
            st.session_state[result_key] = (context, coerced, results)

        last_context, last_payload, results = st.session_state[result_key]
        if last_context != context or last_payload != coerced:
            st.info("Booking or threshold changed. Run inference to update the forecast.")
            return
        if len(results) > 1:
            _render_compare_panel(results, {a.model_id: a for a in selected_artifacts})
        else:
            _render_single_result_card(results[0], selected_artifacts[0])

        good = [r for r in results if r.ok]
        if (
            not hosted
            and good
            and st.button("Append Prediction to Local Log", key=f"log_btn_{task}")
        ):
            log_path = PROJECT_ROOT / "outputs" / "live_inference_log.jsonl"
            try:
                written = service.append_prediction_log(log_path, last_payload, good)
            except OSError as exc:
                st.error(f"Could not save the prediction log: {exc}")
            else:
                st.success(f"Logged {len(good)} prediction(s) to `{Path(written).name}`.")
