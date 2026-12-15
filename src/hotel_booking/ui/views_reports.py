"""Reports & Diagnostics view: split protocol, error/threshold/calibration plots & MD reports."""

from __future__ import annotations

from html import escape
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

from hotel_booking.ui.theme import PALETTE, parse_split_contract


def _render_regression_diagnostics(diag: dict[str, Any]) -> None:
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Holdout Residual Slices")
        holdout = diag.get("holdout_diagnostics")
        slices = diag.get("residual_slices")
        if holdout is not None and not holdout.empty and "dimension" in holdout.columns:
            dims = sorted(holdout["dimension"].dropna().astype(str).unique().tolist())
            dim = st.selectbox("Slice dimension", options=dims, key="reg_diag_dim")
            sub = holdout[holdout["dimension"].astype(str) == dim].copy()
            chart = (
                alt.Chart(sub)
                .mark_bar(cornerRadiusEnd=4, color=PALETTE["terracotta"])
                .encode(
                    y=alt.Y("slice:N", sort="-x", title=None),
                    x=alt.X("mae:Q", title="MAE (€)"),
                    tooltip=[
                        "slice:N",
                        "n:Q",
                        alt.Tooltip("mae:Q", format=".2f"),
                        alt.Tooltip("bias:Q", format="+.2f"),
                    ],
                )
                .properties(height=260)
            )
            st.altair_chart(chart, width="stretch")
            st.dataframe(sub, width="stretch", hide_index=True)
        elif slices is not None and not slices.empty:
            st.dataframe(slices.head(20), width="stretch", hide_index=True)
        else:
            st.info("No residual-slice CSV found yet.")

    with c2:
        st.subheader("Permutation Feature Importance")
        imp = diag.get("permutation_importance")
        if imp is not None and not imp.empty:
            top = imp.sort_values("importance_mean", ascending=False).head(15)
            chart = (
                alt.Chart(top)
                .mark_bar(cornerRadiusEnd=4, color=PALETTE["teal"])
                .encode(
                    y=alt.Y("feature:N", sort="-x", title=None, axis=alt.Axis(labelLimit=185)),
                    x=alt.X("importance_mean:Q", title="Mean Permutation Importance"),
                    tooltip=[
                        "feature:N",
                        alt.Tooltip("importance_mean:Q", format=".3f"),
                        alt.Tooltip("importance_std:Q", format=".3f"),
                    ],
                )
                .properties(height=280)
            )
            st.altair_chart(chart, width="stretch")
        else:
            st.info("No permutation-importance CSV found yet.")

    cv_folds = diag.get("cv_folds")
    if cv_folds is not None and not cv_folds.empty:
        with st.expander("Cross-Validation Per-Fold Metrics"):
            st.dataframe(cv_folds, width="stretch", hide_index=True)


def _render_classification_diagnostics(diag: dict[str, Any]) -> None:
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Threshold Operating Curve")
        thresh = diag.get("threshold_analysis")
        if thresh is not None and not thresh.empty:
            melted = thresh.melt(
                id_vars=["threshold"],
                value_vars=[
                    c
                    for c in ("f1", "precision", "recall", "balanced_accuracy")
                    if c in thresh.columns
                ],
                var_name="metric",
                value_name="score",
            )
            chart = (
                alt.Chart(melted)
                .mark_line(point=True)
                .encode(
                    x=alt.X("threshold:Q", title="Decision Threshold"),
                    y=alt.Y("score:Q", title="Score", scale=alt.Scale(domain=[0, 1])),
                    color=alt.Color("metric:N", title="Metric"),
                    tooltip=[
                        "metric:N",
                        alt.Tooltip("threshold:Q", format=".2f"),
                        alt.Tooltip("score:Q", format=".3f"),
                    ],
                )
                .properties(height=260)
            )
            st.altair_chart(chart, width="stretch")
        else:
            st.info("No threshold-analysis CSV found yet.")

    with c2:
        st.subheader("Calibration Reliability & Feature Importance")
        rel = diag.get("reliability_table")
        if rel is not None and not rel.empty:
            cal_line = (
                alt.Chart(rel)
                .mark_line(point=True, color=PALETTE["terracotta"])
                .encode(
                    x=alt.X(
                        "mean_predicted:Q",
                        title="Mean Predicted P(Cancel)",
                        scale=alt.Scale(domain=[0, 1]),
                    ),
                    y=alt.Y(
                        "observed_rate:Q",
                        title="Observed Cancellation Rate",
                        scale=alt.Scale(domain=[0, 1]),
                    ),
                    tooltip=[
                        alt.Tooltip("mean_predicted:Q", format=".3f"),
                        alt.Tooltip("observed_rate:Q", format=".3f"),
                        "n:Q",
                    ],
                )
                .properties(height=240)
            )
            diag_ref = (
                alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]}))
                .mark_line(strokeDash=[4, 4], color=PALETTE["slate"])
                .encode(x="x:Q", y="y:Q")
            )
            st.altair_chart(diag_ref + cal_line, width="stretch")

        imp = diag.get("permutation_importance")
        if imp is not None and not imp.empty:
            top = imp.sort_values("importance_mean", ascending=False).head(10)
            imp_chart = (
                alt.Chart(top)
                .mark_bar(cornerRadiusEnd=4, color=PALETTE["teal"])
                .encode(
                    y=alt.Y("feature:N", sort="-x", title=None, axis=alt.Axis(labelLimit=185)),
                    x=alt.X("importance_mean:Q", title="PR-AUC Drop on Permutation"),
                )
                .properties(height=220)
            )
            st.altair_chart(imp_chart, width="stretch")

    thresholds_json = diag.get("thresholds_json") or {}
    if thresholds_json:
        rows = [
            {"Model": k, "OOF Threshold": v.get("threshold"), "Stage": v.get("stage")}
            for k, v in thresholds_json.items()
            if isinstance(v, dict)
        ]
        if rows:
            with st.expander("Saved Per-Model OOF Decision Thresholds"):
                st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


def _render_clustering_diagnostics(diag: dict[str, Any]) -> None:
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Discovered Segment Profiles")
        prof = diag.get("segment_profiles")
        if prof is not None and not prof.empty:
            st.dataframe(prof, width="stretch", hide_index=True)
        else:
            st.info("No clustering segment-profile CSV found yet.")

    with c2:
        st.subheader("Feature Dominance & Stability")
        dom = diag.get("feature_dominance")
        if dom is not None and not dom.empty:
            y_col = "feature" if "feature" in dom.columns else dom.columns[0]
            num_cols = dom.select_dtypes("number").columns
            x_col = (
                "mutual_info_share"
                if "mutual_info_share" in dom.columns
                else ("spread" if "spread" in dom.columns else num_cols[0])
            )
            chart = (
                alt.Chart(dom.head(12))
                .mark_bar(cornerRadiusEnd=4, color=PALETTE["teal"])
                .encode(
                    y=alt.Y(f"{y_col}:N", sort="-x", title=None),
                    x=alt.X(f"{x_col}:Q", title=x_col.replace("_", " ").title()),
                )
                .properties(height=260)
            )
            st.altair_chart(chart, width="stretch")
        stab = diag.get("cluster_stability")
        if stab is not None and not stab.empty:
            st.dataframe(stab, width="stretch", hide_index=True)


def render_reports_view(*, task: str, reports_bundle: dict[str, Any]) -> None:
    """Render contract provenance, task diagnostics, markdown write-ups and downloads."""
    if reports_bundle.get("is_demo"):
        st.warning("**DEMO SAMPLE DATA** — Displaying built-in sample diagnostics.")

    summaries: dict[str, pd.DataFrame] = reports_bundle.get("summaries") or {}
    summary_df = summaries.get(task)
    contract = parse_split_contract(summary_df)

    if contract:
        st.subheader("Evaluation & leakage controls")
        fields = {
            "split_policy": "Split policy",
            "cv_policy": "Validation",
            "grouping": "Grouping",
            "train_window": "Training window",
            "holdout_window": "Holdout window",
        }
        items = []
        for key, label in fields.items():
            value = str(contract.get(key) or "—").replace("_", " ").replace("..", " to ")
            items.append(f"<div><dt>{label}</dt><dd>{escape(value)}</dd></div>")
        st.html(f'<dl class="hb-contract">{"".join(items)}</dl>')

    diagnostics = (reports_bundle.get("diagnostics") or {}).get(task) or {}
    if task == "regression":
        _render_regression_diagnostics(diagnostics)
    elif task == "classification":
        _render_classification_diagnostics(diagnostics)
    else:
        _render_clustering_diagnostics(diagnostics)

    st.markdown('<div class="hb-section-rule"></div>', unsafe_allow_html=True)

    # -- Tracked Markdown Reports & Downloads -------------------------------
    st.subheader("Tracked Pipeline Reports & Exports")
    md_reports: dict[str, str] = reports_bundle.get("markdown_reports") or {}

    dl1, dl2 = st.columns(2)
    if summary_df is not None and not summary_df.empty:
        dl1.download_button(
            label=f"Download {task}_summary.csv",
            data=summary_df.to_csv(index=False).encode("utf-8"),
            file_name=f"{task}_summary.csv",
            mime="text/csv",
            key=f"dl_csv_{task}",
        )
    report_name = f"{task}_report.md"
    if report_name in md_reports:
        dl2.download_button(
            label=f"Download {report_name}",
            data=md_reports[report_name].encode("utf-8"),
            file_name=report_name,
            mime="text/markdown",
            key=f"dl_md_{task}",
        )

    tab_candidates = [
        (f"{task}_report.md", "Task Report"),
        (f"{task}_leaderboard.md", "Leaderboard"),
        ("final_recommendation.md", "Final Recommendation"),
    ]
    if task == "clustering":
        tab_candidates.extend(
            [
                ("clustering_segments.md", "Segment Profiles"),
                ("clustering_feature_dominance.md", "Dominance Audit"),
            ]
        )
    available_tabs = [(fname, label) for fname, label in tab_candidates if fname in md_reports]
    if available_tabs:
        tabs = st.tabs([label for _, label in available_tabs])
        for tab, (fname, _) in zip(tabs, available_tabs, strict=True):
            with tab:
                st.markdown(md_reports[fname])
    else:
        st.info("No Markdown reports found in `docs/reports/` yet.")
