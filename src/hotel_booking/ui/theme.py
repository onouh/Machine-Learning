"""Visual design system for the Hotel Booking ML Streamlit workbench.

Design philosophy
-----------------
1. Intent: An editorial revenue-and-risk ledger balancing dense ML diagnostics
   with generous breathing room so analysts trust every rate and risk score.
2. Signature: Warm alabaster paper (#FAF8F5) with deep slate ink (#18222F),
   terracotta-amber (#C25E2E) highlights, pine-teal (#1F6E6C) positive deltas,
   and tabular monospace numerals.
3. Constraint: No dark-mode neon gradients, decorative chrome, or duplicate
   preprocessing — every widget binds directly to ``InferenceService``.
"""

from __future__ import annotations

import base64
import html
import json
from pathlib import Path
from typing import Any

import streamlit as st

PALETTE: dict[str, str] = {
    "bg_canvas": "#FAF8F5",
    "bg_surface": "#F1ECE4",
    "bg_card": "#FFFFFF",
    "border": "#DFD7CC",
    "ink_primary": "#18222F",
    "ink_muted": "#5B6573",
    "terracotta": "#C25E2E",
    "teal": "#1F6E6C",
    "amber": "#B45309",
    "danger": "#B42318",
    "slate": "#7A8699",
}

TASK_LABELS: dict[str, str] = {
    "regression": "Regression · ADR (€)",
    "classification": "Classification · Cancellation",
    "clustering": "Clustering · Segments",
}


def inject_theme_css() -> None:
    """Use the same palette for the shell, Altair plots and the thinking orb."""
    tokens = "".join(f"--hb-{k}:{v};" for k, v in PALETTE.items())
    css = Path(__file__).with_name("workbench.css").read_text(encoding="utf-8")
    st.html(f"<style>:root{{{tokens}}}{css}</style>")


def render_brand() -> None:
    svg = """
          <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 41 44" fill="none"
               stroke="#99441e" stroke-width="1.8" aria-hidden="true">
            <path d="M1 40h39M4 40V17h7m19 0h7v23M11 40V8h19v32M15 8V4h11v4"/>
            <path d="M16 13v4m5-4v4m5-4v4M16 21v4m5-4v4m5-4v4M17 40v-9h7v9"/>
            <path d="M7.5 21v4m0 4v4m26-12v4m0 4v4"/>
          </svg>
    """
    icon = base64.b64encode(svg.encode()).decode("ascii")
    st.html(f"""
        <div class="hb-brand">
          <img width="41" height="44" alt="" src="data:image/svg+xml;base64,{icon}">
          <div>Hotel Booking ML<small>City Hotel · Workbench</small></div>
        </div>
    """)


def badge_html(text: str, tone: str = "neutral") -> str:
    safe = html.escape(text)
    cls = {
        "live": "hb-badge hb-badge-live",
        "demo": "hb-badge hb-badge-demo",
        "task": "hb-badge hb-badge-task",
    }.get(tone, "hb-badge hb-badge-neutral")
    return f'<span class="{cls}">{safe}</span>'


def render_status_ribbon(
    *,
    task: str,
    view_mode: str,
    inference_mode: str,
    selected_labels: list[str],
    is_demo: bool,
    n_artifacts: int,
    hosted: bool = False,
) -> None:
    """Render the persistent top status ribbon summarising active context."""
    dataset = view_mode == "Dataset Health & EDA"
    if dataset:
        status = badge_html("Dataset snapshot" if hosted else "Local CSV")
    elif is_demo:
        status = badge_html("DEMO SAMPLE DATA", "demo")
    elif n_artifacts:
        status = badge_html(f"{n_artifacts} local models", "live")
    else:
        status = badge_html("Reports only")

    selected = ""
    if not dataset and selected_labels:
        names = ", ".join(selected_labels[:2])
        if len(selected_labels) > 2:
            names += f" +{len(selected_labels) - 2}"
        label = "Compare" if inference_mode == "Multi-Model Compare" else "Active model"
        selected = f'<div class="hb-selected">{label} · <b>{html.escape(names)}</b></div>'
    track = "City Hotel · H2" if dataset else TASK_LABELS[task]
    st.html(
        f'<div class="hb-heading"><div><div class="hb-eyebrow">{html.escape(track)}</div>'
        f"<h1>{html.escape(view_mode)}</h1></div>"
        f'<div class="hb-context">{status}{selected}</div></div>'
    )


def parse_split_contract(summary_df: Any) -> dict[str, Any]:
    """Extract split & CV provenance from the first summary row's ``params`` JSON."""
    if summary_df is None or getattr(summary_df, "empty", True):
        return {}
    if "params" not in summary_df.columns:
        return {}
    for raw in summary_df["params"]:
        if isinstance(raw, str) and raw.strip().startswith("{"):
            try:
                parsed = json.loads(raw)
                if "split_policy" in parsed or "cv_policy" in parsed:
                    return parsed
            except ValueError:
                continue
    return {}
