"""Dataset Health & EDA view preserving H2 schema inspection plus saved EDA plots."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from hotel_booking.services.analysis import analyze_dataset
from hotel_booking.utils.paths import PROJECT_ROOT, default_data_path


def render_dataset_view(reports_bundle: dict[str, Any], *, hosted: bool = False) -> None:
    """Validate/profile the local H2 dataset and display EDA plots when available."""
    if hosted:
        path = PROJECT_ROOT / "docs/reports/dataset_profile.json"
        st.caption("H2 dataset snapshot · Only aggregate statistics are available here.")
        _render_profile(json.loads(path.read_text(encoding="utf-8")), [])
        return
    data_path = st.text_input(
        "H2 CSV path",
        value=str(default_data_path()),
        key="dataset_csv_path",
    )
    path = Path(data_path)
    if not path.is_file():
        st.info("Place the City Hotel dataset at `data/raw/H2.csv`, or enter its local path above.")
        st.markdown("See `data/README.md` for dataset setup instructions.")
    else:
        try:
            frame, profile, issues = analyze_dataset(path)
        except (OSError, ValueError, UnicodeError) as exc:
            st.error(f"Could not load dataset: {exc}")
        else:
            _render_profile(profile, issues)
            with st.expander("Preview rows"):
                st.dataframe(frame.head(20), width="stretch")

    eda_images: list[Path] = reports_bundle.get("eda_images") or []
    if eda_images:
        st.subheader("Generated EDA Figures (`outputs/eda/`)")
        cols = st.columns(2)
        for idx, img in enumerate(eda_images):
            with cols[idx % 2]:
                st.image(str(img), caption=img.stem.replace("_", " ").title(), width="stretch")


def _render_profile(profile: dict[str, Any], issues: list[str]) -> None:
    first, second, third = st.columns(3)
    first.metric("Rows", f"{profile['rows']:,}")
    second.metric("Columns", profile["columns"])
    third.metric("Exact duplicate rows", f"{profile['exact_duplicate_rows']:,}")

    if issues:
        st.warning("Schema checks found issues:")
        for issue in issues:
            st.write(f"- {issue}")
    else:
        st.success("H2 schema and IsCanceled labels passed the current checks.")

    counts = profile.get("is_canceled_counts", {})
    if counts:
        st.subheader("Booking outcomes")
        labels = {"0": "Kept", "1": "Canceled"}
        for code, count in counts.items():
            share = count / profile["rows"]
            st.progress(share, text=f"{labels.get(code, code)} · {count:,} ({share:.1%})")

    st.subheader("Column profile")
    columns = pd.DataFrame(profile["column_profile"])
    columns["Missing (%)"] = columns["missing"] * 100 / max(profile["rows"], 1)
    st.dataframe(
        columns.sort_values("missing", ascending=False, kind="stable"),
        column_config={
            "name": "Column",
            "dtype": "Type",
            "missing": "Missing values",
            "cardinality": "Unique values",
            "Missing (%)": st.column_config.ProgressColumn(
                min_value=0, max_value=100, format="%.2f%%"
            ),
        },
        width="stretch",
        hide_index=True,
    )
