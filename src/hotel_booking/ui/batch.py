"""Small, session-local CSV batches for the interactive workbench."""

from __future__ import annotations

import csv
import hashlib
import io
from typing import Any

import pandas as pd
import streamlit as st

from hotel_booking.serving import InferenceService, InputSchema, ModelArtifact

MAX_ROWS = 100


def validate_csv(data: bytes, schema: InputSchema) -> tuple[list[dict[str, Any]], list[str]]:
    """Keep categorical codes as strings and validate the entire batch before scoring."""
    reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline=""), strict=True)
    fields = reader.fieldnames
    if not fields or not all(fields) or len(fields) != len(set(fields)):
        raise ValueError("Provide a header with unique, nonempty column names.")
    unknown = set(fields) - set(schema.feature_names) - set(schema.hidden_optional_features)
    if unknown:
        raise ValueError("Unexpected columns: " + ", ".join(sorted(unknown)))
    rows, errors = [], []
    for i, raw in enumerate(reader, 1):
        if i > MAX_ROWS:
            raise ValueError(f"Split the CSV into batches of at most {MAX_ROWS} bookings.")
        if None in raw or None in raw.values():
            errors.append(f"Booking {i}: column count differs from the header.")
            continue
        payload, issues = schema.validate_payload(raw)
        errors.extend(f"Booking {i}: {issue}" for issue in issues)
        rows.append(payload)
    if not rows and not errors:
        raise ValueError("Add at least one booking below the header.")
    return rows, errors


def render_batch(
    service: InferenceService,
    schema: InputSchema,
    artifacts: list[ModelArtifact],
    threshold: float | None,
    context: tuple,
) -> None:
    st.subheader("Score a batch of bookings")
    st.caption(
        f"Upload up to {MAX_ROWS} bookings as UTF-8 CSV. Use the template for the current "
        "models. The download identifies bookings by row number and omits the input fields."
    )
    template = pd.DataFrame(list(schema.sample_presets().values()), columns=schema.feature_names)
    st.download_button(
        "Download CSV template",
        template.to_csv(index=False),
        file_name=f"{schema.task}_template.csv",
        mime="text/csv",
        icon=":material/download:",
        on_click="ignore",
    )
    upload = st.file_uploader(
        "Booking CSV", type=["csv"], key=f"batch_{schema.task}", max_upload_size=2
    )
    if upload is None:
        return
    data = upload.getvalue()
    try:
        rows, errors = validate_csv(data, schema)
    except (csv.Error, ValueError, OverflowError) as exc:
        st.error(f"Could not read the booking CSV. {exc}")
        return
    if errors:
        st.error(f"Check the booking numbers below before scoring. Issues found · {len(errors)}")
        st.dataframe(pd.DataFrame({"Validation issue": errors}), hide_index=True, width="stretch")
        return

    count = "1 booking" if len(rows) == 1 else f"{len(rows)} bookings"
    with st.expander(f"Preview {count}"):
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    batch_id = (context, hashlib.sha256(data).hexdigest())
    if st.button(f"Score {count}", type="primary", key="batch_run"):
        records = []
        progress = st.progress(0, text="Scoring bookings…")
        try:
            for i, row in enumerate(rows, 1):
                for result in service.compare(artifacts, row, threshold=threshold):
                    records.append(
                        {
                            "booking": i,
                            "model_id": result.model_id,
                            "source": "demo" if artifacts[0].is_demo else "local",
                            "prediction": result.prediction,
                            "label": result.prediction_label,
                            "probability": result.probability,
                            "threshold": result.decision_threshold,
                            "error": result.error,
                        }
                    )
                progress.progress(i / len(rows), text=f"Scored {i} of {len(rows)} bookings")
        finally:
            progress.empty()
        st.session_state.batch_results = (batch_id, pd.DataFrame(records))

    previous = st.session_state.get("batch_results")
    if previous and previous[0] == batch_id:
        results = previous[1].dropna(axis="columns", how="all")
        if "error" in results:
            st.warning(f"Failed predictions · {results['error'].count()}. See the error column.")
        st.dataframe(results, hide_index=True, width="stretch")
        st.download_button(
            "Download predictions",
            results.to_csv(index=False),
            file_name=f"{schema.task}_predictions.csv",
            mime="text/csv",
            icon=":material/download:",
            on_click="ignore",
        )
