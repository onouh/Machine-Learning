"""User journeys on a clean checkout using only the built-in demonstration models."""

import json

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from hotel_booking.serving import (
    InferenceService,
    build_demo_reports_bundle,
    build_reference_schema,
)
from hotel_booking.ui.batch import MAX_ROWS, validate_csv


@pytest.fixture
def demo():
    app = AppTest.from_file("../app.py", default_timeout=30).run()
    app.sidebar.checkbox("sidebar_demo_toggle").check().run()
    assert not app.exception
    return app


def test_rankings_search_and_shortcuts(demo):
    query = next(t for t in demo.text_input if t.label == "Model name")
    query.set_value("[").run()
    assert not demo.exception
    assert "No runs match" in demo.info[0].value
    demo.text_input(query.key).set_value("linear").run()
    demo.button("predict_leader").click().run()
    assert not demo.exception
    assert demo.sidebar.radio("sidebar_view").value == "Live Inference"
    assert demo.sidebar.selectbox("model_single_regression_demo").value.endswith(
        "LinearSVR/baseline"
    )
    assert any(m.label == "Latency" for m in demo.metric)

    demo.sidebar.radio("sidebar_view").set_value("Rankings & Leaderboard").run()
    demo.button("compare_leaders").click().run()
    assert not demo.exception
    models = demo.sidebar.multiselect("model_multi_regression_demo").value
    assert [m.split("/")[1] for m in models] == [
        "StackingRegressor",
        "RandomForestRegressor",
        "LinearSVR",
    ]


def test_invalid_input_and_changed_booking_cannot_log_stale_forecast(demo):
    demo.button("predict_leader").click().run()
    assert not demo.exception
    assert demo.button("log_btn_regression")
    demo.radio("intake_mode_regression").set_value("Raw JSON").run()
    raw = demo.text_area("inf_json_regression")
    payload = json.loads(raw.value)
    for invalid in ("{", "[]", '{"ArrivalDateMonth":"February","ArrivalDateDayOfMonth":30}'):
        demo.text_area("inf_json_regression").set_value(invalid).run()
        assert not demo.exception
        assert demo.error
        assert demo.button("run_infer_regression").disabled
        assert not any(b.key == "log_btn_regression" for b in demo.button)
    payload["LeadTime"] = 70
    demo.text_area("inf_json_regression").set_value(json.dumps(payload)).run()
    assert not demo.button("run_infer_regression").disabled
    assert not any(b.key == "log_btn_regression" for b in demo.button)
    demo.radio("intake_mode_regression").set_value("Guided Form").run()
    assert demo.number_input("fld_regression_LeadTime").value == 70
    demo.button("run_infer_regression").click().run()
    assert demo.button("log_btn_regression")


def test_batch_compare_and_threshold_change(demo):
    demo.sidebar.radio("sidebar_task").set_value("classification").run()
    demo.sidebar.radio("sidebar_infer_mode").set_value("Multi-Model Compare").run()
    demo.sidebar.radio("sidebar_view").set_value("Live Inference").run()
    demo.radio("intake_mode_classification").set_value("Batch CSV").run()
    schema = build_reference_schema("classification")
    data = pd.DataFrame(list(schema.sample_presets().values())).to_csv(index=False).encode()
    demo.file_uploader[0].upload("bookings.csv", data, "text/csv").run()
    assert not demo.exception and not demo.error
    demo.button("batch_run").click().run()
    assert not demo.exception
    results = demo.dataframe[-1].value
    assert len(results) == 9
    assert set(results.source) == {"demo"}
    assert set(results.threshold) == {0.4}
    assert "Country" not in results
    demo.slider[0].set_value(0.75).run()
    assert not demo.exception
    assert len(demo.dataframe) == 1


def test_csv_validation_reports_booking_numbers_and_rejects_bad_files():
    schema = build_reference_schema("regression")
    frame = pd.DataFrame(list(schema.sample_presets().values()))
    frame.loc[0, "Agent"] = "009"
    frame.loc[1, "LeadTime"] = -1
    rows, errors = validate_csv(frame.to_csv(index=False).encode("utf-8-sig"), schema)
    assert rows[0]["Agent"] == "009"
    assert len(errors) == 1 and "Booking 2: LeadTime" in errors[0]
    for bad in (b"", b"LeadTime,LeadTime\n1,2", b"IsCanceled\n1", b"LeadTime\n"):
        with pytest.raises(ValueError):
            validate_csv(bad, schema)
    with pytest.raises(ValueError, match="Split"):
        validate_csv(b"LeadTime\n" + b"45\n" * (MAX_ROWS + 1), schema)


def test_hosted_workbench_uses_aggregate_data_and_demo_models(monkeypatch):
    monkeypatch.setenv("HOTEL_BOOKING_HOSTED", "1")
    # Simulate tracked rankings even when the checkout has no experiment reports.
    reports = {**build_demo_reports_bundle(), "is_demo": False, "has_real_reports": True}
    monkeypatch.setattr(InferenceService, "reports", lambda self: reports)
    app = AppTest.from_file("../app.py", default_timeout=30).run()
    assert not app.exception
    assert not any(field.key == "sidebar_artifact_dir" for field in app.text_input)
    assert not any(button.key == "predict_leader" for button in app.button)

    assert not app.get("download_button")
    app.sidebar.radio("sidebar_view").set_value("Reports & Diagnostics").run()
    assert not app.exception
    assert not app.get("download_button")

    app.sidebar.radio("sidebar_view").set_value("Live Inference").run()
    assert not app.exception
    assert any("DEMO SAMPLE DATA" in msg.value for msg in app.warning)
    assert any(metric.label == "Latency" for metric in app.metric)
    assert not any(button.key == "log_btn_regression" for button in app.button)

    app.radio("intake_mode_regression").set_value("Batch CSV").run()
    assert not app.exception
    assert not app.file_uploader and not app.get("download_button")

    app.sidebar.radio("sidebar_view").set_value("Dataset Health & EDA").run()
    assert not app.exception
    assert not any(field.key == "dataset_csv_path" for field in app.text_input)
    assert [metric.value for metric in app.metric] == ["79,330", "31", "25,902"]
    assert len(app.dataframe) == 1
    assert len(app.dataframe[0].value) == 31


def test_clustering_inference_links_to_segment_reports(demo):
    demo.sidebar.radio("sidebar_task").set_value("clustering").run()
    demo.sidebar.radio("sidebar_view").set_value("Live Inference").run()
    demo.button("open_segments").click().run()
    assert not demo.exception
    assert demo.sidebar.radio("sidebar_view").value == "Reports & Diagnostics"
