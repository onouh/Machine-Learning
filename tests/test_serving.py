"""Unit & parity tests for the shared ``hotel_booking.serving`` layer."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import Ridge

from hotel_booking.classification.runner import (
    make_pipeline as make_clf_pipeline,
)
from hotel_booking.classification.runner import (
    prepare_feature_frame as clf_prepare_frame,
)
from hotel_booking.classification.runner import (
    split_feature_types as clf_split_types,
)
from hotel_booking.data.validate import EXPECTED_COLUMNS
from hotel_booking.regression.runner import (
    make_pipeline as make_reg_pipeline,
)
from hotel_booking.regression.runner import (
    prepare_feature_frame as reg_prepare_frame,
)
from hotel_booking.regression.runner import (
    split_feature_types as reg_split_types,
)
from hotel_booking.serving import (
    InferenceService,
    InputValidationError,
    ModelLoadError,
    discover_artifacts,
    summarize_results,
)
from hotel_booking.serving.schemas import build_reference_schema


def _synthetic_h2(n_rows: int = 80, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    lead = rng.integers(0, 250, n_rows)
    nights = rng.integers(1, 7, n_rows)
    adults = rng.integers(1, 4, n_rows)
    deposit = rng.choice(["No Deposit", "Non Refund"], n_rows)
    month = rng.choice(["January", "March", "July", "October"], n_rows)
    frame = pd.DataFrame(
        {
            "IsCanceled": (deposit == "Non Refund").astype(int),
            "LeadTime": lead,
            "ArrivalDateYear": rng.choice([2015, 2016, 2017], n_rows),
            "ArrivalDateMonth": month,
            "ArrivalDateWeekNumber": rng.integers(1, 52, n_rows),
            "ArrivalDateDayOfMonth": rng.integers(1, 28, n_rows),
            "StaysInWeekendNights": rng.integers(0, 3, n_rows),
            "StaysInWeekNights": nights,
            "Adults": adults,
            "Children": rng.integers(0, 2, n_rows),
            "Babies": rng.integers(0, 2, n_rows),
            "Meal": rng.choice(["BB", "HB", "SC"], n_rows),
            "Country": rng.choice(["PRT", "GBR", "FRA"], n_rows),
            "MarketSegment": rng.choice(["Online TA", "Direct", "Corporate"], n_rows),
            "DistributionChannel": rng.choice(["TA/TO", "Direct", "Corporate"], n_rows),
            "IsRepeatedGuest": rng.integers(0, 2, n_rows),
            "PreviousCancellations": rng.integers(0, 3, n_rows),
            "PreviousBookingsNotCanceled": rng.integers(0, 4, n_rows),
            "ReservedRoomType": rng.choice(["A", "D", "E"], n_rows),
            "AssignedRoomType": rng.choice(["A", "D", "E"], n_rows),
            "BookingChanges": rng.integers(0, 3, n_rows),
            "DepositType": deposit,
            "Agent": rng.choice(["9", "1", "14"], n_rows),
            "Company": pd.Series([None] * n_rows, dtype="object"),
            "DaysInWaitingList": rng.integers(0, 5, n_rows),
            "CustomerType": rng.choice(["Transient", "Contract"], n_rows),
            "ADR": np.round(70.0 + 0.1 * lead + 8.0 * nights + 10.0 * adults, 2),
            "RequiredCarParkingSpaces": rng.integers(0, 2, n_rows),
            "TotalOfSpecialRequests": rng.integers(0, 3, n_rows),
            "ReservationStatus": "Check-Out",
            "ReservationStatusDate": "2017-01-01",
        }
    )
    return frame[list(EXPECTED_COLUMNS)]


@pytest.fixture()
def served_env(tmp_path: Path):
    """Build deterministic fitted regression + classification pipelines and report files."""
    df = _synthetic_h2()
    art_dir = tmp_path / "artifacts"
    rep_dir = tmp_path / "reports"
    out_dir = tmp_path / "outputs"
    art_dir.mkdir()
    rep_dir.mkdir()
    out_dir.mkdir()

    # Regression pipeline (includes Company in feature_names_in_ to test hidden-optional parity)
    reg_cols = [
        c for c in df.columns
        if c not in {"ADR", "IsCanceled", "ReservationStatus", "ReservationStatusDate",
                     "BookingChanges", "DaysInWaitingList", "AssignedRoomType"}
    ]
    X_reg = reg_prepare_frame(df, reg_cols)
    y_reg = df["ADR"].astype("float64")
    num_r, cat_r = reg_split_types(X_reg, reg_cols)
    reg_pipe_1 = make_reg_pipeline(Ridge(alpha=10.0), num_r, cat_r, model_name="Ridge")
    reg_pipe_1.fit(X_reg, y_reg)
    joblib.dump(reg_pipe_1, art_dir / "regression_Ridge_baseline.joblib")

    # Second regression pipeline without Company (for heterogeneous compare testing)
    reg_cols_no_comp = [c for c in reg_cols if c != "Company"]
    X_reg_nc = reg_prepare_frame(df, reg_cols_no_comp)
    num_r2, cat_r2 = reg_split_types(X_reg_nc, reg_cols_no_comp)
    reg_pipe_2 = make_reg_pipeline(Ridge(alpha=1.0), num_r2, cat_r2, model_name="Ridge")
    reg_pipe_2.fit(X_reg_nc, y_reg)
    joblib.dump(reg_pipe_2, art_dir / "regression_Ridge_tuned.joblib")

    # Classification pipeline
    clf_cols = [
        c for c in df.columns
        if c not in {"IsCanceled", "ReservationStatus", "ReservationStatusDate",
                     "BookingChanges", "DaysInWaitingList", "AssignedRoomType", "Company"}
    ]
    X_clf = clf_prepare_frame(df, clf_cols)
    y_clf = df["IsCanceled"].astype("float64")
    num_c, cat_c = clf_split_types(X_clf, clf_cols)
    clf_pipe = make_clf_pipeline(
        RandomForestClassifier(n_estimators=6, random_state=42), num_c, cat_c
    )
    clf_pipe.fit(X_clf, y_clf)
    joblib.dump(clf_pipe, art_dir / "classification_RandomForestClassifier_tuned.joblib")

    # Summary CSV + threshold JSON metadata
    pd.DataFrame(
        [
            {"rank": 1, "stage": "optimized", "model_name": "Ridge", "primary_value": 1.25,
             "holdout_value": 1.40, "run_id": "r1", "git_commit": "abc", "params": "{}"},
            {"rank": 2, "stage": "baseline", "model_name": "Ridge", "primary_value": 1.50,
             "holdout_value": 1.70, "run_id": "r2", "git_commit": "abc", "params": "{}"},
        ]
    ).to_csv(rep_dir / "regression_summary.csv", index=False)

    (out_dir / "classification_thresholds.json").write_text(
        json.dumps({"RandomForestClassifier": {"threshold": 0.37, "stage": "optimized"}}),
        encoding="utf-8",
    )

    return {
        "art_dir": art_dir,
        "rep_dir": rep_dir,
        "out_dir": out_dir,
        "reg_pipe": reg_pipe_1,
        "reg_cols": reg_cols,
        "clf_pipe": clf_pipe,
        "clf_cols": clf_cols,
        "df": df,
    }


def test_discovery_and_metadata_join(served_env) -> None:
    arts = discover_artifacts(
        artifact_dirs=[served_env["art_dir"]],
        report_dir=served_env["rep_dir"],
        output_dir=served_env["out_dir"],
    )
    by_id = {a.model_id: a for a in arts}
    assert "regression/Ridge/optimized" in by_id
    assert by_id["regression/Ridge/optimized"].rank == 1
    assert by_id["regression/Ridge/optimized"].primary_metric_cv == pytest.approx(1.25)
    clf_art = by_id["classification/RandomForestClassifier/optimized"]
    assert clf_art.decision_threshold == pytest.approx(0.37)


def test_schema_extraction_and_validation(served_env) -> None:
    svc = InferenceService(
        artifact_dirs=[served_env["art_dir"]],
        report_dir=served_env["rep_dir"],
        output_dir=served_env["out_dir"],
    )
    schema = svc.get_schema("regression/Ridge/baseline")
    assert "Company" in schema.hidden_optional_features
    assert "Company" not in schema.feature_names
    assert "LeadTime" in schema.feature_names
    assert "ADR" not in schema.feature_names

    # Valid preset
    preset = next(iter(schema.sample_presets().values()))
    coerced, errs = schema.validate_payload(preset)
    assert errs == []
    assert coerced["LeadTime"] == preset["LeadTime"]

    # Out-of-bounds, invalid category, impossible calendar date
    bad = dict(preset)
    bad["LeadTime"] = -5
    bad["Meal"] = "ALL_INCLUSIVE"
    bad["ArrivalDateMonth"] = "February"
    bad["ArrivalDateDayOfMonth"] = 30
    _, bad_errs = schema.validate_payload(bad)
    assert len(bad_errs) == 3

    # Nullable high-cardinality field allows blank / unseen codes
    ok_blank, _, err = schema.validate_field("Agent", "")
    assert ok_blank is True and err is None
    ok_unseen, val, err = schema.validate_field("Country", "XYZ")
    assert ok_unseen is True and val == "XYZ" and err is None


def test_preprocessing_and_prediction_parity(served_env) -> None:
    svc = InferenceService(
        artifact_dirs=[served_env["art_dir"]],
        report_dir=served_env["rep_dir"],
        output_dir=served_env["out_dir"],
    )
    row = served_env["df"].iloc[[0]].copy()

    # Regression parity
    reg_payload = {c: row.iloc[0][c] for c in served_env["reg_cols"] if c != "Company"}
    res_reg = svc.predict("regression/Ridge/baseline", reg_payload)
    raw_frame = reg_prepare_frame(row, served_env["reg_cols"])
    raw_reg = float(served_env["reg_pipe"].predict(raw_frame)[0])
    assert res_reg.prediction == pytest.approx(raw_reg, abs=1e-9)

    # Classification probability + uncertainty parity
    clf_payload = {c: row.iloc[0][c] for c in served_env["clf_cols"]}
    res_clf = svc.predict("classification/RandomForestClassifier/optimized", clf_payload)
    raw_prob = float(
        served_env["clf_pipe"].predict_proba(clf_prepare_frame(row, served_env["clf_cols"]))[0, 1]
    )
    assert res_clf.probability == pytest.approx(raw_prob, abs=1e-9)
    assert res_clf.decision_threshold == pytest.approx(0.37)
    assert res_clf.uncertainty is not None
    assert res_clf.uncertainty["n_members"] == 6.0


def test_compare_and_logging(served_env, tmp_path: Path) -> None:
    svc = InferenceService(
        artifact_dirs=[served_env["art_dir"]],
        report_dir=served_env["rep_dir"],
        output_dir=served_env["out_dir"],
    )
    models = ["regression/Ridge/optimized", "regression/Ridge/baseline"]
    schema = svc.get_shared_schema(models)
    payload = next(iter(schema.sample_presets().values()))
    results = svc.compare(models, payload)
    assert len(results) == 2
    assert all(r.ok for r in results)

    summary = summarize_results(results)
    assert summary["n_models"] == 2
    assert summary["min"] <= summary["mean"] <= summary["max"]

    jsonl_path = tmp_path / "logs" / "preds.jsonl"
    csv_path = tmp_path / "logs" / "preds.csv"
    svc.append_prediction_log(jsonl_path, payload, results)
    svc.append_prediction_log(csv_path, payload, results)
    assert len(jsonl_path.read_text(encoding="utf-8").splitlines()) == 2
    assert len(pd.read_csv(csv_path)) == 2


def test_invalid_payload_and_corrupt_artifact_errors(served_env, tmp_path: Path) -> None:
    svc = InferenceService(artifact_dirs=[served_env["art_dir"]])
    with pytest.raises(InputValidationError):
        svc.predict("regression/Ridge/baseline", {"LeadTime": -1})

    bad_file = tmp_path / "regression_Broken_baseline.joblib"
    bad_file.write_text("not a pickle", encoding="utf-8")
    with pytest.raises(ModelLoadError):
        svc.load(str(bad_file))

    ref = build_reference_schema("classification")
    assert "ADR" in ref.feature_names


def test_local_artifacts_smoke_if_present() -> None:
    svc = InferenceService()
    arts = svc.list_artifacts()
    if not arts:
        pytest.skip("No local trained artifacts present in workspace.")
    first = arts[0]
    schema = svc.get_schema(first)
    res = svc.predict(first, next(iter(schema.sample_presets().values())))
    assert res.ok and res.prediction is not None
