"""Tests for the live-data terminal inference CLI (flags + interactive session)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import joblib
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression, Ridge

from hotel_booking.classification.runner import (
    make_pipeline as make_clf_pipeline,
)
from hotel_booking.classification.runner import (
    prepare_feature_frame as clf_prepare,
)
from hotel_booking.classification.runner import (
    split_feature_types as clf_types,
)
from hotel_booking.cli import main as root_cli_main
from hotel_booking.regression.runner import (
    make_pipeline as make_reg_pipeline,
)
from hotel_booking.regression.runner import (
    prepare_feature_frame as reg_prepare,
)
from hotel_booking.regression.runner import (
    split_feature_types as reg_types,
)
from hotel_booking.serving.cli_app import main as infer_main

_SERVING_SPEC = importlib.util.spec_from_file_location(
    "test_serving", Path("tests/test_serving.py")
)
assert _SERVING_SPEC and _SERVING_SPEC.loader
_SERVING_MOD = importlib.util.module_from_spec(_SERVING_SPEC)
_SERVING_SPEC.loader.exec_module(_SERVING_MOD)


@pytest.fixture()
def cli_artifacts(tmp_path: Path) -> Path:
    df = _SERVING_MOD._synthetic_h2(60)
    art_dir = tmp_path / "artifacts"
    art_dir.mkdir()

    reg_cols = [
        c for c in df.columns
        if c not in {"ADR", "IsCanceled", "ReservationStatus", "ReservationStatusDate",
                     "BookingChanges", "DaysInWaitingList", "AssignedRoomType", "Company"}
    ]
    X_r = reg_prepare(df, reg_cols)
    y_r = df["ADR"].astype("float64")
    nr, cr = reg_types(X_r, reg_cols)
    for alpha, suffix in ((5.0, "baseline"), (1.0, "tuned")):
        pipe = make_reg_pipeline(Ridge(alpha=alpha), nr, cr, model_name="Ridge")
        pipe.fit(X_r, y_r)
        joblib.dump(pipe, art_dir / f"regression_Ridge_{suffix}.joblib")

    clf_cols = [
        c for c in df.columns
        if c not in {"IsCanceled", "ReservationStatus", "ReservationStatusDate",
                     "BookingChanges", "DaysInWaitingList", "AssignedRoomType", "Company"}
    ]
    X_c = clf_prepare(df, clf_cols)
    y_c = df["IsCanceled"].astype("float64")
    nc, cc = clf_types(X_c, clf_cols)
    clf_pipe = make_clf_pipeline(LogisticRegression(max_iter=300), nc, cc)
    clf_pipe.fit(X_c, y_c)
    joblib.dump(clf_pipe, art_dir / "classification_LogisticRegression_baseline.joblib")
    return art_dir


def test_list_models_and_empty_dir(cli_artifacts: Path, tmp_path: Path) -> None:
    lines: list[str] = []
    code = infer_main(
        ["--artifact-dir", str(cli_artifacts), "--list-models"], output_fn=lines.append
    )
    assert code == 0
    joined = "\n".join(lines)
    assert "regression/Ridge/baseline" in joined
    assert "classification/LogisticRegression/baseline" in joined

    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    err_lines: list[str] = []
    code_empty = infer_main(["--artifact-dir", str(empty_dir)], output_fn=err_lines.append)
    assert code_empty == 2
    assert "No saved model artifacts found" in "\n".join(err_lines)


def test_json_input_single_compare_and_logging(cli_artifacts: Path, tmp_path: Path) -> None:
    payload = {
        "LeadTime": 45, "ArrivalDateYear": 2017, "ArrivalDateMonth": "July",
        "ArrivalDateWeekNumber": 28, "ArrivalDateDayOfMonth": 15,
        "StaysInWeekendNights": 1, "StaysInWeekNights": 3, "Adults": 2, "Children": 0, "Babies": 0,
        "Meal": "BB", "Country": "PRT", "MarketSegment": "Online TA",
        "DistributionChannel": "TA/TO", "IsRepeatedGuest": 0, "PreviousCancellations": 0,
        "PreviousBookingsNotCanceled": 0, "ReservedRoomType": "A", "DepositType": "No Deposit",
        "Agent": "9", "CustomerType": "Transient", "RequiredCarParkingSpaces": 0,
        "TotalOfSpecialRequests": 1,
    }
    payload_file = tmp_path / "booking.json"
    payload_file.write_text(json.dumps(payload), encoding="utf-8")
    log_file = tmp_path / "log.jsonl"

    out_json: list[str] = []
    code = infer_main(
        [
            "--artifact-dir", str(cli_artifacts),
            "--mode", "compare",
            "--model", "regression/Ridge/baseline,regression/Ridge/optimized",
            "--input-json", str(payload_file),
            "--save-log", str(log_file),
            "--output-json",
        ],
        output_fn=out_json.append,
    )
    assert code == 0
    parsed = json.loads("\n".join(out_json))
    assert len(parsed) == 2
    assert all(item["task"] == "regression" for item in parsed)
    assert len(log_file.read_text(encoding="utf-8").splitlines()) == 2


def test_interactive_session_validation_edit_and_switch(
    cli_artifacts: Path, tmp_path: Path
) -> None:
    # Drive the full interactive flow:
    # 1. Pick mode 1 (single) -> task 1 (regression) -> model 1
    # 2. Pick input mode 1 (step-by-step): enter invalid LeadTime (-5), then valid (30),
    #    and press Enter (default) for all remaining 22 fields
    # 3. On confirmation: edit LeadTime (`e LeadTime` -> `60`), then confirm (`c`)
    # 4. After prediction: switch (`s`) -> mode 2 (compare) -> task 1 -> `all` ->
    #    preset (`2`, pick `1`) -> confirm (`c`) -> quit (`q`)
    answers = iter(
        [
            "1",            # mode = single
            "1",            # task = regression
            "1",            # model #1
            "1",            # guided step-by-step prompts
            "-5",           # invalid LeadTime -> inline error & re-prompt
            "30",           # valid LeadTime
            *[""] * 22,     # accept defaults for remaining 22 features
            "e LeadTime",   # edit LeadTime on confirmation summary
            "60",           # new LeadTime value
            "c",            # confirm & predict
            "s",            # switch model/mode
            "2",            # mode = compare
            "1",            # task = regression
            "all",          # compare all regression models
            "2",            # load named preset
            "1",            # first preset
            "c",            # confirm & predict
            "q",            # quit
        ]
    )
    outputs: list[str] = []
    log_csv = tmp_path / "session.csv"

    code = infer_main(
        ["--artifact-dir", str(cli_artifacts), "--save-log", str(log_csv)],
        input_fn=lambda _prompt: next(answers),
        output_fn=outputs.append,
    )
    assert code == 0
    transcript = "\n".join(outputs)
    assert "Invalid entry" in transcript
    assert "PREDICTION:" in transcript
    assert "MULTI-MODEL COMPARISON" in transcript
    assert len(pd.read_csv(log_csv)) == 3  # 1 single + 2 compare


def test_root_cli_infer_subcommand(cli_artifacts: Path, monkeypatch, capsys) -> None:
    monkeypatch.setattr(
        "sys.argv",
        ["hotel-booking", "infer", "--artifact-dir", str(cli_artifacts), "--list-models"],
    )
    assert root_cli_main() == 0
    assert "regression/Ridge/baseline" in capsys.readouterr().out
