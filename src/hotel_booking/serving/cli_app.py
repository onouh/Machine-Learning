"""Interactive & scriptable terminal CLI for live booking inference.

All discovery, schema extraction, validation, preprocessing and scoring are
delegated to :class:`hotel_booking.serving.InferenceService` so terminal
inference uses the exact same pipeline as training and the Streamlit UI.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from hotel_booking.serving import (
    InferenceService,
    InputSchema,
    InputValidationError,
    ModelArtifact,
    ModelLoadError,
    PredictionResult,
    summarize_results,
)
from hotel_booking.serving.schemas import check_calendar_date

InputFn = Callable[[str], str]
OutputFn = Callable[[str], None]


# ---------------------------------------------------------------------------
# Argument parser (shared between scripts/infer_cli.py and `main.py infer`)
# ---------------------------------------------------------------------------


def add_infer_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Attach live-inference flags to *parser*."""
    parser.add_argument(
        "--task",
        choices=["regression", "classification", "clustering"],
        default=None,
        help="Filter discovered models to one task track.",
    )
    parser.add_argument(
        "--mode",
        choices=["single", "compare", "json"],
        default=None,
        help="Prediction mode: single model, multi-model compare, or quick JSON paste.",
    )
    parser.add_argument(
        "--model",
        action="append",
        default=[],
        help=(
            "Model identifier (e.g. regression/StackingRegressor/ensemble or Ridge). "
            "Repeat or pass comma-separated names for --mode compare."
        ),
    )
    parser.add_argument(
        "--artifact-dir",
        action="append",
        default=[],
        help="Override artifact search directory (repeatable).",
    )
    parser.add_argument(
        "--input-json",
        default=None,
        help="Inline JSON object or path to a .json payload file for non-interactive inference.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Override decision threshold in (0, 1) for classification models.",
    )
    parser.add_argument(
        "--save-log",
        type=Path,
        default=None,
        help="Append inputs and predictions to a local .jsonl or .csv log file.",
    )
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="List discovered saved model artifacts and exit.",
    )
    parser.add_argument(
        "--output-json",
        action="store_true",
        help="Emit predictions as machine-readable JSON.",
    )
    return parser


def build_infer_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="infer-cli",
        description="Live-data terminal inference and multi-model comparison for Hotel Booking ML.",
    )
    return add_infer_arguments(parser)


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------


def _fmt_metric(value: float | None, decimals: int = 4) -> str:
    if value is None:
        return "—"
    return f"{value:.{decimals}f}"


def _format_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(str(cell)))
    sep = "  "
    head = sep.join(str(h).ljust(widths[i]) for i, h in enumerate(headers))
    rule = sep.join("-" * widths[i] for i in range(len(headers)))
    body = [sep.join(str(c).ljust(widths[i]) for i, c in enumerate(row)) for row in rows]
    return "\n".join([head, rule, *body])


def format_models_table(artifacts: Sequence[ModelArtifact]) -> str:
    rows = []
    for idx, a in enumerate(artifacts, start=1):
        rows.append(
            [
                str(idx),
                a.model_id,
                f"#{a.rank}" if a.rank is not None else "—",
                a.stage,
                _fmt_metric(a.primary_metric_cv),
                _fmt_metric(a.primary_metric_holdout),
                _fmt_metric(a.decision_threshold, 2),
                a.source,
            ]
        )
    return _format_table(
        ["#", "Model ID", "Rank", "Stage", "CV Metric", "Holdout", "Thresh", "Source"],
        rows,
    )


def format_payload_summary(schema: InputSchema, payload: Mapping[str, Any]) -> str:
    lines: list[str] = ["--- Payload Confirmation ---"]
    for group, specs in schema.grouped_features().items():
        lines.append(f"[{group}]")
        rows = []
        for spec in specs:
            val = payload.get(spec.name)
            display = "<null>" if val is None else str(val)
            rows.append([spec.name, display, spec.dtype])
        lines.append(_format_table(["Field", "Value", "Type"], rows))
    return "\n".join(lines)


def format_single_result(result: PredictionResult, artifact: ModelArtifact | None = None) -> str:
    if not result.ok:
        return f"[ERROR] {result.model_id}: {result.error}"
    lines = [
        "=" * 72,
        f"PREDICTION: {result.prediction_label}",
        "-" * 72,
        f"  Model          : {result.model_id}",
        f"  Task / Stage   : {result.task} / {result.stage}",
        f"  Latency        : {result.latency_ms:.2f} ms",
    ]
    if result.probability is not None:
        lines.append(
            f"  P(Canceled=1)  : {result.probability:.4f} "
            f"(threshold={result.decision_threshold:.2f})"
        )
        if result.probabilities:
            lines.append(f"  P(NotCanceled) : {result.probabilities.get('0', 0.0):.4f}")
    if result.uncertainty:
        u = result.uncertainty
        lines.append(
            f"  Member Spread  : min={u['min']:.2f}, max={u['max']:.2f}, "
            f"std={u['std']:.2f} (n={int(u['n_members'])})"
        )
    if artifact is not None:
        if artifact.rank is not None:
            lines.append(
                f"  Leaderboard    : Rank #{artifact.rank} ({artifact.primary_metric_name})"
            )
        if artifact.primary_metric_cv is not None:
            lines.append(
                f"  Eval Metrics   : CV={artifact.primary_metric_cv:.4f} | "
                f"Holdout={_fmt_metric(artifact.primary_metric_holdout)}"
            )
    lines.append(f"  Artifact Path  : {result.artifact_path}")
    lines.append("=" * 72)
    return "\n".join(lines)


def format_compare_results(
    results: Sequence[PredictionResult],
    artifacts_by_id: Mapping[str, ModelArtifact],
) -> str:
    rows = []
    for r in results:
        art = artifacts_by_id.get(r.model_id)
        rank = f"#{art.rank}" if art and art.rank is not None else "—"
        cv = _fmt_metric(art.primary_metric_cv if art else None)
        if not r.ok:
            rows.append([rank, r.model_name, r.stage, f"ERROR: {r.error}", "—", cv, "—"])
            continue
        extra = "—"
        if r.probability is not None:
            extra = f"p={r.probability:.3f} (t={r.decision_threshold:.2f})"
        elif r.uncertainty:
            u = r.uncertainty
            extra = f"±{u['std']:.2f} [{u['min']:.1f}..{u['max']:.1f}]"
        rows.append(
            [
                rank,
                r.model_name,
                r.stage,
                r.prediction_label,
                extra,
                cv,
                f"{r.latency_ms:.2f}",
            ]
        )

    lines = [
        "=" * 88,
        "MULTI-MODEL COMPARISON",
        "-" * 88,
        _format_table(
            ["Rank", "Model", "Stage", "Prediction", "Prob / Spread", "CV Score", "ms"],
            rows,
        ),
    ]
    summary = summarize_results(results)
    if summary.get("n_models", 0) > 0:
        lines.append("-" * 88)
        if "majority_label" in summary:
            lines.append(
                f"  Consensus ({summary['n_models']} models): {summary['majority_label']} | "
                f"votes_canceled={summary['votes_canceled']}/{summary['n_models']} | "
                f"mean_prob={summary['mean_probability']:.4f} | "
                f"spread={summary['probability_spread']:.4f}"
            )
        else:
            lines.append(
                f"  Consensus ({summary['n_models']} models): mean=€{summary['mean']:.2f} | "
                f"median=€{summary['median']:.2f} | "
                f"range=€{summary['min']:.2f}..€{summary['max']:.2f} "
                f"(spread=€{summary['spread']:.2f})"
            )
    lines.append("=" * 88)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Input & interactive selection helpers
# ---------------------------------------------------------------------------


def _expand_model_args(raw_models: Sequence[str]) -> list[str]:
    out: list[str] = []
    for item in raw_models:
        for part in item.split(","):
            cleaned = part.strip()
            if cleaned:
                out.append(cleaned)
    return out


def _load_json_payload(raw_arg: str) -> dict[str, Any]:
    candidate = Path(raw_arg).expanduser()
    text = candidate.read_text(encoding="utf-8") if candidate.is_file() else raw_arg
    parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise ValueError("JSON input must be a JSON object mapping feature names to values.")
    return parsed


def _prompt(input_fn: InputFn, message: str) -> str:
    return input_fn(message).strip()


def _select_mode(
    artifacts: Sequence[ModelArtifact],
    requested_mode: str | None,
    input_fn: InputFn,
    output_fn: OutputFn,
) -> str:
    if requested_mode:
        return requested_mode
    output_fn("\nSelect inference mode:")
    output_fn("  [1] single  — Single-model prediction (schema-guided prompts)")
    output_fn("  [2] compare — Side-by-side comparison across multiple models")
    output_fn("  [3] json    — Quick one-line JSON paste")
    while True:
        choice = _prompt(input_fn, "Mode [1/2/3 or name, default 1]: ").lower()
        if choice in {"", "1", "single"}:
            return "single"
        if choice in {"2", "compare"}:
            return "compare"
        if choice in {"3", "json"}:
            return "json"
        output_fn("Invalid choice. Enter 1 (single), 2 (compare), or 3 (json).")


def _select_models(
    service: InferenceService,
    artifacts: Sequence[ModelArtifact],
    mode: str,
    requested_task: str | None,
    requested_models: Sequence[str],
    input_fn: InputFn,
    output_fn: OutputFn,
) -> list[ModelArtifact]:
    if requested_models:
        resolved = [service.get_artifact(ref, task=requested_task) for ref in requested_models]
        if mode == "compare" and len({a.task for a in resolved}) > 1:
            raise ValueError(
                "Compare mode requires all selected models to share the same task "
                f"(got {sorted({a.task for a in resolved})})."
            )
        return resolved

    pool = list(artifacts)
    tasks = list(dict.fromkeys(a.task for a in pool))
    if not requested_task and len(tasks) > 1:
        output_fn("\nAvailable task tracks:")
        for idx, t in enumerate(tasks, start=1):
            count = sum(1 for a in pool if a.task == t)
            output_fn(f"  [{idx}] {t} ({count} saved models)")
        while True:
            raw = _prompt(
                input_fn, f"Select task [1..{len(tasks)} or name, default 1]: "
            ).lower()
            if raw == "":
                chosen_task = tasks[0]
                break
            if raw.isdigit() and 1 <= int(raw) <= len(tasks):
                chosen_task = tasks[int(raw) - 1]
                break
            if raw in tasks:
                chosen_task = raw
                break
            output_fn(f"Invalid task {raw!r}. Choose 1..{len(tasks)} or one of {tasks}.")
        pool = [a for a in pool if a.task == chosen_task]

    output_fn(f"\nAvailable {pool[0].task} models:")
    output_fn(format_models_table(pool))

    if mode != "compare":
        while True:
            raw = _prompt(
                input_fn,
                f"Select model [1..{len(pool)} or name, default 1 ({pool[0].model_name})]: ",
            )
            if raw == "":
                return [pool[0]]
            if raw.isdigit() and 1 <= int(raw) <= len(pool):
                return [pool[int(raw) - 1]]
            try:
                return [service.get_artifact(raw, task=pool[0].task)]
            except KeyError as exc:
                output_fn(str(exc))

    # Compare mode: allow multiple indices, 'top3', or 'all'
    while True:
        raw = _prompt(
            input_fn,
            "Compare models (comma-separated numbers/names, 'top3', or 'all' [default top3]): ",
        ).lower()
        if raw in {"", "top3"}:
            return pool[: min(3, len(pool))]
        if raw == "all":
            return pool
        picks: list[ModelArtifact] = []
        valid = True
        for token in (p.strip() for p in raw.split(",") if p.strip()):
            if token.isdigit() and 1 <= int(token) <= len(pool):
                picks.append(pool[int(token) - 1])
            else:
                try:
                    picks.append(service.get_artifact(token, task=pool[0].task))
                except KeyError as exc:
                    output_fn(str(exc))
                    valid = False
                    break
        if valid and len(picks) >= 1:
            # Deduplicate while preserving selection order.
            seen: set[str] = set()
            unique: list[ModelArtifact] = []
            for item in picks:
                if item.model_id not in seen:
                    seen.add(item.model_id)
                    unique.append(item)
            return unique
        output_fn("Please select at least one valid model.")


def _prompt_single_field(
    schema: InputSchema,
    name: str,
    current_value: Any,
    input_fn: InputFn,
    output_fn: OutputFn,
) -> Any:
    spec = schema.feature(name)
    default_display = "null" if current_value is None else str(current_value)
    while True:
        raw = _prompt(
            input_fn,
            f"  {spec.name} ({spec.hint()}) [default={default_display}; '?'=help]: ",
        )
        if raw == "?":
            output_fn(f"    Info: {spec.description or spec.name}")
            if spec.allowed_values:
                vals = ", ".join(spec.allowed_values)
                output_fn(f"    Allowed ({len(spec.allowed_values)}): {vals}")
            continue
        candidate: Any = current_value if raw == "" else raw
        ok, coerced, err = schema.validate_field(spec.name, candidate)
        if ok:
            return coerced
        output_fn(f"    Invalid entry: {err}")


def _collect_payload_json(
    schema: InputSchema,
    input_fn: InputFn,
    output_fn: OutputFn,
) -> dict[str, Any]:
    output_fn(
        "\nPaste a JSON object (partial keys are merged with schema defaults). "
        "Type 'keys' to list fields or 'preset' to pick a preset."
    )
    presets = schema.sample_presets()
    preset_names = list(presets.keys())
    while True:
        raw = _prompt(input_fn, "JSON payload: ")
        if raw.lower() == "keys":
            output_fn("Schema keys: " + ", ".join(schema.feature_names))
            continue
        if raw.lower() == "preset":
            for idx, name in enumerate(preset_names, start=1):
                output_fn(f"  [{idx}] {name}")
            pick = _prompt(input_fn, f"Preset [1..{len(preset_names)}, default 1]: ")
            idx = 0 if not pick else (int(pick) - 1 if pick.isdigit() else 0)
            idx = max(0, min(idx, len(preset_names) - 1))
            return dict(presets[preset_names[idx]])
        try:
            obj = _load_json_payload(raw)
        except Exception as exc:
            output_fn(f"Invalid JSON: {exc}")
            continue
        merged = schema.default_payload()
        merged.update(obj)
        coerced, errors = schema.validate_payload(merged)
        if errors:
            for err in errors:
                output_fn(f"  Validation error: {err}")
            continue
        return coerced


def _collect_payload_guided(
    schema: InputSchema,
    input_fn: InputFn,
    output_fn: OutputFn,
    initial: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    payload = dict(initial) if initial is not None else schema.default_payload()
    output_fn("\nInput mode: [1] Step-by-step prompts  [2] Load named preset  [3] Paste JSON")
    choice = _prompt(input_fn, "Choose [1/2/3, default 1]: ").lower()
    if choice in {"2", "preset", "p"}:
        presets = schema.sample_presets()
        names = list(presets.keys())
        for idx, name in enumerate(names, start=1):
            output_fn(f"  [{idx}] {name}")
        while True:
            raw = _prompt(input_fn, f"Preset [1..{len(names)}, default 1]: ")
            if raw == "":
                return dict(presets[names[0]])
            if raw.isdigit() and 1 <= int(raw) <= len(names):
                return dict(presets[names[int(raw) - 1]])
            output_fn(f"Enter a number between 1 and {len(names)}.")
    if choice in {"3", "json", "j"}:
        return _collect_payload_json(schema, input_fn, output_fn)

    output_fn("\nEnter feature values (press Enter to keep default, '?' for details):")
    while True:
        for group, specs in schema.grouped_features().items():
            output_fn(f"\n[{group}]")
            for spec in specs:
                payload[spec.name] = _prompt_single_field(
                    schema, spec.name, payload.get(spec.name, spec.default), input_fn, output_fn
                )
        date_err = check_calendar_date(payload)
        if date_err:
            output_fn(f"\nDate validation failed: {date_err}. Please adjust arrival day.")
            payload["ArrivalDateDayOfMonth"] = _prompt_single_field(
                schema,
                "ArrivalDateDayOfMonth",
                payload.get("ArrivalDateDayOfMonth"),
                input_fn,
                output_fn,
            )
            continue
        return payload


def _confirm_payload(
    schema: InputSchema,
    payload: dict[str, Any],
    input_fn: InputFn,
    output_fn: OutputFn,
) -> dict[str, Any] | None:
    current = dict(payload)
    while True:
        output_fn("")
        output_fn(format_payload_summary(schema, current))
        cmd = _prompt(
            input_fn,
            "[c] Confirm & predict | [e <field>] Edit | [j] JSON | [r] Reset | [q] Cancel: ",
        )
        low = cmd.lower()
        if low in {"", "c", "confirm"}:
            _, errors = schema.validate_payload(current)
            if errors:
                for err in errors:
                    output_fn(f"Validation error: {err}")
                continue
            return current
        if low in {"q", "quit", "cancel"}:
            return None
        if low in {"r", "reset"}:
            current = schema.default_payload()
            continue
        if low in {"j", "json"}:
            output_fn(json.dumps(current, indent=2))
            continue
        if low == "e" or low.startswith("e "):
            field_name = cmd[2:].strip() if len(cmd) > 2 else ""
            if not field_name:
                field_name = _prompt(
                    input_fn,
                    f"Field name to edit ({', '.join(schema.feature_names[:6])}...): ",
                )
            lookup = {n.lower(): n for n in schema.feature_names}
            canonical = lookup.get(field_name.lower())
            if not canonical:
                valid_cols = ", ".join(schema.feature_names)
                output_fn(f"Unknown field {field_name!r}. Valid fields: {valid_cols}")
                continue
            updated = _prompt_single_field(
                schema, canonical, current.get(canonical), input_fn, output_fn
            )
            candidate = dict(current)
            candidate[canonical] = updated
            date_err = check_calendar_date(candidate)
            if date_err:
                output_fn(f"Cannot apply change: {date_err}")
                continue
            current = candidate
            continue
        output_fn("Unrecognized option. Enter c, e <field>, j, r, or q.")


# ---------------------------------------------------------------------------
# Execution & interactive loop
# ---------------------------------------------------------------------------


def _run_prediction(
    service: InferenceService,
    selected: Sequence[ModelArtifact],
    payload: Mapping[str, Any],
    *,
    mode: str,
    threshold: float | None,
    save_log: Path | None,
    output_json: bool,
    output_fn: OutputFn,
) -> list[PredictionResult]:
    artifacts_by_id = {a.model_id: a for a in selected}
    if mode == "compare" or len(selected) > 1:
        results = service.compare(selected, payload, threshold=threshold)
        if output_json:
            output_fn(json.dumps([r.to_dict() for r in results], indent=2))
        else:
            output_fn(format_compare_results(results, artifacts_by_id))
    else:
        res = service.predict(selected[0], payload, threshold=threshold)
        results = [res]
        if output_json:
            output_fn(json.dumps(res.to_dict(), indent=2))
        else:
            output_fn(format_single_result(res, selected[0]))

    if save_log is not None:
        written = service.append_prediction_log(save_log, payload, results)
        if not output_json:
            output_fn(f"[logged] appended {len(results)} record(s) to {written}")
    return results


def run_interactive_session(
    service: InferenceService,
    args: argparse.Namespace,
    *,
    input_fn: InputFn = input,
    output_fn: OutputFn = print,
) -> int:
    """Interactive loop for live data inference and model comparison."""
    artifacts = service.list_artifacts(args.task)
    if not artifacts:
        output_fn(
            "No saved model artifacts found. Train a model first with:\n"
            "  python main.py run --task regression --quick"
        )
        return 2

    mode = args.mode
    requested_models = _expand_model_args(args.model)
    last_payload: dict[str, Any] | None = None

    while True:
        try:
            active_mode = _select_mode(artifacts, mode, input_fn, output_fn)
            if len(requested_models) > 1 and args.mode is None:
                active_mode = "compare"
            selected = _select_models(
                service,
                artifacts,
                active_mode,
                args.task,
                requested_models,
                input_fn,
                output_fn,
            )
            schema = (
                service.get_shared_schema(selected)
                if len(selected) > 1
                else service.get_schema(selected[0])
            )
        except (KeyError, ValueError, ModelLoadError) as exc:
            output_fn(f"Selection error: {exc}")
            if requested_models:
                return 2
            mode = None
            continue
        except (EOFError, KeyboardInterrupt):
            output_fn("\nSession ended.")
            return 0

        # Input + predict loop for the chosen model(s)
        while True:
            try:
                if active_mode == "json":
                    draft = _collect_payload_json(schema, input_fn, output_fn)
                elif last_payload is not None and set(last_payload) >= set(schema.feature_names):
                    draft = dict(last_payload)
                else:
                    draft = _collect_payload_guided(schema, input_fn, output_fn)

                confirmed = _confirm_payload(schema, draft, input_fn, output_fn)
                if confirmed is None:
                    output_fn("Prediction cancelled.")
                else:
                    last_payload = confirmed
                    _run_prediction(
                        service,
                        selected,
                        confirmed,
                        mode=active_mode,
                        threshold=args.threshold,
                        save_log=args.save_log,
                        output_json=args.output_json,
                        output_fn=output_fn,
                    )

                next_action = _prompt(
                    input_fn,
                    "\nNext: [n] another | [e] edit last | [s] switch model/mode | [q] quit: ",
                ).lower()
            except (EOFError, KeyboardInterrupt):
                output_fn("\nSession ended.")
                return 0
            except (InputValidationError, ModelLoadError) as exc:
                output_fn(f"Inference error: {exc}")
                next_action = "n"

            if next_action in {"q", "quit", "exit"}:
                return 0
            if next_action in {"s", "switch"}:
                mode = None
                requested_models = []
                last_payload = None
                break
            if next_action in {"e", "edit"} and last_payload is not None:
                continue
            last_payload = None


def handle_infer_args(
    args: argparse.Namespace,
    *,
    input_fn: InputFn = input,
    output_fn: OutputFn = print,
) -> int:
    """Execute live-inference from parsed CLI args (used by scripts/infer_cli.py and main.py)."""
    if args.threshold is not None and not (0.0 < args.threshold < 1.0):
        output_fn("Error: --threshold must be strictly between 0 and 1.")
        return 2

    service = InferenceService(artifact_dirs=args.artifact_dir or None)
    artifacts = service.list_artifacts(args.task)

    if args.list_models:
        if not artifacts:
            output_fn("No saved model artifacts found.")
            return 2
        if args.output_json:
            output_fn(json.dumps([a.to_dict() for a in artifacts], indent=2))
        else:
            output_fn(format_models_table(artifacts))
        return 0

    if args.input_json is not None:
        if not artifacts:
            output_fn("No saved model artifacts found.")
            return 2
        try:
            raw_payload = _load_json_payload(args.input_json)
            requested = _expand_model_args(args.model)
            mode = args.mode or ("compare" if len(requested) > 1 else "single")
            if requested:
                selected = [service.get_artifact(r, task=args.task) for r in requested]
            elif mode == "compare":
                task = args.task or artifacts[0].task
                selected = [a for a in artifacts if a.task == task][:3]
            else:
                selected = [artifacts[0]]
            if len({a.task for a in selected}) > 1:
                raise ValueError("Selected models must belong to the same task.")
            schema = (
                service.get_shared_schema(selected)
                if len(selected) > 1
                else service.get_schema(selected[0])
            )
            coerced, errors = schema.validate_payload(raw_payload)
            if errors:
                raise InputValidationError(errors)
            _run_prediction(
                service,
                selected,
                coerced,
                mode=mode,
                threshold=args.threshold,
                save_log=args.save_log,
                output_json=args.output_json,
                output_fn=output_fn,
            )
            return 0
        except (
            OSError,
            ValueError,
            KeyError,
            ModelLoadError,
            InputValidationError,
        ) as exc:
            output_fn(f"Error: {exc}")
            return 2

    return run_interactive_session(service, args, input_fn=input_fn, output_fn=output_fn)


def main(
    argv: list[str] | None = None,
    *,
    input_fn: InputFn = input,
    output_fn: OutputFn = print,
) -> int:
    args = build_infer_parser().parse_args(argv)
    return handle_infer_args(args, input_fn=input_fn, output_fn=output_fn)
