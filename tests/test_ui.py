"""Browser-free workbench and orb tests."""

import re
import shutil
import subprocess
from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_streamlit_app_renders_all_views_and_demo_mode() -> None:
    app_file = Path(__file__).resolve().parents[1] / "app.py"
    at = AppTest.from_file(str(app_file), default_timeout=30)
    at.run()
    assert not at.exception

    for view in (
        "Rankings & Leaderboard",
        "Reports & Diagnostics",
        "Live Inference",
        "Dataset Health & EDA",
    ):
        at.sidebar.radio("sidebar_view").set_value(view).run()
        assert not at.exception, f"UI raised in {view}: {at.exception}"

    # Switch task to classification + multi-model compare in Live Inference.
    at.sidebar.radio("sidebar_task").set_value("classification").run()
    at.sidebar.radio("sidebar_infer_mode").set_value("Multi-Model Compare").run()
    at.sidebar.radio("sidebar_view").set_value("Live Inference").run()
    assert not at.exception

    # Toggle Demo / Empty-Artifact preview mode and verify fallback banner + prediction.
    at.sidebar.checkbox("sidebar_demo_toggle").check().run()
    assert not at.exception
    warnings_text = " ".join(w.value for w in at.warning)
    assert "DEMO SAMPLE DATA" in warnings_text

    # Trigger explicit "Run Inference" click (exercises thinking-orbs slot + results).
    run_btn = next(b for b in at.button if b.key == "run_infer_classification")
    run_btn.click().run()
    assert not at.exception
    assert any(m.label == "Consensus Label" for m in at.metric)

    # Also test Single Model inference run via Run Inference button.
    at.sidebar.radio("sidebar_infer_mode").set_value("Single Model").run()
    run_btn = next(b for b in at.button if b.key == "run_infer_classification")
    run_btn.click().run()
    assert not at.exception
    assert any(m.label == "Latency" for m in at.metric)


def test_thinking_orb_component_uses_installed_engine_and_fallback(tmp_path: Path) -> None:
    from hotel_booking.ui.thinking_orb import (
        DEFAULT_ENGINE_ENTRY,
        build_thinking_orb_html,
    )

    assert DEFAULT_ENGINE_ENTRY.is_file(), (
        "Expected thinking-orbs npm package under node_modules/thinking-orbs/dist/"
    )
    for state in ("connecting", "solving", "weaving"):
        markup = build_thinking_orb_html(state=state, label=f"Running {state}")
        assert 'data-orb-source="thinking-orbs"' in markup
        assert f'data-orb-state="{state}"' in markup
        assert "resolvePreset" in markup
        assert "prefers-reduced-motion" in markup

        node_bin = shutil.which("node")
        if node_bin:
            match = re.search(r"<script>([\s\S]*?)</script>", markup)
            assert match is not None
            js_file = tmp_path / f"orb_{state}.js"
            js_file.write_text(match.group(1), encoding="utf-8")
            proc = subprocess.run(
                [node_bin, "--check", str(js_file)], capture_output=True, text=True
            )
            assert proc.returncode == 0, proc.stderr

    # Python-only checkout fallback (no node_modules): still produces valid HTML/JS.
    fallback = build_thinking_orb_html(
        state="solving",
        label="Fallback check",
        engine_path=tmp_path / "missing_engine.es.js",
    )
    assert 'data-orb-source="thinking-orb fallback"' in fallback
    assert "Fallback check" in fallback
