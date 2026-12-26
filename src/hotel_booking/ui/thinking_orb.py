"""Streamlit HTML/Canvas wrapper around the installed ``thinking-orbs`` npm engine.

Reads the 2D canvas geometry & painter bundle installed via
``npm install thinking-orbs`` (``node_modules/thinking-orbs/dist/``) and embeds
it into a self-contained editorial status card rendered via
``streamlit.components.v1.html``. Falls back cleanly to a lightweight dotted-orb
canvas animation if ``node_modules/thinking-orbs`` is absent (for example in a
Python-only CI environment).
"""

from __future__ import annotations

import functools
import html
import json
import re
from pathlib import Path
from typing import Any

import streamlit as st
import streamlit.components.v1 as components

from hotel_booking.ui.theme import PALETTE
from hotel_booking.utils.paths import PROJECT_ROOT

THINKING_STATES: tuple[str, ...] = (
    "working",
    "searching",
    "solving",
    "listening",
    "connecting",
    "weaving",
    "composing",
    "breathing",
    "shaping",
)

DEFAULT_ENGINE_ENTRY = PROJECT_ROOT / "node_modules" / "thinking-orbs" / "dist" / "engine.es.js"
_EXPORT_BLOCK_RE = re.compile(r"\bexport\s*\{[\s\S]*?\}\s*;?\s*$")
_IMPORT_CHUNK_RE = re.compile(r'from\s+["\'](\./[^"\']+)["\']')


@functools.lru_cache(maxsize=8)
def load_thinking_orbs_engine_js(engine_path: str | Path | None = None) -> str | None:
    """Return the standalone JS engine source from ``thinking-orbs``, or ``None`` if absent."""
    entry = Path(engine_path) if engine_path is not None else DEFAULT_ENGINE_ENTRY
    if not entry.is_file():
        return None
    try:
        entry_src = entry.read_text(encoding="utf-8")
    except OSError:
        return None

    match = _IMPORT_CHUNK_RE.search(entry_src)
    if match:
        chunk_path = (entry.parent / match.group(1)).resolve()
        if not chunk_path.is_file():
            return None
        try:
            source = chunk_path.read_text(encoding="utf-8")
        except OSError:
            return None
    else:
        source = entry_src

    # Strip ES export trailer so the engine runs cleanly inside a scoped IIFE
    # inside sandboxed Streamlit srcdoc iframes.
    stripped = _EXPORT_BLOCK_RE.sub("", source).strip()
    return stripped.replace("</script>", "<\\/script>")


def _hex_to_rgb(hex_color: str) -> dict[str, int]:
    cleaned = hex_color.lstrip("#")
    return {
        "r": int(cleaned[0:2], 16),
        "g": int(cleaned[2:4], 16),
        "b": int(cleaned[4:6], 16),
    }


def _nearest_orb_size(size: int) -> int:
    return min((20, 32, 64), key=lambda s: abs(s - size))


def build_thinking_orb_html(
    *,
    state: str = "solving",
    size: int = 64,
    label: str = "Model is thinking…",
    sublabel: str = "",
    speed: float = 1.0,
    color: str = PALETTE["terracotta"],
    engine_path: str | Path | None = None,
) -> str:
    """Build self-contained HTML rendering an animated ``thinking-orbs`` status card."""
    resolved_state = state if state in THINKING_STATES else "working"
    preset_size = _nearest_orb_size(int(size))
    engine_js = load_thinking_orbs_engine_js(
        str(engine_path) if engine_path is not None else None
    )
    using_npm_engine = engine_js is not None
    tint_json = json.dumps(_hex_to_rgb(color))

    if using_npm_engine:
        runner_js = f"""
{engine_js}
const canvas = document.getElementById("hb-thinking-orb");
if (canvas) {{
  const size = {preset_size};
  const state = {json.dumps(resolved_state)};
  const speedMul = {float(speed):.3f};
  const tint = {tint_json};
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  canvas.width = Math.round(size * dpr);
  canvas.height = Math.round(size * dpr);
  const ctx = canvas.getContext("2d");
  const resolved = resolvePreset(state, size);
  const frameFn = MODE_FRAMES[resolved.mode];
  const effSpeed = resolved.speed * speedMul;
  const reduced = typeof window.matchMedia === "function" &&
    window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const drawAt = (tSec) => {{
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, size, size);
    paintFrame(ctx, frameFn(size, tSec, resolved.opts), false, tint);
  }};
  if (reduced) {{
    drawAt(0.6);
  }} else {{
    let running = true;
    const tick = () => {{
      if (!running) return;
      drawAt(performance.now() / 1000 * effSpeed);
      requestAnimationFrame(tick);
    }};
    drawAt(performance.now() / 1000 * effSpeed);
    requestAnimationFrame(tick);
    window.addEventListener("pagehide", () => {{ running = false; }});
  }}
}}
"""
    else:
        runner_js = f"""
const canvas = document.getElementById("hb-thinking-orb");
if (canvas) {{
  const size = {preset_size};
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  canvas.width = Math.round(size * dpr);
  canvas.height = Math.round(size * dpr);
  const ctx = canvas.getContext("2d");
  const reduced = typeof window.matchMedia === "function" &&
    window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const drawFallback = (t) => {{
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, size, size);
    const cx = size / 2, cy = size / 2, r = size * 0.34;
    for (let i = 0; i < 18; i++) {{
      const a = (i / 18) * Math.PI * 2 + t * 1.6;
      const depth = (Math.sin(a) + 1) / 2;
      ctx.fillStyle = `rgba(194, 94, 46, ${{(0.25 + 0.75 * depth).toFixed(2)}})`;
      ctx.beginPath();
      ctx.arc(cx + Math.cos(a) * r, cy + Math.sin(a) * r * 0.65, 1.4 + depth * 1.4, 0, Math.PI * 2);
      ctx.fill();
    }}
  }};
  if (reduced) {{
    drawFallback(0.6);
  }} else {{
    const loop = () => {{
      drawFallback(performance.now() / 1000);
      requestAnimationFrame(loop);
    }};
    loop();
  }}
}}
"""

    safe_label = html.escape(label)
    safe_sublabel = html.escape(sublabel)
    badge_text = "thinking-orbs" if using_npm_engine else "thinking-orb fallback"
    sub_html = f'<div class="hb-sub">{safe_sublabel}</div>' if safe_sublabel else ""
    padding = "12px 16px" if preset_size >= 48 else "8px 12px"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    background: transparent;
    font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    color: {PALETTE["ink_primary"]};
  }}
  .hb-think-card {{
    display: flex;
    align-items: center;
    gap: 14px;
    padding: {padding};
    background: {PALETTE["bg_card"]};
    border: 1px solid {PALETTE["border"]};
    border-left: 4px solid {PALETTE["terracotta"]};
    border-radius: 10px;
  }}
  .hb-orb-wrap {{
    flex: 0 0 auto;
    display: flex;
    align-items: center;
    justify-content: center;
    background: {PALETTE["bg_canvas"]};
    border: 1px solid {PALETTE["border"]};
    border-radius: 10px;
    padding: 6px;
  }}
  canvas#hb-thinking-orb {{
    display: block;
    width: {preset_size}px;
    height: {preset_size}px;
  }}
  .hb-copy {{ flex: 1 1 auto; min-width: 0; }}
  .hb-kicker {{
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: {PALETTE["terracotta"]};
    margin-bottom: 3px;
  }}
  .hb-label {{
    font-size: 15px;
    font-weight: 600;
    color: {PALETTE["ink_primary"]};
    line-height: 1.25;
  }}
  .hb-sub {{
    font-size: 13px;
    color: {PALETTE["ink_muted"]};
    margin-top: 3px;
    line-height: 1.3;
  }}
</style>
</head>
<body>
  <div
    class="hb-think-card"
    role="status"
    aria-live="polite"
    data-orb-state="{html.escape(resolved_state)}"
    data-orb-source="{html.escape(badge_text)}"
  >
    <div class="hb-orb-wrap">
      <canvas id="hb-thinking-orb" role="img" aria-label="{safe_label}"></canvas>
    </div>
    <div class="hb-copy">
      <div class="hb-kicker">Model Thinking · {html.escape(resolved_state)}</div>
      <div class="hb-label">{safe_label}</div>
      {sub_html}
    </div>
  </div>
  <script>
  (function() {{
  {runner_js}
  }})();
  </script>
</body>
</html>
"""


def render_thinking_orb(
    container: Any = None,
    *,
    state: str = "solving",
    size: int = 64,
    label: str = "Model is thinking…",
    sublabel: str = "",
    speed: float = 1.0,
    color: str = PALETTE["terracotta"],
) -> None:
    """Render the animated ``thinking-orbs`` status card inside *container* (or main page)."""
    markup = build_thinking_orb_html(
        state=state,
        size=size,
        label=label,
        sublabel=sublabel,
        speed=speed,
        color=color,
    )
    height = 112 if _nearest_orb_size(size) >= 64 else 76

    def _emit() -> None:
        if hasattr(st, "iframe"):
            st.iframe(markup, width="stretch", height=height)
        else:
            components.html(markup, height=height, scrolling=False)

    if container is not None:
        with container:
            _emit()
    else:
        _emit()
