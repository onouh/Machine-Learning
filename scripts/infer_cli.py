#!/usr/bin/env python3
"""Interactive and scriptable live-data inference CLI for Hotel Booking ML."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from hotel_booking.serving.cli_app import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
