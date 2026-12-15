"""ASGI entry point for the hosted, read-only workbench."""

import os
import sys
from pathlib import Path

import streamlit as st

bundle = Path(__file__).resolve().parents[1] / "bundle"
sys.path.insert(0, str(bundle / "src"))
os.environ["HOTEL_BOOKING_ROOT"] = str(bundle)
os.environ["HOTEL_BOOKING_HOSTED"] = "1"
app = st.App(str(bundle / "app.py"))
