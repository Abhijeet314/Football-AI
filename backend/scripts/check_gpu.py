"""Run from backend with its virtual environment active: python scripts/check_gpu.py"""
from __future__ import annotations
import json
import sys
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))
from app import config  # noqa: F401 - loads backend/.env before device selection
from app.device import get_device_info

print(json.dumps(get_device_info(), indent=2))
