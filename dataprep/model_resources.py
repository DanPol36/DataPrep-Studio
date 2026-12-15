"""Resolve YOLO weights both from source and frozen macOS app.

In development, the weights live in <project>/models/yolo11n.pt.
PyInstaller places them under sys._MEIPASS/models/yolo11n.pt.
"""
from __future__ import annotations

import sys
from pathlib import Path

MODEL_NAME = "yolo11n.pt"


def model_candidates() -> tuple[Path, ...]:
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return (Path(sys._MEIPASS) / "models" / MODEL_NAME,)
    return (Path(__file__).resolve().parent.parent / "models" / MODEL_NAME,)


def bundled_yolo_weights() -> Path | None:
    for candidate in model_candidates():
        if candidate.is_file() and candidate.stat().st_size > 0:
            return candidate
    return None
