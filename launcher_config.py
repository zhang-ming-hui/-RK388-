#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Launcher shared configuration for CLI and touch UI."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Sequence


ROOT = Path(__file__).resolve().parent
PYTHON = sys.executable or "python3"

CLI_MODE_CHOICES = [
    "main",
    "all",
    "helmet",
    "core",
    "vision",
    "camera",
    "irperson",
    "asr",
    "fall",
    "sensor",
    "envsensor",
    "environment",
    "sht3x",
    "temphumi",
    "gy30",
    "light",
    "gps",
    "gnss",
    "location",
    "sender",
    "touch",
    "panel",
    "ui",
    "probe",
    "diagnose",
]


def build_commands(mode: str, child_args: Sequence[str]) -> list[tuple[str, list[str], Path]]:
    """Return launcher commands and working directories."""
    args = list(child_args)
    if mode in {"main", "all", "helmet", "core"}:
        return [("core", [PYTHON, str(ROOT / "ai_helmet_core.py"), *args], ROOT)]
    if mode == "vision":
        return [("vision", [PYTHON, "camera_yolov5.py", *args], ROOT / "rknn_yolov5_demo" / "python")]
    if mode == "camera":
        return [("camera", [PYTHON, str(ROOT / "usb_camera_preview.py"), *args], ROOT)]
    if mode == "irperson":
        return [("irperson", [PYTHON, str(ROOT / "mino_ir_detector.py"), *args], ROOT)]
    if mode == "asr":
        return [("asr", [PYTHON, str(ROOT / "streaming-zh-model" / "realtime_ast.py"), *args], ROOT / "streaming-zh-model")]
    if mode == "fall":
        return [("fall", [str(ROOT / "fall_detect"), *args], ROOT)]
    if mode == "sensor":
        return [("sensor", [PYTHON, str(ROOT / "environment_sensor_check.py"), *args], ROOT)]
    if mode in {"envsensor", "environment"}:
        return [("sensor", [PYTHON, str(ROOT / "environment_sensor_check.py"), *args], ROOT)]
    if mode in {"sht3x", "temphumi"}:
        return [("sht3x", [PYTHON, str(ROOT / "sht3x_sensor.py"), *args], ROOT)]
    if mode in {"gy30", "light"}:
        return [("gy30", [PYTHON, str(ROOT / "gy30_sensor.py"), *args], ROOT)]
    if mode in {"gps", "gnss", "location"}:
        return [("gps", [PYTHON, str(ROOT / "gps_sensor.py"), *args], ROOT)]
    if mode == "sender":
        return [("sender", [PYTHON, str(ROOT / "sender.py"), *args], ROOT)]
    if mode in {"touch", "panel"}:
        return [("touch", [PYTHON, str(ROOT / "touch_launcher.py"), *args], ROOT)]
    if mode == "ui":
        return [("ui", [PYTHON, str(ROOT / "helmet_ui.py"), *args], ROOT)]
    if mode in {"probe", "diagnose"}:
        return [("probe", [PYTHON, str(ROOT / "hardware_probe.py"), *args], ROOT)]
    raise ValueError(f"Unknown mode: {mode}")


def can_launch_gui() -> bool:
    if not (os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY")):
        return False
    try:
        import tkinter  # noqa: F401
    except Exception:
        return False
    return True


def default_mode() -> str:
    return "ui" if can_launch_gui() else "main"
