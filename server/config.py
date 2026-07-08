#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import os
from pathlib import Path


SERVER_ROOT = Path(__file__).resolve().parent
DATA_DIR = Path(os.getenv("HELMET_SERVER_DATA_DIR", SERVER_ROOT / "data"))
UPLOAD_DIR = Path(os.getenv("HELMET_SERVER_UPLOAD_DIR", DATA_DIR / "uploads"))
DB_PATH = Path(os.getenv("HELMET_SERVER_DB_PATH", DATA_DIR / "helmet_server.db"))
API_TOKEN = os.getenv("HELMET_SERVER_API_TOKEN", "").strip()
HOST = os.getenv("HELMET_SERVER_HOST", "0.0.0.0")
PORT = int(os.getenv("HELMET_SERVER_PORT", "5000"))


def ensure_dirs() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
