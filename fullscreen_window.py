#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Helpers for stable Tk fullscreen windows on embedded displays."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any


FULLSCREEN_REPAIR_DELAYS_MS = (80, 250, 600, 1200, 2200, 3600)
MIN_VALID_SCREEN_SIZE = (320, 240)


def _safe_call(func: Callable[..., Any], *args: Any) -> Any | None:
    try:
        return func(*args)
    except Exception:
        return None


def _positive_int(value: Any) -> int | None:
    try:
        number = int(value)
    except (TypeError, ValueError):
        return None
    return number if number > 0 else None


def screen_size(root: Any, fallback_size: tuple[int, int]) -> tuple[int, int]:
    """Return the current Tk screen size, falling back while X11 is settling."""
    _safe_call(root.update_idletasks)
    width = _positive_int(_safe_call(root.winfo_screenwidth))
    height = _positive_int(_safe_call(root.winfo_screenheight))
    min_width, min_height = MIN_VALID_SCREEN_SIZE
    if width is None or height is None or width < min_width or height < min_height:
        return fallback_size
    return width, height


def fullscreen_geometry(root: Any, fallback_size: tuple[int, int]) -> str:
    width, height = screen_size(root, fallback_size)
    return f"{width}x{height}+0+0"


def apply_kiosk_fullscreen(root: Any, fallback_size: tuple[int, int], *, raise_window: bool = True) -> None:
    """Force a Tk window to cover the active display from the top-left corner."""
    geometry = fullscreen_geometry(root, fallback_size)
    _safe_call(root.geometry, geometry)
    _safe_call(root.update_idletasks)
    _safe_call(root.attributes, "-fullscreen", True)
    _safe_call(root.geometry, geometry)
    if raise_window:
        _safe_call(root.lift)
        _safe_call(root.focus_force)


def prepare_kiosk_window(root: Any, *, windowed: bool, windowed_minsize: tuple[int, int]) -> None:
    """Configure a root window before layout is built."""
    if windowed:
        _safe_call(root.minsize, *windowed_minsize)
        return

    _safe_call(root.withdraw)
    _safe_call(root.minsize, 1, 1)
    apply_kiosk_fullscreen(root, fallback_size=windowed_minsize, raise_window=False)


def show_and_lock_kiosk_window(
    root: Any,
    *,
    windowed: bool,
    fallback_size: tuple[int, int],
    repair_delays_ms: Iterable[int] = FULLSCREEN_REPAIR_DELAYS_MS,
) -> None:
    """Show a fullscreen root and re-apply geometry while the display settles."""
    if windowed:
        return

    _safe_call(root.deiconify)
    apply_kiosk_fullscreen(root, fallback_size=fallback_size)
    for delay_ms in repair_delays_ms:
        _safe_call(
            root.after,
            delay_ms,
            lambda root=root: apply_kiosk_fullscreen(root, fallback_size, raise_window=False),
        )
