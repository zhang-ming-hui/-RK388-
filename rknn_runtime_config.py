#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Shared RKNNLite runtime configuration helpers."""

from __future__ import annotations

import os
from typing import Any


RKNN_CORE_MASK_ENV = "HELMEET_RKNN_CORE_MASK"
DEFAULT_RKNN_CORE_MASK = "core0"


def _normalize_mask_name(value: str) -> str:
    return value.strip().lower().replace("-", "_").replace(",", "_")


def rknn_core_mask_options(rknn_lite_cls: Any) -> dict[str, int]:
    """Return supported RKNNLite core mask aliases for this runtime."""
    candidates = {
        "auto": "NPU_CORE_AUTO",
        "all": "NPU_CORE_ALL",
        "core0": "NPU_CORE_0",
        "0": "NPU_CORE_0",
        "core1": "NPU_CORE_1",
        "1": "NPU_CORE_1",
        "core2": "NPU_CORE_2",
        "2": "NPU_CORE_2",
        "0_1": "NPU_CORE_0_1",
        "core0_1": "NPU_CORE_0_1",
        "0_1_2": "NPU_CORE_0_1_2",
        "core0_1_2": "NPU_CORE_0_1_2",
        "012": "NPU_CORE_0_1_2",
    }
    options: dict[str, int] = {}
    for alias, attr_name in candidates.items():
        if hasattr(rknn_lite_cls, attr_name):
            options[alias] = int(getattr(rknn_lite_cls, attr_name))
    return options


def resolve_rknn_core_mask(
    rknn_lite_cls: Any,
    value: str | int | None = None,
    *,
    default: str = DEFAULT_RKNN_CORE_MASK,
) -> tuple[int, str]:
    """Resolve a user-friendly RKNNLite NPU core mask value.

    The default stays on core0 for compatibility with the existing project.
    Set HELMEET_RKNN_CORE_MASK=auto, 0_1_2, or all when benchmarking NPU
    parallelism on RK3588.
    """
    raw_value = os.getenv(RKNN_CORE_MASK_ENV, default) if value is None else value
    options = rknn_core_mask_options(rknn_lite_cls)

    if isinstance(raw_value, int):
        return raw_value, str(raw_value)

    normalized = _normalize_mask_name(str(raw_value))
    if normalized in options:
        return options[normalized], normalized

    if normalized.isdigit():
        return int(normalized), normalized

    valid = ", ".join(sorted(options))
    raise ValueError(
        f"Unsupported {RKNN_CORE_MASK_ENV}={raw_value!r}; "
        f"valid values: {valid}, or an integer core mask"
    )
