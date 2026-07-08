#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class GenericEventIn(BaseModel):
    model_config = ConfigDict(extra="allow")

    device: str | None = None
    device_id: str | None = None
    timestamp: int | None = None
    event_type: str = Field(default="telemetry")

    def normalized_device_id(self) -> str:
        return self.device_id or self.device or "unknown-device"

    def payload_dict(self) -> dict[str, Any]:
        return self.model_dump(exclude_none=True)


class EventOut(BaseModel):
    ok: bool = True
    event_id: int
    timestamp: int
    device_id: str
    event_type: str


class DashboardEvent(BaseModel):
    id: int
    device_id: str
    event_type: str
    timestamp_server: str
    has_media: bool
    payload: dict[str, Any]
