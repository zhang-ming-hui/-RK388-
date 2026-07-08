#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

from datetime import datetime

from sqlalchemy import Boolean, DateTime, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from server.database import Base


class Device(Base):
    __tablename__ = "devices"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    device_id: Mapped[str] = mapped_column(String(128), unique=True, index=True)
    last_seen_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    last_ip: Mapped[str | None] = mapped_column(String(64), nullable=True)
    last_event_type: Mapped[str | None] = mapped_column(String(64), nullable=True)
    online: Mapped[bool] = mapped_column(Boolean, default=True)
    latest_temp: Mapped[str | None] = mapped_column(String(32), nullable=True)
    latest_humi: Mapped[str | None] = mapped_column(String(32), nullable=True)
    latest_person_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    latest_person_distance: Mapped[str | None] = mapped_column(String(32), nullable=True)
    latest_fall_detected: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    latest_rescue_pending: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    latest_vision_mode: Mapped[str | None] = mapped_column(String(32), nullable=True)
    latest_light_lux: Mapped[str | None] = mapped_column(String(32), nullable=True)
    latest_gps_status: Mapped[str | None] = mapped_column(String(32), nullable=True)
    latest_latitude: Mapped[str | None] = mapped_column(String(32), nullable=True)
    latest_longitude: Mapped[str | None] = mapped_column(String(32), nullable=True)
    latest_gps_altitude_m: Mapped[str | None] = mapped_column(String(32), nullable=True)
    latest_gps_satellites: Mapped[int | None] = mapped_column(Integer, nullable=True)
    latest_gps_utc_time: Mapped[str | None] = mapped_column(String(64), nullable=True)
    latest_gps_device: Mapped[str | None] = mapped_column(String(128), nullable=True)
    latest_last_voice_text: Mapped[str | None] = mapped_column(String(255), nullable=True)
    latest_last_assistant_reply: Mapped[str | None] = mapped_column(String(255), nullable=True)
    latest_status_summary: Mapped[str | None] = mapped_column(String(255), nullable=True)

    events: Mapped[list["Event"]] = relationship(back_populates="device")


class Event(Base):
    __tablename__ = "events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    device_id: Mapped[str] = mapped_column(String(128), index=True)
    event_type: Mapped[str] = mapped_column(String(64), index=True)
    timestamp_device: Mapped[int | None] = mapped_column(Integer, nullable=True)
    timestamp_server: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, index=True)
    payload_json: Mapped[str] = mapped_column(Text)
    has_media: Mapped[bool] = mapped_column(Boolean, default=False)
    media_content_type: Mapped[str | None] = mapped_column(String(64), nullable=True)
    media_duration_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    rescue_status: Mapped[str | None] = mapped_column(String(32), nullable=True)
    rescue_assignee: Mapped[str | None] = mapped_column(String(128), nullable=True)
    rescue_updated_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)

    device_ref_id: Mapped[int | None] = mapped_column(ForeignKey("devices.id"), nullable=True)
    device: Mapped[Device | None] = relationship(back_populates="events")
    media_files: Mapped[list["MediaFile"]] = relationship(back_populates="event")


class MediaFile(Base):
    __tablename__ = "media_files"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    event_id: Mapped[int] = mapped_column(ForeignKey("events.id"), index=True)
    file_path: Mapped[str] = mapped_column(String(512))
    original_name: Mapped[str | None] = mapped_column(String(255), nullable=True)
    content_type: Mapped[str | None] = mapped_column(String(64), nullable=True)
    size_bytes: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, index=True)

    event: Mapped[Event] = relationship(back_populates="media_files")
