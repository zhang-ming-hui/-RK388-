#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import json
import shutil
import time
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from fastapi import UploadFile
from sqlalchemy import select
from sqlalchemy.orm import Session

from server.config import UPLOAD_DIR, ensure_dirs
from server.models import Device, Event, MediaFile


ensure_dirs()


def _server_now() -> datetime:
    return datetime.utcnow()


def _normalize_device_id(payload: dict[str, Any]) -> str:
    return str(payload.get("device_id") or payload.get("device") or "unknown-device")


def _first_present(payload: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        value = payload.get(key)
        if value not in (None, ""):
            return value
    return None


def _short_text(value: Any, max_chars: int = 255) -> str | None:
    if value in (None, ""):
        return None
    text = str(value).strip()
    if not text:
        return None
    return text[:max_chars]


def _optional_int(value: Any) -> int | None:
    if value in (None, ""):
        return None
    try:
        return int(float(value))
    except Exception:
        return None


def upsert_device(session: Session, payload: dict[str, Any], client_ip: str | None = None) -> Device:
    device_id = _normalize_device_id(payload)
    device = session.execute(select(Device).where(Device.device_id == device_id)).scalar_one_or_none()
    if device is None:
        device = Device(device_id=device_id)
        session.add(device)
        session.flush()
    device.last_seen_at = _server_now()
    device.last_ip = client_ip
    device.last_event_type = str(payload.get("event_type") or "telemetry")
    device.online = True
    if payload.get("temp") is not None:
        device.latest_temp = str(payload.get("temp"))
    if payload.get("humi") is not None:
        device.latest_humi = str(payload.get("humi"))
    if payload.get("person_count") is not None:
        try:
            device.latest_person_count = int(payload.get("person_count"))
        except Exception:
            pass
    if payload.get("person_distance") is not None:
        device.latest_person_distance = str(payload.get("person_distance"))
    if payload.get("fall_detected") is not None:
        device.latest_fall_detected = _as_bool(payload.get("fall_detected"))
    if payload.get("rescue_pending") is not None:
        device.latest_rescue_pending = _as_bool(payload.get("rescue_pending"))
    if payload.get("vision_mode") is not None:
        device.latest_vision_mode = str(payload.get("vision_mode"))
    if payload.get("light_lux") is not None:
        device.latest_light_lux = str(payload.get("light_lux"))
    latitude = _first_present(payload, "latitude", "gps_latitude")
    longitude = _first_present(payload, "longitude", "gps_longitude")
    if latitude is not None:
        device.latest_latitude = str(latitude)
    if longitude is not None:
        device.latest_longitude = str(longitude)
    if payload.get("gps_status") is not None:
        device.latest_gps_status = str(payload.get("gps_status"))
    if payload.get("gps_altitude_m") is not None:
        device.latest_gps_altitude_m = str(payload.get("gps_altitude_m"))
    if payload.get("gps_satellites") is not None:
        try:
            device.latest_gps_satellites = int(payload.get("gps_satellites"))
        except Exception:
            pass
    if payload.get("gps_utc_time") is not None:
        device.latest_gps_utc_time = str(payload.get("gps_utc_time"))
    if payload.get("gps_device") is not None:
        device.latest_gps_device = str(payload.get("gps_device"))
    voice_text = _short_text(_first_present(payload, "last_voice_text", "voice_text", "voice_message"))
    assistant_reply = _short_text(payload.get("last_assistant_reply"))
    if voice_text is not None:
        device.latest_last_voice_text = voice_text
    if assistant_reply is not None:
        device.latest_last_assistant_reply = assistant_reply
    device.latest_status_summary = build_device_status_summary(payload)
    return device


def create_event(
    session: Session,
    payload: dict[str, Any],
    *,
    client_ip: str | None = None,
    upload: UploadFile | None = None,
    media_duration_ms: int | None = None,
) -> Event:
    device = upsert_device(session, payload, client_ip=client_ip)
    event_media_duration_ms = _optional_int(media_duration_ms)
    if event_media_duration_ms is None:
        event_media_duration_ms = _optional_int(payload.get("audio_duration_ms"))
    event = Event(
        device_id=device.device_id,
        event_type=str(payload.get("event_type") or "telemetry"),
        timestamp_device=int(payload["timestamp"]) if payload.get("timestamp") is not None else None,
        timestamp_server=_server_now(),
        payload_json=json.dumps(payload, ensure_ascii=False),
        has_media=upload is not None,
        media_content_type=upload.content_type if upload is not None else None,
        media_duration_ms=event_media_duration_ms,
        rescue_status=default_rescue_status(payload),
        device_ref_id=device.id,
    )
    session.add(event)
    session.flush()

    if upload is not None:
        _store_upload(session, event, upload)

    return event


def _store_upload(session: Session, event: Event, upload: UploadFile) -> MediaFile:
    suffix = Path(upload.filename or "audio.wav").suffix or ".bin"
    event_dir = UPLOAD_DIR / event.device_id
    event_dir.mkdir(parents=True, exist_ok=True)
    stored_name = f"{int(time.time())}_{event.id}_{uuid4().hex[:8]}{suffix}"
    target = event_dir / stored_name

    with target.open("wb") as output:
        shutil.copyfileobj(upload.file, output)

    media = MediaFile(
        event_id=event.id,
        file_path=str(target),
        original_name=upload.filename,
        content_type=upload.content_type,
        size_bytes=target.stat().st_size if target.exists() else None,
    )
    session.add(media)
    session.flush()
    return media


def event_media_url(event: Event, upload_dir: Path | None = None) -> str | None:
    if not event.media_files:
        return None
    base_dir = upload_dir or UPLOAD_DIR
    media_path = Path(event.media_files[0].file_path)
    try:
        return f"/media/{media_path.relative_to(base_dir).as_posix()}"
    except Exception:
        return None


def dashboard_event_dict(event: Event, upload_dir: Path | None = None) -> dict[str, Any]:
    return {
        "id": event.id,
        "device_id": event.device_id,
        "event_type": event.event_type,
        "timestamp_server": event.timestamp_server.isoformat(),
        "has_media": event.has_media,
        "media_url": event_media_url(event, upload_dir=upload_dir),
        "media_content_type": event.media_content_type,
        "media_duration_ms": event.media_duration_ms,
        "payload": json.loads(event.payload_json),
    }


def recent_events(session: Session, limit: int = 100) -> list[Event]:
    stmt = select(Event).order_by(Event.timestamp_server.desc()).limit(limit)
    return list(session.execute(stmt).scalars().all())


def recent_devices(session: Session, limit: int = 50) -> list[Device]:
    stmt = select(Device).order_by(Device.last_seen_at.desc()).limit(limit)
    return list(session.execute(stmt).scalars().all())


def telemetry_history(session: Session, device_id: str | None = None, limit: int = 120) -> list[dict[str, Any]]:
    # SQLite 上先取最近事件再在 Python 里过滤，避免依赖 JSON SQL 扩展。
    stmt = select(Event).order_by(Event.timestamp_server.desc()).limit(max(limit * 4, 200))
    events = list(session.execute(stmt).scalars().all())
    result: list[dict[str, Any]] = []

    for event in reversed(events):
        payload = json.loads(event.payload_json)
        payload_device_id = _normalize_device_id(payload)
        if device_id and payload_device_id != device_id:
            continue
        if payload.get("temp") is None or payload.get("humi") is None:
            continue
        try:
            temp = float(payload.get("temp"))
            humi = float(payload.get("humi"))
        except Exception:
            continue
        result.append(
            {
                "device_id": payload_device_id,
                "timestamp_server": event.timestamp_server.isoformat(),
                "timestamp_label": event.timestamp_server.strftime("%H:%M:%S"),
                "temp": temp,
                "humi": humi,
                "event_type": event.event_type,
            }
        )

    return result[-limit:]


def rescue_events(session: Session, limit: int = 50) -> list[Event]:
    stmt = (
        select(Event)
        .where(Event.event_type.in_(["rescue_request", "fall_detected"]))
        .order_by(Event.timestamp_server.desc())
        .limit(limit)
    )
    return list(session.execute(stmt).scalars().all())


def mark_rescue_dispatched(session: Session, event_id: int, assignee: str | None = None) -> Event | None:
    event = session.get(Event, event_id)
    if event is None:
        return None
    event.rescue_status = "dispatched"
    event.rescue_assignee = assignee or "hq"
    event.rescue_updated_at = _server_now()
    payload = json.loads(event.payload_json)
    payload["dispatch_status"] = "dispatched"
    payload["dispatch_assignee"] = event.rescue_assignee
    payload["dispatch_updated_at"] = event.rescue_updated_at.isoformat()
    event.payload_json = json.dumps(payload, ensure_ascii=False)
    session.flush()
    return event


def build_device_status_summary(payload: dict[str, Any]) -> str:
    person_count = payload.get("person_count")
    fall_detected = _as_bool(payload.get("fall_detected"))
    rescue_pending = _as_bool(payload.get("rescue_pending"))
    gps_status = payload.get("gps_status")
    if rescue_pending:
        return "等待确认救援"
    if fall_detected:
        return "检测到摔倒"
    if person_count not in (None, "", 0, "0"):
        return f"前方{person_count}人"
    if gps_status == "fix":
        return "定位正常"
    return "运行中"


def default_rescue_status(payload: dict[str, Any]) -> str | None:
    event_type = str(payload.get("event_type") or "")
    if event_type == "rescue_request":
        return "pending"
    return None


def _as_bool(value: Any) -> bool | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "on"}:
        return True
    if text in {"0", "false", "no", "off"}:
        return False
    return None
