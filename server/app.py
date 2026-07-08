#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import json
import time

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from sqlalchemy.orm import Session
from starlette.datastructures import UploadFile as StarletteUploadFile

from server.config import API_TOKEN, HOST, PORT, SERVER_ROOT, UPLOAD_DIR, ensure_dirs
from server.database import Base, SessionLocal, engine, ensure_sqlite_columns
from server.realtime import hub
from server.schemas import EventOut, GenericEventIn
from server.service import (
    create_event,
    dashboard_event_dict,
    mark_rescue_dispatched,
    recent_devices,
    recent_events,
    rescue_events,
    telemetry_history,
)


ensure_dirs()
Base.metadata.create_all(bind=engine)
ensure_sqlite_columns()

app = FastAPI(title="Helmet Server", version="0.1.0")
templates = Jinja2Templates(directory=str(SERVER_ROOT / "templates"))
app.mount("/media", StaticFiles(directory=str(UPLOAD_DIR)), name="media")


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def require_token(request: Request) -> None:
    if not API_TOKEN:
        return
    token = request.headers.get("Authorization", "").removeprefix("Bearer ").strip()
    if token != API_TOKEN:
        raise HTTPException(status_code=401, detail="invalid token")


def client_ip(request: Request) -> str | None:
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    if request.client is None:
        return None
    return request.client.host


@app.get("/healthz")
def healthz():
    return {"ok": True, "timestamp": int(time.time())}


async def publish_dashboard_refresh(event_type: str, device_id: str | None = None) -> None:
    await hub.broadcast(
        {
            "type": "dashboard_refresh",
            "event_type": event_type,
            "device_id": device_id,
            "timestamp": int(time.time()),
        }
    )


@app.post("/api/upload", response_model=EventOut)
async def upload_legacy(
    request: Request,
    db: Session = Depends(get_db),
):
    require_token(request)
    content_type = request.headers.get("content-type", "")

    if content_type.startswith("application/json"):
        payload = await request.json()
        model = GenericEventIn.model_validate(payload)
        event = create_event(db, model.payload_dict(), client_ip=client_ip(request))
        db.commit()
        await publish_dashboard_refresh(event.event_type, event.device_id)
        return EventOut(
            event_id=event.id,
            timestamp=int(event.timestamp_server.timestamp()),
            device_id=event.device_id,
            event_type=event.event_type,
        )

    if "multipart/form-data" in content_type:
        form = await request.form()
        payload = {key: value for key, value in form.items() if key != "audio"}
        upload = form.get("audio")
        if not isinstance(upload, StarletteUploadFile):
            raise HTTPException(status_code=400, detail="missing audio file")
        event = create_event(db, payload, client_ip=client_ip(request), upload=upload)
        db.commit()
        await publish_dashboard_refresh(event.event_type, event.device_id)
        return EventOut(
            event_id=event.id,
            timestamp=int(event.timestamp_server.timestamp()),
            device_id=event.device_id,
            event_type=event.event_type,
        )

    raise HTTPException(status_code=415, detail="unsupported content type")


@app.post("/api/v1/telemetry", response_model=EventOut)
async def upload_telemetry(
    payload: GenericEventIn,
    request: Request,
    db: Session = Depends(get_db),
):
    require_token(request)
    event = create_event(db, payload.payload_dict(), client_ip=client_ip(request))
    db.commit()
    await publish_dashboard_refresh(event.event_type, event.device_id)
    return EventOut(
        event_id=event.id,
        timestamp=int(event.timestamp_server.timestamp()),
        device_id=event.device_id,
        event_type=event.event_type,
    )


@app.post("/api/v1/events", response_model=EventOut)
async def upload_event(
    payload: GenericEventIn,
    request: Request,
    db: Session = Depends(get_db),
):
    require_token(request)
    event = create_event(db, payload.payload_dict(), client_ip=client_ip(request))
    db.commit()
    await publish_dashboard_refresh(event.event_type, event.device_id)
    return EventOut(
        event_id=event.id,
        timestamp=int(event.timestamp_server.timestamp()),
        device_id=event.device_id,
        event_type=event.event_type,
    )


@app.post("/api/v1/voice-messages")
async def upload_voice_message(
    request: Request,
    audio: UploadFile = File(...),
    device: str | None = Form(default=None),
    device_id: str | None = Form(default=None),
    timestamp: int | None = Form(default=None),
    event_type: str = Form(default="voice_message"),
    message_source: str | None = Form(default=None),
    temp: float | None = Form(default=None),
    humi: float | None = Form(default=None),
    light_lux: float | None = Form(default=None),
    person_count: int | None = Form(default=None),
    person_detected: str | None = Form(default=None),
    person_distance: float | None = Form(default=None),
    fall_detected: str | None = Form(default=None),
    vision_mode: str | None = Form(default=None),
    camera_device: str | None = Form(default=None),
    visible_camera_device: str | None = Form(default=None),
    ir_camera_device: str | None = Form(default=None),
    audio_duration_ms: int | None = Form(default=None),
    latitude: float | None = Form(default=None),
    longitude: float | None = Form(default=None),
    location: str | None = Form(default=None),
    gps_status: str | None = Form(default=None),
    gps_fix_valid: str | None = Form(default=None),
    gps_satellites: int | None = Form(default=None),
    gps_altitude_m: float | None = Form(default=None),
    gps_utc_time: str | None = Form(default=None),
    gps_device: str | None = Form(default=None),
    gps_message: str | None = Form(default=None),
    gps_error: str | None = Form(default=None),
    gps_updated_at: int | None = Form(default=None),
    voice_message: str | None = Form(default=None),
    last_voice_text: str | None = Form(default=None),
    last_assistant_reply: str | None = Form(default=None),
    db: Session = Depends(get_db),
):
    require_token(request)
    payload = {
        "device": device,
        "device_id": device_id,
        "timestamp": timestamp,
        "event_type": event_type,
        "message_source": message_source,
        "temp": temp,
        "humi": humi,
        "light_lux": light_lux,
        "person_count": person_count,
        "person_detected": person_detected,
        "person_distance": person_distance,
        "fall_detected": fall_detected,
        "vision_mode": vision_mode,
        "camera_device": camera_device,
        "visible_camera_device": visible_camera_device,
        "ir_camera_device": ir_camera_device,
        "audio_duration_ms": audio_duration_ms,
        "latitude": latitude,
        "longitude": longitude,
        "location": location,
        "gps_status": gps_status,
        "gps_fix_valid": gps_fix_valid,
        "gps_satellites": gps_satellites,
        "gps_altitude_m": gps_altitude_m,
        "gps_utc_time": gps_utc_time,
        "gps_device": gps_device,
        "gps_message": gps_message,
        "gps_error": gps_error,
        "gps_updated_at": gps_updated_at,
        "voice_message": voice_message,
        "last_voice_text": last_voice_text,
        "last_assistant_reply": last_assistant_reply,
        "contact_server": True,
    }
    payload = {key: value for key, value in payload.items() if value is not None}
    event = create_event(
        db,
        payload,
        client_ip=client_ip(request),
        upload=audio,
        media_duration_ms=audio_duration_ms,
    )
    db.commit()
    await publish_dashboard_refresh(event.event_type, event.device_id)
    return {
        "ok": True,
        "message_id": f"vm_{event.id}",
        "event_id": event.id,
        "received_at": int(event.timestamp_server.timestamp()),
        "device_id": event.device_id,
    }


@app.get("/api/v1/dashboard/events")
def api_dashboard_events(request: Request, db: Session = Depends(get_db)):
    require_token(request)
    events = recent_events(db, limit=100)
    return JSONResponse([dashboard_event_dict(event) for event in events])


@app.get("/api/v1/dashboard/overview")
def api_dashboard_overview(request: Request, db: Session = Depends(get_db)):
    require_token(request)
    devices = recent_devices(db, limit=50)
    rescue_list = rescue_events(db, limit=30)
    history = telemetry_history(db, limit=120)
    events = recent_events(db, limit=30)
    rescue_cards = []
    for event in rescue_list:
        payload = json.loads(event.payload_json)
        rescue_cards.append(
            {
                "id": event.id,
                "device_id": event.device_id,
                "event_type": event.event_type,
                "timestamp_server": event.timestamp_server.isoformat(),
                "rescue_status": event.rescue_status or "pending",
                "rescue_assignee": event.rescue_assignee,
                "payload": payload,
            }
        )
    return {
        "devices": [
            {
                "device_id": device.device_id,
                "last_seen_at": device.last_seen_at.isoformat() if device.last_seen_at else None,
                "latest_temp": device.latest_temp,
                "latest_humi": device.latest_humi,
                "latest_person_count": device.latest_person_count,
                "latest_person_distance": device.latest_person_distance,
                "latest_fall_detected": device.latest_fall_detected,
                "latest_rescue_pending": device.latest_rescue_pending,
                "latest_vision_mode": device.latest_vision_mode,
                "latest_light_lux": device.latest_light_lux,
                "latest_gps_status": device.latest_gps_status,
                "latest_latitude": device.latest_latitude,
                "latest_longitude": device.latest_longitude,
                "latest_gps_altitude_m": device.latest_gps_altitude_m,
                "latest_gps_satellites": device.latest_gps_satellites,
                "latest_gps_utc_time": device.latest_gps_utc_time,
                "latest_gps_device": device.latest_gps_device,
                "latest_last_voice_text": device.latest_last_voice_text,
                "latest_last_assistant_reply": device.latest_last_assistant_reply,
                "latest_status_summary": device.latest_status_summary,
            }
            for device in devices
        ],
        "rescue_events": rescue_cards,
        "recent_events": [dashboard_event_dict(event) for event in events],
        "telemetry_history": history,
    }


@app.post("/api/v1/rescue/{event_id}/dispatch")
async def dispatch_rescue(
    event_id: int,
    request: Request,
    assignee: str | None = Form(default=None),
    db: Session = Depends(get_db),
):
    require_token(request)
    event = mark_rescue_dispatched(db, event_id, assignee=assignee)
    if event is None:
        raise HTTPException(status_code=404, detail="event not found")
    db.commit()
    await publish_dashboard_refresh(event.event_type, event.device_id)
    return {
        "ok": True,
        "event_id": event.id,
        "rescue_status": event.rescue_status,
        "rescue_assignee": event.rescue_assignee,
    }


@app.websocket("/ws/dashboard")
async def websocket_dashboard(websocket: WebSocket):
    await hub.connect(websocket)
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        await hub.disconnect(websocket)
    except Exception:
        await hub.disconnect(websocket)


@app.get("/", response_class=HTMLResponse)
def dashboard(request: Request, db: Session = Depends(get_db)):
    devices = recent_devices(db, limit=20)
    rescue_list = rescue_events(db, limit=20)
    history = telemetry_history(db, limit=120)
    rescue_cards = []
    for event in rescue_list:
        rescue_cards.append(
            {
                "id": event.id,
                "device_id": event.device_id,
                "event_type": event.event_type,
                "timestamp_server": event.timestamp_server.strftime("%Y-%m-%d %H:%M:%S"),
                "payload": json.loads(event.payload_json),
                "rescue_status": event.rescue_status or "pending",
                "rescue_assignee": event.rescue_assignee,
            }
        )
    return templates.TemplateResponse(
        request,
        "dashboard.html",
        {
            "devices": devices,
            "rescue_events": rescue_cards,
            "telemetry_history": history,
        },
    )


@app.get("/messages", response_class=HTMLResponse)
def messages_page(request: Request):
    return templates.TemplateResponse(request, "messages.html", {})

def run() -> None:
    import uvicorn

    uvicorn.run("server.app:app", host=HOST, port=PORT, reload=False)


if __name__ == "__main__":
    run()
