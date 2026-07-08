#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

from contextlib import contextmanager

from sqlalchemy import text
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, declarative_base, sessionmaker

from server.config import DB_PATH, ensure_dirs


ensure_dirs()

engine = create_engine(f"sqlite:///{DB_PATH}", future=True, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)
Base = declarative_base()


def ensure_sqlite_columns() -> None:
    statements = [
        "ALTER TABLE devices ADD COLUMN latest_temp VARCHAR(32)",
        "ALTER TABLE devices ADD COLUMN latest_humi VARCHAR(32)",
        "ALTER TABLE devices ADD COLUMN latest_person_count INTEGER",
        "ALTER TABLE devices ADD COLUMN latest_person_distance VARCHAR(32)",
        "ALTER TABLE devices ADD COLUMN latest_fall_detected BOOLEAN",
        "ALTER TABLE devices ADD COLUMN latest_rescue_pending BOOLEAN",
        "ALTER TABLE devices ADD COLUMN latest_vision_mode VARCHAR(32)",
        "ALTER TABLE devices ADD COLUMN latest_light_lux VARCHAR(32)",
        "ALTER TABLE devices ADD COLUMN latest_gps_status VARCHAR(32)",
        "ALTER TABLE devices ADD COLUMN latest_latitude VARCHAR(32)",
        "ALTER TABLE devices ADD COLUMN latest_longitude VARCHAR(32)",
        "ALTER TABLE devices ADD COLUMN latest_gps_altitude_m VARCHAR(32)",
        "ALTER TABLE devices ADD COLUMN latest_gps_satellites INTEGER",
        "ALTER TABLE devices ADD COLUMN latest_gps_utc_time VARCHAR(64)",
        "ALTER TABLE devices ADD COLUMN latest_gps_device VARCHAR(128)",
        "ALTER TABLE devices ADD COLUMN latest_last_voice_text VARCHAR(255)",
        "ALTER TABLE devices ADD COLUMN latest_last_assistant_reply VARCHAR(255)",
        "ALTER TABLE devices ADD COLUMN latest_status_summary VARCHAR(255)",
        "ALTER TABLE events ADD COLUMN rescue_status VARCHAR(32)",
        "ALTER TABLE events ADD COLUMN rescue_assignee VARCHAR(128)",
        "ALTER TABLE events ADD COLUMN rescue_updated_at DATETIME",
    ]
    with engine.begin() as conn:
        for statement in statements:
            try:
                conn.execute(text(statement))
            except Exception:
                continue


@contextmanager
def session_scope():
    session: Session = SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
