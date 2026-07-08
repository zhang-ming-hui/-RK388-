import json
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

try:
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
except ModuleNotFoundError:
    create_engine = None
    sessionmaker = None
    SERVER_IMPORT_ERROR = "sqlalchemy is not installed in this Python environment"
else:
    SERVER_IMPORT_ERROR = ""


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if create_engine is not None:
    try:
        from server.database import Base
        from server.service import create_event, dashboard_event_dict, telemetry_history
    except ModuleNotFoundError as exc:
        SERVER_IMPORT_ERROR = str(exc)
        create_engine = None


@unittest.skipIf(create_engine is None, SERVER_IMPORT_ERROR)
class ServerServiceGpsTelemetryTests(unittest.TestCase):
    def setUp(self):
        engine = create_engine("sqlite:///:memory:", future=True)
        Base.metadata.create_all(bind=engine)
        self.Session = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)

    def test_create_event_updates_device_latest_gps_state(self):
        with self.Session() as session:
            event = create_event(
                session,
                {
                    "device": "helmet-test-01",
                    "device_id": "helmet-test-01",
                    "timestamp": 1770000000,
                    "event_type": "telemetry",
                    "temp": 31.2,
                    "humi": 48.5,
                    "light_lux": 120.5,
                    "latitude": 39.98539,
                    "longitude": 116.32613,
                    "gps_status": "fix",
                    "gps_satellites": 8,
                    "gps_altitude_m": 55.2,
                    "gps_utc_time": "2026-07-04T08:23:10+00:00",
                    "gps_device": "/dev/gps0",
                    "last_voice_text": "联系总部，二楼需要支援",
                    "last_assistant_reply": "已转发给服务器。",
                },
                client_ip="127.0.0.1",
            )

            device = event.device
            self.assertEqual(device.device_id, "helmet-test-01")
            self.assertEqual(device.latest_temp, "31.2")
            self.assertEqual(device.latest_humi, "48.5")
            self.assertEqual(device.latest_light_lux, "120.5")
            self.assertEqual(device.latest_latitude, "39.98539")
            self.assertEqual(device.latest_longitude, "116.32613")
            self.assertEqual(device.latest_gps_status, "fix")
            self.assertEqual(device.latest_gps_satellites, 8)
            self.assertEqual(device.latest_gps_altitude_m, "55.2")
            self.assertEqual(device.latest_gps_utc_time, "2026-07-04T08:23:10+00:00")
            self.assertEqual(device.latest_gps_device, "/dev/gps0")
            self.assertEqual(device.latest_last_voice_text, "联系总部，二楼需要支援")
            self.assertEqual(device.latest_last_assistant_reply, "已转发给服务器。")
            self.assertEqual(device.latest_status_summary, "定位正常")
            self.assertEqual(json.loads(event.payload_json)["latitude"], 39.98539)

    def test_telemetry_history_keeps_existing_temp_humi_chart_contract(self):
        with self.Session() as session:
            create_event(
                session,
                {
                    "device_id": "helmet-test-01",
                    "event_type": "telemetry",
                    "temp": 31.2,
                    "humi": 48.5,
                    "latitude": 39.98539,
                    "longitude": 116.32613,
                },
            )

            history = telemetry_history(session)

        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]["device_id"], "helmet-test-01")
        self.assertEqual(history[0]["temp"], 31.2)
        self.assertEqual(history[0]["humi"], 48.5)

    def test_dashboard_event_dict_exposes_voice_media_for_headquarters_page(self):
        class DummyUpload:
            filename = "hq-call.wav"
            content_type = "audio/wav"

            def __init__(self):
                self.file = io.BytesIO(b"RIFF\x24\x00\x00\x00WAVEfmt ")

        with tempfile.TemporaryDirectory() as temp_dir, mock.patch("server.service.UPLOAD_DIR", Path(temp_dir)):
            with self.Session() as session:
                event = create_event(
                    session,
                    {
                        "device": "helmet-test-01",
                        "device_id": "helmet-test-01",
                        "timestamp": 1770000100,
                        "event_type": "voice_message",
                        "message_source": "touch_press_hold_audio",
                        "audio_duration_ms": 2300,
                        "temp": 32.1,
                        "humi": 44.8,
                        "latitude": 39.98539,
                        "longitude": 116.32613,
                        "gps_status": "fix",
                        "contact_server": True,
                    },
                    upload=DummyUpload(),
                )
                view = dashboard_event_dict(event, upload_dir=Path(temp_dir))

        self.assertEqual(view["device_id"], "helmet-test-01")
        self.assertEqual(view["event_type"], "voice_message")
        self.assertTrue(view["has_media"])
        self.assertEqual(view["media_content_type"], "audio/wav")
        self.assertEqual(view["media_duration_ms"], 2300)
        self.assertIn("/media/helmet-test-01/", view["media_url"])
        self.assertTrue(view["media_url"].endswith(".wav"))
        self.assertEqual(view["payload"]["message_source"], "touch_press_hold_audio")
        self.assertEqual(view["payload"]["audio_duration_ms"], 2300)
        self.assertEqual(view["payload"]["gps_status"], "fix")


if __name__ == "__main__":
    unittest.main()
