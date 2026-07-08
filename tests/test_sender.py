import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import sender


class SenderPayloadTests(unittest.TestCase):
    def test_build_payload_keeps_legacy_fields_and_adds_schema_fields(self):
        with mock.patch.object(sender, "DEVICE_ID", "helmet-test-01"), mock.patch.object(
            sender.time, "time", return_value=1770000000
        ):
            payload = sender.build_payload(36.66, 58.24)

        self.assertEqual(payload["temp"], 36.7)
        self.assertEqual(payload["humi"], 58.2)
        self.assertEqual(payload["device"], "helmet-test-01")
        self.assertEqual(payload["device_id"], "helmet-test-01")
        self.assertEqual(payload["timestamp"], 1770000000)
        self.assertEqual(payload["event_type"], "telemetry")
        self.assertEqual(payload["status"], "ok")

    def test_build_payload_extra_can_override_default_fields(self):
        with mock.patch.object(sender, "DEVICE_ID", "helmet-test-01"), mock.patch.object(
            sender.time, "time", return_value=1770000000
        ):
            payload = sender.build_payload(
                10,
                20,
                extra={
                    "event_type": "fall",
                    "status": "warning",
                    "device_id": "override-device",
                    "custom": "value",
                },
            )

        self.assertEqual(payload["temp"], 10.0)
        self.assertEqual(payload["humi"], 20.0)
        self.assertEqual(payload["device"], "helmet-test-01")
        self.assertEqual(payload["device_id"], "override-device")
        self.assertEqual(payload["event_type"], "fall")
        self.assertEqual(payload["status"], "warning")
        self.assertEqual(payload["custom"], "value")

    def test_build_payload_accepts_gps_extension_fields(self):
        with mock.patch.object(sender, "DEVICE_ID", "helmet-test-01"), mock.patch.object(
            sender.time, "time", return_value=1770000000
        ):
            payload = sender.build_payload(
                31.2,
                48.5,
                extra={
                    "latitude": 39.98539,
                    "longitude": 116.32613,
                    "gps_status": "fix",
                    "gps_satellites": 8,
                },
            )

        self.assertEqual(payload["device"], "helmet-test-01")
        self.assertEqual(payload["temp"], 31.2)
        self.assertEqual(payload["humi"], 48.5)
        self.assertEqual(payload["latitude"], 39.98539)
        self.assertEqual(payload["longitude"], 116.32613)
        self.assertEqual(payload["gps_status"], "fix")
        self.assertEqual(payload["gps_satellites"], 8)

    def test_build_auth_headers_empty_token(self):
        with mock.patch.object(sender, "SERVER_API_TOKEN", ""):
            self.assertEqual(sender.build_auth_headers(), {})

        self.assertEqual(sender.build_auth_headers(token=""), {})
        self.assertEqual(sender.build_auth_headers(token="   "), {})

    def test_build_auth_headers_with_token(self):
        self.assertEqual(
            sender.build_auth_headers(token="  secret-token  "),
            {"Authorization": "Bearer secret-token"},
        )

        with mock.patch.object(sender, "SERVER_API_TOKEN", "env-token"):
            self.assertEqual(
                sender.build_auth_headers(),
                {"Authorization": "Bearer env-token"},
            )

    def test_default_voice_server_url_keeps_legacy_upload_endpoint(self):
        self.assertEqual(
            sender.default_voice_server_url("http://127.0.0.1:5000/api/upload"),
            "http://127.0.0.1:5000/api/upload",
        )

    def test_default_voice_server_url_uses_standard_voice_endpoint_with_standard_telemetry(self):
        self.assertEqual(
            sender.default_voice_server_url("http://127.0.0.1:5000/api/v1/telemetry"),
            "http://127.0.0.1:5000/api/v1/voice-messages",
        )
        self.assertEqual(
            sender.default_voice_server_url("http://127.0.0.1:5000/api/v1/events"),
            "http://127.0.0.1:5000/api/v1/voice-messages",
        )

    def test_send_audio_message_uses_voice_server_url(self):
        class DummyResponse:
            status_code = 200

        with tempfile.NamedTemporaryFile(suffix=".wav") as audio_file:
            audio_file.write(b"RIFF\x24\x00\x00\x00WAVEfmt ")
            audio_file.flush()
            with mock.patch.object(sender, "VOICE_SERVER_URL", "http://server.local/api/v1/voice-messages"), mock.patch(
                "sender.requests.post", return_value=DummyResponse()
            ) as post:
                ok = sender.send_audio_message(
                    audio_file.name,
                    payload={
                        "device_id": "helmet-test-01",
                        "event_type": "voice_message",
                        "audio_duration_ms": 2300,
                    },
                    verbose=False,
                )

        self.assertTrue(ok)
        self.assertEqual(post.call_args.args[0], "http://server.local/api/v1/voice-messages")
        self.assertEqual(post.call_args.kwargs["data"]["event_type"], "voice_message")
        self.assertEqual(post.call_args.kwargs["data"]["audio_duration_ms"], "2300")


if __name__ == "__main__":
    unittest.main()
