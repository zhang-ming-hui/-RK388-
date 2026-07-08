import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from helmet_ui import (
    format_hardware_selftest_tip,
    format_light_lux,
    format_person_alert_button_label,
    format_vision_mode_label,
    is_hardware_selftest_message,
    should_show_low_light_tip,
)
from helmet_ui import gps_display_values


class HelmetUiGpsDisplayTests(unittest.TestCase):
    def test_gps_display_reports_module_failure(self):
        values = gps_display_values({"gps_status": "failed"})

        self.assertEqual(values["status"], "定位模块启用失败")
        self.assertEqual(values["latitude"], "--")
        self.assertEqual(values["longitude"], "--")

    def test_gps_display_reports_no_satellite_signal(self):
        values = gps_display_values({"gps_status": "no_signal"})

        self.assertEqual(values["status"], "未检测到卫星信号")
        self.assertEqual(values["altitude"], "--")
        self.assertEqual(values["utc_time"], "--")

    def test_gps_display_reports_valid_fix_fields(self):
        values = gps_display_values(
            {
                "gps_status": "fix",
                "gps_latitude": 39.98539,
                "gps_longitude": 116.32613,
                "gps_altitude_m": 55.2,
                "gps_utc_time": "2026-07-04T08:23:10+00:00",
            }
        )

        self.assertEqual(values["status"], "定位正常")
        self.assertEqual(values["latitude"], "39.9853900")
        self.assertEqual(values["longitude"], "116.3261300")
        self.assertEqual(values["altitude"], "55.2 m")
        self.assertEqual(values["utc_time"], "2026-07-04T08:23:10+00:00")

    def test_gps_display_rejects_raw_nmea_time(self):
        values = gps_display_values(
            {
                "gps_status": "fix",
                "gps_latitude": 39.98539,
                "gps_longitude": 116.32613,
                "gps_utc_time": "154300.000",
            }
        )

        self.assertEqual(values["utc_time"], "--")


class HelmetUiLightDisplayTests(unittest.TestCase):
    def test_format_vision_mode_label_includes_dual_mode(self):
        self.assertEqual(format_vision_mode_label("visible"), "可见光")
        self.assertEqual(format_vision_mode_label("ir"), "红外")
        self.assertEqual(format_vision_mode_label("dual"), "可见光+红外")

    def test_format_person_alert_button_label(self):
        self.assertEqual(format_person_alert_button_label("voice"), "人员语音提醒：开")
        self.assertEqual(format_person_alert_button_label("off"), "人员语音提醒：关")
        self.assertEqual(format_person_alert_button_label(None), "人员语音提醒：关")

    def test_format_hardware_selftest_tip_reports_running(self):
        tip = format_hardware_selftest_tip({"hardware_selftest_running": True})

        self.assertIn("硬件自检中", tip)
        self.assertIn("ATGM336H", tip)

    def test_format_hardware_selftest_tip_lists_failures(self):
        tip = format_hardware_selftest_tip(
            {
                "hardware_selftest_failures": [
                    {"id": "visible_camera", "label": "可见光摄像头", "detail": "无法读取有效画面"},
                    {"id": "gy30", "label": "GY-30", "detail": "未响应"},
                ]
            }
        )

        self.assertIn("可见光摄像头工作不正常", tip)
        self.assertIn("GY-30工作不正常", tip)

    def test_format_hardware_selftest_tip_reports_passed_results(self):
        tip = format_hardware_selftest_tip(
            {
                "hardware_selftest_running": False,
                "hardware_selftest_results": [{"ok": True} for _ in range(6)],
                "hardware_selftest_failures": [],
            }
        )

        self.assertEqual(tip, "硬件自检通过：6个模块工作正常。")

    def test_is_hardware_selftest_message(self):
        self.assertTrue(is_hardware_selftest_message("硬件自检异常：\nGY-30工作不正常"))
        self.assertTrue(is_hardware_selftest_message("硬件自检通过：6个模块工作正常。"))
        self.assertFalse(is_hardware_selftest_message("前方检测到1人，最近约 3 米。"))

    def test_format_light_lux(self):
        self.assertEqual(format_light_lux(168.333), "168.3 lux")
        self.assertEqual(format_light_lux(None), "-- lux")
        self.assertEqual(format_light_lux("bad"), "-- lux")

    def test_low_light_tip_only_in_visible_mode(self):
        self.assertTrue(
            should_show_low_light_tip(
                {
                    "vision_mode": "visible",
                    "latest_light_lux": 49.9,
                },
                threshold=50,
            )
        )
        self.assertFalse(
            should_show_low_light_tip(
                {
                    "vision_mode": "ir",
                    "latest_light_lux": 10,
                },
                threshold=50,
            )
        )
        self.assertFalse(
            should_show_low_light_tip(
                {
                    "vision_mode": "dual",
                    "latest_light_lux": 10,
                },
                threshold=50,
            )
        )
        self.assertFalse(
            should_show_low_light_tip(
                {
                    "vision_mode": "visible",
                    "latest_light_lux": 50,
                },
                threshold=50,
            )
        )


if __name__ == "__main__":
    unittest.main()
