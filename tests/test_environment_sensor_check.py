import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import environment_sensor_check


class EnvironmentSensorCheckTests(unittest.TestCase):
    def test_run_environment_sensor_checks_labels_three_sensor_types(self):
        def ok_result(check_id, label, detail):
            return {"id": check_id, "label": label, "ok": True, "detail": detail, "data": {}}

        original_checks = environment_sensor_check.SENSOR_CHECKS
        try:
            environment_sensor_check.SENSOR_CHECKS = (
                ("sht3x", "温湿度传感器", lambda: ok_result("sht3x", "SHT3X-DIS", "temp=25.0C humi=50.0%")),
                ("gy30", "光照传感器", lambda: ok_result("gy30", "GY-30", "lux=120.0")),
                ("mpu6050", "运动传感器", lambda: ok_result("mpu6050", "MPU6050", "WHO_AM_I=0x68")),
            )

            results = environment_sensor_check.run_environment_sensor_checks()
        finally:
            environment_sensor_check.SENSOR_CHECKS = original_checks

        self.assertEqual([result["display_label"] for result in results], ["温湿度传感器", "光照传感器", "运动传感器"])
        self.assertTrue(all(result["ok"] for result in results))

    def test_format_result_line_includes_display_label_chip_label_and_status(self):
        line = environment_sensor_check.format_result_line(
            {
                "display_label": "光照传感器",
                "label": "GY-30",
                "ok": False,
                "detail": "未响应",
            }
        )

        self.assertEqual(line, "[异常] 光照传感器（GY-30）: 未响应")


if __name__ == "__main__":
    unittest.main()
