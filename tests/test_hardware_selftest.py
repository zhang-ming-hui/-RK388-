import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import hardware_selftest


class HardwareSelftestGpsTests(unittest.TestCase):
    def test_probe_atgm336h_uses_configured_device_and_baud(self):
        with (
            patch.object(hardware_selftest.gps_sensor, "resolve_device", return_value="/dev/gps0") as resolve_device,
            patch.object(hardware_selftest.gps_sensor, "open_serial", return_value=123) as open_serial,
            patch.object(hardware_selftest.gps_sensor, "read_nmea_lines", return_value=iter(["$GNRMC,ok"])),
            patch.object(hardware_selftest.gps_sensor, "is_gps_nmea_sentence", return_value=True),
            patch.object(hardware_selftest.gps_sensor, "parse_nmea", return_value=SimpleNamespace(source="GNRMC")),
            patch.object(hardware_selftest.os, "close") as close_fd,
        ):
            result = hardware_selftest.probe_atgm336h(device_arg="/dev/ttyS9", baud=38400, duration=0.5)

        self.assertTrue(result["ok"])
        self.assertEqual(result["data"]["device"], "/dev/gps0")
        self.assertEqual(result["data"]["baud"], 38400)
        resolve_device.assert_called_once_with("/dev/ttyS9")
        open_serial.assert_called_once_with("/dev/gps0", 38400)
        close_fd.assert_called_once_with(123)


if __name__ == "__main__":
    unittest.main()
