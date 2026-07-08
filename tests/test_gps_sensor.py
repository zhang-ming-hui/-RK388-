import sys
import unittest
from pathlib import Path
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import gps_sensor


class GpsSensorTests(unittest.TestCase):
    def test_parse_gga_position_and_fix_state(self):
        fix = gps_sensor.parse_nmea(
            "$GNGGA,082310.00,3959.1234,N,11619.5678,E,1,08,1.0,55.2,M,0.0,M,,"
        )

        self.assertIsNotNone(fix)
        self.assertTrue(fix.fix_valid)
        self.assertEqual(fix.source, "GNGGA")
        self.assertAlmostEqual(fix.latitude, 39 + 59.1234 / 60)
        self.assertAlmostEqual(fix.longitude, 116 + 19.5678 / 60)
        self.assertEqual(fix.satellites, 8)
        self.assertEqual(fix.altitude_m, 55.2)
        self.assertIsNone(fix.gps_time)

    def test_parse_rmc_without_satellite_fix(self):
        fix = gps_sensor.parse_nmea("$GNRMC,082310.00,V,,,,,,,040726,,,N")

        self.assertIsNotNone(fix)
        self.assertFalse(fix.fix_valid)
        self.assertIsNone(fix.latitude)
        self.assertIsNone(fix.longitude)
        self.assertEqual(fix.gps_time, "2026-07-04T08:23:10+00:00")

    def test_gga_raw_time_does_not_overwrite_rmc_utc_time(self):
        merged = gps_sensor.GpsFix()
        merged.update_from(gps_sensor.parse_nmea("$GNRMC,154300.00,A,3959.1234,N,11619.5678,E,0.0,0.0,070726,,,A"))
        merged.update_from(
            gps_sensor.parse_nmea("$GNGGA,154300.000,3959.1234,N,11619.5678,E,1,08,1.0,55.2,M,0.0,M,,")
        )

        self.assertEqual(merged.gps_time, "2026-07-07T15:43:00+00:00")

    def test_parse_rejects_bad_checksum(self):
        self.assertIsNone(gps_sensor.parse_nmea("$GNRMC,082310.00,V,,,,,,,230394,,,N*00"))

    def test_parse_gsv_satellites_in_view(self):
        fix = gps_sensor.parse_nmea("$GPGSV,1,1,03,01,10,100,20")

        self.assertIsNotNone(fix)
        self.assertEqual(fix.source, "GPGSV")
        self.assertEqual(fix.satellites_in_view, 3)

    def test_parse_baud_list_deduplicates_supported_values(self):
        self.assertEqual(gps_sensor.parse_baud_list("9600, 38400,9600"), [9600, 38400])

    def test_summarize_raw_bytes_identifies_zero_stream(self):
        summary = gps_sensor.summarize_raw_bytes(b"\x00\x00\x00\x00")

        self.assertEqual(summary["bytes"], 4)
        self.assertEqual(summary["zero_bytes"], 4)
        self.assertEqual(summary["nmea_lines"], 0)

    def test_format_status_reports_no_satellite_signal(self):
        message = gps_sensor.format_gnss_test_status(gps_sensor.GpsFix(satellites=0, satellites_in_view=0))

        self.assertIn("未检测到卫星信号", message)

    def test_format_status_reports_valid_position(self):
        message = gps_sensor.format_gnss_test_status(
            gps_sensor.GpsFix(
                latitude=39.98539,
                longitude=116.32613,
                fix_valid=True,
                satellites=8,
                hdop=1.0,
                altitude_m=55.2,
            )
        )

        self.assertIn("检测到卫星信号", message)
        self.assertIn("纬度=39.9853900", message)
        self.assertIn("经度=116.3261300", message)
        self.assertIn("卫星数=8", message)

    def test_update_from_gsv_does_not_clear_valid_fix(self):
        merged = gps_sensor.GpsFix(latitude=39.98539, longitude=116.32613, fix_valid=True)
        merged.update_from(gps_sensor.GpsFix(source="GPGSV", satellites_in_view=6))

        self.assertTrue(merged.fix_valid)
        self.assertEqual(merged.satellites_in_view, 6)

    def test_auto_resolve_skips_mino17_acm_device(self):
        def fake_glob(pattern):
            return {
                "/dev/gps*": [],
                "/dev/serial/by-id/*": ["/dev/serial/by-id/usb-CHIPUP_Mino17_Mino17-if02"],
                "/dev/ttyUSB*": [],
                "/dev/ttyACM*": ["/dev/ttyACM0"],
                "/dev/ttyS*": [],
            }[pattern]

        def fake_realpath(path):
            return {
                "/dev/serial/by-id/usb-CHIPUP_Mino17_Mino17-if02": "/dev/ttyACM0",
                "/dev/ttyACM0": "/dev/ttyACM0",
            }.get(path, path)

        with mock.patch.object(gps_sensor.glob, "glob", side_effect=fake_glob), mock.patch.object(
            gps_sensor.os.path, "realpath", side_effect=fake_realpath
        ):
            with self.assertRaises(FileNotFoundError):
                gps_sensor.resolve_device("auto")

    def test_auto_resolve_prefers_gps_symlink_then_ttyusb(self):
        def fake_glob(pattern):
            return {
                "/dev/gps*": ["/dev/gps0"],
                "/dev/serial/by-id/*": ["/dev/serial/by-id/usb-GNSS_ATGM336H-if00"],
                "/dev/ttyUSB*": ["/dev/ttyUSB0"],
                "/dev/ttyACM*": ["/dev/ttyACM1"],
                "/dev/ttyS*": ["/dev/ttyS9"],
            }[pattern]

        def fake_realpath(path):
            return {
                "/dev/gps0": "/dev/ttyUSB0",
                "/dev/serial/by-id/usb-GNSS_ATGM336H-if00": "/dev/ttyUSB0",
            }.get(path, path)

        with mock.patch.object(gps_sensor.glob, "glob", side_effect=fake_glob), mock.patch.object(
            gps_sensor.os.path, "realpath", side_effect=fake_realpath
        ):
            self.assertEqual(gps_sensor.resolve_device("auto"), "/dev/gps0")


if __name__ == "__main__":
    unittest.main()
