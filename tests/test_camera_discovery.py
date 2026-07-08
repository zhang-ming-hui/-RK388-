import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import ai_helmet_core


def write_video_name(root: Path, index: int, name: str) -> None:
    video_dir = root / f"video{index}"
    video_dir.mkdir()
    (video_dir / "name").write_text(name, encoding="utf-8")


class CameraDiscoveryTests(unittest.TestCase):
    def test_discover_video_devices_scores_visible_and_ir_nodes(self):
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            write_video_name(root, 30, "USB 2.0 Camera")
            write_video_name(root, 31, "Mino17 Thermal")

            devices = {
                item["device"]: item
                for item in ai_helmet_core.discover_video_devices(root)
            }

        self.assertGreater(devices["/dev/video30"]["visible_score"], 0)
        self.assertLess(devices["/dev/video30"]["ir_score"], 0)
        self.assertGreater(devices["/dev/video31"]["ir_score"], 0)
        self.assertLess(devices["/dev/video31"]["visible_score"], 0)

    def test_filtered_candidates_include_discovered_visible_before_static_fallbacks(self):
        discovered = [
            {
                "device": "/dev/video30",
                "name": "USB 2.0 Camera",
                "visible_score": 20,
                "ir_score": -100,
            }
        ]

        with (
            patch.object(ai_helmet_core, "discover_video_devices", return_value=discovered),
            patch.object(ai_helmet_core, "video_device_exists", return_value=True),
        ):
            candidates = ai_helmet_core.filtered_camera_candidates("visible")

        self.assertEqual(candidates[0], "/dev/video30")
        self.assertIn("/dev/video21", candidates)

    def test_ir_candidates_do_not_include_visible_camera_nodes(self):
        discovered = [
            {
                "device": "/dev/video30",
                "name": "USB 2.0 Camera",
                "visible_score": 20,
                "ir_score": -100,
            },
            {
                "device": "/dev/video31",
                "name": "Mino17 Thermal",
                "visible_score": -100,
                "ir_score": 20,
            },
        ]

        with (
            patch.object(ai_helmet_core, "discover_video_devices", return_value=discovered),
            patch.object(ai_helmet_core, "video_device_exists", return_value=True),
        ):
            candidates = ai_helmet_core.filtered_camera_candidates("ir")

        self.assertEqual(candidates[0], "/dev/video31")
        self.assertNotIn("/dev/video30", candidates)
        self.assertNotIn("/dev/video21", candidates)
        self.assertIn("/dev/video23", candidates)


if __name__ == "__main__":
    unittest.main()
