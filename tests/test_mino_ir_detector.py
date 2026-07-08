import sys
import unittest
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import mino_ir_detector


class MinoIrDetectorCropTests(unittest.TestCase):
    def test_crop_thermal_view_extracts_right_half_from_combined_frame(self):
        frame = np.zeros((200, 512, 3), dtype=np.uint8)
        frame[:, :256] = 17
        frame[:, 256:] = 99

        thermal = mino_ir_detector.crop_thermal_view(frame)

        self.assertEqual(thermal.shape, (192, 256, 3))
        self.assertTrue(np.all(thermal == 99))

    def test_crop_thermal_view_rejects_usb_visible_camera_frame(self):
        frame = np.zeros((240, 320, 3), dtype=np.uint8)

        with self.assertRaises(ValueError):
            mino_ir_detector.crop_thermal_view(frame)

    def test_default_device_uses_mino17_node(self):
        self.assertEqual(mino_ir_detector.DEFAULT_DEVICE, "/dev/video23")

    def test_crop_thermal_view_rejects_too_small_frame(self):
        frame = np.zeros((120, 160, 3), dtype=np.uint8)

        with self.assertRaises(ValueError):
            mino_ir_detector.crop_thermal_view(frame)


if __name__ == "__main__":
    unittest.main()
