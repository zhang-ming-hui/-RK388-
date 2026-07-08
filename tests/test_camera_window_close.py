import importlib.util
import sys
import unittest
from pathlib import Path
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import mino_ir_detector


def load_camera_yolov5_module():
    module_dir = ROOT / "rknn_yolov5_demo" / "python"
    path = module_dir / "camera_yolov5.py"
    if str(module_dir) not in sys.path:
        sys.path.insert(0, str(module_dir))
    spec = importlib.util.spec_from_file_location("camera_yolov5_under_test", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class DisplayWindowClosedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.camera_yolov5 = load_camera_yolov5_module()

    def test_visible_detector_treats_hidden_window_as_closed(self):
        with mock.patch.object(self.camera_yolov5.cv2, "getWindowProperty", return_value=0):
            self.assertTrue(self.camera_yolov5.display_window_closed("window"))

    def test_visible_detector_treats_visible_window_as_open(self):
        with mock.patch.object(self.camera_yolov5.cv2, "getWindowProperty", return_value=1):
            self.assertFalse(self.camera_yolov5.display_window_closed("window"))

    def test_infrared_detector_treats_hidden_window_as_closed(self):
        with mock.patch.object(mino_ir_detector.cv2, "getWindowProperty", return_value=0):
            self.assertTrue(mino_ir_detector.display_window_closed("window"))

    def test_infrared_detector_treats_property_error_as_closed(self):
        with mock.patch.object(mino_ir_detector.cv2, "getWindowProperty", side_effect=RuntimeError("closed")):
            self.assertTrue(mino_ir_detector.display_window_closed("window"))

    def test_visible_detector_close_button_hit_area(self):
        shape = (600, 800, 3)
        x1, y1, x2, y2 = self.camera_yolov5.close_button_rect(shape)

        self.assertGreaterEqual(x2 - x1, 90)
        self.assertTrue(self.camera_yolov5.point_in_close_button(x2 - 10, y1 + 10, shape))
        self.assertFalse(self.camera_yolov5.point_in_close_button(x1 - 10, y1 + 10, shape))

    def test_infrared_detector_close_button_hit_area(self):
        shape = (480, 640, 3)
        x1, y1, x2, y2 = mino_ir_detector.close_button_rect(shape)

        self.assertGreaterEqual(x2 - x1, 90)
        self.assertTrue(mino_ir_detector.point_in_close_button(x2 - 10, y1 + 10, shape))
        self.assertFalse(mino_ir_detector.point_in_close_button(x1 - 10, y1 + 10, shape))


if __name__ == "__main__":
    unittest.main()
