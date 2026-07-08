import sys
import threading
import time
import unittest
from pathlib import Path
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import helmet_runtime


class FakeCapture:
    def __init__(self):
        self.released = False

    def release(self):
        self.released = True


class FakeSharedState:
    def __init__(self):
        self.data = {}

    def update(self, **kwargs):
        self.data.update(kwargs)

    def snapshot(self):
        return dict(self.data)


class FakeCore:
    def __init__(self, results):
        self.results = list(results)
        self.calls = []

    def unique_device_list(self, devices):
        result = []
        for device in devices:
            if device and device not in result:
                result.append(device)
        return result

    def open_working_camera(self, preferred_device, candidate_devices, width, height, *, open_attempts=3):
        self.calls.append(
            {
                "preferred_device": preferred_device,
                "candidate_devices": list(candidate_devices),
                "width": width,
                "height": height,
                "open_attempts": open_attempts,
            }
        )
        if self.results:
            return self.results.pop(0)
        return None, None, None


def make_controller():
    controller = object.__new__(helmet_runtime.HelmetRuntimeController)
    controller.stop_event = threading.Event()
    controller.run_token = 1
    controller.last_error = ""
    controller.shared_state = FakeSharedState()
    controller.logs = []
    controller.log_callback = controller.logs.append
    return controller


class HelmetRuntimeCameraRetryTests(unittest.TestCase):
    def test_open_camera_until_ready_retries_and_clears_runtime_error(self):
        cap = FakeCapture()
        core = FakeCore([(None, None, None), (cap, "/dev/video21", "frame")])
        controller = make_controller()

        with mock.patch.object(helmet_runtime, "VISION_CAMERA_RETRY_PAUSE_SECONDS", 0.0):
            result = controller._open_camera_until_ready(
                core,
                1,
                "可见光摄像头",
                "/dev/video21",
                ["/dev/video21"],
                800,
                600,
                deadline=time.time() + 1.0,
            )

        self.assertEqual(result, (cap, "/dev/video21", "frame"))
        self.assertEqual(len(core.calls), 2)
        self.assertEqual(core.calls[0]["open_attempts"], 1)
        self.assertEqual(controller.last_error, "")
        self.assertIsNone(controller.shared_state.snapshot().get("runtime_error"))
        self.assertTrue(any("可见光摄像头暂不可用" in line for line in controller.logs))
        self.assertTrue(any("可见光摄像头已恢复" in line for line in controller.logs))

    def test_open_camera_until_ready_returns_when_stopped(self):
        core = FakeCore([])
        controller = make_controller()
        controller.stop_event.set()

        result = controller._open_camera_until_ready(
            core,
            1,
            "红外摄像头",
            "/dev/video23",
            ["/dev/video23"],
            512,
            200,
            deadline=time.time() + 1.0,
        )

        self.assertEqual(result, (None, None, None))
        self.assertEqual(core.calls, [])

    def test_init_runtime_resource_until_ready_retries_and_clears_error(self):
        controller = make_controller()
        attempts = []

        def factory():
            attempts.append("attempt")
            if len(attempts) == 1:
                raise RuntimeError("初始化 NPU 失败")
            return "resource"

        with mock.patch.object(helmet_runtime, "VISION_CAMERA_RETRY_PAUSE_SECONDS", 0.0):
            result = controller._init_runtime_resource_until_ready(
                1,
                "可见光识别模型",
                factory,
                deadline=time.time() + 1.0,
            )

        self.assertEqual(result, "resource")
        self.assertEqual(len(attempts), 2)
        self.assertEqual(controller.last_error, "")
        self.assertIsNone(controller.shared_state.snapshot().get("runtime_error"))
        self.assertTrue(any("可见光识别模型暂不可用" in line for line in controller.logs))
        self.assertTrue(any("可见光识别模型已恢复" in line for line in controller.logs))


if __name__ == "__main__":
    unittest.main()
