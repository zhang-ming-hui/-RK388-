import queue
import sys
import unittest
from pathlib import Path
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import touch_launcher


class FakeProcess:
    pid = 12345

    def poll(self):
        return None


class FakeExitedProcess:
    pid = 12345
    returncode = 0

    def poll(self):
        return self.returncode


class FakeRoot:
    def __init__(self):
        self.after_calls = []

    def after(self, delay_ms, callback):
        self.after_calls.append((delay_ms, callback))


class FakeStringVar:
    def __init__(self):
        self.values = []

    def set(self, value):
        self.values.append(value)


class TouchLauncherActionTests(unittest.TestCase):
    def test_visible_and_infrared_camera_detection_actions(self):
        actions = {action.key: action for action in touch_launcher.launch_actions()}

        visible = actions["vision"]
        self.assertEqual(visible.title, "可见光识别")
        self.assertEqual(visible.detail, "摄像头检测")
        self.assertEqual(visible.command[-1], "vision")
        self.assertEqual(visible.window_titles, ("ELF 2 - AI Fire Rescue Helmet",))

        infrared = actions["irperson"]
        self.assertEqual(infrared.title, "红外识别")
        self.assertEqual(infrared.detail, "摄像头检测")
        self.assertEqual(infrared.command[-1], "irperson")
        self.assertEqual(infrared.window_titles, ("Mino Thermal Detector",))

        sensor = actions["sensor"]
        self.assertEqual(sensor.title, "温湿度、光照、运动")
        self.assertEqual(sensor.detail, "环境传感器")
        self.assertEqual(sensor.command[-1], "sensor")


class TouchLauncherOutputTests(unittest.TestCase):
    def test_xprop_window_ids_are_parsed(self):
        text = "_NET_CLIENT_LIST(WINDOW): window id # 0x3200007, 0x3a0000e"

        self.assertEqual(touch_launcher._xprop_window_ids(text), ["0x3200007", "0x3a0000e"])

    def test_xprop_quoted_window_titles_are_parsed(self):
        text = 'WM_NAME(STRING) = "Mino Thermal Detector"\n_NET_WM_NAME(UTF8_STRING) = "ELF 2"'

        self.assertEqual(touch_launcher._xprop_quoted_values(text), ["Mino Thermal Detector", "ELF 2"])

    def test_x11_window_title_exists_detects_expected_title(self):
        root_result = mock.Mock(stdout="_NET_CLIENT_LIST(WINDOW): window id # 0x3200007")
        title_result = mock.Mock(stdout='WM_NAME(STRING) = "Mino Thermal Detector"')

        with mock.patch.dict(touch_launcher.os.environ, {"DISPLAY": ":0"}):
            with mock.patch.object(touch_launcher.subprocess, "run", side_effect=[root_result, title_result]):
                self.assertTrue(touch_launcher.x11_window_title_exists(("Mino Thermal Detector",)))

    def test_x11_window_status_reports_topmost_expected_window(self):
        with mock.patch.object(
            touch_launcher,
            "_run_xprop",
            side_effect=[
                "_NET_CLIENT_LIST_STACKING(WINDOW): window id # 0x1, 0x2",
                'WM_NAME(STRING) = "ELF 2 启动面板"',
                'WM_NAME(STRING) = "Mino Thermal Detector"',
            ],
        ):
            status = touch_launcher.x11_window_status(("Mino Thermal Detector",), display=":0")

        self.assertIsNotNone(status)
        self.assertTrue(status.exists)
        self.assertTrue(status.topmost)

    def test_x11_window_status_reports_covered_expected_window(self):
        with mock.patch.object(
            touch_launcher,
            "_run_xprop",
            side_effect=[
                "_NET_CLIENT_LIST_STACKING(WINDOW): window id # 0x1, 0x2",
                'WM_NAME(STRING) = "Mino Thermal Detector"',
                'WM_NAME(STRING) = "ELF 2 启动面板"',
            ],
        ):
            status = touch_launcher.x11_window_status(("Mino Thermal Detector",), display=":0")

        self.assertIsNotNone(status)
        self.assertTrue(status.exists)
        self.assertFalse(status.topmost)
        self.assertEqual(status.top_title, "ELF 2 启动面板")

    def test_camera_window_closed_messages_are_detected(self):
        self.assertTrue(touch_launcher.is_child_window_closed_message("识别窗口已关闭，停止可见光识别任务。\n"))
        self.assertTrue(touch_launcher.is_child_window_closed_message("识别窗口已关闭，停止红外识别任务。\n"))

    def test_unrelated_output_is_not_window_closed_message(self):
        self.assertFalse(touch_launcher.is_child_window_closed_message("frame 1: person 0.920\n"))
        self.assertFalse(touch_launcher.is_child_window_closed_message("任务运行中\n"))

    def test_window_closed_output_requests_task_shutdown(self):
        launcher = object.__new__(touch_launcher.TouchLauncher)
        launcher.output_queue = queue.Queue()
        launcher.root = FakeRoot()
        launcher.display = None
        launcher.process = FakeProcess()
        launcher.stopping = False
        launcher.stop_reason = ""
        launcher.status_var = FakeStringVar()
        launcher.logged = []
        launcher._append_log = launcher.logged.append

        launcher.output_queue.put("识别窗口已关闭，停止红外识别任务。\n")

        touch_launcher.TouchLauncher._drain_output(launcher)

        self.assertTrue(launcher.stopping)
        self.assertEqual(launcher.stop_reason, "window_closed")
        self.assertIn("正在结束", launcher.status_var.values)
        self.assertTrue(any(call[0] == touch_launcher.WINDOW_CLOSED_STOP_DELAY_MS for call in launcher.root.after_calls))

    def test_covered_task_window_requests_task_shutdown(self):
        launcher = object.__new__(touch_launcher.TouchLauncher)
        launcher.root = FakeRoot()
        launcher.display = None
        launcher.process = FakeProcess()
        launcher.monitored_window_titles = ("Mino Thermal Detector",)
        launcher.stopping = False
        launcher.stop_reason = ""
        launcher.task_window_seen = True
        launcher.task_window_missing_count = 0
        launcher.task_window_covered_count = touch_launcher.WINDOW_COVERED_LIMIT - 1
        launcher.status_var = FakeStringVar()
        launcher.logged = []
        launcher._append_log = launcher.logged.append

        with mock.patch.object(
            touch_launcher,
            "x11_window_status",
            return_value=touch_launcher.X11WindowStatus(True, False, "ELF 2 启动面板"),
        ):
            touch_launcher.TouchLauncher._monitor_task_windows(launcher)

        self.assertTrue(launcher.stopping)
        self.assertEqual(launcher.stop_reason, "window_closed")
        self.assertIn("正在结束", launcher.status_var.values)
        self.assertTrue(any("识别窗口已被遮挡" in line for line in launcher.logged))

    def test_ui_action_handoffs_from_running_preview(self):
        launcher = object.__new__(touch_launcher.TouchLauncher)
        launcher.process = FakeProcess()
        launcher.stopping = False
        launcher.stop_reason = ""
        launcher.pending_action = None
        launcher.status_var = FakeStringVar()
        launcher.logged = []
        launcher._append_log = launcher.logged.append

        action = {item.key: item for item in touch_launcher.launch_actions()}["ui"]
        with mock.patch.object(touch_launcher.threading, "Thread") as thread_class:
            touch_launcher.TouchLauncher.start_action(launcher, action)

        self.assertIs(launcher.pending_action, action)
        self.assertTrue(launcher.stopping)
        self.assertEqual(launcher.stop_reason, "handoff")
        self.assertIn("正在切换到启动主界面", launcher.status_var.values)
        self.assertTrue(any("准备启动启动主界面" in line for line in launcher.logged))
        thread_class.return_value.start.assert_called_once()

    def test_pending_ui_action_starts_after_camera_handoff_delay(self):
        launcher = object.__new__(touch_launcher.TouchLauncher)
        launcher.root = FakeRoot()
        launcher.process = FakeExitedProcess()
        launcher.process_name = "可见光识别"
        launcher.current_action = {item.key: item for item in touch_launcher.launch_actions()}["vision"]
        launcher.stopping = True
        launcher.stop_reason = "handoff"
        launcher.pending_action = {item.key: item for item in touch_launcher.launch_actions()}["ui"]
        launcher.camera_release_not_before = 0.0
        launcher.monitored_window_titles = ("ELF 2 - AI Fire Rescue Helmet",)
        launcher.task_window_seen = True
        launcher.task_window_missing_count = 1
        launcher.task_window_covered_count = 1
        launcher.status_var = FakeStringVar()
        launcher.logged = []
        launcher._append_log = launcher.logged.append

        touch_launcher.TouchLauncher._poll_process(launcher)

        self.assertIsNone(launcher.process)
        self.assertIsNotNone(launcher.pending_action)
        self.assertIn("等待摄像头释放", launcher.status_var.values)
        self.assertTrue(any(0 < call[0] <= touch_launcher.CAMERA_HANDOFF_DELAY_MS for call in launcher.root.after_calls))
        self.assertTrue(any("等待摄像头和 NPU 资源释放" in line for line in launcher.logged))

    def test_ui_action_is_deferred_after_manually_stopped_camera_task(self):
        launcher = object.__new__(touch_launcher.TouchLauncher)
        launcher.root = FakeRoot()
        launcher.process = None
        launcher.pending_action = None
        launcher.camera_release_not_before = touch_launcher.time.monotonic() + 1.0
        launcher.status_var = FakeStringVar()
        launcher.logged = []
        launcher._append_log = launcher.logged.append

        action = {item.key: item for item in touch_launcher.launch_actions()}["ui"]
        with mock.patch.object(touch_launcher.TouchLauncher, "_start_action_now") as start_now:
            touch_launcher.TouchLauncher.start_action(launcher, action)

        start_now.assert_not_called()
        self.assertIs(launcher.pending_action, action)
        self.assertIn("等待摄像头释放", launcher.status_var.values)
        self.assertTrue(any(0 < call[0] <= 1000 for call in launcher.root.after_calls))

    def test_ui_action_finishes_exited_preview_before_starting(self):
        launcher = object.__new__(touch_launcher.TouchLauncher)
        launcher.root = FakeRoot()
        launcher.process = FakeExitedProcess()
        launcher.process_name = "红外识别"
        launcher.current_action = {item.key: item for item in touch_launcher.launch_actions()}["irperson"]
        launcher.stopping = True
        launcher.stop_reason = "manual"
        launcher.pending_action = None
        launcher.camera_release_not_before = 0.0
        launcher.monitored_window_titles = ("Mino Thermal Detector",)
        launcher.task_window_seen = True
        launcher.task_window_missing_count = 1
        launcher.task_window_covered_count = 1
        launcher.status_var = FakeStringVar()
        launcher.logged = []
        launcher._append_log = launcher.logged.append

        action = {item.key: item for item in touch_launcher.launch_actions()}["ui"]
        with mock.patch.object(touch_launcher.TouchLauncher, "_start_action_now") as start_now:
            touch_launcher.TouchLauncher.start_action(launcher, action)

        start_now.assert_not_called()
        self.assertIsNone(launcher.process)
        self.assertIs(launcher.pending_action, action)
        self.assertIn("等待摄像头释放", launcher.status_var.values)
        self.assertTrue(any(0 < call[0] <= touch_launcher.CAMERA_HANDOFF_DELAY_MS for call in launcher.root.after_calls))

    def test_stale_camera_process_cmdline_detection(self):
        launcher = object.__new__(touch_launcher.TouchLauncher)

        self.assertTrue(launcher._is_stale_camera_process_cmdline(["python3", "camera_yolov5.py"]))
        self.assertTrue(launcher._is_stale_camera_process_cmdline(["python3", "/userdata/workdspace/launcher.py", "ui"]))
        self.assertFalse(launcher._is_stale_camera_process_cmdline(["python3", "/userdata/workdspace/launcher.py", "touch"]))
        self.assertFalse(launcher._is_stale_camera_process_cmdline(["rg", "camera_yolov5.py", "."]))

    def test_restore_launcher_window_schedules_repeated_raise(self):
        launcher = object.__new__(touch_launcher.TouchLauncher)
        launcher.root = FakeRoot()

        launcher._restore_launcher_window()

        scheduled_delays = [delay for delay, _callback in launcher.root.after_calls]
        for delay in touch_launcher.RESTORE_WINDOW_DELAYS_MS:
            self.assertIn(delay, scheduled_delays)


if __name__ == "__main__":
    unittest.main()
