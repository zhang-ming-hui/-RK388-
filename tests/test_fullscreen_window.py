import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fullscreen_window import (
    apply_kiosk_fullscreen,
    fullscreen_geometry,
    prepare_kiosk_window,
    screen_size,
    show_and_lock_kiosk_window,
)


class FakeRoot:
    def __init__(self, width=1024, height=600):
        self.width = width
        self.height = height
        self.calls = []
        self.after_calls = []

    def update_idletasks(self):
        self.calls.append(("update_idletasks",))

    def winfo_screenwidth(self):
        return self.width

    def winfo_screenheight(self):
        return self.height

    def geometry(self, value):
        self.calls.append(("geometry", value))

    def attributes(self, *args):
        self.calls.append(("attributes", *args))

    def lift(self):
        self.calls.append(("lift",))

    def focus_force(self):
        self.calls.append(("focus_force",))

    def withdraw(self):
        self.calls.append(("withdraw",))

    def deiconify(self):
        self.calls.append(("deiconify",))

    def minsize(self, width, height):
        self.calls.append(("minsize", width, height))

    def after(self, delay_ms, callback):
        self.after_calls.append((delay_ms, callback))


class FullscreenWindowTests(unittest.TestCase):
    def test_screen_size_uses_valid_tk_dimensions(self):
        root = FakeRoot(width=1280, height=720)

        self.assertEqual(screen_size(root, (980, 650)), (1280, 720))
        self.assertEqual(fullscreen_geometry(root, (980, 650)), "1280x720+0+0")

    def test_screen_size_falls_back_while_display_is_settling(self):
        root = FakeRoot(width=1, height=1)

        self.assertEqual(screen_size(root, (980, 650)), (980, 650))
        self.assertEqual(fullscreen_geometry(root, (980, 650)), "980x650+0+0")

    def test_apply_kiosk_fullscreen_forces_origin_and_fullscreen_attribute(self):
        root = FakeRoot(width=1024, height=600)

        apply_kiosk_fullscreen(root, (980, 650))

        self.assertIn(("geometry", "1024x600+0+0"), root.calls)
        self.assertIn(("attributes", "-fullscreen", True), root.calls)
        self.assertIn(("lift",), root.calls)

    def test_prepare_kiosk_window_hides_initial_fullscreen_window(self):
        root = FakeRoot(width=1024, height=600)

        prepare_kiosk_window(root, windowed=False, windowed_minsize=(980, 650))

        self.assertEqual(root.calls[0], ("withdraw",))
        self.assertIn(("minsize", 1, 1), root.calls)

    def test_windowed_prepare_keeps_window_minsize(self):
        root = FakeRoot(width=1024, height=600)

        prepare_kiosk_window(root, windowed=True, windowed_minsize=(980, 650))

        self.assertEqual(root.calls, [("minsize", 980, 650)])

    def test_show_and_lock_schedules_delayed_repairs(self):
        root = FakeRoot(width=1024, height=600)

        show_and_lock_kiosk_window(root, windowed=False, fallback_size=(980, 650), repair_delays_ms=(100, 300))

        self.assertIn(("deiconify",), root.calls)
        self.assertEqual([delay for delay, _ in root.after_calls], [100, 300])


if __name__ == "__main__":
    unittest.main()
