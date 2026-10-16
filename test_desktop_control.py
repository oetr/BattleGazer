from __future__ import annotations

import sys
import types
import unittest
from unittest.mock import patch

from gaze_overlay import DesktopController, OverlayApplication, overlay_local_rect, screenshot_crop


class DesktopControlTests(unittest.TestCase):
    def test_dispatch_routes_requests_and_recovers_after_errors(self) -> None:
        class Desktop:
            def __init__(self) -> None:
                self.moved = None

            def move_pointer(self, x, y):
                self.moved = (x, y)
                return {"mouse": [x, y]}

        desktop = Desktop()
        controller = DesktopController(desktop)
        self.assertEqual(controller.dispatch({"command": "move", "x": 12, "y": 34}),
                         {"ok": True, "mouse": [12, 34]})
        self.assertEqual(desktop.moved, (12, 34))
        self.assertFalse(controller.dispatch({"command": "unknown"})["ok"])
        self.assertEqual(controller.dispatch({"command": "move", "x": 5, "y": 6}),
                         {"ok": True, "mouse": [5, 6]})

    def test_input_mappings_cover_buttons_keys_and_scroll(self) -> None:
        class FakeKey:
            ctrl = object()
            down = object()

        class FakeButton:
            left, right, middle = object(), object(), object()

        class FakeMouse:
            def __init__(self): self.calls = []; self.position = (12, 34)
            def click(self, button, count): self.calls.append(("click", button, count))
            def scroll(self, dx, dy): self.calls.append(("scroll", dx, dy))

        class FakeKeyboard:
            def __init__(self): self.calls = []
            def press(self, key): self.calls.append(("press", key))
            def release(self, key): self.calls.append(("release", key))

        mouse, keyboard = FakeMouse(), FakeKeyboard()
        mouse_module = types.ModuleType("pynput.mouse")
        mouse_module.Button, mouse_module.Controller = FakeButton, lambda: mouse
        keyboard_module = types.ModuleType("pynput.keyboard")
        keyboard_module.Key, keyboard_module.Controller = FakeKey, lambda: keyboard
        with patch.dict(sys.modules, {"pynput.mouse": mouse_module, "pynput.keyboard": keyboard_module}):
            desktop = object.__new__(OverlayApplication)
            desktop.timed_scroller = types.SimpleNamespace(start=lambda dx, dy, duration: mouse.scroll(dx, dy))
            click_result = desktop.click("left")
            for button in ("right", "middle"):
                desktop.click(button)
            desktop.press_keys(["ctrl", "down"])
            desktop.scroll(2, -3)
        self.assertEqual(click_result, {"button": "left", "count": 1, "mouse": [12, 34]})
        self.assertEqual([call[0] for call in mouse.calls], ["click"] * 3 + ["scroll"])
        self.assertEqual(mouse.calls[-1], ("scroll", 2, -3))
        self.assertIn(("press", FakeKey.down), keyboard.calls)
        self.assertIn(("press", FakeKey.ctrl), keyboard.calls)

    def test_timed_scroll_repeats_and_is_replaced_by_a_new_command(self) -> None:
        import time
        from PySide6.QtWidgets import QApplication
        from gaze_overlay import TimedScroller

        app = QApplication.instance() or QApplication([])
        events = []
        scroller = TimedScroller(lambda dx, dy: events.append((dx, dy)))
        scroller.start(0, -1, 0.4)
        deadline = time.monotonic() + 0.55
        while time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.01)
        self.assertGreater(len(events), 1)
        scroller.start(1, 0, 0.4)
        deadline = time.monotonic() + 0.12
        while time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.01)
        scroller.start(-1, 0, 0)
        count = len(events)
        deadline = time.monotonic() + 0.15
        while time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.01)
        self.assertEqual(len(events), count)
        self.assertEqual(events[-1], (-1, 0))

    def test_screenshot_encoding_precedes_flash_and_keeps_global_bounds(self) -> None:
        from unittest.mock import Mock
        from PySide6.QtCore import QBuffer, QIODevice
        from gaze_overlay import OverlayApplication

        events = []
        flashed = []
        pixmap = Mock(isNull=lambda: False, width=lambda: 480, height=lambda: 320)
        def save(buffer, fmt):
            events.append("encode")
            buffer.write(b"png-data")
            return True
        pixmap.save = save
        class Harness:
            _encode_pixmap = OverlayApplication._encode_pixmap
            overlay = types.SimpleNamespace(flash_region=lambda rect: (events.append("flash"), flashed.append(rect)))
        result = Harness()._encode_pixmap(pixmap, (1920, 0, 1920, 1080))
        self.assertEqual(events, ["encode", "flash"])
        self.assertEqual(result["image"], "cG5nLWRhdGE=")
        self.assertEqual(flashed, [(1920, 0, 1920, 1080)])
        self.assertEqual(overlay_local_rect((1920, 0, 1920, 1080), (0, 0, 3840, 1080)),
                         (1920, 0, 1920, 1080))

    def test_screenshot_crop_stays_inside_the_selected_monitor(self) -> None:
        monitors = [(0, 0, 1920, 1080), (1920, 0, 1920, 1080)]
        for point, monitor in (((0, 0), monitors[0]), ((3839, 1079), monitors[1])):
            left, top, width, height = screenshot_crop(point, monitor)
            self.assertGreaterEqual(left, monitor[0])
            self.assertGreaterEqual(top, monitor[1])
            self.assertLessEqual(left + width, monitor[0] + monitor[2])
            self.assertLessEqual(top + height, monitor[1] + monitor[3])
            self.assertEqual((width, height), (480, 320))

    def test_pointer_screenshot_reports_capture_positions_and_monitor(self) -> None:
        from gaze_overlay import OverlayApplication

        class CursorPosition:
            def x(self): return 2050
            def y(self): return 300

        desktop = object.__new__(OverlayApplication)
        desktop.filtered_point = (120.4, 80.6)
        desktop.screen_geometries = [(0, 0, 1920, 1080), (1920, 0, 1920, 1080)]
        desktop._capture_clean_region = lambda *bounds: bounds
        desktop._encode_pixmap = lambda image, bounds: {"image": "clean", "bounds": bounds}
        with patch("gaze_overlay.QCursor.pos", return_value=CursorPosition()):
            result = desktop.capture_crop("pointer")

        self.assertEqual(result["image"], "clean")
        self.assertEqual(result["gaze"], [120, 81])
        self.assertEqual(result["pointer"], [2050, 300])
        self.assertEqual(result["monitor"], 1)


if __name__ == "__main__":
    unittest.main()
