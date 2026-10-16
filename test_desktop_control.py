from __future__ import annotations

import sys
import types
import unittest
from unittest.mock import patch

from gaze_overlay import DesktopController, OverlayApplication, screenshot_crop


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
            def __init__(self): self.calls = []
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
            for button in ("left", "right", "middle"):
                desktop.click(button)
            desktop.press_keys(["ctrl", "down"])
            desktop.scroll(2, -3)
        self.assertEqual([call[0] for call in mouse.calls], ["click"] * 3 + ["scroll"])
        self.assertEqual(mouse.calls[-1], ("scroll", 2, -3))
        self.assertIn(("press", FakeKey.down), keyboard.calls)
        self.assertIn(("press", FakeKey.ctrl), keyboard.calls)

    def test_screenshot_crop_stays_inside_the_selected_monitor(self) -> None:
        monitors = [(0, 0, 1920, 1080), (1920, 0, 1920, 1080)]
        for point, monitor in (((0, 0), monitors[0]), ((3839, 1079), monitors[1])):
            left, top, width, height = screenshot_crop(point, monitor)
            self.assertGreaterEqual(left, monitor[0])
            self.assertGreaterEqual(top, monitor[1])
            self.assertLessEqual(left + width, monitor[0] + monitor[2])
            self.assertLessEqual(top + height, monitor[1] + monitor[3])
            self.assertEqual((width, height), (480, 320))


if __name__ == "__main__":
    unittest.main()
