from __future__ import annotations

import unittest

from gaze_overlay import DesktopController, screenshot_crop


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
