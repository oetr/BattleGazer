from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from PySide6.QtCore import QPoint
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QApplication

from desktop_control import ToolProfile
from gaze_overlay import paint_annotation, screenshot_image
from task_layers import LayerTasks, canvas


class LayerTests(unittest.TestCase):
    def setUp(self):
        self.app = QApplication.instance() or QApplication([])
        self.now = 0
        self.desktop = SimpleNamespace(geometry=(-200, 0, 500, 300),
                        screen_geometries=[(-200, 0, 200, 300), (0, 0, 300, 300)],
                        control_bridge=SimpleNamespace(profile=ToolProfile.DESKTOP),
                        overlay=SimpleNamespace(task_layers={}, update=Mock()))
        self.manager = LayerTasks(self.desktop, paint_annotation, clock=lambda: self.now, wall=lambda: self.now)

    def test_independent_compositing_clips_at_monitor_edge(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch("task_layers.PICTURES", root))
        image = canvas(20, 20)
        image.fill(QColor("green"))
        self.assertTrue(image.save(str(root / "icon.png")))
        pic = self.manager.start(dict(kind="picture", image="icon.png", offset=[190, 0]))
        watch = self.manager.start(dict(kind="stopwatch", monitor=1))
        art = self.manager.start(dict(kind="drawing", elements=[dict(type="image", x=0, y=0, image="icon.png")]))
        self.manager.update(art.id, 1, {"action": "hide"})
        self.now = 2
        self.manager.frame(QPoint())
        self.assertEqual(watch.state["text"], "00:00:02")
        crop = screenshot_image("overlays", None, canvas(500, 300), (-10, 0, 20, 5), self.desktop.geometry,
                                layers=self.manager.layers)
        self.assertEqual(crop.pixelColor(5, 1), QColor("green"))
        self.assertEqual(crop.pixelColor(11, 1).alpha(), 0)
        self.manager.update(pic.id, 1, {"action": "remove"})
        self.assertEqual(list(self.manager.layers), [watch.id])

    def test_delayed_trail_across_monitors_and_pause(self):
        trail = self.manager.start(dict(kind="pointer_trail"))
        self.manager.frame(QPoint(-10, 50))
        self.now = .34
        self.manager.frame(QPoint(50, 50))
        self.assertEqual(self.manager.layers[trail.id][0][1].x(), 190)
        self.manager.update(trail.id, 1, {"action": "pause"})
        self.now = 5
        self.manager.frame(QPoint(260, 50))
        self.assertEqual(self.manager.layers[trail.id][0][1].x(), 190)

    def test_companion_cannot_follow_pointer_or_load_arbitrary_files(self):
        self.manager.profile = ToolProfile.COMPANION
        clock = self.manager.start(dict(kind="clock"))
        with self.assertRaises(ValueError):
            self.manager.update(clock.id, 1, {"anchor": "pointer"})
        with self.assertRaises(ValueError):
            self.manager.start(dict(kind="picture", image="../secret.png"))
        self.assertEqual(list(self.manager.layers), [clock.id])
