from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from enum import Enum
import json
import os
from pathlib import Path
import subprocess
import tempfile
from threading import Event
import time
import unittest
from unittest.mock import Mock, call, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtCore import QRect, Qt
from PySide6.QtGui import QColor, QImage
from PySide6.QtWidgets import QApplication, QWidget

from desktop_control import CANVAS_Z, ToolProfile, monitor_layout
from gaze_overlay import (DesktopController, DesktopControlBridge, DesktopSocketServer, GazeOverlay,
                          KeyHolds, OverlayApplication)


class PythonDesktopTests(unittest.TestCase):
    def setUp(self):
        self.app = QApplication.instance() or QApplication([])
        self.desktop = Mock()
        self.desktop.desktop_state.return_value = {"gaze": None}
        self.bridge = DesktopControlBridge(DesktopController(self.desktop), python_mode="observe")
        from test_desktop_access import authorize
        authorize(self.bridge)
        self.addCleanup(self.bridge.stop_tools)

    def request(self, command, **params):
        envelope = {"request": {"command": command, "generation": self.bridge.generation, **params},
                    "done": Event(), "expired": Event(), "cancelled": self.bridge.cancelled,
                    "generation": self.bridge.generation}
        self.bridge.execute(envelope)
        return envelope

    def wait(self, condition, timeout=3):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self.app.processEvents()
            if condition():
                return
            time.sleep(0.001)
        self.fail("GUI did not complete operation")

    def script(self, code, timeout=5):
        return self.request("run_python", code="import battlegazer as bg\n" + code, timeout=timeout)

    def result(self, envelope):
        self.wait(envelope["done"].is_set)
        return envelope["response"]

    def frame_desktop(self):
        desktop = object.__new__(OverlayApplication)
        desktop.filtered_point = None
        desktop.control_bridge = self.bridge
        desktop.timed_scroller, desktop.key_hold, desktop.mouse_hold = Mock(), Mock(reaction_expired=None), Mock()
        desktop.geometry = (-640, 200, 640, 480)
        desktop.screen_geometries = [desktop.geometry]
        desktop.application = Mock()
        desktop.application.screens.return_value = [Mock(geometry=lambda: QRect(*desktop.geometry))]
        desktop.monitor_layout = monitor_layout(desktop.application.screens())
        desktop.conversation_window = Mock()
        desktop.conversation_window.isVisible.return_value = False
        desktop.conversation_window.clown_vision_enabled.return_value = False
        canvas = QImage(640, 480, QImage.Format.Format_ARGB32_Premultiplied)
        canvas.fill(Qt.GlobalColor.transparent)
        desktop.overlay = Mock(annotation_canvas=canvas, canvas_z=CANVAS_Z.copy(), temporary_canvas=None, has_annotations=False,
                               gaze_point=None, flash_rect=None, overlays_cover=Mock(return_value=False))
        def capture(x, y, width, height):
            frame = QImage(width, height, QImage.Format.Format_RGB32)
            frame.fill(QColor("red"))
            return frame
        desktop._capture_region = Mock(side_effect=capture)
        desktop._encode_pixmap = Mock(side_effect=AssertionError("unexpected PNG"))
        self.bridge.controller = DesktopController(desktop)
        return desktop

    def test_clean_raw_timestamp_excludes_overlay_restoration(self):
        desktop = self.frame_desktop()
        desktop.overlay.has_annotations = True

        def now():
            if desktop.overlay.show.called:
                return 0.113
            return 0.101 if desktop._capture_region.called else 0.0

        with patch("gaze_overlay.time.monotonic", now):
            frame = desktop.capture_monitor(0, request=dict(x=0, y=0, width=3, height=2), raw=True)
        self.assertEqual(frame["captured_at"], 0.101)
        desktop.overlay.show.assert_called_once()

    def test_z_order_matches_screen_and_capture_including_annotation_reorder(self):
        from gaze_overlay import paint_annotation
        from test_task_access import GrantedTasks as LayerTasks

        desktop = self.frame_desktop()
        overlay = desktop.overlay = GazeOverlay(self.app.primaryScreen(), desktop.geometry)
        self.addCleanup(overlay.close)
        tasks = desktop.tasks = LayerTasks(desktop, paint_annotation)
        self.addCleanup(tasks.close)
        line = dict(type="line", stroke_width=8, x1=0, y1=2, x2=20, y2=2)
        desktop.draw_overlay(dict(monitor=0, elements=[dict(line, color="blue")]))
        art = tasks.start(dict(kind="drawing", elements=[dict(line, color="red")]))

        def verify(color):
            frame = desktop.capture_monitor(0, dict(mode="overlays", x=0, y=0, width=3, height=2), raw=True)
            self.assertEqual(frame["pixels"], bytes(QColor(color).getRgb()) * 6)
            self.assertEqual(overlay.grab().toImage().pixelColor(1, 1), QColor(color))

        verify("red")
        tasks.execute("task_update", dict(id=art.id, revision=1, change={"z_index": -5}))
        verify("blue")
        desktop.draw_overlay(dict(monitor=0, elements=[], z_index=-10))
        verify("red")
        with self.assertRaises(ValueError):
            desktop.draw_overlay(dict(monitor=0, elements=[], z_index=True))
        verify("red")

    def test_selected_layers_keep_display_order_and_capture_time_pixels(self):
        from gaze_overlay import paint_annotation
        from test_task_access import GrantedTasks as LayerTasks

        desktop = self.frame_desktop()
        desktop.overlay.task_layers = {}
        tasks = desktop.tasks = LayerTasks(desktop, paint_annotation)
        self.addCleanup(tasks.close)
        line = dict(type="line", stroke_width=8, x1=0, y1=2, x2=20, y2=2)
        desktop.draw_overlay(dict(monitor=0, elements=[dict(line, color="blue")]))
        desktop.draw_overlay(dict(monitor=0, elements=[dict(line, color="yellow")]), temporary=True)
        art = tasks.start(dict(kind="drawing", elements=[dict(line, color="lime")]))
        tasks.start(dict(kind="drawing", elements=[dict(line, color="white")]))
        one = f"task:{art.id}"

        def pixel(layers, **options):
            args = dict(x=0, y=0, width=1, height=1, layers=layers) | options
            return desktop.capture_monitor(0, args, raw=True)["pixels"]

        self.assertEqual(pixel([one, "annotations"]), bytes([0, 255, 0, 255]))
        self.assertEqual(pixel(["tasks"]), bytes([255] * 4))
        self.assertEqual(pixel(["temporary"]), bytes([255, 255, 0, 255]))
        self.assertEqual(pixel([one], x=60), bytes(4))
        desktop._capture_region.assert_not_called()
        self.assertEqual(pixel(["desktop", "annotations"]), bytes([0, 0, 255, 255]))
        desktop.overlay.hide.assert_called_once()
        desktop.overlay.show.side_effect = lambda: tasks.update(art.id, 1, {"action": "hide"})
        desktop.conversation_window.clown_vision_enabled.return_value = True
        desktop.overlay.hide.side_effect = lambda: setattr(desktop.conversation_window.clown_vision_enabled,
                                                            "return_value", False)
        self.assertEqual(pixel(["desktop", one], color_mode="inherit"), bytes([255, 91, 0, 255]))
        self.assertEqual(pixel([one]), bytes(4))
        tasks.update(art.id, 2, {"action": "remove"})
        for layers, options in (([one], {}), ([], {}), ([{}], {}), (["clown"], {}),
                                (["desktop"], dict(mode="combined")), (["desktop"], dict(color_mode=True))):
            with self.subTest(layers=layers, options=options), self.assertRaises(ValueError):
                pixel(layers, **options)

    def test_cleared_annotations_are_excluded_even_before_repaint(self):
        desktop = self.frame_desktop()
        overlay = desktop.overlay = GazeOverlay(self.app.primaryScreen(), desktop.geometry)
        self.addCleanup(overlay.close)
        overlay.show()
        for temporary in (False, True):
            with self.subTest(temporary=temporary):
                desktop.draw_overlay(dict(monitor=0, elements=[dict(type="line", color="red", stroke_width=8,
                                                                     x1=0, y1=2, x2=20, y2=2)]), temporary=temporary)
                painted = overlay.grab().toImage()
                self.assertEqual(painted.pixelColor(1, 1), QColor("red"))
                desktop.clear_overlays(temporary=temporary)

                def capture(x, y, width, height):
                    pixels = painted.copy(0, 0, width, height)
                    if not overlay.isVisible():
                        pixels.fill(QColor("blue"))
                    return pixels

                desktop._capture_region = capture
                frame = desktop.capture_monitor(0, request=dict(x=0, y=0, width=3, height=2), raw=True)
                self.assertEqual(frame["pixels"], bytes([0, 0, 255, 255]) * 6)
                overlay.grab()
                self.assertFalse(overlay.overlays_cover(QRect(0, 0, 3, 2)))

    def test_removed_task_cannot_trigger_a_color_match_before_repaint(self):
        from gaze_overlay import paint_annotation
        from test_task_access import GrantedTasks as LayerTasks

        desktop = self.frame_desktop()
        overlay = desktop.overlay = GazeOverlay(self.app.primaryScreen(), desktop.geometry)
        self.addCleanup(overlay.close)
        tasks = desktop.tasks = LayerTasks(desktop, paint_annotation)
        self.addCleanup(tasks.close)
        art = tasks.start(dict(kind="drawing", elements=[dict(type="line", color="red", stroke_width=8,
                                                               x1=0, y1=2, x2=20, y2=2)]))
        overlay.show()
        painted = overlay.grab().toImage()
        self.assertEqual(painted.pixelColor(1, 1), QColor("red"))

        def capture(x, y, width, height):
            pixels = painted.copy(0, 0, width, height)
            if not overlay.isVisible():
                pixels.fill(QColor("black"))
            return pixels

        desktop._capture_region = capture
        tasks.update(art.id, 1, {"action": "remove"})
        watcher = tasks.start(dict(kind="color_watcher", monitor=0, region=[0, 0, 3, 2], color="red"))
        tasks.frame(None)
        self.assertEqual(watcher.detector.measurements, {"coverage_pct": 0})
        self.assertIsNone(watcher.last_event)

    def test_nested_clean_grab_preserves_visibility_during_hide_and_restore(self):
        desktop = self.frame_desktop()
        overlay = desktop.overlay
        overlay.has_annotations = True
        overlay.isVisible.return_value = True
        overlay.hide.side_effect = lambda: setattr(overlay.isVisible, "return_value", False)
        overlay.show.side_effect = lambda: setattr(overlay.isVisible, "return_value", True)
        request = dict(x=0, y=0, width=3, height=2)

        def pump():
            nonlocal inside
            if inside:
                return
            inside = True
            visible = overlay.isVisible()
            desktop.capture_monitor(0, request=request, raw=True)
            self.assertEqual(overlay.isVisible(), visible)
            inside = False

        inside = False
        desktop.application.processEvents.side_effect = pump
        desktop.capture_monitor(0, request=request, raw=True)
        self.assertEqual(desktop._capture_region.call_count, 3)
        self.assertTrue(overlay.isVisible())

    def test_watchers_share_only_equivalent_views_and_can_react_to_art(self):
        from gaze_overlay import paint_annotation
        from test_task_access import GrantedTasks as LayerTasks

        desktop = self.frame_desktop()
        desktop.overlay.task_layers = {}
        tasks = desktop.tasks = LayerTasks(desktop, paint_annotation)
        self.addCleanup(tasks.close)
        desktop.conversation_window.clown_vision_enabled.return_value = True
        target = (123, 456, "Player")
        desktop.task_target = Mock(return_value=target)
        desktop.task_tap = Mock()
        desktop.capture_monitor = Mock(wraps=desktop.capture_monitor)
        art = tasks.start(dict(kind="drawing", elements=[dict(type="line", color="blue", stroke_width=8,
                                                               x1=0, y1=2, x2=20, y2=2)]))
        layer = f"task:{art.id}"
        crop = dict(kind="color_watcher", monitor=0, region=[0, 0, 3, 2], tolerance=0)
        watchers = [tasks.start(dict(crop, color="red")),
                    tasks.start(dict(crop, color="blue", layers=[layer, "desktop"])),
                    tasks.start(dict(crop, color="blue", layers=["desktop", layer], color_mode="original")),
                    tasks.start(dict(crop, color="#69ff00", layers=[layer, "desktop"], color_mode="inherit")),
                    tasks.start(dict(crop, color="blue", layers=[layer])),
                    tasks.start(dict(crop, color="blue", layers=[layer], press="x"))]
        tap = watchers[-1]
        tap.target = target
        self.bridge.access.monitor.focused = Mock(return_value=True)
        tasks.approve(tap.id, 1, target)
        tasks.frame(None)
        for task in watchers:
            self.assertEqual(task.detector.measurements, {"coverage_pct": 100}, task.error)
        self.assertEqual(desktop.capture_monitor.call_count, 5)
        self.assertEqual(desktop._capture_region.call_count, 3)
        self.assertEqual(tap.last_event["tap"], "sent")
        desktop.task_tap.assert_called_once()
        self.assertIsNone(tap.approved_at)
        self.assertEqual(tap.describe(tasks.clock())["color_mode"], "original")

    @unittest.skipUnless(Path("/usr/bin/bwrap").exists(), "needs Bubblewrap")
    def test_on_frame_receives_only_selected_recolored_rgba(self):
        from gaze_overlay import paint_annotation
        from test_task_access import GrantedTasks as LayerTasks

        desktop = self.frame_desktop()
        desktop.overlay.task_layers = {}
        tasks = desktop.tasks = LayerTasks(desktop, paint_annotation)
        self.addCleanup(tasks.close)
        desktop.overlay.annotation_canvas.setPixelColor(2, 4, QColor("blue"))
        spec = dict(kind="custom_python", monitor=0, hook="on_frame", region=[2, 4, 2, 1],
                    layers=["annotations"], color_mode="clown",
                    code="def on_frame(ctx): return {'state': {'row': ctx['frame'][0].tolist()}}")
        with self.assertRaises(ValueError):
            tasks.start(dict(spec, layers=["clown"]))
        callback = tasks.start(spec)
        tasks.frame(None)
        tasks.inflight[callback.id][2].result(timeout=3)
        tasks.collect_callbacks()
        self.assertEqual(callback.state["row"][0], [105, 255, 0, 255])
        self.assertEqual(callback.state["row"][1][3], 0)
        desktop._capture_region.assert_not_called()

    def test_tap_requires_the_approved_window_at_capture_even_with_a_shared_crop(self):
        from test_task_access import GrantedTasks as LayerTasks

        desktop = self.frame_desktop()
        desktop.overlay.has_annotations = True
        desktop.overlay.task_layers = {}
        tasks = desktop.tasks = LayerTasks(desktop, Mock())
        self.addCleanup(tasks.close)
        crop = dict(monitor=0, region=[0, 0, 3, 2])
        tasks.start(dict(kind="region_watcher", **crop))
        watcher = tasks.start(dict(kind="color_watcher", color="red", press="x", **crop))
        target = (123, 456, "Player")
        desktop.task_target = Mock(return_value=target)
        desktop.task_tap = Mock()
        desktop.overlay.hide.side_effect = lambda: setattr(desktop.task_target, "return_value", (300, 10, "Other"))
        desktop.overlay.show.side_effect = lambda: setattr(desktop.task_target, "return_value", target)
        watcher.target = target
        tasks.approve(watcher.id, 1, target)
        tasks.frame(None)
        self.assertEqual(watcher.last_event["tap"], "stopped")
        self.assertIsNone(watcher.approved_at)
        desktop.task_tap.assert_not_called()

    def test_clean_watcher_checks_original_stop_token_and_revision_before_grab(self):
        from test_task_access import GrantedTasks as LayerTasks

        desktop = self.frame_desktop()
        desktop.overlay.has_annotations = True
        desktop.overlay.task_layers = {}
        tasks = desktop.tasks = self.bridge.tasks = LayerTasks(desktop, Mock())
        self.addCleanup(tasks.close)

        def pump():
            if desktop.overlay.show.called:
                return
            if stop:
                self.bridge.cancelled.set()
                self.request("resume_tools")
            else:
                tasks.update(task.id, 1, {"action": "pause"})

        desktop.application.processEvents.side_effect = pump
        for stop in (False, True):
            desktop.overlay.show.reset_mock()
            task = tasks.start(dict(kind="color_watcher", monitor=0, region=[0, 0, 3, 2], color="red"))
            tasks.frame(None)
            desktop._capture_region.assert_not_called()
            desktop.overlay.show.assert_called_once()
            self.assertIsNone(tasks.tasks[task.id].last_event)

    def test_watch_waits_for_an_in_flight_frame_without_extending_sampling(self):
        from screen_tools import ScreenJob

        args = dict(monitor=0, region=[0, 0, 3, 2], duration_ms=110, fps=10)

        def advance(seconds):
            nonlocal now
            now += max(0, seconds)

        def capture(*args, **kwargs):
            nonlocal now
            first = self.desktop.capture_monitor.call_count == 1
            if not first:
                now = 0.145
                if stop:
                    self.bridge.cancelled.set()  # Socket Stop while Qt is still delivering the frame.
                time.sleep(0.05)  # Hold the reply across worker polls, independent of the sampling clock.
            pixel = (255, 0, 0, 255) if first else (0, 0, 255, 255)
            return dict(monitor=0, region=dict(x=0, y=0), width=3, height=2, pixel_format="RGBA",
                        captured_at=0 if first else second, pixels=bytes(pixel) * 6)

        self.desktop.capture_monitor.side_effect = capture
        for second, stop, reason in ((0.101, False, "duration"), (0.110, False, "insufficient_samples"),
                                     (0.101, True, "cancelled")):
            with self.subTest(second=second, stop=stop):
                now = 0.0
                self.desktop.capture_monitor.reset_mock()
                job = ScreenJob("watch_region", args, clock=lambda: now)
                job.cancelled.wait = advance
                with patch("gaze_overlay.ScreenJob", return_value=job):
                    result = self.result(self.request("watch_region", arguments=args))
                self.assertEqual(result["stop_reason"], reason, result)
                self.assertEqual((self.desktop.capture_monitor.call_count, result["screenshot_pixels"]), (2, 12))
                self.assertEqual((result["frames_examined"], result["change_count"]),
                                 (2, 1) if reason == "duration" else (1, 0))

    def test_native_inspection_uses_raw_socket_capture_without_python(self):
        from PySide6.QtCore import QPoint
        from desktop_control import dispatch_action

        self.bridge.python_mode = None
        desktop = self.frame_desktop()
        args = dict(monitor=0, region=[2, 4, 3, 5], color="red")
        with patch('gaze_overlay.QCursor.pos', return_value=QPoint(-635, 210)):
            result = self.socket_turn(lambda agent: dispatch_action("inspect_region", args, agent.send, {}))
        self.assertTrue(result["ok"], result)
        self.assertEqual(self.bridge.permissions.require('agent', 'mouse_read').count, 0)
        self.assertEqual(result["largest"], [dict(bounds=[2, 4, 3, 5], center=[3, 6], pixels=15)])
        self.assertEqual(result["screenshot_pixels"], 15)
        desktop._capture_region.assert_called_once_with(-638, 204, 3, 5)
        desktop.key_hold.stop.assert_not_called()
        for profile in (ToolProfile.COMPANION, ToolProfile.CHAT):
            self.bridge = DesktopControlBridge(DesktopController(desktop), profile)
            self.assertFalse(self.request("inspect_region", arguments=args)["response"]["ok"])
        self.assertEqual(desktop._capture_region.call_count, 1)

    def reaction_desktop(self):
        desktop = self.frame_desktop()
        desktop.application.topLevelWidgets.return_value = []
        desktop.key_hold = KeyHolds(desktop.assert_focused_window_allowed)
        self.focus = self.enterContext(patch("gaze_overlay.active_x11_window_id", return_value=100))
        self.display = self.enterContext(patch("Xlib.display.Display")).return_value
        return desktop

    def test_foreground_reaction_can_use_only_recolored_annotations(self):
        desktop = self.reaction_desktop()
        desktop.press_keys = Mock(return_value={})
        desktop.draw_overlay(dict(monitor=0, elements=[dict(type="line", color="blue", stroke_width=8,
                                                            x1=0, y1=2, x2=20, y2=2)]))
        rule = dict(region=[0, 0, 3, 2], color="#69ff00", tolerance=0, press="k")
        args = dict(monitor=0, layers=["annotations"], color_mode="clown", rules=[rule], max_actions=1)
        result = self.result(self.request("react_to_screen", arguments=args))
        self.assertEqual(result["keys"], ["k"], result)
        desktop.press_keys.assert_called_once()
        desktop._capture_region.assert_not_called()

    def test_reaction_requires_permitted_focus_before_sampling(self):
        desktop = self.reaction_desktop()
        desktop.conversation_window.isVisible.return_value = True
        desktop.conversation_window.winId.return_value = 100
        args = dict(monitor=0, rules=[dict(region=[0, 0, 3, 2], color="red", press="k")], max_actions=1)
        for error in (None, RuntimeError("unknown focus")):
            self.focus.side_effect = error
            result = self.result(self.request("react_to_screen", arguments=args))
            self.assertFalse(result["ok"])
            self.display.close.assert_called_once()
            self.display.reset_mock()
        desktop._capture_region.assert_not_called()

    def test_reaction_rechecks_focus_when_a_queued_key_runs(self):
        desktop = self.reaction_desktop()
        desktop.press_keys = Mock(return_value={})

        def posted(child):
            if child["request"]["command"] == "keys":
                self.focus.return_value = 200

        self.bridge.request.connect(posted, Qt.ConnectionType.DirectConnection)
        args = dict(monitor=0, rules=[dict(region=[0, 0, 3, 2], color="red", press="k")], max_actions=1)
        result = self.result(self.request("react_to_screen", arguments=args))
        self.assertFalse(result["ok"])
        self.assertEqual((result["actions"], result["screenshot_pixels"]), (0, 6))
        desktop.press_keys.assert_not_called()
        self.display.close.assert_called_once()

    def test_socket_stop_during_final_focus_check_prevents_keyboard_delivery(self):
        import sys
        from types import SimpleNamespace

        desktop = self.reaction_desktop()
        keyboard = Mock()
        original = self.bridge.cancelled

        def focus(display):
            if desktop.key_hold.keyboard is keyboard:
                self.bridge.cancelled.set()  # Socket Stop arrives before its queued GUI command.
                self.request("resume_tools")
            return 100

        self.focus.side_effect = focus
        module = SimpleNamespace(Key=Enum("Key", "up"), KeyCode=Mock(), Controller=lambda: keyboard)
        args = dict(monitor=0, rules=[dict(region=[0, 0, 3, 2], color="red", press="k")], max_actions=1)
        with patch.dict(sys.modules, {"pynput.keyboard": module}):
            run = self.request("react_to_screen", arguments=args)
            self.assertTrue(self.request("resume_tools")["response"]["ok"])  # Already running.
            result = self.result(run)
        self.assertTrue(original.is_set())
        self.assertFalse(self.bridge.cancelled.is_set())
        self.assertEqual((result["stop_reason"], result["actions"], result["screenshot_pixels"]),
                         ("cancelled", 0, 6))
        keyboard.press.assert_not_called()
        keyboard.release.assert_not_called()
        self.display.close.assert_called_once()

    def test_reaction_keeps_focus_guard_after_a_completed_tap(self):
        import sys
        from types import SimpleNamespace

        desktop = self.reaction_desktop()
        keyboard = Mock()
        keyboard.release.side_effect = lambda key: setattr(self.focus, "return_value", 200)
        module = SimpleNamespace(Key=Enum("Key", "up"), KeyCode=Mock(), Controller=lambda: keyboard)
        rules = [dict(region=[0, 0, 3, 2], color="red", press="k")]
        with patch.dict(sys.modules, {"pynput.keyboard": module}):
            result = self.result(self.request("react_to_screen", arguments=dict(monitor=0, rules=rules, max_actions=2)))
        self.assertFalse(result["ok"])
        self.assertEqual(result["keys"], ["k"])
        keyboard.press.assert_called_once_with("k")
        keyboard.release.assert_called_once_with("k")
        desktop._capture_region.assert_called_once()
        self.display.close.assert_called_once()

    def test_native_job_stop_rejects_pending_tap_even_after_resume(self):
        desktop = self.reaction_desktop()
        desktop.press_keys = Mock(return_value={})
        pending = Event()

        def posted(child):
            if child["request"]["command"] == "keys":
                pending.set()

        self.bridge.request.connect(posted, Qt.ConnectionType.DirectConnection)
        args = dict(monitor=0, rules=[dict(region=[0, 0, 3, 2], color="red", press="k")], max_actions=1)
        run = self.request("react_to_screen", arguments=args)
        self.assertFalse(self.request("keys", keys=["x"])["response"]["ok"])
        self.assertFalse(self.script("print(1)")["response"]["ok"])
        self.wait(lambda: desktop._capture_region.called)
        self.assertTrue(pending.wait(1))
        self.request("stop_all_tools")
        self.request("resume_tools")
        result = self.result(run)
        self.assertEqual((result["stop_reason"], result["actions"], result["screenshot_pixels"]),
                         ("cancelled", 0, 6))
        self.assertEqual(result["frames_captured"], 1)
        desktop.press_keys.assert_not_called()

    def test_clean_reaction_rejects_focus_change_or_stop_before_grab(self):
        desktop = self.reaction_desktop()
        desktop.overlay.has_annotations = True
        desktop.conversation_window.isVisible.return_value = True
        desktop.conversation_window.winId.return_value = 200
        desktop.press_keys = Mock(return_value={})
        args = dict(monitor=0, rules=[dict(region=[0, 0, 3, 2], color="red", press="k")], max_actions=1)

        def pump():
            if desktop.overlay.show.called:
                self.focus.return_value = 100
            elif stop:
                self.request("stop_all_tools")
                self.request("resume_tools")
            else:
                self.focus.return_value = 200

        desktop.application.processEvents.side_effect = pump
        for stop in (False, True):
            with self.subTest(stop=stop):
                desktop.overlay.reset_mock()
                result = self.result(self.request("react_to_screen", arguments=args))
                self.assertEqual(result["stop_reason"], "cancelled" if stop else "error")
                self.assertEqual((result["actions"], result.get("screenshot_pixels", 0)), (0, 0))
                desktop._capture_region.assert_not_called()
                desktop.press_keys.assert_not_called()
                desktop.overlay.show.assert_called_once()
                desktop.overlay.raise_.assert_called_once()
                self.assertEqual(self.focus.return_value, 100)

    def test_stop_during_clean_capture_counts_the_frame_without_delivering_a_tap(self):
        desktop = self.reaction_desktop()
        desktop.press_keys = Mock(return_value={})
        args = dict(monitor=0, rules=[dict(region=[0, 0, 3, 2], color="red", press="k")], max_actions=1)

        def pump():
            if desktop._capture_region.called:
                if takeover:
                    self.bridge.interrupt_drag()
                else:
                    self.request("stop_all_tools")
                    self.request("resume_tools")

        desktop.application.processEvents.side_effect = pump
        for takeover in (False, True):
            with self.subTest(takeover=takeover):
                desktop._capture_region.reset_mock()
                desktop.overlay.has_annotations = True
                self.display.reset_mock()
                result = self.result(self.request("react_to_screen", arguments=args))
                self.assertEqual((result["stop_reason"], result["actions"]), ("cancelled", 0))
                self.assertEqual((result["frames_captured"], result["screenshot_pixels"]), (1, 6))
                desktop.press_keys.assert_not_called()
                self.display.close.assert_called_once()
                desktop.overlay.has_annotations = False
                check = self.request("inspect_region", arguments=dict(monitor=0, region=[0, 0, 1, 1]))
                self.assertTrue(self.result(check)["ok"])

    def test_completed_tap_is_counted_even_if_the_worker_times_out_during_delivery(self):
        desktop = self.reaction_desktop()

        def slow_tap(*args, **kwargs):
            time.sleep(0.3)
            return {}

        desktop.press_keys = Mock(side_effect=slow_tap)
        args = dict(monitor=0, rules=[dict(region=[0, 0, 3, 2], color="red", press="k")],
                    max_actions=2, stall_timeout_ms=200)
        result = self.result(self.request("react_to_screen", arguments=args))
        desktop.press_keys.assert_called_once()
        self.assertEqual((result["stop_reason"], result["actions"], result["keys"]), ("stalled", 1, ["k"]))
        self.assertGreaterEqual(result["elapsed_ms"], 300)

    def test_takeover_stops_reaction_and_rejects_late_work_from_the_turn(self):
        desktop = self.reaction_desktop()
        desktop.press_keys = Mock(return_value={})
        self.bridge.python_mode = None
        turn = time.monotonic_ns()
        args = dict(monitor=0, rules=[dict(region=[0, 0, 3, 2], color="red", press="k")], max_actions=5)
        run = self.request("react_to_screen", mouse_turn=turn, arguments=args)
        self.wait(lambda: desktop.press_keys.called)
        self.bridge.interrupt_drag()
        self.assertTrue(self.result(run)["cancelled"])
        self.assertEqual(run["response"]["actions"], 1)
        self.assertTrue(self.request("react_to_screen", mouse_turn=turn, arguments=args)["response"]["cancelled"])
        desktop.press_keys.assert_called_once_with(["k"], 0, "press", sandbox=True)

    def test_native_jobs_check_generation_and_arguments_on_the_bridge(self):
        args = dict(monitor=0, region=[2, 4, 3, 5], duration_ms=500)
        for generation in (None, "old"):
            self.assertFalse(self.request("watch_region", generation=generation, arguments=args)["response"]["ok"])
        result = self.request("watch_region", arguments=dict(args, command="keys"))["response"]
        self.assertFalse(result["ok"])
        self.desktop.capture_monitor.assert_not_called()

    def test_static_drawing_tracks_protected_window_geometry_and_visibility(self):
        screen = self.app.primaryScreen()
        window = QWidget(None, Qt.WindowType.FramelessWindowHint)
        self.addCleanup(window.close)
        window.setGeometry(5, 5, 20, 20)
        overlay = GazeOverlay(screen, (0, 0, 100, 50))
        self.addCleanup(overlay.close)
        overlay.protected_window = window
        overlay.annotation_canvas.fill(QColor("red"))
        overlay.has_annotations = True
        window.show()
        overlay.show()

        def alphas():
            # QWidget.grab() would repaint instead of checking the displayed pixels.
            image = screen.grabWindow(overlay.winId()).toImage()
            return tuple(image.pixelColor(x, 10).alpha() for x in (10, 50, 80))

        self.wait(lambda: alphas() == (0, 255, 255))
        window.move(45, 5)
        self.wait(lambda: alphas() == (255, 0, 255))
        window.resize(50, 20)
        self.wait(lambda: alphas() == (255, 0, 0))
        window.hide()
        self.wait(lambda: alphas() == (255, 255, 255))
        window.show()
        self.wait(lambda: alphas() == (255, 0, 0))

    def test_scripts_cannot_obscure_stop_or_pull_the_pointer_off_it(self):
        from PySide6.QtCore import QPoint
        desktop = self.frame_desktop()
        desktop.move_pointer = Mock(return_value={})
        window = desktop.conversation_window
        window.isVisible.return_value = True
        window.frameGeometry.return_value = QRect(5, 5, 50, 50)
        overlay = GazeOverlay(self.app.primaryScreen(), (0, 0, 100, 100))
        self.addCleanup(overlay.close)
        overlay.protected_window = window
        overlay.temporary_canvas = overlay.annotation_canvas.copy()
        overlay.temporary_canvas.fill(QColor("red"))
        rendered = overlay.grab().toImage()
        self.assertEqual(rendered.pixelColor(70, 70), QColor("red"))
        self.assertEqual(rendered.pixelColor(10, 10).alpha(), 0)
        with patch("gaze_overlay.QCursor.pos", return_value=QPoint(10, 10)):
            result = self.bridge.controller.dispatch({"command": "move", "monitor": 0, "x": 70, "y": 70},
                                                     sandbox=True)
        self.assertIn("Protected", result["error"])
        desktop.move_pointer.assert_not_called()

    @unittest.skipUnless(Path("/usr/bin/bwrap").exists(), "needs Bubblewrap")
    def test_binary_frames_retain_crop_metadata_and_use_job_local_clicks(self):
        self.enterContext(patch("gaze_overlay.check_clickable"))
        desktop = self.frame_desktop()
        desktop.move_pointer = Mock(return_value={})
        desktop.click = Mock(return_value={})
        self.bridge.python_mode = "control"
        result = self.result(self.script("""
frame = next(bg.frames(0, (15, 60, 480, 320)))
print(frame.shape, frame[0,0].tolist())
box = bg.call('screenshot_monitor', monitor=0, x=15, y=60, width=3, height=2)
print(box['image'].shape, box['image'][1,2].tolist(), box['captured_at'] > 0)
bg.call('click_in_screenshot', capture_id=box['capture_id'], x=1, y=1, button='left')
"""))
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["output"], "(320, 480, 3) [255, 0, 0]\n(2, 3, 4) [255, 0, 0, 255] True\n")
        desktop._capture_region.assert_called_with(-625, 260, 3, 2)
        self.assertEqual(result["screenshot_pixels"], 480 * 320 + 3 * 2)
        desktop._encode_pixmap.assert_not_called()
        desktop.overlay.flash_region.assert_not_called()
        desktop.move_pointer.assert_called_once_with(0, 16, 61)
        desktop.click.assert_called_once_with("left", 1, 0)
        stale = self.result(self.script("bg.call('click_in_screenshot',capture_id=2,x=1,y=1,button='left')"))
        self.assertIn("Unknown or expired", stale["output"])
        desktop.click.assert_called_once()

    @unittest.skipUnless(Path("/usr/bin/bwrap").exists(), "needs Bubblewrap")
    def test_temporary_layer_composes_before_clown_vision_and_is_removed_on_stop(self):
        desktop = self.frame_desktop()
        desktop.conversation_window.clown_vision_enabled.return_value = True
        desktop.overlay.annotation_canvas.setPixelColor(2, 2, QColor("green"))
        before = desktop.overlay.annotation_canvas.copy()
        run = self.script("""
bg.call('clear_overlays')
bg.call('draw_overlay', monitor=0, elements=[dict(type='line', x1=5, x2=20, y1=10, y2=10, color='blue')])
for mode in ('desktop','combined','overlays'):
    print(bg.call('screenshot_monitor', monitor=0, x=8, y=9, width=3, height=3, mode=mode)['image'][1,1].tolist())
print(next(bg.frames(0, (8,9,3,3), layers=['temporary'], color_mode='original'))[1,1].tolist())
""")
        result = self.result(run)
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["output"], "[0, 232, 255, 255]\n[105, 255, 0, 255]\n[105, 255, 0, 255]\n[0, 0, 255]\n")
        self.assertIsNone(desktop.overlay.temporary_canvas)
        run = self.script("""
bg.call('screenshot_monitor', monitor=0, x=0, y=0, width=9, height=8)
bg.call('draw_overlay', monitor=0, elements=[dict(type='text',x=0,y=20,text='live')])
while True: pass
""")
        self.wait(lambda: desktop.overlay.temporary_canvas is not None)
        self.bridge.set_enabled(False)
        self.assertTrue(run["response"]["cancelled"])
        self.assertEqual(run["response"]["screenshot_pixels"], 9 * 8)
        self.assertIsNone(desktop.overlay.temporary_canvas)
        self.assertEqual(desktop.overlay.annotation_canvas, before)

    def socket_turn(self, turn):
        from agent_control import AgentControl

        with tempfile.TemporaryDirectory() as directory, ThreadPoolExecutor(max_workers=1) as clients:
            path = Path(directory) / "desktop.sock"
            server = DesktopSocketServer(path, self.bridge)
            server.start()
            try:
                future = clients.submit(lambda: turn(AgentControl(path)))
                self.wait(future.done)
                return future.result()
            finally:
                server.stop()

    def test_socket_drag_survives_screenshot_and_inference_unless_user_takes_over(self):
        from Xlib import X
        import qwen_agent
        from test_mouse_buttons import fake_pointer, raw_event

        display, events = fake_pointer(self)
        desktop = self.frame_desktop()
        desktop.move_pointer_delta = Mock(return_value={})
        desktop.capture_crop = Mock(return_value={"image": "image", "monitor": 0, "width": 1, "height": 1,
                                                  "region": {"x": 3, "y": 4}})
        self.enterContext(patch.object(qwen_agent, "_screenshot_captures", {}))
        self.enterContext(patch.object(qwen_agent, "_next_capture_id", 1))

        def batch(identifier, *steps):
            calls = [{"name": name, "arguments": args} for name, args in steps]
            return {"tool_calls": [{"id": identifier, "function": {"name": "run_tools",
                    "arguments": json.dumps({"mode": "sequential", "calls": calls})}}]}

        def turn(agent):
            def ask(messages, tools):
                if not messages:
                    return batch("start", ("mouse_down", {"button": "left"}), ("screenshot_pointer", {}))
                if messages[-1]["tool_call_id"] == "start":
                    self.assertEqual(messages[-1]["content"][-1]["type"], "image_url")
                    self.assertEqual(agent.send({"command": "state"})["held_buttons"], ["left"])
                    if takeover:
                        events.append(raw_event(1))
                    return batch("end", ("move_pointer_delta", {"dx": 10, "dy": 0}),
                                 ("mouse_up", {"button": "left"}))
                results = json.loads(messages[-1]["content"])["results"]
                self.assertEqual(results[0]["result"]["ok"], not takeover)
                self.assertEqual(results[1]["result"]["released"], not takeover)
                return {"content": "Done"}

            qwen_agent.run_turn([], ask, lambda name, args: qwen_agent.call_desktop(name, args, agent.send),
                                check_running=agent.check, on_conversation_event=lambda event: None)

        for takeover in (False, True):
            with self.subTest(takeover=takeover):
                display.xtest_fake_input.reset_mock()
                desktop.move_pointer_delta.reset_mock()
                self.socket_turn(turn)
                self.assertEqual(desktop.move_pointer_delta.call_count, 0 if takeover else 1)
                self.assertEqual(display.xtest_fake_input.call_args_list,
                                 [call(X.ButtonPress, 1), call(X.ButtonRelease, 1)])

    def test_parallel_release_overtakes_motion_on_the_socket(self):
        from qwen_agent import call_desktop, run_turn
        from test_mouse_buttons import fake_pointer

        fake_pointer(self)
        self.desktop.assert_mouse_target_allowed = Mock()
        move = self.desktop.mouse_output.move_relative

        def turn(agent):
            released = Event()

            def desktop(name, args):
                if name == "move_mouse_relative" and args["dx"] == 30:
                    if not released.wait(1):
                        raise RuntimeError("Parallel release did not arrive")
                result = call_desktop(name, args, agent.send)
                if name == "mouse_up":
                    released.set()
                return result

            steps = [{"name": "mouse_down", "arguments": {"button": "left"}},
                     {"name": "move_mouse_relative", "arguments": {"dx": 30, "dy": 0, "duration": 0.05}},
                     {"name": "mouse_up", "arguments": {"button": button}},
                     {"name": "move_mouse_relative", "arguments": {"dx": 3, "dy": 0, "duration": 0.02}}]
            replies = iter(({"tool_calls": [{"id": "drag", "function": {"name": "run_tools",
                            "arguments": json.dumps({"mode": "parallel", "calls": steps})}}]}, {"content": "Done"}))
            history = []
            run_turn(history, lambda messages, tools: next(replies), desktop, check_running=agent.check,
                     on_conversation_event=lambda event: None)
            self.assertNotIn("_motion_submitted", json.dumps(history))
            summary = json.loads(next(m["content"] for m in history if m["role"] == "tool"))
            return [item["result"] for item in summary["results"]]

        for button, owned in (("left", True), ("right", False)):
            with self.subTest(button=button):
                move.reset_mock()
                down, first, up, later = self.socket_turn(turn)
                self.assertTrue(down["ok"])
                self.assertEqual(up["released"], owned)
                self.assertEqual(first.get("cancelled", False), owned)
                self.assertEqual(first["ok"], not owned)
                self.assertTrue(later["ok"])
                self.assertEqual(sum(packet.args[0] for packet in move.call_args_list), 3 if owned else 33)

    @unittest.skipUnless(Path("/usr/bin/bwrap").exists(), "needs Bubblewrap")
    def test_model_batch_runs_through_agent_control_and_returns_only_summary(self):
        from qwen_agent import call_desktop, run_turn

        def turn(agent):
            history = []
            step = {"name": "run_python", "arguments": {"code": (
                "import battlegazer as bg\nprint(next(bg.frames(0, (0,0,320,240))).shape)")}}
            replies = iter(({"tool_calls": [{"id": "batch", "function": {"name": "run_tools",
                "arguments": json.dumps({"mode": "sequential", "calls": [step]})}}]}, {"content": "Done"}))
            run_turn(history, lambda messages, tools: next(replies),
                     lambda name, args: call_desktop(name, args, agent.send),
                     check_running=agent.check, python_mode=agent.state()["python_sandbox"],
                     on_conversation_event=lambda event: None)
            return json.loads(next(m["content"] for m in history if m["role"] == "tool"))

        self.frame_desktop()
        result = self.socket_turn(turn)["results"][0]["result"]
        self.assertEqual(result, {"ok": True, "output": "(240, 320, 3)\n"})

    @unittest.skipUnless(Path("/usr/bin/bwrap").exists(), "needs Bubblewrap")
    def test_control_holds_belong_to_turn_and_takeover_cancels_script(self):
        from test_mouse_buttons import fake_pointer, raw_event
        _, events = fake_pointer(self)
        self.frame_desktop()
        self.bridge.python_mode = "control"
        turn = time.monotonic_ns()
        code = """
import battlegazer as bg
bg.call('screenshot_monitor', monitor=0, x=1, y=2, width=4, height=5)
bg.call('mouse_down', button='left')
"""
        result = self.result(self.request("run_python", mouse_turn=turn, code=code))
        self.assertTrue(result["ok"], result)
        self.assertEqual(list(self.bridge.buttons.held), ["left"])
        self.assertTrue(self.request("mouse_up", button="left", mouse_turn=turn)["response"]["released"])
        run = self.request("run_python", mouse_turn=turn, code=code + "\nwhile True: pass")
        self.wait(lambda: "left" in self.bridge.buttons.held)
        events.append(raw_event(1))
        self.bridge.buttons.drain()
        self.assertTrue(run["response"]["cancelled"])
        self.assertEqual(run["response"]["screenshot_pixels"], 4 * 5)
        self.assertFalse(self.bridge.buttons.held)
        self.assertTrue(self.request("run_python", mouse_turn=turn, code=code)["response"]["cancelled"])

    @unittest.skipUnless(Path('/usr/bin/bwrap').exists(), 'needs Bubblewrap')
    def test_revoke_after_script_exit_only_releases_its_own_turn_holds(self):
        from test_mouse_buttons import fake_pointer
        fake_pointer(self)
        self.desktop.assert_mouse_target_allowed = Mock()
        self.bridge.python_mode = 'control'
        turn = time.monotonic_ns()
        code = "import battlegazer as bg\nbg.call('mouse_down', button='left')"
        result = self.result(self.request('run_python', mouse_turn=turn, code=code))
        self.assertTrue(result['ok'], result)
        self.assertTrue(self.request('mouse_down', mouse_turn=turn, button='right')['response']['ok'])
        self.assertEqual(set(self.bridge.buttons.held), {'left', 'right'})
        self.bridge.permissions.revoke('agent', 'python')
        self.assertEqual(list(self.bridge.buttons.held), ['right'])

    def test_requires_opt_in_desktop_profile_and_current_generation(self):
        self.assertFalse(self.script("print(1)", timeout=26)["response"]["ok"])
        self.assertFalse(self.request("run_python", generation="old", code="print(1)")["response"]["ok"])
        for profile in ToolProfile:
            mode = None if profile is ToolProfile.DESKTOP else "control"
            self.bridge = DesktopControlBridge(DesktopController(self.desktop), profile, mode)
            self.assertNotIn("python_sandbox", self.request("agent_state")["response"])
            self.assertFalse(self.script("print(1)")["response"]["ok"])

    @unittest.skipUnless(Path('/usr/bin/bwrap').exists(), 'needs Bubblewrap')
    def test_pause_cancels_last_python_invocation_before_queued_input(self):
        self.bridge.python_mode = 'control'
        store = self.bridge.permissions
        grant = store.require('agent', 'python')
        store.manage(grant, total=1)
        posted = Event()
        self.bridge.request.connect(lambda _: posted.set(), Qt.ConnectionType.DirectConnection)
        run = self.script("bg.call('press_keys', keys=['x'])")
        self.assertTrue(posted.wait(3))
        store.manage(grant, enabled=False)
        self.assertTrue(self.result(run)['cancelled'])
        self.app.processEvents()
        self.desktop.press_keys.assert_not_called()
        self.assertNotIn(('agent', 'python'), store.grants)
        self.assertTrue(store.get('agent', 'keyboard_write'))

    @unittest.skipUnless(Path('/usr/bin/bwrap').exists(), 'needs Bubblewrap')
    def test_revoking_python_stops_held_keys_and_pending_scroll(self):
        from gaze_overlay import TimedDeltas
        self.bridge.python_mode = 'control'
        d = self.desktop
        d.press_keys.return_value = {}
        d.timed_scroller = TimedDeltas(Mock())
        def scroll(dx, dy, duration):
            d.timed_scroller.start(dx, dy, duration)
            return {}
        d.scroll.side_effect = scroll
        run = self.script("""
bg.call('press_keys', keys=['x'], action='hold', duration=1)
bg.call('scroll', dy=800, duration=5)
while True: pass
""")
        self.wait(lambda: d.timed_scroller.timer.isActive() or run['done'].is_set())
        self.assertTrue(d.timed_scroller.timer.isActive(), run.get('response'))
        d.key_hold.stop.reset_mock()
        self.bridge.permissions.revoke('agent', 'python')
        self.assertTrue(self.result(run)['cancelled'])
        d.key_hold.stop.assert_called_once()
        self.assertFalse(d.timed_scroller.timer.isActive())
        self.assertFalse(self.bridge.access.held('agent'))

    @unittest.skipUnless(Path("/usr/bin/bwrap").exists(), "needs Bubblewrap")
    def test_gui_stop_reaps_busy_worker_and_invalidates_old_generation(self):
        processes = []
        launch = subprocess.Popen
        def record(*args, **kwargs):
            processes.append(launch(*args, **kwargs))
            return processes[-1]
        self.enterContext(patch("python_sandbox.subprocess.Popen", side_effect=record))
        self.desktop.control_bridge = self.bridge
        self.desktop.voice = None
        generation = self.bridge.generation
        run = self.script("bg.call('desktop_state')\nwhile True: pass")
        self.wait(lambda: self.desktop.desktop_state.called)
        self.assertFalse(self.script("print(1)")["response"]["ok"])
        OverlayApplication.set_agent_enabled(self.desktop, False)
        self.assertTrue(run["response"]["cancelled"])
        self.assertFalse(self.script("print(1)")["response"]["ok"])
        self.wait(lambda: processes[0].returncode is not None, timeout=1)
        self.assertNotEqual(processes[0].returncode, 0)
        OverlayApplication.set_agent_enabled(self.desktop, True)
        self.assertFalse(self.request("run_python", generation=generation, code="print(1)")["response"]["ok"])
        self.assertEqual(self.result(self.script("print('new')"))["output"], "new\n")

    @unittest.skipUnless(Path("/usr/bin/bwrap").exists(), "needs Bubblewrap")
    def test_stop_discards_rpc_even_if_gui_resumes_before_dispatch(self):
        posted = Event()
        self.bridge.request.connect(lambda _: posted.set(), Qt.ConnectionType.DirectConnection)
        run = self.script("bg.call('desktop_state')")
        self.assertTrue(posted.wait(3))
        self.request("stop_all_tools")
        self.request("resume_tools")
        self.assertTrue(self.result(run)["cancelled"])
        self.desktop.desktop_state.assert_not_called()

    @unittest.skipUnless(Path("/usr/bin/bwrap").exists(), "needs Bubblewrap")
    def test_control_script_steers_while_accelerating_and_releases_keys_on_exit(self):
        desktop = self.frame_desktop()
        desktop.application = self.app
        desktop.key_hold = KeyHolds(desktop.assert_focused_window_allowed)
        self.bridge.python_mode = "control"
        key = Enum("Key", "up left right")
        keyboard = Mock()
        self.enterContext(patch.dict("sys.modules", {"pynput.keyboard": Mock(Key=key, Controller=lambda: keyboard)}))
        self.enterContext(patch("gaze_overlay.active_x11_window_id", return_value=0x200))
        display = self.enterContext(patch("Xlib.display.Display")).return_value
        display.get_input_focus.return_value.focus = display.create_resource_object.return_value

        desktop.press_keys(["a"], 1, "hold")
        result = self.result(self.script("""
bg.call('press_keys', keys=['up'], action='hold', duration=1)
bg.call('press_keys', keys=['left'], duration=0.03)
bg.call('press_keys', keys=['right'], action='hold', duration=1)
bg.call('press_keys', keys=['right'], action='release')
bg.call('press_keys', keys=['b'])
"""))
        self.assertTrue(result["ok"], result)
        self.assertEqual(keyboard.method_calls, [
            call.press("a"), call.release("a"), call.press(key.up),
            call.press(key.left), call.release(key.left), call.press(key.right), call.release(key.right),
            call.press("b"), call.release("b"), call.release(key.up)])

        keyboard.reset_mock()
        result = self.result(self.script("""
bg.call('press_keys', keys=list('abcdefgh'), action='hold', duration=1)
bg.call('press_keys', keys=['i'])
"""))
        self.assertFalse(result["ok"])
        self.assertIn("at most 8 keys", result["output"])
        self.assertEqual(keyboard.press.call_args_list, [call(k) for k in "abcdefgh"])
        self.assertEqual(keyboard.release.call_args_list, [call(k) for k in "hgfedcba"])

    @unittest.skipUnless(Path("/usr/bin/bwrap").exists(), "needs Bubblewrap")
    def test_control_script_must_release_before_repeating_a_hold(self):
        self.bridge.python_mode = 'control'
        self.desktop.press_keys.return_value = {}
        hold = "bg.call('press_keys', keys=['up'], action='hold', duration=1)"
        release = "bg.call('press_keys', keys=['up'], action='release')"
        denied = self.result(self.script(f'{hold}\n{hold}'))
        self.assertFalse(denied['ok'])
        self.assertIn('RuntimeError: key already held', denied['output'])
        self.desktop.press_keys.assert_called_once()
        self.assertFalse(self.bridge.access.held('agent'))
        allowed = self.result(self.script(f'{hold}\n{release}\n{hold}'))
        self.assertTrue(allowed['ok'], allowed)

    @unittest.skipUnless(Path("/usr/bin/bwrap").exists(), "needs Bubblewrap")
    def test_broker_gates_tools_and_uses_existing_typing_path(self):
        result = self.result(self.script("""
for name in ['click', 'mouse_down', 'mouse_up', 'finish_mouse_turn', 'resume_tools',
             'run_python', 'take_typed_messages', 'type_text', 'press_keys',
             'watch_region', 'inspect_region', 'react_to_screen']:
    try:
        bg.call(name, text='blocked')
    except RuntimeError:
        continue
    raise AssertionError(name)
print(bg.call('desktop_state', command='type', text='blocked')['gaze'])
"""))
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["output"], "None\n")
        self.desktop.type_text.assert_not_called()
        self.desktop.click.assert_not_called()
        self.desktop.press_keys.assert_not_called()
        self.bridge.python_mode = "control"
        self.desktop.type_text.return_value = {}
        result = self.result(self.script("print(bg.call('type_text', text='123456789')['characters'])"))
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["output"], "9\n")
        self.assertEqual(''.join(c.args[0] for c in self.desktop.type_text.call_args_list), '123456789')

    @unittest.skipUnless(Path('/usr/bin/bwrap').exists(), 'needs Bubblewrap')
    def test_broker_input_reads_require_independent_filtered_grants(self):
        from test_desktop_access import authorize
        code = "print(bg.call('read_input', device='keyboard')['pressed'])"
        self.assertFalse(self.result(self.script(code))['ok'])
        authorize(self.bridge, [dict(kind='keyboard_read', keys=['right'])])
        self.bridge.access.monitor.record('keyboard', 'x', True)
        self.bridge.access.monitor.record('keyboard', 'right', True)
        result = self.result(self.script(code))
        self.assertEqual(result['output'], "['right']\n")
        self.assertTrue(result['input_observed'])
