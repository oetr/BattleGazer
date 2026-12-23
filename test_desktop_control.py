from __future__ import annotations

import base64
import sys
import tempfile
import time
import types
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from unittest.mock import Mock, call, patch

from desktop_control import CANVAS_Z, LAYER_PRESETS, ToolProfile

from gaze_overlay import (
    DesktopController, DesktopControlBridge, DesktopSocketServer, KeyHolds, OverlayApplication, TimedPress,
    clown_vision_image, overlay_local_rect, paint_annotation,
    global_to_monitor_local, monitor_local_to_global, screenshot_crop, screenshot_image,
)
from voice_input import SpeechEvent, VoiceInput


class KeyboardHoldTests(unittest.TestCase):
    def setUp(self):
        from enum import Enum
        from PySide6.QtWidgets import QApplication

        self.app = QApplication.instance() or QApplication([])
        self.keyboard = Mock()
        self.key = Enum("Key", "up left right")
        module = types.SimpleNamespace(Key=self.key, KeyCode=Mock(), Controller=lambda: self.keyboard)
        self.enterContext(patch.dict(sys.modules, {"pynput.keyboard": module}))
        self.clock = self.enterContext(patch("gaze_overlay.time.monotonic", return_value=100.0))
        self.focus = self.enterContext(patch("gaze_overlay.active_x11_window_id", return_value=0x200))
        self.display = self.enterContext(patch("Xlib.display.Display")).return_value
        self.display.get_input_focus.return_value.focus = self.display.create_resource_object.return_value
        self.desktop = object.__new__(OverlayApplication)
        self.desktop.key_hold = KeyHolds(self.desktop.assert_focused_window_allowed)
        self.desktop.timed_scroller = self.desktop.mouse_hold = Mock()
        self.bridge = DesktopControlBridge(DesktopController(self.desktop))
        self.addCleanup(self.bridge.stop_tools)

    def test_continuous_acceleration_during_independent_steering(self):
        press = self.desktop.press_keys
        press(["up"], 1, "hold")
        press(["up", "left"], 0.3)
        self.clock.return_value = 100.4
        self.desktop.key_hold.tick()
        press(["right"], 1, "hold")
        press(["right"], action="release")
        self.clock.return_value = 100.8
        press(["up"], 1, "hold")
        self.clock.return_value = 101.2
        self.desktop.key_hold.tick()
        self.assertEqual(self.keyboard.method_calls, [
            call.press(self.key.up), call.press(self.key.left), call.release(self.key.left),
            call.press(self.key.right), call.release(self.key.right)])
        self.clock.return_value = 101.9
        self.desktop.key_hold.tick()
        self.assertEqual(self.keyboard.method_calls[-1], call.release(self.key.up))
        self.display.close.assert_called_once()

    def test_task_tap_checks_lane_target_and_pinned_focus_again_before_delivery(self):
        desktop = self.desktop
        desktop.control_bridge = self.bridge
        desktop.mouse_hold.timer.isActive.return_value = False
        desktop.timed_scroller.timer.isActive.return_value = False
        target = (0x200, 30, "Player")
        desktop.task_target = Mock(return_value=target)
        self.bridge.typing = {}
        with self.assertRaisesRegex(ValueError, "busy"):
            desktop.task_tap({"press": "up"}, target, 101)
        self.bridge.typing = None
        with self.assertRaisesRegex(ValueError, "target changed"):
            desktop.task_tap({"press": "up"}, (0x300, 30, "Player"), 101)
        self.focus.side_effect = [0x200, 0x300]
        with self.assertRaisesRegex(ValueError, "window changed"):
            desktop.task_tap({"press": "up"}, target, 101)
        self.keyboard.press.assert_not_called()
        self.focus.side_effect = None
        desktop.task_tap({"press": "up"}, target, 101)
        self.assertEqual(self.keyboard.method_calls, [call.press(self.key.up), call.release(self.key.up)])

    def test_stop_focus_loss_and_typing_end_holds(self):
        from PySide6.QtTest import QTest

        for reason in ("stop", "focus", "type"):
            with self.subTest(reason=reason):
                self.focus.return_value = 0x200
                self.keyboard.reset_mock()
                self.desktop.press_keys(["up", "left"], 1, "hold")
                if reason == "focus":
                    self.focus.return_value = 0x300
                    for _ in range(20):
                        self.desktop.press_keys(["right"], action="release")
                        QTest.qWait(10)
                        if self.keyboard.release.called:
                            break
                elif reason == "type":
                    self.desktop.type_text("hello")
                else:
                    self.bridge.stop_tools()
                self.desktop.press_keys(["up"], action="release")
                self.assertEqual(self.keyboard.method_calls, [
                    call.press(self.key.up), call.press(self.key.left),
                    call.release(self.key.left), call.release(self.key.up),
                ] + ([call.type("hello")] if reason == "type" else []))

    def test_invalid_actions_and_partial_press_failure(self):
        for action, duration in (("hold", 0), ("hold", 2), ("release", 0.1), ("unknown", 0)):
            with self.assertRaises(ValueError):
                self.desktop.press_keys(["up"], duration, action)
        self.assertFalse(self.keyboard.method_calls)
        self.keyboard.press.side_effect = [None, RuntimeError("Device lost")]
        with self.assertRaisesRegex(RuntimeError, "Device lost"):
            self.desktop.press_keys(["up", "left"], 1, "hold")
        self.assertEqual(self.keyboard.release.call_args_list, [call(self.key.left), call(self.key.up)])

    def test_stop_reports_pending_release_and_retries_only_the_failed_key(self):
        def stop():
            envelope = dict(request=dict(command="stop_all_tools"), done=Event(), expired=Event(),
                            cancelled=self.bridge.cancelled, generation=self.bridge.generation)
            self.bridge.execute(envelope)
            return envelope["response"]

        self.desktop.press_keys(["up", "left"], 1, "hold")
        self.keyboard.release.side_effect = [RuntimeError("not submitted"), None, None]
        with patch("sys.stderr"):
            response = stop()
        self.assertFalse(response["ok"])
        self.assertIn("Keyboard release pending", response["error"])
        self.assertEqual(self.keyboard.release.call_args_list, [call(self.key.left), call(self.key.up)])
        self.assertTrue(self.desktop.key_hold.timer.isActive())
        self.display.close.assert_not_called()
        self.assertTrue(stop()["ok"])
        self.assertEqual(self.keyboard.release.call_args_list[-1:], [call(self.key.left)])
        self.assertEqual(self.keyboard.release.call_count, 3)
        self.display.close.assert_called_once()

    def test_disable_retries_keyboard_release_before_event_loop_exit(self):
        self.desktop.press_keys(["up"], 1, "hold")
        self.keyboard.release.side_effect = [RuntimeError("not submitted"), None]
        with patch("sys.stderr"):
            self.bridge.set_enabled(False)
        self.assertEqual(self.keyboard.release.call_args_list, [call(self.key.up), call(self.key.up)])
        self.assertFalse(self.desktop.key_hold.deadlines)

    def test_disable_still_releases_keys_when_timed_mouse_release_raises(self):
        mouse = Mock()
        mouse.release.side_effect = RuntimeError("mouse release failed")
        self.desktop.mouse_hold = TimedPress()
        self.desktop.mouse_hold.start(mouse, ["left"], 1)
        self.desktop.press_keys(["up"], 1, "hold")
        self.keyboard.release.side_effect = [RuntimeError("not submitted"), None]
        with patch("sys.stderr"), self.assertRaisesRegex(RuntimeError, "mouse release failed"):
            self.bridge.set_enabled(False)
        mouse.release.assert_called_once_with("left")
        self.assertEqual(self.keyboard.release.call_args_list, [call(self.key.up), call(self.key.up)])
        self.assertFalse(self.desktop.key_hold.deadlines)
        self.assertFalse(self.desktop.key_hold.timer.isActive())
        self.display.close.assert_called_once()


class RelativeMotionTests(unittest.TestCase):
    def setUp(self):
        from PySide6.QtCore import QPoint, QRect
        from PySide6.QtWidgets import QApplication

        self.app = QApplication.instance() or QApplication([])
        desktop = object.__new__(OverlayApplication)
        desktop.conversation_window = types.SimpleNamespace(
            isVisible=lambda: True, winId=lambda: 0x100, frameGeometry=lambda: QRect(20, 20, 50, 50))
        desktop.mouse_output = Mock()
        desktop.timed_scroller, desktop.key_hold, desktop.mouse_hold = Mock(), Mock(), Mock()
        self.output = desktop.mouse_output
        self.bridge = DesktopControlBridge(DesktopController(desktop))
        from test_desktop_access import authorize
        authorize(self.bridge)
        self.cursor = self.enterContext(patch("gaze_overlay.QCursor.pos", return_value=QPoint(1, 1)))
        self.focus = self.enterContext(patch("gaze_overlay.active_x11_window_id", return_value=0x200))
        self.display = self.enterContext(patch("Xlib.display.Display")).return_value
        self.clock = self.enterContext(patch("gaze_overlay.time.monotonic", return_value=100.0))
        self.addCleanup(self.bridge.stop_tools)

    def request(self, command="move_mouse_relative", **fields):
        envelope = {"request": {"command": command, **fields}, "done": Event(), "expired": Event(),
                    "cancelled": self.bridge.cancelled, "generation": self.bridge.generation}
        self.bridge.execute(envelope)
        return envelope

    def test_baseline_counts_are_independent_of_cursor_and_monitor_bounds(self):
        for dx, dy in [(0, -5), (0, 5), (10, 0), (-10, 0), (0, -50)]:
            response = self.request(dx=dx, dy=dy)["response"]
            self.assertEqual(response, {"ok": True, "dx": dx, "dy": dy,
                                        "duration": 0, "units": "mouse_counts"})
        self.assertEqual(self.output.move_relative.call_args_list, [
            call(0, -5), call(0, 5), call(10, 0), call(-10, 0), call(0, -50)])

    def test_invalid_or_unavailable_motion_never_starts(self):
        for fields in ({"dx": 1}, {"dx": 0, "dy": 0}, {"dx": True, "dy": 1}, {"dx": 0, "dy": 1.5},
                       {"dx": -2401, "dy": 0}, {"dx": 1, "dy": 0, "duration": float("nan")},
                       {"dx": 0, "dy": 1, "duration": 11}):
            self.assertFalse(self.request(**fields)["response"]["ok"], fields)
        self.output.require_native_motion.side_effect = RuntimeError("Unavailable")
        self.assertEqual(self.request(dx=5, dy=0, duration=1)["response"]["error"], "Unavailable")
        self.output.move_relative.assert_not_called()

    def test_timed_motion_holds_input_until_completion_and_preserves_totals(self):
        pending = self.request(dx=-13, dy=5, duration=1)
        self.assertFalse(self.request(dx=1, dy=0)["response"]["ok"])
        for now in (100.25, 100.5, 100.99):
            self.clock.return_value = now
            self.bridge.motion_steps.tick()
            self.assertFalse(pending["done"].is_set())
        self.clock.return_value = 101
        self.bridge.motion_steps.tick()
        self.assertTrue(pending["response"]["ok"])
        packets = [packet.args for packet in self.output.move_relative.call_args_list]
        self.assertGreater(len(packets), 1)
        self.assertNotIn((0, 0), packets)
        self.assertEqual(tuple(map(sum, zip(*packets))), (-13, 5))
        self.display.close.assert_called_once()

    def test_physical_mouse_motion_reports_takeover_and_stops_scheduled_motion(self):
        pending = self.request(dx=12, dy=0, duration=1)
        self.bridge.access.monitor.record("mouse", "motion", (1, 0))
        self.assertEqual(pending["response"], dict(ok=False, cancelled=True, error="physical takeover"))
        self.clock.return_value += 1
        self.bridge.motion_steps.tick()
        self.output.move_relative.assert_not_called()
        self.display.close.assert_called_once()

    def test_motion_stops_on_focus_change_protected_pointer_or_device_failure(self):
        from PySide6.QtCore import QPoint

        self.focus.return_value = 0x100
        self.assertIn("Protected", self.request(dx=1, dy=0)["response"]["error"])
        for cause in ("Active window changed", "Protected", "Device lost"):
            with self.subTest(cause=cause):
                self.cursor.return_value = QPoint(1, 1)
                self.focus.return_value = 0x200
                pending = self.request(dx=0, dy=-50, duration=1)
                if cause == "Active window changed":
                    self.focus.return_value = 0x300
                elif cause == "Protected":
                    self.cursor.return_value = QPoint(25, 25)
                else:
                    self.output.move_relative.side_effect = RuntimeError(cause)
                self.clock.return_value += 0.5
                self.bridge.motion_steps.tick()
                self.assertIn(cause, pending["response"]["error"])
                self.clock.return_value += 0.5
                self.bridge.motion_steps.tick()
        self.assertEqual(self.output.move_relative.call_count, 1)

    def test_takeover_cancels_active_and_late_drag_work_but_not_other_holds(self):
        from test_mouse_buttons import fake_pointer, raw_event
        display, events = fake_pointer(self)
        turn = time.monotonic_ns()
        for button in ("left", "right"):
            self.assertTrue(self.request("mouse_down", button=button, mouse_turn=turn)["response"]["ok"])
        pending = self.request(dx=100, dy=0, duration=1, mouse_turn=turn)
        events.append(raw_event(1))
        self.clock.return_value += 0.5
        self.bridge.motion_steps.tick()
        self.assertTrue(pending["response"]["cancelled"])
        self.output.move_relative.assert_not_called()
        for command in ("move", "move_delta", "move_mouse_relative", "mouse_down", "click"):
            self.assertTrue(self.request(command, mouse_turn=turn)["response"]["cancelled"])
        up = self.request("mouse_up", button="left", mouse_turn=turn)["response"]
        self.assertFalse(up["released"])
        self.assertEqual(up["held_buttons"], ["right"])
        self.assertTrue(self.request("finish_mouse_turn", mouse_turn=turn)["response"]["ok"])
        self.assertFalse(self.bridge.buttons.held)
        self.assertTrue(self.request(dx=5, dy=0, mouse_turn=time.monotonic_ns())["response"]["ok"])
        self.output.move_relative.assert_called_once_with(5, 0)

    def test_explicit_up_can_end_timed_motion_and_stop_and_disable_release_once(self):
        from Xlib import X
        from test_mouse_buttons import fake_pointer
        display, _ = fake_pointer(self)
        for end in ("mouse_up", "stop_all_tools", "disable"):
            display.xtest_fake_input.reset_mock()
            self.assertTrue(self.request("mouse_down", button="middle")["response"]["ok"])
            pending = self.request(dx=100, dy=0, duration=1)
            if end == "disable":
                self.bridge.set_enabled(False)
            else:
                self.assertTrue(self.request(end, button="middle")["response"]["ok"])
                self.request("resume_tools")
            self.assertTrue(pending["response"]["cancelled"])
            self.assertEqual(display.xtest_fake_input.call_args_list,
                             [call(X.ButtonPress, 2), call(X.ButtonRelease, 2)])
        self.output.move_relative.assert_not_called()

    def test_failed_release_cancels_motion_and_remains_owned_until_stop_succeeds(self):
        from test_mouse_buttons import fake_pointer
        display, _ = fake_pointer(self)
        turn = time.monotonic_ns()
        self.assertTrue(self.request("mouse_down", button="left", mouse_turn=turn)["response"]["ok"])
        pending = self.request(dx=100, dy=0, duration=1, mouse_turn=turn)
        display.xtest_fake_input.side_effect = RuntimeError("not submitted")
        up = self.request("mouse_up", button="left", mouse_turn=turn)["response"]
        self.assertIn("not submitted", up["error"])
        self.assertTrue(pending["response"]["cancelled"])
        self.assertIn("pending", self.request(dx=10, dy=0)["response"]["error"])
        for command in ("finish_mouse_turn", "stop_all_tools"):
            result = self.request(command, mouse_turn=turn)["response"]
            self.assertFalse(result["ok"])
            self.assertIn("pending", result["error"])
            self.assertEqual(self.bridge.buttons.held, {"left": turn})
        display.xtest_fake_input.side_effect = None
        self.assertTrue(self.request("stop_all_tools")["response"]["ok"])
        self.assertFalse(self.bridge.buttons.held)
        self.output.move_relative.assert_not_called()

    def test_disable_retries_release_without_waiting_for_the_event_loop(self):
        from test_mouse_buttons import fake_pointer
        display, _ = fake_pointer(self)
        self.assertTrue(self.request("mouse_down", button="left")["response"]["ok"])
        display.xtest_fake_input.side_effect = [RuntimeError("not submitted"), None]
        self.bridge.set_enabled(False)
        self.assertFalse(self.bridge.buttons.held)
        self.assertEqual(display.xtest_fake_input.call_count, 3)

    def test_already_pressed_button_prevents_queued_drag_and_screenshot_click_move(self):
        from Xlib import X
        from test_mouse_buttons import fake_pointer
        display, _ = fake_pointer(self)
        display.screen().root.query_pointer.return_value.mask = X.Button1Mask
        self.bridge.controller.desktop.move_pointer = Mock(return_value={})
        result = self.request("move", click_button="left", monitor=0, x=1, y=2)["response"]
        self.assertIn("already down", result["error"])
        turn = time.monotonic_ns()
        self.assertFalse(self.request("mouse_down", button="left", mouse_turn=turn)["response"]["ok"])
        self.assertTrue(self.request("move", mouse_turn=turn)["response"]["cancelled"])
        self.bridge.controller.desktop.move_pointer.assert_not_called()
        display.xtest_fake_input.assert_not_called()

    def test_stop_discards_unsent_motion_and_blocks_new_input_until_resume(self):
        pending = self.request(dx=100, dy=0, duration=1)
        self.clock.return_value += 0.5
        self.bridge.motion_steps.tick()
        self.assertTrue(self.request("stop_all_tools")["response"]["ok"])
        self.assertTrue(pending["response"]["cancelled"])
        self.assertTrue(self.request(dx=10, dy=0)["response"]["cancelled"])
        self.clock.return_value += 1
        self.bridge.motion_steps.tick()
        self.output.move_relative.assert_called_once_with(50, 0)
        self.request("resume_tools")
        self.assertTrue(self.request(dx=0, dy=1)["response"]["ok"])


class DesktopControlTests(unittest.TestCase):
    def test_restricted_gui_profiles_gate_commands_before_dispatch_or_typing(self) -> None:
        from PySide6.QtWidgets import QApplication

        app = QApplication.instance() or QApplication([])
        desktop = Mock()
        desktop.draw_overlay.return_value = {"elements": 1}
        desktop.take_typed_messages.return_value = [{"text": "hello"}]
        for profile in (ToolProfile.COMPANION, ToolProfile.CHAT):
            bridge = DesktopControlBridge(DesktopController(desktop), profile)
            if profile is ToolProfile.COMPANION:
                from test_desktop_access import authorize
                authorize(bridge)

            def request(command, **fields):
                envelope = {"request": {"command": command, **fields}, "done": Event(),
                            "expired": Event(), "cancelled": Event(), "generation": bridge.generation}
                bridge.execute(envelope)
                return envelope["response"]

            with self.subTest(profile=profile):
                self.assertEqual(request("agent_state")["profile"], profile.value)
                self.assertEqual(request("take_typed_messages")["messages"], [{"text": "hello"}])
                for command in ("state", "screenshot_pointer", "click", "type", "scroll",
                                "move_mouse_relative", "mouse_down", "mouse_up", "finish_mouse_turn",
                                "navigate_conversation"):
                    self.assertFalse(request(command, text="blocked")["ok"], command)
                self.assertIsNone(bridge.typing)
                self.assertFalse(bridge.type_timer.isActive())
                self.assertEqual(request("draw_overlay", monitor=0, elements=[{}])["ok"],
                                 profile is ToolProfile.COMPANION)
        desktop.draw_overlay.assert_called_once()
        desktop.click.assert_not_called()
        desktop.mouse_output.require_native_motion.assert_not_called()
        desktop.type_text.assert_not_called()

    def test_server_survives_client_disconnect_during_response(self) -> None:
        class Stream:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def readline(self, size: int) -> bytes:
                return b'{"command":"state"}\\n'

            def write(self, data: bytes) -> int:
                raise BrokenPipeError("client disconnected")

            def flush(self) -> None:
                pass

        class Connection:
            def settimeout(self, timeout):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def makefile(self, mode: str) -> Stream:
                return Stream()

        class Listener:
            accepts = 0

            def accept(self):
                self.accepts += 1
                if self.accepts == 1:
                    return Connection(), None
                raise OSError("stop accepting")

        class Signal:
            def emit(self, envelope: dict[str, object]) -> None:
                envelope["response"] = {"ok": True}
                envelope["done"].set()

        from threading import Event, Lock
        listener = Listener()
        server = DesktopSocketServer(Path("unused"), types.SimpleNamespace(
            request=Signal(), cancelled=Event(), generation="test", lock=Lock()))
        server.server = listener
        server.serve()
        server.clients.shutdown(wait=True)
        self.assertEqual(listener.accepts, 2)

    def test_typing_keeps_control_responsive_and_can_be_stopped(self) -> None:
        from PySide6.QtWidgets import QApplication
        from desktop_control import send_command

        app = QApplication.instance() or QApplication([])
        typed = []
        stopped = []
        desktop = types.SimpleNamespace(
            type_text=lambda text: (typed.append(text), {"characters": len(text)})[1],
            desktop_state=lambda: {"available": True},
            timed_scroller=types.SimpleNamespace(stop=lambda: stopped.append("scroll")),
            key_hold=types.SimpleNamespace(stop=lambda: (stopped.append("keys"), True)[1]),
            mouse_hold=types.SimpleNamespace(stop=lambda: stopped.append("mouse")),
        )
        bridge = DesktopControlBridge(DesktopController(desktop))

        from test_desktop_access import authorize
        authorize(bridge)

        def wait(future):
            deadline = time.monotonic() + 3
            while not future.done() and time.monotonic() < deadline:
                app.processEvents()
                time.sleep(0.001)
            return future.result(timeout=0.1)

        with tempfile.TemporaryDirectory() as directory, ThreadPoolExecutor(max_workers=3) as clients:
            path = Path(directory) / "control.sock"
            server = DesktopSocketServer(path, bridge)
            server.start()
            try:
                typing = clients.submit(send_command, {"command": "type", "text": "x" * 100000}, path)
                deadline = time.monotonic() + 3
                while not typed and time.monotonic() < deadline:
                    app.processEvents()
                    time.sleep(0.001)
                self.assertTrue(typed)
                state = clients.submit(send_command, {"command": "state"}, path)
                self.assertTrue(wait(state)["available"])
                self.assertFalse(typing.done())
                stop = clients.submit(send_command, {"command": "stop_all_tools"}, path)
                self.assertTrue(wait(stop)["ok"])
                result = wait(typing)
                self.assertTrue(result["cancelled"])
                self.assertEqual(result["characters"], len("".join(typed)))
                self.assertLess(result["characters"], 100000)
                self.assertCountEqual(stopped, ["scroll", "keys", "mouse"])
                rejected = clients.submit(send_command, {"command": "type", "text": "late"}, path)
                self.assertTrue(wait(rejected)["cancelled"])
                resume = clients.submit(send_command, {"command": "resume_tools"}, path)
                self.assertTrue(wait(resume)["ok"])
                resumed = clients.submit(send_command, {"command": "type", "text": "new"}, path)
                self.assertTrue(wait(resumed)["ok"])
                self.assertEqual(typed[-1], "new")

                generation = bridge.generation
                bridge.set_enabled(False)
                for command in ("resume_tools", "state", "type"):
                    blocked = clients.submit(send_command, {"command": command, "text": "blocked"}, path)
                    self.assertTrue(wait(blocked)["cancelled"])
                bridge.set_enabled(True)
                stale = clients.submit(send_command, {
                    "command": "type", "text": "stale", "generation": generation,
                }, path)
                self.assertTrue(wait(stale)["cancelled"])
                fresh = clients.submit(send_command, {"command": "type", "text": "fresh"}, path)
                self.assertTrue(wait(fresh)["ok"])
                self.assertEqual(typed[-1], "fresh")
            finally:
                server.stop()

    def test_speech_event_dispatch_preserves_metadata_and_acknowledges(self) -> None:
        voice = VoiceInput()
        event = SpeechEvent(1, "open that", {"monitor": 1, "x": 4, "y": 6},
                            {"monitor": 0, "x": 8, "y": 9}, "draft-1", 20, 80, 900)
        with voice._lock:
            voice._revision = 1
            voice._events.append(event)
        desktop = type("Desktop", (), {"voice": voice})()
        controller = DesktopController(desktop)
        response = controller.dispatch({"command": "speech_events", "since": 0})
        self.assertTrue(response["ok"])
        self.assertEqual(response["events"][0]["gaze"], {"monitor": 1, "x": 4, "y": 6})
        self.assertEqual(response["events"][0]["silence_before_ms"], 900)
        self.assertEqual(controller.dispatch({"command": "acknowledge_speech", "revision": 1}), {"ok": True})
        self.assertEqual(voice.events_since(0), [])

    def test_speech_event_commands_validate_revision_inputs(self) -> None:
        controller = DesktopController(type("Desktop", (), {"voice": VoiceInput()})())
        for command, key, invalid in (("speech_events", "since", True),
                                      ("acknowledge_speech", "revision", -1)):
            response = controller.dispatch({"command": command, key: invalid})
            self.assertFalse(response["ok"])

    def test_annotation_canvas_draw_erase_and_clear(self) -> None:
        from PySide6.QtCore import Qt
        from PySide6.QtGui import QImage
        from PySide6.QtWidgets import QApplication

        app = QApplication.instance() or QApplication([])
        canvas = QImage(80, 60, QImage.Format.Format_ARGB32_Premultiplied)
        canvas.fill(Qt.GlobalColor.transparent)
        bounds = (-40, 10, 80, 60)

        paint_annotation(canvas, bounds, {"elements": [
            {"type": "rect", "x": -30, "y": 20, "width": 24, "height": 20},
            {"type": "text", "x": -25, "y": 35, "text": "1"},
            {"type": "line", "x1": -20, "y1": 40, "x2": 10, "y2": 45},
        ]})
        self.assertFalse(canvas.isNull())
        self.assertGreater(sum(canvas.pixelColor(x, y).alpha() > 0
                               for y in range(canvas.height()) for x in range(canvas.width())), 0)

        paint_annotation(canvas, bounds, {"elements": [
            {"type": "ellipse", "x": 35, "y": 20, "width": 20, "height": 20},
            {"type": "rect", "x": 36, "y": 21, "width": 18, "height": 18},
        ]})
        self.assertTrue(any(canvas.pixelColor(x, y).alpha()
                            for y in range(10, 30) for x in range(10, 34)))

        paint_annotation(canvas, bounds, {"elements": [
            {"type": "erase", "x": -32, "y": 18, "width": 28, "height": 24},
        ]})
        self.assertFalse(any(canvas.pixelColor(x, y).alpha()
                             for y in range(8, 32) for x in range(8, 36)))

        paint_annotation(canvas, bounds, {"elements": [
            {"type": "text", "x": -20, "y": 35, "text": "2"},
        ]})
        class OverlayHarness:
            overlay = types.SimpleNamespace(annotation_canvas=canvas, canvas_z=CANVAS_Z.copy(), update=lambda: None)

        OverlayApplication.clear_overlays(OverlayHarness())
        self.assertFalse(any(canvas.pixelColor(x, y).alpha()
                             for y in range(canvas.height()) for x in range(canvas.width())))

    def test_invalid_drawing_batch_does_not_partially_paint(self) -> None:
        from PySide6.QtCore import Qt
        from PySide6.QtGui import QImage

        canvas = QImage(40, 40, QImage.Format.Format_ARGB32_Premultiplied)
        canvas.fill(Qt.GlobalColor.transparent)
        with self.assertRaisesRegex(ValueError, "element 2"):
            paint_annotation(canvas, (0, 0, 40, 40), {"elements": [
                {"type": "rect", "x": 2, "y": 2, "width": 20, "height": 20},
                {"type": "line", "x1": 0, "y1": 0, "x2": 10},
            ]})
        self.assertFalse(any(canvas.pixelColor(x, y).alpha()
                             for y in range(canvas.height()) for x in range(canvas.width())))

    def test_screenshot_modes_select_and_composite_pixels(self) -> None:
        from PySide6.QtCore import Qt
        from PySide6.QtGui import QColor, QImage

        desktop = QImage(2, 2, QImage.Format.Format_ARGB32_Premultiplied)
        desktop.fill(QColor("blue"))
        annotations = QImage(4, 4, QImage.Format.Format_ARGB32_Premultiplied)
        annotations.fill(Qt.GlobalColor.transparent)
        annotations.setPixelColor(1, 1, QColor("red"))
        rect = (-1, -1, 2, 2)
        bounds = (-2, -2, 4, 4)

        desktop_only = screenshot_image(LAYER_PRESETS["desktop"], desktop, None, rect, bounds)
        annotations_only = screenshot_image(LAYER_PRESETS["overlays"], None, annotations, rect, bounds)
        combined = screenshot_image(LAYER_PRESETS["combined"], desktop, annotations, rect, bounds)
        self.assertEqual(desktop_only.pixelColor(0, 0), QColor("blue"))
        self.assertEqual(annotations_only.pixelColor(0, 0), QColor("red"))
        self.assertEqual(annotations_only.pixelColor(1, 1).alpha(), 0)
        self.assertEqual(combined.pixelColor(0, 0), QColor("red"))
        self.assertEqual(combined.pixelColor(1, 1), QColor("blue"))

    def test_clown_vision_blends_candy_colors_without_changing_alpha_or_source(self) -> None:
        from PySide6.QtGui import QColor, QImage

        colors = [
            ("#000000", "#360964"), ("#404040", "#9a388d"), ("#808080", "#ff66b6"),
            ("#ffffff", "#fff552"), ("#ff0000", "#00e8ff"), ("#00ff00", "#ff5b00"),
            ("#0000ff", "#69ff00"),
        ]
        source = QImage(len(colors), 1, QImage.Format.Format_RGBA8888)
        for x, (original, _) in enumerate(colors):
            source.setPixelColor(x, 0, QColor(original))
        source.setPixelColor(0, 0, QColor(0, 0, 0, 90))
        before = source.copy()
        result = clown_vision_image(source)
        self.assertEqual(source, before)
        self.assertEqual(result.size(), source.size())
        self.assertEqual(result.pixelColor(0, 0).alpha(), 90)
        self.assertEqual([result.pixelColor(x, 0).name() for x in range(len(colors))],
                         [expected for _, expected in colors])

    def test_clown_vision_only_changes_new_agent_screenshot_pixels(self) -> None:
        from PySide6.QtCore import QPoint, QRect, Qt
        from PySide6.QtGui import QColor, QImage, QPixmap
        from PySide6.QtWidgets import QApplication
        from agent_control import AgentControl

        app = QApplication.instance() or QApplication([])
        desktop = object.__new__(OverlayApplication)
        desktop.geometry = (0, 0, 480, 320)
        desktop.screen_geometries = [desktop.geometry]
        screen = Mock()
        screen.geometry.return_value = QRect(*desktop.geometry)
        desktop.application = Mock()
        desktop.application.screens.return_value = [screen]
        desktop.filtered_point = (240, 160)
        self.enterContext(patch("gaze_overlay.QCursor.pos", return_value=QPoint(240, 160)))
        background = QPixmap(480, 320)
        background.fill(QColor("red"))
        desktop._capture_region = Mock(return_value=background)
        canvas = QImage(480, 320, QImage.Format.Format_ARGB32_Premultiplied)
        canvas.fill(Qt.GlobalColor.transparent)
        canvas.setPixelColor(0, 0, QColor("blue"))
        desktop.overlay = Mock(annotation_canvas=canvas, canvas_z=CANVAS_Z.copy())
        desktop.conversation_window = Mock()
        toggle = desktop.conversation_window.clown_vision_enabled
        controller = DesktopController(desktop)
        with patch("agent_control.send_command", return_value={"ok": True, "generation": "session"}) as send:
            agent = AgentControl(Path("unused.sock"))
            send.side_effect = lambda request, path: controller.dispatch(request)
            gaze = {"command": "screenshot_gaze"}
            toggle.return_value = False
            original = agent.send(gaze)
            toggle.return_value = True
            self.assertEqual(controller.dispatch(gaze), original)
            tinted = agent.send(gaze)
            plain = agent.send(dict(gaze, layers=["desktop", "annotations"], color_mode="original"))
            forced = controller.dispatch(dict(command="screenshot_pointer", layers=["annotations"], color_mode="clown"))
            self.assertEqual({**tinted, "image": original["image"]}, original)
            overlays = agent.send({"command": "screenshot_pointer", "mode": "overlays"})
            combined = agent.send({"command": "screenshot_monitor", "monitor": 0, "mode": "combined"})
            toggle.return_value = False
            self.assertEqual(agent.send(gaze), original)

        def decode(result):
            self.assertTrue(result["ok"], result.get("error"))
            image = QImage.fromData(base64.b64decode(result["image"]), "PNG")
            self.assertEqual(image.size(), background.size())
            return image

        self.assertEqual(decode(original).pixelColor(0, 0), QColor("red"))
        self.assertEqual(decode(plain).pixelColor(0, 0), QColor("blue"))
        self.assertEqual(decode(forced).pixelColor(0, 0), QColor("#69ff00"))
        self.assertEqual(decode(forced).pixelColor(1, 0).alpha(), 0)
        self.assertEqual(decode(tinted).pixelColor(0, 0), QColor("#00e8ff"))
        overlay_image = decode(overlays)
        self.assertEqual(overlay_image.pixelColor(0, 0), QColor("#69ff00"))
        self.assertEqual(overlay_image.pixelColor(1, 0).alpha(), 0)
        composite = decode(combined)
        self.assertEqual(composite.pixelColor(0, 0), QColor("#69ff00"))
        self.assertEqual(composite.pixelColor(1, 0), QColor("#00e8ff"))
        self.assertEqual(canvas.pixelColor(0, 0), QColor("blue"))

    def test_agent_can_only_mute_microphone_through_controller(self) -> None:
        calls = []
        desktop = types.SimpleNamespace(mute_microphone=lambda: calls.append(True) or {"muted": True})
        controller = DesktopController(desktop)
        self.assertEqual(controller.dispatch({"command": "mute_microphone"}),
                         {"ok": True, "muted": True})
        self.assertEqual(calls, [True])
        self.assertFalse(controller.dispatch({"command": "set_microphone_muted",
                                              "muted": False})["ok"])
        self.assertEqual(calls, [True])

    def test_mouse_protection_checks_geometry_and_allows_other_targets(self) -> None:
        from PySide6.QtCore import QRect

        class Window:
            def isVisible(self): return True
            def frameGeometry(self): return QRect(100, 100, 200, 150)

        desktop = object.__new__(OverlayApplication)
        desktop.conversation_window = Window()
        self.assertTrue(desktop.is_protected_point(100, 100))
        self.assertFalse(desktop.is_protected_point(50, 50))
        with self.assertRaisesRegex(ValueError, "Protected BattleGazer window"):
            desktop.assert_mouse_target_allowed(150, 150)
        desktop.assert_mouse_target_allowed(50, 50)

    def test_mouse_injection_guards_move_click_scroll_and_timed_ticks(self) -> None:
        from PySide6.QtCore import QRect
        from PySide6.QtGui import QCursor

        class Window:
            def isVisible(self): return True
            def frameGeometry(self): return QRect(10, 10, 100, 100)

        class Mouse:
            position = (20, 20)
            def __init__(self): self.calls = []
            def click(self, *args): self.calls.append(("click", args))
            def scroll(self, *args): self.calls.append(("scroll", args))

        mouse = Mouse()
        class Button:
            left = object()
        module = types.ModuleType("pynput.mouse")
        module.Controller, module.Button = lambda: mouse, Button
        desktop = object.__new__(OverlayApplication)
        desktop.conversation_window = Window()
        desktop.screen_geometries = [(0, 0, 400, 400)]
        desktop.mouse_output = types.SimpleNamespace(scroll=mouse.scroll, high_resolution=False)
        desktop.timed_scroller = types.SimpleNamespace(
            start=lambda *args: None, stop=lambda: mouse.calls.append(("stop", ()))
        )
        with patch.object(QCursor, "pos", return_value=QCursor.pos().__class__(20, 20)):
            with patch.dict(sys.modules, {"pynput.mouse": module}):
                with self.assertRaisesRegex(ValueError, "Protected BattleGazer window"):
                    desktop.move_pointer(0, 20, 20)
                with self.assertRaisesRegex(ValueError, "Protected BattleGazer window"):
                    desktop.click("left")
                with self.assertRaisesRegex(ValueError, "Protected BattleGazer window"):
                    desktop.scroll(0, 120)
                desktop._emit_scroll(0, 10, False)
        self.assertNotIn(("click", (Button.left, 1)), mouse.calls)
        self.assertNotIn(("scroll", (0, 10)), mouse.calls)
        self.assertIn(("stop", ()), mouse.calls)

    def test_keyboard_injection_uses_x11_focus_when_qt_focus_is_missing(self) -> None:
        from PySide6.QtWidgets import QApplication
        from gaze_overlay import active_x11_window_id

        app = QApplication.instance() or QApplication([])

        class Window:
            def isVisible(self): return True
            def winId(self): return 0x100

        desktop = object.__new__(OverlayApplication)
        desktop.application = app
        desktop.conversation_window = Window()
        desktop.key_hold = Mock()
        desktop.protected_windows = ()
        keyboard_calls = []
        keyboard_module = types.ModuleType("pynput.keyboard")
        keyboard_module.Controller = lambda: types.SimpleNamespace(type=lambda text: keyboard_calls.append(text))
        with patch.dict(sys.modules, {"pynput.keyboard": keyboard_module}):
            with patch("PySide6.QtGui.QGuiApplication.focusWindow", return_value=None):
                with patch("PySide6.QtWidgets.QApplication.focusWidget", return_value=None):
                    with patch("gaze_overlay.active_x11_window_id", return_value=0x200):
                        desktop.type_text("external app")
                    with patch("gaze_overlay.active_x11_window_id", return_value=0x100):
                        with self.assertRaisesRegex(ValueError, "Protected BattleGazer window"):
                            desktop.type_text("forbidden")
        self.assertEqual(keyboard_calls, ["external app"])

    def test_keyboard_protection_includes_registered_native_popup(self) -> None:
        class Window:
            def __init__(self, identifier):
                self.identifier = identifier
            def isVisible(self): return True
            def winId(self): return self.identifier

        desktop = object.__new__(OverlayApplication)
        desktop.conversation_window = Window(0x100)
        desktop.protected_windows = (Window(0x300),)
        with patch("gaze_overlay.active_x11_window_id", return_value=0x300):
            with self.assertRaisesRegex(ValueError, "Protected BattleGazer window"):
                desktop.assert_focused_window_allowed()

    def test_active_x11_window_id_parses_root_property_and_fails_clearly(self) -> None:
        from gaze_overlay import active_x11_window_id

        with patch("gaze_overlay.os.environ", {"XDG_SESSION_TYPE": "x11"}):
            with patch("gaze_overlay.subprocess.run", return_value=types.SimpleNamespace(
                    stdout="_NET_ACTIVE_WINDOW(WINDOW): window id # 0x4a0021\n")) as run:
                self.assertEqual(active_x11_window_id(), 0x4A0021)
                run.assert_called_once_with(
                    ["xprop", "-root", "_NET_ACTIVE_WINDOW"], capture_output=True,
                    text=True, check=True, timeout=0.5,
                )
            with patch("gaze_overlay.subprocess.run", return_value=types.SimpleNamespace(
                    stdout="_NET_ACTIVE_WINDOW: not found.\n")):
                with self.assertRaisesRegex(RuntimeError, "Cannot determine active desktop window"):
                    active_x11_window_id()
        for wayland_environment in (
                {"XDG_SESSION_TYPE": "wayland"},
                {"QT_QPA_PLATFORM": "wayland"},
                {"WAYLAND_DISPLAY": ":1"},
        ):
            with patch("gaze_overlay.os.environ", wayland_environment):
                with self.assertRaisesRegex(RuntimeError, "Wayland"):
                    active_x11_window_id()

    def test_timed_scroller_stop_discards_remaining_deltas(self) -> None:
        from gaze_overlay import TimedDeltas
        emitted = []
        scroller = TimedDeltas(lambda dx, dy, done: emitted.append((dx, dy)))
        scroller.start(100, 100, 10)
        scroller.stop()
        scroller.tick()
        self.assertEqual(emitted, [])
        self.assertEqual((scroller.dx, scroller.dy), (0, 0))

    def test_dispatch_routes_requests_and_recovers_after_errors(self) -> None:
        class Desktop:
            def __init__(self) -> None:
                self.moved = None

            def move_pointer(self, monitor, x, y):
                self.moved = (monitor, x, y)
                return {"mouse": {"monitor": monitor, "x": x, "y": y}}

        desktop = Desktop()
        controller = DesktopController(desktop)
        self.assertEqual(controller.dispatch({"command": "move", "monitor": 1, "x": 12, "y": 34}),
                         {"ok": True, "mouse": {"monitor": 1, "x": 12, "y": 34}})
        self.assertEqual(desktop.moved, (1, 12, 34))
        self.assertFalse(controller.dispatch({"command": "unknown"})["ok"])
        self.assertEqual(controller.dispatch({"command": "move", "monitor": 0, "x": 5, "y": 6}),
                         {"ok": True, "mouse": {"monitor": 0, "x": 5, "y": 6}})

    def test_input_mappings_and_hold_lifecycle(self) -> None:
        from enum import Enum
        from PySide6.QtTest import QTest
        from PySide6.QtWidgets import QApplication
        from Xlib.keysymdef.xkb import XK_dead_circumflex

        app = QApplication.instance() or QApplication([])

        class FakeKey(Enum):
            ctrl = object()
            down = object()
            up = object()
            left = object()

        class FakeButton:
            left, right, middle = object(), object(), object()

        class FakeMouse:
            def __init__(self): self.calls = []; self.position = (12, 34); self.held = set()
            def click(self, button, count): self.calls.append(("click", button, count))
            def scroll(self, dx, dy): self.calls.append(("scroll", dx, dy))
            def press(self, button): self.held.add(button)
            def release(self, button): self.held.remove(button)

        class FakeKeyboard:
            def __init__(self): self.calls = []; self.held = set()
            def press(self, key): self.calls.append(("press", key)); self.held.add(key)
            def release(self, key): self.calls.append(("release", key)); self.held.remove(key)

        mouse, keyboard = FakeMouse(), FakeKeyboard()
        mouse_module = types.ModuleType("pynput.mouse")
        mouse_module.Button, mouse_module.Controller = FakeButton, lambda: mouse
        keyboard_module = types.ModuleType("pynput.keyboard")
        keyboard_module.Key, keyboard_module.Controller = FakeKey, lambda: keyboard
        keyboard_module.KeyCode = types.SimpleNamespace(from_vk=lambda vk: vk)
        with patch.dict(sys.modules, {"pynput.mouse": mouse_module, "pynput.keyboard": keyboard_module}):
            desktop = object.__new__(OverlayApplication)
            desktop.screen_geometries = [(0, 0, 1920, 1080)]
            desktop.timed_scroller = types.SimpleNamespace(start=lambda dx, dy, duration: mouse.scroll(dx, dy))
            desktop.mouse_output = types.SimpleNamespace(high_resolution=False)
            self.enterContext(patch("gaze_overlay.active_x11_window_id", return_value=0x200))
            display = self.enterContext(patch("Xlib.display.Display")).return_value
            display.screen().root.query_pointer.return_value.mask = 0
            display.get_input_focus.return_value.focus = display.create_resource_object.return_value
            desktop.key_hold = KeyHolds(desktop.assert_focused_window_allowed)
            desktop.mouse_hold = TimedPress()
            click_result = desktop.click("left")
            for button, count in (("right", 2), ("middle", 3)):
                desktop.click(button, count)
            desktop.press_keys(["ctrl", "down"])
            self.assertFalse(keyboard.held)
            keyboard.calls.clear()
            desktop.press_keys(["control", "ctrl", "w", "a"])
            self.assertEqual(keyboard.calls, [
                ("press", FakeKey.ctrl), ("press", "w"), ("press", "a"),
                ("release", "a"), ("release", "w"), ("release", FakeKey.ctrl)])
            keyboard.calls.clear()
            with self.assertRaisesRegex(ValueError, "Unknown key"):
                desktop.press_keys(["up", "not_a_key", "left"])
            self.assertFalse(keyboard.calls)
            controller = DesktopController(desktop)
            requests = [
                ({"command": "keys", "keys": ["up", "left"]}, keyboard,
                 {FakeKey.up, FakeKey.left}, desktop.key_hold),
                ({"command": "keys", "keys": ["ctrl", "down"]}, keyboard,
                 {FakeKey.ctrl, FakeKey.down}, desktop.key_hold),
                ({"command": "keys", "keys": ["a"]}, keyboard, {"a"}, desktop.key_hold),
                ({"command": "keys", "keys": ["dead_circumflex"]}, keyboard,
                 {XK_dead_circumflex}, desktop.key_hold),
                *[({"command": "click", "button": button}, mouse, {getattr(FakeButton, button)}, desktop.mouse_hold)
                  for button in ("left", "right", "middle")],
            ]
            for request, device, held, hold in requests:
                with self.subTest(request=request):
                    calls = len(device.calls)
                    for duration in (-1, 2, float("inf"), float("nan"), True, "slow"):
                        self.assertFalse(controller.dispatch({**request, "duration": duration})["ok"])
                    self.assertEqual(len(device.calls), calls)
                    for cancel in (False, True):
                        self.assertTrue(controller.dispatch({**request, "duration": 1 if cancel else 0.02})["ok"])
                        self.assertEqual(device.held, held)
                        if cancel:
                            hold.stop()
                        else:
                            QTest.qWait(100)
                        self.assertFalse(device.held)
            self.assertFalse(controller.dispatch({"command": "keys", "keys": ["not_a_key"]})["ok"])
            self.assertFalse(controller.dispatch({"command": "click", "button": "left", "count": 2,
                                                 "duration": 0.5})["ok"])
            desktop.scroll(2, -3)
        self.assertEqual(click_result, {"button": "left", "count": 1, "duration": 0, "monitor": 0,
                                        "mouse": {"monitor": 0, "x": 12, "y": 34}})
        self.assertEqual([call[0] for call in mouse.calls], ["click"] * 3 + ["scroll"])
        self.assertEqual(mouse.calls[-1], ("scroll", 2, -3))
        self.assertIn(("press", FakeKey.down), keyboard.calls)
        self.assertIn(("press", FakeKey.ctrl), keyboard.calls)

    def test_actual_typing_and_status_methods_use_overlay_application_state(self) -> None:
        typed = []

        class FakeKeyboard:
            def type(self, text):
                typed.append(text)

        keyboard_module = types.ModuleType("pynput.keyboard")
        keyboard_module.Controller = FakeKeyboard
        window = types.SimpleNamespace(status=[], winId=lambda: 0x100,
                                       set_agent_status=lambda value: window.status.append(value))
        overlay = object.__new__(OverlayApplication)
        overlay.conversation_window = window
        overlay.key_hold = Mock()
        with patch.dict(sys.modules, {"pynput.keyboard": keyboard_module}):
            with patch("gaze_overlay.active_x11_window_id", return_value=0x200):
                self.assertEqual(OverlayApplication.type_text(overlay, "hello"), {"characters": 5})
        self.assertEqual(typed, ["hello"])
        self.assertEqual(OverlayApplication.set_status(overlay, {
            "user": "Ada", "agent": "working", "action": "typing",
        }), {"status": True})
        self.assertEqual(window.status, ["working"])

    def test_clean_capture_does_not_hide_visible_conversation_window(self) -> None:
        from unittest.mock import Mock
        from gaze_overlay import OverlayApplication

        order = []
        window = types.SimpleNamespace(isVisible=lambda: True, hide=lambda: order.append("hide"))
        overlay = types.SimpleNamespace(hide=lambda: order.append("overlay-hide"),
                                        show=lambda: order.append("overlay-show"),
                                        raise_=lambda: order.append("overlay-raise"))
        class Harness:
            _capture_clean_region = OverlayApplication._capture_clean_region
            application = types.SimpleNamespace(processEvents=lambda: None)
            conversation_window = window
            def __init__(self): self.overlay = overlay
            def _capture_region(self, *rect):
                order.append(("capture", rect))
                return "pixels"

        pixels, _ = Harness()._capture_clean_region(10, 20, 30, 40)
        self.assertEqual(pixels, "pixels")
        self.assertEqual(order, ["overlay-hide", ("capture", (10, 20, 30, 40)),
                                 "overlay-show", "overlay-raise"])

    def test_timed_scroll_distributes_total_and_is_replaced_by_a_new_command(self) -> None:
        import time
        from PySide6.QtWidgets import QApplication
        from gaze_overlay import TimedDeltas

        app = QApplication.instance() or QApplication([])
        events = []
        scroller = TimedDeltas(lambda dx, dy, done: events.append((dx, dy)))
        scroller.start(0, -140, 0.24)
        self.assertEqual(events, [])
        deadline = time.monotonic() + 0.36
        while time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.005)
        self.assertGreater(len(events), 1)
        self.assertEqual(sum(dx for dx, dy in events), 0)
        self.assertEqual(sum(dy for dx, dy in events), -140)

        scroller.start(300, 0, 0.4)
        deadline = time.monotonic() + 0.12
        while time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.005)
        count = len(events)
        scroller.start(-1, 0, 0)
        deadline = time.monotonic() + 0.2
        while time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.005)
        self.assertEqual(len(events), count + 1)
        self.assertEqual(events[-1], (-1, 0))
        self.assertLess(sum(dx for dx, dy in events), 300)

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
        self.assertEqual(result["mode"], "desktop")
        self.assertEqual(flashed, [(1920, 0, 1920, 1080)])
        result = Harness()._encode_pixmap(pixmap, (1920, 0, 1920, 1080), "combined")
        self.assertEqual(result["mode"], "combined")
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
        desktop._capture_clean_region = Mock(return_value=("pixels", 0.0))
        desktop._encode_pixmap = lambda image, bounds, mode="desktop": {
            "image": "clean", "bounds": bounds, "mode": mode,
        }
        with patch("gaze_overlay.QCursor.pos", return_value=CursorPosition()):
            result = desktop.capture_crop("pointer")

        self.assertEqual(result["image"], "clean")
        self.assertEqual(result["mode"], "desktop")
        self.assertEqual(result["gaze"], {"monitor": 0, "x": 120, "y": 81})
        self.assertEqual(result["pointer"], {"monitor": 1, "x": 130, "y": 300})
        self.assertEqual(result["monitor"], 1)
        self.assertEqual(result["region"], {"x": 0, "y": 140, "width": 480, "height": 320})

    def test_monitor_conversion_handles_negative_and_vertical_origins(self) -> None:
        geometries = [(-1920, 0, 1920, 1080), (0, -1200, 1600, 1200), (0, 0, 1600, 900)]
        self.assertEqual(monitor_local_to_global(geometries, 0, 1919, 1079), (-1, 1079))
        self.assertEqual(monitor_local_to_global(geometries, 1, 0, 0), (0, -1200))
        self.assertEqual(monitor_local_to_global(geometries, 2, 1599, 899), (1599, 899))
        self.assertEqual(global_to_monitor_local(geometries, 0, -1200),
                         {"monitor": 1, "x": 0, "y": 0})
        with self.assertRaisesRegex(ValueError, "valid zero-based index"):
            monitor_local_to_global(geometries, 3, 0, 0)
        with self.assertRaisesRegex(ValueError, "outside monitor"):
            monitor_local_to_global(geometries, 0, 1920, 0)

    def test_server_boundary_keeps_state_moves_and_drawing_monitor_relative(self) -> None:
        from PySide6.QtCore import Qt
        from PySide6.QtGui import QImage
        from gaze_overlay import OverlayApplication

        geometries = [(-100, 0, 100, 80), (0, -50, 100, 80)]
        desktop = object.__new__(OverlayApplication)
        desktop.screen_geometries = geometries
        desktop.geometry = (-100, -50, 200, 130)
        desktop.filtered_point = (25, -20)
        desktop.control_bridge = DesktopControlBridge(DesktopController(desktop))
        with patch("gaze_overlay.QCursor.pos", return_value=types.SimpleNamespace(x=lambda: -90, y=lambda: 10)):
            state = desktop.desktop_state()
        self.assertEqual(state, {
            "gaze": {"monitor": 1, "x": 25, "y": 30},
            "mouse": {"monitor": 0, "x": 10, "y": 10},
            "held_buttons": [],
            "monitors": [
                {"id": 0, "origin_x": -100, "origin_y": 0, "width": 100, "height": 80},
                {"id": 1, "origin_x": 0, "origin_y": -50, "width": 100, "height": 80},
            ],
        })

        canvas = QImage(200, 130, QImage.Format.Format_ARGB32_Premultiplied)
        canvas.fill(Qt.GlobalColor.transparent)
        desktop.overlay = types.SimpleNamespace(annotation_canvas=canvas, canvas_z=CANVAS_Z.copy(), update=lambda: None)
        result = desktop.draw_overlay({"monitor": 1, "elements": [
            {"type": "line", "x1": -10, "y1": 10, "x2": 10, "y2": 10},
        ]})
        self.assertEqual(result, {"elements": 1})
        self.assertGreater(sum(canvas.pixelColor(x, 10).alpha() > 0 for x in range(100, 111)), 0)
        self.assertEqual(sum(canvas.pixelColor(x, 10).alpha() > 0 for x in range(85, 100)), 0)
        self.assertEqual(monitor_local_to_global(geometries, 1, 25, 30), (25, -20))

    def test_move_pointer_command_translates_and_reports_local_position(self) -> None:
        from gaze_overlay import OverlayApplication

        class MouseController:
            position = None

        mouse = MouseController()
        mouse_module = types.ModuleType("pynput.mouse")
        mouse_module.Controller = lambda: mouse
        desktop = object.__new__(OverlayApplication)
        desktop.screen_geometries = [(-1920, 0, 1920, 1080), (0, -1080, 1920, 1080)]
        desktop.overlay = types.SimpleNamespace()
        controller = DesktopController(desktop)
        with patch.dict(sys.modules, {"pynput.mouse": mouse_module}):
            result = controller.dispatch({"command": "move", "monitor": 1, "x": 992, "y": 812})
        self.assertEqual(mouse.position, (992, -268))
        self.assertEqual(result, {"ok": True, "monitor": 1,
                                  "mouse": {"monitor": 1, "x": 992, "y": 812}})
        self.assertFalse(controller.dispatch({"command": "move", "monitor": 2, "x": 0, "y": 0})["ok"])
        self.assertFalse(controller.dispatch({"command": "move", "monitor": 1, "x": 1920, "y": 0})["ok"])

    def test_screenshot_monitor_rectangle_validation_and_metadata(self) -> None:
        class Geometry:
            def x(self): return -1920
            def y(self): return 300
            def width(self): return 1920
            def height(self): return 1080

        class Screen:
            def geometry(self): return Geometry()

        desktop = object.__new__(OverlayApplication)
        desktop.screen_geometries = [(-1920, 300, 1920, 1080)]
        desktop.application = types.SimpleNamespace(screens=lambda: [Screen()])
        desktop.filtered_point = (-1500, 500)
        desktop._capture_clean_region = Mock(return_value=("pixels", 0.0))
        desktop._encode_pixmap = lambda image, bounds, mode="desktop": {
            "image": "clean", "width": bounds[2], "height": bounds[3], "mode": mode,
        }
        with patch("gaze_overlay.QCursor.pos", return_value=types.SimpleNamespace(x=lambda: -1600, y=lambda: 400)):
            full = desktop.capture_monitor(0)
            crop = desktop.capture_monitor(0, request={"x": 500, "y": 200, "width": 600, "height": 450})
            edge = desktop.capture_monitor(0, request={"x": 1320, "y": 630, "width": 600, "height": 450})
            with self.assertRaisesRegex(ValueError, "all four"):
                desktop.capture_monitor(0, request={"x": 1})
            with self.assertRaisesRegex(ValueError, "outside the selected monitor"):
                desktop.capture_monitor(0, request={"x": 1900, "y": 0, "width": 40, "height": 20})
        self.assertEqual(full["region"], {"x": 0, "y": 0, "width": 1920, "height": 1080})
        self.assertEqual(crop["region"], {"x": 500, "y": 200, "width": 600, "height": 450})
        self.assertEqual(crop["width"], 600)
        self.assertEqual(crop["height"], 450)
        self.assertEqual(edge["region"], {"x": 1320, "y": 630, "width": 600, "height": 450})


if __name__ == "__main__":
    unittest.main()
