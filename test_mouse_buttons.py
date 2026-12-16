from collections import deque
import os
import struct
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

from PySide6.QtWidgets import QApplication
from Xlib import X
from Xlib.ext import ge, xinput as xi

from mouse_buttons import MouseHolds


def raw_event(button, source=19, kind=xi.RawButtonPress, master=7, sent=False):
    return SimpleNamespace(type=ge.GenericEventCode, send_event=sent, extension=131, evtype=kind,
                           data=struct.pack("=HIIH10x", master, 123, button, source))


def fake_pointer(test):
    test.enterContext(patch.dict(os.environ, XDG_SESSION_TYPE="x11"))
    test.enterContext(patch("mouse_buttons.pointer_sources", return_value=(131, 7, {11: "XTEST", 19: "other"})))
    test.enterContext(patch("mouse_buttons.QSocketNotifier"))
    display = test.enterContext(patch("Xlib.display.Display")).return_value
    display.screen().root.query_pointer.return_value = SimpleNamespace(mask=0, root_x=2, root_y=4)
    events = deque()
    display.pending_events.side_effect = lambda: len(events)
    display.next_event.side_effect = events.popleft
    return display, events


class MouseHoldsTests(unittest.TestCase):
    def setUp(self):
        self.app = QApplication.instance() or QApplication([])
        self.display, self.events = fake_pointer(self)
        self.send = self.display.xtest_fake_input
        self.interrupted = Mock()
        self.holds = MouseHolds(self.interrupted)
        self.check = Mock()
        self.addCleanup(self.holds.stop)

    def test_only_matching_physical_down_takes_over_and_other_hold_survives(self):
        self.holds.down("left", 1, self.check)
        self.holds.down("right", 1, self.check)
        self.events.extend([raw_event(1, source=11), raw_event(2), raw_event(4), raw_event(1, sent=True),
                            raw_event(1, kind=xi.RawMotion), raw_event(1, kind=xi.RawButtonRelease),
                            raw_event(1, master=9), raw_event(1, source=24)])
        self.holds.drain()
        self.interrupted.assert_not_called()
        self.events.append(raw_event(1))
        self.holds.drain()
        self.interrupted.assert_called_once_with()
        self.assertEqual(list(self.holds.held), ["right"])
        self.assertFalse(self.holds.up("left", 1))
        self.assertTrue(self.holds.up("right", 1))
        self.assertEqual(self.send.call_args_list, [call(X.ButtonPress, 1), call(X.ButtonPress, 3),
                                                    call(X.ButtonRelease, 1), call(X.ButtonRelease, 3)])
        self.display.close.assert_called_once()

    def test_duplicate_and_foreign_release_leave_ownership_intact(self):
        self.holds.down("middle", 1, self.check)
        with self.assertRaises(ValueError):
            self.holds.down("middle", 1, self.check)
        self.assertFalse(self.holds.up("middle", 2))
        self.holds.stop(2)
        self.send.assert_called_once_with(X.ButtonPress, 2)
        self.holds.stop(1)
        self.assertFalse(self.holds.up("middle", 1))
        self.assertEqual(self.send.call_args_list, [call(X.ButtonPress, 2), call(X.ButtonRelease, 2)])

    def test_refused_press_never_injects_either_edge(self):
        self.display.screen().root.query_pointer.return_value.mask = X.Button3Mask
        with self.assertRaisesRegex(ValueError, "already down"):
            self.holds.down("right", 1, self.check)
        self.check.assert_called_once_with(2, 4)
        self.check.side_effect = ValueError("Protected target")
        with self.assertRaisesRegex(ValueError, "Protected"):
            self.holds.down("left", 1, self.check)
        self.send.assert_not_called()
        self.assertIsNone(self.holds.display)

    def test_failed_press_is_released_and_monitor_closed(self):
        self.send.side_effect = [RuntimeError("backend failed"), None]
        with self.assertRaisesRegex(RuntimeError, "backend failed"):
            self.holds.down("left", 1, self.check)
        self.assertEqual(self.send.call_args_list, [call(X.ButtonPress, 1), call(X.ButtonRelease, 1)])
        self.display.close.assert_called_once()
        self.assertFalse(self.holds.held)

    def test_lost_acknowledgment_does_not_repeat_an_applied_release(self):
        self.holds.down("right", 1, self.check)
        self.display.sync.side_effect = RuntimeError("lost acknowledgment")
        with self.assertRaisesRegex(RuntimeError, "lost acknowledgment"):
            self.holds.up("right", 1)
        self.assertEqual(self.holds.held, {"right": 1})
        self.assertFalse(self.holds.up("right", 2))
        self.display.sync.side_effect = None
        self.display.xinput_query_device.return_value.devices = [
            SimpleNamespace(deviceid=11, classes=[SimpleNamespace(type=xi.ButtonClass, state=[1, 0, 0])]),
            SimpleNamespace(deviceid=19, classes=[SimpleNamespace(type=xi.ButtonClass, state=[0, 0, 1])]),
        ]
        self.assertTrue(self.holds.stop(1))
        self.assertFalse(self.holds.held)
        self.assertEqual(self.send.call_args_list, [call(X.ButtonPress, 3), call(X.ButtonRelease, 3)])
        self.display.close.assert_called_once()

    def test_failed_takeover_release_retries_without_another_interruption(self):
        from PySide6.QtTest import QTest
        self.holds.down("middle", 1, self.check)
        self.display.xinput_query_device.return_value.devices = [
            SimpleNamespace(deviceid=11, classes=[SimpleNamespace(type=xi.ButtonClass, state=[0, 1, 0])])]
        self.send.side_effect = [RuntimeError("not submitted"), None]
        self.events.append(raw_event(2))
        with patch("mouse_buttons.RELEASE_RETRY_MS", 10):
            self.holds.drain()
            self.assertEqual(self.holds.held, {"middle": 1})
            QTest.qWait(60)
        self.interrupted.assert_called_once_with()
        self.assertFalse(self.holds.held)
        self.assertEqual(self.send.call_args_list, [call(X.ButtonPress, 2), call(X.ButtonRelease, 2),
                                                    call(X.ButtonRelease, 2)])

    def test_broken_monitor_and_failed_cleanup_can_recover_without_recursion(self):
        self.holds.down("left", 1, self.check)
        self.display.pending_events.side_effect = RuntimeError("listener closed")
        self.send.side_effect = RuntimeError("release failed")
        self.holds.drain()
        self.interrupted.assert_called_once_with()
        self.assertEqual(self.holds.held, {"left": 1})
        self.assertTrue(self.holds.timers["left"].isActive())
        self.send.side_effect = None
        self.assertTrue(self.holds.stop())
        self.assertFalse(self.holds.held)
        self.assertIsNone(self.holds.display)

    def test_fallback_timer_ends_only_its_own_hold(self):
        from PySide6.QtTest import QTest
        with patch("mouse_buttons.HOLD_TIMEOUT_MS", 10):
            self.holds.down("middle", 1, self.check)
        self.holds.down("right", 1, self.check)
        QTest.qWait(50)
        self.interrupted.assert_called_once_with()
        self.send.assert_called_with(X.ButtonRelease, 2)
        self.assertEqual(list(self.holds.held), ["right"])
