"""Task-owned X11 mouse presses and physical handoff on the Qt event loop."""

from __future__ import annotations

from collections.abc import Callable
import os
import struct
import sys

from PySide6.QtCore import QObject, QSocketNotifier, QTimer, Qt, Slot
from Xlib import X, error
from Xlib.ext import ge, xinput as xi, xtest


MOUSE_BUTTONS = ("left", "middle", "right")
HOLD_TIMEOUT_MS = 180_000


def pointer_sources(display):
    if not all(display.has_extension(name) for name in (xi.extname, ge.extname, xtest.extname)):
        raise RuntimeError("XInput, Generic Events and XTEST are required")
    # python-xlib's xinput_query_version() requests 2.0, without raw source IDs.
    opcode = display.display.get_extension_major(xi.extname)
    version = xi.XIQueryVersion(display=display.display, opcode=opcode, major_version=2, minor_version=1)
    if (version.major_version, version.minor_version) < (2, 1):
        raise RuntimeError("XInput 2.1 or later is required for raw events during grabs")
    if tuple(display.get_pointer_mapping()[:3]) != (1, 2, 3):
        raise RuntimeError("Mouse holds require standard X11 button mappings 1–3")

    devices = display.xinput_query_device(xi.AllDevices).devices
    masters = [d.deviceid for d in devices if d.enabled and d.use == xi.MasterPointer]
    if len(masters) != 1:
        raise RuntimeError("Mouse holds require one shared X11 pointer")
    sources = {
        d.deviceid: "XTEST" if "XTEST" in d.name.upper() else "other"
        for d in devices if d.enabled and d.use == xi.SlavePointer and d.attachment == masters[0]
    }
    if set(sources.values()) != {"XTEST", "other"}:
        raise RuntimeError("Need both an XTEST and a non-XTEST pointer")
    return opcode, masters[0], sources


def raw_button(event, opcode, master):
    if (event.type != ge.GenericEventCode or event.send_event or event.extension != opcode
            or event.evtype not in (xi.RawButtonPress, xi.RawButtonRelease)):
        return None
    # GenericEvent.data starts at byte 10 of xXIRawEvent, before deviceid.
    device, stamp, button, source = struct.unpack_from("=HIIH10x", event.data)
    if device == master and 1 <= button <= 3:
        return button, source, stamp, event.evtype == xi.RawButtonPress
    return None


def button_number(button: object) -> int:
    if not isinstance(button, str) or button not in MOUSE_BUTTONS:
        raise ValueError("button must be left, middle, or right")
    return MOUSE_BUTTONS.index(button) + 1


def check_released(button: str, mask: int) -> None:
    if mask & (X.Button1Mask << (button_number(button) - 1)):
        raise ValueError(f"{button} mouse button is already down")


class MouseHolds(QObject):
    def __init__(self, interrupted: Callable[[], None]) -> None:
        super().__init__()
        self.interrupted = interrupted
        self.held: dict[str, int | None] = {}
        self.timers = {button: QTimer(self) for button in MOUSE_BUTTONS}
        for timer in self.timers.values():
            timer.setSingleShot(True)
            timer.setTimerType(Qt.TimerType.PreciseTimer)
            timer.timeout.connect(self._timeout)
        self.display = self.reader = None

    @Slot()
    def _timeout(self) -> None:
        for button, timer in self.timers.items():
            if timer is self.sender():
                self._interrupt(button)
                self.drain()
                return

    def _sync(self) -> None:
        self.display.sync()
        failure = self.errors.get_error()
        if failure is not None:
            self.errors.reset()
            raise failure

    def _open(self) -> None:
        from Xlib.display import Display

        if os.environ.get("XDG_SESSION_TYPE", "").lower() == "wayland":
            raise RuntimeError("Mouse holds require an X11 session")
        self.display = Display()
        self.errors = error.CatchError()
        self.display.set_error_handler(self.errors)
        self.opcode, self.master, self.sources = pointer_sources(self.display)
        root = self.display.screen().root
        root.xinput_select_events([(xi.AllMasterDevices, xi.RawButtonPressMask)])
        self._sync()
        self.reader = QSocketNotifier(self.display.fileno(), QSocketNotifier.Type.Read, self)
        self.reader.activated.connect(self.drain)

    def _close_if_idle(self) -> None:
        if self.held:
            return
        if self.reader is not None:
            self.reader.setEnabled(False)
            self.reader.deleteLater()
            self.reader = None
        display, self.display = self.display, None
        if display is not None:
            display.close()

    def down(self, button: str, turn: int | None, check_target: Callable[[int, int], None]) -> None:
        number = button_number(button)
        if button in self.held:
            raise ValueError(f"{button} mouse button is already down")
        try:
            if self.display is None:
                self._open()
            pointer = self.display.screen().root.query_pointer()
            check_target(pointer.root_x, pointer.root_y)
            check_released(button, pointer.mask)
            # Register cleanup first: XTEST can fail after submitting the press.
            self.held[button] = turn
            self.timers[button].start(HOLD_TIMEOUT_MS)
            self.display.xtest_fake_input(X.ButtonPress, number)
            self._sync()
        except Exception:
            if button in self.held:
                self._release(button)
            else:
                self._close_if_idle()
            raise
        finally:
            self.drain()  # A round trip can buffer events without another fd wakeup.
        if button not in self.held:
            raise RuntimeError("Mouse hold was interrupted")

    def _release(self, button: str) -> None:
        del self.held[button]
        self.timers[button].stop()
        try:
            self.display.xtest_fake_input(X.ButtonRelease, button_number(button))
            self._sync()
        finally:
            self._close_if_idle()

    def up(self, button: str, turn: int | None) -> bool:
        button_number(button)
        if button not in self.held or self.held[button] != turn:
            return False
        try:
            self._release(button)
        finally:
            self.drain()
        return True

    def stop(self, turn: int | None = None) -> None:
        for button, owner in list(self.held.items()):
            if turn is None or turn == owner:
                try:
                    self._release(button)
                except Exception as exc:
                    print(f"Could not release {button}: {exc}", file=sys.stderr)
        self.drain()

    def _interrupt(self, button: str) -> None:
        if button in self.held:
            try:
                self._release(button)
            except Exception as exc:
                print(f"Mouse handoff failed: {exc}", file=sys.stderr)
            self.interrupted()

    @Slot()
    def drain(self) -> None:
        try:
            while self.display is not None and self.display.pending_events():
                edge = raw_button(self.display.next_event(), self.opcode, self.master)
                if edge is not None:
                    number, source, _, down = edge
                    if down and self.sources.get(source) == "other":
                        self._interrupt(MOUSE_BUTTONS[number - 1])
        except Exception as exc:
            print(f"Mouse monitoring failed: {exc}", file=sys.stderr)
            self.stop()
            self.interrupted()
