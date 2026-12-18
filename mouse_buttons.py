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
RELEASE_RETRY_MS = 1000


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
        self.sandbox: set[str] = set()
        self.retrying: set[str] = set()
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
                if button in self.retrying:
                    self._try_release(button)
                else:
                    self._interrupt(button)
                self.drain()
                return

    def _sync(self) -> None:
        self.display.sync()
        failure = self.errors.get_error()
        if failure is not None:
            self.errors.reset()
            raise failure

    def _connect(self) -> None:
        from Xlib.display import Display

        self.display = Display()
        self.errors = error.CatchError()
        self.display.set_error_handler(self.errors)

    def _open(self) -> None:
        if os.environ.get("XDG_SESSION_TYPE", "").lower() == "wayland":
            raise RuntimeError("Mouse holds require an X11 session")
        self._connect()
        self.opcode, self.master, self.sources = pointer_sources(self.display)
        root = self.display.screen().root
        root.xinput_select_events([(xi.AllMasterDevices, xi.RawButtonPressMask)])
        self._sync()
        self.reader = QSocketNotifier(self.display.fileno(), QSocketNotifier.Type.Read, self)
        self.reader.activated.connect(self.drain)

    def _close(self) -> None:
        if self.reader is not None:
            self.reader.setEnabled(False)
            self.reader.deleteLater()
            self.reader = None
        display, self.display = self.display, None
        if display is not None:
            try:
                display.close()
            except Exception as exc:
                print(f"Could not close mouse display: {exc}", file=sys.stderr)

    def down(self, button: str, turn: int | None, check_target: Callable[[int, int], None], *, sandbox=False) -> None:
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
            if sandbox:
                self.sandbox.add(button)
            self.timers[button].start(HOLD_TIMEOUT_MS)
            self.display.xtest_fake_input(X.ButtonPress, number)
            self._sync()
        except Exception:
            if button in self.held:
                self._release(button)
            elif not self.held:
                self._close()
            raise
        finally:
            self.drain()  # A round trip can buffer events without another fd wakeup.
        if button not in self.held:
            raise RuntimeError("Mouse hold was interrupted")

    def _already_up(self, number: int) -> bool:
        # A failed sync may have lost only the acknowledgment. The master
        # pointer also includes physical buttons, so check XTEST itself.
        devices = self.display.xinput_query_device(xi.AllDevices).devices
        states = [item.state[number - 1] for device in devices
                  if self.sources.get(device.deviceid) == "XTEST"
                  for item in device.classes if item.type == xi.ButtonClass]
        return bool(states) and not any(states)

    def _release(self, button: str) -> None:
        number = button_number(button)
        try:
            if self.display is None:
                self._connect()  # The monitoring connection may have failed.
            if button not in self.retrying or not self._already_up(number):
                self.display.xtest_fake_input(X.ButtonRelease, number)
                self._sync()
        except Exception:
            self.retrying.add(button)
            self.timers[button].start(RELEASE_RETRY_MS)
            if self.reader is None:
                self._close()
            raise
        self.retrying.discard(button)
        self.sandbox.discard(button)
        del self.held[button]
        self.timers[button].stop()
        if not self.held:
            self._close()

    def _try_release(self, button: str) -> None:
        try:
            self._release(button)
        except Exception as exc:
            print(f"Could not release {button}: {exc}", file=sys.stderr)

    def up(self, button: str, turn: int | None) -> bool:
        button_number(button)
        if button not in self.held or self.held[button] != turn:
            return False
        try:
            self._release(button)
        except Exception:
            self.interrupted()
            raise
        finally:
            self.drain()
        return True

    def stop_sandbox(self) -> None:
        for button in list(self.sandbox):
            self._try_release(button)

    def stop(self, turn: int | None = None) -> bool:
        for button, owner in list(self.held.items()):
            if turn is None or turn == owner:
                self._try_release(button)
        if turn is not None:
            self.drain()
        return not any(turn is None or turn == owner for owner in self.held.values())

    def _interrupt(self, button: str) -> None:
        if button in self.held:
            self._try_release(button)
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
            self._close()
            self.stop()
            self.interrupted()
