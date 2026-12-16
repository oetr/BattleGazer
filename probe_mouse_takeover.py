#!/usr/bin/env python3
"""Test a left-button handoff from XTEST to a real mouse in a local X11 window."""

from __future__ import annotations

import os
import struct
import sys

from PySide6.QtCore import QRect, QSocketNotifier, Qt, QTimer
from PySide6.QtGui import QColor, QCursor, QPainter
from PySide6.QtWidgets import QApplication, QWidget
from Xlib import X, error
from Xlib.display import Display
from Xlib.ext import ge, xinput as xi, xtest


HOLD_MS = 5000


def pointer_sources(display):
    if not all(display.has_extension(name) for name in (xi.extname, ge.extname, xtest.extname)):
        raise RuntimeError("XInput, Generic Events and XTEST are required")
    # python-xlib's xinput_query_version() requests 2.0, without raw source IDs.
    opcode = display.display.get_extension_major(xi.extname)
    version = xi.XIQueryVersion(display=display.display, opcode=opcode, major_version=2, minor_version=1)
    if (version.major_version, version.minor_version) < (2, 1):
        raise RuntimeError("XInput 2.1 or later is required for raw events during grabs")
    if display.get_pointer_mapping()[0] != 1:
        raise RuntimeError("This left-button experiment needs standard button 1 mapping")

    devices = display.xinput_query_device(xi.AllDevices).devices
    masters = [d.deviceid for d in devices if d.enabled and d.use == xi.MasterPointer]
    if len(masters) != 1:
        raise RuntimeError("This experiment expects one shared X11 pointer")
    sources = {
        d.deviceid: "XTEST" if "XTEST" in d.name.upper() else "other"
        for d in devices if d.enabled and d.use == xi.SlavePointer and d.attachment == masters[0]
    }
    if set(sources.values()) != {"XTEST", "other"}:
        raise RuntimeError("Need both an XTEST and a non-XTEST pointer")
    return opcode, masters[0], sources


def raw_left(event, opcode, master):
    if (event.type != ge.GenericEventCode or event.send_event or event.extension != opcode
            or event.evtype not in (xi.RawButtonPress, xi.RawButtonRelease)):
        return None
    # GenericEvent.data starts at byte 10 of xXIRawEvent, before deviceid.
    device, stamp, button, source = struct.unpack_from("=HIIH10x", event.data)
    if device == master and button == 1:
        return source, stamp, event.evtype == xi.RawButtonPress
    return None


def verdict(raw, qt, moved):
    edges = [edge for edge, _, _ in raw]
    if edges == ["XTEST down", "other down", "other up", "XTEST up"]:
        return "Quick click detected. Repeat, holding left while you keep moving."
    if edges != ["XTEST down", "other down", "XTEST up", "other up"]:
        return "Incomplete or unexpected XI2 sequence. Check the terminal trace."
    start, press, handoff, end = raw
    if start[1] != handoff[1] or press[1] != end[1]:
        return "Press detected, but the release sources did not match."
    if qt != [("down", start[2]), ("up", end[2])]:
        return "Press detected, but Qt did not receive one matching press and release."
    if moved is None or not handoff[2] < moved < end[2]:
        return "One Qt pair. Move longer after takeover to verify continuous dragging."
    return "PASS: one continuous Qt drag until you released the mouse."


class Probe(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("X11 mouse takeover experiment")
        self.setFixedSize(760, 450)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.square = QRect(332, 235, 96, 96)
        self.offset = None
        self.display = self.reader = None
        self.owned = False
        self.raw, self.qt = [], []
        self.status = "Ready. Esc cancels. The synthetic button releases after 5 seconds at most."
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.timer.timeout.connect(self.finish_trial)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setPen(self.palette().windowText().color())
        painter.drawText(16, 24, "1. Hover over the square. Press Space, then move without clicking.")
        painter.drawText(16, 46, "2. Hold your left mouse button, keep moving, then let go.")
        painter.drawText(16, 74, self.status)
        painter.drawText(16, 98, "XI2:  " + " → ".join(edge for edge, _, _ in self.raw))
        painter.drawText(16, 119, "Qt:    " + " → ".join(edge for edge, _ in self.qt))
        color = "#168660" if self.owned else "#db8a13" if self.offset is not None else "#427ed4"
        painter.fillRect(self.square, QColor(color))
        painter.end()

    def on_target(self):
        pos = QCursor.pos()
        return (self.isActiveWindow() and self.hasFocus() and QApplication.widgetAt(pos) is self
                and self.square.contains(self.mapFromGlobal(pos)))

    def keyPressEvent(self, event):
        if event.isAutoRepeat():
            return
        if event.key() == Qt.Key.Key_Escape:
            self.stop()
        elif event.key() == Qt.Key.Key_Space and self.display is None:
            if not self.on_target():
                self.status = "Put the pointer on the square first."
                self.update()
                return
            try:
                self.start()
            except Exception as exc:
                self.stop(f"Cannot start: {exc}")

    def sync(self):
        self.display.sync()
        failure = self.errors.get_error()
        if failure is not None:
            self.errors.reset()
            raise failure

    def start(self):
        self.raw, self.qt = [], []
        self.moved = self.peer = None
        # Observe through a different X client than the Qt window receiving the drag.
        self.display = Display()
        self.errors = error.CatchError()
        self.display.set_error_handler(self.errors)
        self.opcode, self.master, self.sources = pointer_sources(self.display)
        root = self.display.screen().root
        mask = xi.RawButtonPressMask | xi.RawButtonReleaseMask
        root.xinput_select_events([(xi.AllMasterDevices, mask)])
        self.sync()
        self.reader = QSocketNotifier(self.display.fileno(), QSocketNotifier.Type.Read, self)
        self.reader.activated.connect(self.drain)
        print("Trial; pointer source IDs:", self.sources, flush=True)
        if not self.on_target():
            raise RuntimeError("Pointer or focus left the target")
        if root.query_pointer().mask & X.Button1Mask:
            raise RuntimeError("Left button already down")

        self.status = "XTEST holding left. Move, then press and hold your left button."
        self.update()
        self.timer.start(HOLD_MS)
        self.owned = True
        self.display.xtest_fake_input(X.ButtonPress, 1)
        self.sync()
        self.drain()  # sync() may already have buffered raw events.

    def release(self):
        if self.owned:
            self.display.xtest_fake_input(X.ButtonRelease, 1)
            self.owned = False
            self.sync()
            print("[Probe] Sent XTEST left release", flush=True)

    def drain(self):
        try:
            while self.display is not None and self.display.pending_events():
                button = raw_left(self.display.next_event(), self.opcode, self.master)
                if button is None:
                    continue
                source, stamp, down = button
                kind = self.sources.get(source, "unknown")
                edge = f"{kind} {'down' if down else 'up'}"
                self.raw.append((edge, source, stamp))
                print(f"{stamp:10}  XI2 left {edge}  source={source}", flush=True)
                if kind == "other" and down and self.owned:
                    self.peer = source
                    self.release()
                    self.status = "Takeover detected. Keep moving with left held, then release it."
                    self.timer.start(HOLD_MS)
                elif not down and source == self.peer:
                    # Allow Qt's separate connection time to deliver the final release.
                    self.timer.start(150)
                self.update()
        except Exception as exc:
            self.stop(f"Trial error: {exc}")

    def record_qt(self, event, edge):
        stamp = event.timestamp() & 0xFFFFFFFF
        self.qt.append((edge, stamp))
        print(f"{stamp:10}  Qt left {edge}", flush=True)
        self.update()

    def mousePressEvent(self, event):
        if self.display is not None and event.button() == Qt.MouseButton.LeftButton:
            pos = event.position().toPoint()
            if self.square.contains(pos):
                self.offset = pos - self.square.topLeft()
            self.record_qt(event, "down")

    def mouseMoveEvent(self, event):
        if self.offset is not None and event.buttons() & Qt.MouseButton.LeftButton:
            pos = event.position().toPoint() - self.offset
            self.square.moveTo(max(0, min(pos.x(), self.width() - self.square.width())),
                               max(132, min(pos.y(), self.height() - self.square.height())))
            self.moved = event.timestamp() & 0xFFFFFFFF
            self.update()

    def mouseReleaseEvent(self, event):
        if self.display is not None and event.button() == Qt.MouseButton.LeftButton:
            self.offset = None
            self.record_qt(event, "up")

    def finish_trial(self):
        if self.owned:
            self.stop("Timeout: no non-XTEST left press detected in five seconds.")
        else:
            self.stop(verdict(self.raw, self.qt, self.moved))

    def stop(self, reason=None):
        if self.display is None and reason is None:
            return
        self.timer.stop()
        if self.reader is not None:
            self.reader.setEnabled(False)
            self.reader.deleteLater()
            self.reader = None
        try:
            self.release()
        except Exception as exc:
            reason = f"XTEST release failed: {exc}"
        finally:
            display, self.display = self.display, None
            self.owned = False
            if display is not None:
                display.close()
        self.offset = None
        self.status = reason or "Cancelled."
        print(self.status, flush=True)
        self.update()

    def focusOutEvent(self, event):
        self.stop()
        super().focusOutEvent(event)

    def closeEvent(self, event):
        self.stop()
        super().closeEvent(event)


def main():
    if not os.environ.get("DISPLAY") or os.environ.get("XDG_SESSION_TYPE") == "wayland":
        raise SystemExit("Run this probe in an X11 session.")
    app = QApplication([])
    if app.platformName() != "xcb":
        raise SystemExit("The Qt xcb platform is required.")
    probe = Probe()
    app.aboutToQuit.connect(probe.stop)
    probe.show()
    probe.setFocus()
    try:
        return app.exec()
    finally:
        probe.stop()


if __name__ == "__main__":
    sys.exit(main())
