#!/usr/bin/env python3
"""Show a click-through gaze marker using a saved BattleGazer CNN checkpoint.

Use --no-gaze to run conversation and desktop control without gaze models or cameras.

Linux desktop dependencies: PySide6, opencv-python, mediapipe, numpy, torch,
and pynput. Native mouse motion needs X11, evdev and /dev/uinput access.
Global Space/Enter listening generally requires an X11 session;
Wayland may deny global input hooks or always-on-top surfaces.
"""

from __future__ import annotations

import argparse
import base64
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, ExitStack
import glob
import json
import math
import os
import re
import socket
import signal
import stat
import subprocess
import sys
from threading import Event, Lock, Thread
import time
import uuid
from pathlib import Path
import tempfile
from typing import Sequence

from desktop_control import (CANVAS_Z, CAPTURE_TOOLS, JOB_TOOLS, LAYER_PRESETS, PERMISSION_TOOLS, SCREEN_TOOLS, TASK_TOOLS,
                             CONVERSATION_COMMANDS, WORKER_COMMANDS, DesktopJob, ToolProfile, capture_options, checked_screens,
                             key_identity, monitor_layout,
                             overlay_element_with_defaults, validate_z_index)
from mouse_buttons import RELEASE_RETRY_MS, MouseHolds, button_number, check_released
from keyboard_target import KeyboardTarget
from python_sandbox import DEFAULT_SECONDS, MAX_PYTHON_KEYS, SandboxJob
from screen_tools import ScreenJob
from desktop_access import DesktopAccess
from permissions import AGENT, StaleGrantError
from task_layers import LayerTasks, load_picture, paint_layers
from workspaces import WorkspaceStore
from smooth_scroll import MouseOutput

import numpy as np
from gaze_filter import OneEuroGazeFilter
import torch
from torch import nn
from PySide6.QtCore import Qt, QThread, QTimer, Signal, QObject, Slot, QBuffer, QEvent, QIODevice, QPoint, QRect
from PySide6.QtGui import QColor, QCursor, QImage, QPainter, QPen, QPixmap, QRegion
from PySide6.QtWidgets import QApplication, QWidget


CHECKPOINT_FORMAT = "battlegazer-eye-gaze-cnn"
CHECKPOINT_VERSION = 1
EYE_CROP_WIDTH = 32
EYE_CROP_HEIGHT = 24
GAZE_FEATURE_COUNT = 22
SCREENSHOT_WIDTH = 480
SCREENSHOT_HEIGHT = 320

# Neutral lightness runs from grape through bubblegum to banana. Each RGB
# primary instead contributes cyan, orange or lime as the color gets stronger.
_CANDY_GRAYS = np.vstack((
    np.linspace((54, 9, 100), (255, 102, 182), 128, endpoint=False, dtype=np.float32),
    np.linspace((255, 102, 182), (255, 245, 82), 128, dtype=np.float32),
))
_CANDY_PRIMARIES = np.array([(0, 232, 255), (255, 91, 0), (105, 255, 0)], dtype=np.float32)

MAX_CONTROL_LINE = 32 * 1024 * 1024
CONTROL_REQUEST_TIMEOUT = 29
POINTER_COMMANDS = {"move", "move_delta", "move_mouse_relative", "click", "mouse_down"}
INPUT_COMMANDS = POINTER_COMMANDS | {"mouse_up", "scroll", "keys", "type"}
DEFAULT_CHECKPOINT = Path.home() / ".config" / "battlegazer" / "gaze-cnn.pt"
DEFAULT_LANDMARKER = Path("face_landmarker.task")


def active_x11_window_id(display: object | None = None) -> int:
    session_type = os.environ.get("XDG_SESSION_TYPE", "").lower()
    qt_platform = os.environ.get("QT_QPA_PLATFORM", "").split(":", 1)[0].lower()
    wayland_display_only = bool(os.environ.get("WAYLAND_DISPLAY")) and not os.environ.get("DISPLAY")
    if session_type == "wayland" or qt_platform.startswith("wayland") or wayland_display_only:
        raise RuntimeError(
            "Input target protection cannot determine global focus on Wayland; "
            "reliable X11 _NET_ACTIVE_WINDOW information is required."
        )
    if display is not None:
        # Reuse an X connection rather than launching xprop on every animation frame.
        from Xlib import Xatom
        atom = display.intern_atom("_NET_ACTIVE_WINDOW", only_if_exists=True)
        prop = display.screen().root.get_full_property(atom, Xatom.WINDOW) if atom else None
        if prop is None or prop.format != 32 or len(prop.value) != 1 or not prop.value[0]:
            raise RuntimeError("Cannot determine active desktop window from X11 _NET_ACTIVE_WINDOW")
        return int(prop.value[0])
    try:
        output = subprocess.run(
            ["xprop", "-root", "_NET_ACTIVE_WINDOW"],
            capture_output=True,
            text=True,
            check=True,
            timeout=0.5,
        ).stdout
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(
            f"Cannot determine active desktop window via X11 _NET_ACTIVE_WINDOW: {exc}"
        ) from exc
    match = re.search(r"window id # (0x[0-9a-fA-F]+)", output)
    if match is None:
        raise RuntimeError("Cannot determine active desktop window from X11 _NET_ACTIVE_WINDOW")
    window_id = int(match.group(1), 16)
    if window_id == 0:
        raise RuntimeError("Cannot determine active desktop window: X11 reports no active window")
    return window_id


def default_socket_path() -> Path:
    configured = os.environ.get("BATTLEGAZER_SOCKET")
    if configured:
        return Path(configured)
    runtime_dir = os.environ.get("XDG_RUNTIME_DIR")
    if runtime_dir:
        return Path(runtime_dir) / "battlegazer.sock"
    return Path(tempfile.gettempdir()) / f"battlegazer-{os.getuid()}.sock"


def screenshot_crop(center: Sequence[float], bounds: Sequence[int]) -> tuple[int, int, int, int]:
    if len(center) != 2 or len(bounds) != 4:
        raise ValueError("Expected a point and screen bounds")
    x, y = map(float, center)
    sx, sy, width, height = map(int, bounds)
    if not np.isfinite((x, y)).all() or min(width, height) <= 0:
        raise ValueError("Invalid screenshot point or screen bounds")
    if width < SCREENSHOT_WIDTH or height < SCREENSHOT_HEIGHT:
        raise ValueError("Monitor is smaller than the screenshot crop")
    left = min(max(round(x - SCREENSHOT_WIDTH / 2), sx), sx + width - SCREENSHOT_WIDTH)
    top = min(max(round(y - SCREENSHOT_HEIGHT / 2), sy), sy + height - SCREENSHOT_HEIGHT)
    return left, top, SCREENSHOT_WIDTH, SCREENSHOT_HEIGHT


def monitor_local_to_global(screen_geometries: Sequence[Sequence[int]], monitor: object,
                            x: object, y: object, *, allow_outside: bool = False) -> tuple[int, int]:
    if isinstance(monitor, bool) or not isinstance(monitor, int) or not 0 <= monitor < len(screen_geometries):
        raise ValueError("monitor must be a valid zero-based index")
    sx, sy, width, height = map(int, screen_geometries[monitor])
    values = []
    for value, name, limit in ((x, "x", width), (y, "y", height)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
            raise ValueError(f"{name} must be a finite number")
        if not allow_outside and not 0 <= value < limit:
            raise ValueError(f"{name} coordinate {value} is outside monitor {monitor}")
        values.append(round(value) if allow_outside else min(round(value), limit - 1))
    local_x, local_y = values
    return sx + local_x, sy + local_y


def global_to_monitor_local(screen_geometries: Sequence[Sequence[int]], x: object,
                            y: object) -> dict[str, int] | None:
    if (isinstance(x, bool) or not isinstance(x, (int, float)) or not np.isfinite(x)
            or isinstance(y, bool) or not isinstance(y, (int, float)) or not np.isfinite(y)):
        return None
    for monitor, (sx, sy, width, height) in enumerate(screen_geometries):
        if sx <= x < sx + width and sy <= y < sy + height:
            local_x = min(round(x - sx), width - 1)
            local_y = min(round(y - sy), height - 1)
            return {"monitor": monitor, "x": local_x, "y": local_y}
    return None


def overlay_local_rect(rect: Sequence[int], desktop_bounds: Sequence[int]) -> tuple[int, int, int, int]:
    x, y, width, height = map(int, rect)
    origin_x, origin_y = map(int, desktop_bounds[:2])
    return x - origin_x, y - origin_y, width, height


def paint_annotation(canvas: QImage | QPainter | None, desktop_bounds: Sequence[int], request: object,
                     clip_rect: Sequence[int] | None = None) -> None:
    """Validate the entire batch before painting; pass no canvas for validation alone."""
    if not isinstance(request, dict):
        raise ValueError("Drawing request must be an object")
    elements = request.get("elements")
    if not isinstance(elements, list) or not elements:
        raise ValueError("elements must be a non-empty list")
    if len(elements) > 100:
        raise ValueError("A drawing batch cannot contain more than 100 elements")
    origin_x, origin_y = map(int, desktop_bounds[:2])

    def coordinate(element: dict[str, object], name: str) -> int:
        value = element.get(name)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
            raise ValueError(f"{name} must be a finite number")
        result = round(value) - (origin_x if name in ("x", "x1", "x2") else origin_y)
        if not -(2**31) <= result < 2**31:
            raise ValueError(f"{name} is outside the supported coordinate range")
        return result

    def positive_integer(element: dict[str, object], name: str, maximum: int = 512) -> int:
        value = element.get(name)
        if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= maximum:
            raise ValueError(f"{name} must be an integer from 1 to {maximum}")
        return value

    validated = []
    picture_bytes = 0
    for index, element in enumerate(elements, 1):
        try:
            if not isinstance(element, dict):
                raise ValueError("each element must be an object")
            kind = element.get("type")
            if kind not in ("text", "rect", "ellipse", "line", "erase", "image"):
                raise ValueError("type must be text, rect, ellipse, line, erase or image")
            element = overlay_element_with_defaults(element)
            item: dict[str, object] = {"type": kind}
            coordinate_names = ("x1", "y1", "x2", "y2") if kind == "line" else ("x", "y")
            item.update((name, coordinate(element, name)) for name in coordinate_names)
            if kind in ("rect", "ellipse", "erase"):
                item["width"] = positive_integer(element, "width", maximum=32768)
                item["height"] = positive_integer(element, "height", maximum=32768)
            if kind == "text":
                text = element.get("text")
                if not isinstance(text, str) or not text:
                    raise ValueError("text must be a non-empty string")
                item["text"] = text
                item["size"] = positive_integer(element, "size")
            if kind == "image":
                item["picture"] = load_picture(element.get("image"))
                picture_bytes += item["picture"].sizeInBytes()
                if picture_bytes > 64 * 1024**2:
                    raise ValueError("Too many image pixels in drawing")
            elif kind != "erase":
                color_value = element["color"]
                color = QColor(color_value) if isinstance(color_value, str) else QColor()
                if not color.isValid():
                    raise ValueError("color must be a valid Qt color string")
                item["color"] = color
                if kind != "text":
                    item["stroke_width"] = positive_integer(element, "stroke_width")
            validated.append(item)
        except ValueError as exc:
            raise ValueError(f"element {index}: {exc}") from exc

    if canvas is None:
        return
    shared = isinstance(canvas, QPainter)
    painter = canvas if shared else QPainter(canvas)
    if shared:
        painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    if clip_rect is not None:
        painter.setClipRect(*map(int, clip_rect))
    try:
        for element in validated:
            kind = element["type"]
            if kind == "erase":
                painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Clear)
                painter.fillRect(element["x"], element["y"], element["width"], element["height"],
                                 Qt.GlobalColor.transparent)
                painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)
            elif kind == "image":
                painter.drawImage(element["x"], element["y"], element["picture"])
            elif kind == "text":
                font = painter.font()
                font.setPixelSize(element["size"])
                painter.setFont(font)
                painter.setPen(element["color"])
                painter.drawText(element["x"], element["y"], element["text"])
            else:
                painter.setPen(QPen(element["color"], element["stroke_width"]))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                if kind == "rect":
                    painter.drawRect(element["x"], element["y"], element["width"], element["height"])
                elif kind == "ellipse":
                    painter.drawEllipse(element["x"], element["y"], element["width"], element["height"])
                else:
                    painter.drawLine(element["x1"], element["y1"], element["x2"], element["y2"])
    finally:
        if shared:
            painter.restore()
        else:
            painter.end()


def screenshot_image(selected: frozenset[str], desktop_image: object, annotation_canvas: QImage | None,
                     rect: Sequence[int], desktop_bounds: Sequence[int], temporary: QImage | None = None,
                     layers: dict | None = None, canvas_z: dict | None = None) -> object:
    if selected == LAYER_PRESETS["desktop"]:
        if desktop_image is None:
            raise ValueError("desktop image is required for this screenshot mode")
        return desktop_image
    if annotation_canvas is None:
        raise ValueError("annotation canvas is required for this screenshot mode")
    left, top, width, height = overlay_local_rect(rect, desktop_bounds)
    if "desktop" not in selected:
        image = QImage(width, height, QImage.Format.Format_ARGB32_Premultiplied)
        image.fill(Qt.GlobalColor.transparent)
    else:
        if desktop_image is None:
            raise ValueError("desktop image is required for this screenshot mode")
        image = desktop_image.toImage() if isinstance(desktop_image, QPixmap) else desktop_image.copy()
        if not isinstance(image, QImage) or (image.width(), image.height()) != (width, height):
            raise ValueError("Desktop and annotation crops must have matching dimensions")
    painter = QPainter(image)
    painter.translate(-left, -top)
    paint_layers(painter, annotation_canvas, temporary, layers or {}, canvas_z or CANVAS_Z, selected)
    painter.end()
    return image


def clown_vision_image(image: QImage | QPixmap) -> QImage:
    if isinstance(image, QPixmap):
        image = image.toImage()
    # Straight RGBA keeps the remap independent of overlay opacity.
    result = image.convertToFormat(QImage.Format.Format_RGBA8888)
    pixels = np.ndarray((result.height(), result.width(), 4), dtype=np.uint8,
                        buffer=result.bits(), strides=(result.bytesPerLine(), 4, 1))
    # Bound temporary storage even for a whole high-resolution monitor.
    for start in range(0, result.height(), 64):
        channels = np.moveaxis(pixels[start:start + 64, :, :3], -1, 0)
        red, green, blue = channels
        low = np.minimum(np.minimum(red, green), blue)
        high = np.maximum(np.maximum(red, green), blue)
        lightness = (low.astype(np.uint16) + high) // 2
        strength = (high - low).astype(np.float32) / 255
        # Only the color above the common gray component contributes to hue.
        r, g, b = [(channel - low).astype(np.float32) for channel in channels]
        total = np.maximum(r + g + b, 1)
        for output, grays, (cr, cg, cb) in zip(channels, _CANDY_GRAYS.T, _CANDY_PRIMARIES.T):
            neutral = grays[lightness]
            hue = (r * cr + g * cg + b * cb) / total
            output[:] = np.rint(neutral + strength * (hue - neutral))
    return result


class DesktopController:
    def __init__(self, desktop: object) -> None:
        self.desktop = desktop

    def dispatch(self, request: object, *, sandbox: bool = False) -> dict[str, object]:
        try:
            if not isinstance(request, dict) or not isinstance(request.get("command"), str):
                raise ValueError("Request must be an object with a command")
            command = request["command"]
            if command == "state":
                return {"ok": True, **self.desktop.desktop_state()}
            if command in ("screenshot_gaze", "screenshot_pointer"):
                return {"ok": True, **self.desktop.capture_crop(
                    command.removeprefix("screenshot_"), request, raw=sandbox
                )}
            if command == "screenshot_monitor":
                return {"ok": True, **self.desktop.capture_monitor(
                    request.get("monitor"), request, raw=sandbox
                )}
            if command == "draw_overlay":
                return {"ok": True, **self.desktop.draw_overlay(request, temporary=sandbox)}
            if command == "clear_overlays":
                return {"ok": True, **self.desktop.clear_overlays(temporary=sandbox)}
            if sandbox and command in ("move", "move_delta"):
                # A tight loop must not pull the user's cursor off the Stop button.
                cursor = QCursor.pos()
                self.desktop.assert_mouse_target_allowed(cursor.x(), cursor.y())
            if command == "move":
                return {"ok": True, **self.desktop.move_pointer(
                    request.get("monitor"), request.get("x"), request.get("y")
                )}
            if command == "move_delta":
                return {"ok": True, **self.desktop.move_pointer_delta(request.get("dx"), request.get("dy"))}
            if command == "click":
                return {"ok": True, **self.desktop.click(
                    request.get("button"), request.get("count", 1), request.get("duration", 0)
                )}
            if command == "scroll":
                return {"ok": True, **self.desktop.scroll(
                    request.get("dx", 0), request.get("dy", 0), request.get("duration", 0)
                )}
            if command == "keys":
                return {"ok": True, **self.desktop.press_keys(
                    request.get("keys"), request.get("duration", 0), request.get("action", "press"),
                    sandbox=sandbox
                )}
            if command == "type":
                return {"ok": True, **self.desktop.type_text(request.get("text"))}
            if command == "status":
                return {"ok": True, **self.desktop.set_status(request)}
            if command == "conversation_event":
                return {"ok": True, **self.desktop.conversation_event(request)}
            if command == "conversation_metadata":
                return {"ok": True, **self.desktop.conversation_metadata(request)}
            if command == "microphone_state":
                return {"ok": True, **self.desktop.microphone_state()}
            if command == "take_typed_messages":
                return {"ok": True, "messages": self.desktop.take_typed_messages()}
            if command == "mute_microphone":
                return {"ok": True, **self.desktop.mute_microphone()}
            if command == "speech_events":
                since = request.get("since")
                if isinstance(since, bool) or not isinstance(since, int) or since < 0:
                    raise ValueError("since must be a non-negative integer")
                voice = getattr(self.desktop, "voice", None)
                if voice is None:
                    raise RuntimeError("Voice service is unavailable")
                from dataclasses import asdict
                with voice._lock:
                    revision = voice._revision
                    available = voice._available
                    events = [asdict(event) for event in voice._events if event.revision > since]
                return {"ok": True, "revision": revision, "events": events,
                        "muted": voice.muted, "available": available,
                        "instance_id": voice.instance_id}
            if command == "acknowledge_speech":
                revision = request.get("revision")
                if isinstance(revision, bool) or not isinstance(revision, int) or revision < 0:
                    raise ValueError("revision must be a non-negative integer")
                voice = getattr(self.desktop, "voice", None)
                if voice is None:
                    raise RuntimeError("Voice service is unavailable")
                with voice._lock:
                    if revision > voice._revision:
                        raise ValueError("revision exceeds the current speech revision")
                    voice._events = [event for event in voice._events if event.revision > revision]
                return {"ok": True}
            if command == "conversation_window":
                return {"ok": True, **self.desktop.show_conversation_window()}
            if command == "set_conversation_geometry":
                return {"ok": True, **self.desktop.set_conversation_geometry(
                    request.get("x"), request.get("y"), request.get("width"), request.get("height")
                )}
            if command == "navigate_conversation":
                query = request.get("query")
                if not isinstance(query, str) or not query.strip():
                    raise ValueError("query must be a non-empty string")
                identifier = self.desktop.conversation_history.find_latest(query)
                if identifier is None:
                    raise ValueError(f'No conversation message matched "{query}"')
                self.desktop.conversation_window.navigate_to_message(identifier)
                return {"ok": True, "id": identifier}
            raise ValueError(f"Unknown command: {command}")
        except Exception as exc:
            return {"ok": False, "error": str(exc)}


def checked_deltas(dx: object, dy: object, duration: object, units: str) -> tuple[int, int, float]:
    for value, name in ((dx, "dx"), (dy, "dy")):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{name} must be an integer")
    if dx == 0 and dy == 0:
        raise ValueError("At least one delta must be non-zero")
    if max(abs(dx), abs(dy)) > 2400:
        raise ValueError(f"Distances must be within -2400..2400 {units}")
    if isinstance(duration, bool) or not isinstance(duration, (int, float)) or not 0 <= duration <= 10:
        raise ValueError("duration must be between 0 and 10 seconds")
    return dx, dy, float(duration)


def check_clickable(button: str) -> None:
    from Xlib.display import Display

    with closing(Display()) as display:
        check_released(button, display.screen().root.query_pointer().mask)


class DesktopControlBridge(QObject):
    request = Signal(object)
    job_done = Signal(object, object)

    def __init__(self, controller: DesktopController, profile: ToolProfile = ToolProfile.DESKTOP,
                 python_mode: str | None = None) -> None:
        super().__init__()
        self.controller = controller
        self.profile = profile
        self.python_mode = python_mode if profile is ToolProfile.DESKTOP else None
        self.active_job: DesktopJob | None = None
        self.tasks = None
        self.job_envelope: dict | None = None
        self.job_done.connect(self.finish_job, Qt.ConnectionType.QueuedConnection)
        self.lock = Lock()
        self.stopped = False
        self.reflex_mode = False
        self.reflex_revision = 0
        self.permission_cutoff = 0
        self.workspace = None
        self.session = uuid.uuid4().hex
        self.generation = uuid.uuid4().hex
        self.cancelled = Event()
        self.typing: dict[str, object] | None = None
        self.characters = 0
        self.type_timer = QTimer(self)
        self.type_timer.setSingleShot(True)
        self.type_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.type_timer.timeout.connect(self.type_tick)
        self.motion: dict[str, object] | None = None
        self.motion_window = 0
        self.motion_display = None
        self.motion_steps = TimedDeltas(self.motion_tick)
        self.buttons = MouseHolds(self.interrupt_drag)
        self.mouse_cutoff = 0
        self.motion_cutoff = 0
        self.request.connect(self.execute, Qt.ConnectionType.QueuedConnection)
        self.access = DesktopAccess(self)
        self.permissions = self.access.store
        from workspace_agents import WorkspaceAgents
        self.workers = WorkspaceAgents(self)
        self.expiry_timer = QTimer(self)
        self.expiry_timer.timeout.connect(self.access.tick)

    def stop_tools(self) -> bool:
        self.cancelled.set()
        self.workers.suspend('Permissions paused' if self.permissions.paused else
                             'Stop button' if self.stopped else 'Stop all tools')
        if self.tasks is not None:
            self.tasks.suspend()
            self.access.refresh_inputs()  # Failed streams aren't transitioned by suspend().
        released = self.buttons.stop()
        if self.active_job is not None:
            self.finish_job(self.active_job, {"ok": False, "cancelled": True})
        return self.stop_inputs() and released

    def load_permissions(self, settings):
        # Restore the native pause before preparing any saved device or task access.
        if settings.value('permissions/paused', '0') != '0':
            self.pause_permissions(True)
        try:
            self.permissions.load_rules(settings)
        except ValueError as exc:
            print(f'{exc}; using Ask as needed', file=sys.stderr, flush=True)

    def activate_workspace(self, workspace, staged):
        if self.permissions.privacy.changing:
            raise RuntimeError('Finish changing Focus before switching workspaces')
        with self.lock:
            self.generation = uuid.uuid4().hex
            old = self.tasks
            old.save()
            settings, old.settings = old.settings, None
            try:
                if not self.stop_tools():
                    raise RuntimeError('Input release pending. The agent has stopped; try switching again.')
            except Exception:
                self.stopped = True
                old.settings = settings
                raise
            # Settle outstanding captures against the original budgets before revoking them.
            old.close()
            self.permissions.enter_workspace()
            self.access.timed_button = None
            old.layers.clear()
            staged.bind_permissions()
            self.workspace = workspace
            self.session = uuid.uuid4().hex
            self.permission_cutoff = time.monotonic_ns()
            # A turn-local stop_all_tools is paired with a resume from the now-expired generation.
            if not (self.stopped or self.permissions.paused):
                self.cancelled = Event()

    @property
    def focus(self):
        return self.permissions.privacy.private

    def set_focus(self, enabled):
        """Close main delivery first; only commit a prepared public view."""
        if self.focus == enabled:
            return
        if not self.workspace or self.profile is not ToolProfile.DESKTOP or self.stopped:
            raise ValueError('Focus requires an active desktop workspace')
        desktop = self.controller.desktop
        with self.permissions.privacy.transition(enabled):
            with self.lock:
                self.generation = uuid.uuid4().hex
                self.permission_cutoff = time.monotonic_ns()
                if self.cancelled.is_set() and not self.permissions.paused:
                    # The socket may have signalled Stop before Qt receives it.
                    if not self.stop_tools():
                        raise RuntimeError('Input release pending. Try changing Focus again in a moment.')
                    self.cancelled = Event()
            if desktop.voice is not None:
                desktop.voice.set_main_delivery(False)
                desktop.clear_speech_drafts()
            desktop.take_typed_messages()
            if self.active_job is not None:
                self.finish_job(self.active_job, dict(ok=False, cancelled=True))
            for device, grant in list(self.access.holders.items()):
                if grant.request.owner == AGENT:
                    self.access.release(device)
            # Always detach old readers, even on a retry after partial preparation.
            self.access.refresh_inputs()
            if not enabled:
                self.workers.prepare_public_audio()
                self.access.refresh_inputs(restore_main=True)
            desktop.conversation_window.set_focus_mode(enabled)
            if not enabled:
                if desktop.voice is not None:
                    desktop.voice.set_main_delivery(True)
                self.generation = uuid.uuid4().hex
                self.permission_cutoff = time.monotonic_ns()

    def pause_permissions(self, paused):
        """Native only. Invalidate in-flight turns without stopping chat or microphone input."""
        p = self.permissions
        if self.stopped or paused == p.paused:
            return
        with self.lock:
            self.generation = uuid.uuid4().hex
            self.permission_cutoff = time.monotonic_ns()
            p.paused = paused
            p.version += 1
            if paused:
                self.cancelled.set()
            else:
                self.cancelled = Event()
        if paused:
            self.stop_tools()
            self.controller.desktop.clear_overlays()
            self.controller.desktop.clear_overlays(temporary=True)
        if p.settings is not None:
            p.settings.setValue('permissions/paused', '1' if paused else '0')
        p.expire()
        for key, grant in list(p.grants.items()):
            if grant.terms.kind == 'microphone':
                continue
            p.cutoff[key] = self.permission_cutoff
            if not paused and grant.enabled:
                try:
                    p.prepare(grant.terms)
                except Exception:
                    p.revoke(*key, 'Unavailable')
        event = 'Permissions paused' if paused else 'Permissions resumed'
        p.changed(AGENT, None, event)
        if self.tasks:
            for owner in list(self.tasks.tasks):
                p.changed(owner, None, event)
        if not paused:
            p.apply_rules()

    def interrupt_drag(self) -> None:
        # Both local processes use the same monotonic clock. Even a model reply
        # arriving after takeover still carries the interrupted turn's start time.
        self.mouse_cutoff = time.monotonic_ns()
        cancelled = {"ok": False, "cancelled": True, "error": "Mouse hold interrupted"}
        self.finish_motion(cancelled)
        if self.active_job is not None and self.input_job(self.job_envelope["request"]["command"]):
            self.finish_job(self.active_job, cancelled)
            self.stop_inputs()

    def stop_inputs(self) -> bool:
        self.access.keys.clear()
        self.access.holders.clear()
        self.access.scroll = None
        self.access.sandbox_timers.clear()
        try:
            self.finish_typing({"ok": False, "cancelled": True})
            self.finish_motion({"ok": False, "cancelled": True})
            self.controller.desktop.timed_scroller.stop()
            self.controller.desktop.mouse_hold.stop()
        finally:
            keys_released = self.controller.desktop.key_hold.stop()
        return keys_released

    def input_job(self, command: str) -> bool:
        return command == "react_to_screen" or command == "run_python" and self.python_mode == "control"

    def job_cancelled(self, job: DesktopJob, envelope: dict) -> bool:
        # The socket sets the original Stop event before Qt handles Stop. Resume replaces it.
        return (job.cancelled.is_set() or envelope["generation"] != self.generation
                or envelope["expired"].is_set() or envelope["cancelled"].is_set())

    def job_expired(self, job: DesktopJob) -> bool:
        return (job is not self.active_job or self.job_cancelled(job, self.job_envelope)
                or job.clock() >= job.deadline)

    def start_job(self, envelope: dict) -> None:
        request = envelope["request"]
        name = request["command"]
        if request.get("generation") != self.generation:
            raise ValueError("Desktop jobs require the current agent generation")
        if self.active_job is not None or self.typing is not None or self.motion is not None:
            raise RuntimeError("Another desktop job or input action is active")
        if name == "run_python":
            if self.python_mode not in ("observe", "control"):
                raise ValueError("Python sandbox is not enabled for this agent")
            job = SandboxJob(request.get("code"), request.get("timeout", DEFAULT_SECONDS))
        else:
            job = ScreenJob(name, request.get("arguments"))
        allow_input = self.input_job(name)
        if allow_input:
            if any(g.request.owner != AGENT and self.access.busy(device)
                   for device, g in self.access.holders.items()):
                raise RuntimeError('A task owns active inputs')
            if not self.controller.desktop.key_hold.stop():
                raise RuntimeError("Keyboard release pending")
            self.access.keys.clear()

        posted = envelope.get("posted", time.monotonic_ns())

        def send(command: dict) -> dict:
            job.check()
            generation = envelope["generation"]
            child = {"request": {**command, "generation": generation, "mouse_turn": request.get("mouse_turn"),
                                 "turn_start": request.get('turn_start', posted)},
                     "generation": generation, "posted": posted,
                     "cancelled": envelope["cancelled"], "expired": job.cancelled,
                     "job": job, "done": Event()}
            self.request.emit(child)
            while True:
                done = child["done"].wait(0.02)
                if name == "watch_region":
                    # The sampling deadline bounds the grab, not delivery of its pixels.
                    if self.job_cancelled(job, envelope):
                        raise InterruptedError
                    if time.monotonic_ns() - posted >= CONTROL_REQUEST_TIMEOUT * 1_000_000_000:
                        raise RuntimeError("Desktop request timed out")
                elif not done:
                    job.check()
                if done:
                    return child["response"]

        def run() -> None:
            result = job.run_desktop(send, allow_input) if isinstance(job, SandboxJob) else job.run_desktop(send)
            if not job.cancelled.is_set():
                job.cancelled.set()  # Expire any queued call before notifying the GUI.
                self.job_done.emit(job, result)

        self.active_job, self.job_envelope = job, envelope
        try:
            if name == "react_to_screen":
                self.controller.desktop.key_hold.pin_focus(lambda: self.job_expired(job))
            Thread(target=run, name=name, daemon=False).start()
        except Exception:
            if name == "react_to_screen":
                self.controller.desktop.key_hold.stop()
            self.active_job = self.job_envelope = None
            raise

    @Slot(object, object)
    def finish_job(self, job: DesktopJob, result: dict) -> None:
        if job is not self.active_job:
            return
        job.cancelled.set()
        envelope = self.job_envelope
        if envelope.get("dispatching"):
            # A clean capture can pump Stop or worker completion before returning its frame.
            if result.get("cancelled") or "pending_result" not in envelope:
                envelope["pending_result"] = result
            return
        self.active_job = self.job_envelope = None
        if isinstance(job, SandboxJob):
            if self.python_mode == "control":
                if result.get("ok") and self.controller.desktop.key_hold.stop():
                    self.access.keys.clear()
                else:
                    self.buttons.stop(envelope["request"].get("mouse_turn"))
                    if not self.stop_inputs():
                        result.update(ok=False, error="Keyboard release pending")
            self.controller.desktop.clear_overlays(temporary=True)
        else:
            # An atomic capture or tap can finish after the worker's deadline.
            result["elapsed_ms"] = round((time.monotonic() - job.started) * 1000)
            if result.get("cancelled"):
                result["stop_reason"] = "cancelled"
            if job.label == "react_to_screen":
                self.controller.desktop.key_hold.stop()
                keys = envelope.get("taps", [])
                result.update(actions=len(keys), keys=keys)
        self.finish(envelope, job.with_capture_cost(result))
        for g in list(self.permissions.grants.values()):
            if g.request.owner == 'agent' and g.terms.kind == 'capture':
                self.permissions.finish(g)

    def dispatch_job(self, job: DesktopJob, request: dict) -> dict:
        envelope = self.job_envelope
        reaction = job.label == "react_to_screen"
        if reaction:
            self.controller.desktop.key_hold.check_focus()
            if self.job_expired(job):
                return {"ok": False, "cancelled": True}
        envelope["dispatching"] = True
        try:
            response = self.controller.dispatch(request, sandbox=True)
            if response.get("ok"):
                if request["command"] in CAPTURE_TOOLS:
                    if job.label in SCREEN_TOOLS:
                        # Native analysis consumes pixels, not a position observation.
                        response.pop('pointer', None)
                        response.pop('gaze', None)
                    response = job.register_frame(response)
                    if reaction and not job.cancelled.is_set():
                        self.controller.desktop.key_hold.check_focus()
                elif reaction and request["command"] == "keys":
                    envelope.setdefault("taps", []).extend(request["keys"])
            if job.cancelled.is_set() or reaction and self.job_expired(job):
                return {"ok": False, "cancelled": True}
            return response
        finally:
            del envelope["dispatching"]
            if "pending_result" in envelope:
                self.finish_job(job, envelope.pop("pending_result"))

    @Slot(bool)
    def set_reflex_mode(self, enabled: bool) -> None:
        if enabled != self.reflex_mode:
            self.reflex_mode = enabled
            # A listen call can be blocked even if the user switches back before the next request.
            self.reflex_revision += 1

    def set_enabled(self, enabled: bool) -> None:
        with self.lock:
            self.stopped = not enabled
            self.generation = uuid.uuid4().hex
            if enabled and not self.permissions.paused:
                self.cancelled = Event()
            elif not enabled:
                released = False
                try:
                    released = self.stop_tools()
                finally:
                    # Shutdown may not run the Qt retry timer again, even if another cleanup raised.
                    if not released:
                        self.controller.desktop.key_hold.stop()
                        self.buttons.stop()

    def finish(self, envelope: dict[str, object], response: dict[str, object]) -> None:
        try:
            response = self.access.after(envelope, response)
        except Exception as exc:
            response = {"ok": False, "error": str(exc)}
        envelope["response"] = response
        envelope["done"].set()

    def wait_for_task_reply(self, envelope, response):
        bus = self.tasks.bus
        mid, target = response['message_id'], response['recipient']
        native = 'code' not in self.tasks.tasks[target].spec
        timeout = envelope['request']['arguments'].get('timeout_ms', 1000)
        deadline = time.monotonic() + timeout / 1000
        timer = QTimer(self)
        timer.setSingleShot(True)
        timer.setTimerType(Qt.TimerType.PreciseTimer)

        def finish(status, reply, delivered):
            timer.stop()
            timer.deleteLater()
            if (self.stopped or self.permissions.paused or envelope['generation'] != self.generation
                    or envelope['cancelled'].is_set() or envelope['expired'].is_set()):
                self.finish(envelope, dict(ok=False, status='blocked', cancelled=True))
                return
            if reply is not None and time.monotonic() > deadline:
                status, reply = 'timeout', None
            if reply is not None:
                response['reply'] = reply
                if native and reply['type'] in ('applied', 'unsupported', 'blocked'):
                    status = reply['type']
            elif status == 'blocked':
                response['error'] = ('Link withdrawn after delivery; the operation may already have run'
                                     if delivered else 'Link withdrawn before delivery')
            response.update(status=status, delivered=delivered, ok=status in ('delivered', 'applied'))
            self.finish(envelope, response)

        bus.wait(mid, target, finish)
        timer.timeout.connect(lambda: bus.complete(mid, 'timeout'))
        timer.start(timeout)

    def finish_typing(self, response: dict[str, object]) -> None:
        self.type_timer.stop()
        envelope, self.typing = self.typing, None
        if envelope is not None:
            self.finish(envelope, {**response, "characters": self.characters})

    def start_motion(self, envelope: dict[str, object]) -> None:
        request = envelope["request"]
        dx, dy, duration = checked_deltas(request.get("dx"), request.get("dy"),
                                           request.get("duration", 0), "mouse counts")
        desktop = self.controller.desktop
        desktop.mouse_output.require_native_motion()
        self.motion_window = desktop.checked_motion_window()
        if duration:
            from Xlib.display import Display
            self.motion_display = Display()
        self.motion = envelope
        self.motion_steps.start(dx, dy, duration)

    def finish_motion(self, response: dict[str, object]) -> None:
        envelope, self.motion = self.motion, None
        if envelope is None:
            return
        self.motion_steps.stop()
        display, self.motion_display = self.motion_display, None
        if display is not None:
            try:
                display.close()
            except Exception as exc:
                if response.get("ok"):
                    response = {"ok": False, "error": str(exc)}
        self.finish(envelope, response)

    def motion_tick(self, dx: int, dy: int, done: bool) -> None:
        envelope = self.motion
        if envelope is None:
            return
        desktop = self.controller.desktop
        try:
            self.access.priority(envelope['grant'], envelope['submitted'], envelope['posted'])
            if self.motion_display is not None:
                if desktop.checked_motion_window(self.motion_display) != self.motion_window:
                    raise ValueError("Active window changed during relative mouse motion")
            self.buttons.drain()
            if self.motion is not envelope:
                return
            if (self.stopped or envelope["generation"] != self.generation
                    or envelope["cancelled"].is_set() or envelope["expired"].is_set()):
                self.finish_motion({"ok": False, "cancelled": True})
                return
            if dx or dy:
                desktop.mouse_output.move_relative(dx, dy)
        except Exception as exc:
            self.finish_motion({"ok": False, "error": str(exc)})
            return
        if done:
            request = envelope["request"]
            self.finish_motion({"ok": True, "dx": request["dx"], "dy": request["dy"],
                                "duration": request.get("duration", 0), "units": "mouse_counts"})

    @Slot()
    def type_tick(self) -> None:
        envelope = self.typing
        if envelope is None:
            return
        if envelope["cancelled"].is_set() or envelope["expired"].is_set():
            self.finish_typing({"ok": False, "cancelled": True})
            return
        text = envelope["request"]["text"]
        g = envelope['grant']
        try:
            self.access.priority(g, envelope['submitted'], envelope['posted'])
            if self.typing is not envelope:
                return
            now = self.permissions.clock()
            available = self.permissions.capacity(g, 'rate', now)
            if available is not None and available <= 0 and not self.permissions.consumed(g):
                ready = self.permissions.rate_ready(g, now)
                self.type_timer.start(max(1, math.ceil((ready - now) * 1000)))
                return
            chunk = text[self.characters:self.characters + max(1, min(8, available or 8))]
            self.permissions.check(g, len(chunk))
            result = self.controller.dispatch({"command": "type", "text": chunk})
            if result.get('ok'):
                self.access.sent(g, len(chunk))
        except Exception as exc:
            result = dict(ok=False, error=str(exc))
        if not result.get("ok"):
            self.finish_typing(result)
            return
        self.characters += len(chunk)
        if self.characters == len(text):
            self.finish_typing({"ok": True})
        else:
            self.type_timer.start(22)  # Yield to Stop between chunks, even at 360/s.

    @Slot(object)
    def execute(self, envelope: dict[str, object]) -> None:
        try:
            request = envelope["request"]
            command = request.get("command") if isinstance(request, dict) else None
            job = envelope.get("job")
            turn = request.get("mouse_turn") if isinstance(request, dict) else None
            posted = envelope.get("posted", time.monotonic_ns())
            if turn is not None and (type(turn) is not int or not 0 < turn <= posted):
                raise ValueError("Invalid mouse turn")
            self.buttons.drain()
            stale = (envelope['generation'] != self.generation or
                     request.get('generation', self.generation) != self.generation)
            event = request.get('event', {}) if command == 'conversation_event' else {}
            terminal_tool = event.get('type') == 'tool' and event.get('status') in ('completed', 'failed', 'cancelled')
            response = None
            if command == "agent_state":
                response = {"ok": True, "stopped": self.stopped or self.focus, "focus": self.focus,
                            "generation": self.generation, "session": self.session,
                            "reflex_mode": self.reflex_mode, "reflex_revision": self.reflex_revision,
                            "profile": self.profile.value, "permissions_paused": self.permissions.paused}
                if self.workspace:
                    response['workspace'] = self.workspace
                if self.python_mode:
                    response["python_sandbox"] = self.python_mode
            elif self.focus and not (command == 'conversation_window' and 'generation' not in request):
                response = dict(ok=False, cancelled=True)
            elif command == 'conversation_event' and request.get('session', self.session) != self.session:
                response = dict(ok=False, cancelled=True)
            elif self.workspace and stale and not (terminal_tool and request.get('session') == self.session):
                # Stop and Pause change generation, but a tool can still finish in its own conversation.
                response = dict(ok=False, cancelled=True)
            elif self.permissions.paused and (job is not None or command not in CONVERSATION_COMMANDS):
                response = dict(ok=False, error='Permissions paused: conversation only')
            elif command not in CONVERSATION_COMMANDS and request.get('turn_start', posted) < self.permission_cutoff:
                response = dict(ok=False, cancelled=True)
            elif command == 'permission_status' and job is None:
                response = dict(ok=True, **self.access.command(command, request.get('arguments', {})))
            elif terminal_tool:
                response = self.controller.dispatch(request)
            elif (self.stopped or stale
                  or envelope["expired"].is_set()
                  or job is not None and self.job_expired(job)
                  or (job is not None or command in INPUT_COMMANDS or command in JOB_TOOLS
                      or command in TASK_TOOLS or command in ("take_task_events", "take_permission_events", "read_input"))
                  and envelope["cancelled"].is_set()):
                response = {"ok": False, "cancelled": True}
            elif command == "stop_all_tools":
                if not self.stop_tools():
                    device = "Mouse" if self.buttons.retrying else "Keyboard"
                    raise RuntimeError(f"{device} release pending")
                response = {"ok": True}
            elif command == "resume_tools":
                with self.lock:
                    # A redundant Resume must not detach active requests from the next Stop.
                    if self.cancelled.is_set():
                        self.cancelled = Event()
                response = {"ok": True}
            elif not self.profile.allows_command(command):
                response = {"ok": False, "error": f"{command} is disabled in the {self.profile.value} profile"}
            elif command in WORKER_COMMANDS:
                if not self.workspace or job is not None or request.get('generation') != self.generation or self.cancelled.is_set():
                    raise ValueError('Workers require the current desktop workspace agent')
                response = dict(ok=True, **self.workers.command(command, request.get('arguments', {})))
            elif command in PERMISSION_TOOLS and job is None and command != 'read_input':
                response = dict(ok=True, **self.access.command(command, request.get('arguments', {})))
            if response is not None:
                self.finish(envelope, response)
                return
            self.access.before(envelope)
            if command == 'read_input':
                args = request.get('arguments')
                if not isinstance(args, dict) or set(args) != {'device'} or args['device'] not in ('keyboard', 'mouse'):
                    raise ValueError('Specify keyboard or mouse')
                response = dict(ok=True, **self.access.read(AGENT, args['device'], envelope['submitted']))
            elif command == 'screenshot_window' and job is None:
                from live_capture import XCapture
                window, pid = envelope['capture_target']
                with closing(XCapture()) as capture:
                    image = capture.window(window, pid)
                response = dict(ok=True, window=window, pid=pid,
                                **self.controller.desktop._encode_pixmap(image, None, 'window'))
            elif command in TASK_TOOLS or command in ("take_task_events", "take_permission_events"):
                if self.tasks is None or request.get("generation") != self.generation or job is not None:
                    raise ValueError("Task commands require the current agent generation")
                if command in ("take_task_events", "take_permission_events"):
                    self.permissions.expire()
                    only = command == 'take_permission_events'
                    response = {"ok": True, **self.tasks.events.take(time.monotonic(), permissions_only=only,
                                                                   active=only and request.get('active') is True,
                                                                   reconcile=self.access.reconcile)}
                    if not only and (messages := self.tasks.read_mail(AGENT, waking=True)):
                        response['messages'] = messages
                else:
                    response = {"ok": True, **self.tasks.execute(command, request.get("arguments"))}
                    if (command == 'task_send' and request['arguments'].get('wait_for_reply')
                            and response.get('queued') and not response.get('duplicate')):
                        self.wait_for_task_reply(envelope, response)
                        return
            elif command == "finish_mouse_turn":
                if turn is None:
                    raise ValueError("Missing mouse turn")
                self.mouse_cutoff = max(self.mouse_cutoff, turn)
                if self.motion is not None and self.motion["request"].get("mouse_turn") == turn:
                    self.finish_motion({"ok": False, "cancelled": True})
                if not self.buttons.stop(turn):
                    raise RuntimeError("Mouse release pending")
                response = {"ok": True}
            elif (command in POINTER_COMMANDS or self.input_job(command)) and (turn or posted) <= self.mouse_cutoff:
                response = {"ok": False, "cancelled": True, "error": "Mouse control interrupted for this turn"}
            elif command in POINTER_COMMANDS and self.buttons.retrying:
                response = {"ok": False, "error": "Mouse release pending"}
            elif command in JOB_TOOLS:
                self.start_job(envelope)
                return
            elif command in INPUT_COMMANDS and self.active_job is not None and job is None:
                response = {"ok": False, "error": "Desktop job has the input lane"}
            elif command == "mouse_up":
                button = request.get("button")
                released = self.buttons.up(button, turn)
                if released:
                    self.motion_cutoff = time.monotonic_ns()
                    self.finish_motion({"ok": False, "cancelled": True})
                response = {"ok": True, "button": button, "released": released,
                            "held_buttons": list(self.buttons.held)}
            elif command in INPUT_COMMANDS and self.motion is not None:
                response = {"ok": False, "error": "Relative mouse motion is already active"}
            elif command == "mouse_down":
                button = request.get("button")
                try:
                    self.buttons.down(button, turn, self.controller.desktop.assert_mouse_target_allowed,
                                      sandbox=job is not None)
                except Exception:
                    # A queued drag must not move a button already held by the user.
                    self.mouse_cutoff = time.monotonic_ns()
                    raise
                response = {"ok": True, "button": button, "held_buttons": list(self.buttons.held)}
            elif command == "move_mouse_relative":
                submitted = request.get("motion_submitted", posted)
                if type(submitted) is not int or not 0 < submitted <= posted:
                    raise ValueError("Invalid motion submission time")
                # Script RPCs are serial and share the parent script's posted time.
                if job is None and request.get("duration") and submitted <= self.motion_cutoff:
                    response = {"ok": False, "cancelled": True, "error": "Mouse released before motion started"}
                elif self.typing is not None:
                    raise ValueError("Typing is already active")
                else:
                    self.start_motion(envelope)
                    return
            elif command == "type" and isinstance(request.get("text"), str):
                if self.typing is not None:
                    response = {"ok": False, "error": "Typing is already active"}
                else:
                    self.typing = envelope
                    self.characters = 0
                    self.type_tick()
                    return
            else:
                if command == "move" and "click_button" in request:
                    check_clickable(request["click_button"])
                response = self.dispatch_job(job, request) if job is not None else self.controller.dispatch(request)
                if command == "speech_events":
                    # Let an active listen wait notice a toggle on its existing poll.
                    response["reflex_mode"] = self.reflex_mode
        except Exception as exc:
            response = {"ok": False, "error": str(exc)}
            if command == 'task_send':
                response['status'] = 'blocked'
        self.finish(envelope, response)


class VoiceUpdateBridge(QObject):
    update = Signal(int, object)

    def __init__(self, callback: object) -> None:
        super().__init__()
        self.callback = callback
        self.epoch = 0
        self.update.connect(self.dispatch, Qt.ConnectionType.QueuedConnection)

    def post(self, update):
        self.update.emit(self.epoch, update)

    @Slot(int, object)
    def dispatch(self, epoch, update):
        if epoch == self.epoch:
            self.callback(update)


def resolve_key(name: str) -> object:
    from pynput.keyboard import Key, KeyCode

    key = key_identity(name, Key.__members__)
    if key is None:
        raise ValueError(f"Unknown key: {name}")
    if isinstance(key, int):
        return KeyCode.from_vk(key)
    return Key.__members__.get(key, key)


class KeyHolds:
    """Keep one keyboard controller and independent deadlines for overlapping presses."""

    def __init__(self, check_window: Callable[[int | None], None]) -> None:
        self.check_window = check_window
        self.deadlines: dict[object, float] = {}
        self.target: KeyboardTarget | None = None
        self.keyboard = self.display = self.window = None
        self.reaction_expired: Callable[[], bool] | None = None
        self.timer = QTimer()
        self.timer.setSingleShot(True)
        self.timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.timer.timeout.connect(self.tick)

    def pin_focus(self, expired: Callable[[], bool]) -> None:
        """Keep the same permitted window across a reaction's zero-duration taps."""
        from Xlib.display import Display

        self.display = Display()
        self.reaction_expired = expired
        self.check_focus()

    def check_focus(self) -> None:
        if self.display is None:
            self.check_window(None)
            return
        active = active_x11_window_id(self.display)
        self.check_window(active)
        if self.window is not None and active != self.window:
            raise ValueError("Active window changed during keyboard input")
        if self.target is not None and not self.target.focused():
            raise ValueError("Keyboard focus changed during keyboard input")
        self.window = active

    def release(self, keys: Sequence[object] = ()) -> None:
        """Release named and expired keys in reverse press order, then arm the next check."""
        now = time.monotonic()
        failure = None
        for key in reversed(list(self.deadlines)):
            if self.deadlines[key] > now and key not in keys:
                continue
            try:
                if self.target is None:
                    self.keyboard.release(key)
                else:
                    self.target.release(self.keyboard, key, retry=self.deadlines[key] == 0)
            except Exception as exc:
                # Keep ownership, but still try every other key in the chord.
                self.deadlines[key] = 0
                failure = exc
            else:
                del self.deadlines[key]
        if self.deadlines:
            delay = min((max(1, min(50, round((end - now) * 1000)))
                         for end in self.deadlines.values() if end), default=RELEASE_RETRY_MS)
            # Frequent release requests must not postpone the pending focus check.
            if not self.timer.isActive() or self.timer.remainingTime() > delay:
                self.timer.start(delay)
        else:
            self.timer.stop()
            self.target = None
            if self.reaction_expired is None:
                display = self.display
                self.keyboard = self.display = self.window = None
                if display is not None:
                    display.close()
        if failure is not None:
            raise failure

    def stop(self) -> bool:
        self.reaction_expired = None
        try:
            self.release(list(self.deadlines))
        except Exception as exc:
            # A lost input device must not interrupt cleanup of other tools.
            print(f"Could not release keyboard: {exc}", file=sys.stderr)
        return not self.deadlines

    def tick(self) -> None:
        try:
            self.check_focus()
            self.release()
        except Exception:
            self.stop()

    def press(self, keys: Sequence[object], duration: float, *, sandbox: bool) -> None:
        from pynput.keyboard import Controller

        if self.deadlines:
            self.release()
        if sandbox and len(self.deadlines.keys() | set(keys)) > MAX_PYTHON_KEYS:
            raise ValueError(f"Python may hold at most {MAX_PYTHON_KEYS} keys simultaneously")
        try:
            if duration and self.display is None:
                from Xlib.display import Display
                self.display = Display()
            if self.keyboard is None:
                self.keyboard = Controller()
            self.check_focus()
            if duration and self.target is None:
                self.target = KeyboardTarget(self.display, self.window)
            if self.reaction_expired is not None and self.reaction_expired():
                raise InterruptedError("Screen reaction stopped")
            for key in keys:
                if key not in self.deadlines:
                    if self.target is not None:
                        self.target.remember(key)
                    self.deadlines[key] = 0  # A backend can fail after injecting the press.
                    self.keyboard.press(key)
            end = time.monotonic() + duration
            for key in keys:
                self.deadlines[key] = max(self.deadlines[key], end)
            self.release()
        except Exception:
            self.stop()
            raise


class TimedPress:
    def __init__(self) -> None:
        self.cleanup = ExitStack()
        self.timer = QTimer()
        self.timer.setSingleShot(True)
        self.timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.timer.timeout.connect(self.stop)

    def start(self, controller: object, inputs: Sequence[object], duration: float) -> None:
        self.stop()
        with ExitStack() as release:
            for item in inputs:
                release.callback(controller.release, item)
                controller.press(item)
            if duration:
                self.timer.start(round(duration * 1000))
                self.cleanup = release.pop_all()

    def stop(self) -> None:
        self.timer.stop()
        self.cleanup.close()


class TimedDeltas(QObject):
    def __init__(self, step: Callable[[int, int, bool], None]) -> None:
        super().__init__()
        self.step = step
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.started_at = 0.0
        self.duration = 0.0
        self.dx = self.dy = 0
        self.sent_x = self.sent_y = 0

    def start(self, dx: int, dy: int, duration: float) -> None:
        self.stop()
        self.dx, self.dy = dx, dy
        self.sent_x = self.sent_y = 0
        if duration <= 0:
            self.step(dx, dy, True)
            return
        self.started_at = time.monotonic()
        self.duration = duration
        self.timer.start(16)

    def stop(self) -> None:
        self.timer.stop()
        self.dx = self.dy = 0
        self.sent_x = self.sent_y = 0

    @Slot()
    def tick(self) -> None:
        if not self.timer.isActive():
            return
        fraction = min(1.0, max(0.0, (time.monotonic() - self.started_at) / self.duration))
        eased = fraction * fraction * (3.0 - 2.0 * fraction)
        target_x = round(self.dx * eased)
        target_y = round(self.dy * eased)
        next_x = target_x - self.sent_x
        next_y = target_y - self.sent_y
        self.sent_x, self.sent_y = target_x, target_y
        done = fraction >= 1.0
        if done:
            self.timer.stop()
        # Even a rounded zero step must check focus and deliver completion.
        self.step(next_x, next_y, done)


class DesktopSocketServer:
    def __init__(self, path: Path, bridge: DesktopControlBridge) -> None:
        self.path = path
        self.bridge = bridge
        self.stopping = Event()
        self.server: socket.socket | None = None
        self.thread: Thread | None = None
        self.clients = ThreadPoolExecutor(max_workers=8, thread_name_prefix="desktop-client")

    def start(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            if not stat.S_ISSOCK(self.path.stat().st_mode):
                raise RuntimeError(f"Control socket path is not a socket: {self.path}")
            probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                probe.connect(str(self.path))
            except OSError:
                self.path.unlink()
            else:
                raise RuntimeError(f"Another desktop-control server is using {self.path}")
            finally:
                probe.close()
        self.server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.server.bind(str(self.path))
        os.chmod(self.path, 0o600)
        self.server.listen(8)
        self.server.settimeout(0.5)
        self.thread = Thread(target=self.serve, name="desktop-control", daemon=True)
        self.thread.start()

    def serve(self) -> None:
        while not self.stopping.is_set() and self.server is not None:
            try:
                connection, _ = self.server.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            self.clients.submit(self.handle_connection, connection)

    def handle_connection(self, connection: socket.socket) -> None:
        try:
            connection.settimeout(30)
            with connection, connection.makefile("rwb") as stream:
                while not self.stopping.is_set():
                    line = stream.readline(MAX_CONTROL_LINE + 1)
                    if not line:
                        break
                    try:
                        if len(line) > MAX_CONTROL_LINE or not line.endswith(b"\n"):
                            raise ValueError("Request line is too long")
                        posted = time.monotonic_ns()
                        request = json.loads(line)
                        with self.bridge.lock:
                            generation, cancelled = self.bridge.generation, self.bridge.cancelled
                            if (not self.bridge.focus and isinstance(request, dict) and request.get("command") == "stop_all_tools"
                                    and request.get("generation", generation) == generation):
                                cancelled.set()
                        envelope = {"request": request, "posted": posted, "done": Event(), "expired": Event(),
                                    "cancelled": cancelled, "generation": generation}
                        self.bridge.request.emit(envelope)
                        if not envelope["done"].wait(CONTROL_REQUEST_TIMEOUT):
                            envelope["expired"].set()
                            raise TimeoutError("Desktop request timed out")
                        response = envelope["response"]
                    except Exception as exc:
                        response = {"ok": False, "error": str(exc)}
                    stream.write(json.dumps(response, separators=(",", ":")).encode() + b"\n")
                    stream.flush()
        except OSError:
            pass

    def stop(self) -> None:
        self.stopping.set()
        if self.server is not None:
            self.server.close()
            self.server = None
        if self.thread is not None:
            self.thread.join(timeout=1)
            self.thread = None
        self.clients.shutdown(wait=False, cancel_futures=True)
        try:
            self.path.unlink()
        except FileNotFoundError:
            pass


class EyeGazeCNN(nn.Module):
    """Architecture must match train_gaze_cnn.py and the checkpoint format."""

    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 48, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
        )
        self.head = nn.Sequential(
            nn.Linear(4 * 48 + GAZE_FEATURE_COUNT, 64),
            nn.ReLU(),
            nn.Linear(64, 2),
        )

    def forward(self, eye_images: torch.Tensor, gaze_features: torch.Tensor) -> torch.Tensor:
        batch_size = eye_images.shape[0]
        eyes = eye_images.reshape(batch_size * 4, 1, EYE_CROP_HEIGHT, EYE_CROP_WIDTH)
        embeddings = self.encoder(eyes).reshape(batch_size, 4 * 48)
        return self.head(torch.cat((embeddings, gaze_features), dim=1))


def load_checkpoint(path: Path) -> tuple[EyeGazeCNN, dict[str, object], torch.device]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        payload = torch.load(path, map_location="cpu")
    if not isinstance(payload, dict):
        raise ValueError("CNN checkpoint is not a metadata dictionary")
    if payload.get("format") != CHECKPOINT_FORMAT or payload.get("version") != CHECKPOINT_VERSION:
        raise ValueError("Unsupported CNN checkpoint format/version; run train_gaze_cnn.py")
    if payload.get("gaze_feature_count") != GAZE_FEATURE_COUNT:
        raise ValueError("Checkpoint expects an unsupported gaze-feature count")
    geometry = payload.get("desktop_geometry")
    if not isinstance(geometry, (list, tuple)) or len(geometry) != 4:
        raise ValueError("Checkpoint has invalid desktop geometry")
    if int(geometry[2]) <= 0 or int(geometry[3]) <= 0:
        raise ValueError("Checkpoint has invalid desktop dimensions")
    weights = payload.get("model_state_dict")
    if not isinstance(weights, dict):
        raise ValueError("Checkpoint does not contain CNN weights")
    model = EyeGazeCNN().to(device)
    model.load_state_dict(weights, strict=True)
    model.eval()
    return model, payload, device


def desktop_geometry(screens: Sequence[Sequence[int]]) -> tuple[int, int, int, int]:
    if not screens or any(len(screen) != 4 for screen in screens):
        raise ValueError("No valid displays found")
    left = min(int(screen[0]) for screen in screens)
    top = min(int(screen[1]) for screen in screens)
    right = max(int(screen[0]) + int(screen[2]) for screen in screens)
    bottom = max(int(screen[1]) + int(screen[3]) for screen in screens)
    return left, top, right - left, bottom - top


def extract_gaze_features(
    landmarks: Sequence[object], transformation: object, frame_size: tuple[int, int]
) -> np.ndarray | None:
    """Duplicate the training app's 11-value feature extractor exactly."""
    points = np.asarray(
        [(point.x, point.y) if hasattr(point, "x") else point[:2] for point in landmarks],
        dtype=np.float64,
    )
    matrix_data = transformation.data if hasattr(transformation, "data") else transformation
    matrix = np.asarray(matrix_data, dtype=np.float64)
    if matrix.size == 16:
        matrix = matrix.reshape(4, 4)
    if points.shape[0] < 478 or matrix.shape != (4, 4) or min(frame_size) <= 0:
        return None
    if not np.isfinite(points).all() or not np.isfinite(matrix).all():
        return None
    if abs(float(np.linalg.det(matrix[:3, :3]))) < 1e-8:
        return None

    features: list[float] = []
    frame_width, frame_height = frame_size
    for first, second, upper, lower, iris_start in (
        (33, 133, 159, 145, 468),
        (362, 263, 386, 374, 473),
    ):
        corner_a, corner_b = points[[first, second]] * (frame_width, frame_height)
        eye_width = float(np.linalg.norm(corner_b - corner_a))
        horizontal_width = float(abs(corner_b[0] - corner_a[0]))
        if eye_width < 1e-4 or horizontal_width < 1e-4:
            return None
        iris_center = points[iris_start:iris_start + 5].mean(axis=0) * (frame_width, frame_height)
        features.extend((
            float((iris_center[0] - corner_a[0]) / (corner_b[0] - corner_a[0])),
            float((iris_center[1] - (corner_a[1] + corner_b[1]) / 2) / eye_width),
        ))
        openness = float(abs(points[upper, 1] - points[lower, 1]) * frame_height / eye_width)
        if openness < 0.008:
            return None
        features.append(openness)

    low = points[:, :2].min(axis=0)
    high = points[:, :2].max(axis=0)
    features.extend((float(low[0] + high[0] - 1), float(low[1] + high[1] - 1)))

    rotation = matrix[:3, :3]
    singular = np.hypot(rotation[0, 0], rotation[1, 0]) < 1e-6
    if not singular:
        roll = np.arctan2(rotation[2, 1], rotation[2, 2])
        pitch = np.arctan2(-rotation[2, 0], np.hypot(rotation[0, 0], rotation[1, 0]))
        yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
    else:
        roll = np.arctan2(-rotation[1, 2], rotation[1, 1])
        pitch = np.arctan2(-rotation[2, 0], np.hypot(rotation[0, 0], rotation[1, 0]))
        yaw = 0.0
    features.extend(float(np.clip(angle / (np.pi / 4), -1, 1)) for angle in (yaw, pitch, roll))
    result = np.asarray(features, dtype=np.float32)
    if result.shape != (11,) or not np.isfinite(result).all():
        return None
    return result


def extract_eye_crops(frame: np.ndarray, landmarks: np.ndarray, cv2: object) -> np.ndarray | None:
    """Return grayscale eyes in the same order/format used for training."""
    if landmarks is None or frame.ndim != 3 or frame.shape[2] != 3:
        return None
    points = np.asarray(landmarks, dtype=np.float64)
    if points.ndim != 2 or points.shape[0] < 478 or not np.isfinite(points).all():
        return None
    height, width = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    crops = []
    for first, second in ((33, 133), (362, 263)):
        a, b = points[[first, second]] * (width, height)
        center = (a + b) / 2
        eye_width = float(np.linalg.norm(b - a))
        if eye_width < 2:
            return None
        crop_width = eye_width * 1.8
        crop_height = eye_width * 1.1
        x1 = max(0, int(center[0] - crop_width / 2))
        x2 = min(width, int(center[0] + crop_width / 2))
        y1 = max(0, int(center[1] - crop_height / 2))
        y2 = min(height, int(center[1] + crop_height / 2))
        if x2 - x1 < 2 or y2 - y1 < 2:
            return None
        crop = cv2.resize(
            gray[y1:y2, x1:x2], (EYE_CROP_WIDTH, EYE_CROP_HEIGHT),
            interpolation=cv2.INTER_AREA,
        )
        crops.append(crop.astype(np.float32) / 255.0)
    return np.stack(crops)


def discover_cameras() -> dict[str, str]:
    cameras: dict[str, str] = {}
    for path in sorted(glob.glob("/dev/v4l/by-id/*C920*video-index0")):
        name = Path(path).name
        serial = name.rsplit("_", 1)[-1].split("-video-index", 1)[0]
        cameras[serial] = path
    return cameras


def predict(
    model: EyeGazeCNN,
    device: torch.device,
    eye_images: np.ndarray,
    gaze_features: np.ndarray,
    geometry: Sequence[int],
) -> tuple[float, float]:
    eyes = np.asarray(eye_images, dtype=np.float32)
    features = np.asarray(gaze_features, dtype=np.float32)
    if eyes.shape != (2, 2, EYE_CROP_HEIGHT, EYE_CROP_WIDTH):
        raise ValueError("Expected four 32x24 eye crops from two cameras")
    if features.shape != (GAZE_FEATURE_COUNT,):
        raise ValueError("Expected 22 paired camera features")
    if not np.isfinite(eyes).all() or not np.isfinite(features).all():
        raise ValueError("CNN inputs contain non-finite values")
    with torch.no_grad():
        normalized = model(
            torch.as_tensor(eyes[None], device=device),
            torch.as_tensor(features[None], device=device),
        )[0].cpu().numpy()
    x, y, width, height = map(int, geometry)
    return float(x + normalized[0] * width), float(y + normalized[1] * height)


class CameraThread(QThread):
    sample_ready = Signal(str, object, object, float)
    failure = Signal(str, str)
    status = Signal(str)

    def __init__(self, serial: str, device: str, landmarker_path: Path) -> None:
        super().__init__()
        self.serial = serial
        self.device = device
        self.landmarker_path = landmarker_path
        self.running = True

    def run(self) -> None:
        capture = None
        landmarker = None
        try:
            if not self.running:
                return
            import cv2
            import mediapipe as mp

            if not self.running:
                return
            landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(
                mp.tasks.vision.FaceLandmarkerOptions(
                    base_options=mp.tasks.BaseOptions(model_asset_path=str(self.landmarker_path)),
                    running_mode=mp.tasks.vision.RunningMode.VIDEO,
                    num_faces=1,
                    output_facial_transformation_matrixes=True,
                )
            )
            if not self.running:
                return
            capture = cv2.VideoCapture(self.device, cv2.CAP_V4L2)
            if not self.running:
                return
            capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            capture.set(cv2.CAP_PROP_FPS, 60)
            if not capture.isOpened():
                raise RuntimeError(f"Could not open camera {self.device}")
            width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
            if width <= 0 or height <= 0:
                raise RuntimeError("Camera reported invalid frame dimensions")
            for _ in range(15):
                if not self.running:
                    return
                capture.grab()
            if not self.running:
                return
            self.status.emit(f"Camera {self.serial} ready ({width}x{height}).")
            frame_index = 0
            while self.running:
                okay, bgr = capture.read()
                if not self.running:
                    return
                timestamp = time.monotonic()
                if not okay:
                    time.sleep(0.01)
                    continue
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                result = landmarker.detect_for_video(mp_image, frame_index * 33)
                frame_index += 1
                if not result.face_landmarks or not result.facial_transformation_matrixes:
                    continue
                points = np.asarray([(point.x, point.y) for point in result.face_landmarks[0]])
                features = extract_gaze_features(
                    result.face_landmarks[0], result.facial_transformation_matrixes[0], (width, height),
                )
                eyes = extract_eye_crops(rgb, points, cv2)
                if self.running and features is not None and eyes is not None:
                    self.sample_ready.emit(self.serial, eyes, features, timestamp)
        except Exception as exc:
            if self.running:
                self.failure.emit(self.serial, str(exc))
        finally:
            self.running = False
            if capture is not None:
                capture.release()
            if landmarker is not None:
                landmarker.close()

    def stop(self) -> None:
        self.running = False


class GazeOverlay(QWidget):
    def __init__(self, screen: object, screen_bounds: tuple[int, int, int, int]) -> None:
        super().__init__(None)
        self.screen = screen
        self.screen_bounds = screen_bounds
        self.gaze_point: tuple[float, float] | None = None
        flags = (
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowDoesNotAcceptFocus
            | Qt.WindowType.WindowTransparentForInput
            | Qt.WindowType.BypassWindowManagerHint
        )
        self.setWindowFlags(flags)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.annotation_canvas = QImage(
            screen_bounds[2], screen_bounds[3], QImage.Format.Format_ARGB32_Premultiplied,
        )
        self.annotation_canvas.fill(Qt.GlobalColor.transparent)
        self.temporary_canvas: QImage | None = None
        self.task_layers = {}
        self.painted_overlays = QRegion()
        self.canvas_z = CANVAS_Z.copy()
        self._protected_window: QWidget | None = None
        self.has_annotations = False
        self.flash_rect: tuple[int, int, int, int] | None = None
        self.flash_until = 0.0
        self.flash_timer = QTimer(self)
        self.flash_timer.setSingleShot(True)
        self.flash_timer.timeout.connect(self.clear_flash)
        self.winId()
        self.windowHandle().setScreen(screen)
        self.setGeometry(*screen_bounds)

    @property
    def protected_window(self) -> QWidget | None:
        return self._protected_window

    @protected_window.setter
    def protected_window(self, window: QWidget | None) -> None:
        if self._protected_window is not None:
            self._protected_window.removeEventFilter(self)
        self._protected_window = window
        if window is not None:
            window.installEventFilter(self)
        self.update()

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if watched is self.protected_window and event.type() in (
                QEvent.Type.Move, QEvent.Type.Resize, QEvent.Type.Show, QEvent.Type.Hide):
            self.update()
        return super().eventFilter(watched, event)

    def set_gaze(self, point: tuple[float, float] | None) -> None:
        self.gaze_point = point
        self.update()

    def flash_region(self, rect: tuple[int, int, int, int]) -> None:
        self.flash_rect = overlay_local_rect(rect, self.screen_bounds)
        self.flash_until = time.monotonic() + 0.2
        self.flash_timer.start(200)
        self.update()

    def clear_flash(self) -> None:
        self.flash_rect = None
        self.update()

    def task_rects(self):
        for layer in self.task_layers.values():
            for image, point, clip in layer.parts:
                yield QRect(point, image.size()).intersected(clip)

    def overlays_cover(self, rect: QRect) -> bool:
        # update() schedules painting. Moved or cleared pixels may still be on screen.
        return self.painted_overlays.intersects(rect) or any(rect.intersects(r) for r in self.task_rects())

    def paintEvent(self, event: object) -> None:
        painter = QPainter(self)
        if (self.has_annotations or self.temporary_canvas is not None
                or self.gaze_point is not None or self.flash_rect is not None):
            self.painted_overlays = self.painted_overlays.united(event.region())
        elif not self.painted_overlays.isEmpty():
            self.painted_overlays = self.painted_overlays.subtracted(event.region())
        if self.has_annotations or self.temporary_canvas is not None or self.task_layers:
            painter.save()
            window = self.protected_window
            if window is not None and window.isVisible():
                protected = window.frameGeometry().translated(-self.screen_bounds[0], -self.screen_bounds[1])
                painter.setClipRegion(QRegion(self.rect()).subtracted(QRegion(protected)))
            paint_layers(painter, self.annotation_canvas if self.has_annotations else None,
                         self.temporary_canvas, self.task_layers, self.canvas_z)
            for rect in self.task_rects():
                self.painted_overlays = self.painted_overlays.united(rect)
            painter.restore()
        if self.gaze_point is not None:
            sx, sy, sw, sh = self.screen_bounds
            gx, gy = self.gaze_point
            if sx <= gx < sx + sw and sy <= gy < sy + sh:
                center_x, center_y = round(gx - sx), round(gy - sy)
                left = min(max(center_x - SCREENSHOT_WIDTH // 2, 0), sw - SCREENSHOT_WIDTH)
                top = min(max(center_y - SCREENSHOT_HEIGHT // 2, 0), sh - SCREENSHOT_HEIGHT)
                painter.setPen(QPen(QColor(96, 220, 255, 20), 2))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawRect(left, top, SCREENSHOT_WIDTH, SCREENSHOT_HEIGHT)
                painter.setPen(QPen(QColor(96, 220, 255, 20), 1))
                painter.drawRect(left, top, SCREENSHOT_WIDTH, SCREENSHOT_HEIGHT)
        if self.flash_rect is not None and time.monotonic() < self.flash_until:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(255, 0, 0, 70))
            painter.drawRect(*self.flash_rect)
        painter.end()


class HotkeyBridge(QWidget):
    quit_requested = Signal()

    def __init__(self) -> None:
        super().__init__()
        self.listener = None

    def start(self) -> None:
        try:
            from pynput import keyboard
        except ImportError as exc:
            raise RuntimeError(
                "Global Space/Enter screenshot keys need pynput (pip install pynput). "
                "They generally require an X11 session; Wayland may block global hooks."
            ) from exc

        emergency_groups = (
            {keyboard.Key.ctrl_l, keyboard.Key.ctrl_r, keyboard.Key.ctrl},
            {keyboard.Key.alt_l, keyboard.Key.alt_r, keyboard.Key.alt},
            {keyboard.Key.shift, keyboard.Key.shift_r},
            {keyboard.Key.esc},
        )
        pressed: set[object] = set()
        emergency_fired = False

        def on_press(key: object) -> None:
            nonlocal emergency_fired
            pressed.add(key)
            if not emergency_fired and all(group & pressed for group in emergency_groups):
                emergency_fired = True
                self.quit_requested.emit()

        def on_release(key: object) -> None:
            nonlocal emergency_fired
            pressed.discard(key)
            if not all(group & pressed for group in emergency_groups):
                emergency_fired = False

        self.listener = keyboard.Listener(on_press=on_press, on_release=on_release)
        self.listener.start()

    def stop(self) -> None:
        if self.listener is not None:
            self.listener.stop()
            self.listener = None


class OverlayApplication:
    worker_windows_shown = False

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.gaze_enabled = not args.no_gaze
        self.application = QApplication.instance() or QApplication([])
        self.camera_ids: list[str] = []
        if self.gaze_enabled:
            self.model, self.checkpoint, self.device = load_checkpoint(args.checkpoint)
            self.camera_ids = [str(item) for item in self.checkpoint.get("camera_ids", [])]
            if len(self.camera_ids) != 2:
                raise ValueError("Checkpoint does not identify exactly two cameras")
            self.expected_screens = sorted(tuple(map(int, row)) for row in self.checkpoint["screen_geometries"])
        qt_screens = self.application.screens()
        self.monitor_layout = monitor_layout(qt_screens)
        self.screen_geometries = [rect for _, _, _, rect, _ in self.monitor_layout]
        print(
            "Detected Qt screens: " + "; ".join(
                f"{screen.name()}: {geometry}"
                for screen, geometry in zip(qt_screens, self.screen_geometries)
            ),
            flush=True,
        )
        self.geometry = desktop_geometry(self.screen_geometries)
        if self.gaze_enabled:
            if sorted(self.screen_geometries) != self.expected_screens:
                raise RuntimeError(
                    "Current monitor geometry differs from the CNN training geometry. "
                    f"Checkpoint: {self.expected_screens}; current: {sorted(self.screen_geometries)}"
                )
            saved_desktop = tuple(map(int, self.checkpoint["desktop_geometry"]))
            if self.geometry != saved_desktop:
                raise RuntimeError("Current desktop bounds do not match the CNN checkpoint")
        qt_screens = self.application.screens()
        self.overlay = GazeOverlay(qt_screens[0], self.geometry)
        from conversation_window import ConversationHistory, create_conversation_window
        from PySide6.QtCore import QSettings
        self.conversation_history = ConversationHistory()
        self.microphone_muted = True
        self.microphone_available = False
        self.microphone_status = "Voice starting"
        self.microphone_request_generation = 0
        self.microphone_pending = False
        self._microphone_requested_muted = True
        self.pending_typed_messages: list[str] = []
        self.pending_typed_ids: list[str] = []
        self.conversation_metadata_state: dict[str, object] = {}
        self.conversation_settings = QSettings("BattleGazer", "Conversation")
        profile = ToolProfile(getattr(args, "profile", ToolProfile.DESKTOP))
        self.conversation_window = create_conversation_window(
            self.conversation_history, self.conversation_settings,
            self.current_microphone_state, self.set_audio_muted,
            self.submit_typed_message, lambda: dict(self.conversation_metadata_state),
            self.set_agent_enabled, screenshots_enabled=profile.allows_command("screenshot_monitor"),
        )
        self.overlay.protected_window = self.conversation_window
        self.protected_windows = []
        self.conversation_window.show()
        self.camera_threads: list[CameraThread] = []
        self.voice_updates = VoiceUpdateBridge(self._apply_voice_update)
        self._voice_snapshot: dict[str, object] = {"gaze": None, "mouse": None}
        self.voice = None
        self.microphone = None
        try:
            from microphone import MicrophoneCapture
            from voice_input import VoiceInput

            self.voice = VoiceInput(
                debug=args.voice_debug,
                endpointing_mode=args.voice_endpointing,
                on_transcription=self.voice_updates.post,
                on_state=self.voice_updates.post,
                muted=True,
                snapshot=self._voice_desktop_snapshot,
            )
            self.microphone = MicrophoneCapture(os.environ.get("BATTLEGAZER_AUDIO_DEVICE"))
            self.microphone.audioData.connect(self.voice.enqueue_audio, Qt.ConnectionType.DirectConnection)
            self.microphone.errorOccurred.connect(self._microphone_error)
            self.microphone.stateChanged.connect(self._microphone_state_changed)
            self.voice.start()
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            if self.microphone is not None:
                self.microphone.stop()
            if self.voice is not None:
                self.voice.set_microphone_available(False)
                self.voice.stop()
            self.microphone_available = False
            self.microphone_status = "Voice unavailable"
            self.conversation_window.set_microphone_state(self.current_microphone_state())
            print(f"Voice input unavailable: {exc}", file=sys.stderr, flush=True)
        self.desktop_controller = DesktopController(self)
        self.control_bridge = DesktopControlBridge(self.desktop_controller, profile, getattr(args, "python_sandbox", None))
        self.conversation_window.reflex_button.toggled.connect(self.control_bridge.set_reflex_mode)
        self.control_server = DesktopSocketServer(args.socket, self.control_bridge)
        self.control_server.start()
        self.latest: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
        self.last_pair: tuple[float, float] | None = None
        self.mouse_output = MouseOutput(self._emit_wheel_notches)
        self.timed_scroller = TimedDeltas(self._emit_scroll)
        self.key_hold = KeyHolds(self.assert_focused_window_allowed)
        self.mouse_hold = TimedPress()
        self.gaze_filter = OneEuroGazeFilter()
        self.filtered_point: tuple[float, float] | None = None
        self.last_prediction_log = 0.0
        self.landmarker = args.landmarker
        self.active_devices = {}
        self.control_bridge.access.updated = self.permissions_changed
        self.control_bridge.expiry_timer.start(25)
        self.bridge = HotkeyBridge()
        self.bridge.quit_requested.connect(self.application.quit)
        self.bridge.start()

        self.timer = QTimer()
        self.timer.timeout.connect(self.update_prediction)
        self.snapshot_timer = QTimer()
        self.snapshot_timer.timeout.connect(self._refresh_voice_snapshot)
        self.snapshot_timer.start(30)
        self.tasks = LayerTasks(self, paint_annotation)
        self.workspaces = WorkspaceStore(self.conversation_settings, self)
        self.application.screenAdded.connect(self.check_live_layout)
        self.application.screenRemoved.connect(self.check_live_layout)
        self.application.primaryScreenChanged.connect(self.check_live_layout)
        for screen in qt_screens:
            screen.geometryChanged.connect(self.check_live_layout)
        self.control_bridge.load_permissions(self.conversation_settings)
        if profile is not ToolProfile.CHAT:
            layout = [[name, serial, *rect] for _, name, serial, rect, _ in self.monitor_layout]
            self.tasks.open_store(self.conversation_settings, layout)
            self.conversation_window.install_tasks(self.tasks)
        self.conversation_window.install_permissions(self.control_bridge)
        self.conversation_window.install_workspaces(self.workspaces)
        self.task_timer = QTimer()
        self.task_timer.timeout.connect(self._task_frame)
        self.task_timer.start(34)
        self.overlay.show()
        self.overlay.raise_()
        self.application.aboutToQuit.connect(self.shutdown)
        session = os.environ.get("XDG_SESSION_TYPE", "unknown")
        print(f"Desktop control socket: {self.control_server.path}", flush=True)
        print(f"Tool profile: {profile.value}", flush=True)
        if self.gaze_enabled:
            print(
                f"Using checkpoint desktop geometry {self.geometry}; camera order {self.camera_ids}.",
                flush=True,
            )
        else:
            print(
                f"Using current desktop geometry {self.geometry}; gaze tracking disabled "
                "(no gaze models loaded or cameras opened).",
                flush=True,
            )
        marker_status = "gaze requires permission" if self.gaze_enabled else "gaze marker disabled"
        control_status = (
            f"Desktop permissions: {self.control_bridge.permissions.mode}."
            if profile is ToolProfile.DESKTOP else "Screen capture and desktop input commands are disabled."
        )
        print(f"Gaze overlay running on {session}; {marker_status}. {control_status}", flush=True)
        if session.lower() == "wayland":
            print(
                "Warning: Wayland compositors may block global hotkeys, screenshots, "
                "or always-on-top click-through surfaces.",
                file=sys.stderr,
                flush=True,
            )

    def check_live_layout(self):
        self.tasks.check_live_layout()

    def switch_workspace(self, name, *, new_brief=None):
        if getattr(self, 'capturing_clean', False):
            raise RuntimeError('Screen capture in progress. Try switching again in a moment.')
        bridge = self.control_bridge
        was_stopped = bridge.stopped
        try:
            self.tasks = self.workspaces.activate(name, new_brief=new_brief)
        except Exception:
            if bridge.stopped and not was_stopped:
                self._sync_agent_state()
            raise
        self.clear_overlays()
        self.clear_overlays(temporary=True)
        self.overlay.clear_flash()
        self.voice_updates.epoch += 1
        self.set_microphone_muted(True)
        if self.voice is not None:
            self.voice.set_main_delivery(True)
        self.clear_pending_input()
        self.conversation_metadata_state.clear()
        self.conversation_window.reset_workspace(name, self.tasks, not bridge.stopped)

    def set_gaze_active(self, enabled):
        if not enabled:
            self.timer.stop()
            for thread in self.camera_threads:
                thread.stop()
            self.latest.clear()
            self.last_pair = self.filtered_point = None
            self.gaze_filter.reset()
            self.overlay.set_gaze(None)
        # Keep QThreads alive while native initialization or reads finish, without blocking revocation.
        self.camera_threads = [thread for thread in self.camera_threads if not thread.wait(0)]
        if not enabled:
            return
        if self.camera_threads:
            raise RuntimeError('Cameras are still stopping; try again shortly')
        cameras = discover_cameras()
        if not set(self.camera_ids) <= cameras.keys():
            raise RuntimeError('C920 camera IDs do not match checkpoint')
        for serial in self.camera_ids:
            thread = CameraThread(serial, cameras[serial], self.landmarker)
            thread.sample_ready.connect(self.on_camera_sample)
            thread.failure.connect(self.on_camera_failure)
            thread.status.connect(self.on_status)
            self.camera_threads.append(thread)
            thread.start()
        self.timer.start(30)

    def permissions_changed(self, owner, kind, event):
        if owner != AGENT:
            return
        if event in ('Permissions paused', 'Permissions resumed'):
            # Both transitions invalidate the old turn before it can report Ready.
            self.conversation_window.reset_agent_activity()
        p = self.control_bridge.permissions
        for device in ('microphone', 'gaze'):
            grant = p.get(AGENT, device)
            if self.active_devices.get(device) is grant:
                continue
            # A nested input-loss notification must not start a still-unconfirmed device.
            if grant and kind is not None and kind != device:
                continue
            self.active_devices[device] = grant
            try:
                if device == 'gaze':
                    self.set_gaze_active(bool(grant))
                else:
                    if not grant and getattr(self.control_bridge, 'workspace', None):
                        self.control_bridge.workers.resume_mic = False
                    self.set_microphone_muted(not grant)
                    if not grant and self.voice:
                        self.voice._clear_transcription_drafts()
                        with self.voice._lock:
                            self.voice._events.clear()
            except Exception as exc:
                p.revoke(AGENT, device, 'Device unavailable')
                print(f'{device} unavailable: {exc}', file=sys.stderr)
        self._refresh_voice_snapshot()

    def current_microphone_state(self) -> dict[str, object]:
        state = {
            "muted": self.microphone_muted,
            "available": self.microphone_available,
            "status": self.microphone_status,
            "requested_muted": self.microphone_requested_muted,
            "acknowledged_muted": self.microphone_muted,
            "request_generation": self.microphone_request_generation,
            "pending": self.microphone_pending,
        }
        if hasattr(self, 'workspaces') and self.control_bridge.workspace:
            workers = self.control_bridge.workers
            system = workers.system
            state['audio_muted'] = self.microphone_requested_muted and (system.voice is None or system.muted)
            if workers.audio_paused:
                sources = ['microphone'] if workers.resume_mic else []
                if system.muted:
                    sources.append('system audio')
                state['audio_action'] = 'Resume ' + ' and '.join(sources)
            elif not state['audio_muted']:
                state['audio_action'] = 'Mute all audio'
        return state

    def clear_speech_drafts(self):
        # Clear only drafts actually shown in chat, not private ASR IDs or accepted finals.
        for identifier in self.conversation_history.speech_drafts():
            self.conversation_event(dict(event=dict(type='speech', id=identifier, status='clear', text='')))

    def _apply_voice_update(self, update: object) -> None:
        if not isinstance(update, dict):
            return
        if "available" in update:
            generation = update.get("request_generation", self.microphone_request_generation)
            if isinstance(generation, bool) or not isinstance(generation, int):
                return
            self.microphone_available = (
                update.get("available") is True and not self.microphone_requested_muted
            )
            if generation >= self.microphone_request_generation:
                acknowledged = update.get("acknowledged_muted", update.get("muted"))
                if isinstance(acknowledged, bool):
                    self.microphone_muted = acknowledged
                if generation == self.microphone_request_generation:
                    self.microphone_pending = self.microphone_muted != self.microphone_requested_muted
                    if not self.microphone_pending:
                        self._microphone_requested_muted = self.microphone_muted
            status = update.get("status")
            if isinstance(status, str) and status:
                self.microphone_status = "Muted" if self.microphone_muted else status
            self.conversation_window.set_microphone_state(self.current_microphone_state())
            return
        bridge = self.control_bridge
        if bridge.workspace:
            cutoff = max(bridge.workers.mic_since_ns, bridge.permissions.privacy.public_since_ns)
            if self.microphone_requested_muted or update.get('_utterance_ns', 0) <= cutoff:
                return
        if bridge.permissions.get(AGENT, 'microphone'):
            bridge.workers.receive('mic', update)
            if not self.control_bridge.focus and not update.get('worker_only'):
                self.conversation_event({"event": update})

    def _microphone_state_changed(self, state: str) -> None:
        if state not in ("ActiveState", "IdleState"):
            return
        if self.microphone_requested_muted or self.microphone_muted:
            return
        if self.microphone is not None and self.microphone.audio_source is not None:
            if self.microphone.audio_source.error().name != "NoError":
                return
            self.microphone_available = True
            if self.voice is not None:
                self.voice.set_microphone_available(True)
            if self.microphone_status == "Voice unavailable":
                self.microphone_status = "Connecting to voice service"
            self.conversation_window.set_microphone_state(self.current_microphone_state())

    def _microphone_error(self, error: str) -> None:
        if hasattr(self, 'workspaces'):
            self.control_bridge.workers.clear_drafts('mic')
        self.microphone_available = False
        self.microphone_status = "Voice error"
        if self.voice is not None:
            self.voice.set_microphone_available(False)
            self.voice.microphone_error(error)
        self.conversation_window.set_microphone_state(self.current_microphone_state())
        print(f"Microphone capture error: {error}", file=sys.stderr, flush=True)

    def _task_frame(self):
        if self.control_bridge.cancelled.is_set() or getattr(self, "capturing_clean", False):
            return
        self.control_bridge.workers.tick()
        if self.tasks.tasks or self.tasks.inflight:
            follows = any(t.visible and not t.waiting and t.status == "running"
                          and (t.kind == "pointer_trail" or t.spec.get("anchor") == "pointer")
                          for t in self.tasks.tasks.values())
            self.tasks.frame(QCursor.pos() if follows else None)

    def _voice_desktop_snapshot(self) -> dict[str, object]:
        return dict(self._voice_snapshot)

    def _refresh_voice_snapshot(self) -> None:
        self._voice_snapshot = self.control_bridge.access.voice_snapshot()

    @property
    def microphone_requested_muted(self) -> bool:
        return getattr(self, "_microphone_requested_muted", self.microphone_muted)

    def set_audio_muted(self, muted: bool, generation: int) -> dict[str, object]:
        """The native toggle resumes only sources that were live at global mute."""
        if type(muted) is not bool or type(generation) is not int or generation <= self.microphone_request_generation:
            return self.current_microphone_state()
        bridge = self.control_bridge
        if bridge.workspace:
            workers = bridge.workers
            if muted:
                workers.resume_mic |= not self.microphone_requested_muted
                workers.system.set_muted(True)
            elif workers.audio_paused:
                if not workers.can_resume_audio:
                    return self.current_microphone_state()
                mic, workers.resume_mic = workers.resume_mic, False
                if not bridge.permissions.paused:
                    workers.system.set_muted(False)
                if not mic or not bridge.permissions.get(AGENT, 'microphone'):
                    self.microphone_request_generation = generation
                    return self.current_microphone_state()
        return self.set_microphone_muted(muted, generation)

    def set_microphone_muted(self, muted: bool, generation: int | None = None) -> dict[str, object]:
        if not isinstance(muted, bool):
            raise ValueError("muted must be a boolean")
        native_request = generation is not None
        if generation is None:
            generation = self.microphone_request_generation + 1
        if isinstance(generation, bool) or not isinstance(generation, int) or generation < 0:
            raise ValueError("microphone generation must be a non-negative integer")
        if generation < self.microphone_request_generation:
            return self.current_microphone_state()
        if not muted:
            if hasattr(self, 'workspaces') and self.control_bridge.workers.audio_paused:
                return self.current_microphone_state()
            p = self.control_bridge.permissions
            if self.control_bridge.stopped:
                return self.current_microphone_state()
            if not p.get(AGENT, 'microphone'):
                if native_request and generation > self.microphone_request_generation:
                    # The permission callback starts capture or revokes on device failure.
                    p.enable_microphone()
                return self.current_microphone_state()
            microphone = getattr(self, "microphone", None)
            if microphone is None:
                raise RuntimeError("Microphone capture is unavailable")
            if microphone.audio_source is None:
                microphone.start()
            self.microphone_available = True
            if getattr(self, "voice", None) is not None:
                self.voice.set_microphone_available(True)
        else:
            microphone = getattr(self, "microphone", None)
            if microphone is not None:
                microphone.stop()
            self.microphone_available = False
            if getattr(self, "voice", None) is not None:
                self.voice.set_microphone_available(False)
        self.microphone_request_generation = generation
        workspace = hasattr(self, 'workspaces') and self.control_bridge.workspace
        if workspace:
            workers = self.control_bridge.workers
            if muted or self.microphone_requested_muted:
                workers.mic_since_ns = time.monotonic_ns()
            if muted:
                workers.cut_audio('mic')
        self._microphone_requested_muted = muted
        voice = getattr(self, "voice", None)
        if voice is not None:
            if muted and workspace:
                voice.set_muted(True, generation, discard=True)
                self.clear_speech_drafts()
            else:
                voice.set_muted(muted, generation)
        self.microphone_pending = self.microphone_muted != muted
        if not self.microphone_pending:
            self.microphone_status = "Muted" if muted else (
                "Listening" if self.microphone_available else "Voice unavailable"
            )
        self.conversation_window.set_microphone_state(self.current_microphone_state())
        return self.current_microphone_state()

    def mute_microphone(self) -> dict[str, object]:
        return self.set_audio_muted(True, self.microphone_request_generation + 1)

    def set_agent_enabled(self, enabled: bool) -> None:
        try:
            self.control_bridge.set_enabled(enabled)
        finally:
            self._sync_agent_state()

    def _sync_agent_state(self) -> None:
        enabled = not self.control_bridge.stopped
        if not enabled:
            permissions = self.control_bridge.permissions
            for g in list(permissions.grants.values()):
                if g.enabled and (g.terms.continuous or g.terms.kind in ('microphone', 'gaze')):
                    try:
                        permissions.manage(g, enabled=False)
                    except StaleGrantError:
                        # manage() can expire this grant while Stop is walking the snapshot.
                        continue
            self.set_microphone_muted(True)
        self.clear_pending_input()
        self.conversation_window.set_agent_enabled(enabled)

    def clear_pending_input(self):
        self.take_typed_messages()
        if self.voice is not None:
            self.voice._clear_transcription_drafts()
            with self.voice._lock:
                self.voice._events.clear()

    def submit_typed_message(self, text: str) -> None:
        if self.control_bridge.stopped or self.control_bridge.focus:
            return
        text = text.strip()
        if text:
            identifier = f"typed-{time.time_ns()}"
            self.pending_typed_ids.append(identifier)
            self.conversation_event({"event": {
                "type": "message", "id": identifier, "role": "user",
                "text": text, "status": "sent",
            }})
            self.pending_typed_messages.append(text)

    def take_typed_messages(self) -> list[dict[str, str]]:
        messages, self.pending_typed_messages = self.pending_typed_messages, []
        identifiers, self.pending_typed_ids = self.pending_typed_ids, []
        return [{"id": identifier, "text": message}
                for identifier, message in zip(identifiers, messages)]

    def conversation_event(self, request: dict[str, object]) -> dict[str, object]:
        item = self.conversation_history.apply(request.get("event", {}))
        self.conversation_window.publish(item)
        return {"id": item["id"]}

    def conversation_metadata(self, request: dict[str, object]) -> dict[str, object]:
        provider = request.get("provider")
        model = request.get("model")
        context_tokens = request.get("context_tokens")
        if not isinstance(provider, str) or not provider.strip():
            raise ValueError("provider must be a non-empty string")
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be a non-empty string")
        if isinstance(context_tokens, bool) or not isinstance(context_tokens, int) or context_tokens < 0:
            raise ValueError("context_tokens must be a non-negative integer")
        metadata = {"provider": provider.strip(), "model": model.strip(),
                    "context_tokens": context_tokens}
        self.conversation_metadata_state = metadata
        self.conversation_window.set_conversation_metadata(metadata)
        return {"metadata": metadata}

    def microphone_state(self) -> dict[str, object]:
        return self.current_microphone_state()

    def show_conversation_window(self) -> dict[str, object]:
        if not self.conversation_window.isVisible():
            self.conversation_window.show()
        self.conversation_window.raise_()
        return {"visible": True}

    def set_conversation_geometry(self, x: object, y: object,
                                  width: object, height: object) -> dict[str, object]:
        values = (x, y, width, height)
        if any(isinstance(value, bool) or not isinstance(value, int) for value in values):
            raise ValueError("window geometry must use integer coordinates and dimensions")
        x, y, width, height = values
        if width < 480 or height < 400 or width > 10000 or height > 10000:
            raise ValueError("window width and height must be within 480..10000 and 400..10000")
        from PySide6.QtCore import QRect
        rect = QRect(x, y, width, height)
        displays = [screen.availableGeometry() for screen in self.application.screens()]
        if not any(display.contains(rect) for display in displays):
            raise ValueError("conversation window must remain within a usable display")
        self.conversation_window.setGeometry(rect)
        return {"geometry": [x, y, width, height]}

    def desktop_state(self) -> dict[str, object]:
        gaze = None if self.filtered_point is None else global_to_monitor_local(
            self.screen_geometries, *self.filtered_point
        )
        position = QCursor.pos()
        mouse = global_to_monitor_local(self.screen_geometries, position.x(), position.y())
        return {
            "gaze": gaze,
            "mouse": mouse,
            "held_buttons": list(self.control_bridge.buttons.held),
            "monitors": [
                {"id": index, "origin_x": int(x), "origin_y": int(y),
                 "width": int(width), "height": int(height)}
                for index, (x, y, width, height) in enumerate(self.screen_geometries)
            ],
        }

    @staticmethod
    def _number(value: object, name: str) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
            raise ValueError(f"{name} must be a finite number")
        return float(value)

    def _hold_duration(self, duration: object) -> float:
        duration = self._number(duration, "duration")
        if not 0 <= duration <= 1:
            raise ValueError("duration must be between 0 and 1 second")
        return duration

    def move_pointer(self, monitor: object, x: object, y: object) -> dict[str, object]:
        global_x, global_y = monitor_local_to_global(self.screen_geometries, monitor, x, y)
        self.assert_mouse_target_allowed(global_x, global_y)
        from pynput.mouse import Controller
        Controller().position = (global_x, global_y)
        local_position = global_to_monitor_local(self.screen_geometries, global_x, global_y)
        return {"monitor": monitor, "mouse": local_position}

    def move_pointer_delta(self, dx: object, dy: object) -> dict[str, object]:
        current = QCursor.pos()
        target_x = round(current.x() + self._number(dx, "dx"))
        target_y = round(current.y() + self._number(dy, "dy"))
        self.assert_mouse_target_allowed(target_x, target_y)
        target = global_to_monitor_local(self.screen_geometries, target_x, target_y)
        if target is None:
            raise ValueError("Pointer target is outside all monitors")
        return self.move_pointer(target["monitor"], target["x"], target["y"])

    def click(self, button: object, count: object = 1, duration: object = 0) -> dict[str, object]:
        from pynput.mouse import Button, Controller
        button_number(button)
        if isinstance(count, bool) or not isinstance(count, int) or count not in (1, 2, 3):
            raise ValueError("count must be an integer from 1 to 3")
        duration = self._hold_duration(duration)
        if duration and count != 1:
            raise ValueError("duration requires count=1")
        mouse = Controller()
        position = mouse.position
        self.assert_mouse_target_allowed(*position)
        self.mouse_hold.stop()
        check_clickable(button)
        if duration:
            self.mouse_hold.start(mouse, [getattr(Button, button)], duration)
        else:
            mouse.click(getattr(Button, button), count)
        mouse_local = global_to_monitor_local(self.screen_geometries, *position)
        return {"button": button, "count": count, "duration": duration,
                "monitor": None if mouse_local is None else mouse_local["monitor"],
                "mouse": mouse_local}

    def _emit_wheel_notches(self, dx: int, dy: int) -> None:
        position = QCursor.pos()
        try:
            self.assert_mouse_target_allowed(position.x(), position.y())
        except ValueError:
            scroller = getattr(self, "timed_scroller", None)
            if scroller is not None:
                scroller.stop()
            return
        from pynput.mouse import Controller
        Controller().scroll(dx, dy)

    def _emit_scroll(self, dx: int, dy: int, done: bool) -> None:
        if not (dx or dy):
            return
        position = QCursor.pos()
        try:
            bridge = getattr(self, 'control_bridge', None)
            if bridge and bridge.access.scroll:
                bridge.access.priority(*bridge.access.scroll)
            self.assert_mouse_target_allowed(position.x(), position.y())
        except Exception:
            self.timed_scroller.stop()
            return
        self.mouse_output.scroll(dx, dy)

    def scroll(self, dx: object, dy: object, duration: object = 0.35) -> dict[str, object]:
        dx, dy, duration = checked_deltas(dx, dy, duration, "nominal pixels")
        position = QCursor.pos()
        self.assert_mouse_target_allowed(position.x(), position.y())
        self.timed_scroller.start(dx, dy, duration)
        return {"dx": dx, "dy": dy, "duration": duration, "units": "nominal_pixels",
                "high_resolution": self.mouse_output.high_resolution}

    def task_target(self, spec):
        from Xlib import Xatom
        from Xlib.display import Display

        with closing(Display()) as display:
            window_id = active_x11_window_id(display)
            self.assert_focused_window_allowed(window_id)
            window = display.create_resource_object("window", window_id)
            pid = window.get_full_property(display.intern_atom("_NET_WM_PID"), Xatom.CARDINAL)
            if pid is None or not len(pid.value) or int(pid.value[0]) in (0, os.getpid()):
                raise ValueError("Cannot identify external task target")
            geometry = window.get_geometry()
            at = display.screen().root.translate_coords(window, 0, 0)
            bounds = QRect(at.x, at.y, geometry.width, geometry.height)
            sx, sy, _, _ = self.screen_geometries[spec["monitor"]]
            crop = QRect(*spec["region"]).translated(sx, sy)
            if not bounds.contains(crop) or (self.conversation_window.isVisible()
                                             and self.conversation_window.frameGeometry().intersects(crop)):
                raise ValueError("Target must contain the unobstructed task crop")
            return window_id, int(pid.value[0]), (window.get_wm_class() or ["X11"])[-1]

    def task_tap(self, spec, target, deadline):
        bridge = self.control_bridge
        token = bridge.cancelled

        def expired():
            return token.is_set() or bridge.stopped or time.monotonic() >= deadline

        if (expired() or bridge.profile is not ToolProfile.DESKTOP or bridge.active_job is not None
                or bridge.typing is not None or bridge.motion is not None or bridge.buttons.held
                or self.key_hold.deadlines or self.mouse_hold.timer.isActive() or self.timed_scroller.timer.isActive()):
            raise ValueError("Input busy, expired or stopped")
        if self.task_target(spec) != target:
            raise ValueError("Approved target changed")
        try:
            self.key_hold.pin_focus(expired)
            if self.key_hold.window != target[0] or expired():
                raise ValueError("Approved focus changed or expired")
            self.press_keys([spec["press"]], 0, "press", sandbox=True)
        finally:
            self.key_hold.stop()

    def press_keys(self, keys: object, duration: object = 0, action: object = "press", *,
                   sandbox: bool = False) -> dict[str, object]:
        if not isinstance(keys, list) or not keys or any(not isinstance(key, str) for key in keys):
            raise ValueError("keys must be a non-empty list of key names")
        duration = self._hold_duration(duration)
        if action not in ("press", "hold", "release"):
            raise ValueError("action must be press, hold or release")
        if action == "hold" and not duration:
            raise ValueError("hold requires a positive duration")
        if action == "release" and duration:
            raise ValueError("release does not accept a duration")
        chord = list(dict.fromkeys(resolve_key(name) for name in keys))
        if action == "release":
            self.key_hold.release(chord)
        else:
            self.key_hold.press(chord, duration, sandbox=sandbox)
        return {"keys": [key.lower() for key in keys], "duration": duration, "action": action}

    def type_text(self, text: object) -> dict[str, object]:
        if not isinstance(text, str):
            raise ValueError("text must be a string")
        if not self.key_hold.stop():
            raise RuntimeError("Keyboard release pending")
        self.assert_focused_window_allowed()
        from pynput.keyboard import Controller
        Controller().type(text)
        return {"characters": len(text)}

    def is_protected_point(self, x: object, y: object) -> bool:
        window = getattr(self, "conversation_window", None)
        point = QPoint(round(float(x)), round(float(y)))
        if window is not None and window.isVisible() and window.frameGeometry().contains(point):
            return True
        for popup in getattr(self, "protected_windows", ()):
            if popup.isVisible() and popup.frameGeometry().contains(point):
                return True
        return False

    def assert_mouse_target_allowed(self, x: object, y: object) -> None:
        if self.is_protected_point(x, y):
            raise ValueError("Protected BattleGazer window")

    def checked_motion_window(self, display: object | None = None) -> int:
        active_id = active_x11_window_id(display)
        self.assert_focused_window_allowed(active_id)
        # Counts are not screen pixels. Check the pointer, never compute an endpoint.
        position = QCursor.pos()
        self.assert_mouse_target_allowed(position.x(), position.y())
        return active_id

    def assert_focused_window_allowed(self, active_id: int | None = None) -> None:
        window = getattr(self, "conversation_window", None)
        if window is None:
            return
        protected_windows = [window]
        protected_windows.extend(getattr(self, "protected_windows", ()))
        protected_ids: set[int] = set()

        def native_id(widget: object) -> int | None:
            if widget is None:
                return None
            visible = getattr(widget, "isVisible", None)
            if callable(visible) and not visible():
                return None
            get_win_id = getattr(widget, "winId", None)
            if not callable(get_win_id):
                raise RuntimeError("Cannot determine native ID of a protected BattleGazer window")
            try:
                identifier = int(get_win_id())
            except (RuntimeError, TypeError, ValueError) as exc:
                raise RuntimeError(
                    f"Cannot determine native ID of a protected BattleGazer window: {exc}"
                ) from exc
            if identifier <= 0:
                raise RuntimeError("Cannot determine a valid native ID of a protected BattleGazer window")
            return identifier

        for protected_window in protected_windows:
            identifier = native_id(protected_window)
            if identifier is not None:
                protected_ids.add(identifier)

        # Include visible Qt popups whose transient-parent chain leads to a
        # protected top-level, without treating unrelated BattleGazer windows
        # (such as the click-through gaze overlay) as keyboard targets.
        application = getattr(self, "application", None)
        top_level_widgets = getattr(application, "topLevelWidgets", None)
        if callable(top_level_widgets):
            for candidate in top_level_widgets():
                if candidate in protected_windows:
                    continue
                visible = getattr(candidate, "isVisible", None)
                if callable(visible) and not visible():
                    continue
                handle_getter = getattr(candidate, "windowHandle", None)
                handle = handle_getter() if callable(handle_getter) else None
                transient_parent = (
                    handle.transientParent()
                    if handle is not None and callable(getattr(handle, "transientParent", None))
                    else None
                )
                while transient_parent is not None:
                    parent_id = native_id(transient_parent)
                    if parent_id in protected_ids:
                        candidate_id = native_id(candidate)
                        if candidate_id is not None:
                            protected_ids.add(candidate_id)
                        break
                    parent_getter = getattr(transient_parent, "transientParent", None)
                    transient_parent = parent_getter() if callable(parent_getter) else None

        if active_id is None:
            active_id = active_x11_window_id()
        if active_id in protected_ids:
            raise ValueError("Protected BattleGazer window")

    def set_status(self, request: dict[str, object]) -> dict[str, object]:
        lines = tuple(request.get(key, "") for key in ("user", "agent", "action"))
        if any(not isinstance(line, str) for line in lines):
            raise ValueError("user, agent, and action must be strings")
        window = getattr(self, "conversation_window", None)
        if lines[1] and window is not None:
            window.set_agent_status(lines[1])
        return {"status": True}

    def draw_overlay(self, request: dict[str, object], *, temporary: bool = False) -> dict[str, object]:
        if "z_index" in request:
            validate_z_index(request["z_index"])
        monitor = request.get("monitor")
        if isinstance(monitor, bool) or not isinstance(monitor, int) or not 0 <= monitor < len(self.screen_geometries):
            raise ValueError("monitor must be a valid zero-based index")
        sx, sy, width, height = self.screen_geometries[monitor]
        elements = request.get("elements")
        if not isinstance(elements, list):
            raise ValueError("elements must be a non-empty list")
        global_elements = []
        for element in elements:
            if not isinstance(element, dict):
                global_elements.append(element)
                continue
            converted = dict(element)
            point_names = (("x1", "y1"), ("x2", "y2")) if element.get("type") == "line" else (("x", "y"),)
            for x_name, y_name in point_names:
                if x_name in converted or y_name in converted:
                    if x_name not in converted or y_name not in converted:
                        raise ValueError(f"{x_name} and {y_name} must be provided together")
                    converted[x_name], converted[y_name] = monitor_local_to_global(
                        self.screen_geometries, monitor,
                        self._number(converted[x_name], x_name), self._number(converted[y_name], y_name),
                        allow_outside=True,
                    )
            global_elements.append(converted)
        global_request = {"elements": global_elements}
        clip = (sx - self.geometry[0], sy - self.geometry[1], width, height)
        canvas = self.overlay.annotation_canvas
        if temporary:
            if self.overlay.temporary_canvas is None:
                self.overlay.temporary_canvas = QImage(canvas.size(), canvas.format())
                self.overlay.temporary_canvas.fill(Qt.GlobalColor.transparent)
            canvas = self.overlay.temporary_canvas
        if elements or "z_index" not in request:
            paint_annotation(canvas, self.geometry, global_request, clip)
            if not temporary:
                self.overlay.has_annotations = True
        if "z_index" in request:
            self.overlay.canvas_z["temporary" if temporary else "annotations"] = request["z_index"]
        self.overlay.update()
        return {"elements": len(elements)}

    def clear_overlays(self, *, temporary: bool = False) -> dict[str, object]:
        name = "temporary" if temporary else "annotations"
        self.overlay.canvas_z[name] = CANVAS_Z[name]
        if temporary:
            self.overlay.temporary_canvas = None
        else:
            self.overlay.annotation_canvas.fill(Qt.GlobalColor.transparent)
            self.overlay.has_annotations = False
        self.overlay.update()
        return {"cleared": True}

    def _encode_pixmap(self, pixmap: QImage | QPixmap,
                       flash_rect: tuple[int, int, int, int], mode: str = "desktop") -> dict[str, object]:
        if pixmap.isNull():
            raise RuntimeError("Screenshot capture failed")
        buffer = QBuffer()
        buffer.open(QIODevice.OpenModeFlag.WriteOnly)
        if not pixmap.save(buffer, "PNG"):
            raise RuntimeError("Could not encode screenshot")
        image = base64.b64encode(bytes(buffer.data())).decode("ascii")
        buffer.close()
        if flash_rect is not None:
            self.overlay.flash_region(flash_rect)
        return {
            "image": image, "mime_type": "image/png", "width": pixmap.width(),
            "height": pixmap.height(), "mode": mode,
        }

    compose_capture = staticmethod(screenshot_image)
    recolor_capture = staticmethod(clown_vision_image)

    def capture_exclusions(self) -> set[int]:
        # Snapshot on the GUI thread. Hidden outputs can reappear during a live grab.
        ids = {int(self.overlay.winId())}
        ids.update(int(window.winId()) for window in getattr(self, 'protected_windows', ()))
        if min(ids) <= 0:
            raise RuntimeError('Cannot identify protected capture windows')
        return ids

    def _capture_region(self, left: int, top: int, width: int, height: int) -> QImage | QPixmap:
        if self.worker_windows_shown:
            # The root can still show a just-removed window. Never fall back to it.
            from live_capture import XCapture
            if any(screen.devicePixelRatio() != 1 for screen in checked_screens(self)):
                raise RuntimeError('Protected desktop capture requires 1:1 Qt scaling')
            with closing(XCapture()) as capture:
                return capture.desktop(QRect(left, top, width, height), self.capture_exclusions())
        image = QPixmap(width, height)
        image.fill(Qt.GlobalColor.transparent)
        painter = QPainter(image)
        for screen in self.application.screens():
            geometry = screen.geometry()
            sx, sy, sw, sh = geometry.x(), geometry.y(), geometry.width(), geometry.height()
            x1, y1 = max(left, sx), max(top, sy)
            x2, y2 = min(left + width, sx + sw), min(top + height, sy + sh)
            if x1 >= x2 or y1 >= y2:
                continue
            capture = screen.grabWindow(0, x1 - sx, y1 - sy, x2 - x1, y2 - y1)
            if capture.width() != x2 - x1 or capture.height() != y2 - y1:
                raise RuntimeError(
                    "Qt screenshot scaling does not match monitor geometry; refusing to return misleading coordinates"
                )
            painter.drawPixmap(x1 - left, y1 - top, capture)
        painter.end()
        return image

    def _capture_clean_region(self, left: int, top: int, width: int, height: int, *,
                              reaction_expired: Callable[[], bool] | None = None,
                              check_task: Callable[[], None] | None = None,
                              compose: Callable | None = None) -> tuple[QImage | QPixmap, float]:
        nested = getattr(self, "capturing_clean", False)
        # A capture nested in the restoration pump sees an already visible overlay.
        restore = not nested or self.overlay.isVisible()
        self.capturing_clean = True
        try:
            if restore:
                self.overlay.hide()
            self.application.processEvents()
            if check_task is not None:
                check_task()
            # Stop can clear the pin, or focus can switch back during the restoration pump.
            if reaction_expired is not None:
                if reaction_expired():
                    raise InterruptedError("Screen reaction stopped")
                self.key_hold.check_focus()
                if reaction_expired():
                    raise InterruptedError("Screen reaction stopped")
            image = self._capture_region(left, top, width, height)
            captured_at = time.monotonic()
            # The restoration pump can change or remove layers. Take their pixels now.
            return (compose(image) if compose else image), captured_at
        finally:
            try:
                if restore:
                    self.overlay.show()
                    self.overlay.raise_()
                    self.application.processEvents()
            finally:
                self.capturing_clean = nested

    def _capture_screenshot(self, rect: tuple[int, int, int, int],
                            request: dict[str, object], *, raw: bool = False,
                            check_task: Callable[[], None] | None = None, viewer=None) -> dict[str, object]:
        # AgentControl tags its requests with a generation; manual CLI captures are untagged.
        # Snapshot the toggle before clean capture pumps the Qt event loop.
        selected, color = capture_options(request, "inherit" if "generation" in request else "original")
        check_access = request.get('_check_access')
        clown_vision = color == "clown" or color == "inherit" and self.conversation_window.clown_vision_enabled()
        if raw and rect[2] * rect[3] > 4096 * 2160:
            raise ValueError("Raw captures are limited to 4096*2160 pixels; request a smaller crop")

        def compose(background):
            if selected == LAYER_PRESETS["desktop"]:
                return background
            tasks = getattr(self, "tasks", None)
            for name in selected:
                if name.startswith("task:"):
                    task = tasks.tasks.get(name[5:]) if tasks else None
                    if task is None or task.detector:
                        raise ValueError(f"Unknown drawing layer: {name}")
            layers = tasks.layers if tasks else None
            if tasks and not tasks.local_only(viewer):
                layers = tasks.public_layers(layers)
            return screenshot_image(selected, background, self.overlay.annotation_canvas, rect, self.geometry,
                                    self.overlay.temporary_canvas, layers, self.overlay.canvas_z)

        desktop = "desktop" in selected
        mode = ("overlays" if not desktop else "desktop" if len(selected) == 1 else "combined")
        if not desktop or (raw and not self.overlay.has_annotations and self.overlay.temporary_canvas is None
                           and self.overlay.gaze_point is None and self.overlay.flash_rect is None
                           and not self.overlay.overlays_cover(QRect(*overlay_local_rect(rect, self.geometry)))):
            if check_access:
                check_access()
            if check_task is not None:
                check_task()
            image = self._capture_region(*rect) if desktop else None
            captured_at = time.monotonic()
            image = compose(image)
        else:
            expired = self.key_hold.reaction_expired if raw and check_task is None else None
            image, captured_at = self._capture_clean_region(*rect, reaction_expired=expired, check_task=check_task or check_access,
                                                            compose=compose)
        if check_access:
            check_access()
        if clown_vision:
            image = clown_vision_image(image)
        if raw:
            if isinstance(image, QPixmap):
                image = image.toImage()
            rgba = image.convertToFormat(QImage.Format.Format_RGBA8888)
            if rgba.isNull() or (rgba.width(), rgba.height()) != rect[2:]:
                raise RuntimeError("Invalid raw frame dimensions")
            result = {"pixels": bytes(rgba.constBits()), "pixel_format": "RGBA", "captured_at": captured_at,
                    "width": rgba.width(), "height": rgba.height(), "mode": mode}
        else:
            result = self._encode_pixmap(image, rect, mode)
        for field in ("layers", "color_mode"):
            if field in request:
                result[field] = request[field]
        return result

    def capture_crop(self, center_name: str, request: dict[str, object] | None = None, *,
                     raw: bool = False) -> dict[str, object]:
        gaze_position = None if self.filtered_point is None else global_to_monitor_local(
            self.screen_geometries, *self.filtered_point
        )
        mouse_position = QCursor.pos()
        pointer_position = global_to_monitor_local(self.screen_geometries, mouse_position.x(), mouse_position.y())
        if center_name == "gaze":
            if gaze_position is None:
                raise RuntimeError("Gaze position is not available yet")
            center = self.filtered_point
        elif center_name == "pointer":
            if pointer_position is None:
                raise RuntimeError("Pointer is not on a monitor")
            center = (mouse_position.x(), mouse_position.y())
        else:
            raise ValueError("Unknown screenshot crop")
        matching = next(((index, geometry) for index, geometry in enumerate(self.screen_geometries)
                         if geometry[0] <= center[0] < geometry[0] + geometry[2]
                         and geometry[1] <= center[1] < geometry[1] + geometry[3]), None)
        if matching is None:
            raise RuntimeError("Screenshot center is not on a monitor")
        monitor, geometry = matching
        left, top, width, height = screenshot_crop(center, geometry)
        result = self._capture_screenshot((left, top, width, height), request or {}, raw=raw)
        result["gaze"] = gaze_position
        result["pointer"] = pointer_position
        result["monitor"] = monitor
        result["region"] = {"x": left - geometry[0], "y": top - geometry[1],
                            "width": width, "height": height}
        return result

    def capture_monitor(self, monitor: object, request: dict[str, object] | None = None, *, raw: bool = False,
                        check_task: Callable[[], None] | None = None, viewer=None) -> dict[str, object]:
        if isinstance(monitor, bool) or not isinstance(monitor, int) or not 0 <= monitor < len(self.screen_geometries):
            raise ValueError("monitor must be a valid zero-based index")
        screen = self.application.screens()[monitor]
        gaze_position = None if self.filtered_point is None else global_to_monitor_local(
            self.screen_geometries, *self.filtered_point
        )
        mouse_position = QCursor.pos()
        geometry = screen.geometry()
        left, top = geometry.x(), geometry.y()
        args = request or {}
        rectangle_names = ("x", "y", "width", "height")
        supplied = [name in args for name in rectangle_names]
        if any(supplied) and not all(supplied):
            raise ValueError("Specify all four rectangle arguments: x, y, width, and height")
        if all(supplied):
            values = []
            for name in rectangle_names:
                value = args[name]
                if isinstance(value, bool) or not isinstance(value, int):
                    raise ValueError(f"{name} must be an integer")
                values.append(value)
            local_x, local_y, width, height = values
            if width <= 0 or height <= 0:
                raise ValueError("width and height must be positive integers")
            if local_x < 0 or local_y < 0 or local_x + width > geometry.width() or local_y + height > geometry.height():
                raise ValueError("Screenshot rectangle is outside the selected monitor")
        else:
            local_x = local_y = 0
            width, height = geometry.width(), geometry.height()
        bounds = (left + local_x, top + local_y, width, height)
        result = self._capture_screenshot(bounds, args, raw=raw, check_task=check_task, viewer=viewer)
        result["gaze"] = gaze_position
        pointer = global_to_monitor_local(self.screen_geometries, mouse_position.x(), mouse_position.y())
        result["pointer"] = pointer
        result["monitor"] = monitor
        result["region"] = {"x": local_x, "y": local_y, "width": width, "height": height}
        return result

    def on_status(self, message: str) -> None:
        print(message, flush=True)

    def on_camera_failure(self, serial: str, message: str) -> None:
        print(f"Camera {serial} error: {message}", file=sys.stderr, flush=True)

    def on_camera_sample(
        self, serial: str, eyes: np.ndarray, features: np.ndarray, timestamp: float
    ) -> None:
        g = self.control_bridge.permissions.get(AGENT, 'gaze')
        if not g or timestamp < g.since:
            return
        self.latest[serial] = (eyes, features, timestamp)

    def update_prediction(self) -> None:
        if not self.camera_ids or not all(serial in self.latest for serial in self.camera_ids):
            return
        rows = [self.latest[serial] for serial in self.camera_ids]
        now = time.monotonic()
        if any(now - row[2] > 0.3 for row in rows):
            self.latest.clear()
            self.last_pair = None
            self.gaze_filter.reset()
            self.filtered_point = None
            self.overlay.set_gaze(None)
            return
        timestamps = (rows[0][2], rows[1][2])
        if self.last_pair is not None and not all(
            current > previous for current, previous in zip(timestamps, self.last_pair)
        ):
            return
        self.last_pair = timestamps
        images = np.stack((rows[0][0], rows[1][0])).astype(np.float32)
        features = np.concatenate((rows[0][1], rows[1][1])).astype(np.float32)
        try:
            point = predict(self.model, self.device, images, features, self.geometry)
        except (RuntimeError, ValueError) as exc:
            print(f"Prediction error: {exc}", file=sys.stderr, flush=True)
            return
        raw_point = point
        candidates = [
            (
                min(max(point[0], sx), sx + width - 1),
                min(max(point[1], sy), sy + height - 1),
            )
            for sx, sy, width, height in self.screen_geometries
        ]
        selected_screen = min(
            range(len(candidates)),
            key=lambda index: (candidates[index][0] - point[0]) ** 2
            + (candidates[index][1] - point[1]) ** 2,
        )
        point = candidates[selected_screen]
        sample_time = sum(timestamps) / len(timestamps)
        self.filtered_point = self.gaze_filter.filter(point, sample_time)
        self.overlay.set_gaze(self.filtered_point)
        self._refresh_voice_snapshot()
        if now - self.last_prediction_log >= 1.0:
            self.last_prediction_log = now
            print(
                f"Gaze prediction raw=({raw_point[0]:.0f},{raw_point[1]:.0f}) "
                f"marker=({self.filtered_point[0]:.0f},{self.filtered_point[1]:.0f}) "
                f"monitor={selected_screen + 1}/{len(candidates)}",
                flush=True,
            )

    def shutdown(self) -> None:
        if getattr(self, "shutdown_complete", False):
            return
        self.shutdown_complete = True
        for thread in self.camera_threads:
            thread.stop()
        self.timer.stop()
        self.snapshot_timer.stop()
        self.task_timer.stop()
        self.control_bridge.expiry_timer.stop()
        self.control_bridge.workers.reset()
        self.control_bridge.access.monitor.close()
        self.tasks.close()
        self.control_bridge.set_enabled(False)
        self.mouse_output.close()
        self.bridge.stop()
        self.control_server.stop()
        if self.voice is not None:
            self.voice.stop()
        if self.microphone is not None:
            self.microphone.stop()
        for thread in self.camera_threads:
            thread.wait()
        self.conversation_window.close()
        self.overlay.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--profile", choices=[profile.value for profile in ToolProfile],
                       help="Saved permissions apply within the launch profile: desktop (default); companion: chat and annotations, no screen capture "
                            "or desktop input; chat: conversation and listening only")
    modes.add_argument("--no-tools", dest="profile", action="store_const", const=ToolProfile.CHAT.value,
                       help="disable all model actions except listening (--profile chat)")
    parser.set_defaults(profile=ToolProfile.DESKTOP.value)
    parser.add_argument("--python-sandbox", choices=("observe", "control"),
                        help="opt into isolated Python in desktop mode (Linux, bwrap and libseccomp); "
                             "control also permits real keyboard and mouse input into other applications")
    parser.add_argument("--no-gaze", action="store_true",
                        help="disable gaze tracking; no checkpoint, landmarker, or cameras required")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--landmarker", type=Path, default=DEFAULT_LANDMARKER)
    parser.add_argument("--socket", type=Path, default=default_socket_path())
    parser.add_argument("--voice-debug", action="store_true",
                        help="show detailed Nemotron, microphone, and transcript diagnostics")
    parser.add_argument("--voice-endpointing", choices=("client", "server"), default="client",
                        help="choose client RMS (default) or server endpointing")
    args = parser.parse_args()
    if args.python_sandbox and args.profile != ToolProfile.DESKTOP.value:
        parser.error("--python-sandbox requires the desktop profile")
    if not args.no_gaze:
        if not args.checkpoint.is_file():
            parser.error(f"CNN checkpoint not found: {args.checkpoint}; run train_gaze_cnn.py first")
        if not args.landmarker.is_file():
            parser.error(f"Face Landmarker model not found: {args.landmarker}")
    try:
        overlay = OverlayApplication(args)
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))
    application = QApplication.instance()
    previous_sigint = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGINT, lambda signum, frame: None)
    interrupt_timer = QTimer()
    interrupt_timer.start(250)
    try:
        result = application.exec()
    finally:
        interrupt_timer.stop()
        signal.signal(signal.SIGINT, previous_sigint)
    overlay.shutdown()
    raise SystemExit(result)


if __name__ == "__main__":
    main()
