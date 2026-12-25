#!/usr/bin/env python3
"""Send one command to the running BattleGazer desktop-control socket."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Container
from enum import Enum
from functools import cache
import json
import os
import re
import socket
import tempfile
from pathlib import Path
from threading import Event
import time


def monitor_layout(screens):
    # Keep the actual Qt objects too: two displays can report the same name and no serial.
    return tuple((s, s.name(), s.serialNumber(), s.geometry().getRect(), s.devicePixelRatio()) for s in screens)


def checked_screens(desktop):
    screens = desktop.application.screens()
    if monitor_layout(screens) != desktop.monitor_layout:
        raise PermissionError('Monitor layout changed; restart BattleGazer before capturing')
    return screens


CONVERSATION_COMMANDS = frozenset({
    "status", "conversation_event", "conversation_metadata", "take_typed_messages",
    "microphone_state", "speech_events", "acknowledge_speech",
})
MESSAGE_TOOLS = frozenset({'task_link', 'task_send', 'task_receive'})
WORKER_COMMANDS = frozenset({'worker_propose', 'worker_status', 'worker_get', 'worker_update',
                             'worker_start', 'worker_stop', 'worker_remove', 'worker_read', 'worker_send', 'worker_link'})
TASK_TOOLS = frozenset({"task_start", "task_list", "task_update"}) | MESSAGE_TOOLS
PERMISSION_TOOLS = frozenset({'request_permissions', 'permission_status', 'restrict_permission', 'read_input'})
_COMPANION_GUI_ACTIONS = TASK_TOOLS | {"mute_microphone", "draw_overlay", "clear_overlays"}
_COMPANION_ACTIONS = _COMPANION_GUI_ACTIONS | {"thinking_about", "set_status"}


POINTER_TOOLS = {"move_pointer", "move_pointer_delta", "move_mouse_relative", "click",
                 "click_in_screenshot", "mouse_down", "mouse_up"}
INPUT_TOOLS = POINTER_TOOLS | {"scroll", "press_keys", "type_text"}
CAPTURE_TOOLS = {"screenshot_gaze", "screenshot_pointer", "screenshot_monitor"}
SCREEN_TOOLS = {"inspect_region", "watch_region", "react_to_screen"}
JOB_TOOLS = SCREEN_TOOLS | {"run_python"}
MAX_SCREENSHOT_CAPTURES = 10
CANVAS_Z = {"annotations": 0, "temporary": 10}
DRAWINGS = frozenset((*CANVAS_Z, "tasks"))
LAYER_PRESETS = {"desktop": frozenset({"desktop"}), "overlays": DRAWINGS, "combined": DRAWINGS | {"desktop"}}
COLOR_MODES = ("inherit", "original", "clown")
CAPTURE_FIELDS = ("mode", "layers", "color_mode")
TASK_Z = 20
Z_MIN, Z_MAX = -32768, 32767
KEY_ALIASES = {"control": "ctrl", "super": "cmd", "escape": "esc",
               "alt_l": "alt", "cmd_l": "cmd", "ctrl_l": "ctrl", "shift_l": "shift"}
# Importing pynput's Xorg backend opens a display. The agent only needs its named keys.
_XORG_KEYS = frozenset({
    "alt", "alt_r", "alt_gr", "backspace", "caps_lock", "cmd", "cmd_r", "ctrl", "ctrl_r",
    "delete", "down", "end", "enter", "esc", "home", "insert", "left", "menu", "num_lock",
    "page_down", "page_up", "pause", "print_screen", "right", "scroll_lock", "shift", "shift_r",
    "space", "tab", "up", "media_play_pause", "media_volume_mute", "media_volume_down",
    "media_volume_up", "media_previous", "media_next", *(f"f{i}" for i in range(1, 21)),
})


@cache
def _x11_keysyms():
    from Xlib import XK, keysymdef

    for group in keysymdef.__all__:
        XK.load_keysym_group(group)
    return XK


def key_identity(name: str, named_keys: Container[str] = _XORG_KEYS) -> str | int | None:
    """Resolve named keys and characters first, then exact-case X11 keysyms."""
    lower = name.lower()
    key = KEY_ALIASES.get(lower, lower)
    if len(key) == 1 or key in named_keys:
        return key
    return _x11_keysyms().string_to_keysym(name) or None


def capture_options(args: dict, default_color: str = "inherit") -> tuple[frozenset[str], str]:
    """Normalize presets and explicit selections without assigning a paint order."""
    color = args.get("color_mode", default_color)
    if color not in COLOR_MODES:
        raise ValueError(f"color_mode must be one of: {', '.join(COLOR_MODES)}")
    if "layers" not in args:
        mode = args.get("mode", "desktop")
        if not isinstance(mode, str) or mode not in LAYER_PRESETS:
            raise ValueError(f"mode must be one of: {', '.join(LAYER_PRESETS)}")
        return LAYER_PRESETS[mode], color
    if "mode" in args:
        raise ValueError("Specify either mode or layers, not both")
    layers = args["layers"]
    if not isinstance(layers, list) or not layers:
        raise ValueError("layers must be a non-empty list")
    for name in layers:
        if not isinstance(name, str) or (name not in LAYER_PRESETS["combined"] and
                                         not re.fullmatch(r"task:[0-9a-f]{32}", name)):
            raise ValueError("Expected desktop, annotations, temporary, tasks or task:<id>")
    return frozenset(layers), color


def validate_z_index(value: int) -> None:
    if type(value) is not int or not Z_MIN <= value <= Z_MAX:
        raise ValueError(f"z_index must be an integer from {Z_MIN} to {Z_MAX}")


def overlay_element_with_defaults(element: dict) -> dict:
    kind = element.get("type")
    if kind not in ("text", "rect", "ellipse", "line"):
        return element
    style = {"size": 24} if kind == "text" else {"stroke_width": 3}
    return {"color": "#ff0000", **style, **element}


def input_delay(name: str, arguments: dict) -> float:
    if name == "press_keys" and arguments.get("action") in ("hold", "release"):
        return 0
    # Native motion and typing already wait for completion on the desktop bridge.
    if name in ("scroll", "press_keys", "click", "click_in_screenshot"):
        duration = arguments.get("duration", 0.35 if name == "scroll" else 0)
        if isinstance(duration, (int, float)) and not isinstance(duration, bool) and duration > 0:
            return duration
    return 0


def record_capture(result: dict, captures: dict, capture_id: int) -> dict:
    region = result.get("region")
    monitor = result.get("monitor")
    width, height = result.get("width"), result.get("height")
    if (type(monitor) is not int or monitor < 0 or not isinstance(region, dict)
            or any(type(region.get(key)) is not int for key in ("x", "y"))
            or type(width) is not int or width < 1 or type(height) is not int or height < 1):
        return {"ok": False, "error": "Screenshot result is missing valid monitor, region, or dimensions"}
    captures[capture_id] = {"monitor": monitor, "region": dict(region), "width": width, "height": height}
    while len(captures) > MAX_SCREENSHOT_CAPTURES:
        del captures[next(iter(captures))]
    return {**result, "capture_id": capture_id}


class DesktopJob:
    """One cancellable worker with its own raw-frame references and capture budget."""

    def __init__(self, label: str, seconds: float, clock: Callable[[], float] = time.monotonic) -> None:
        self.label = label
        self.clock = clock
        self.started = clock()
        self.deadline = self.started + seconds
        self.cancelled = Event()
        self.captures = {}
        self.capture_id = 0
        self.screenshot_pixels = 0

    def check(self) -> None:
        if self.cancelled.is_set():
            raise InterruptedError(f"{self.label} stopped")
        if self.clock() >= self.deadline:
            raise TimeoutError(f"{self.label} timed out")

    def register_frame(self, result: dict) -> dict:
        self.capture_id += 1
        capture = record_capture(result, self.captures, self.capture_id)
        if capture.get("ok"):
            self.screenshot_pixels += capture["width"] * capture["height"]
        return capture

    def with_capture_cost(self, result: dict) -> dict:
        return {**result, "screenshot_pixels": self.screenshot_pixels} if self.screenshot_pixels else result

    def call(self, name: str, arguments: dict, send: Callable[[dict], dict]) -> dict:
        self.check()
        result = dispatch_action(name, arguments, send, self.captures)
        # Synchronous senders have no GUI bridge to register the frame.
        if name in CAPTURE_TOOLS and result.get("ok") and "capture_id" not in result:
            return self.register_frame(result)
        return result


def dispatch_action(name: str, arguments: dict, send: Callable[[dict], dict], captures: dict) -> dict:
    request = action_request(name, arguments)
    if request is None:
        return {"ok": False, "error": f"Unknown tool: {name}"}
    if name == "click_in_screenshot":
        capture_id = request["capture_id"]
        x, y = request["x"], request["y"]
        if type(capture_id) is not int:
            return {"ok": False, "error": "capture_id must identify a recent screenshot"}
        capture = captures.get(capture_id)
        if capture is None:
            return {"ok": False, "error": f"Unknown or expired screenshot capture_id: {capture_id}"}
        if type(x) is not int or type(y) is not int:
            return {"ok": False, "error": "x and y must be integer pixel coordinates within the screenshot"}
        if not (0 <= x < capture["width"] and 0 <= y < capture["height"]):
            return {"ok": False, "error": "Screenshot coordinates are outside the captured image"}
        region = capture["region"]
        # Reject a conflicting click before the move itself drags the held button.
        movement = send({"command": "move", "monitor": capture["monitor"], "x": region["x"] + x,
                         "y": region["y"] + y, "click_button": request["button"]})
        if not movement.get("ok"):
            return {"ok": False, "error": "Pointer movement failed; click was not sent",
                    "move_result": movement}
        return dispatch_action("click", {"button": request["button"], "duration": request["duration"]}, send, captures)
    return send(request)


def action_request(name: str, arguments: dict) -> dict | None:
    """Select command fields and defaults before resolving any screenshot coordinates."""
    if name in TASK_TOOLS | PERMISSION_TOOLS | WORKER_COMMANDS or name == 'screenshot_window':
        return {"command": name, "arguments": arguments}
    if name in SCREEN_TOOLS:
        return {"command": name, "arguments": {k: v for k, v in arguments.items() if k != "_mouse_turn"}}
    if name in CAPTURE_TOOLS:
        fields = CAPTURE_FIELDS
        if name == "screenshot_monitor":
            fields += ("monitor", "x", "y", "width", "height")
        request = {key: arguments[key] for key in fields if key in arguments}
        if "layers" not in request:
            request.setdefault("mode", "desktop")
        return {"command": name, **request}
    if name == "run_python":
        return {"command": name, **{k: arguments[k] for k in ("code", "timeout") if k in arguments}}
    if name == "click_in_screenshot":
        return {"command": name, **{k: arguments.get(k) for k in ("capture_id", "x", "y", "button")},
                "duration": arguments.get("duration", 0)}
    commands = {
        "stop_all_tools": ("stop_all_tools", {}),
        "resume_tools": ("resume_tools", {}),
        "desktop_state": ("state", {}),
        "mute_microphone": ("mute_microphone", {}),
        "navigate_conversation": ("navigate_conversation", {"query": arguments.get("query")}),
        "set_conversation_geometry": ("set_conversation_geometry", {
            key: arguments.get(key) for key in ("x", "y", "width", "height")}),
        "move_pointer": ("move", {key: arguments.get(key) for key in ("monitor", "x", "y")}),
        "move_pointer_delta": ("move_delta", {key: arguments.get(key) for key in ("dx", "dy")}),
        "move_mouse_relative": ("move_mouse_relative", {"dx": arguments.get("dx"), "dy": arguments.get("dy"),
                                                        "duration": arguments.get("duration", 0)}),
        "mouse_down": ("mouse_down", {"button": arguments.get("button")}),
        "mouse_up": ("mouse_up", {"button": arguments.get("button")}),
        "click": ("click", {"button": arguments.get("button"), "count": arguments.get("count", 1),
                            "duration": arguments.get("duration", 0)}),
        "scroll": ("scroll", {"dx": arguments.get("dx", 0), "dy": arguments.get("dy", 0),
                              "duration": arguments.get("duration", 0.35)}),
        "press_keys": ("keys", {"keys": arguments.get("keys"), "duration": arguments.get("duration", 0),
                                "action": arguments.get("action", "press")}),
        "type_text": ("type", {"text": arguments.get("text")}),
        "draw_overlay": ("draw_overlay", {key: arguments[key] for key in ("monitor", "elements", "z_index")
                                           if key in arguments}),
        "clear_overlays": ("clear_overlays", {}),
        "set_status": ("status", {key: arguments.get(key, "") for key in ("user", "agent", "action")}),
    }
    if name not in commands:
        return None
    command, fields = commands[name]
    return {"command": command, **fields}


class ToolProfile(str, Enum):
    DESKTOP = "desktop"
    COMPANION = "companion"
    CHAT = "chat"

    def allows_action(self, name: str) -> bool:
        return (self is ToolProfile.DESKTOP or name == "listen" or name in PERMISSION_TOOLS - {'read_input'}
                or self is ToolProfile.COMPANION and name in _COMPANION_ACTIONS)

    def allows_command(self, name: str) -> bool:
        # Chat transport and agent status are needed even when the model has no action tools.
        return (self is ToolProfile.DESKTOP or name in CONVERSATION_COMMANDS or name == 'take_permission_events'
                or name in PERMISSION_TOOLS - {'read_input'}
                or self is ToolProfile.COMPANION and name in _COMPANION_GUI_ACTIONS | {"take_task_events"})


def socket_path() -> Path:
    configured = os.environ.get("BATTLEGAZER_SOCKET")
    if configured:
        return Path(configured)
    runtime_dir = os.environ.get("XDG_RUNTIME_DIR")
    if runtime_dir:
        return Path(runtime_dir) / "battlegazer.sock"
    return Path(tempfile.gettempdir()) / f"battlegazer-{os.getuid()}.sock"


def send_command(request: dict[str, object], path: Path | None = None,
                 timeout: float = 30) -> dict[str, object]:
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0:
        raise ValueError("timeout must be a positive number of seconds")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.settimeout(timeout)
        client.connect(str(path or socket_path()))
        client.sendall(json.dumps(request, separators=(",", ":")).encode() + b"\n")
        response = bytearray()
        while not response.endswith(b"\n"):
            chunk = client.recv(4096)
            if not chunk:
                raise RuntimeError("Desktop-control server closed without a response")
            response.extend(chunk)
    result = json.loads(response)
    if not isinstance(result, dict):
        raise RuntimeError("Desktop-control server returned an invalid response")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    def add_command(name: str) -> argparse.ArgumentParser:
        command_parser = subparsers.add_parser(name)
        command_parser.add_argument("--socket", type=Path, default=socket_path())
        return command_parser

    add_command("state")
    monitor = add_command("screenshot-monitor")
    monitor.add_argument("monitor", type=int)
    monitor.add_argument("--x", type=int)
    monitor.add_argument("--y", type=int)
    monitor.add_argument("--width", type=int)
    monitor.add_argument("--height", type=int)
    for capture in (monitor, add_command("screenshot-gaze"), add_command("screenshot-pointer")):
        selection = capture.add_mutually_exclusive_group()
        selection.add_argument("--mode", choices=LAYER_PRESETS, help="preset (default: desktop)")
        selection.add_argument("--layers", nargs="+", help="desktop, annotations, temporary, tasks or task:<id>")
        capture.add_argument("--color-mode", choices=COLOR_MODES, help="after composition (default: original)")
    move = add_command("move")
    move.add_argument("monitor", type=int)
    move.add_argument("x", type=float)
    move.add_argument("y", type=float)
    relative = add_command("move-delta")
    relative.add_argument("dx", type=float)
    relative.add_argument("dy", type=float)
    motion = add_command("move-mouse-relative")
    motion.description = "Send native mouse counts to a captured game view, not desktop coordinates."
    motion.add_argument("dx", type=int, help="horizontal counts (-2400..2400); positive is right")
    motion.add_argument("dy", type=int, help="vertical counts (-2400..2400); positive is down")
    motion.add_argument("--duration", type=float, default=0, help="seconds (0-10); default 0 sends one packet")
    for action in ("mouse-down", "mouse-up"):
        add_command(action).add_argument("button", choices=("left", "middle", "right"))
    click = add_command("click")
    click.add_argument("button", choices=("left", "middle", "right"))
    click.add_argument("--count", type=int, default=1, choices=(1, 2, 3))
    click.add_argument("--duration", type=float, default=0, help="hold time in seconds (0-1); requires count=1")
    scroll = add_command("scroll")
    scroll.add_argument("dx", type=int, help="total horizontal distance in nominal pixels")
    scroll.add_argument("dy", type=int, help="total vertical distance in nominal pixels; negative is down")
    scroll.add_argument("--duration", type=float, default=0.35,
                        help="animation length in seconds; 0 disables animation")
    keys = add_command("keys")
    keys.add_argument("keys", nargs="+", help="keys to press together, e.g. up left or ctrl c")
    keys.add_argument("--action", choices=("press", "hold", "release"), default="press",
                      help="tap, hold with positive --duration, or release these keys; release or wait for expiry before repeating")
    keys.add_argument("--duration", type=float, default=0, help="hold time in seconds (0-1)")
    text = add_command("type")
    text.add_argument("text")
    event = add_command("conversation-event")
    event.add_argument("event", help="JSON conversation event object")
    add_command("mute")
    add_command("conversation-window")
    geometry = add_command("set-conversation-geometry")
    geometry.add_argument("x", type=int)
    geometry.add_argument("y", type=int)
    geometry.add_argument("width", type=int)
    geometry.add_argument("height", type=int)
    status = add_command("status")
    status.add_argument("--user", default="")
    status.add_argument("--agent", default="")
    status.add_argument("--action", default="")
    args = parser.parse_args()

    request: dict[str, object] = {"command": args.command.replace("-", "_")}
    if request["command"] in CAPTURE_TOOLS:
        request = action_request(request["command"], {k: v for k, v in vars(args).items() if v is not None})
    elif args.command == "move":
        request.update(monitor=args.monitor, x=args.x, y=args.y)
    elif args.command == "move-delta":
        request.update(dx=args.dx, dy=args.dy)
    elif args.command in ("mouse-down", "mouse-up"):
        request.update(button=args.button)
    elif args.command == "click":
        request.update(button=args.button, count=args.count, duration=args.duration)
    elif args.command in ("scroll", "move-mouse-relative"):
        request.update(dx=args.dx, dy=args.dy, duration=args.duration)
    elif args.command == "keys":
        request.update(keys=args.keys, duration=args.duration, action=args.action)
    elif args.command == "type":
        request["text"] = args.text
    elif args.command == "status":
        request.update(user=args.user, agent=args.agent, action=args.action)
    elif args.command == "conversation-event":
        try:
            request["event"] = json.loads(args.event)
        except json.JSONDecodeError as exc:
            parser.error(f"invalid event JSON: {exc}")
    elif args.command == "mute":
        request = {"command": "mute_microphone"}
    elif args.command == "conversation-window":
        request = {"command": "conversation_window"}
    elif args.command == "set-conversation-geometry":
        request.update(x=args.x, y=args.y, width=args.width, height=args.height)

    try:
        result = send_command(request, args.socket)
    except (OSError, RuntimeError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))
    if not result.get("ok"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
