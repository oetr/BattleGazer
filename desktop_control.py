#!/usr/bin/env python3
"""Send one command to the running BattleGazer desktop-control socket."""

from __future__ import annotations

import argparse
from enum import Enum
import json
import os
import socket
import tempfile
from pathlib import Path


_CONVERSATION_COMMANDS = frozenset({
    "status", "conversation_event", "conversation_metadata", "take_typed_messages",
    "microphone_state", "speech_events", "acknowledge_speech",
})
_COMPANION_GUI_ACTIONS = frozenset({"mute_microphone", "draw_overlay", "clear_overlays"})
_COMPANION_ACTIONS = _COMPANION_GUI_ACTIONS | {"thinking_about", "set_status"}


class ToolProfile(str, Enum):
    DESKTOP = "desktop"
    COMPANION = "companion"
    CHAT = "chat"

    def allows_action(self, name: str) -> bool:
        return (self is ToolProfile.DESKTOP or name == "listen"
                or self is ToolProfile.COMPANION and name in _COMPANION_ACTIONS)

    def allows_command(self, name: str) -> bool:
        # Chat transport and agent status are needed even when the model has no action tools.
        return (self is ToolProfile.DESKTOP or name in _CONVERSATION_COMMANDS
                or self is ToolProfile.COMPANION and name in _COMPANION_GUI_ACTIONS)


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
    gaze = add_command("screenshot-gaze")
    gaze.add_argument("--mode", choices=("desktop", "overlays", "combined"), default="desktop")
    pointer = add_command("screenshot-pointer")
    pointer.add_argument("--mode", choices=("desktop", "overlays", "combined"), default="desktop")
    monitor = add_command("screenshot-monitor")
    monitor.add_argument("monitor", type=int)
    monitor.add_argument("--x", type=int)
    monitor.add_argument("--y", type=int)
    monitor.add_argument("--width", type=int)
    monitor.add_argument("--height", type=int)
    monitor.add_argument("--mode", choices=("desktop", "overlays", "combined"), default="desktop")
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
    keys.add_argument("keys", nargs="+", help="modifiers followed by the key to press")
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
    if args.command == "screenshot-monitor":
        request.update(monitor=args.monitor, mode=args.mode)
        for name in ("x", "y", "width", "height"):
            value = getattr(args, name)
            if value is not None:
                request[name] = value
    elif args.command in ("screenshot-gaze", "screenshot-pointer"):
        request["mode"] = args.mode
    elif args.command == "move":
        request.update(monitor=args.monitor, x=args.x, y=args.y)
    elif args.command == "move-delta":
        request.update(dx=args.dx, dy=args.dy)
    elif args.command == "click":
        request.update(button=args.button, count=args.count, duration=args.duration)
    elif args.command in ("scroll", "move-mouse-relative"):
        request.update(dx=args.dx, dy=args.dy, duration=args.duration)
    elif args.command == "keys":
        request.update(keys=args.keys, duration=args.duration)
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
