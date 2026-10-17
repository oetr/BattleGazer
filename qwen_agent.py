#!/usr/bin/env python3
"""Typed terminal agent for the BattleGazer desktop-control service."""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable

from desktop_control import send_command, socket_path

SYSTEM_PROMPT = (
    "You are a desktop assistant sharing the user's desktop. Tools let you see what the user sees: "
    "the gaze area, the pointer area, or full monitors, and move/click/scroll/type/press keys. "
    "Before starting desktop work, you MUST call thinking_about with a brief user-facing update; "
    "use it again when a longer task changes phase or takes time. Keep updates factual and concise, "
    "and describe your plan or action rather than private reasoning. "
    "When the user asks you to operate something on the desktop, do it with the available tools "
    "instead of merely explaining how. If visual context is insufficient to act confidently, inspect "
    "the gaze area, pointer area, or relevant monitor before acting. References like this, that, here, "
    "what I'm looking at, or under the mouse normally call for the matching screenshot instead of guessing. "
    "Gaze screenshots show what the user is looking at; pointer screenshots show what is near the mouse; "
    "monitor screenshots provide broader desktop context. GUI tasks should normally follow observe → act → observe. "
    "You can draw persistent text and geometric shapes over the desktop. For a multi-part drawing, "
    "put all immediately-known elements in one draw_overlay call; you can add more later, erase regions "
    "to correct mistakes, or clear everything. Drawing uses full virtual-desktop coordinates. "
    "Use desktop screenshots for normal perception and combined screenshots to inspect drawings in desktop context; "
    "use overlays-only mainly to inspect exactly what you drew. "
    "Do not say you cannot see something before checking the screenshot tools. By checking what the user is "
    "currently gazing at, you know which monitor they are looking at and can always get more information "
    "by looking at its screenshot. Be smart about which monitor to screenshot; you can ask for desktop_state. "
    "Coordinates use the full virtual desktop. Use press_keys for chords such as Ctrl+C. "
    "Do not claim success unless tool results support it. Keep replies concise."
)
MAX_TOOL_CALLS = 20
SERVER_URL = "http://127.0.0.1:9931/v1/chat/completions"
DEFAULT_COMPACT_WHEN = 42000


def tool(name: str, description: str, properties: dict[str, object] | None = None,
         required: list[str] | None = None) -> dict[str, object]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties or {},
                "required": required or [],
                "additionalProperties": False,
            },
        },
    }


TOOLS = [
    tool("thinking_about", "Tell the user briefly what you are doing or what you will do next; share progress, not private reasoning.", {
        "message": {"type": "string", "minLength": 1}}, ["message"]),
    tool("desktop_state", "Get gaze and pointer coordinates, and monitor geometries."),
    tool("move_pointer", "Move to absolute virtual-desktop coordinates.", {
        "x": {"type": "number"}, "y": {"type": "number"}}, ["x", "y"]),
    tool("move_pointer_relative", "Move relative to the current pointer position.", {
        "dx": {"type": "number"}, "dy": {"type": "number"}}, ["dx", "dy"]),
    tool("click", "Click at the pointer: left, right, or middle; count=2 double-clicks.", {
        "button": {"type": "string", "enum": ["left", "right", "middle"]},
        "count": {"type": "integer", "minimum": 1, "maximum": 3}}, ["button"]),
    tool("scroll", "Scroll at the pointer; positive dy is up, negative dy is down. Optional duration smoothly repeats for up to 10 seconds.", {
        "dx": {"type": "integer"}, "dy": {"type": "integer"},
        "duration": {"type": "number", "minimum": 0, "maximum": 10}}),
    tool("press_keys", "Press named keys or modifiers, e.g. [down], [ctrl, c], [shift, tab].", {
        "keys": {"type": "array", "items": {"type": "string"}, "minItems": 1}}, ["keys"]),
    tool("type_text", "Type literal text into the focused application.", {
        "text": {"type": "string"}}, ["text"]),
    tool("screenshot_gaze", "Capture the gaze region. desktop (default): real screen only. combined: desktop + drawings, for inspecting marks in context. overlays: transparent drawing layer only; mainly inspect your own marks.", {
        "mode": {"type": "string", "enum": ["desktop", "overlays", "combined"]}}),
    tool("screenshot_pointer", "Capture the pointer region. desktop (default): real screen only. combined: desktop + drawings, for inspecting marks in context. overlays: transparent drawing layer only; mainly inspect your own marks.", {
        "mode": {"type": "string", "enum": ["desktop", "overlays", "combined"]}}),
    tool("screenshot_monitor", "Capture a monitor. desktop (default): real screen only. combined: desktop + drawings, for inspecting marks in context. overlays: transparent drawing layer only; mainly inspect your own marks.", {
        "monitor": {"type": "integer", "minimum": 0},
        "mode": {"type": "string", "enum": ["desktop", "overlays", "combined"]}}, ["monitor"]),
    tool("draw_overlay", "Draw onto a persistent transparent desktop layer. Send many elements in one call; they draw in list order and remain until erased or cleared. Coordinates use full virtual-desktop coordinates. Use erase to repair a region or clear_overlays to remove everything.", {
        "elements": {"type": "array", "minItems": 1, "maxItems": 100, "items": {"anyOf": [
            {"type": "object", "properties": {
                "type": {"type": "string", "enum": ["text"]}, "x": {"type": "number"}, "y": {"type": "number"},
                "text": {"type": "string"}, "size": {"type": "integer", "minimum": 1, "maximum": 512},
                "color": {"type": "string"}}, "required": ["type", "x", "y", "text"], "additionalProperties": False},
            {"type": "object", "properties": {
                "type": {"type": "string", "enum": ["rect"]}, "x": {"type": "number"}, "y": {"type": "number"},
                "width": {"type": "integer", "minimum": 1}, "height": {"type": "integer", "minimum": 1},
                "color": {"type": "string"}, "stroke_width": {"type": "integer", "minimum": 1, "maximum": 512}},
                "required": ["type", "x", "y", "width", "height"], "additionalProperties": False},
            {"type": "object", "properties": {
                "type": {"type": "string", "enum": ["ellipse"]}, "x": {"type": "number"}, "y": {"type": "number"},
                "width": {"type": "integer", "minimum": 1}, "height": {"type": "integer", "minimum": 1},
                "color": {"type": "string"}, "stroke_width": {"type": "integer", "minimum": 1, "maximum": 512}},
                "required": ["type", "x", "y", "width", "height"], "additionalProperties": False},
            {"type": "object", "properties": {
                "type": {"type": "string", "enum": ["line"]}, "x1": {"type": "number"}, "y1": {"type": "number"},
                "x2": {"type": "number"}, "y2": {"type": "number"}, "color": {"type": "string"},
                "stroke_width": {"type": "integer", "minimum": 1, "maximum": 512}},
                "required": ["type", "x1", "y1", "x2", "y2"], "additionalProperties": False},
            {"type": "object", "properties": {
                "type": {"type": "string", "enum": ["erase"]}, "x": {"type": "number"}, "y": {"type": "number"},
                "width": {"type": "integer", "minimum": 1}, "height": {"type": "integer", "minimum": 1}},
                "required": ["type", "x", "y", "width", "height"], "additionalProperties": False}
        ]}}}, ["elements"]),
    tool("clear_overlays", "Clear all persistent desktop annotations."),
    tool("set_status", "Update short user, agent, and action lines in the overlay.", {
        "user": {"type": "string"}, "agent": {"type": "string"},
        "action": {"type": "string"}}),
]


def call_desktop(name: str, arguments: dict[str, object],
                 send: Callable[..., dict[str, object]] = send_command) -> dict[str, object]:
    commands = {
        "desktop_state": ("state", {}),
        "move_pointer": ("move", {key: arguments.get(key) for key in ("x", "y")}),
        "move_pointer_relative": ("move_relative", {key: arguments.get(key) for key in ("dx", "dy")}),
        "click": ("click", {"button": arguments.get("button"), "count": arguments.get("count", 1)}),
        "scroll": ("scroll", {"dx": arguments.get("dx", 0), "dy": arguments.get("dy", 0),
                                "duration": arguments.get("duration", 0)}),
        "press_keys": ("keys", {"keys": arguments.get("keys")}),
        "type_text": ("type", {"text": arguments.get("text")}),
        "screenshot_gaze": ("screenshot_gaze", {"mode": arguments.get("mode", "desktop")}),
        "screenshot_pointer": ("screenshot_pointer", {"mode": arguments.get("mode", "desktop")}),
        "screenshot_monitor": ("screenshot_monitor", {
            "monitor": arguments.get("monitor"), "mode": arguments.get("mode", "desktop")
        }),
        "draw_overlay": ("draw_overlay", arguments),
        "clear_overlays": ("clear_overlays", {}),
        "set_status": ("status", {key: arguments.get(key, "") for key in ("user", "agent", "action")}),
    }
    if name not in commands:
        return {"ok": False, "error": f"Unknown tool: {name}"}
    command, fields = commands[name]
    try:
        return send({"command": command, **fields})
    except (OSError, RuntimeError, ValueError) as exc:
        return {"ok": False, "error": str(exc)}


def image_message(data: str, mime: str, text: str) -> dict[str, object]:
    return {
        "role": "tool",
        "content": [
            {"type": "text", "text": text},
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{data}"}},
        ],
    }


def overlay_element_count(arguments: dict[str, object]) -> int:
    elements = arguments.get("elements")
    return len(elements) if isinstance(elements, list) else 0


def chat(messages: list[dict[str, object]], tools: list[dict[str, object]],
         server_url: str = SERVER_URL) -> dict[str, object]:
    body = json.dumps({
        "messages": messages,
        "tools": tools,
        "tool_choice": "auto",
        "parallel_tool_calls": False,
        "stream": False,
        "temperature": 0.2,
    }).encode()
    request = urllib.request.Request(
        server_url, data=body, headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(request, timeout=180) as response:
        payload = json.loads(response.read())
    return payload["choices"][0]["message"]


def estimate_tokens(messages: list[dict[str, object]], server_url: str = SERVER_URL) -> int:
    def for_count(message: dict[str, object]) -> dict[str, object]:
        content = message.get("content")
        if isinstance(content, list):
            content = " ".join(str(part.get("text", "[image]")) for part in content)
        return {key: value for key, value in message.items() if key != "content"} | {"content": content}

    text = json.dumps([for_count(message) for message in messages], ensure_ascii=False, separators=(",", ":"))
    request = urllib.request.Request(
        server_url.removesuffix("/v1/chat/completions") + "/tokenize",
        data=json.dumps({"content": text}).encode(),
        headers={"Content-Type": "application/json"}, method="POST",
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        token_count = len(json.loads(response.read())["tokens"])
    image_count = sum(
        1 for message in messages if isinstance(message.get("content"), list)
        for part in message["content"] if part.get("type") == "image_url"
    )
    return token_count + image_count * 2048


def compact_history(messages: list[dict[str, object]], ask: Callable[..., dict[str, object]],
                    token_count: Callable[[list[dict[str, object]]], int],
                    compact_when: int, keep_recent: int = 2) -> bool:
    system = messages[0]
    complete_turns: list[list[dict[str, object]]] = []
    current: list[dict[str, object]] = []
    for message in messages[1:]:
        if message.get("role") == "user" and current and message.get("tool_call_id") is None:
            complete_turns.append(current)
            current = []
        current.append(message)
    if current:
        complete_turns.append(current)
    if len(complete_turns) <= keep_recent:
        return False

    recent = complete_turns[-keep_recent:]
    older = [message for turn in complete_turns[:-keep_recent] for message in turn]
    if token_count([system, *older, *[m for turn in recent for m in turn]]) < compact_when:
        return False

    def summarize(message: dict[str, object]) -> dict[str, object]:
        content = message.get("content")
        if isinstance(content, list):
            content = " ".join(str(part.get("text", "[image omitted]")) for part in content)
        if message.get("role") == "tool":
            content = str(content)[:500]
        return {key: value for key, value in message.items() if key != "content"} | {"content": content}

    older = [summarize(message) for message in older]
    prompt = [
        {"role": "system", "content": (
            "Summarize the prior desktop-assistant conversation for continuity. Preserve durable "
            "user preferences, explicit instructions, names and facts, unresolved goals, and a short "
            "summary of actions/results. Omit obsolete details and tool JSON. Be concise; do not "
            "invent facts. Return only the memory text."
        )},
        {"role": "user", "content": json.dumps(older, ensure_ascii=False)},
    ]
    memory = str(ask(prompt, []).get("content") or "").strip()
    if not memory:
        return False
    messages[:] = [
        system,
        {"role": "system", "content": f"Conversation memory: {memory}"},
        *[message for turn in recent for message in turn],
    ]
    return True


def maybe_compact(messages: list[dict[str, object]], server_url: str,
                  compact_when: int) -> bool:
    return compact_history(
        messages,
        lambda prompt, tools: chat(prompt, tools, server_url),
        lambda current: estimate_tokens(current, server_url),
        compact_when,
    )


def tool_details(name: str, arguments: dict[str, object], result: dict[str, object]) -> str:
    def point(value: object) -> str | None:
        if isinstance(value, (list, tuple)) and len(value) == 2:
            return f"({value[0]}, {value[1]})"
        return None

    def monitor(value: object) -> str:
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            return f"monitor {value + 1} (index {value})"
        return "monitor unknown"

    if name == "click":
        count = arguments.get("count", 1)
        action = f"{arguments.get('button', 'left')} click" + (f" x{count}" if count != 1 else "")
        position = point(result.get("mouse"))
        return f"{action} at {position}" if position else action
    if name == "type_text":
        return f"text: {arguments.get('text', '')!r}"
    if name == "press_keys":
        keys = arguments.get("keys", [])
        return "keys: " + "+".join(map(str, keys)) if isinstance(keys, list) else f"keys: {keys}"
    if name == "move_pointer":
        return f"to {point(result.get('mouse')) or point([arguments.get('x'), arguments.get('y')])}"
    if name == "move_pointer_relative":
        target = point(result.get("mouse"))
        delta = point([arguments.get("dx"), arguments.get("dy")])
        return f"by {delta}" + (f", now at {target}" if target else "")
    if name == "scroll":
        duration = arguments.get("duration", 0)
        return f"dx={arguments.get('dx', 0)}, dy={arguments.get('dy', 0)}, duration={duration}s"
    if name in ("screenshot_gaze", "screenshot_pointer"):
        center_name = "gaze" if name == "screenshot_gaze" else "pointer"
        gaze = point(result.get("gaze")) or "unavailable"
        pointer = point(result.get("pointer")) or "unavailable"
        return (f"screenshot {result.get('mode', arguments.get('mode', 'desktop'))} — {center_name}; "
                f"gaze at {gaze}, pointer at {pointer}, {monitor(result.get('monitor'))}")
    if name == "screenshot_monitor":
        gaze = point(result.get("gaze")) or "unavailable"
        pointer = point(result.get("pointer")) or "unavailable"
        return (f"screenshot {result.get('mode', arguments.get('mode', 'desktop'))} — "
                f"{monitor(result.get('monitor', arguments.get('monitor')))}; "
                f"gaze at {gaze}, pointer at {pointer}")
    if name == "desktop_state":
        gaze = point(result.get("gaze")) or "unavailable"
        mouse = point(result.get("mouse")) or "unavailable"
        return f"gaze at {gaze}, pointer at {mouse}"
    if name == "thinking_about":
        return str(arguments.get("message", ""))
    if name == "draw_overlay":
        count = result.get("elements")
        if isinstance(count, bool) or not isinstance(count, int):
            count = overlay_element_count(arguments)
        return f"draw {count} overlay element" + ("s" if count != 1 else "")
    if name == "clear_overlays":
        return "clear overlays"
    return ""


def run_turn(messages: list[dict[str, object]],
             ask: Callable[[list[dict[str, object]], list[dict[str, object]]], dict[str, object]] = chat,
             desktop: Callable[[str, dict[str, object]], dict[str, object]] = call_desktop,
             max_calls: int = MAX_TOOL_CALLS,
             before_ask: Callable[[list[dict[str, object]]], None] | None = None,
             on_thinking: Callable[[str], None] | None = None) -> str:
    calls = 0
    pending_calls: list[dict[str, object]] = []
    while True:
        response: dict[str, object] | None = None
        if not pending_calls:
            if before_ask is not None:
                before_ask(messages)
            response = ask(messages, TOOLS)
            pending_calls = list(response.get("tool_calls") or [])
            if not pending_calls:
                answer = response.get("content") or ""
                messages.append(response)
                return str(answer)
        if calls + 1 > max_calls:
            raise RuntimeError(f"Maximum of {max_calls} desktop tool calls reached")
        call = pending_calls.pop(0)
        if response is not None:
            messages.append(response)
        function = call.get("function", {})
        name = function.get("name", "")
        call_id = call.get("id", "")
        duration = 0
        arguments: dict[str, object] = {}
        arguments_valid = False
        try:
            arguments = json.loads(function.get("arguments") or "{}")
            if not isinstance(arguments, dict):
                raise ValueError("Tool arguments must be a JSON object")
            arguments_valid = True
        except (TypeError, json.JSONDecodeError, ValueError) as exc:
            result = {"ok": False, "error": f"Malformed tool arguments: {exc}"}
        else:
            if name == "thinking_about":
                message = arguments.get("message")
                if not isinstance(message, str) or not message.strip():
                    result = {"ok": False, "error": "message must be a non-empty string"}
                else:
                    if on_thinking is not None:
                        on_thinking(message.strip())
                    result = {"ok": True}
            else:
                result = desktop(name, arguments)
            duration = arguments.get("duration", 0)
        details = tool_details(name, arguments, result) if arguments_valid else ""
        suffix = f" — {details}" if details else ""
        print(f"Tool {name}: {'OK' if result.get('ok') else 'FAILED'}{suffix}")
        if (result.get("ok") and name == "scroll"
                and isinstance(duration, (int, float)) and not isinstance(duration, bool)
                and duration > 0):
            time.sleep(duration)
        calls += 1
        tool_message: dict[str, object] = {
            "role": "tool", "tool_call_id": call_id,
            "name": name,
            "content": json.dumps(result, separators=(",", ":")),
        }
        if result.get("ok") and name.startswith("screenshot_"):
            try:
                tool_message = image_message(
                    str(result["image"]), str(result.get("mime_type", "image/png")),
                    f"Screenshot captured by {name}, mode={result.get('mode', arguments.get('mode', 'desktop'))} "
                    f"({result.get('width')}x{result.get('height')}).",
                )
                tool_message["tool_call_id"] = call_id
                tool_message["name"] = name
                tool_message["content"].insert(0, {
                    "type": "text",
                    "text": json.dumps({key: value for key, value in result.items() if key != "image"}),
                })
            except (OSError, ValueError) as exc:
                tool_message["content"] = json.dumps({"ok": False, "error": f"Could not load screenshot: {exc}"})
        messages.append(tool_message)


def update_status(user: str, agent: str, action: str,
                  send: Callable[..., dict[str, object]] = send_command) -> None:
    try:
        send({"command": "status", "user": user, "agent": agent, "action": action})
    except (OSError, RuntimeError, ValueError):
        pass


def short_action(name: str, arguments: dict[str, object]) -> str:
    if name == "move_pointer":
        return f"move {arguments.get('x')} {arguments.get('y')}"
    if name == "move_pointer_relative":
        return f"move relative {arguments.get('dx')} {arguments.get('dy')}"
    if name == "press_keys":
        return "keys " + "+".join(map(str, arguments.get("keys", [])))
    if name == "type_text":
        text = str(arguments.get("text", ""))
        return f"type {text[:48]}"
    if name == "click":
        count = arguments.get("count", 1)
        return f"{arguments.get('button')} click" + (" x2" if count == 2 else "" if count == 1 else f" x{count}")
    if name == "scroll":
        dx, dy = arguments.get("dx", 0), arguments.get("dy", 0)
        direction = "down" if dy < 0 else "up" if dy > 0 else "right" if dx > 0 else "left"
        amount = abs(dy) if dy else abs(dx)
        duration = arguments.get("duration", 0)
        return f"scroll {direction} {amount}" + (f" for {duration:g}s" if duration else "")
    if name.startswith("screenshot_"):
        mode = arguments.get("mode", "desktop")
        if name == "screenshot_monitor":
            monitor = arguments.get("monitor")
            return f"screenshot {mode} — monitor {monitor + 1}" if isinstance(monitor, int) else f"screenshot {mode} — monitor"
        return f"screenshot {mode} — {name.removeprefix('screenshot_')}"
    if name == "draw_overlay":
        count = overlay_element_count(arguments)
        return f"draw {count} overlay element" + ("s" if count != 1 else "")
    if name == "clear_overlays":
        return "clear overlays"
    return name.replace("_", " ")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", default=os.environ.get("LLAMA_SERVER_URL", SERVER_URL))
    parser.add_argument("--socket", type=Path, default=socket_path())
    parser.add_argument("--compact-when", type=int, default=DEFAULT_COMPACT_WHEN,
                        help="compact conversation history before this many tokens (default: 42000)")
    args = parser.parse_args()
    if args.compact_when < 1:
        parser.error("--compact-when must be a positive token count")
    history: list[dict[str, object]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    send = lambda request: send_command(request, args.socket)
    status = {"user": "", "agent": "ready", "action": ""}

    def show_status(user: str | None = None, agent: str | None = None,
                    action: str | None = None) -> None:
        if user is not None:
            status["user"] = user
        if agent is not None:
            status["agent"] = agent
        if action is not None:
            status["action"] = action
        update_status(status["user"], status["agent"], status["action"], send)

    def desktop(name: str, arguments: dict[str, object]) -> dict[str, object]:
        action = short_action(name, arguments)
        show_status(agent="working", action=action)
        result = call_desktop(name, arguments, send)
        if result.get("ok"):
            show_status(agent="working", action="")
        else:
            show_status(agent="tool error", action=str(result.get("error", "failed"))[:64])
        return result

    while True:
        try:
            user = input("You> ").strip()
        except EOFError:
            print()
            break
        if not user:
            continue
        history.append({"role": "user", "content": user})
        show_status(user=user, agent="thinking", action="")
        try:
            answer = run_turn(
                history,
                ask=lambda messages, tools: chat(messages, tools, args.server),
                desktop=desktop,
                before_ask=lambda current: maybe_compact(current, args.server, args.compact_when),
                on_thinking=lambda message: show_status(agent="thinking", action=message),
            )
        except RuntimeError as exc:
            print(f"AI> I stopped this request: {exc}")
            show_status(agent="stopped", action="tool-call limit")
            continue
        except (OSError, urllib.error.URLError, TimeoutError, RuntimeError, ValueError, KeyError) as exc:
            print(f"AI error: {exc}", file=sys.stderr)
            show_status(agent="error", action=str(exc)[:72])
            continue
        print(f"AI> {answer}")
        show_status(agent="done", action="")


if __name__ == "__main__":
    main()
