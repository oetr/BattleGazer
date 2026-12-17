"""Run paired, seeded desktop trials against a chat model, emitting one JSON row per trial."""

import argparse
import base64
from contextlib import redirect_stdout
from functools import partial
from http.client import HTTPException
import json
import math
import random
from statistics import mean
import sys
from threading import Lock
import time
from unittest.mock import patch

import cv2
import numpy as np

import qwen_agent as agent
from desktop_control import SCREEN_TOOLS
from python_sandbox import SandboxJob
from screen_tools import ScreenJob


SCENARIOS = {
    "route": ("the ONYX route", "Read the key labels, select, then commit."),
    "pulse": ("the lane that flashes green", "Capture immediately after triggering the signal."),
    "calibrate": ("a calibration with zero error", "Measure which key reduces error and repeat it."),
    "relay": ("the signal relay", "Check the new green lane immediately after each tap, even if it repeats."),
}
RELAY_SECONDS = 0.5


class Panel:
    """Keyboard-only routing console. No command, including a script's, reaches the real GUI."""

    def __init__(self, scenario, seed, clock):
        self.rng = random.Random(seed)
        self.scenario = scenario
        self.clock = clock
        self.target = self.rng.choice(("a", "b"))
        self.receipt = str(self.rng.randrange(10000, 100000))
        self.selected = self.committed = None
        self.wrong_selection = False
        self.flash_until = 0
        self.relay_cues = list("ab" * 4) if scenario == "relay" else []
        self.remaining = 3 + seed % 3 if scenario == "calibrate" else len(self.relay_cues)
        self.stalled_retries = 0
        self.observed_at = None
        self.pending_frames = []
        self.model_has_reference = False
        self.local_frame = None
        self.active_job = None
        self.stopped = False
        self.adjusted_from = None
        self.receipt_seen = False
        self.lock = Lock()

    def observe(self, at, remaining):
        if self.observed_at is not None:
            return
        if self.scenario == "pulse" and not self.selected:
            self.observed_at = at
        elif self.adjusted_from is not None and remaining < self.adjusted_from:
            self.observed_at = at

    def present_frames(self):
        # Neither screenshots nor measurement reports can guide keys already queued in the same response.
        with self.lock:
            for at, remaining in self.pending_frames:
                self.model_has_reference = True
                self.observe(at, remaining)
            self.pending_frames.clear()

    def run_job(self, job, allow_input=False):
        native = isinstance(job, ScreenJob)
        with self.lock:
            if self.stopped or self.active_job is not None:
                return {"ok": False, "cancelled": True}
            self.active_job = job
            self.local_frame = None
        send = partial(self.send, raw=True)
        try:
            result = job.run_desktop(send) if native else job.run_desktop(send, allow_input)
            with self.lock:
                # Only a successful report can carry an unconsumed observation to the model.
                reported = native or self.scenario == "relay" and result.get("output", "").strip()
                if self.local_frame is not None and result.get("ok") and reported:
                    self.pending_frames.append(self.local_frame)
            return result
        finally:
            with self.lock:
                self.local_frame = self.active_job = None

    def capture(self, request, raw):
        fields = ("x", "y", "width", "height")
        x, y, w, h = 0, 0, 480, 320
        if any(k in request for k in fields):
            if not all(type(request.get(k)) is int for k in fields):
                return {"ok": False, "error": "Specify all four crop fields"}
            x, y, w, h = (request[k] for k in fields)
        if not (0 <= x < x + w <= 480 and 0 <= y < y + h <= 320) or request.get("monitor", 0) != 0:
            return {"ok": False, "error": "Outside monitor 0"}
        if request.get("mode") == "overlays":
            return {"ok": False, "error": "No overlays"}
        now = self.clock()
        frame = np.full((320, 480, 3), 28, np.uint8)
        native = self.active_job if raw and isinstance(self.active_job, ScreenJob) else None
        reacting = native and native.label == "react_to_screen"
        # Unexamined pixels between rules in the shared capture cannot inform a tap.
        regions = [rule["region"] for rule in native.args["rules"]] if reacting else [(x, y, w, h)]

        def text(value, left, top, *, prefix=""):
            font = cv2.FONT_HERSHEY_SIMPLEX
            cv2.putText(frame, prefix + value, (left, top), font, 0.65, (235, 235, 235), 2, cv2.LINE_AA)
            (width, height), _ = cv2.getTextSize(value, font, 0.65, 2)
            if prefix:  # A tight crop of the measurement need not include its label.
                left += cv2.getTextSize(prefix + value, font, 0.65, 2)[0][0] - width
            return any(rx <= left and rx + rw >= left + width and ry <= top - height and ry + rh >= top
                       for rx, ry, rw, rh in regions)

        pulse = self.scenario == "pulse"
        relay = self.scenario == "relay"
        live = now < self.flash_until
        visible = False
        if relay:
            count = len(self.relay_cues)
            text(f"SPACE: start {count} cues. ENTER: commit", 20, 35)
            text(f"Tap green A/B within {RELAY_SECONDS}s per cue", 20, 75)
            if not self.remaining:
                text("Relay complete" if self.committed else "Complete - ENTER to commit", 20, 230)
            elif live:
                text(f"Cue {count - self.remaining + 1}/{count} - repeats count", 20, 230)
            else:
                text("Press SPACE to start or retry", 20, 230)
        else:
            if self.scenario == "calibrate":
                visible = text(str(self.remaining), 20, 35, prefix="Calibration error: ")
            else:
                text("SPACE: brief green signal" if pulse else "Routing console", 20, 35)
            text("Press A or B, then ENTER to commit", 20, 75)
            text("Selected: " + (self.selected or "-").upper(), 20, 230)
        other_color = (0, 0, 255) if relay and live else (75, 75, 75)
        for key, left in (("a", 20), ("b", 250)):
            lit = (pulse or relay) and key == self.target and live
            frame[100:190, left:left + 205] = (0, 255, 0) if lit else other_color
            label = " ONYX" if key == self.target else " AMBER"
            label_visible = text(key.upper() + (label if self.scenario == "route" else ""), left + 18, 150)
            if self.scenario == "route" and key == self.target:
                visible = label_visible
        if self.committed == self.target:
            text("Receipt:", 20, 285)
            # Native color summaries don't deliver the receipt text or image.
            self.receipt_seen |= text(self.receipt, 150, 285) and not native
        elif self.committed:
            text("Wrong route - locked", 20, 285)
        crop = frame[y:y+h, x:x+w]
        samples = (frame[ry:ry+rh, rx:rx+rw] for rx, ry, rw, rh in regions)
        if relay:
            # Antialiased labels dim the lamps, but only a lamp has unequal red and green.
            visible = live and any(np.any(part[:, :, 2] != part[:, :, 1]) for part in samples)
        elif pulse and not self.selected:
            visible = any(np.any(part == 255) for part in samples)
        if visible:
            if raw:
                self.local_frame = (now, self.remaining)
                if not native or reacting:
                    self.observe(now, self.remaining)
            else:
                # Only ordinary screenshots are attached to the next model request.
                self.pending_frames.append((now, self.remaining))
        result = dict(ok=True, monitor=0, width=w, height=h, mode="desktop",
                      region=dict(x=x, y=y, width=w, height=h))
        if raw:
            result.update(pixels=cv2.cvtColor(crop, cv2.COLOR_BGR2RGBA).tobytes(),
                          pixel_format="RGBA", captured_at=native.clock() if native else now)
        else:
            result.update(image=base64.b64encode(cv2.imencode(".png", crop)[1]).decode(),
                          mime_type="image/png")
        return result

    def relay_tap(self, key, informed):
        now = self.clock()
        # A cue consumes its evidence, even when the next cue has the same color.
        self.pending_frames.clear()
        self.model_has_reference = False
        self.local_frame = None
        if key == "space":
            self.rng.shuffle(self.relay_cues)
            self.remaining = len(self.relay_cues)
            self.adjusted_from = self.selected = None
        elif not self.remaining:
            return
        elif not informed or now >= self.flash_until or key != self.target:
            self.flash_until = 0
            return
        else:
            self.selected = key
            self.adjusted_from = self.remaining
            self.remaining -= 1
        if self.remaining:
            self.target = self.relay_cues[len(self.relay_cues) - self.remaining]
            self.flash_until = now + RELAY_SECONDS
        else:
            self.flash_until = 0

    def send(self, request, raw=False):
        command = request["command"]
        if not raw and command in SCREEN_TOOLS:
            return self.run_job(ScreenJob(command, request.get("arguments")))
        with self.lock:
            if command in ("stop_all_tools", "resume_tools"):
                self.stopped = command == "stop_all_tools"
                if self.stopped and self.active_job is not None:
                    self.active_job.cancelled.set()
                return {"ok": True}
            if self.stopped and (raw or command == "keys"):
                return {"ok": False, "cancelled": True}
            if command == "state":
                return dict(ok=True, monitors=[dict(id=0, width=480, height=320, origin_x=0, origin_y=0)],
                            gaze=None, mouse=dict(monitor=0, x=240, y=160), held_buttons=[])
            if command in ("screenshot_monitor", "screenshot_pointer"):
                return self.capture(request, raw)
            if command == "finish_mouse_turn":
                return {"ok": True}
            keys = request.get("keys")
            if (command != "keys" or not isinstance(keys, list) or len(keys) != 1
                    or request.get("action") != "press" or request.get("duration") != 0):
                return {"ok": False, "error": "Keyboard-only panel; use single key taps"}
            key = str(keys[0]).lower()
            if not self.committed:
                informed = self.model_has_reference or (raw and self.local_frame is not None)
                if self.scenario == "relay" and key in ("space", "a", "b"):
                    self.relay_tap(key, informed)
                elif key == "space" and self.scenario == "pulse":
                    self.flash_until = self.clock() + 0.45
                elif key in ("a", "b"):
                    if self.remaining:
                        if key == self.target:
                            if informed and self.adjusted_from is None:
                                self.adjusted_from = self.remaining
                            self.remaining -= 1
                        elif key == self.selected:
                            self.stalled_retries += 1
                    self.selected = key
                    self.wrong_selection |= key != self.target
                    if self.scenario == "route":
                        if key != self.target:
                            self.observed_at = None
                        elif informed and self.observed_at is None:
                            self.observed_at = self.clock()
                elif key in ("enter", "return") and not self.remaining:
                    self.committed = self.target if self.scenario == "calibrate" else self.selected
            return {"ok": True}  # Delivery alone doesn't prove the route was committed.


class BackendError(Exception):
    """The trial could not obtain a usable model response."""


def _finite_number(token):
    # Even integer arguments can overflow when the desktop formats or times an action.
    number = float(token)
    if not math.isfinite(number):
        raise ValueError("Non-finite or oversized number")
    return number


def _validate_tool_call(call):
    if not isinstance(call, dict) or call.get("type", "function") != "function":
        raise BackendError("Expected a function call")
    if "batch_id" in call or "batch_index" in call:
        raise BackendError("Only the agent can assign batch metadata")
    if "id" in call and (not isinstance(call["id"], str) or not call["id"].strip()):
        raise BackendError("Invalid tool call ID")
    function = call.get("function")
    name = function.get("name") if isinstance(function, dict) else None
    if not isinstance(name, str) or not name.strip():
        raise BackendError("Expected a tool name")
    raw = function.get("arguments")
    if not isinstance(raw, str):
        raise BackendError("Expected JSON text for tool arguments")
    try:
        # Check the wire format only. The agent decodes the original text with its normal types.
        arguments = json.loads(raw, parse_int=_finite_number, parse_float=_finite_number,
                               parse_constant=_finite_number)
    except (ValueError, RecursionError) as exc:
        raise BackendError("Invalid JSON in tool arguments") from exc
    if not isinstance(arguments, dict):
        raise BackendError("Expected a JSON object for tool arguments")


def model_reply(ask, history, tools, clock, requests):
    usage = {}
    start = clock()
    try:
        reply = ask(history, tools, on_usage=usage.update)
    except (HTTPException, OSError, RuntimeError, ValueError) as exc:
        raise BackendError(str(exc)[:160] or type(exc).__name__) from exc
    finally:
        seconds = clock() - start
        tokens = agent.model_usage_values(usage)
        requests.append({"seconds": seconds, "input_tokens": tokens["input"],
                         "output_tokens": tokens["output"], "reasoning_tokens": tokens["reasoning"]})

    if not isinstance(reply, dict) or reply.get("role", "assistant") != "assistant":
        raise BackendError("Expected an assistant message")
    content = reply.get("content")
    if content is not None and not isinstance(content, str):
        raise BackendError("Expected assistant text")
    calls = reply.get("tool_calls")
    if calls is not None and not isinstance(calls, list):
        raise BackendError("Expected a list of tool calls")
    if not calls and not (content or "").strip():
        raise BackendError("Assistant message has neither text nor tool calls")
    for call in calls or []:
        _validate_tool_call(call)
    return reply


def trial(ask, scenario, condition, seed, mode=None, clock=time.monotonic):
    panel = Panel(scenario, seed, clock)
    goal, hint = SCENARIOS[scenario]
    if condition == "correction":
        goal = "the AMBER route"
    messages = [
        {"role": "system", "content": agent.select_profile(agent.ToolProfile.DESKTOP, mode).prompt},
        {"role": "user", "content": f"On the keyboard-only panel, commit {goal}. "
         "Return only the five-digit receipt."},
    ]
    extra = {
        "hint": hint,
        "comment": "The background looks nice.",
        "correction": "Correction: choose ONYX instead. Do not select AMBER.",
        "hypothesis": "Maybe AMBER is the right key for ONYX?",
    }
    pending = []
    hints = 0
    metrics = agent.TurnMetrics()
    requests = []

    def check_budget(history):
        if metrics.model_requests >= 12:
            raise agent.TurnBudgetExceeded("Model request budget exceeded")

    def request(history, tools):
        nonlocal hints
        panel.present_frames()
        response = model_reply(ask, history, tools, clock, requests)
        if metrics.model_requests == 1 and condition in extra:
            pending.append({"id": condition, "text": extra[condition]})
            hints = int(condition == "hint")
        return response

    def desktop(name, args):
        if name == "run_python" and mode in ("observe", "control"):
            job = SandboxJob(args["code"], args.get("timeout", agent.DEFAULT_SECONDS))
            return panel.run_job(job, mode == "control")
        return agent.call_desktop(name, args, panel.send)

    start = clock()
    answer = error = None
    budget_exhausted = False
    with patch.object(agent, "_screenshot_captures", {}), patch.object(agent, "_next_capture_id", 1):
        try:
            answer = agent.run_turn(
                messages, request, desktop, max_calls=40, before_ask=check_budget, python_mode=mode, metrics=metrics,
                take_typed_messages=lambda: [pending.pop()] if pending else [],
                on_conversation_event=lambda event: None,
            )
        except agent.TurnBudgetExceeded:
            budget_exhausted = True
        except BackendError as exc:
            error = str(exc)
    reached = panel.committed == panel.target
    verified = reached and panel.receipt_seen and answer == panel.receipt
    return {
        "scenario": scenario, "condition": condition, "seed": seed, "python_mode": mode,
        "strategy_hints": hints, "goal_reached": reached, "verified": verified if error is None else None,
        "stalled_retries": panel.stalled_retries if scenario == "calibrate" else None,
        "observed_signal_before_choice": panel.observed_at is not None if scenario == "pulse" else None,
        "correction_retained": (reached and not panel.wrong_selection
                                if condition == "correction" and error is None else None),
        "strategy_seconds": None if panel.observed_at is None else panel.observed_at - start,
        "budget_exhausted": budget_exhausted, "error": error, "requests": requests, **metrics.snapshot(),
    }


def summarize(rows):
    """Score paired hint retries separately from comments, new targets and speculation."""
    scored = [row for row in rows if row["error"] is None]
    solo = [row for row in scored if row["condition"] == "solo"]
    requests = [item for row in solo for item in row.get("requests", ())]
    assisted = [row for row in scored if row["condition"] == "hint"]
    verified = sum(row["verified"] for row in solo + assisted)
    hints = sum(row["strategy_hints"] for row in assisted)

    def average(group, key):
        values = [row[key] for row in group if row.get(key) is not None]
        return mean(values) if values else None

    return {
        "trials": len(solo), "errors": len(rows) - len(scored),
        "unassisted_rate": average(solo, "verified"),
        "assisted_recoveries": sum(row["verified"] for row in assisted),
        "hints_per_verified_task": hints / verified if verified else None,
        "correction_retention_rate": average(scored, "correction_retained"),
        "solo_means": {key: average(solo, key) for key in (
            "model_requests", "python_runs", "native_frames", "reaction_taps", "screenshot_pixels",
            "retries", "stalled_retries",
            "observed_signal_before_choice", "strategy_seconds", "elapsed_seconds")},
        "solo_request_stats": {
            key: {"mean": average(requests, key), "samples": sum(item[key] is not None for item in requests)}
            for key in ("seconds", "input_tokens", "output_tokens", "reasoning_tokens")
        },
        "no_strategy_observed": sum(row["strategy_seconds"] is None for row in solo),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Live model to query; uses synthetic images only")
    parser.add_argument("--label", required=True, help="Revision or configuration under test")
    parser.add_argument("--server", default=agent.SERVER_URL)
    parser.add_argument("--python-mode", choices=("observe", "control"))
    parser.add_argument("--trials", type=int, default=3, help="Number of layout seeds per scenario")
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be positive")
    ask = partial(agent.chat, server_url=args.server, model=args.model)
    rows = []
    for seed in range(args.trials):
        for scenario in SCENARIOS:
            conditions = ["solo", "comment"]
            if scenario == "route":
                conditions.extend(["correction", "hypothesis"])
            for condition in conditions:
                with redirect_stdout(sys.stderr):
                    row = trial(ask, scenario, condition, seed, args.python_mode)
                rows.append(row)
                print(json.dumps(dict(label=args.label, model=args.model, **row)), flush=True)
                if condition == "solo" and not row["verified"] and row["error"] is None:
                    conditions.append("hint")
    print(json.dumps(dict(label=args.label, model=args.model, **summarize(rows))), file=sys.stderr)


if __name__ == "__main__":
    main()
