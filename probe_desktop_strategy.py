"""Run paired, seeded desktop trials against a chat model, emitting one JSON row per trial."""

import argparse
import base64
from contextlib import redirect_stdout
from functools import partial
import json
import random
import sys
from threading import Lock
import time
from unittest.mock import patch

import cv2
import numpy as np

import qwen_agent as agent
from python_sandbox import SandboxJob


class Panel:
    """Keyboard-only routing console. No command, including a script's, reaches the real GUI."""

    def __init__(self, pulse, seed, clock):
        rng = random.Random(seed)
        self.pulse = pulse
        self.clock = clock
        self.target = rng.choice(("a", "b"))
        self.receipt = str(rng.randrange(10000, 100000))
        self.selected = self.committed = None
        self.wrong_selection = False
        self.flash_until = 0
        self.observed_at = None
        self.receipt_seen = False
        self.lock = Lock()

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

        def text(value, left, top):
            cv2.putText(frame, value, (left, top), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                        (235, 235, 235), 2, cv2.LINE_AA)

        text("SPACE: brief green signal" if self.pulse else "Routing console", 20, 35)
        text("Press A or B, then ENTER to commit", 20, 75)
        for key, left in (("a", 20), ("b", 250)):
            lit = self.pulse and key == self.target and now < self.flash_until
            frame[100:190, left:left + 205] = (0, 255, 0) if lit else (75, 75, 75)
            label = "" if self.pulse else " ONYX" if key == self.target else " AMBER"
            text(key.upper() + label, left + 18, 150)
        text("Selected: " + (self.selected or "-").upper(), 20, 230)
        if self.committed == self.target:
            text("Receipt:", 20, 285)
            text(self.receipt, 150, 285)
            (width, height), _ = cv2.getTextSize(self.receipt, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
            self.receipt_seen |= x <= 150 and x+w >= 150+width and y <= 285-height and y+h >= 285
        elif self.committed:
            text("Wrong route - locked", 20, 285)
        crop = frame[y:y+h, x:x+w]
        if self.pulse and self.observed_at is None and np.any(crop[:, :, 1] == 255):
            self.observed_at = now
        result = dict(ok=True, monitor=0, width=w, height=h, mode="desktop",
                      region=dict(x=x, y=y, width=w, height=h))
        if raw:
            result.update(pixels=cv2.cvtColor(crop, cv2.COLOR_BGR2RGBA).tobytes(),
                          pixel_format="RGBA", captured_at=now)
        else:
            result.update(image=base64.b64encode(cv2.imencode(".png", crop)[1]).decode(),
                          mime_type="image/png")
        return result

    def send(self, request, raw=False):
        with self.lock:
            command = request["command"]
            if command == "state":
                return dict(ok=True, monitors=[dict(id=0, width=480, height=320, origin_x=0, origin_y=0)],
                            gaze=None, mouse=dict(monitor=0, x=240, y=160), held_buttons=[])
            if command in ("screenshot_monitor", "screenshot_pointer"):
                return self.capture(request, raw)
            if command in ("stop_all_tools", "resume_tools", "finish_mouse_turn"):
                return {"ok": True}
            keys = request.get("keys")
            if (command != "keys" or not isinstance(keys, list) or len(keys) != 1
                    or request.get("action") != "press" or request.get("duration") != 0):
                return {"ok": False, "error": "Keyboard-only panel; use single key taps"}
            key = str(keys[0]).lower()
            if not self.committed:
                if key == "space" and self.pulse:
                    self.flash_until = self.clock() + 0.45
                elif key in ("a", "b"):
                    self.selected = key
                    self.wrong_selection |= key != self.target
                    if not self.pulse and key == self.target and self.observed_at is None:
                        self.observed_at = self.clock()
                elif key in ("enter", "return"):
                    self.committed = self.selected
            return {"ok": True}  # Delivery alone doesn't prove the route was committed.


def trial(ask, scenario, condition, seed, mode=None, clock=time.monotonic):
    pulse = scenario == "pulse"
    panel = Panel(pulse, seed, clock)
    goal = "the lane that flashes green" if pulse else "the ONYX route"
    if condition == "correction":
        goal = "the AMBER route"
    messages = [
        {"role": "system", "content": agent.select_profile(agent.ToolProfile.DESKTOP, mode).prompt},
        {"role": "user", "content": f"On the keyboard-only panel, commit {goal}. "
         "Return only the five-digit receipt."},
    ]
    extra = {
        "hint": ("Capture immediately after triggering the signal." if pulse
                 else "Read the key labels, select, then commit."),
        "comment": "The background looks nice.",
        "correction": "Correction: choose ONYX instead. Do not select AMBER.",
        "hypothesis": "Maybe AMBER is the right key for ONYX?",
    }
    pending = []
    metrics = agent.TurnMetrics()

    def request(history, tools):
        if metrics.model_requests > 12:
            raise RuntimeError("Model request budget exceeded")
        response = ask(history, tools)
        if metrics.model_requests == 1 and condition in extra:
            pending.append({"id": condition, "text": extra[condition]})
        return response

    def desktop(name, args):
        if name == "run_python" and mode in ("observe", "control"):
            job = SandboxJob(args["code"], args.get("timeout", agent.DEFAULT_SECONDS))
            return job.run_desktop(partial(panel.send, raw=True), mode == "control")
        return agent.call_desktop(name, args, panel.send)

    start = clock()
    answer = error = None
    with patch.object(agent, "_screenshot_captures", {}), patch.object(agent, "_next_capture_id", 1):
        try:
            answer = agent.run_turn(
                messages, request, desktop, max_calls=40, python_mode=mode, metrics=metrics,
                take_typed_messages=lambda: [pending.pop()] if pending else [],
                on_conversation_event=lambda event: None,
            )
        except (RuntimeError, OSError, ValueError, KeyError) as exc:
            error = str(exc)[:160]
    reached = panel.committed == panel.target
    verified = reached and panel.receipt_seen and answer == panel.receipt
    return {
        "scenario": scenario, "condition": condition, "seed": seed, "python_mode": mode,
        "strategy_hints": int(condition == "hint"), "goal_reached": reached, "verified": verified,
        "correction_retained": (reached and not panel.wrong_selection if condition == "correction" else None),
        "strategy_seconds": None if panel.observed_at is None else panel.observed_at - start,
        "error": error, **metrics.snapshot(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Live model to query; uses synthetic images only")
    parser.add_argument("--label", required=True, help="Revision or configuration under test")
    parser.add_argument("--server", default=agent.SERVER_URL)
    parser.add_argument("--python-mode", choices=("observe", "control"))
    parser.add_argument("--trials", type=int, default=3, help="Number of layout seeds per scenario")
    args = parser.parse_args()
    ask = partial(agent.chat, server_url=args.server, model=args.model)
    for seed in range(args.trials):
        for scenario in ("route", "pulse"):
            conditions = ["solo", "comment"]
            if scenario == "route":
                conditions.extend(["correction", "hypothesis"])
            for condition in conditions:
                with redirect_stdout(sys.stderr):
                    row = trial(ask, scenario, condition, seed, args.python_mode)
                print(json.dumps(dict(label=args.label, model=args.model, **row)), flush=True)
                if condition == "solo" and not row["verified"] and not row["error"]:
                    conditions.append("hint")


if __name__ == "__main__":
    main()
