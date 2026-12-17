"""Bounded local measurements on monitor-relative RGBA crops."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import re
import time

import cv2
import numpy as np

from desktop_control import CAPTURE_FIELDS, DesktopJob, capture_options, key_identity


MAX_PIXELS = 1920 * 1080
MAX_MS = 10000
MAX_FPS = 60
MAX_CHANGES = 12
MAX_RULES = 8
MAX_ACTIONS = 32
DEFAULT_FPS = 30
DEFAULT_TIMEOUT_MS = 5000
DEFAULT_TOLERANCE = 32
DEFAULT_MIN_PERCENT = 10
DEFAULT_MIN_PIXELS = 1
WATCHERS = ("region_watcher", "color_watcher", "progress_watcher")
COLORS = {"red": "ff0000", "green": "00ff00", "blue": "0000ff", "yellow": "ffff00",
          "cyan": "00ffff", "magenta": "ff00ff", "black": "000000", "white": "ffffff"}


def _rgb(color: str) -> tuple[int, ...]:
    if not isinstance(color, str) or not (color in COLORS or re.fullmatch(r"#[0-9a-fA-F]{6}", color)):
        raise ValueError("Use a #RRGGBB color or " + ", ".join(COLORS))
    return tuple(bytes.fromhex(COLORS.get(color, color[1:])))


def _integer(field: str, value: int, low: int, high: int) -> None:
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{field} must be an integer from {low} to {high}")


def _region(rect: list) -> list[int]:
    if (not isinstance(rect, list) or len(rect) != 4 or any(type(n) is not int for n in rect)
            or min(rect[:2]) < 0 or min(rect[2:]) < 1 or rect[2] * rect[3] > MAX_PIXELS):
        raise ValueError(f"Expected [x,y,width,height] on the monitor, at most {MAX_PIXELS} pixels")
    return rect


def _condition(rule: dict, *, tap: bool) -> dict:
    fields = {"region", "color", "tolerance", "min_percent"}
    if tap:
        fields.add("press")
    if not isinstance(rule, dict) or set(rule) - fields:
        raise ValueError("Invalid visual condition fields")
    if tap:
        key = rule.get("press")
        if not isinstance(key, str) or not 1 <= len(key) <= 48 or key_identity(key) is None:
            raise ValueError("press must be a single key name")
    _rgb(rule.get("color"))
    rule = {"tolerance": DEFAULT_TOLERANCE, "min_percent": DEFAULT_MIN_PERCENT, **rule}
    _integer("tolerance", rule["tolerance"], 0, 255)
    _integer("min_percent", rule["min_percent"], 1, 100)
    _region(rule.get("region"))
    return rule


def _sampling(fps: int, field: str, milliseconds: int) -> None:
    _integer("fps", fps, 1, MAX_FPS)
    # The deadline is exclusive, so a frame due exactly then is already too late.
    if fps * milliseconds <= 1000:
        raise ValueError(f"{field} must exceed one frame interval (1000 / fps) to sample twice")


def _validate_reaction(args: dict) -> tuple[dict, list[int]]:
    if set(args) - {*CAPTURE_FIELDS, "monitor", "rules", "success", "progress_region", "progress_pixels", "max_actions",
                    "timeout_ms", "stall_timeout_ms", "fps"}:
        raise ValueError("Unknown react_to_screen arguments")
    args = {"timeout_ms": DEFAULT_TIMEOUT_MS, "fps": DEFAULT_FPS, **args}
    timeout = args["timeout_ms"]
    _integer("timeout_ms", timeout, 100, MAX_MS)
    stall = args.setdefault("stall_timeout_ms", min(750, timeout // 2))
    _integer("stall_timeout_ms", stall, 50, timeout - 1)
    _sampling(args["fps"], "stall_timeout_ms", stall)
    _integer("max_actions", args.get("max_actions"), 1, MAX_ACTIONS)
    rules = args.get("rules")
    if not isinstance(rules, list) or not 1 <= len(rules) <= MAX_RULES:
        raise ValueError(f"Expected 1..{MAX_RULES} rules")
    args["rules"] = [_condition(rule, tap=True) for rule in rules]
    regions = [rule["region"] for rule in args["rules"]]
    if "success" in args:
        args["success"] = _condition(args["success"], tap=False)
        regions.append(args["success"]["region"])
    if "progress_region" in args or "progress_pixels" in args:
        progress = _region(args.get("progress_region"))
        area = progress[2] * progress[3]
        _integer("progress_pixels", args.setdefault("progress_pixels", max(1, area // 1000)), 1, area)
        regions.append(progress)
    # All conditions must describe the same instant, even on a rapidly changing screen.
    left = min(r[0] for r in regions)
    top = min(r[1] for r in regions)
    bounds = [left, top, max(x + w for x, _, w, _ in regions) - left,
              max(y + h for _, y, _, h in regions) - top]
    return args, _region(bounds)


def validate_screen(name: str, args: dict) -> tuple[dict, list[int]]:
    """Return effective arguments and capture bounds without modifying the submitted plan."""
    if not isinstance(args, dict):
        raise ValueError("Expected screen arguments")
    capture_options(args)
    _integer("monitor", args.get("monitor"), 0, 65535)
    if name == "react_to_screen":
        return _validate_reaction(args)
    region = _region(args.get("region"))
    if name == "inspect_region":
        if set(args) - {*CAPTURE_FIELDS, "monitor", "region", "color", "tolerance"}:
            raise ValueError("Unknown inspect_region arguments")
        if "color" in args or "tolerance" in args:
            _rgb(args.get("color"))
            args = {"tolerance": DEFAULT_TOLERANCE, **args}
            _integer("tolerance", args["tolerance"], 0, 255)
    elif name == "watch_region":
        if set(args) - {*CAPTURE_FIELDS, "monitor", "region", "duration_ms", "fps", "min_pixels"}:
            raise ValueError("Unknown watch_region arguments")
        args = {"fps": DEFAULT_FPS, "min_pixels": DEFAULT_MIN_PIXELS, **args}
        _integer("duration_ms", args.get("duration_ms"), 50, MAX_MS)
        _sampling(args["fps"], "duration_ms", args["duration_ms"])
        _integer("min_pixels", args["min_pixels"], 1, region[2] * region[3])
    else:
        raise ValueError("Unknown screen action")
    return args, region


def _mask(frame: np.ndarray, condition: dict) -> np.ndarray:
    rgb = _rgb(condition["color"])
    tolerance = condition["tolerance"]
    return cv2.inRange(frame, (*[c - tolerance for c in rgb], 1), (*[c + tolerance for c in rgb], 255))


def _changes(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    # Black ink can appear on transparent black. RGB changes under zero alpha are invisible.
    visible = cv2.bitwise_or(cv2.extractChannel(before, 3), cv2.extractChannel(after, 3))
    noise = cv2.inRange(cv2.absdiff(before, after), (0, 0, 0, 0), (15, 15, 15, 15))
    return cv2.bitwise_not(noise, mask=visible)


def _mean_color(frame: np.ndarray, mask=None) -> str | None:
    visible = cv2.extractChannel(frame, 3)
    if mask is not None:
        visible = cv2.bitwise_and(visible, mask)
    if not cv2.countNonZero(visible):
        return None
    return "#" + bytes(round(v) for v in cv2.mean(frame, mask=visible)[:3]).hex()


def inspect_frame(frame: np.ndarray, args: dict) -> dict:
    # Pack the RGB bytes for exact counts without sorting three-column rows.
    packed = frame.view("<u4")
    colors, counts = np.unique(packed[packed > 0xffffff] & 0xffffff, return_counts=True)
    dominant = [{"color": "#" + int(colors[i]).to_bytes(3, "little").hex(), "pixels": int(counts[i])}
                for i in counts.argsort()[:-4:-1]]
    gray = cv2.cvtColor(frame, cv2.COLOR_RGBA2GRAY)
    result = {"dominant": dominant, "mean_color": _mean_color(frame),
              "brightness": round(cv2.mean(gray, mask=cv2.extractChannel(frame, 3))[0], 2) if dominant else None}
    if "color" in args:
        x, y = args["region"][:2]
        mask = _mask(frame, args)
        pixels = cv2.countNonZero(mask)
        n, _, stats, centers = cv2.connectedComponentsWithStats(mask)
        areas = stats[1:, cv2.CC_STAT_AREA]
        components = []
        for i in areas.argsort()[:-9:-1] + 1:
            left, top, w, h, area = stats[i].tolist()
            cx, cy = centers[i].tolist()
            components.append({"bounds": [x + left, y + top, w, h], "pixels": area,
                               "center": [round(x + cx, 2), round(y + cy, 2)]})
        result.update(matched_pixels=pixels, coverage_pct=round(100 * pixels / mask.size, 4),
                      component_count=n - 1, largest=components)
    return result


class RegionWatch:
    """Accumulate only the changes retained in the model's report."""

    def __init__(self, args: dict) -> None:
        self.region = args["region"]
        self.min_pixels = args["min_pixels"]
        self.previous = None
        self.report = {}

    def sample(self, at: int, current: np.ndarray) -> dict:
        if self.previous is None:
            self.report.update(initial_ms=at, initial_mean=_mean_color(current), change_count=0, changes=[])
        else:
            mask = _changes(self.previous, current)
            count = cv2.countNonZero(mask)
            if count < self.min_pixels:
                return self.report
            x, y, w, h = cv2.boundingRect(mask)
            self.report["change_count"] += 1
            events = self.report["changes"]
            if len(events) == MAX_CHANGES:
                events.pop()  # Preserve the beginning of the sequence and the latest transition.
            events.append({"ms": at, "bounds": [self.region[0] + x, self.region[1] + y, w, h],
                           "pixels": count, "from_mean": _mean_color(self.previous, mask),
                           "to_mean": _mean_color(current, mask)})
        self.previous = current
        return self.report


def validate_watcher(spec):
    kind = spec["kind"]
    fields = {"monitor", "region", "fps", *CAPTURE_FIELDS}
    crop = {k: spec[k] for k in ("monitor", "region", *CAPTURE_FIELDS) if k in spec}
    if kind != "region_watcher":
        fields.update(("color", "tolerance"))
        if kind == "color_watcher" or "color" in spec:
            crop["color"] = spec.get("color")
        _integer("tolerance", spec.get("tolerance", DEFAULT_TOLERANCE), 0, 255)
    _, (_, _, width, height) = validate_screen("inspect_region", crop)
    if width * height > 524288:
        raise ValueError("Background crops are limited to 524288 pixels")
    _integer("fps", spec.get("fps", 2), 1, 5)
    if kind == "region_watcher":
        fields.add("min_pixels")
        _integer("min_pixels", spec.get("min_pixels", 1), 1, width * height)
    elif kind == "color_watcher":
        fields.update(("min_percent", "press"))
        _integer("min_percent", spec.get("min_percent", DEFAULT_MIN_PERCENT), 1, 100)
        if "press" in spec:
            key = spec["press"]
            if not isinstance(key, str) or not re.fullmatch("[a-z0-9]|up|down|left|right|space", key):
                raise ValueError("A watcher may request one letter, digit, arrow or space")
    elif kind == "progress_watcher":
        fields.add("stall_ms")
        _integer("stall_ms", spec.get("stall_ms", 30000), 1000, 86400000)
    return fields


class TaskDetector:
    """One observation per sample, emitting only transitions, never requesting input."""

    def __init__(self, spec):
        self.spec = spec
        self.rule = dict(color=spec.get("color"), tolerance=spec.get("tolerance", DEFAULT_TOLERANCE))
        self.watch = RegionWatch({"min_pixels": 1, **spec})
        self.matched = False
        self.progress = 0
        self.changed_at = 0.0
        self.stalled = False
        self.lost = False
        self.measurements = {}

    def snapshot(self):
        # Persist transition state, never the region watcher's previous pixels.
        if self.spec["kind"] == "color_watcher":
            return {"matched": self.matched}
        if self.spec["kind"] == "progress_watcher":
            return dict(progress=self.progress, changed_at=self.changed_at, stalled=self.stalled,
                        lost=self.lost, color=self.rule["color"])
        return {}

    def restore(self, state, elapsed):
        if state == {}:
            return
        if not isinstance(state, dict) or state.keys() != self.snapshot().keys():
            raise ValueError("Invalid watcher state")
        if self.spec["kind"] == "color_watcher":
            if type(state["matched"]) is not bool:
                raise ValueError("Invalid color watcher state")
            self.matched = state["matched"]
            return
        _integer("progress", state["progress"], 0, self.spec["region"][2])
        color = state["color"]
        if color is not None:
            _rgb(color)
        if (type(state["changed_at"]) not in (int, float) or not 0 <= state["changed_at"] <= elapsed
                or type(state["lost"]) is not bool or type(state["stalled"]) is not bool
                or color != self.spec.get("color", color) or (state["progress"] and color is None)):
            raise ValueError("Invalid progress watcher state")
        self.rule["color"] = color
        self.progress, self.changed_at = state["progress"], state["changed_at"]
        self.stalled, self.lost = state["stalled"], state["lost"]

    def sample(self, elapsed, frame):
        kind = self.spec["kind"]
        if kind == "region_watcher":
            before = self.watch.report.get("change_count", 0)
            report = self.watch.sample(round(elapsed * 1000), frame)
            if report["change_count"] > before:
                self.measurements = report["changes"][-1]
                return "changed"
            return None
        if self.rule["color"] is None:
            # Auto-calibration needs a tightly cropped, partially filled, left-to-right bar.
            self.rule["color"] = _mean_color(frame[:, :1])
            if self.rule["color"] is None:
                return self.tracking_lost()
            if cv2.countNonZero(_mask(frame[:, -1:], self.rule)) >= frame.shape[0] / 2:
                self.rule["color"] = None
                return self.tracking_lost()
        mask = _mask(frame, self.rule)
        if kind == "color_watcher":
            percent = 100 * cv2.countNonZero(mask) / mask.size
            self.measurements = dict(coverage_pct=round(percent, 3))
            matched = percent >= self.spec.get("min_percent", DEFAULT_MIN_PERCENT)
            if matched != self.matched:
                self.matched = matched
                return "matched" if matched else "unmatched"
            return None

        # Ignore flashing text and detached blobs beyond the leading filled segment.
        filled = np.count_nonzero(mask, axis=0) >= mask.shape[0] / 2
        gaps = np.flatnonzero(~filled)
        width = int(gaps[0]) if gaps.size else len(filled)
        if not width:
            return self.tracking_lost()
        if self.lost:
            self.lost = False
            self.changed_at = elapsed
        # A shorter valid fill starts a new run, even after a completed bar.
        changed = width != self.progress
        if changed:
            self.progress, self.changed_at, self.stalled = width, elapsed, False
        unchanged = round((elapsed - self.changed_at) * 1000)
        self.measurements = dict(last_fill=round(width / len(filled), 5), unchanged_ms=unchanged)
        if self.progress == len(filled):
            return "completed" if changed else None
        if not self.stalled and unchanged >= self.spec.get("stall_ms", 30000):
            self.stalled = True
            return "stalled"
        return None

    def tracking_lost(self):
        self.measurements = {"tracking": False}
        if not self.lost:
            self.lost = True
            return "lost_tracking"
        return None


@dataclass(frozen=True)
class ReactionProgress:
    changes: int = 0
    pending_rule: int | None = None
    baseline: np.ndarray | None = None


class ScreenJob(DesktopJob):
    def __init__(self, name: str, args: dict, clock=time.monotonic) -> None:
        self.args, self.region = validate_screen(name, args)
        timeout = self.args.get("timeout_ms", self.args.get("duration_ms", DEFAULT_TIMEOUT_MS))
        super().__init__(name, timeout / 1000, clock)
        self.end = self.deadline
        if name == "react_to_screen":
            self.stall = self.args["stall_timeout_ms"] / 1000
            self.progress = ReactionProgress()
        self.report = {"frames_examined": 0}

    def with_capture_cost(self, result: dict) -> dict:
        if self.capture_id != result.get("frames_examined"):
            result = {**result, "frames_captured": self.capture_id}
        return super().with_capture_cost(result)

    def frame_time(self, captured_at: float) -> int | None:
        """Apply the exclusive watch deadline before rounding times for the report."""
        if self.label == "watch_region" and captured_at >= self.end:
            return None
        return round((captured_at - self.started) * 1000)

    def _request(self, send: Callable[[dict], dict], name: str, args: dict) -> dict:
        result = self.call(name, args, send)
        if result.get("cancelled"):
            self.check()  # The bridge also rejects queued requests past their deadline.
            raise InterruptedError
        if not result.get("ok"):
            raise RuntimeError(result.get("error", f"{name} failed"))
        return result

    def _frames(self, send: Callable[[dict], dict]):
        x, y, w, h = self.region
        crop = dict(monitor=self.args["monitor"], x=x, y=y, width=w, height=h)
        crop.update({k: self.args[k] for k in CAPTURE_FIELDS if k in self.args})
        interval = 1 / self.args.get("fps", DEFAULT_FPS)
        while True:
            start = self.clock()
            result = self._request(send, "screenshot_monitor", crop)
            if self.cancelled.is_set():
                raise InterruptedError
            at = self.frame_time(result["captured_at"])
            if at is None:
                return
            if (result.get("pixel_format") != "RGBA" or (result["width"], result["height"]) != (w, h)
                    or result["monitor"] != crop["monitor"] or (result["region"]["x"], result["region"]["y"]) != (x, y)):
                raise RuntimeError("Unexpected frame format or region")
            frame = np.frombuffer(result["pixels"], np.uint8).reshape(h, w, 4)
            self.report["frames_examined"] += 1
            yield at, frame
            self.cancelled.wait(min(start + interval, self.deadline) - self.clock())

    def _watch(self, send: Callable[[dict], dict]) -> None:
        watch = RegionWatch(self.args)
        try:
            for at, frame in self._frames(send):
                self.report.update(watch.sample(at, frame))
        except TimeoutError:
            if self.clock() < self.deadline:
                raise
        if self.report["frames_examined"] >= 2:
            self.report.update(ok=True, stop_reason="duration")
        else:
            self.report.update(ok=False, stop_reason="insufficient_samples",
                               error="Need at least two frames to compare; increase duration_ms")

    def _crop(self, frame: np.ndarray, region: list[int]) -> np.ndarray:
        x, y, w, h = region
        left, top = x - self.region[0], y - self.region[1]
        return frame[top:top+h, left:left+w]

    def _coverage(self, frame: np.ndarray, rule: dict) -> float:
        mask = _mask(self._crop(frame, rule["region"]), rule)
        return 100 * cv2.countNonZero(mask) / mask.size

    def reaction_sample(self, frame: np.ndarray) -> tuple[dict, list[int], bool]:
        """Return reportable percentages and the decisions made at full precision."""
        rules = self.args["rules"]
        percentages = [self._coverage(frame, rule) for rule in rules]
        report = {"rule_pct": [round(p, 3) for p in percentages]}
        success = self.args.get("success")
        if success:
            coverage = self._coverage(frame, success)
            report["success_pct"] = round(coverage, 3)
            if coverage >= success["min_percent"]:
                return report, [], True
        matches = [i for i, p in enumerate(percentages) if p >= rules[i]["min_percent"]]
        return report, matches, False

    def advance_progress(self, progress: ReactionProgress, frame: np.ndarray, matches: list[int]) -> ReactionProgress:
        """Consume at most one change per tap, using the separate signal when configured."""
        if progress.pending_rule is None:
            return progress
        if progress.baseline is not None:
            current = self._crop(frame, self.args["progress_region"])
            advanced = cv2.countNonZero(_changes(progress.baseline, current)) >= self.args["progress_pixels"]
        else:
            advanced = matches != [progress.pending_rule]
        return ReactionProgress(progress.changes + 1) if advanced else progress

    def _react(self, send: Callable[[dict], dict]) -> str:
        rules = self.args["rules"]
        success = self.args.get("success")
        region = self.args.get("progress_region")
        self.report.update(actions=0, keys=[], progress_changes=0)
        self.deadline = self.started + self.stall
        for _, frame in self._frames(send):
            self.check()
            measurements, matches, done = self.reaction_sample(frame)
            self.report.update(measurements)
            if done:
                return "success"
            at_limit = self.report["actions"] >= self.args["max_actions"]
            if not at_limit and len(matches) > 1:
                return "ambiguous"

            self.progress = self.advance_progress(self.progress, frame, matches)
            if self.progress.changes != self.report["progress_changes"]:
                self.check()
                self.report["progress_changes"] = self.progress.changes
                self.deadline = min(self.end, self.clock() + self.stall)
            if at_limit:
                if not success:
                    return "action_limit"
                continue  # Allow a delayed success signal, but never send another tap.
            if self.progress.pending_rule is not None or not matches:
                continue
            baseline = self._crop(frame, region).copy() if region else None
            self.progress = ReactionProgress(self.progress.changes, matches[0], baseline)
            key = rules[matches[0]]["press"]
            self._request(send, "press_keys", {"keys": [key]})
            self.report["keys"].append(key)
            self.report["actions"] += 1
            self.check()
            self.deadline = min(self.end, self.clock() + self.stall)

    def run_desktop(self, send: Callable[[dict], dict]) -> dict:
        try:
            if self.label == "inspect_region":
                _, frame = next(self._frames(send))
                self.report.update(inspect_frame(frame, self.args), ok=True)
            elif self.label == "react_to_screen":
                reason = self._react(send)
                self.report.update(ok=reason != "ambiguous", stop_reason=reason)
            else:
                self._watch(send)
        except InterruptedError:
            self.report.update(ok=False, cancelled=True, stop_reason="cancelled")
        except TimeoutError as exc:
            if self.label == "react_to_screen" and self.clock() >= self.deadline:
                reason = "timeout" if self.deadline == self.end else "stalled"
                if self.report["actions"] >= self.args["max_actions"]:
                    reason = "action_limit"
                self.report.update(ok=False, stop_reason=reason)
            else:
                self.report.update(ok=False, error=str(exc))
        except Exception as exc:
            self.report.update(ok=False, stop_reason="error", error=str(exc)[:512])
        self.report["elapsed_ms"] = round((self.clock() - self.started) * 1000)
        return self.with_capture_cost(self.report)
