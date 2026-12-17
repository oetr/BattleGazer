"""Bounded local measurements on monitor-relative RGBA crops."""

from __future__ import annotations

from collections.abc import Callable
import re
import time

import cv2
import numpy as np

from desktop_control import DesktopJob


MAX_PIXELS = 1920 * 1080
MAX_MS = 10000
MAX_FPS = 60
MAX_CHANGES = 12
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


def validate_screen(name: str, args: dict) -> list[int]:
    """Validate the entire plan before dispatch and return its capture bounds."""
    if not isinstance(args, dict):
        raise ValueError("Expected screen arguments")
    _integer("monitor", args.get("monitor"), 0, 65535)
    region = _region(args.get("region"))
    if name == "inspect_region":
        if set(args) - {"monitor", "region", "color", "tolerance"}:
            raise ValueError("Unknown inspect_region arguments")
        if "color" in args or "tolerance" in args:
            _rgb(args.get("color"))
            _integer("tolerance", args.get("tolerance", 32), 0, 255)
    elif name == "watch_region":
        if set(args) - {"monitor", "region", "duration_ms", "fps", "min_pixels"}:
            raise ValueError("Unknown watch_region arguments")
        _integer("duration_ms", args.get("duration_ms"), 50, MAX_MS)
        _integer("fps", args.get("fps", 30), 1, MAX_FPS)
        _integer("min_pixels", args.get("min_pixels", 1), 1, region[2] * region[3])
    else:
        raise ValueError("Unknown screen action")
    return region


def _mask(frame: np.ndarray, condition: dict) -> np.ndarray:
    rgb = _rgb(condition["color"])
    tolerance = condition.get("tolerance", 32)
    return cv2.inRange(frame, (*[c - tolerance for c in rgb], 0), (*[c + tolerance for c in rgb], 255))


def _changes(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    # Ignore alpha and small rendering noise; compare to the last significant state.
    return cv2.bitwise_not(cv2.inRange(cv2.absdiff(before, after), (0, 0, 0, 0), (15, 15, 15, 255)))


def _mean_color(frame: np.ndarray, mask=None) -> str:
    return "#" + bytes(round(v) for v in cv2.mean(frame, mask=mask)[:3]).hex()


def _inspect(frame: np.ndarray, args: dict) -> dict:
    # Pack the RGB bytes for exact counts without sorting three-column rows.
    colors, counts = np.unique(frame.view("<u4") & 0xffffff, return_counts=True)
    dominant = [{"color": "#" + int(colors[i]).to_bytes(3, "little").hex(), "pixels": int(counts[i])}
                for i in counts.argsort()[:-4:-1]]
    result = {"dominant": dominant, "mean_color": _mean_color(frame),
              "brightness": round(cv2.mean(cv2.cvtColor(frame, cv2.COLOR_RGBA2GRAY))[0], 2)}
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


class ScreenJob(DesktopJob):
    def __init__(self, name: str, args: dict, clock=time.monotonic) -> None:
        self.region = validate_screen(name, args)
        self.args = args
        super().__init__(name, args.get("duration_ms", 5000) / 1000, clock)
        self.report = {"frames_examined": 0}

    def _frames(self, send: Callable[[dict], dict]):
        x, y, w, h = self.region
        crop = dict(monitor=self.args["monitor"], x=x, y=y, width=w, height=h)
        interval = 1 / self.args.get("fps", 30)
        while True:
            start = self.clock()
            result = self.call("screenshot_monitor", crop, send)
            if result.get("cancelled"):
                raise InterruptedError
            if not result.get("ok"):
                raise RuntimeError(result.get("error", "Capture failed"))
            if (result.get("pixel_format") != "RGBA" or (result["width"], result["height"]) != (w, h)
                    or result["monitor"] != crop["monitor"] or (result["region"]["x"], result["region"]["y"]) != (x, y)):
                raise RuntimeError("Unexpected frame format or region")
            frame = np.frombuffer(result["pixels"], np.uint8).reshape(h, w, 4)
            self.report["frames_examined"] += 1
            yield round((result["captured_at"] - self.started) * 1000), frame
            self.cancelled.wait(min(start + interval, self.deadline) - self.clock())

    def _watch(self, send: Callable[[dict], dict]) -> None:
        frames = self._frames(send)
        at, previous = next(frames)
        events = []
        self.report.update(initial_ms=at, initial_mean=_mean_color(previous), change_count=0, changes=events)
        for at, current in frames:
            mask = _changes(previous, current)
            count = cv2.countNonZero(mask)
            if count < self.args.get("min_pixels", 1):
                continue
            x, y, w, h = cv2.boundingRect(mask)
            self.report["change_count"] += 1
            if len(events) == MAX_CHANGES:
                events.pop()  # Preserve the beginning of the sequence and the latest transition.
            events.append({"ms": at, "bounds": [self.region[0] + x, self.region[1] + y, w, h],
                           "pixels": count, "from_mean": _mean_color(previous, mask),
                           "to_mean": _mean_color(current, mask)})
            previous = current

    def run_desktop(self, send: Callable[[dict], dict]) -> dict:
        try:
            if self.label == "inspect_region":
                _, frame = next(self._frames(send))
                self.report.update(_inspect(frame, self.args), ok=True)
            else:
                self._watch(send)
        except InterruptedError:
            self.report.update(ok=False, cancelled=True)
        except TimeoutError as exc:
            if self.label == "watch_region" and self.report["frames_examined"]:
                self.report.update(ok=True, stop_reason="duration")
            else:
                self.report.update(ok=False, error=str(exc))
        except Exception as exc:
            self.report.update(ok=False, error=str(exc)[:512])
        self.report["elapsed_ms"] = round((self.clock() - self.started) * 1000)
        return self.with_capture_cost(self.report)
