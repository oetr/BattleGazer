"""Adaptive temporal filtering for screen-space gaze points."""

from __future__ import annotations

import math


class OneEuroGazeFilter:
    """Two-dimensional One Euro filter with a small soft dead zone."""

    def __init__(
        self,
        min_cutoff: float = 0.65,
        beta: float = 0.003,
        derivative_cutoff: float = 1.0,
        dead_zone: float = 9.0,
    ) -> None:
        if min_cutoff <= 0 or derivative_cutoff <= 0 or beta < 0 or dead_zone < 0:
            raise ValueError("Filter cutoffs must be positive and beta/dead zone non-negative")
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.derivative_cutoff = float(derivative_cutoff)
        self.dead_zone = float(dead_zone)
        self.reset()

    def reset(self) -> None:
        """Discard all prior measurements and smoothing state."""
        self._timestamp: float | None = None
        self._previous_raw: tuple[float, float] | None = None
        self._filtered: tuple[float, float] | None = None
        self._derivative = (0.0, 0.0)
        self._visible: tuple[float, float] | None = None

    @staticmethod
    def _alpha(cutoff: float, elapsed: float) -> float:
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / elapsed)

    def filter(self, point: tuple[float, float], timestamp: float) -> tuple[float, float]:
        """Filter a screen point measured at a monotonic timestamp."""
        x, y = map(float, point)
        timestamp = float(timestamp)
        if not math.isfinite(x) or not math.isfinite(y) or not math.isfinite(timestamp):
            raise ValueError("Gaze point and timestamp must be finite")

        if self._timestamp is None:
            self._timestamp = timestamp
            self._previous_raw = (x, y)
            self._filtered = (x, y)
            self._visible = (x, y)
            return self._visible

        elapsed = timestamp - self._timestamp
        if elapsed <= 0:
            return self._visible  # Ignore duplicate or out-of-order camera samples.

        assert self._previous_raw is not None and self._filtered is not None
        raw = (x, y)
        derivative_alpha = self._alpha(self.derivative_cutoff, elapsed)
        derivatives = tuple(
            (raw[axis] - self._previous_raw[axis]) / elapsed for axis in range(2)
        )
        self._derivative = tuple(
            self._derivative[axis]
            + derivative_alpha * (derivatives[axis] - self._derivative[axis])
            for axis in range(2)
        )
        cutoffs = tuple(
            self.min_cutoff + self.beta * abs(self._derivative[axis]) for axis in range(2)
        )
        self._filtered = tuple(
            self._filtered[axis]
            + self._alpha(cutoffs[axis], elapsed) * (raw[axis] - self._filtered[axis])
            for axis in range(2)
        )
        self._previous_raw = raw
        self._timestamp = timestamp

        assert self._visible is not None
        dx = self._filtered[0] - self._visible[0]
        dy = self._filtered[1] - self._visible[1]
        distance = math.hypot(dx, dy)
        if distance > self.dead_zone:
            scale = (distance - self.dead_zone) / distance
            self._visible = (self._visible[0] + scale * dx, self._visible[1] + scale * dy)
        return self._visible
