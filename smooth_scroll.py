from __future__ import annotations

from collections.abc import Callable
from math import trunc


PIXELS_PER_DETENT = 120


class ScrollOutput:
    def __init__(self, fallback: Callable[[int, int], None]) -> None:
        self._fallback = fallback
        self._device = None
        self._codes = None
        self._total_x = self._total_y = 0
        self._sent_x = self._sent_y = 0
        self._remainder_x = self._remainder_y = 0
        try:
            from evdev import UInput, ecodes

            self._device = UInput({
                ecodes.EV_KEY: [ecodes.BTN_LEFT, ecodes.BTN_RIGHT],
                ecodes.EV_REL: [ecodes.REL_X, ecodes.REL_Y, ecodes.REL_HWHEEL,
                                ecodes.REL_WHEEL, ecodes.REL_HWHEEL_HI_RES,
                                ecodes.REL_WHEEL_HI_RES],
            }, name="BattleGazer Smooth Scroll")
            self._codes = ecodes
        except (AttributeError, ImportError, OSError, RuntimeError, ValueError):
            self._device = self._codes = None

    @property
    def high_resolution(self) -> bool:
        return self._device is not None

    def emit(self, dx: int, dy: int) -> None:
        if self._device is not None:
            self._total_x += dx
            self._total_y += dy
            steps_x = trunc(self._total_x / PIXELS_PER_DETENT) - self._sent_x
            steps_y = trunc(self._total_y / PIXELS_PER_DETENT) - self._sent_y
            try:
                codes = self._codes
                if dx:
                    self._device.write(codes.EV_REL, codes.REL_HWHEEL_HI_RES, dx)
                if dy:
                    self._device.write(codes.EV_REL, codes.REL_WHEEL_HI_RES, dy)
                if steps_x:
                    self._device.write(codes.EV_REL, codes.REL_HWHEEL, steps_x)
                if steps_y:
                    self._device.write(codes.EV_REL, codes.REL_WHEEL, steps_y)
                self._device.syn()
                self._sent_x += steps_x
                self._sent_y += steps_y
                return
            except OSError:
                self.close()
                self._remainder_x = self._total_x - self._sent_x * PIXELS_PER_DETENT
                self._remainder_y = self._total_y - self._sent_y * PIXELS_PER_DETENT
                dx = dy = 0

        self._remainder_x += dx
        self._remainder_y += dy
        steps_x = trunc(self._remainder_x / PIXELS_PER_DETENT)
        steps_y = trunc(self._remainder_y / PIXELS_PER_DETENT)
        self._remainder_x -= steps_x * PIXELS_PER_DETENT
        self._remainder_y -= steps_y * PIXELS_PER_DETENT
        if steps_x or steps_y:
            self._fallback(steps_x, steps_y)

    def close(self) -> None:
        if self._device is not None:
            self._device.close()
            self._device = self._codes = None
