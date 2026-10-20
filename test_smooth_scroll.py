import sys
import types
import unittest
from unittest.mock import patch

from smooth_scroll import ScrollOutput


class ScrollOutputTests(unittest.TestCase):
    def test_fallback_turns_accumulated_distance_into_wheel_steps(self):
        calls = []
        with patch.dict(sys.modules, {"evdev": None}):
            output = ScrollOutput(lambda x, y: calls.append((x, y)))

        output.emit(0, 70)
        self.assertEqual(calls, [])
        output.emit(0, 60)
        self.assertEqual(calls, [(0, 1)])
        output.emit(0, -160)
        self.assertEqual(calls, [(0, 1), (0, -1)])

    def test_high_resolution_backend_preserves_small_increments(self):
        codes = types.SimpleNamespace(
            EV_REL=2, REL_HWHEEL=6, REL_WHEEL=8,
            REL_HWHEEL_HI_RES=12, REL_WHEEL_HI_RES=11,
        )
        devices = []

        class Device:
            def __init__(self, *args, **kwargs):
                self.events = []
                devices.append(self)

            def write(self, kind, code, value):
                self.events.append((kind, code, value))

            def syn(self):
                pass

            def close(self):
                pass

        evdev = types.SimpleNamespace(UInput=Device, ecodes=codes)
        with patch.dict(sys.modules, {"evdev": evdev}):
            output = ScrollOutput(lambda x, y: self.fail("unexpected fallback"))
        output.emit(0, 1)
        self.assertTrue(output.high_resolution)
        self.assertIn((codes.EV_REL, codes.REL_WHEEL_HI_RES, 1), devices[0].events)
        output.close()


if __name__ == "__main__":
    unittest.main()
