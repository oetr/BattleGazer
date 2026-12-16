import sys
import types
import unittest
from unittest.mock import Mock, call, patch

from smooth_scroll import MouseOutput


class MouseOutputTests(unittest.TestCase):
    def setUp(self):
        self.codes = types.SimpleNamespace(
            EV_KEY=1, BTN_LEFT=272, BTN_RIGHT=273, REL_X=0, REL_Y=1,
            EV_REL=2, REL_HWHEEL=6, REL_WHEEL=8,
            REL_HWHEEL_HI_RES=12, REL_WHEEL_HI_RES=11,
        )
        self.device = Mock()
        self.evdev = types.SimpleNamespace(UInput=Mock(return_value=self.device), ecodes=self.codes)
        self.fallback = Mock()

    def output(self):
        with patch.dict(sys.modules, {"evdev": self.evdev}):
            return MouseOutput(self.fallback)

    def test_fallback_turns_accumulated_distance_into_wheel_steps(self):
        with patch.dict(sys.modules, {"evdev": None}):
            output = MouseOutput(self.fallback)

        with self.assertRaisesRegex(RuntimeError, "uinput"):
            output.move_relative(0, -5)
        output.scroll(0, 70)
        self.fallback.assert_not_called()
        output.scroll(0, 60)
        self.fallback.assert_called_once_with(0, 1)
        output.scroll(0, -160)
        self.assertEqual(self.fallback.call_args_list, [call(0, 1), call(0, -1)])

    def test_high_resolution_backend_preserves_small_increments(self):
        output = self.output()
        output.scroll(0, 1)
        self.assertTrue(output.high_resolution)
        self.device.write.assert_called_once_with(self.codes.EV_REL, self.codes.REL_WHEEL_HI_RES, 1)
        self.fallback.assert_not_called()
        output.close()

    def test_device_failure_switches_to_fallback_without_double_counting(self):
        output = self.output()
        self.device.write.side_effect = OSError("device unavailable")
        output.scroll(0, 70)
        self.fallback.assert_not_called()
        output.scroll(0, 60)
        output.scroll(0, 50)
        self.fallback.assert_called_once_with(0, 1)

    def test_motion_uses_signed_axes_and_one_sync_per_packet(self):
        output = self.output()
        codes = self.codes
        axes = self.evdev.UInput.call_args.args[0][codes.EV_REL]
        self.assertTrue({codes.REL_X, codes.REL_Y}.issubset(axes))
        output.move_relative(0, -5)
        output.move_relative(-10, 5)
        self.assertEqual(self.device.method_calls, [
            call.write(codes.EV_REL, codes.REL_Y, -5), call.syn(),
            call.write(codes.EV_REL, codes.REL_X, -10),
            call.write(codes.EV_REL, codes.REL_Y, 5), call.syn(),
        ])
        self.fallback.assert_not_called()

    def test_failed_motion_is_not_replayed_and_preserves_partial_scroll(self):
        output = self.output()
        output.scroll(0, 170)
        self.device.syn.side_effect = OSError("device lost")
        with self.assertRaisesRegex(RuntimeError, "device lost"):
            output.move_relative(120, 0)
        self.device.close.assert_called_once()
        self.fallback.assert_not_called()
        output.scroll(0, 70)
        self.fallback.assert_called_once_with(0, 1)


if __name__ == "__main__":
    unittest.main()
