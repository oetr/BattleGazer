import json
import unittest

import numpy as np

from screen_tools import ScreenJob


class ScreenTests(unittest.TestCase):
    def setUp(self):
        self.now = 0.0
        self.blank = np.full((4, 6, 4), [0, 0, 0, 255], np.uint8)
        self.lit = self.blank.copy()
        self.lit[1:3, 1:4, :3] = [240, 16, 0]
        self.lit[0, 5, :3] = [255, 0, 0]
        self.crop = dict(monitor=2, region=[35, 18, 6, 4])
        self.taps = []
        self.rules = [dict(region=[35, 18, 4, 4], color="red", press="x"),
                      dict(region=[39, 18, 2, 4], color="blue", press="right")]
        self.reaction = dict(monitor=2, rules=self.rules, fps=8, max_actions=4, stall_timeout_ms=500)

    def run_frames(self, name, args, frames, **capture):
        args = {**args, **capture}
        job = ScreenJob(name, args, clock=lambda: self.now)
        frames = iter(frames)

        def wait(seconds):
            self.now += max(0, seconds)

        def send(request):
            if request["command"] == "keys":
                self.assertEqual(request, dict(command="keys", keys=[request["keys"][0]], duration=0, action="press"))
                self.taps.extend(request["keys"])
                return {"ok": True}
            self.assertEqual(request, dict(command="screenshot_monitor", monitor=2, x=35, y=18,
                                           width=6, height=4, **(capture or {"mode": "desktop"})))
            return dict(ok=True, monitor=2, region=dict(x=35, y=18), width=6, height=4,
                        captured_at=self.now, pixel_format="RGBA", pixels=next(frames).tobytes())

        job.cancelled.wait = wait
        result = job.run_desktop(send)
        self.assertNotIn("error", result, result)
        if name != "react_to_screen":
            self.assertTrue(result["ok"], result)
        return json.loads(json.dumps(result))

    def test_exact_colors_and_tolerant_components_in_monitor_coordinates(self):
        result = self.run_frames("inspect_region", dict(self.crop, color="#ff0000", tolerance=16), [self.lit])
        self.assertEqual(result["dominant"], [{"color": "#000000", "pixels": 17},
                                               {"color": "#f01000", "pixels": 6},
                                               {"color": "#ff0000", "pixels": 1}])
        self.assertEqual(result["matched_pixels"], 7)
        self.assertEqual(result["coverage_pct"], 29.1667)
        self.assertEqual(result["component_count"], 2)
        self.assertEqual(result["largest"][0], dict(bounds=[36, 19, 3, 2], center=[37, 19.5], pixels=6))
        self.assertEqual(result["screenshot_pixels"], 24)

    def test_transparent_pixels_are_not_black_but_black_ink_is_a_change(self):
        empty = np.zeros_like(self.blank)
        ink = empty.copy()
        ink[1, 2, 3] = 255
        options = dict(layers=["annotations"], color_mode="original")
        inspected = self.run_frames("inspect_region", dict(self.crop, color="black"), [ink], **options)
        self.assertEqual(inspected["matched_pixels"], 1)
        self.assertEqual(inspected["dominant"], [dict(color="#000000", pixels=1)])
        watched = self.run_frames("watch_region", dict(self.crop, duration_ms=200, fps=10), [empty, ink], **options)
        self.assertEqual(watched["changes"], [dict(ms=100, pixels=1, bounds=[37, 19, 1, 1],
                                                    from_mean=None, to_mean="#000000")])

    def test_watch_locates_flash_and_return_without_reporting_noise(self):
        noise = self.blank.copy()
        noise[0, 0, 2] = 15
        noise[2, 0, 2] = 200
        result = self.run_frames("watch_region", dict(self.crop, duration_ms=500, fps=10, min_pixels=2),
                                 [self.blank, noise, self.lit, self.lit, self.blank])
        self.assertEqual(result["changes"], [
            dict(ms=200, bounds=[36, 18, 5, 3], pixels=7, from_mean="#000000", to_mean="#f20e00"),
            dict(ms=400, bounds=[36, 18, 5, 3], pixels=7, from_mean="#f20e00", to_mean="#000000")])
        self.assertEqual((result["elapsed_ms"], result["frames_examined"], result["screenshot_pixels"]),
                         (500, 5, 120))

    def test_sampling_interval_must_fit_strictly_inside_each_window(self):
        for ms in (100, 200):
            with self.subTest(ms=ms), self.assertRaises(ValueError):
                ScreenJob("watch_region", dict(self.crop, duration_ms=ms, fps=5))
            with self.subTest(ms=ms), self.assertRaises(ValueError):
                ScreenJob("react_to_screen", dict(self.reaction, stall_timeout_ms=ms, fps=5))
        result = self.run_frames("watch_region", dict(self.crop, duration_ms=201, fps=5), [self.blank] * 2)
        self.assertEqual((result["frames_examined"], result["change_count"]), (2, 0))

    def test_slow_first_capture_is_not_a_successful_watch(self):
        job = ScreenJob("watch_region", dict(self.crop, duration_ms=100), clock=lambda: self.now)

        def delayed_capture(request):
            self.now += 0.15
            return dict(ok=True, monitor=2, region=dict(x=35, y=18), width=6, height=4,
                        captured_at=self.now, pixel_format="RGBA", pixels=self.blank.tobytes())

        result = job.run_desktop(delayed_capture)
        self.assertFalse(result["ok"])
        self.assertEqual(result["stop_reason"], "insufficient_samples")
        self.assertEqual((result["frames_examined"], result["frames_captured"], result["screenshot_pixels"]), (0, 1, 24))

    def test_watch_uses_unrounded_capture_time_not_delivery_time(self):
        def capture(request):
            first = job.capture_id == 0
            if not first:
                self.now = 0.070  # Delivery is late even when the grab was in time.
            return dict(ok=True, monitor=2, region=dict(x=35, y=18), width=6, height=4,
                        captured_at=0 if first else second, pixel_format="RGBA",
                        pixels=(self.blank if first else self.lit).tobytes())

        def wait(seconds):
            self.now += max(0, seconds)

        for second, in_time in ((0.0599, True), (0.060, False), (0.065, False)):
            with self.subTest(second=second):
                self.now = 0
                job = ScreenJob("watch_region", dict(self.crop, duration_ms=60, fps=20), clock=lambda: self.now)
                job.cancelled.wait = wait
                result = job.run_desktop(capture)
                self.assertEqual(result["ok"], in_time)
                self.assertEqual(result["stop_reason"], "duration" if in_time else "insufficient_samples")
                self.assertEqual((result["frames_examined"], result["change_count"]), (2, 1) if in_time else (1, 0))
                self.assertEqual(result["screenshot_pixels"], 48)
                if not in_time:
                    self.assertEqual(result["frames_captured"], 2)
                    self.assertEqual(result["changes"], [])

    def test_busy_watch_retains_total_and_last_change_in_bounded_report(self):
        result = self.run_frames("watch_region", dict(self.crop, duration_ms=1000, fps=32),
                                 [self.blank, self.lit] * 16)
        self.assertEqual(result["change_count"], 31)
        self.assertLessEqual(len(result["changes"]), 12)
        self.assertEqual(result["changes"][-1]["ms"], 969)

    def test_repeated_cue_requires_progress_and_success_preempts_input(self):
        progress = self.lit.copy()
        progress[3, 5, :3] = 100
        done = progress.copy()
        done[3, 5, :3] = 255
        args = dict(self.reaction, progress_region=[40, 21, 1, 1], max_actions=2,
                    success=dict(color="white", region=[40, 21, 1, 1]))
        result = self.run_frames("react_to_screen", args, [self.lit, self.lit, progress, progress, done])
        self.assertEqual(self.taps, ["x", "x"])
        self.assertEqual((result["ok"], result["stop_reason"], result["frames_examined"]), (True, "success", 5))
        self.assertEqual((result["progress_changes"], result["actions"], result["elapsed_ms"]), (1, 2, 500))

    def test_stale_cue_stalls_and_unrelated_changes_do_not_rearm(self):
        other = self.blank.copy()
        other[0:2, 5, 2] = 255
        args = dict(self.reaction, progress_region=[35, 18, 1, 1])
        result = self.run_frames("react_to_screen", args, [self.lit, other, self.lit, other])
        self.assertEqual((self.taps, result["stop_reason"], result["elapsed_ms"]), (["x"], "stalled", 500))
        self.assertFalse(result["ok"])

    def test_ambiguous_match_never_sends_input(self):
        both = self.lit.copy()
        both[:, 4, 2] = 255
        result = self.run_frames("react_to_screen", self.reaction, [both])
        self.assertEqual((self.taps, result["stop_reason"]), ([], "ambiguous"))

    def test_cue_edges_allow_taps_but_action_limit_is_not_success(self):
        result = self.run_frames("react_to_screen", dict(self.reaction, max_actions=2),
                                 [self.lit, self.lit, self.blank, self.lit, self.lit])
        self.assertEqual((self.taps, result["stop_reason"], result["frames_examined"]),
                         (["x", "x"], "action_limit", 5))

    def test_fresh_feedback_cannot_extend_the_fixed_deadline(self):
        args = dict(self.reaction, timeout_ms=625, stall_timeout_ms=300)
        result = self.run_frames("react_to_screen", args, [self.lit, self.blank] * 3)
        self.assertEqual((self.taps, result["stop_reason"], result["elapsed_ms"]), (["x"] * 3, "timeout", 625))

    def test_reject_entire_reaction_before_any_input(self):
        for extra in (dict(max_actions=True), dict(stall_timeout_ms=5000), dict(progress_pixels=2),
                      dict(layers=["invalid"]), dict(mode="combined", layers=["desktop"]), dict(color_mode="blue"),
                      dict(rules=self.rules + [dict(self.rules[0], press=["ctrl", "z"])]),
                      dict(rules=[dict(self.rules[0], min_percent=0)]), dict(success=self.rules[0]),
                      dict(success=dict(region=[8000, 9000, 10, 10], color="red"))):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                ScreenJob("react_to_screen", {**self.reaction, **extra})

    def test_invalid_visual_requests_are_rejected_before_sampling(self):
        for extra in (dict(monitor=False), dict(region=[0, 0, 1920, 3000]), dict(region=[1, 0, 0, 1]),
                      dict(duration_ms=10001), dict(fps=61), dict(min_pixels=True), dict(command="keys")):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                ScreenJob("watch_region", {**self.crop, "duration_ms": 100, **extra})
        with self.assertRaises(ValueError):
            ScreenJob("inspect_region", dict(self.crop, color="#abc"))
