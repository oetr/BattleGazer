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

    def run_frames(self, name, args, frames):
        job = ScreenJob(name, args, clock=lambda: self.now)
        frames = iter(frames)

        def wait(seconds):
            self.now += max(0, seconds)

        def send(request):
            self.assertEqual(request, dict(command="screenshot_monitor", monitor=2, x=35, y=18,
                                           width=6, height=4, mode="desktop"))
            return dict(ok=True, monitor=2, region=dict(x=35, y=18), width=6, height=4,
                        captured_at=self.now, pixel_format="RGBA", pixels=next(frames).tobytes())

        job.cancelled.wait = wait
        result = job.run_desktop(send)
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

    def test_busy_watch_retains_total_and_last_change_in_bounded_report(self):
        result = self.run_frames("watch_region", dict(self.crop, duration_ms=1000, fps=32),
                                 [self.blank, self.lit] * 16)
        self.assertEqual(result["change_count"], 31)
        self.assertLessEqual(len(result["changes"]), 12)
        self.assertEqual(result["changes"][-1]["ms"], 969)

    def test_invalid_visual_requests_are_rejected_before_sampling(self):
        for extra in (dict(monitor=False), dict(region=[0, 0, 1920, 3000]), dict(region=[1, 0, 0, 1]),
                      dict(duration_ms=10001), dict(fps=61), dict(min_pixels=True), dict(command="keys")):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                ScreenJob("watch_region", {**self.crop, "duration_ms": 100, **extra})
        with self.assertRaises(ValueError):
            ScreenJob("inspect_region", dict(self.crop, color="#abc"))
