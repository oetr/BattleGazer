from __future__ import annotations

import math
import random
import unittest

from gaze_filter import OneEuroGazeFilter


class OneEuroGazeFilterTests(unittest.TestCase):
    def test_stationary_measurement_noise_is_substantially_smoothed(self) -> None:
        rng = random.Random(42)
        gaze_filter = OneEuroGazeFilter()
        raw = []
        filtered = []
        for frame in range(600):
            noise_x = rng.uniform(-12, 12)
            noise_y = rng.uniform(-12, 12)
            point = (900 + noise_x, 500 + noise_y)
            output = gaze_filter.filter(point, frame / 30)
            if frame >= 60:
                raw.append(point)
                filtered.append(output)

        def rms_distance(points: list[tuple[float, float]]) -> float:
            return math.sqrt(sum(
                (x - 900) ** 2 + (y - 500) ** 2 for x, y in points
            ) / (2 * len(points)))

        self.assertLess(rms_distance(filtered), rms_distance(raw) * 0.65)

    def test_large_gaze_shift_reaches_new_location_promptly(self) -> None:
        gaze_filter = OneEuroGazeFilter()
        gaze_filter.filter((200, 150), 10.0)
        for frame in range(1, 16):
            output = gaze_filter.filter((1000, 650), 10.0 + frame / 30)

        self.assertLess(math.dist(output, (1000, 650)), 35)

    def test_slow_sustained_movement_eventually_moves_the_marker(self) -> None:
        gaze_filter = OneEuroGazeFilter()
        gaze_filter.filter((300, 400), 0.0)
        for frame in range(1, 301):
            target = (300 + frame * 0.6, 400 + frame * 0.3)
            output = gaze_filter.filter(target, frame / 30)

        self.assertGreater(output[0], 450)
        self.assertGreater(output[1], 475)
        self.assertLess(math.dist(output, target), 20)

    def test_irregular_frame_intervals_remain_finite_and_track(self) -> None:
        gaze_filter = OneEuroGazeFilter()
        gaze_filter.filter((0, 0), 5.0)
        timestamp = 5.0
        output = (0.0, 0.0)
        for interval in (0.012, 0.047, 0.021, 0.083, 0.016, 0.039) * 12:
            timestamp += interval
            target = (timestamp * 70, timestamp * 35)
            output = gaze_filter.filter(target, timestamp)
            self.assertTrue(all(math.isfinite(value) for value in output))

        self.assertGreater(output[0], 20)
        self.assertGreater(output[1], 10)

    def test_reset_discards_stale_position_and_timestamp(self) -> None:
        gaze_filter = OneEuroGazeFilter()
        gaze_filter.filter((100, 200), 40.0)
        gaze_filter.filter((900, 800), 40.1)
        gaze_filter.reset()

        self.assertEqual(gaze_filter.filter((25, 75), 1.0), (25.0, 75.0))


if __name__ == "__main__":
    unittest.main()
