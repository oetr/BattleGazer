#!/usr/local/bin/python3
"""Calibrate and evaluate webcam-based screen gaze."""

from __future__ import annotations

import argparse
import glob
import json
import os
import random
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import Ridge


PROFILE_VERSION = 2
FEATURE_COUNT = 11
MODEL_ALPHA = 0.01
DUAL_CAMERA_FEATURE_COUNT = FEATURE_COUNT * 2


@dataclass(frozen=True)
class CalibrationProfile:
    features: dict[str, list[list[float]]]
    targets: list[list[float]]
    camera_sizes: dict[str, tuple[int, int]]
    screen_geometries: list[tuple[int, int, int, int]]

    def arrays(self) -> tuple[np.ndarray, np.ndarray]:
        if len(self.features) != 2 or set(self.features) != set(self.camera_sizes):
            raise ValueError("Calibration profile must include both identified cameras")
        camera_features = [np.asarray(self.features[key], dtype=np.float64) for key in sorted(self.features)]
        features = np.concatenate(camera_features, axis=1)
        targets = np.asarray(self.targets, dtype=np.float64)
        if features.ndim != 2 or features.shape[1] != DUAL_CAMERA_FEATURE_COUNT:
            raise ValueError("Calibration features have an unsupported shape")
        if targets.shape != (len(features), 2) or len(features) < 3:
            raise ValueError("Calibration profile needs at least three feature/target pairs")
        if not np.isfinite(features).all() or not np.isfinite(targets).all():
            raise ValueError("Calibration profile contains non-finite values")
        return features, targets

    def validate(self) -> None:
        if any(len(size) != 2 or min(size) <= 0 for size in self.camera_sizes.values()):
            raise ValueError("Invalid camera resolutions in calibration profile")
        if not self.screen_geometries or any(
            len(geometry) != 4 or min(geometry[2:]) <= 0 for geometry in self.screen_geometries
        ):
            raise ValueError("Invalid display geometry in calibration profile")
        self.arrays()


class GazeModel:
    def __init__(self, feature_count: int = FEATURE_COUNT) -> None:
        self.feature_count = feature_count
        self._model = make_pipeline(
            PolynomialFeatures(degree=2, include_bias=False),
            StandardScaler(),
            Ridge(alpha=MODEL_ALPHA),
        )

    def fit(self, features: Sequence[Sequence[float]], targets: Sequence[Sequence[float]]) -> None:
        x = np.asarray(features, dtype=np.float64)
        y = np.asarray(targets, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != self.feature_count:
            raise ValueError(f"Expected an (n, {self.feature_count}) feature matrix")
        if y.shape != (len(x), 2) or len(x) < 3:
            raise ValueError("Expected at least three paired screen-coordinate targets")
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("Training data contains non-finite values")
        self._model.fit(x, y)

    def predict(self, features: Sequence[float]) -> tuple[float, float]:
        row = np.asarray(features, dtype=np.float64)
        if row.shape != (self.feature_count,) or not np.isfinite(row).all():
            raise ValueError(f"Expected {self.feature_count} finite gaze features")
        prediction = self._model.predict(row.reshape(1, -1))[0]
        return float(prediction[0]), float(prediction[1])


def save_profile(path: Path, profile: CalibrationProfile) -> None:
    profile.validate()
    payload = {
        "version": PROFILE_VERSION,
        "camera_sizes": {key: list(size) for key, size in profile.camera_sizes.items()},
        "screen_geometries": [list(geometry) for geometry in profile.screen_geometries],
        "features": profile.features,
        "targets": profile.targets,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False
        ) as temporary:
            temporary_path = temporary.name
            json.dump(payload, temporary, separators=(",", ":"))
            temporary.write("\n")
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and os.path.exists(temporary_path):
            os.unlink(temporary_path)


def load_profile(path: Path) -> CalibrationProfile:
    with path.open(encoding="utf-8") as source:
        payload = json.load(source)
    if payload.get("version") != PROFILE_VERSION:
        raise ValueError("Unsupported or missing calibration profile version")
    profile = CalibrationProfile(
        features=payload["features"],
        targets=payload["targets"],
        camera_sizes={key: tuple(size) for key, size in payload["camera_sizes"].items()},
        screen_geometries=[tuple(geometry) for geometry in payload["screen_geometries"]],
    )
    profile.validate()
    return profile


def validation_summary(
    targets: Sequence[Sequence[float]],
    predictions: Sequence[Sequence[float]],
    screen_size: tuple[int, int],
    screen_origin: tuple[int, int] = (0, 0),
) -> dict[str, float]:
    actual = np.asarray(targets, dtype=np.float64)
    estimated = np.asarray(predictions, dtype=np.float64)
    if actual.ndim != 2 or actual.shape[1] != 2 or estimated.shape != actual.shape or len(actual) == 0:
        raise ValueError("Expected matching, non-empty arrays of screen coordinates")
    if not np.isfinite(actual).all() or not np.isfinite(estimated).all():
        raise ValueError("Validation data contains non-finite values")
    width, height = screen_size
    if width <= 0 or height <= 0:
        raise ValueError("Screen dimensions must be positive")
    errors = np.linalg.norm(actual - estimated, axis=1)
    result = {"median_error": float(np.median(errors)), "p90_error": float(np.percentile(errors, 90))}
    origin_x, origin_y = screen_origin
    for area in (0.1, 0.2, 0.3):
        covered = []
        for target, prediction in zip(actual, estimated):
            x, y, crop_width, crop_height = crop_geometry(
                (prediction[0] - origin_x, prediction[1] - origin_y), (width, height), area
            )
            target_x, target_y = target - (origin_x, origin_y)
            covered.append(x <= target_x <= x + crop_width and y <= target_y <= y + crop_height)
        result[f"crop_{int(area * 100)}"] = float(np.mean(covered))
    return result


def extract_gaze_features(
    landmarks: Sequence[object], transformation: Sequence[Sequence[float]], frame_size: tuple[int, int]
) -> np.ndarray | None:
    points = np.asarray(
        [(point.x, point.y) if hasattr(point, "x") else point[:2] for point in landmarks],
        dtype=np.float64,
    )
    matrix_data = transformation.data if hasattr(transformation, "data") else transformation
    matrix = np.asarray(matrix_data, dtype=np.float64)
    if matrix.size == 16:
        matrix = matrix.reshape(4, 4)
    if points.shape[0] < 478 or matrix.shape != (4, 4) or min(frame_size) <= 0:
        return None
    if not np.isfinite(points).all() or not np.isfinite(matrix).all():
        return None
    if abs(float(np.linalg.det(matrix[:3, :3]))) < 1e-8:
        return None

    features: list[float] = []
    frame_width, frame_height = frame_size
    for first, second, upper, lower, iris_start in (
        (33, 133, 159, 145, 468),
        (362, 263, 386, 374, 473),
    ):
        corner_a, corner_b = points[[first, second]] * (frame_width, frame_height)
        eye_width = float(np.linalg.norm(corner_b - corner_a))
        horizontal_width = float(abs(corner_b[0] - corner_a[0]))
        if eye_width < 1e-4 or horizontal_width < 1e-4:
            return None
        iris_center = points[iris_start : iris_start + 5].mean(axis=0) * (frame_width, frame_height)
        features.extend(
            (
                float((iris_center[0] - corner_a[0]) / (corner_b[0] - corner_a[0])),
                float((iris_center[1] - (corner_a[1] + corner_b[1]) / 2) / eye_width),
            )
        )
        openness = float(abs(points[upper, 1] - points[lower, 1]) * frame_height / eye_width)
        if openness < 0.08:
            return None
        features.append(openness)

    low = points[:, :2].min(axis=0)
    high = points[:, :2].max(axis=0)
    features.extend((float(low[0] + high[0] - 1), float(low[1] + high[1] - 1)))

    rotation = matrix[:3, :3]
    singular = np.hypot(rotation[0, 0], rotation[1, 0]) < 1e-6
    if not singular:
        roll = np.arctan2(rotation[2, 1], rotation[2, 2])
        pitch = np.arctan2(-rotation[2, 0], np.hypot(rotation[0, 0], rotation[1, 0]))
        yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
    else:
        roll = np.arctan2(-rotation[1, 2], rotation[1, 1])
        pitch = np.arctan2(-rotation[2, 0], np.hypot(rotation[0, 0], rotation[1, 0]))
        yaw = 0.0
    features.extend(float(np.clip(angle / (np.pi / 4), -1, 1)) for angle in (yaw, pitch, roll))
    result = np.asarray(features, dtype=np.float64)
    if result.shape != (FEATURE_COUNT,) or not np.isfinite(result).all():
        return None
    return result


class GazeFilter:
    def __init__(self, alpha: float = 0.35) -> None:
        if not 0 < alpha <= 1:
            raise ValueError("Filter alpha must be in (0, 1]")
        self.alpha = alpha
        self._value: np.ndarray | None = None

    def update(self, point: Sequence[float]) -> tuple[float, float]:
        value = np.asarray(point, dtype=np.float64)
        if value.shape != (2,) or not np.isfinite(value).all():
            raise ValueError("Expected two finite gaze coordinates")
        if self._value is None:
            self._value = value.copy()
        else:
            self._value += self.alpha * (value - self._value)
        return float(self._value[0]), float(self._value[1])

    def reset(self) -> None:
        self._value = None

    @property
    def value(self) -> tuple[float, float] | None:
        if self._value is None:
            return None
        return float(self._value[0]), float(self._value[1])


def crop_geometry(
    point: Sequence[float], screen_size: tuple[int, int], area: float = 0.2
) -> tuple[int, int, int, int]:
    x, y = (float(value) for value in point)
    screen_width, screen_height = screen_size
    if screen_width <= 0 or screen_height <= 0 or not 0 < area <= 1:
        raise ValueError("Invalid screen size or crop area")
    width = min(screen_width, int(round(screen_width * np.sqrt(area))))
    height = min(screen_height, int(round(screen_height * np.sqrt(area))))
    left = int(round(x - width / 2))
    top = int(round(y - height / 2))
    left = max(0, min(screen_width - width, left))
    top = max(0, min(screen_height - height, top))
    return left, top, width, height


def screen_point(
    fraction: Sequence[float], geometry: tuple[int, int, int, int]
) -> tuple[float, float]:
    origin_x, origin_y, width, height = geometry
    if len(fraction) != 2 or width <= 0 or height <= 0:
        raise ValueError("Invalid normalized point or screen geometry")
    return origin_x + fraction[0] * width, origin_y + fraction[1] * height


def average_predictions(model: GazeModel, samples: Sequence[Sequence[Sequence[float]]]) -> np.ndarray:
    if not samples or any(not group for group in samples):
        raise ValueError("Each validation target needs gaze samples")
    return np.asarray(
        [np.mean([model.predict(sample) for sample in group], axis=0) for group in samples],
        dtype=np.float64,
    )


def calibration_targets(grid_size: int, seed: int, validation: bool = False) -> list[tuple[float, float]]:
    if grid_size < 2:
        raise ValueError("Calibration grid must have at least two rows and columns")
    start, stop = (0.12, 0.88) if not validation else (0.12 + 0.76 / (2 * grid_size), 0.88 - 0.76 / (2 * grid_size))
    positions = np.linspace(start, stop, grid_size)
    targets = [(float(x), float(y)) for y in positions for x in positions]
    np.random.default_rng(seed).shuffle(targets)
    return targets


def discover_cameras() -> list[tuple[str, str]]:
    devices: list[tuple[str, str]] = []
    for path in sorted(glob.glob("/dev/v4l/by-id/*video-index0")):
        name = Path(path).name
        if "C920" in name:
            serial = name.rsplit("_", 1)[-1].split("-video-index", 1)[0]
            devices.append((serial, path))
    return sorted(devices)


def desktop_geometry(screens: Sequence[Sequence[int]]) -> tuple[int, int, int, int]:
    if not screens:
        raise ValueError("At least one display is required")
    left = min(screen[0] for screen in screens)
    top = min(screen[1] for screen in screens)
    right = max(screen[0] + screen[2] for screen in screens)
    bottom = max(screen[1] + screen[3] for screen in screens)
    return left, top, right - left, bottom - top


def desktop_targets(
    screens: Sequence[tuple[int, int, int, int]], grid_size: int, seed: int, validation: bool = False
) -> list[tuple[float, float]]:
    targets: list[tuple[float, float]] = []
    for index, (x, y, width, height) in enumerate(screens):
        if validation:
            margin = 0.94 / (2 * grid_size)
            axis = np.linspace(0.03 + margin, 0.97 - margin, grid_size)
        else:
            axis = np.linspace(0.03, 0.97, grid_size)
        fractions = [(float(px), float(py)) for py in axis for px in axis]
        np.random.default_rng(seed + index).shuffle(fractions)
        targets.extend(screen_point(point, (x, y, width, height)) for point in fractions)
    return targets


def moving_targets(
    screen: tuple[int, int, int, int],
    duration: float = 5.0,
    sample_rate: int = 20,
    pattern_index: int = 0,
) -> list[tuple[float, float, float]]:
    if duration <= 0 or sample_rate <= 0:
        raise ValueError("Movement duration and sample rate must be positive")
    x, y, width, height = screen
    points = (
        (0.03, 0.5, 0.97, 0.5),
        (0.5, 0.03, 0.5, 0.97),
        (0.03, 0.03, 0.97, 0.97),
        (0.97, 0.03, 0.03, 0.97),
        (0.03, 0.03, 0.97, 0.03),
        (0.97, 0.03, 0.97, 0.97),
        (0.97, 0.97, 0.03, 0.97),
        (0.03, 0.97, 0.03, 0.03),
    )
    pattern = points[pattern_index % len(points)]
    count = max(2, int(round(duration * sample_rate)))
    start_time = time.monotonic() + 0.2
    return [
        (
            start_time + index * duration / count,
            x + (pattern[0] + (pattern[2] - pattern[0]) * index / (count - 1)) * width,
            y + (pattern[1] + (pattern[3] - pattern[1]) * index / (count - 1)) * height,
        )
        for index in range(count)
    ]


def target_at_time(path: Sequence[Sequence[float]], timestamp: float) -> tuple[float, float]:
    if not path:
        raise ValueError("Moving target path cannot be empty")
    if timestamp <= path[0][0]:
        return float(path[0][1]), float(path[0][2])
    if timestamp >= path[-1][0]:
        return float(path[-1][1]), float(path[-1][2])
    times = [point[0] for point in path]
    return (
        float(np.interp(timestamp, times, [point[1] for point in path])),
        float(np.interp(timestamp, times, [point[2] for point in path])),
    )


def paired_camera_features(
    frames: dict[str, tuple[float, Sequence[float] | None]],
    camera_ids: Sequence[str],
    max_skew: float = 0.12,
    now: float | None = None,
    max_age: float = 0.25,
) -> np.ndarray | None:
    if len(camera_ids) != 2 or max_skew <= 0 or any(camera not in frames for camera in camera_ids):
        return None
    first, second = (frames[camera] for camera in camera_ids)
    if first[1] is None or second[1] is None or abs(first[0] - second[0]) > max_skew:
        return None
    if now is not None and (now - first[0] > max_age or now - second[0] > max_age):
        return None
    features = np.concatenate((np.asarray(first[1]), np.asarray(second[1])))
    if features.shape != (DUAL_CAMERA_FEATURE_COUNT,) or not np.isfinite(features).all():
        return None
    return features


def _run_self_tests() -> None:
    import unittest

    class GazeCoreTests(unittest.TestCase):
        def setUp(self) -> None:
            self.rng = np.random.default_rng(73)

        @staticmethod
        def mapping(features: np.ndarray) -> np.ndarray:
            x = 960 + 360 * features[:, 0] - 120 * features[:, 1] + 90 * features[:, 0] * features[:, 1]
            y = 540 + 250 * features[:, 2] + 70 * features[:, 3] ** 2
            return np.column_stack((x, y))

        def test_model_generalizes_nonlinear_mapping(self) -> None:
            training = self.rng.uniform(-1, 1, size=(180, FEATURE_COUNT))
            validation = self.rng.uniform(-0.9, 0.9, size=(40, FEATURE_COUNT))
            model = GazeModel()
            model.fit(training, self.mapping(training))
            predicted = np.asarray([model.predict(row) for row in validation])
            error = np.linalg.norm(predicted - self.mapping(validation), axis=1)
            self.assertLess(float(np.median(error)), 2.0)
            self.assertLess(float(np.percentile(error, 90)), 4.0)

        def test_profile_round_trip_rebuilds_model(self) -> None:
            features = self.rng.uniform(-1, 1, size=(40, DUAL_CAMERA_FEATURE_COUNT))
            targets = self.mapping(features[:, :FEATURE_COUNT])
            split = features.shape[1] // 2
            profile = CalibrationProfile(
                {"42FF666F": features[:, :split].tolist(), "53D5706F": features[:, split:].tolist()},
                targets.tolist(),
                {"42FF666F": (640, 480), "53D5706F": (640, 480)},
                [(0, 0, 1920, 1080), (1920, 0, 1920, 1080)],
            )
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "calibration.json"
                save_profile(path, profile)
                loaded = load_profile(path)
                self.assertEqual(loaded.camera_sizes, profile.camera_sizes)
                self.assertEqual(loaded.screen_geometries, profile.screen_geometries)
                model = GazeModel(DUAL_CAMERA_FEATURE_COUNT)
                model.fit(*loaded.arrays())
                np.testing.assert_allclose(model.predict(features[0]), targets[0], atol=2.0)

        def test_validation_metrics_measure_error_and_crop_coverage(self) -> None:
            actual = np.array([[100, 100], [900, 500], [1700, 900]], dtype=float)
            estimated = actual + np.array([[0, 0], [20, 10], [300, 200]])
            result = validation_summary(actual, estimated, (1800, 1000))
            self.assertEqual(result["median_error"], np.median([0, np.hypot(20, 10), np.hypot(300, 200)]))
            self.assertEqual(result["crop_10"], 1.0)
            self.assertEqual(result["crop_30"], 1.0)
            origin_result = validation_summary(
                [[2100, 100], [2900, 500], [3700, 900]],
                [[2100, 100], [2920, 510], [4000, 1100]],
                (1800, 1000),
                (2000, 0),
            )
            self.assertEqual(origin_result["crop_10"], 1.0)

        def test_invalid_calibration_shapes_and_nonfinite_data_are_rejected(self) -> None:
            model = GazeModel()
            with self.assertRaises(ValueError):
                model.fit([[0.0] * (FEATURE_COUNT - 1)] * 3, [[0.0, 0.0]] * 3)
            with self.assertRaises(ValueError):
                model.fit([[0.0] * FEATURE_COUNT] * 3, [[0.0, 0.0], [1.0, 1.0]])
            profile = CalibrationProfile(
                {"left": [[float("nan")] * FEATURE_COUNT] * 3, "right": [[0.0] * FEATURE_COUNT] * 3},
                [[0.0, 0.0]] * 3,
                {"left": (640, 480), "right": (640, 480)},
                [(0, 0, 1920, 1080)],
            )
            with self.assertRaises(ValueError):
                profile.validate()

        def test_landmark_features_are_finite_and_blinks_are_rejected(self) -> None:
            points = np.full((478, 2), 0.5)
            points[:, 0] = np.linspace(0.2, 0.8, len(points))
            points[:, 1] = np.linspace(0.3, 0.7, len(points))
            points[33], points[133] = (0.2, 0.4), (0.4, 0.4)
            points[159], points[145] = (0.3, 0.37), (0.3, 0.43)
            points[468:473] = (0.3, 0.4)
            points[362], points[263] = (0.6, 0.4), (0.8, 0.4)
            points[386], points[374] = (0.7, 0.37), (0.7, 0.43)
            points[473:478] = (0.7, 0.4)
            features = extract_gaze_features([tuple(point) for point in points], np.eye(4), (640, 480))
            self.assertIsNotNone(features)
            self.assertEqual(features.shape, (FEATURE_COUNT,))
            self.assertTrue(np.isfinite(features).all())
            points[159, 1] = points[145, 1]
            self.assertIsNone(extract_gaze_features([tuple(point) for point in points], np.eye(4), (640, 480)))

        def test_filter_and_crop_geometry_handle_edges_and_reset(self) -> None:
            gaze_filter = GazeFilter(alpha=0.5)
            self.assertEqual(gaze_filter.update((10, 20)), (10, 20))
            self.assertEqual(gaze_filter.update((30, 40)), (20, 30))
            gaze_filter.reset()
            self.assertEqual(gaze_filter.update((30, 40)), (30, 40))
            x, y, width, height = crop_geometry((0, 0), (1920, 1080))
            self.assertEqual((x, y), (0, 0))
            self.assertAlmostEqual(width * height / (1920 * 1080), 0.2, delta=0.002)
            self.assertAlmostEqual(width / height, 1920 / 1080, delta=0.01)
            self.assertEqual(crop_geometry((960, 540), (1920, 1080), area=1), (0, 0, 1920, 1080))

        def test_holdout_averaging_and_monitor_origin(self) -> None:
            training = self.rng.uniform(-1, 1, size=(60, FEATURE_COUNT))
            model = GazeModel()
            model.fit(training, self.mapping(training))
            features = self.rng.uniform(-0.8, 0.8, size=(3, FEATURE_COUNT))
            groups = [[row, row + 0.001] for row in features]
            predicted = average_predictions(model, groups)
            expected = np.asarray(
                [np.mean([model.predict(row) for row in group], axis=0) for group in groups]
            )
            np.testing.assert_allclose(predicted, expected, atol=1e-9)
            self.assertEqual(screen_point((0.5, 0.25), (1920, 100, 2560, 1440)), (3200, 460))
            with self.assertRaises(ValueError):
                average_predictions(model, [[]])

        def test_validation_targets_are_spatially_between_calibration_targets(self) -> None:
            training = calibration_targets(4, 91)
            validation = calibration_targets(3, 271, validation=True)
            self.assertEqual(len(training), 16)
            self.assertEqual(len(validation), 9)
            self.assertTrue(set(training).isdisjoint(validation))
            nearest = [min(np.linalg.norm(np.subtract(point, other)) for other in training) for point in validation]
            self.assertGreater(min(nearest), 0.1)

        def test_dual_monitor_targets_skip_gap_and_motion_paths_cover_lines(self) -> None:
            displays = [(0, 0, 1920, 1080), (2000, 100, 1920, 1080)]
            desktop = desktop_geometry(displays)
            self.assertEqual(desktop, (0, 0, 3920, 1180))
            points = desktop_targets(displays, 5, 19)
            self.assertEqual(len(points), 50)
            self.assertTrue(all(0 <= x < 1920 or 2000 <= x < 3920 for x, _ in points))
            self.assertIn((1920 * 0.03, 0.03 * 1080), points)
            for pattern in range(8):
                screen = displays[pattern % 2]
                path = moving_targets(screen, duration=5.0, sample_rate=20, pattern_index=pattern)
                self.assertEqual(len(path), 100)
                self.assertAlmostEqual(path[-1][0] - path[0][0], 4.95, delta=0.01)
                self.assertTrue(all(screen[0] <= x < screen[0] + screen[2] for _, x, _ in path))
                self.assertEqual(target_at_time(path, path[0][0]), (path[0][1], path[0][2]))
                self.assertEqual(target_at_time(path, path[-1][0]), (path[-1][1], path[-1][2]))

        def test_camera_pairing_rejects_missing_stale_and_malformed_frames(self) -> None:
            left = np.arange(FEATURE_COUNT, dtype=float)
            right = left + 20
            self.assertIsNone(paired_camera_features({"left": (1.0, left)}, ("left", "right")))
            self.assertIsNone(
                paired_camera_features({"left": (1.0, left), "right": (1.2, right)}, ("left", "right"))
            )
            self.assertIsNone(
                paired_camera_features(
                    {"left": (1.0, left), "right": (1.05, right)}, ("left", "right"), now=2.0
                )
            )
            pair = paired_camera_features(
                {"left": (1.0, left), "right": (1.05, right)}, ("left", "right")
            )
            np.testing.assert_array_equal(pair, np.concatenate((left, right)))

        def test_c920_discovery_uses_stable_capture_paths_and_serials(self) -> None:
            cameras = discover_cameras()
            self.assertEqual([serial for serial, _ in cameras], ["42FF666F", "53D5706F"])
            self.assertTrue(all("video-index0" in path for _, path in cameras))
            self.assertFalse(any("video-index1" in path for _, path in cameras))

        def test_space_shortcut_works_with_canvas_focused(self) -> None:
            import os
            import sys
            import subprocess

            if sys.platform != "linux" or not os.environ.get("DISPLAY"):
                self.skipTest("Requires a Linux display for the offscreen Qt shortcut check")
            script = '''
from PySide6.QtCore import Qt, QCoreApplication, QEvent
from PySide6.QtGui import QKeyEvent, QKeySequence, QShortcut
from PySide6.QtWidgets import QApplication, QMainWindow, QWidget
app = QApplication([])
window = QMainWindow()
canvas = QWidget(window)
canvas.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
window.setCentralWidget(canvas)
activated = []
shortcut = QShortcut(QKeySequence(Qt.Key.Key_Space), window)
shortcut.setContext(Qt.ShortcutContext.WindowShortcut)
shortcut.activated.connect(lambda: activated.append(True))
window.show()
canvas.setFocus()
app.processEvents()
QCoreApplication.postEvent(canvas, QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Space, Qt.KeyboardModifier.NoModifier))
app.processEvents()
assert activated == [True], activated
window.close()
'''
            environment = os.environ.copy()
            environment["QT_QPA_PLATFORM"] = "offscreen"
            subprocess.run([sys.executable, "-c", script], check=True, env=environment)

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(GazeCoreTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise SystemExit(1)


def _run_gui(args: argparse.Namespace) -> None:
    try:
        import cv2
        import mediapipe as mp
        from PySide6.QtCore import Qt, QTimer, QThread, Signal
        from PySide6.QtGui import QColor, QImage, QPainter, QPixmap, QPen, QKeySequence, QShortcut
        from PySide6.QtWidgets import QApplication, QLabel, QMainWindow, QWidget
    except ImportError as exc:
        raise SystemExit(
            f"Missing GUI/tracking dependency: {exc.name}. Install MediaPipe and PySide6, "
            "and keep only one OpenCV package installed."
        ) from exc

    class CameraWorker:
        def __init__(self, serial: str, device: str, model_path: Path, camera_index: int) -> None:
            self.serial = serial
            self.device = device
            self.camera_index = camera_index
            self.landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(
                mp.tasks.vision.FaceLandmarkerOptions(
                    base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
                    running_mode=mp.tasks.vision.RunningMode.VIDEO,
                    num_faces=1,
                    output_facial_transformation_matrixes=True,
                )
            )
            self.capture = cv2.VideoCapture(device, cv2.CAP_V4L2)
            if not self.capture.isOpened():
                self.landmarker.close()
                raise RuntimeError(f"Could not open camera {serial} at {device}")
            self.width = int(self.capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            self.height = int(self.capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
            if self.width <= 0 or self.height <= 0:
                self.capture.release()
                self.landmarker.close()
                raise RuntimeError(f"Camera {serial} reported an invalid frame size")
            self.previous_features: np.ndarray | None = None
            self.previous_landmarks: np.ndarray | None = None
            self.frame_index = 0

        def read(self) -> tuple[np.ndarray, np.ndarray | None]:
            okay, bgr = self.capture.read()
            if not okay:
                self.previous_features = None
                self.previous_landmarks = None
                return np.zeros((240, 320, 3), dtype=np.uint8), None
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            capture_time = time.monotonic()
            result = self.landmarker.detect_for_video(image, self.frame_index * 33)
            self.frame_index += 1
            features = None
            self.previous_landmarks = None
            if result.face_landmarks and result.facial_transformation_matrixes:
                face = result.face_landmarks[0]
                self.previous_landmarks = np.asarray([(point.x, point.y) for point in face])
                features = extract_gaze_features(
                    face,
                    result.facial_transformation_matrixes[0],
                    (self.width, self.height),
                )
            self.previous_features = features
            return rgb, features

        def close(self) -> None:
            self.capture.release()
            self.landmarker.close()

    class CameraThread(QThread):
        frame_ready = Signal(str, object, object, object, float)
        failure = Signal(str, str)

        def __init__(self, worker: CameraWorker) -> None:
            super().__init__()
            self.worker = worker
            self.running = True
            self.latest_frame: np.ndarray | None = None
            self.latest_features: np.ndarray | None = None
            self.latest_landmarks: np.ndarray | None = None
            self.latest_time = 0.0

        def run(self) -> None:
            while self.running:
                try:
                    frame, features = self.worker.read()
                    timestamp = time.monotonic()
                    self.latest_frame = frame
                    self.latest_features = features
                    self.latest_landmarks = self.worker.previous_landmarks
                    self.latest_time = timestamp
                    self.frame_ready.emit(
                        self.worker.serial, frame, features, self.latest_landmarks, timestamp
                    )
                except Exception as exc:
                    self.failure.emit(self.worker.serial, str(exc))
                    self.running = False

        def stop(self) -> None:
            self.running = False
            self.wait(3000)
            self.worker.close()

    class CalibrationCanvas(QWidget):
        def __init__(self, owner: object) -> None:
            super().__init__()
            self.owner = owner
            self.preview = QLabel(self)
            self.preview.setStyleSheet("border: 2px solid #64748b; background: #151922")
            self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.preview.hide()

        def resizeEvent(self, event: object) -> None:
            self.preview.setGeometry(max(12, self.width() - 340), 36, 320, 240)
            super().resizeEvent(event)

        def paintEvent(self, event: object) -> None:
            owner = self.owner
            painter = QPainter(self)
            painter.fillRect(self.rect(), QColor("#10151d"))
            painter.setPen(QColor("#e2e8f0"))
            painter.drawText(24, 32, "BattleGazer  ·  Space: capture target  ·  Esc: quit")
            if owner.phase in ("calibrating", "validating") and owner.collection is not None:
                if owner.camera.previous_features is None:
                    painter.setPen(QColor("#f87171"))
                    painter.drawText(24, 58, "Tracking lost; move into camera view and wait for reacquisition.")
                else:
                    painter.setPen(QColor("#4ade80"))
                    painter.drawText(24, 58, "Tracking OK · holding target steady")
            if owner.phase == "calibrating" and owner.collection is None:
                painter.setPen(QColor("#f8fafc"))
                painter.drawText(24, self.height() - 58, "Calibration · look at the center, then press Space to begin.")
            if owner.phase in ("calibrating", "validating"):
                targets = owner.targets if owner.phase == "calibrating" else owner.valid_targets
                if owner.target_index < len(targets):
                    fraction = targets[owner.target_index]
                    x, y = int(fraction[0] * self.width()), int(fraction[1] * self.height())
                    painter.setPen(QPen(QColor("#fbbf24"), 3))
                    painter.setBrush(QColor("#fbbf24"))
                    painter.drawEllipse(x - 13, y - 13, 26, 26)
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                    painter.drawEllipse(x - 23, y - 23, 46, 46)
                    count = len(owner.target_samples[-1]) if owner.collection is not None else 0
                    suffix = f"  ·  {count}/24 samples" if owner.collection is not None else ""
                    painter.setPen(QColor("#f8fafc"))
                    painter.drawText(
                        24,
                        self.height() - 30,
                        f"{owner.phase.title()}  ·  target {owner.target_index + 1}/{len(targets)}{suffix}",
                    )
            elif owner.phase == "live" and owner.gaze_filter.value is not None:
                point = owner.gaze_filter.value
                x = int(point[0] - owner.screen.x())
                y = int(point[1] - owner.screen.y())
                crop = crop_geometry((x, y), (owner.screen.width(), owner.screen.height()))
                painter.setPen(QPen(QColor("#4ade80"), 2))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawEllipse(x - 8, y - 8, 16, 16)
                painter.drawRect(*crop)
                painter.drawText(24, self.height() - 30, owner.message)
            else:
                painter.setPen(QColor("#f8fafc"))
                painter.drawText(24, self.height() - 30, owner.message)
            painter.end()


    class CalibrationWindow(QMainWindow):
        def __init__(self) -> None:
            super().__init__()
            self.setWindowTitle("BattleGazer")
            self.camera = CameraWorker(args.camera, args.model)
            self.screen = QApplication.primaryScreen().geometry()
            self.screen_geometry = (
                self.screen.x(), self.screen.y(), self.screen.width(), self.screen.height()
            )
            self.model = GazeModel()
            self.gaze_filter = GazeFilter()
            self.targets = calibration_targets(4, 91)
            self.valid_targets = calibration_targets(3, 271, validation=True)
            self.target_samples: list[list[list[float]]] = []
            self.target_index = 0
            self.collection: tuple[str, int] | None = None
            self.collect_after = 0.0
            self.phase = "uncalibrated"
            self.profile: CalibrationProfile | None = None
            self.message = "Start calibration. Look at each target and press Space when ready."
            self._build_ui()
            if args.profile.exists():
                self._load_existing_profile()
            self.timer = QTimer(self)
            self.timer.timeout.connect(self._update_frame)
            self.timer.start(30)

        def _build_ui(self) -> None:
            self.canvas = CalibrationCanvas(self)
            self.canvas.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
            self.preview = self.canvas.preview
            self.setCentralWidget(self.canvas)
            self.shortcuts = []
            for sequence, callback in (
                (QKeySequence(Qt.Key.Key_Space), self._start_or_advance),
                (QKeySequence("Ctrl+R"), self._recalibrate),
                (QKeySequence(Qt.Key.Key_Escape), self.close),
            ):
                shortcut = QShortcut(sequence, self)
                shortcut.setContext(Qt.ShortcutContext.WindowShortcut)
                shortcut.activated.connect(callback)
                self.shortcuts.append(shortcut)

        def _load_existing_profile(self) -> None:
            try:
                self.profile = load_profile(args.profile)
            except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
                self.message = f"Could not load calibration: {exc}. Start calibration."
                return
            if self.profile.camera_size != (self.camera.width, self.camera.height):
                self.profile = None
                self.message = "Camera resolution changed; calibrate again."
                return
            if self.profile.screen_geometry != self.screen_geometry:
                self.message = "Monitor geometry changed; recalibrate before using this profile."
                return
            self.model.fit(*self.profile.arrays())
            self.phase = "live"
            self.message = "Calibration loaded. Press Ctrl+R to recalibrate."

        def _recalibrate(self) -> None:
            self.phase = "uncalibrated"
            self.collection = None
            self.target_index = 0
            self.target_samples.clear()
            self.message = "Start calibration. Look at the lit target and press Space to begin."
            self.canvas.update()

        def _start_or_advance(self) -> None:
            if self.phase in ("uncalibrated", "live", "loaded"):
                self.phase = "calibrating"
                self.target_samples.clear()
                self.target_index = 0
                self.collection = None
                self.gaze_filter.reset()
                self.message = "Look at the lit target, let your gaze settle, then press Space."
            elif self.phase in ("calibrating", "validating"):
                if self.collection is None:
                    targets = self.targets if self.phase == "calibrating" else self.valid_targets
                    if self.target_index >= len(targets):
                        self._finish_phase()
                        return
                    self.target_samples.append([])
                    self.collection = (self.phase, len(self.target_samples) - 1)
                    self.collect_after = time.monotonic() + 0.65
                    self.message = "Hold gaze on the lit target while samples are collected."
            self.canvas.update()

        def _update_frame(self) -> None:
            rgb, features = self.camera.read()
            if self.camera.previous_landmarks is not None and self.phase not in ("calibrating", "validating"):
                for point in self.camera.previous_landmarks[[33, 133, 159, 145, 468, 362, 263, 386, 374, 473]]:
                    x, y = int(point[0] * rgb.shape[1]), int(point[1] * rgb.shape[0])
                    cv2.circle(rgb, (x, y), 3, (50, 220, 120), -1)
            image = QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QImage.Format.Format_RGB888)
            pixmap = QPixmap.fromImage(image)
            self.preview.setPixmap(
                pixmap.scaled(self.preview.size(), Qt.AspectRatioMode.KeepAspectRatio,
                              Qt.TransformationMode.SmoothTransformation)
            )
            self.preview.setVisible(self.phase not in ("calibrating", "validating"))
            if self.collection is not None and features is not None and time.monotonic() >= self.collect_after:
                phase, start = self.collection
                self.target_samples[start].append(features.tolist())
                if len(self.target_samples[start]) >= 24:
                    self.collection = None
                    self.target_index += 1
                    targets = self.targets if phase == "calibrating" else self.valid_targets
                    if self.target_index >= len(targets):
                        self._finish_phase()
                    else:
                        self.message = (
                            f"{phase.title()} target {self.target_index + 1}/{len(targets)}. "
                            "Look at the target and press Space."
                        )
            elif self.phase == "live" and features is not None:
                prediction = np.clip(
                    self.model.predict(features),
                    (self.screen.x(), self.screen.y()),
                    (self.screen.x() + self.screen.width() - 1, self.screen.y() + self.screen.height() - 1),
                )
                point = self.gaze_filter.update(prediction)
                self.message = f"Gaze {point[0]:.0f}, {point[1]:.0f} · Ctrl+R to recalibrate"
            elif self.phase == "live":
                self.gaze_filter.reset()
                self.message = "Face, eyes, or tracking quality lost."
            if args.jsonl:
                point = self.gaze_filter.value if features is not None and self.phase == "live" else None
                record = {
                    "timestamp": time.time(),
                    "valid": point is not None,
                    "x": None if point is None else float(point[0]),
                    "y": None if point is None else float(point[1]),
                    "screen": list(self.screen_geometry),
                }
                if point is not None:
                    record["crop"] = list(
                        crop_geometry(
                            (point[0] - self.screen.x(), point[1] - self.screen.y()),
                            (self.screen.width(), self.screen.height()),
                        )
                    )
                print(json.dumps(record, separators=(",", ":")), file=sys.stdout, flush=True)
            self.canvas.update()

        def _finish_phase(self) -> None:
            if self.phase == "calibrating":
                if len(self.target_samples) != len(self.targets) or any(
                    len(samples) < 24 for samples in self.target_samples
                ):
                    self.phase = "uncalibrated"
                    self.message = "Calibration incomplete; retry and collect every target."
                    return
                try:
                    self._fit_profile()
                except (OSError, ValueError) as exc:
                    self.phase = "uncalibrated"
                    self.message = f"Could not save calibration profile: {exc}"
                    return
                self.phase = "validating"
                self.target_index = 0
                self.target_samples.clear()
                self.message = "Hold-out validation. Look at each target and press Space."
                self.canvas.update()
            elif self.phase == "validating":
                if len(self.target_samples) != len(self.valid_targets) or any(
                    not samples for samples in self.target_samples
                ):
                    self.message = "Validation incomplete; repeat validation targets."
                    self.target_index = 0
                    self.target_samples.clear()
                    return
                targets = [self._screen_target(item) for item in self.valid_targets]
                predictions = average_predictions(self.model, self.target_samples)
                summary = validation_summary(
                    targets,
                    predictions,
                    (self.screen.width(), self.screen.height()),
                    (self.screen.x(), self.screen.y()),
                )
                self.message = (
                    f"Validation median {summary['median_error']:.0f}px, "
                    f"P90 {summary['p90_error']:.0f}px · "
                    f"10/20/30% crop: {summary['crop_10']:.0%}/"
                    f"{summary['crop_20']:.0%}/{summary['crop_30']:.0%}. "
                    "Calibration saved; gaze is live."
                )
                self.phase = "live"
                self.canvas.update()

        def _fit_profile(self) -> None:
            targets = [self._screen_target(item) for item in self.targets]
            features = [row for target in self.target_samples for row in target]
            paired_targets = [
                screen_target
                for screen_target, samples in zip(targets, self.target_samples)
                for _ in samples
            ]
            self.model.fit(features, paired_targets)
            self.profile = CalibrationProfile(
                features, paired_targets, (self.camera.width, self.camera.height), self.screen_geometry
            )
            save_profile(args.profile, self.profile)

        def _screen_target(self, fraction: tuple[float, float]) -> tuple[float, float]:
            return screen_point(fraction, self.screen_geometry)

        def closeEvent(self, event: object) -> None:
            self.timer.stop()
            self.camera.close()
            super().closeEvent(event)

    application = QApplication.instance() or QApplication([])
    window = CalibrationWindow()
    window.showFullScreen()
    window.canvas.setFocus()
    raise SystemExit(application.exec())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="run camera-free model and profile checks")
    parser.add_argument("--camera", type=int, default=0, help="webcam index")
    parser.add_argument(
        "--model", type=Path, default=Path("face_landmarker.task"), help="MediaPipe Face Landmarker model"
    )
    parser.add_argument(
        "--profile", type=Path, default=Path.home() / ".config" / "battlegazer" / "calibration.json",
        help="calibration profile path",
    )
    parser.add_argument("--jsonl", action="store_true", help="write timestamped gaze estimates to stdout")
    args = parser.parse_args()
    if args.self_test:
        _run_self_tests()
        return
    if not args.model.is_file():
        parser.error(f"Face Landmarker model not found: {args.model}")
    _run_gui(args)


if __name__ == "__main__":
    main()
