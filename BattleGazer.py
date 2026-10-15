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
from threading import Lock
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
        if any(item.ndim != 2 or item.shape[1] != FEATURE_COUNT for item in camera_features):
            raise ValueError("Each camera needs a valid gaze feature matrix")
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


def summarize_by_screen(
    targets: Sequence[Sequence[float]],
    predictions: Sequence[Sequence[float]],
    screens: Sequence[tuple[int, int, int, int]],
) -> dict[str, dict[str, float]]:
    actual = np.asarray(targets, dtype=np.float64)
    estimated = np.asarray(predictions, dtype=np.float64)
    if actual.shape != estimated.shape or actual.ndim != 2 or actual.shape[1] != 2:
        raise ValueError("Expected matching arrays of screen coordinates")
    results: dict[str, dict[str, float]] = {}
    for index, (x, y, width, height) in enumerate(screens):
        selected = (actual[:, 0] >= x) & (actual[:, 0] < x + width) & (actual[:, 1] >= y) & (actual[:, 1] < y + height)
        if np.any(selected):
            results[f"screen_{index + 1}"] = validation_summary(
                actual[selected], estimated[selected], (width, height), (x, y)
            )
    return results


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
        if openness < 0.008:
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


def desktop_point(point: Sequence[float], geometry: tuple[int, int, int, int]) -> tuple[int, int]:
    if len(point) != 2:
        raise ValueError("Expected a two-dimensional screen point")
    return round(point[0] - geometry[0]), round(point[1] - geometry[1])


def clamp_to_screens(
    point: Sequence[float], screens: Sequence[tuple[int, int, int, int]]
) -> tuple[float, float]:
    if len(point) != 2 or not screens:
        raise ValueError("Expected a point and at least one screen")
    x, y = map(float, point)
    candidates = [
        (min(max(x, sx), sx + width - 1), min(max(y, sy), sy + height - 1))
        for sx, sy, width, height in screens
    ]
    nearest = min(candidates, key=lambda candidate: (candidate[0] - x) ** 2 + (candidate[1] - y) ** 2)
    return float(nearest[0]), float(nearest[1])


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


def targets_by_screen(
    targets: Sequence[Sequence[float]], screens: Sequence[tuple[int, int, int, int]]
) -> list[list[tuple[float, float]]]:
    groups: list[list[tuple[float, float]]] = [[] for _ in screens]
    for target in targets:
        matches = [
            index for index, (x, y, width, height) in enumerate(screens)
            if x <= target[0] < x + width and y <= target[1] < y + height
        ]
        if len(matches) != 1:
            raise ValueError(f"Target must belong to exactly one monitor: {target}")
        groups[matches[0]].append((float(target[0]), float(target[1])))
    return groups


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
    start_time = 0.2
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


def stacked_camera_features(
    camera_features: dict[str, Sequence[Sequence[float]]], camera_ids: Sequence[str]
) -> np.ndarray:
    if len(camera_ids) != 2 or any(camera not in camera_features for camera in camera_ids):
        raise ValueError("Exactly two camera feature groups are required")
    matrices = [np.asarray(camera_features[camera], dtype=np.float64) for camera in camera_ids]
    if any(matrix.ndim != 2 or matrix.shape[1] != FEATURE_COUNT for matrix in matrices):
        raise ValueError("Each camera feature group must have shape (n, 11)")
    if matrices[0].shape[0] != matrices[1].shape[0]:
        raise ValueError("Camera feature groups must contain paired rows")
    return np.concatenate(matrices, axis=1)


def fuse_predictions(
    predictions: dict[str, Sequence[float]], errors: dict[str, float]
) -> tuple[float, float] | None:
    usable = {
        serial: np.asarray(point, dtype=np.float64)
        for serial, point in predictions.items()
        if point is not None and serial in errors and np.isfinite(errors[serial]) and errors[serial] >= 0
    }
    if not usable:
        return None
    if any(point.shape != (2,) or not np.isfinite(point).all() for point in usable.values()):
        return None
    weights = np.asarray([1.0 / max(errors[serial], 1.0) ** 2 for serial in usable])
    points = np.asarray(list(usable.values()))
    estimate = np.average(points, axis=0, weights=weights)
    return float(estimate[0]), float(estimate[1])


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
                for index, serial in enumerate(("42FF666F", "53D5706F")):
                    individual = GazeModel()
                    individual.fit(
                        features[:, index * FEATURE_COUNT:(index + 1) * FEATURE_COUNT], targets
                    )
                    self.assertEqual(serial, sorted(loaded.camera_sizes)[index])
                    np.testing.assert_allclose(
                        individual.predict(features[0, index * FEATURE_COUNT:(index + 1) * FEATURE_COUNT]),
                        targets[0], atol=2.0,
                    )

        def test_validation_can_report_each_monitor_separately(self) -> None:
            targets = [[100, 100], [2100, 100], [100, 900], [2100, 900]]
            estimates = [[100, 100], [2200, 100], [100, 900], [2200, 900]]
            result = summarize_by_screen(
                targets, estimates, [(0, 0, 1920, 1080), (1920, 0, 1920, 1080)]
            )
            self.assertEqual(set(result), {"screen_1", "screen_2"})
            self.assertEqual(result["screen_1"]["median_error"], 0)
            self.assertEqual(result["screen_2"]["median_error"], 100)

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
            grouped = targets_by_screen(points, displays)
            self.assertEqual([len(group) for group in grouped], [25, 25])
            self.assertTrue(all(0 <= x < 1920 and 0 <= y < 1080 for x, y in grouped[0]))
            self.assertTrue(all(2000 <= x < 3920 and 100 <= y < 1180 for x, y in grouped[1]))
            self.assertTrue(all(0 <= x < 1920 or 2000 <= x < 3920 for x, _ in points))
            self.assertIn((1920 * 0.03, 0.03 * 1080), points)
            self.assertEqual(desktop_point((1920, 100), desktop), (1920, 100))
            self.assertEqual(desktop_point((2000, 100), desktop), (2000, 100))
            self.assertEqual(clamp_to_screens((1980, 540), displays), (2000.0, 540.0))
            self.assertEqual(clamp_to_screens((1940, 540), displays), (1919.0, 540.0))
            self.assertEqual(clamp_to_screens((2500, 500), displays), (2500.0, 500.0))
            unequal = [(0, 0, 1920, 1080), (1920, -120, 1600, 900)]
            self.assertEqual(desktop_geometry(unequal), (0, -120, 3520, 1200))
            unequal_targets = desktop_targets(unequal, 3, 41)
            for x, y in unequal_targets:
                self.assertTrue(
                    any(sx <= x < sx + sw and sy <= y < sy + sh for sx, sy, sw, sh in unequal)
                )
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

        def test_camera_fusion_weights_accuracy_and_falls_back_on_missing_view(self) -> None:
            result = fuse_predictions(
                {"left": (100, 200), "right": (200, 300)}, {"left": 1.0, "right": 10.0}
            )
            self.assertIsNotNone(result)
            self.assertLess(abs(result[0] - 100), abs(result[0] - 200))
            self.assertEqual(fuse_predictions({"left": (17, 23)}, {"left": 2.0}), (17.0, 23.0))
            self.assertIsNone(fuse_predictions({}, {}))

        def test_stacked_camera_features_preserve_serial_order(self) -> None:
            first = np.zeros((5, FEATURE_COUNT))
            second = np.ones((5, FEATURE_COUNT))
            stacked = stacked_camera_features({"b": second, "a": first}, ("b", "a"))
            self.assertEqual(stacked.shape, (5, DUAL_CAMERA_FEATURE_COUNT))
            np.testing.assert_array_equal(stacked[:, :FEATURE_COUNT], second)
            np.testing.assert_array_equal(stacked[:, FEATURE_COUNT:], first)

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

        def test_each_overlay_selects_targets_from_its_monitor(self) -> None:
            screens = [(0, 0, 1920, 1080), (1920, 0, 1920, 1080)]

            targets = desktop_targets(screens, 5, 91)
            groups = targets_by_screen(targets, screens)
            global_index = len(groups[0])
            self.assertEqual(groups[1][global_index - len(groups[0])], targets[global_index])
            self.assertTrue(1920 <= targets[global_index][0] < 3840)
            grouped = targets_by_screen(desktop_targets(screens, 5, 91), screens)
            self.assertEqual([len(group) for group in grouped], [25, 25])
            for index, (x, y, width, height) in enumerate(screens):
                local = [(round(px - x), round(py - y)) for px, py in grouped[index]]
                self.assertTrue(all(0 <= px < width and 0 <= py < height for px, py in local))
            self.assertGreaterEqual(grouped[1][0][0], 1920)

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
            self.inference_lock = args.inference_lock
            self.landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(
                mp.tasks.vision.FaceLandmarkerOptions(
                    base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
                    running_mode=mp.tasks.vision.RunningMode.VIDEO,
                    num_faces=1,
                    output_facial_transformation_matrixes=True,
                )
            )
            self.capture = cv2.VideoCapture(device, cv2.CAP_V4L2)
            self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
            self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)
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
            for _ in range(15):
                self.capture.grab()

        def read(self) -> tuple[np.ndarray, np.ndarray | None, float]:
            with self.inference_lock:
                okay, bgr = self.capture.read()
                capture_time = time.monotonic()
                if not okay:
                    self.previous_features = None
                    self.previous_landmarks = None
                    return np.zeros((240, 320, 3), dtype=np.uint8), None, capture_time
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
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
            return rgb, features, capture_time

        def close(self) -> None:
            self.capture.release()
            self.landmarker.close()

    class CameraThread(QThread):
        failure = Signal(str, str)

        def __init__(self, workers: Sequence[CameraWorker]) -> None:
            super().__init__()
            self.workers = list(workers)
            self.running = True
            self.frames = {
                worker.serial: [0.0, None, None, None] for worker in self.workers
            }
            self.lock = Lock()

        def run(self) -> None:
            while self.running:
                for worker in self.workers:
                    if not self.running:
                        break
                    try:
                        frame, features, timestamp = worker.read()
                        with self.lock:
                            self.frames[worker.serial] = [
                                timestamp,
                                frame,
                                features,
                                worker.previous_landmarks,
                            ]
                    except Exception as exc:
                        self.failure.emit(worker.serial, str(exc))
                        self.running = False
                        break

        def snapshot(self, serial: str) -> tuple[float, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
            with self.lock:
                timestamp, frame, features, landmarks = self.frames[serial]
                return (
                    timestamp,
                    None if frame is None else frame.copy(),
                    None if features is None else features.copy(),
                    None if landmarks is None else landmarks.copy(),
                )

        def stop(self) -> None:
            self.running = False
            self.wait(5000)
            for worker in self.workers:
                worker.close()

    class CalibrationCanvas(QWidget):
        def __init__(self, owner: object, camera_ids: Sequence[str], geometry: tuple[int, int, int, int], screen_index: int = 0) -> None:
            super().__init__()
            self.owner = owner
            self.screen_geometry = geometry
            self.screen_index = screen_index
            self.camera_ids = list(camera_ids)
            self.preview_images: dict[str, QImage] = {}

        def resizeEvent(self, event: object) -> None:
            super().resizeEvent(event)

        def paintEvent(self, event: object) -> None:
            owner = self.owner
            painter = QPainter(self)
            painter.fillRect(self.rect(), QColor("#10151d"))
            preview_height = min(200, max(120, self.height() // 6))
            for index, serial in enumerate(owner.camera_ids):
                image = self.preview_images.get(serial)
                if image is None:
                    continue
                left = self.width() - image.width() - 24
                top = 76 + index * (preview_height + 12)
                painter.drawImage(left, top, image)
                painter.setPen(QColor("#e2e8f0"))
                painter.drawText(left, top - 6, serial)
            painter.setPen(QColor("#e2e8f0"))
            painter.drawText(24, 32, "BattleGazer  ·  Space: capture target  ·  Esc: quit")
            if owner.phase in ("calibrating", "validating", "moving"):
                ready = owner.camera_thread_started and all(
                    owner.camera_frames.get(serial, (0, None, None, 0))[1] is not None
                    for serial in owner.camera_ids
                )
                painter.setPen(QColor("#4ade80" if ready else "#f87171"))
                painter.drawText(24, 58, "Both cameras tracking" if ready else "Tracking lost on one or both cameras")
            if owner.phase == "uncalibrated":
                painter.setPen(QColor("#f8fafc"))
                painter.drawText(24, self.height() - 58, "Press Space to calibrate both C920s across both monitors.")
            if owner.phase == "calibrating" and owner.collection is None:
                painter.setPen(QColor("#f8fafc"))
                painter.drawText(24, self.height() - 58, "Look at the target; press Space to collect matched samples.")
            if owner.phase in ("calibrating", "validating"):
                global_targets = owner.targets if owner.phase == "calibrating" else owner.valid_targets
                screen_targets = (
                    owner.targets_by_screen[self.screen_index]
                    if owner.phase == "calibrating"
                    else owner.valid_targets_by_screen[self.screen_index]
                )
                screen_offset = sum(
                    len(owner.targets_by_screen[index] if owner.phase == "calibrating" else owner.valid_targets_by_screen[index])
                    for index in range(self.screen_index)
                )
                local_target_index = owner.target_index - screen_offset
                if 0 <= local_target_index < len(screen_targets):
                    target = screen_targets[local_target_index]
                    sx, sy, sw, sh = self.screen_geometry
                    x, y = round(target[0] - sx), round(target[1] - sy)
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
                        f"{owner.phase.title()}  ·  target {owner.target_index + 1}/{len(global_targets)}{suffix}",
                    )
            elif owner.phase == "live" and owner.gaze_filter.value is not None:
                point = owner.gaze_filter.value
                sx, sy, sw, sh = self.screen_geometry
                if sx <= point[0] < sx + sw and sy <= point[1] < sy + sh:
                    x, y = desktop_point(point, owner.screen_geometry)
                    crop = crop_geometry((x, y), (sw, sh))
                    painter.setPen(QPen(QColor("#4ade80"), 2))
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                    painter.drawEllipse(x - 8, y - 8, 16, 16)
                    painter.drawRect(*crop)
                painter.drawText(24, self.height() - 30, owner.message)
            elif owner.phase == "moving":
                x, y = owner.moving_point
                sx, sy, sw, sh = self.screen_geometry
                if sx <= x < sx + sw and sy <= y < sy + sh:
                    local_x, local_y = desktop_point((x, y), owner.screen_geometry)
                    painter.setPen(QPen(QColor("#38bdf8"), 3))
                    painter.setBrush(QColor("#38bdf8"))
                    painter.drawEllipse(local_x - 10, local_y - 10, 20, 20)
                painter.drawText(24, self.height() - 30, owner.message)
            else:
                painter.setPen(QColor("#f8fafc"))
                painter.drawText(24, self.height() - 30, owner.message)
            painter.end()


    class CalibrationWindow(QMainWindow):
        def __init__(self) -> None:
            super().__init__()
            self.setWindowTitle("BattleGazer")
            self.setWindowFlags(Qt.WindowType.FramelessWindowHint | Qt.WindowType.Window)
            cameras = discover_cameras()
            if len(cameras) != 2:
                raise RuntimeError(f"Expected two C920 capture devices; found {len(cameras)}: {cameras}")
            self.camera_ids = [serial for serial, _ in cameras]
            args.inference_lock = Lock()
            self.camera_workers = []
            self.camera_frames: dict[str, tuple[float, np.ndarray | None, np.ndarray | None, np.ndarray | None]] = {}
            self.last_collected_pair: tuple[float, float] | None = None
            self.camera_sizes: dict[str, tuple[int, int]] = {}
            for index, (serial, device) in enumerate(cameras):
                worker = CameraWorker(serial, device, args.model, index)
                self.camera_sizes[serial] = (worker.width, worker.height)
                self.camera_workers.append(worker)
                self.camera_frames[serial] = (0.0, None, None, None)
            qt_screens = QApplication.screens()
            self.screens = [
                (screen.geometry().x(), screen.geometry().y(), screen.geometry().width(), screen.geometry().height())
                for screen in qt_screens
            ]
            self.screen_geometry = desktop_geometry(self.screens)
            self.screen = type("Desktop", (), {
                "x": lambda _: self.screen_geometry[0],
                "y": lambda _: self.screen_geometry[1],
                "width": lambda _: self.screen_geometry[2],
                "height": lambda _: self.screen_geometry[3],
            })()

            self.model = GazeModel(DUAL_CAMERA_FEATURE_COUNT)
            self.camera_models = {serial: GazeModel() for serial in self.camera_ids}
            self.gaze_filter = GazeFilter()
            self.targets = desktop_targets(self.screens, 5, 91)
            self.targets_by_screen = targets_by_screen(self.targets, self.screens)
            self.valid_targets = desktop_targets(self.screens, 4, 271, validation=True)
            self.valid_targets_by_screen = targets_by_screen(self.valid_targets, self.screens)
            self.target_samples: list[list[np.ndarray]] = []
            self.valid_samples: list[list[np.ndarray]] = []
            self.individual_samples = {serial: [] for serial in self.camera_ids}
            self.validation_individual = {serial: [] for serial in self.camera_ids}
            self.target_index = 0
            self.collection: tuple[str, int] | None = None
            self.collect_after = 0.0
            self.move_path: list[tuple[float, float, float]] = []
            self.movement_samples: list[tuple[float, np.ndarray]] = []
            self.all_movement_samples: list[tuple[np.ndarray, tuple[float, float]]] = []
            self.move_index = 0
            self.pattern_index = 0
            self.moving_point = (0.0, 0.0)
            self.moving_origin = 0.0
            self.phase = "uncalibrated"
            self.profile: CalibrationProfile | None = None
            self.message = "Press Space to calibrate both cameras over both displays."
            self._build_ui()
            if args.profile.exists():
                self._load_existing_profile()
            self.camera_thread = CameraThread(self.camera_workers)
            self.camera_thread.failure.connect(self._on_camera_failure)
            self.camera_thread_started = False
            self.timer = QTimer(self)
            self.timer.timeout.connect(self._update_frame)
            self.timer.start(20)
            self.smoke_pairs = 0
            self.smoke_valid = {serial: 0 for serial in self.camera_ids}
            self.smoke_duration = args.smoke_duration
            if args.smoke_test:
                QTimer.singleShot(round(self.smoke_duration * 1000), self._finish_smoke_test)

        def _finish_smoke_test(self) -> None:
            frames = {serial: self.camera_thread.snapshot(serial) for serial in self.camera_ids}
            pair = paired_camera_features(
                {serial: (frame[0], frame[2]) for serial, frame in frames.items()},
                self.camera_ids,
                now=time.monotonic(),
            )
            print(
                json.dumps({
                    "camera_serials": self.camera_ids,
                    "frame_times": {serial: frame[0] for serial, frame in frames.items()},
                    "features_valid": {serial: frame[2] is not None for serial, frame in frames.items()},
                    "synchronized_pair": pair is not None,
                    "paired_samples": self.smoke_pairs,
                    "valid_frames": self.smoke_valid,
                }),
                flush=True,
            )
            self.timer.stop()
            self.camera_thread.stop()
            for canvas in self.display_canvases:
                canvas.close()
            QApplication.quit()

        def _build_ui(self) -> None:
            self.targets_by_screen = targets_by_screen(self.targets, self.screens)
            self.valid_targets_by_screen = targets_by_screen(self.valid_targets, self.screens)
            self.display_canvases = [
                CalibrationCanvas(self, self.camera_ids, geometry, index)
                for index, geometry in enumerate(self.screens)
            ]
            self.canvas = self.display_canvases[0]
            self.canvas.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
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
                for canvas in self.display_canvases:
                    local_shortcut = QShortcut(sequence, canvas)
                    local_shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
                    local_shortcut.activated.connect(callback)
                    self.shortcuts.append(local_shortcut)

        def _show_overlays(self) -> None:
            for screen, canvas in zip(QApplication.screens(), self.display_canvases):
                canvas.setWindowFlags(
                    Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint
                )
                canvas.setGeometry(screen.geometry())
                canvas.showFullScreen()
                canvas.raise_()
            self.camera_thread.start()
            self.camera_thread_started = True

        def _update_canvases(self) -> None:
            for canvas in self.display_canvases:
                canvas.update()

        def _load_existing_profile(self) -> None:
            try:
                self.profile = load_profile(args.profile)
            except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
                self.message = f"Could not load calibration: {exc}. Start calibration."
                return
            if self.profile.camera_sizes != self.camera_sizes:
                self.profile = None
                self.message = "Camera serials or resolutions changed; calibrate again."
                return
            if self.profile.screen_geometries != self.screens:
                self.message = "Monitor geometry changed; recalibrate before using this profile."
                return
            features, targets = self.profile.arrays()
            self.model.fit(features, targets)
            self.camera_models = {
                serial: GazeModel() for serial in self.camera_ids
            }
            for camera_index, serial in enumerate(self.camera_ids):
                self.camera_models[serial].fit(
                    features[:, camera_index * FEATURE_COUNT:(camera_index + 1) * FEATURE_COUNT],
                    targets,
                )
            self.model_errors = {serial: 1.0 for serial in self.camera_ids}
            self.phase = "live"
            self.message = "Dual-camera calibration loaded. Press Ctrl+R to recalibrate."

        def _recalibrate(self) -> None:
            self.phase = "uncalibrated"
            self.collection = None
            self.target_index = 0
            self.target_samples.clear()
            self.valid_samples.clear()
            self.all_movement_samples.clear()
            self.pattern_index = 0
            self.gaze_filter.reset()
            self.message = "Press Space to calibrate both cameras over both displays."
            self._update_canvases()

        def _start_or_advance(self) -> None:
            if self.phase in ("uncalibrated", "live", "loaded"):
                self.phase = "calibrating"
                self.target_samples.clear()
                self.valid_samples.clear()
                self.all_movement_samples.clear()
                self.pattern_index = 0
                self.individual_samples = {serial: [] for serial in self.camera_ids}
                self.validation_individual = {serial: [] for serial in self.camera_ids}
                self.target_index = 0
                self.collection = None
                self.gaze_filter.reset()
                self.message = "Look at the lit target, let your gaze settle, then press Space."
            elif self.phase == "ready_motion":
                self._start_motion()
            elif self.phase in ("calibrating", "validating"):
                if self.collection is None:
                    targets = self.targets if self.phase == "calibrating" else self.valid_targets
                    if self.target_index >= len(targets):
                        self._finish_phase()
                        return
                    if self.phase == "calibrating":
                        self.target_samples.append([])
                        sample_index = len(self.target_samples) - 1
                    else:
                        self.valid_samples.append([])
                        sample_index = len(self.valid_samples) - 1
                    self.collection = (self.phase, sample_index)
                    self.collect_after = time.monotonic() + 0.65
                    self.message = "Hold gaze on the lit target while both cameras collect samples."
            self._update_canvases()

        def _on_camera_failure(self, serial: str, message: str) -> None:
            self.message = f"Camera {serial} failed: {message}"
            self._update_canvases()

        def _update_frame(self) -> None:
            now = time.monotonic()
            if not self.camera_thread_started:
                return
            self.camera_frames = {serial: self.camera_thread.snapshot(serial) for serial in self.camera_ids}
            if now - getattr(self, "last_preview_update", 0.0) >= 0.1:
                target_height = min(200, max(120, self.screen_geometry[3] // 6))
                for serial, (_, frame, _, landmarks) in self.camera_frames.items():
                    if frame is None:
                        continue
                    image = frame.copy()
                    if landmarks is not None:
                        for landmark in landmarks[[33, 133, 159, 145, 468, 362, 263, 386, 374, 473]]:
                            cv2.circle(
                                image,
                                (int(landmark[0] * image.shape[1]), int(landmark[1] * image.shape[0])),
                                2,
                                (50, 220, 120),
                                -1,
                            )
                    qimage = QImage(
                        image.data, image.shape[1], image.shape[0], image.strides[0],
                        QImage.Format.Format_RGB888,
                    ).copy()
                    height = target_height
                    width = round(qimage.width() * height / qimage.height())
                    self.display_canvases[0].preview_images[serial] = qimage.scaled(
                        width, height, Qt.AspectRatioMode.IgnoreAspectRatio
                    )
                    for canvas in self.display_canvases[1:]:
                        canvas.preview_images[serial] = self.display_canvases[0].preview_images[serial]
                self.last_preview_update = now

            pair = paired_camera_features(
                {serial: (entry[0], entry[2]) for serial, entry in self.camera_frames.items()},
                self.camera_ids,
                now=now,
            )
            if args.smoke_test:
                for serial, frame in self.camera_frames.items():
                    if frame[2] is not None:
                        self.smoke_valid[serial] += 1
                if pair is not None:
                    self.smoke_pairs += 1
            if self.phase == "moving":
                elapsed = now - self.moving_origin
                self.move_index = min(int(elapsed * 20), len(self.move_path) - 1)
                _, self.moving_point = self.move_path[self.move_index]
                pair_time = tuple(self.camera_frames[serial][0] for serial in self.camera_ids)
                if pair is not None and pair_time != self.last_collected_pair:
                    self.movement_samples.append((sum(pair_time) / 2, pair))
                    self.last_collected_pair = pair_time
                if elapsed >= 5.2:
                    self._finish_motion()

            if self.collection is not None and pair is not None and now >= self.collect_after:
                pair_time = tuple(self.camera_frames[serial][0] for serial in self.camera_ids)
                if pair_time == self.last_collected_pair:
                    self._update_canvases()
                    return
                phase, index = self.collection
                groups = self.target_samples if phase == "calibrating" else self.valid_samples
                groups[index].append(pair)
                individual = self.individual_samples if phase == "calibrating" else self.validation_individual
                for camera_index, serial in enumerate(self.camera_ids):
                    start = camera_index * FEATURE_COUNT
                    end = start + FEATURE_COUNT
                    individual[serial].append((index, pair[start:end].copy()))
                self.last_collected_pair = pair_time
                if len(groups[index]) >= 24:
                    self.collection = None
                    self.target_index += 1
                    targets = self.targets if phase == "calibrating" else self.valid_targets
                    if self.target_index >= len(targets):
                        self._finish_phase()
                    else:
                        self.message = (
                            f"{phase.title()} target {self.target_index + 1}/{len(targets)}. "
                            "Look at the lit point and press Space."
                        )
            elif self.phase == "live":
                per_camera = {}
                for camera_index, serial in enumerate(self.camera_ids):
                    timestamp, _, camera_features, _ = self.camera_frames[serial]
                    if camera_features is not None and now - timestamp <= 0.25:
                        per_camera[serial] = self.camera_models[serial].predict(camera_features)
                point = fuse_predictions(per_camera, self.model_errors)
                if point is not None:
                    point = self.gaze_filter.update(clamp_to_screens(point, self.screens))
                    self.message = f"Dual-camera gaze {point[0]:.0f}, {point[1]:.0f} · Ctrl+R to recalibrate"
                else:
                    self.gaze_filter.reset()
                    self.message = "Waiting for synchronized gaze from both C920s."
            if args.jsonl:
                point = self.gaze_filter.value if pair is not None and self.phase == "live" else None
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
            self._update_canvases()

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
                self.valid_samples.clear()
                self.message = "Hold-out validation. Look at each target and press Space."
                self._update_canvases()
            elif self.phase == "validating":
                if len(self.valid_samples) != len(self.valid_targets) or any(
                    not samples for samples in self.valid_samples
                ):
                    self.message = "Validation incomplete; repeat validation targets."
                    self.target_index = 0
                    self.valid_samples.clear()
                    return
                targets = self.valid_targets
                dual_groups = [
                    [
                        np.concatenate(
                            [
                                self.validation_individual[serial][target_index * 24 + sample_index][1]
                                for serial in self.camera_ids
                            ]
                        )
                        for sample_index in range(24)
                    ]
                    for target_index in range(len(self.valid_targets))
                ]
                predictions = average_predictions(self.model, dual_groups)
                summary = validation_summary(
                    targets,
                    predictions,
                    (self.screen_geometry[2], self.screen_geometry[3]),
                    (self.screen_geometry[0], self.screen_geometry[1]),
                )
                self.message = (
                    f"Validation median {summary['median_error']:.0f}px, "
                    f"P90 {summary['p90_error']:.0f}px · "
                    f"10/20/30% crop: {summary['crop_10']:.0%}/"
                    f"{summary['crop_20']:.0%}/{summary['crop_30']:.0%}. "
                    "Calibration saved; gaze is live."
                )
                self._report_models_and_start_motion(targets, predictions)
                self._update_canvases()

        def _fit_profile(self) -> None:
            individual_features = {serial: [] for serial in self.camera_ids}
            targets = []
            for target_index, group in enumerate(self.target_samples):
                target = self.targets[target_index]
                for pair in group:
                    targets.append(target)
                    for camera_index, serial in enumerate(self.camera_ids):
                        start = camera_index * FEATURE_COUNT
                        individual_features[serial].append(pair[start : start + FEATURE_COUNT].tolist())
            self.model.fit(stacked_camera_features(individual_features, self.camera_ids), targets)
            for serial in self.camera_ids:
                self.camera_models[serial].fit(individual_features[serial], targets)
            self.profile = CalibrationProfile(
                individual_features,
                targets,
                self.camera_sizes,
                self.screens,
            )
            save_profile(args.profile, self.profile)

        def _report_models_and_start_motion(
            self, targets: Sequence[Sequence[float]], dual_predictions: Sequence[Sequence[float]]
        ) -> None:
            per_camera: dict[str, tuple[float, float]] = {}
            summaries = []
            for serial in self.camera_ids:
                samples = self.validation_individual[serial]
                predictions = []
                camera_targets = []
                for target_index, group in enumerate(self.valid_samples):
                    camera_targets.append(targets[target_index])
                    camera_features = [
                        self.validation_individual[serial][sample_index][1]
                        for sample_index in range(target_index * 24, (target_index + 1) * 24)
                    ]
                    predictions.append(
                        np.mean([self.camera_models[serial].predict(features) for features in camera_features], axis=0)
                    )
                summary = validation_summary(
                    camera_targets,
                    predictions,
                    (self.screen_geometry[2], self.screen_geometry[3]),
                    (self.screen_geometry[0], self.screen_geometry[1]),
                )
                per_camera[serial] = (summary["median_error"], summary["p90_error"])
                summaries.append(f"{serial} {summary['median_error']:.0f}px")
            dual = validation_summary(
                targets,
                dual_predictions,
                (self.screen_geometry[2], self.screen_geometry[3]),
                (self.screen_geometry[0], self.screen_geometry[1]),
            )
            self.model_errors = {serial: errors[0] for serial, errors in per_camera.items()}
            screen_summaries = summarize_by_screen(targets, dual_predictions, self.screens)
            monitor_errors = ", ".join(
                f"{name} {summary['median_error']:.0f}px" for name, summary in screen_summaries.items()
            )
            self.message = (
                f"Validation: {', '.join(summaries)}, dual {dual['median_error']:.0f}px; "
                f"{monitor_errors}. Next: follow the moving target."
            )
            self.phase = "ready_motion"
            self._update_canvases()

        def _start_motion(self) -> None:
            screen_index = self.pattern_index % len(self.screens)
            screen = self.screens[screen_index]
            pattern_index = self.pattern_index // len(self.screens)
            self.moving_origin = time.monotonic()
            self.move_path = [
                (self.moving_origin + timestamp, x, y)
                for timestamp, x, y in moving_targets(
                    screen, duration=5.0, sample_rate=20, pattern_index=pattern_index
                )
            ]
            self.move_index = 0
            self.movement_samples.clear()
            self.last_collected_pair = None
            self.phase = "moving"
            rounds = ("Move only your eyes", "Track with relaxed head turns", "Lean gently while tracking")
            round_index = pattern_index
            prompt = rounds[round_index % len(rounds)]
            if round_index >= len(rounds):
                prompt += " and slowly move your head and body"
            self.message = f"{prompt}; follow the target for 5 seconds."
            self._update_canvases()

        def _finish_motion(self) -> None:
            if len(self.movement_samples) < 40:
                self.message = "Not enough synchronized movement samples; repeat this path."
                self.phase = "ready_motion"
                return
            features = np.asarray([item[1] for item in self.movement_samples])
            targets = [target_at_time(self.move_path, timestamp) for timestamp, _ in self.movement_samples]
            self.all_movement_samples.extend(zip(features, targets))
            self.message = "Movement path captured. Press Space for the next direction."
            self.pattern_index += 1
            if self.pattern_index >= 8 * len(self.screens):
                all_features = np.asarray([sample for sample, _ in self.all_movement_samples])
                all_targets = [target for _, target in self.all_movement_samples]
                self._finish_all_calibration(all_features, all_targets)
            else:
                self.phase = "ready_motion"

        def _finish_all_calibration(
            self, movement_features: np.ndarray, movement_targets: Sequence[Sequence[float]]
        ) -> None:
            targets = []
            camera_features = {serial: [] for serial in self.camera_ids}
            for index, group in enumerate(self.target_samples):
                for pair in group:
                    targets.append(self.targets[index])
                    for camera_index, serial in enumerate(self.camera_ids):
                        start = camera_index * FEATURE_COUNT
                        camera_features[serial].append(pair[start : start + FEATURE_COUNT].tolist())
            movement_camera_features = {serial: [] for serial in self.camera_ids}
            for features, target in zip(movement_features, movement_targets):
                targets.append(list(target))
                for camera_index, serial in enumerate(self.camera_ids):
                    start = camera_index * FEATURE_COUNT
                    movement_camera_features[serial].append(features[start : start + FEATURE_COUNT].tolist())
            for serial in self.camera_ids:
                camera_features[serial].extend(movement_camera_features[serial])
                self.camera_models[serial].fit(camera_features[serial], targets)
            self.model.fit(stacked_camera_features(camera_features, self.camera_ids), targets)
            self.profile = CalibrationProfile(
                camera_features, targets, self.camera_sizes, self.screens
            )
            save_profile(args.profile, self.profile)
            self.message = "Dual-camera calibration saved; gaze tracking is live."
            self.phase = "live"

        def _screen_target(self, point: tuple[float, float]) -> tuple[float, float]:
            return point

        def closeEvent(self, event: object) -> None:
            self.timer.stop()
            self.camera_thread.stop()
            for canvas in self.display_canvases:
                canvas.close()
            super().closeEvent(event)

    application = QApplication.instance() or QApplication([])
    window = CalibrationWindow()
    window._show_overlays()
    window.display_canvases[0].setFocus()
    raise SystemExit(application.exec())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="run camera-free model and profile checks")
    parser.add_argument(
        "--model", type=Path, default=Path("face_landmarker.task"), help="MediaPipe Face Landmarker model"
    )
    parser.add_argument(
        "--profile", type=Path, default=Path.home() / ".config" / "battlegazer" / "calibration.json",
        help="calibration profile path",
    )
    parser.add_argument("--jsonl", action="store_true", help="write timestamped gaze estimates to stdout")
    parser.add_argument("--smoke-test", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--smoke-duration", type=float, default=5.0, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.self_test:
        _run_self_tests()
        return
    if not args.model.is_file():
        parser.error(f"Face Landmarker model not found: {args.model}")
    _run_gui(args)


if __name__ == "__main__":
    main()
