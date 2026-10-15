#!/usr/local/bin/python3
"""Calibrate and evaluate webcam-based screen gaze."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import Ridge


PROFILE_VERSION = 1
FEATURE_COUNT = 11
MODEL_ALPHA = 0.01


@dataclass(frozen=True)
class CalibrationProfile:
    features: list[list[float]]
    targets: list[list[float]]
    camera_size: tuple[int, int]
    screen_geometry: tuple[int, int, int, int]

    def arrays(self) -> tuple[np.ndarray, np.ndarray]:
        features = np.asarray(self.features, dtype=np.float64)
        targets = np.asarray(self.targets, dtype=np.float64)
        if features.ndim != 2 or features.shape[1] != FEATURE_COUNT:
            raise ValueError("Calibration features have an unsupported shape")
        if targets.shape != (len(features), 2) or len(features) < 3:
            raise ValueError("Calibration profile needs at least three feature/target pairs")
        if not np.isfinite(features).all() or not np.isfinite(targets).all():
            raise ValueError("Calibration profile contains non-finite values")
        return features, targets

    def validate(self) -> None:
        if len(self.camera_size) != 2 or min(self.camera_size) <= 0:
            raise ValueError("Invalid camera resolution in calibration profile")
        if len(self.screen_geometry) != 4 or min(self.screen_geometry[2:]) <= 0:
            raise ValueError("Invalid screen geometry in calibration profile")
        self.arrays()


class GazeModel:
    def __init__(self) -> None:
        self._model = make_pipeline(
            PolynomialFeatures(degree=2, include_bias=False),
            StandardScaler(),
            Ridge(alpha=MODEL_ALPHA),
        )

    def fit(self, features: Sequence[Sequence[float]], targets: Sequence[Sequence[float]]) -> None:
        x = np.asarray(features, dtype=np.float64)
        y = np.asarray(targets, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != FEATURE_COUNT:
            raise ValueError(f"Expected an (n, {FEATURE_COUNT}) feature matrix")
        if y.shape != (len(x), 2) or len(x) < 3:
            raise ValueError("Expected at least three paired screen-coordinate targets")
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("Training data contains non-finite values")
        self._model.fit(x, y)

    def predict(self, features: Sequence[float]) -> tuple[float, float]:
        row = np.asarray(features, dtype=np.float64)
        if row.shape != (FEATURE_COUNT,) or not np.isfinite(row).all():
            raise ValueError(f"Expected {FEATURE_COUNT} finite gaze features")
        prediction = self._model.predict(row.reshape(1, -1))[0]
        return float(prediction[0]), float(prediction[1])


def save_profile(path: Path, profile: CalibrationProfile) -> None:
    profile.validate()
    payload = {
        "version": PROFILE_VERSION,
        "camera_size": list(profile.camera_size),
        "screen_geometry": list(profile.screen_geometry),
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
        camera_size=tuple(payload["camera_size"]),
        screen_geometry=tuple(payload["screen_geometry"]),
    )
    profile.validate()
    return profile


def validation_summary(
    targets: Sequence[Sequence[float]],
    predictions: Sequence[Sequence[float]],
    screen_size: tuple[int, int],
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
    aspect = width / height
    for area in (0.1, 0.2, 0.3):
        crop_width = width * np.sqrt(area * aspect)
        crop_height = height * np.sqrt(area / aspect)
        inside = (np.abs(actual[:, 0] - estimated[:, 0]) <= crop_width / 2) & (
            np.abs(actual[:, 1] - estimated[:, 1]) <= crop_height / 2
        )
        result[f"crop_{int(area * 100)}"] = float(np.mean(inside))
    return result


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
            features = self.rng.uniform(-1, 1, size=(40, FEATURE_COUNT))
            targets = self.mapping(features)
            profile = CalibrationProfile(
                features.tolist(), targets.tolist(), (1280, 720), (1920, 0, 2560, 1440)
            )
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "calibration.json"
                save_profile(path, profile)
                loaded = load_profile(path)
                self.assertEqual(loaded.camera_size, profile.camera_size)
                self.assertEqual(loaded.screen_geometry, profile.screen_geometry)
                model = GazeModel()
                model.fit(*loaded.arrays())
                np.testing.assert_allclose(model.predict(features[0]), targets[0], atol=2.0)

        def test_validation_metrics_measure_error_and_crop_coverage(self) -> None:
            actual = np.array([[100, 100], [900, 500], [1700, 900]], dtype=float)
            estimated = actual + np.array([[0, 0], [20, 10], [300, 200]])
            result = validation_summary(actual, estimated, (1800, 1000))
            self.assertEqual(result["median_error"], np.median([0, np.hypot(20, 10), np.hypot(300, 200)]))
            self.assertEqual(result["crop_10"], 2 / 3)
            self.assertEqual(result["crop_30"], 1.0)

        def test_invalid_calibration_shapes_and_nonfinite_data_are_rejected(self) -> None:
            model = GazeModel()
            with self.assertRaises(ValueError):
                model.fit([[0.0] * (FEATURE_COUNT - 1)] * 3, [[0.0, 0.0]] * 3)
            with self.assertRaises(ValueError):
                model.fit([[0.0] * FEATURE_COUNT] * 3, [[0.0, 0.0], [1.0, 1.0]])
            profile = CalibrationProfile(
                [[float("nan")] * FEATURE_COUNT] * 3,
                [[0.0, 0.0]] * 3,
                (640, 480),
                (0, 0, 1920, 1080),
            )
            with self.assertRaises(ValueError):
                profile.validate()

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(GazeCoreTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="run camera-free model and profile checks")
    args = parser.parse_args()
    if args.self_test:
        _run_self_tests()
        return
    parser.error("The camera interface is not yet available")


if __name__ == "__main__":
    main()
