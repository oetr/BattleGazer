#!/usr/local/bin/python3
"""Calibrate and evaluate webcam-based screen gaze."""

from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
from threading import Lock
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import Ridge


PROFILE_VERSION = 2
FEATURE_COUNT = 11
MODEL_ALPHA = 0.01
EYE_CROP_SIZE = (32, 24)
NN_BATCH_SIZE = 128
NN_UPDATE_EPOCHS = 3
NN_FULL_EPOCHS = 100
NN_YIELD_SECONDS = 0.001
NN_REPLAY_LIMIT = 32
DUAL_CAMERA_FEATURE_COUNT = FEATURE_COUNT * 2
INTERACTION_SECONDS = 0.5


@dataclass(frozen=True)
class CalibrationProfile:
    features: dict[str, list[list[float]]]
    targets: list[list[float]]
    camera_sizes: dict[str, tuple[int, int]]
    screen_geometries: list[tuple[int, int, int, int]]

    def arrays(self) -> tuple[np.ndarray, np.ndarray]:
        if len(self.features) != 2 or set(self.features) != set(self.camera_sizes):
            raise ValueError("Calibration profile must include both identified cameras")
        camera_features = [np.asarray(values, dtype=np.float64) for values in self.features.values()]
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


def fit_model_snapshot(
    features: Sequence[Sequence[float]], feature_targets: Sequence[Sequence[float]],
    images: Sequence[np.ndarray], image_features: Sequence[Sequence[float]],
    image_targets: Sequence[Sequence[float]],
    camera_ids: Sequence[str], geometry: tuple[int, int, int, int],
    image_initial_state: dict[str, object] | None = None,
    image_epochs: int = NN_UPDATE_EPOCHS,
    image_progress: Callable[[int, int, float, float], None] | None = None,
) -> tuple[GazeModel | None, dict[str, GazeModel] | None, ImageGazeModel | None, str | None]:
    feature_matrix = np.asarray(features, dtype=np.float64)
    feature_targets_array = np.asarray(feature_targets, dtype=np.float64)
    if feature_matrix.ndim != 2 or feature_matrix.shape[1] != DUAL_CAMERA_FEATURE_COUNT:
        raise ValueError("Regression training snapshot has an invalid feature shape")
    if feature_targets_array.shape != (len(feature_matrix), 2):
        raise ValueError("Regression training snapshot has mismatched targets")
    joint_model = None
    camera_models = None
    image_model = None
    errors = []
    try:
        joint_model = GazeModel(DUAL_CAMERA_FEATURE_COUNT)
        joint_model.fit(feature_matrix, feature_targets_array)
        camera_models = {}
        for index, serial in enumerate(camera_ids):
            start = index * FEATURE_COUNT
            camera_model = GazeModel()
            camera_model.fit(feature_matrix[:, start:start + FEATURE_COUNT], feature_targets_array)
            camera_models[serial] = camera_model
    except Exception as exc:
        errors.append(f"regression: {exc}")
    image_feature_matrix = np.asarray(image_features, dtype=np.float32)
    if len(images) and image_feature_matrix.shape != (len(images), DUAL_CAMERA_FEATURE_COUNT):
        errors.append("image model: missing paired gaze features")
    elif len(images) >= 3:
        try:
            image_model = ImageGazeModel.trained(
                images, image_feature_matrix, image_targets, geometry,
                initial_state=image_initial_state,
                epochs=image_epochs,
                progress_callback=image_progress,
            )
        except Exception as exc:
            errors.append(f"image model: {exc}")
    return joint_model, camera_models, image_model, "; ".join(errors) if errors else None


class ImageGazeModel:
    def __init__(self) -> None:
        import torch
        from torch import nn

        self.torch = torch
        if not torch.cuda.is_available():
            raise RuntimeError("The image gaze model requires PyTorch with CUDA.")
        self.device = torch.device("cuda")
        class EyeGazeCNN(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.encoder = nn.Sequential(
                    nn.Conv2d(1, 16, kernel_size=3, padding=1),
                    nn.ReLU(),
                    nn.MaxPool2d(2),
                    nn.Conv2d(16, 32, kernel_size=3, padding=1),
                    nn.ReLU(),
                    nn.MaxPool2d(2),
                    nn.Conv2d(32, 48, kernel_size=3, padding=1),
                    nn.ReLU(),
                    nn.AdaptiveAvgPool2d((1, 1)),
                    nn.Flatten(),
                )
                self.head = nn.Sequential(
                    nn.Linear(4 * 48 + DUAL_CAMERA_FEATURE_COUNT, 64),
                    nn.ReLU(),
                    nn.Linear(64, 2),
                )

            def forward(self, eye_images: object, gaze_features: object) -> object:
                batch_size = eye_images.shape[0]
                eyes = eye_images.reshape(batch_size * 4, 1, EYE_CROP_SIZE[1], EYE_CROP_SIZE[0])
                embeddings = self.encoder(eyes).reshape(batch_size, 4 * 48)
                return self.head(torch.cat((embeddings, gaze_features), dim=1))

        self.network = EyeGazeCNN().to(self.device)
        self.ready = False

    def fit(
        self,
        images: Sequence[np.ndarray],
        gaze_features: Sequence[Sequence[float]],
        targets: Sequence[Sequence[float]],
        desktop_geometry: tuple[int, int, int, int],
        epochs: int = NN_UPDATE_EPOCHS,
        batch_size: int = NN_BATCH_SIZE,
        progress_callback: Callable[[int, int, float, float], None] | None = None,
    ) -> None:
        torch = self.torch
        x = np.asarray(images, dtype=np.float32)
        f = np.asarray(gaze_features, dtype=np.float32)
        y = np.asarray(targets, dtype=np.float32)
        if x.ndim != 5 or x.shape[1:] != (2, 2, EYE_CROP_SIZE[1], EYE_CROP_SIZE[0]):
            raise ValueError("Expected four grayscale eye crops with shape (n, 2, 2, 24, 32)")
        if y.shape != (len(x), 2) or len(x) < 3:
            raise ValueError("Expected at least three paired screen-coordinate targets")
        if f.shape != (len(x), DUAL_CAMERA_FEATURE_COUNT):
            raise ValueError("Expected 22 gaze features paired with every image sample")
        if not np.isfinite(f).all():
            raise ValueError("CNN gaze features contain non-finite values")
        if not np.isfinite(x).all() or not np.isfinite(f).all() or not np.isfinite(y).all():
            raise ValueError("Image training data contains non-finite values")
        device = self.device
        eye_samples = torch.as_tensor(x, device=device)
        feature_samples = torch.as_tensor(f, device=device)
        origin_x, origin_y, width, height = desktop_geometry
        if width <= 0 or height <= 0:
            raise ValueError("Invalid desktop geometry for NN training")
        normalized = y - np.asarray([origin_x, origin_y], dtype=np.float32)
        normalized /= np.asarray([width, height], dtype=np.float32)
        labels = torch.as_tensor(normalized, device=device)
        pixel_scale = torch.as_tensor((width, height), dtype=torch.float32, device=device)
        optimizer = torch.optim.Adam(self.network.parameters(), lr=0.003, weight_decay=1e-4)
        loss_function = torch.nn.MSELoss()
        self.network.train()
        for epoch in range(epochs):
            order = torch.randperm(len(x), device=device)
            epoch_loss = 0.0
            epoch_error = 0.0
            seen = 0
            for start in range(0, len(x), batch_size):
                indices = order[start:start + batch_size]
                optimizer.zero_grad(set_to_none=True)
                predictions = self.network(eye_samples[indices], feature_samples[indices])
                loss = loss_function(predictions, labels[indices])
                loss.backward()
                optimizer.step()
                # Let the camera and UI threads get CPU time between CUDA batches.
                try:
                    torch.cuda.synchronize()
                except RuntimeError:
                    pass
                batch_count = len(indices)
                pixel_errors = (predictions.detach() - labels[indices]) * pixel_scale
                epoch_loss += float(loss.detach().item()) * batch_count
                epoch_error += float(
                    torch.sqrt(torch.square(pixel_errors).sum(dim=1)).sum().item()
                )
                seen += batch_count
                time.sleep(NN_YIELD_SECONDS)
            if progress_callback is not None:
                progress_callback(epoch + 1, epochs, epoch_loss / seen, epoch_error / seen)
        self.network.eval()
        self.ready = True
        try:
            self.torch.cuda.synchronize()
        except RuntimeError:
            pass

    @classmethod
    def trained(
        cls,
        images: Sequence[np.ndarray],
        gaze_features: Sequence[Sequence[float]],
        targets: Sequence[Sequence[float]],
        desktop_geometry: tuple[int, int, int, int],
        initial_state: dict[str, object] | None = None,
        epochs: int = NN_UPDATE_EPOCHS,
        progress_callback: Callable[[int, int, float, float], None] | None = None,
    ) -> "ImageGazeModel":
        model = cls()
        if initial_state is not None:
            model.network.load_state_dict(initial_state)
            model.ready = True
        model.fit(
            images, gaze_features, targets, desktop_geometry,
            epochs=epochs, progress_callback=progress_callback,
        )
        return model

    def state_dict(self) -> dict[str, object]:
        return {key: value.detach().cpu().clone() for key, value in self.network.state_dict().items()}

    def predict(
        self, images: np.ndarray, gaze_features: Sequence[float],
        desktop_geometry: tuple[int, int, int, int]
    ) -> tuple[float, float]:
        row = np.asarray(images, dtype=np.float32)
        feature_row = np.asarray(gaze_features, dtype=np.float32)
        expected = (2, 2, EYE_CROP_SIZE[1], EYE_CROP_SIZE[0])
        if (not self.ready or row.shape != expected
                or feature_row.shape != (DUAL_CAMERA_FEATURE_COUNT,)
                or not np.isfinite(row).all() or not np.isfinite(feature_row).all()):
            raise ValueError("Expected four eye crops and 22 finite gaze features")
        with self.torch.no_grad():
            prediction = self.network(
                self.torch.as_tensor(row.reshape(1, 2, 2, EYE_CROP_SIZE[1], EYE_CROP_SIZE[0]), device=self.device),
                self.torch.as_tensor(feature_row.reshape(1, -1), device=self.device),
            )[0].cpu().numpy()
        origin_x, origin_y, width, height = desktop_geometry
        return float(origin_x + prediction[0] * width), float(origin_y + prediction[1] * height)


def extract_eye_crops(
    frame: np.ndarray, landmarks: Sequence[Sequence[float]] | None
) -> np.ndarray | None:
    import cv2

    if landmarks is None or frame.ndim != 3 or frame.shape[2] != 3:
        return None
    points = np.asarray(landmarks, dtype=np.float64)
    if points.ndim != 2 or points.shape[0] < 478 or not np.isfinite(points).all():
        return None
    height, width = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    crops = []
    for first, second in ((33, 133), (362, 263)):
        a, b = points[[first, second]] * (width, height)
        center = (a + b) / 2
        eye_width = float(np.linalg.norm(b - a))
        if eye_width < 2:
            return None
        crop_width = eye_width * 1.8
        crop_height = eye_width * 1.1
        x1 = max(0, int(center[0] - crop_width / 2))
        x2 = min(width, int(center[0] + crop_width / 2))
        y1 = max(0, int(center[1] - crop_height / 2))
        y2 = min(height, int(center[1] + crop_height / 2))
        if x2 - x1 < 2 or y2 - y1 < 2:
            return None
        crop = cv2.resize(gray[y1:y2, x1:x2], EYE_CROP_SIZE, interpolation=cv2.INTER_AREA)
        crops.append(crop.astype(np.float32) / 255.0)
    return np.stack(crops)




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


def interactive_profile(
    features: Sequence[Sequence[float]],
    targets: Sequence[Sequence[float]],
    camera_ids: Sequence[str],
    camera_sizes: dict[str, tuple[int, int]],
    screens: Sequence[tuple[int, int, int, int]],
) -> CalibrationProfile:
    if len(camera_ids) != 2:
        raise ValueError("Interactive calibration needs exactly two cameras")
    matrix = np.asarray(features, dtype=np.float64)
    target_matrix = np.asarray(targets, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] != DUAL_CAMERA_FEATURE_COUNT:
        raise ValueError("Interactive features must have shape (n, 22)")
    if target_matrix.shape != (len(matrix), 2) or len(matrix) < 3:
        raise ValueError("Interactive calibration needs at least three feature/target pairs")
    if not np.isfinite(matrix).all() or not np.isfinite(target_matrix).all():
        raise ValueError("Interactive calibration contains non-finite values")
    per_camera = {
        serial: matrix[:, index * FEATURE_COUNT:(index + 1) * FEATURE_COUNT].tolist()
        for index, serial in enumerate(camera_ids)
    }
    profile = CalibrationProfile(per_camera, target_matrix.tolist(), camera_sizes, list(screens))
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


def points_on_screen(
    points: Sequence[Sequence[float]], screen: tuple[int, int, int, int]
) -> list[tuple[int, int]]:
    sx, sy, width, height = screen
    return [
        (round(float(point[0]) - sx), round(float(point[1]) - sy))
        for point in points
        if len(point) == 2
        and sx <= float(point[0]) < sx + width
        and sy <= float(point[1]) < sy + height
    ]


def calibration_target_groups_for_mode(
    mode: str,
    prior_session_targets: Sequence[tuple[float, float]],
    session_targets: Sequence[tuple[float, float]],
) -> tuple[tuple[str, Sequence[tuple[float, float]]], ...]:
    if mode == "all":
        return ("#facc15", prior_session_targets), ("#38bdf8", session_targets)
    if mode == "session":
        return (("#38bdf8", session_targets),)
    if mode == "hidden":
        return ()
    raise ValueError(f"Unknown calibration point mode: {mode}")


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


def select_cameras(
    cameras: Sequence[tuple[str, str]], requested_ids: Sequence[str] | None = None
) -> list[tuple[str, str]]:
    if requested_ids is None:
        if len(cameras) != 2:
            raise ValueError(
                f"Expected two C920 capture devices; found {len(cameras)}: {list(cameras)}. "
                "Specify the trained pair with --camera-ids ID ID."
            )
        return list(cameras)

    if len(requested_ids) != 2 or len(set(requested_ids)) != 2:
        raise ValueError("--camera-ids requires two distinct camera IDs")

    cameras_by_id = {serial: (serial, device) for serial, device in cameras}
    missing = [serial for serial in requested_ids if serial not in cameras_by_id]
    if missing:
        raise ValueError(
            f"Requested camera IDs not found: {missing}; available cameras: {sorted(cameras_by_id)}"
        )
    return [cameras_by_id[serial] for serial in requested_ids]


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


def moving_target_point(path: Sequence[Sequence[float]], index: int) -> tuple[float, float]:
    if not path:
        raise ValueError("Moving target path cannot be empty")
    timestamp, x, y = path[min(max(int(index), 0), len(path) - 1)]
    return float(x), float(y)


def current_mouse_target(point: Sequence[float], screens: Sequence[Sequence[int]]) -> tuple[float, float]:
    if len(point) != 2:
        raise ValueError("Mouse target must have two coordinates")
    x, y = clamp_to_screens(point, screens)
    return float(x), float(y)


def is_new_camera_pair(
    timestamps: Sequence[float], previous: Sequence[float] | None
) -> bool:
    return len(timestamps) == 2 and (
        previous is None
        or (len(previous) == 2 and all(current > old for current, old in zip(timestamps, previous)))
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
                np.testing.assert_array_equal(loaded.arrays()[0], features)
                first_camera, second_camera = features[:, :FEATURE_COUNT], features[:, FEATURE_COUNT:]
                reversed_features = np.concatenate((second_camera, first_camera), axis=1)
                reversed_profile = interactive_profile(
                    reversed_features, targets, ("53D5706F", "42FF666F"),
                    {"42FF666F": (640, 480), "53D5706F": (640, 480)},
                    [(0, 0, 1920, 1080), (1920, 0, 1920, 1080)],
                )
                np.testing.assert_array_equal(reversed_profile.arrays()[0], reversed_features)

        def test_profile_updates_after_each_new_interactive_pair(self) -> None:
            features = self.rng.normal(size=(5, DUAL_CAMERA_FEATURE_COUNT))
            targets = np.column_stack((500 + 100 * features[:, 0], 400 + 100 * features[:, 1]))
            camera_ids = ("42FF666F", "53D5706F")
            camera_sizes = {serial: (320, 240) for serial in camera_ids}
            screens = [(0, 0, 1920, 1080)]
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "calibration.json"
                for count in (3, 4, 5):
                    profile = interactive_profile(
                        features[:count], targets[:count], camera_ids, camera_sizes, screens
                    )
                    save_profile(path, profile)
                    loaded = load_profile(path)
                    self.assertEqual(len(loaded.targets), count)
                    np.testing.assert_allclose(loaded.targets[-1], targets[count - 1])

        def test_manual_full_fit_uses_full_dataset_fresh_weights_and_more_epochs(self) -> None:
            feature_training = np.random.default_rng(101).normal(size=(12, DUAL_CAMERA_FEATURE_COUNT))
            feature_targets = self.mapping(feature_training[:, :FEATURE_COUNT])
            images = self.rng.random(
                (40, 2, 2, EYE_CROP_SIZE[1], EYE_CROP_SIZE[0]), dtype=np.float32
            )
            image_features = self.rng.normal(size=(40, DUAL_CAMERA_FEATURE_COUNT)).astype(np.float32)
            image_targets = np.column_stack((np.linspace(50, 1800, 40), np.linspace(50, 1000, 40)))
            progress = []
            model = ImageGazeModel.trained(
                images, image_features, image_targets, (0, 0, 1920, 1080),
                initial_state=None, epochs=NN_FULL_EPOCHS,
                progress_callback=lambda *row: progress.append(row),
            )
            self.assertTrue(model.ready)
            self.assertGreater(NN_FULL_EPOCHS, NN_UPDATE_EPOCHS)
            self.assertGreater(len(images), NN_REPLAY_LIMIT // 16)
            self.assertEqual([row[:2] for row in progress], [
                (epoch, NN_FULL_EPOCHS) for epoch in range(1, NN_FULL_EPOCHS + 1)
            ])
            self.assertTrue(all(
                np.isfinite(loss) and loss >= 0 and np.isfinite(error) and error >= 0
                for _, _, loss, error in progress
            ))

        def test_window_shortcut_callback_is_a_single_interactive_action(self) -> None:
            sequence_callbacks = {
                "v": "_start_pointer_follow",
                "click": "_start_stationary",
                "t": "_toggle_calibration_points",
                "s": "_toggle_session_calibration_points",
                "a": "_start_full_data_training",
            }
            self.assertEqual(sequence_callbacks["v"], "_start_pointer_follow")
            self.assertEqual(sequence_callbacks["click"], "_start_stationary")
            self.assertEqual(sequence_callbacks["t"], "_toggle_calibration_points")
            self.assertEqual(sequence_callbacks["s"], "_toggle_session_calibration_points")
            self.assertEqual(sequence_callbacks["a"], "_start_full_data_training")

        def test_mouse_tracking_target_stays_on_a_real_monitor(self) -> None:
            screens = [(0, 0, 1920, 1080), (2000, 0, 1920, 1080)]
            self.assertEqual(current_mouse_target((2500, 600), screens), (2500.0, 600.0))
            self.assertTrue(any(
                x <= current_mouse_target((1960, 500), screens)[0] < x + width
                and y <= current_mouse_target((1960, 500), screens)[1] < y + height
                for x, y, width, height in screens
            ))
            with self.assertRaises(ValueError):
                current_mouse_target((1,), screens)

        def test_interactive_samples_require_new_frames_from_both_cameras(self) -> None:
            self.assertTrue(is_new_camera_pair((1.1, 1.2), (1.0, 1.1)))
            self.assertFalse(is_new_camera_pair((1.1, 1.2), (1.0, 1.2)))
            self.assertFalse(is_new_camera_pair((1.1, 1.2), (1.1, 1.1)))
            self.assertTrue(is_new_camera_pair((1.1, 1.2), None))

        def test_interactive_profile_is_saved_after_each_new_pair(self) -> None:
            features = self.rng.normal(size=(5, DUAL_CAMERA_FEATURE_COUNT))
            targets = np.column_stack((features[:, 0] * 100 + 500, features[:, 1] * 100 + 400))
            camera_ids = ("42FF666F", "53D5706F")
            camera_sizes = {serial: (320, 240) for serial in camera_ids}
            screens = [(0, 0, 1920, 1080)]
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "calibration.json"
                for count in (3, 4, 5):
                    save_profile(
                        path,
                        interactive_profile(features[:count], targets[:count], camera_ids, camera_sizes, screens),
                    )
                    loaded = load_profile(path)
                    self.assertEqual(len(loaded.targets), count)
                    np.testing.assert_allclose(loaded.targets[-1], targets[count - 1])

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

        def test_eye_crops_are_deterministic_and_fixed_size(self) -> None:
            points = np.full((478, 2), 0.5)
            points[33], points[133] = (0.3, 0.5), (0.4, 0.5)
            points[362], points[263] = (0.6, 0.5), (0.7, 0.5)
            frame = np.arange(480 * 640 * 3, dtype=np.uint8).reshape(480, 640, 3)
            first = extract_eye_crops(frame, points)
            second = extract_eye_crops(frame, points)
            self.assertEqual(first.shape, (2, EYE_CROP_SIZE[1], EYE_CROP_SIZE[0]))
            np.testing.assert_array_equal(first, second)
            self.assertTrue(np.isfinite(first).all())

        def test_full_archive_can_exceed_warm_fit_subset(self) -> None:
            image_count = 600
            full_images = self.rng.random(
                (image_count, 2, 2, EYE_CROP_SIZE[1], EYE_CROP_SIZE[0]), dtype=np.float32
            )
            full_features = self.rng.normal(size=(image_count, DUAL_CAMERA_FEATURE_COUNT))
            full_targets = np.column_stack((np.arange(image_count), np.arange(image_count)))
            fit_indices = np.arange(NN_REPLAY_LIMIT)
            fit_images, fit_features, fit_targets = (
                full_images[fit_indices], full_features[fit_indices], full_targets[fit_indices]
            )
            self.assertEqual(len(fit_images), NN_REPLAY_LIMIT)
            self.assertEqual(len(full_images), image_count)
            self.assertGreater(len(full_images), len(fit_images))
            t_points = points_on_screen(full_targets, (0, 0, 1000, 1000))
            self.assertEqual(len(t_points), image_count)
            # The worker receives separate complete archive arrays and bounded fit arrays.
            self.assertEqual(full_images.shape[0], image_count)
            self.assertEqual(fit_features.shape[0], NN_REPLAY_LIMIT)
            self.assertEqual(fit_targets.shape[0], NN_REPLAY_LIMIT)

        def test_background_snapshot_fits_both_regressors_and_optional_nn(self) -> None:
            features = self.rng.normal(size=(6, DUAL_CAMERA_FEATURE_COUNT))
            targets = self.mapping(features[:, :FEATURE_COUNT])
            image_samples = self.rng.random(
                (4, 2, 2, EYE_CROP_SIZE[1], EYE_CROP_SIZE[0]), dtype=np.float32
            )
            image_features = features[:len(image_samples)]
            joint, cameras, image_model, error = fit_model_snapshot(
                features, targets, image_samples, image_features, targets[:len(image_samples)],
                ("42FF666F", "53D5706F"), (0, 0, 1920, 1080),
            )
            self.assertIsNone(error)
            self.assertEqual(joint.feature_count, DUAL_CAMERA_FEATURE_COUNT)
            self.assertEqual(set(cameras), {"42FF666F", "53D5706F"})
            self.assertTrue(image_model.ready)
            prediction = joint.predict(features[0])
            np.testing.assert_allclose(prediction, targets[0], atol=2.0)
            joint_only, _, no_image_model, error = fit_model_snapshot(
                features, targets, [], [], [],
                ("42FF666F", "53D5706F"), (0, 0, 1920, 1080),
            )
            self.assertIsNone(error)
            self.assertIsNone(no_image_model)
            np.testing.assert_allclose(joint_only.predict(features[0]), targets[0], atol=2.0)
            image_failure = np.full(
                (3, 2, 2, EYE_CROP_SIZE[1], EYE_CROP_SIZE[0]), np.nan, dtype=np.float32
            )
            recovered_regression, _, failed_image_model, error = fit_model_snapshot(
                features, targets, image_failure, features[:3], targets[:3],
                ("42FF666F", "53D5706F"), (0, 0, 1920, 1080),
            )
            self.assertIsNotNone(recovered_regression)
            self.assertIsNone(failed_image_model)
            self.assertIn("image model", error)

        def test_cnn_warm_update_preserves_weights_and_uses_minibatches(self) -> None:
            model = ImageGazeModel()
            images = self.rng.random(
                (40, 2, 2, EYE_CROP_SIZE[1], EYE_CROP_SIZE[0]), dtype=np.float32
            )
            features = self.rng.normal(size=(40, DUAL_CAMERA_FEATURE_COUNT)).astype(np.float32)
            targets = np.column_stack((np.linspace(100, 1700, 40), np.linspace(100, 900, 40)))
            model.fit(images[:8], features[:8], targets[:8], (0, 0, 1920, 1080), epochs=1)
            old_state = model.state_dict()
            warm = ImageGazeModel.trained(
                images[8:], features[8:], targets[8:], (0, 0, 1920, 1080),
                initial_state=old_state, epochs=1,
            )
            self.assertTrue(warm.ready)
            for name, value in old_state.items():
                self.assertFalse(value.data_ptr() == warm.network.state_dict()[name].data_ptr())
            prediction = warm.predict(images[8], features[8], (0, 0, 1920, 1080))
            self.assertTrue(np.isfinite(prediction).all())

        def test_cuda_image_model_trains_and_predicts_four_eye_crops(self) -> None:
            model = ImageGazeModel()
            self.assertEqual(str(model.device), "cuda")
            images = self.rng.random((6, 2, 2, EYE_CROP_SIZE[1], EYE_CROP_SIZE[0]), dtype=np.float32)
            features = self.rng.normal(size=(6, DUAL_CAMERA_FEATURE_COUNT))
            targets = np.column_stack((np.linspace(100, 1700, 6), np.linspace(100, 900, 6)))
            model.fit(images, features, targets, (0, 0, 1920, 1080))
            prediction = model.predict(images[0], features[0], (0, 0, 1920, 1080))
            self.assertEqual(len(prediction), 2)
            self.assertTrue(np.isfinite(prediction).all())

        def test_saved_calibration_points_filter_and_translate_per_screen(self) -> None:
            points = [(100, 80), (2200, 120), (1000, 700), (-1, 20)]
            self.assertEqual(
                points_on_screen(points, (0, 0, 1920, 1080)),
                [(100, 80), (1000, 700)],
            )
            self.assertEqual(
                points_on_screen(points, (1920, 0, 1920, 1080)),
                [(280, 120)],
            )

        def test_calibration_point_modes_keep_prior_and_session_groups_distinct(self) -> None:
            prior_session_targets = [(100.0, 80.0)]
            session_targets = [(220.0, 120.0)]
            self.assertEqual(
                calibration_target_groups_for_mode("all", prior_session_targets, session_targets),
                (("#facc15", prior_session_targets), ("#38bdf8", session_targets)),
            )
            self.assertEqual(
                calibration_target_groups_for_mode("session", prior_session_targets, session_targets),
                (("#38bdf8", session_targets),),
            )
            self.assertEqual(
                calibration_target_groups_for_mode("hidden", prior_session_targets, session_targets),
                (),
            )
            with self.assertRaises(ValueError):
                calibration_target_groups_for_mode("unknown", prior_session_targets, session_targets)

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
                for path_index, (_, x, y) in enumerate(path):
                    self.assertEqual(moving_target_point(path, path_index), (x, y))
                self.assertEqual(moving_target_point(path, -1), (path[0][1], path[0][2]))
                self.assertEqual(moving_target_point(path, len(path)), (path[-1][1], path[-1][2]))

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

        def test_camera_selection_preserves_trained_order_and_ignores_extras(self) -> None:
            cameras = [
                ("42FF666F", "/dev/first"),
                ("53D5706F", "/dev/second"),
                ("C920", "/dev/third"),
            ]
            selected = select_cameras(cameras, ("53D5706F", "42FF666F"))
            self.assertEqual(selected, [cameras[1], cameras[0]])
            self.assertEqual(select_cameras(cameras[:2]), cameras[:2])

        def test_camera_selection_rejects_ambiguous_or_missing_pair(self) -> None:
            cameras = [("left", "/dev/left"), ("right", "/dev/right"), ("extra", "/dev/extra")]
            for requested in (("left",), ("left", "left"), ("missing", "right")):
                with self.subTest(requested=requested), self.assertRaises(ValueError):
                    select_cameras(cameras, requested)
            with self.assertRaisesRegex(ValueError, "--camera-ids"):
                select_cameras(cameras)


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


def _run_gui(args: argparse.Namespace, cameras: Sequence[tuple[str, str]]) -> None:
    try:
        import cv2
        import mediapipe as mp
        from PySide6.QtCore import Qt, QTimer, QThread, Signal
        from PySide6.QtGui import QColor, QCursor, QImage, QPainter, QPixmap, QPen, QKeySequence, QShortcut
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
            self.capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self.capture.set(cv2.CAP_PROP_FPS, 60)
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
            self.previous_eye_crops: np.ndarray | None = None
            self.last_read_success = False
            self.reported_fps = float(self.capture.get(cv2.CAP_PROP_FPS))
            self.frame_index = 0
            for _ in range(15):
                self.capture.grab()

        def read(self) -> tuple[np.ndarray, np.ndarray | None, float, np.ndarray | None]:
            okay, bgr = self.capture.read()
            capture_time = time.monotonic()
            if not okay:
                self.last_read_success = False
                self.previous_features = None
                self.previous_landmarks = None
                self.previous_eye_crops = None
                return np.zeros((self.height, self.width, 3), dtype=np.uint8), None, capture_time, None
            self.last_read_success = True
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = self.landmarker.detect_for_video(image, self.frame_index * 33)
            self.frame_index += 1
            features = None
            self.previous_landmarks = None
            self.previous_eye_crops = None
            if result.face_landmarks and result.facial_transformation_matrixes:
                face = result.face_landmarks[0]
                self.previous_landmarks = np.asarray([(point.x, point.y) for point in face])
                features = extract_gaze_features(
                    face,
                    result.facial_transformation_matrixes[0],
                    (self.width, self.height),
                )
                self.previous_eye_crops = extract_eye_crops(rgb, self.previous_landmarks)
            self.previous_features = features
            return rgb, features, capture_time, self.previous_eye_crops

        def close(self) -> None:
            self.capture.release()
            self.landmarker.close()

    class CameraThread(QThread):
        failure = Signal(str, str)

        def __init__(self, worker: CameraWorker) -> None:
            super().__init__()
            self.worker = worker
            self.running = True
            self.frame: list[object] = [0.0, None, None, None, None]
            self.lock = Lock()
            self.frame_count = 0
            self.first_frame_time: float | None = None
            self.last_frame_time: float | None = None

        def run(self) -> None:
            while self.running:
                try:
                    frame, features, timestamp, eye_crops = self.worker.read()
                    with self.lock:
                        self.frame = [
                            timestamp,
                            frame,
                            features,
                            self.worker.previous_landmarks,
                            eye_crops,
                        ]
                        if self.worker.last_read_success:
                            self.frame_count += 1
                            if self.first_frame_time is None:
                                self.first_frame_time = timestamp
                            self.last_frame_time = timestamp
                except Exception as exc:
                    self.failure.emit(self.worker.serial, str(exc))
                    self.running = False

        def snapshot(self) -> tuple[float, np.ndarray | None, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
            with self.lock:
                timestamp, frame, features, landmarks, eye_crops = self.frame
                return (
                    timestamp,
                    None if frame is None else frame.copy(),
                    None if features is None else features.copy(),
                    None if landmarks is None else landmarks.copy(),
                    None if eye_crops is None else eye_crops.copy(),
                )

        def rate_stats(self) -> tuple[int, float]:
            with self.lock:
                count = self.frame_count
                span = (
                    0.0 if self.first_frame_time is None or self.last_frame_time is None
                    else self.last_frame_time - self.first_frame_time
                )
            return count, 0.0 if span <= 0 else (count - 1) / span

        def stop(self) -> None:
            self.running = False
            self.wait(5000)
            self.worker.close()

    class ModelTrainingThread(QThread):
        completed = Signal(object, int, str)
        progress = Signal(int, int, float, float)

        def __init__(
            self,
            features: Sequence[Sequence[float]], feature_targets: Sequence[Sequence[float]],
            images: Sequence[np.ndarray], image_features: Sequence[Sequence[float]],
            image_targets: Sequence[Sequence[float]],
            geometry: tuple[int, int, int, int], generation: int, archive_path: Path,
            camera_ids: Sequence[str], screens: Sequence[Sequence[int]],
            image_initial_state: dict[str, object] | None,
            image_epochs: int,
            full_image_fit: bool,
            archive_images: Sequence[np.ndarray],
            archive_image_features: Sequence[Sequence[float]],
            archive_image_targets: Sequence[Sequence[float]],
            archive_features: Sequence[Sequence[float]],
            archive_feature_targets: Sequence[Sequence[float]],
        ) -> None:
            super().__init__()
            self.features = features
            self.feature_targets = feature_targets
            self.images = images
            self.image_features = image_features
            self.image_targets = image_targets
            self.geometry = geometry
            self.generation = generation
            self.archive_path = archive_path
            self.camera_ids = tuple(camera_ids)
            self.screens = np.asarray(screens, dtype=np.int64)
            self.image_initial_state = image_initial_state
            self.image_epochs = image_epochs
            self.full_image_fit = full_image_fit
            self.archive_images = archive_images
            self.archive_image_features = archive_image_features
            self.archive_image_targets = archive_image_targets
            self.archive_features = archive_features
            self.archive_feature_targets = archive_feature_targets

        def run(self) -> None:
            try:
                self.features = np.asarray(self.features, dtype=np.float64)
                self.feature_targets = np.asarray(self.feature_targets, dtype=np.float64)
                self.images = np.asarray(self.images, dtype=np.float32)
                self.image_features = np.asarray(self.image_features, dtype=np.float32)
                self.image_targets = np.asarray(self.image_targets, dtype=np.float32)
                if self.features.ndim != 2 or self.features.shape[1] != DUAL_CAMERA_FEATURE_COUNT:
                    raise ValueError("Regression training snapshot has an invalid feature shape")
                if self.feature_targets.shape != (len(self.features), 2):
                    raise ValueError("Regression training snapshot has mismatched targets")
                if len(self.images) == 0:
                    self.images = np.empty((0, 2, 2, EYE_CROP_SIZE[1], EYE_CROP_SIZE[0]), dtype=np.float32)
                    self.image_features = np.empty((0, DUAL_CAMERA_FEATURE_COUNT), dtype=np.float32)
                    self.image_targets = np.empty((0, 2), dtype=np.float32)
                if self.images.ndim != 5 or self.images.shape[1:] != (2, 2, EYE_CROP_SIZE[1], EYE_CROP_SIZE[0]):
                    raise ValueError("NN training snapshot has invalid eye-image shape")
                if self.image_features.shape != (len(self.images), DUAL_CAMERA_FEATURE_COUNT):
                    raise ValueError("NN snapshot has mismatched image features")
                if self.image_targets.shape != (len(self.images), 2):
                    raise ValueError("NN training snapshot has mismatched images and targets")
                self.archive_path.parent.mkdir(parents=True, exist_ok=True)
                temporary = self.archive_path.with_name(
                    f".{self.archive_path.stem}.{os.getpid()}.{self.generation}.tmp.npz"
                )
                try:
                    archive_images = np.asarray(self.archive_images, dtype=np.float32)
                    archive_image_features = np.asarray(self.archive_image_features, dtype=np.float32)
                    archive_image_targets = np.asarray(self.archive_image_targets, dtype=np.float32)
                    archive_features = np.asarray(self.archive_features, dtype=np.float64)
                    archive_feature_targets = np.asarray(self.archive_feature_targets, dtype=np.float64)
                    if archive_images.ndim != 5 or archive_images.shape[1:] != (2, 2, EYE_CROP_SIZE[1], EYE_CROP_SIZE[0]):
                        raise ValueError("Full image archive has an invalid shape")
                    if archive_image_features.shape != (len(archive_images), DUAL_CAMERA_FEATURE_COUNT):
                        raise ValueError("Full image archive is missing paired gaze features")
                    if archive_image_targets.shape != (len(archive_images), 2):
                        raise ValueError("Full image archive has mismatched targets")
                    np.savez_compressed(
                        temporary,
                        images=archive_images,
                        targets=archive_image_targets,
                        image_features=archive_image_features,
                        features=archive_features,
                        feature_targets=archive_feature_targets,
                        camera_ids=np.asarray(self.camera_ids),
                        screen_geometries=self.screens,
                    )
                    os.replace(temporary, self.archive_path)
                finally:
                    if temporary.exists():
                        temporary.unlink()
                joint_model, camera_models, image_model, errors = fit_model_snapshot(
                    self.features, self.feature_targets, self.images,
                    self.image_features, self.image_targets, self.camera_ids, self.geometry,
                    self.image_initial_state, self.image_epochs,
                    self._report_image_progress if self.full_image_fit else None,
                )
                self.completed.emit(
                    (joint_model, camera_models, image_model), self.generation,
                    errors or "",
                )
            except Exception as exc:
                self.completed.emit(None, self.generation, str(exc))

        def _report_image_progress(
            self, epoch: int, total_epochs: int, loss: float, mean_pixel_error: float
        ) -> None:
            self.progress.emit(epoch, total_epochs, loss, mean_pixel_error)
            print(
                f"Full-data CNN epoch {epoch}/{total_epochs} | "
                f"training MSE (normalized) {loss:.6f} | "
                f"mean training error {mean_pixel_error:.1f} px",
                file=sys.stderr if args.jsonl else sys.stdout,
                flush=True,
            )

    class CalibrationCanvas(QWidget):
        def __init__(self, owner: object, camera_ids: Sequence[str], geometry: tuple[int, int, int, int], screen_index: int = 0) -> None:
            super().__init__()
            self.owner = owner
            self.calibration_points_image: QImage | None = None

            self.screen_geometry = geometry
            self.screen_index = screen_index
            self.camera_ids = list(camera_ids)
            self.preview_images: dict[str, QImage] = {}

        def resizeEvent(self, event: object) -> None:
            super().resizeEvent(event)
            if self.owner.calibration_point_mode != "hidden":
                self.owner._rebuild_calibration_point_images()

        def mousePressEvent(self, event: object) -> None:
            if event.button() == Qt.MouseButton.LeftButton:
                sx, sy, _, _ = self.screen_geometry
                point = (float(sx + event.position().x()), float(sy + event.position().y()))
                self.owner._start_stationary(point)
                event.accept()
                return
            super().mousePressEvent(event)

        def mouseMoveEvent(self, event: object) -> None:
            sx, sy, _, _ = self.screen_geometry
            self.owner._on_canvas_mouse_move(
                (float(sx + event.position().x()), float(sy + event.position().y()))
            )
            super().mouseMoveEvent(event)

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
            painter.drawText(24, 32, "BattleGazer · Esc: quit")
            painter.drawText(24, 58, f"v - follow your mouse pointer for {INTERACTION_SECONDS:.0f} seconds")
            painter.drawText(24, 82, f"Mouse click - stationary target here, {INTERACTION_SECONDS:.0f} seconds")
            painter.drawText(
                24, 106,
                "t - hide all saved targets" if owner.calibration_point_mode == "all"
                else "t - show all saved targets",
            )
            painter.drawText(
                24, 130,
                "s - hide this session's targets" if owner.calibration_point_mode == "session"
                else "s - show this session's targets",
            )
            painter.drawText(24, 154, f"a - full-data CNN training ({NN_FULL_EPOCHS} epochs; can take a while)")
            painter.setPen(QColor("#4ade80" if owner.model_ready else "#94a3b8"))
            painter.drawText(24, 178, "Feature model: green + crosshair")
            nn_ready = owner.nn_model is not None
            nn_training = owner.model_training_thread is not None
            painter.setPen(QColor("#c4b5fd" if nn_ready else "#94a3b8"))
            painter.drawText(
                24, 202,
                "PyTorch CUDA NN: purple circle" + (" · training" if nn_training else ""),
            )
            ready = owner.camera_thread_started and all(
                owner.camera_frames.get(serial, (0, None, None, None, None))[1] is not None
                for serial in owner.camera_ids
            )
            painter.setPen(QColor("#4ade80" if ready else "#f87171"))
            fps = " · ".join(
                f"{serial} {owner.camera_threads[serial].rate_stats()[1]:.0f} FPS"
                for serial in owner.camera_ids
            )
            painter.drawText(
                24, 226,
                f"Both cameras tracking · {fps}" if ready else "Waiting for both cameras",
            )

            sx, sy, sw, sh = self.screen_geometry
            target = owner.interactive_target
            if target is not None and sx <= target[0] < sx + sw and sy <= target[1] < sy + sh:
                x, y = round(target[0] - sx), round(target[1] - sy)
                color = QColor("#38bdf8" if owner.interactive_kind == "moving" else "#fbbf24")
                painter.setPen(QPen(color, 3))
                painter.setBrush(color)
                painter.drawEllipse(x - 11, y - 11, 22, 22)
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawEllipse(x - 21, y - 21, 42, 42)

            if owner.calibration_point_mode != "hidden":
                image = self.calibration_points_image
                if image is not None:
                    painter.drawImage(0, 0, image)

            nn_estimate = owner.nn_prediction
            if nn_estimate is not None:
                if sx <= nn_estimate[0] < sx + sw and sy <= nn_estimate[1] < sy + sh:
                    nx, ny = round(nn_estimate[0] - sx), round(nn_estimate[1] - sy)
                    painter.setPen(QPen(QColor("#c4b5fd"), 3))
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                    painter.drawEllipse(nx - 12, ny - 12, 24, 24)
            estimate = owner.gaze_filter.value
            if estimate is not None:
                if sx <= estimate[0] < sx + sw and sy <= estimate[1] < sy + sh:
                    x, y = round(estimate[0] - sx), round(estimate[1] - sy)
                    painter.setPen(QPen(QColor("#4ade80"), 3))
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                    painter.drawEllipse(x - 10, y - 10, 20, 20)
                    painter.drawLine(x - 15, y, x + 15, y)
                    painter.drawLine(x, y - 15, x, y + 15)
            painter.setPen(QColor("#f8fafc"))
            painter.drawText(24, self.height() - 76, owner.message)
            if owner.training_progress is not None:
                painter.setPen(QColor("#c4b5fd"))
                painter.drawText(24, self.height() - 52, owner.training_progress)
            painter.setPen(QColor("#94a3b8"))
            painter.drawText(
                24, self.height() - 28,
                f"CNN targets: {len(owner.saved_image_targets)} · fit batch: {len(owner.nn_samples)} · regression rows: {len(owner.calibration_targets)}"
            )
            painter.end()


    class CalibrationWindow(QMainWindow):
        def __init__(self) -> None:
            super().__init__()
            self.setWindowTitle("BattleGazer")
            self.setWindowFlags(Qt.WindowType.FramelessWindowHint | Qt.WindowType.Window)
            self.camera_ids = [serial for serial, _ in cameras]
            self.camera_workers = []
            self.camera_frames: dict[str, tuple[float, np.ndarray | None, np.ndarray | None, np.ndarray | None, np.ndarray | None]] = {}
            self.last_collected_pair: tuple[float, float] | None = None
            self.camera_sizes: dict[str, tuple[int, int]] = {}
            for index, (serial, device) in enumerate(cameras):
                worker = CameraWorker(serial, device, args.model, index)
                self.camera_sizes[serial] = (worker.width, worker.height)
                self.camera_workers.append(worker)
                self.camera_frames[serial] = (0.0, None, None, None, None)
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
            self.nn_filter = GazeFilter()
            self.calibration_point_mode = "hidden"
            self.interactive_target: tuple[float, float] | None = None
            self.interactive_kind: str | None = None
            self.interactive_origin = 0.0
            self.interactive_samples: list[
                tuple[tuple[float, float], np.ndarray, np.ndarray | None, np.ndarray | None]
            ] = []
            self.interactive_fit_seconds = 0.0
            self.calibration_features: list[np.ndarray] = []
            self.calibration_targets: list[tuple[float, float]] = []
            self.nn_samples: list[np.ndarray] = []
            self.nn_features: list[np.ndarray] = []
            self.nn_targets: list[tuple[float, float]] = []
            self.saved_image_targets: list[tuple[float, float]] = []
            self.prior_session_image_targets: list[tuple[float, float]] = []
            self.session_image_targets: list[tuple[float, float]] = []


            self.nn_model = None
            self.model_training_thread: QThread | None = None
            self.model_training_generation = 0
            self.model_training_image_generation = 0
            self.model_training_completions = 0
            self.model_training_pending = False
            self.full_training_pending = False
            self.full_training_active = False
            self.training_progress: str | None = None
            self.nn_prediction: tuple[float, float] | None = None
            self.last_interactive_pair: tuple[float, float] | None = None
            self.model_ready = False
            self.phase = "uncalibrated"
            self.profile: CalibrationProfile | None = None
            self.message = "Ready. Press v or click to add calibration samples."
            self._build_ui()
            if args.profile.exists():
                self._load_existing_profile()
            self.prior_session_image_targets = list(self.saved_image_targets)
            self.camera_threads = {
                worker.serial: CameraThread(worker) for worker in self.camera_workers
            }
            for camera_thread in self.camera_threads.values():
                camera_thread.failure.connect(self._on_camera_failure)
            self.camera_thread_started = False
            self.timer = QTimer(self)
            self.timer.timeout.connect(self._update_frame)
            self.timer.start(20)
            if self.model_training_pending:
                self._start_model_training()
            self.smoke_pairs = 0
            self.smoke_nn_predictions = 0
            self.smoke_feature_predictions = 0
            self.smoke_valid = {serial: 0 for serial in self.camera_ids}
            self.smoke_duration = args.smoke_duration
            if args.smoke_test:
                QTimer.singleShot(round(self.smoke_duration * 1000), self._finish_smoke_test)

        def _finish_smoke_test(self) -> None:
            frames = {
                serial: self.camera_threads[serial].snapshot() for serial in self.camera_ids
            }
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
                    "camera_sizes": self.camera_sizes,
                    "nn_ready": self.nn_model is not None,
                    "nn_prediction_valid": self.nn_prediction is not None,                    "nn_prediction_count": self.smoke_nn_predictions,                    "feature_prediction_count": self.smoke_feature_predictions,
                    "nn_training_samples": len(self.nn_samples),                    "saved_image_samples": len(self.saved_image_targets),
                    "feature_training_samples": len(self.calibration_features),
                    "model_training_completions": self.model_training_completions,
                    "requested_fps": {
                        worker.serial: worker.reported_fps for worker in self.camera_workers
                    },
                    "paired_samples": self.smoke_pairs,
                    "valid_frames": self.smoke_valid,
                    "frame_rate": {
                        serial: {
                            "processed_frames": self.camera_threads[serial].rate_stats()[0],
                            "measured_fps": round(self.camera_threads[serial].rate_stats()[1], 2),
                        }
                        for serial in self.camera_ids
                    },
                }),
                flush=True,
            )
            self.timer.stop()
            for camera_thread in self.camera_threads.values():
                camera_thread.stop()
            for canvas in self.display_canvases:
                canvas.close()
            QApplication.quit()

        def _build_ui(self) -> None:
            self.display_canvases = [
                CalibrationCanvas(self, self.camera_ids, geometry, index)
                for index, geometry in enumerate(self.screens)
            ]
            self.canvas = self.display_canvases[0]
            self.canvas.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
            self.shortcuts = []
            for canvas in self.display_canvases:
                canvas.setMouseTracking(True)
            for sequence, callback in (
                (QKeySequence("v"), self._start_pointer_follow),
                (QKeySequence("t"), self._toggle_calibration_points),
                (QKeySequence("s"), self._toggle_session_calibration_points),
                (QKeySequence("a"), self._start_full_data_training),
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

        def _rebuild_calibration_point_images(self) -> None:
            for canvas in self.display_canvases:
                image = QImage(
                    canvas.width(), canvas.height(), QImage.Format.Format_ARGB32_Premultiplied
                )
                image.fill(Qt.GlobalColor.transparent)
                point_painter = QPainter(image)
                point_painter.setRenderHint(QPainter.RenderHint.Antialiasing)
                point_painter.setPen(Qt.PenStyle.NoPen)
                target_groups = calibration_target_groups_for_mode(
                    self.calibration_point_mode,
                    self.prior_session_image_targets,
                    self.session_image_targets,
                )
                for color, targets in target_groups:
                    point_painter.setBrush(QColor(color))
                    for x, y in points_on_screen(targets, canvas.screen_geometry):
                        point_painter.drawEllipse(x - 4, y - 4, 8, 8)
                point_painter.end()
                canvas.calibration_points_image = image

        def _toggle_calibration_points(self) -> None:
            self.calibration_point_mode = (
                "hidden" if self.calibration_point_mode == "all" else "all"
            )
            if self.calibration_point_mode == "all":
                self._rebuild_calibration_point_images()
            state = "shown" if self.calibration_point_mode == "all" else "hidden"
            self.message = f"All saved calibration points {state}."
            self._update_canvases()

        def _toggle_session_calibration_points(self) -> None:
            self.calibration_point_mode = (
                "hidden" if self.calibration_point_mode == "session" else "session"
            )
            if self.calibration_point_mode == "session":
                self._rebuild_calibration_point_images()
            state = "shown" if self.calibration_point_mode == "session" else "hidden"
            self.message = f"This session's calibration points {state}."
            self._update_canvases()

        def _show_overlays(self) -> None:
            for screen, canvas in zip(QApplication.screens(), self.display_canvases):
                canvas.setWindowFlags(
                    Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint
                )
                canvas.winId()
                canvas.windowHandle().setScreen(screen)
                canvas.setGeometry(screen.geometry())
                canvas.showFullScreen()
                canvas.raise_()
            if self.calibration_point_mode != "hidden":
                self._rebuild_calibration_point_images()
            self._update_canvases()
            for camera_thread in self.camera_threads.values():
                camera_thread.start()
            self.camera_thread_started = True

        def _update_canvases(self) -> None:
            for canvas in self.display_canvases:
                canvas.update()

        def _nn_samples_path(self) -> Path:
            return args.profile.with_name("nn-" + args.profile.stem + ".npz")

        def _save_nn_samples(self) -> None:
            if len(self.nn_samples) == len(self.nn_targets) and (self.nn_samples or self.calibration_features):

                self._save_nn_samples_to_path(self._nn_samples_path())

        def _save_nn_samples_to_path(self, path: Path) -> None:
            if len(self.nn_samples) != len(self.nn_targets):
                return
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_name(f".{path.stem}.{os.getpid()}.tmp.npz")
            try:
                np.savez_compressed(
                    temporary,
                    images=np.asarray(self.nn_samples, dtype=np.float32).reshape(
                        len(self.nn_samples), 2, 2, EYE_CROP_SIZE[1], EYE_CROP_SIZE[0]
                    ),
                    targets=np.asarray(self.nn_targets, dtype=np.float32).reshape(-1, 2),
                    image_features=np.asarray(self.nn_features, dtype=np.float32).reshape(-1, DUAL_CAMERA_FEATURE_COUNT),
                    camera_ids=np.asarray(self.camera_ids),
                    screen_geometries=np.asarray(self.screens, dtype=np.int64),
                    features=np.asarray(self.calibration_features, dtype=np.float64).reshape(-1, DUAL_CAMERA_FEATURE_COUNT),
                    feature_targets=np.asarray(self.calibration_targets, dtype=np.float64).reshape(-1, 2),
                )
                os.replace(temporary, path)
            finally:
                if temporary.exists():
                    temporary.unlink()

        def _start_model_training(self, full_image_fit: bool = False) -> None:
            if self.model_training_thread is not None and self.model_training_thread.isRunning():
                self.model_training_pending = True
                return
            if len(self.calibration_features) < 3:
                return
            images = tuple(self.nn_samples)
            image_features = tuple(self.nn_features)
            image_targets = tuple(self.nn_targets)
            image_sample_generation = len(images)
            features = tuple(self.calibration_features)
            feature_targets = tuple(self.calibration_targets)
            archive_images = tuple(self.nn_samples)
            archive_image_features_full = tuple(self.nn_features)
            archive_image_targets_full = tuple(self.nn_targets)
            archive_features_full = tuple(self.calibration_features)
            archive_feature_targets_full = tuple(self.calibration_targets)
            image_initial_state = None if full_image_fit else (
                self.nn_model.state_dict()
                if self.nn_model is not None and self.nn_model.ready else None
            )
            if not full_image_fit and len(images) > NN_REPLAY_LIMIT:
                rng = np.random.default_rng()
                if image_initial_state is None:
                    selected = np.sort(rng.choice(len(images), NN_REPLAY_LIMIT, replace=False))
                else:
                    new_start = min(self.model_training_image_generation, len(images))
                    new_indices = np.arange(new_start, len(images))
                    if len(new_indices) > NN_REPLAY_LIMIT:
                        new_indices = new_indices[-NN_REPLAY_LIMIT:]
                    replay_count = max(0, NN_REPLAY_LIMIT - len(new_indices))
                    old_pool = np.arange(new_start)
                    replay = (
                        rng.choice(old_pool, min(replay_count, len(old_pool)), replace=False)
                        if replay_count and len(old_pool) else np.empty(0, dtype=np.int64)
                    )
                    selected = np.sort(np.concatenate((replay, new_indices)))
                images = tuple(images[index] for index in selected)
                image_features = tuple(image_features[index] for index in selected)
                image_targets = tuple(image_targets[index] for index in selected)
            self.model_training_generation = len(features)
            self.model_training_pending = False
            thread = ModelTrainingThread(
                features, feature_targets, images, image_features, image_targets,
                self.screen_geometry, self.model_training_generation,
                self._nn_samples_path(), self.camera_ids, self.screens,
                image_initial_state, NN_FULL_EPOCHS if full_image_fit else NN_UPDATE_EPOCHS,
                full_image_fit,
                archive_images, archive_image_features_full, archive_image_targets_full,
                archive_features_full, archive_feature_targets_full,
            )
            thread.completed.connect(self._on_model_training_complete)
            thread.progress.connect(self._on_model_training_progress)
            thread.finished.connect(self._on_model_training_finished)
            self.model_training_image_generation = image_sample_generation
            self.model_training_thread = thread
            self.full_training_active = full_image_fit
            update_kind = (
                "full-data fit" if full_image_fit
                else "warm update" if image_initial_state is not None else "initial fit"
            )
            fit_sample_count = len(images)
            self.training_progress = "Full-data CNN training starting." if full_image_fit else None
            self.message = (
                f"Background {update_kind}: {len(features)} regression samples; "
                f"CNN fitting on {fit_sample_count} of {image_sample_generation} saved samples, "
                f"{NN_FULL_EPOCHS if full_image_fit else NN_UPDATE_EPOCHS} epochs, "
                f"mini-batches of {NN_BATCH_SIZE}."
            )
            thread.start()

        def _on_model_training_progress(
            self, epoch: int, total_epochs: int, loss: float, mean_pixel_error: float
        ) -> None:
            self.training_progress = (
                f"Full-data CNN epoch {epoch}/{total_epochs} · "
                f"training MSE (normalized) {loss:.6f} · "
                f"mean training error {mean_pixel_error:.1f} px"
            )
            self._update_canvases()

        def _start_full_data_training(self) -> None:
            if self.model_training_thread is not None and self.model_training_thread.isRunning():
                self.full_training_pending = True
                self.model_training_pending = True
                self.message = "Full-data training queued after the current model update."
                self._update_canvases()
                return
            if len(self.calibration_features) < 3 or len(self.nn_samples) < 3:
                self.message = "Collect at least three complete eye-image samples before full-data training."
                self._update_canvases()
                return
            self.model_training_pending = False
            self._start_model_training(full_image_fit=True)

        def _on_model_training_complete(
            self, models: object, generation: int, error: str
        ) -> None:
            self.model_training_completions += 1
            full_training_completed = self.full_training_active
            self.full_training_active = False
            if models is not None and generation >= self.model_training_generation:
                joint_model, camera_models, image_model = models
                if joint_model is not None and camera_models is not None:
                    self.model = joint_model
                    self.camera_models = camera_models
                    self.model_errors = {serial: 1.0 for serial in self.camera_ids}
                    self.model_ready = True
                if image_model is not None:
                    self.nn_model = image_model
                if error:
                    self.message = f"Model update partial; keeping failed branch unchanged: {error}"
                else:
                    self.message = f"Models updated from {generation} feature samples."
            elif error:
                self.message = f"Model update failed; keeping previous predictions: {error}"
            if full_training_completed:
                if models is not None and generation >= self.model_training_generation and image_model is not None:
                    self.training_progress = "Full-data CNN training complete."
                else:
                    self.training_progress = "Full-data CNN training failed; see status above."
            if (len(self.calibration_features) > generation
                    or len(self.nn_samples) > self.model_training_image_generation):
                self.model_training_pending = True
            self._update_canvases()

        def _on_model_training_finished(self) -> None:
            thread = self.sender()
            if thread is not None:
                thread.deleteLater()
            if self.model_training_thread is thread:
                self.model_training_thread = None
            if self.model_training_pending and len(self.calibration_features) >= 3:
                full_fit = self.full_training_pending
                self.model_training_pending = False
                self.full_training_pending = False
                self._start_model_training(full_image_fit=full_fit)

        def _load_nn_samples(self) -> None:
            path = self._nn_samples_path()
            if not path.exists():
                return
            try:
                with np.load(path) as saved:
                    images = np.asarray(saved["images"], dtype=np.float32)
                    image_features = (
                        np.asarray(saved["image_features"], dtype=np.float32)
                        if "image_features" in saved else None
                    )
                    targets = np.asarray(saved["targets"], dtype=np.float32)
                    camera_ids = tuple(map(str, saved["camera_ids"].tolist()))
                    screen_geometries = np.asarray(saved["screen_geometries"], dtype=np.int64)
                    features = np.asarray(saved["features"], dtype=np.float64) if "features" in saved else None
                    feature_targets = (
                        np.asarray(saved["feature_targets"], dtype=np.float64)
                        if "feature_targets" in saved else None
                    )
                if (camera_ids == tuple(self.camera_ids)
                        and np.array_equal(screen_geometries, np.asarray(self.screens, dtype=np.int64))
                        and images.ndim == 5 and images.shape[1:] == (2, 2, EYE_CROP_SIZE[1], EYE_CROP_SIZE[0])
                        and targets.shape == (len(images), 2)
                        and image_features is not None
                        and image_features.shape == (len(images), DUAL_CAMERA_FEATURE_COUNT)
                        and np.isfinite(images).all() and np.isfinite(targets).all()
                        and (features is None or (
                            features.ndim == 2 and features.shape[1] == DUAL_CAMERA_FEATURE_COUNT
                            and feature_targets is not None
                            and feature_targets.shape == (len(features), 2)
                            and np.isfinite(features).all() and np.isfinite(feature_targets).all()
                        ))):
                    if len(images) >= len(self.nn_samples):
                        self.nn_samples = [row.copy() for row in images]
                        self.nn_features = [row.copy() for row in image_features]
                        self.nn_targets = [tuple(map(float, row)) for row in targets]
                        self.saved_image_targets = list(self.nn_targets)

                    if features is not None and len(features) > len(self.calibration_features):
                        self.calibration_features = [row.copy() for row in features]
                        self.calibration_targets = [tuple(map(float, row)) for row in feature_targets]
                    self.message = (
                        f"Loaded {len(images)} image and "
                        f"{len(self.calibration_features)} feature samples."
                    )
                    if len(self.calibration_features) >= 3:
                        self.model_training_pending = True
                else:
                    self.message = "Saved NN samples lack paired features; collect a new batch to retrain the CNN."
            except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
                self.message = f"Could not load NN training samples: {exc}"

        def _load_existing_profile(self) -> None:
            try:
                self.profile = load_profile(args.profile)
            except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
                self.message = f"Could not load calibration: {exc}. Start calibration."
                return
            if (
                tuple(self.profile.camera_sizes) != tuple(self.camera_ids)
                or self.profile.camera_sizes != self.camera_sizes
            ):
                self.profile = None
                self.message = "Camera serials, order, or resolutions changed; calibrate again."
                return
            if self.profile.screen_geometries != self.screens:
                self.message = "Monitor geometry changed; recalibrate before using this profile."
                return
            features, targets = self.profile.arrays()
            self.calibration_features = [row.copy() for row in features]
            self.calibration_targets = [tuple(map(float, target)) for target in targets]
            self._load_nn_samples()
            if self.calibration_point_mode != "hidden":
                self._rebuild_calibration_point_images()
            self.model_training_pending = len(self.calibration_features) >= 3
            self.phase = "live" if self.model_ready else "uncalibrated"
            self.message = "Calibration loaded. Updating models in background."

        def _begin_interactive_recording(self, point: tuple[float, float], kind: str) -> None:
            if not any(
                x <= point[0] < x + width and y <= point[1] < y + height
                for x, y, width, height in self.screens
            ):
                return
            self.phase = "interactive_recording"
            self.interactive_target = point
            self.interactive_kind = kind
            self.interactive_origin = time.monotonic()
            self.interactive_samples = []
            self.last_interactive_pair = None
            self.message = f"Look at the marked target; recording both cameras for {INTERACTION_SECONDS:.0f} seconds."
            self._update_canvases()

        def _start_stationary(self, point: tuple[float, float]) -> None:
            self._begin_interactive_recording(point, "stationary")
            self._update_canvases()

        def _on_canvas_mouse_move(self, point: tuple[float, float]) -> None:
            if self.phase == "interactive_moving":
                self.interactive_target = current_mouse_target(point, self.screens)
                self._update_canvases()

        def _start_pointer_follow(self) -> None:
            self.interactive_kind = "moving"
            self.interactive_origin = time.monotonic()
            self.interactive_samples = []
            self.interactive_fit_seconds = 0.0
            self.last_interactive_pair = None
            self.phase = "interactive_moving"
            self.message = f"Move your mouse and follow its pointer for {INTERACTION_SECONDS:.0f} seconds."
            cursor = QCursor.pos()
            self.interactive_target = current_mouse_target((cursor.x(), cursor.y()), self.screens)
            self._update_canvases()

        def mouseMoveEvent(self, event: object) -> None:
            self._on_canvas_mouse_move(
                (float(event.globalPosition().x()), float(event.globalPosition().y()))
            )
            super().mouseMoveEvent(event)

        def _finish_interactive_recording(self) -> None:
            sample_count = len(self.interactive_samples)
            if sample_count:
                self.calibration_features.extend(
                    features.copy() for _, features, _, _ in self.interactive_samples
                )
                self.calibration_targets.extend(
                    target for target, _, _, _ in self.interactive_samples
                )
                added_images = 0

                for target, features, images, image_features in self.interactive_samples:
                    if images is not None and image_features is not None:
                        self.nn_samples.append(images)
                        self.nn_features.append(image_features)
                        self.nn_targets.append(target)
                        self.saved_image_targets.append(target)
                        self.session_image_targets.append(target)

                        added_images += 1
                if self.calibration_point_mode != "hidden":
                    self._rebuild_calibration_point_images()
                fit_started = time.monotonic()
                try:
                    self._fit_interactive_profile()
                    self._start_model_training()
                    self.interactive_fit_seconds = time.monotonic() - fit_started
                    self.message = (
                        f"Recorded {sample_count} pairs; profile saved. "
                        "Regression and NN update running in background."
                    )
                except (OSError, ValueError, RuntimeError) as exc:
                    self.message = f"Could not save updated calibration: {exc}"
            else:
                self.message = "No synchronized camera samples were recorded; try again."
            self.last_interactive_pair = None
            self.interactive_samples = []
            self.interactive_kind = None
            self.interactive_target = None
            self.phase = "live" if self.model_ready else "uncalibrated"
            self._update_canvases()

        def _fit_interactive_profile(self) -> None:
            if len(self.calibration_features) < 3:
                return
            features = np.asarray(self.calibration_features, dtype=np.float64)
            targets = np.asarray(self.calibration_targets, dtype=np.float64)
            self.profile = interactive_profile(
                features, targets, self.camera_ids, self.camera_sizes, self.screens
            )
            save_profile(args.profile, self.profile)

        def keyPressEvent(self, event: object) -> None:
            if event.key() == Qt.Key.Key_Escape:
                self.close()
                event.accept()
            else:
                super().keyPressEvent(event)

        def _on_camera_failure(self, serial: str, message: str) -> None:
            self.message = f"Camera {serial} failed: {message}"
            self._update_canvases()

        def _update_frame(self) -> None:
            now = time.monotonic()
            if not self.camera_thread_started:
                return
            self.camera_frames = {
                serial: self.camera_threads[serial].snapshot() for serial in self.camera_ids
            }
            if now - getattr(self, "last_preview_update", 0.0) >= 0.05:
                target_height = min(200, max(120, self.screen_geometry[3] // 6))
                for serial, (_, frame, _, landmarks, _) in self.camera_frames.items():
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
            if self.phase == "interactive_moving":
                cursor = QCursor.pos()
                self.interactive_target = current_mouse_target(
                    (cursor.x(), cursor.y()), self.screens
                )
                if now - self.interactive_origin >= INTERACTION_SECONDS:
                    self._finish_interactive_recording()

            if self.phase in ("interactive_recording", "interactive_moving"):
                pair_time = tuple(self.camera_frames[serial][0] for serial in self.camera_ids)
                if pair is not None and is_new_camera_pair(pair_time, self.last_interactive_pair):
                    target = self.interactive_target
                    if target is not None:
                        eye_pair = [self.camera_frames[serial][4] for serial in self.camera_ids]
                        eye_features = [self.camera_frames[serial][2] for serial in self.camera_ids]
                        image_pair = (
                            np.stack(eye_pair).astype(np.float32)
                            if all(crops is not None for crops in eye_pair) else None
                        )
                        image_feature_pair = (
                            np.concatenate(eye_features).astype(np.float32)
                            if image_pair is not None and all(row is not None for row in eye_features)
                            else None
                        )
                        if image_pair is None or image_feature_pair is None:
                            image_pair = None
                            image_feature_pair = None
                        self.interactive_samples.append((
                            target, pair.copy(), image_pair, image_feature_pair,
                        ))
                        self.last_interactive_pair = pair_time
                if self.phase == "interactive_recording" and now - self.interactive_origin >= INTERACTION_SECONDS:
                    self._finish_interactive_recording()

            if not self.saved_image_targets and self.nn_targets:
                self.saved_image_targets = list(self.nn_targets)

            if self.nn_model is not None and pair is not None:
                camera_crops = [self.camera_frames[serial][4] for serial in self.camera_ids]
                camera_features = [self.camera_frames[serial][2] for serial in self.camera_ids]
                fresh = all(
                    crops is not None and features is not None
                    and now - self.camera_frames[serial][0] <= 0.25
                    for serial, crops, features in zip(
                        self.camera_ids, camera_crops, camera_features
                    )
                )
                if fresh:
                    raw_prediction = self.nn_model.predict(
                        np.stack(camera_crops),
                        np.concatenate(camera_features),
                        self.screen_geometry,
                    )
                    self.nn_prediction = self.nn_filter.update(
                        clamp_to_screens(raw_prediction, self.screens)
                    )
                    if args.smoke_test:
                        self.smoke_nn_predictions += 1

                else:
                    self.nn_prediction = None
            else:
                self.nn_prediction = None
                self.nn_filter.reset()

            if self.model_ready:
                per_camera = {}
                for camera_index, serial in enumerate(self.camera_ids):
                    timestamp, _, camera_features, _, _ = self.camera_frames[serial]
                    if camera_features is not None and now - timestamp <= 0.25:
                        per_camera[serial] = self.camera_models[serial].predict(camera_features)
                point = fuse_predictions(per_camera, self.model_errors)
                if args.smoke_test and point is not None:
                    self.smoke_feature_predictions += 1
                if point is not None:
                    point = self.gaze_filter.update(clamp_to_screens(point, self.screens))
                    self.message = "Gaze tracking active."
                else:
                    self.gaze_filter.reset()
                    self.message = "Waiting for synchronized gaze from both C920s."
            if args.jsonl:
                point = self.gaze_filter.value if pair is not None and self.model_ready else None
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

        def _screen_target(self, point: tuple[float, float]) -> tuple[float, float]:
            return point

        def closeEvent(self, event: object) -> None:
            self.timer.stop()
            if self.model_training_thread is not None:
                self.model_training_thread.wait()
            for camera_thread in self.camera_threads.values():
                camera_thread.stop()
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
    parser.add_argument(
        "--camera-ids", nargs=2, metavar=("ID1", "ID2"),
        help="select the two trained camera IDs, in model input order",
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
    try:
        cameras = select_cameras(discover_cameras(), args.camera_ids)
    except ValueError as exc:
        parser.error(str(exc))
    _run_gui(args, cameras)


if __name__ == "__main__":
    main()
