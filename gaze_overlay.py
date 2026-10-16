#!/usr/bin/env python3
"""Show a click-through gaze marker using a saved BattleGazer CNN checkpoint.

Linux desktop dependencies: PySide6, opencv-python, mediapipe, numpy, torch,
and pynput. Global Space/Enter listening generally requires an X11 session;
Wayland may deny global input hooks or always-on-top surfaces.
"""

from __future__ import annotations

import argparse
import glob
import os
import signal
import sys
from threading import Lock
import time
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch import nn
from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QApplication, QWidget


CHECKPOINT_FORMAT = "battlegazer-eye-gaze-cnn"
CHECKPOINT_VERSION = 1
EYE_CROP_WIDTH = 32
EYE_CROP_HEIGHT = 24
GAZE_FEATURE_COUNT = 22
SCREENSHOT_WIDTH = 480
SCREENSHOT_HEIGHT = 320
DEFAULT_CHECKPOINT = Path.home() / ".config" / "battlegazer" / "gaze-cnn.pt"
DEFAULT_LANDMARKER = Path("face_landmarker.task")
DEFAULT_SCREENSHOTS = Path.home() / "Pictures" / "BattleGazer"


class EyeGazeCNN(nn.Module):
    """Architecture must match train_gaze_cnn.py and the checkpoint format."""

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
            nn.Linear(4 * 48 + GAZE_FEATURE_COUNT, 64),
            nn.ReLU(),
            nn.Linear(64, 2),
        )

    def forward(self, eye_images: torch.Tensor, gaze_features: torch.Tensor) -> torch.Tensor:
        batch_size = eye_images.shape[0]
        eyes = eye_images.reshape(batch_size * 4, 1, EYE_CROP_HEIGHT, EYE_CROP_WIDTH)
        embeddings = self.encoder(eyes).reshape(batch_size, 4 * 48)
        return self.head(torch.cat((embeddings, gaze_features), dim=1))


def load_checkpoint(path: Path) -> tuple[EyeGazeCNN, dict[str, object], torch.device]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        payload = torch.load(path, map_location="cpu")
    if not isinstance(payload, dict):
        raise ValueError("CNN checkpoint is not a metadata dictionary")
    if payload.get("format") != CHECKPOINT_FORMAT or payload.get("version") != CHECKPOINT_VERSION:
        raise ValueError("Unsupported CNN checkpoint format/version; run train_gaze_cnn.py")
    if payload.get("gaze_feature_count") != GAZE_FEATURE_COUNT:
        raise ValueError("Checkpoint expects an unsupported gaze-feature count")
    geometry = payload.get("desktop_geometry")
    if not isinstance(geometry, (list, tuple)) or len(geometry) != 4:
        raise ValueError("Checkpoint has invalid desktop geometry")
    if int(geometry[2]) <= 0 or int(geometry[3]) <= 0:
        raise ValueError("Checkpoint has invalid desktop dimensions")
    weights = payload.get("model_state_dict")
    if not isinstance(weights, dict):
        raise ValueError("Checkpoint does not contain CNN weights")
    model = EyeGazeCNN().to(device)
    model.load_state_dict(weights, strict=True)
    model.eval()
    return model, payload, device


def desktop_geometry(screens: Sequence[Sequence[int]]) -> tuple[int, int, int, int]:
    if not screens or any(len(screen) != 4 for screen in screens):
        raise ValueError("No valid displays found")
    left = min(int(screen[0]) for screen in screens)
    top = min(int(screen[1]) for screen in screens)
    right = max(int(screen[0]) + int(screen[2]) for screen in screens)
    bottom = max(int(screen[1]) + int(screen[3]) for screen in screens)
    return left, top, right - left, bottom - top


def extract_gaze_features(
    landmarks: Sequence[object], transformation: object, frame_size: tuple[int, int]
) -> np.ndarray | None:
    """Duplicate the training app's 11-value feature extractor exactly."""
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
        iris_center = points[iris_start:iris_start + 5].mean(axis=0) * (frame_width, frame_height)
        features.extend((
            float((iris_center[0] - corner_a[0]) / (corner_b[0] - corner_a[0])),
            float((iris_center[1] - (corner_a[1] + corner_b[1]) / 2) / eye_width),
        ))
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
    result = np.asarray(features, dtype=np.float32)
    if result.shape != (11,) or not np.isfinite(result).all():
        return None
    return result


def extract_eye_crops(frame: np.ndarray, landmarks: np.ndarray, cv2: object) -> np.ndarray | None:
    """Return grayscale eyes in the same order/format used for training."""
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
        crop = cv2.resize(
            gray[y1:y2, x1:x2], (EYE_CROP_WIDTH, EYE_CROP_HEIGHT),
            interpolation=cv2.INTER_AREA,
        )
        crops.append(crop.astype(np.float32) / 255.0)
    return np.stack(crops)


def discover_cameras() -> dict[str, str]:
    cameras: dict[str, str] = {}
    for path in sorted(glob.glob("/dev/v4l/by-id/*C920*video-index0")):
        name = Path(path).name
        serial = name.rsplit("_", 1)[-1].split("-video-index", 1)[0]
        cameras[serial] = path
    return cameras


def predict(
    model: EyeGazeCNN,
    device: torch.device,
    eye_images: np.ndarray,
    gaze_features: np.ndarray,
    geometry: Sequence[int],
) -> tuple[float, float]:
    eyes = np.asarray(eye_images, dtype=np.float32)
    features = np.asarray(gaze_features, dtype=np.float32)
    if eyes.shape != (2, 2, EYE_CROP_HEIGHT, EYE_CROP_WIDTH):
        raise ValueError("Expected four 32x24 eye crops from two cameras")
    if features.shape != (GAZE_FEATURE_COUNT,):
        raise ValueError("Expected 22 paired camera features")
    if not np.isfinite(eyes).all() or not np.isfinite(features).all():
        raise ValueError("CNN inputs contain non-finite values")
    with torch.no_grad():
        normalized = model(
            torch.as_tensor(eyes[None], device=device),
            torch.as_tensor(features[None], device=device),
        )[0].cpu().numpy()
    x, y, width, height = map(int, geometry)
    return float(x + normalized[0] * width), float(y + normalized[1] * height)


class CameraThread(QThread):
    sample_ready = Signal(str, object, object, float)
    failure = Signal(str, str)
    status = Signal(str)

    def __init__(self, serial: str, device: str, landmarker_path: Path) -> None:
        super().__init__()
        self.serial = serial
        self.device = device
        self.landmarker_path = landmarker_path
        self.running = True

    def run(self) -> None:
        capture = None
        landmarker = None
        try:
            import cv2
            import mediapipe as mp

            landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(
                mp.tasks.vision.FaceLandmarkerOptions(
                    base_options=mp.tasks.BaseOptions(model_asset_path=str(self.landmarker_path)),
                    running_mode=mp.tasks.vision.RunningMode.VIDEO,
                    num_faces=1,
                    output_facial_transformation_matrixes=True,
                )
            )
            capture = cv2.VideoCapture(self.device, cv2.CAP_V4L2)
            capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            capture.set(cv2.CAP_PROP_FPS, 60)
            if not capture.isOpened():
                raise RuntimeError(f"Could not open camera {self.device}")
            width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
            if width <= 0 or height <= 0:
                raise RuntimeError("Camera reported invalid frame dimensions")
            for _ in range(15):
                capture.grab()
            self.status.emit(f"Camera {self.serial} ready ({width}x{height}).")
            frame_index = 0
            while self.running:
                okay, bgr = capture.read()
                timestamp = time.monotonic()
                if not okay:
                    time.sleep(0.01)
                    continue
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                result = landmarker.detect_for_video(mp_image, frame_index * 33)
                frame_index += 1
                if not result.face_landmarks or not result.facial_transformation_matrixes:
                    continue
                points = np.asarray([(point.x, point.y) for point in result.face_landmarks[0]])
                features = extract_gaze_features(
                    result.face_landmarks[0], result.facial_transformation_matrixes[0], (width, height),
                )
                eyes = extract_eye_crops(rgb, points, cv2)
                if features is not None and eyes is not None:
                    self.sample_ready.emit(self.serial, eyes, features, timestamp)
        except Exception as exc:
            self.failure.emit(self.serial, str(exc))
        finally:
            self.running = False
            if capture is not None:
                capture.release()
            if landmarker is not None:
                landmarker.close()

    def stop(self) -> None:
        self.running = False
        self.wait(5000)


class GazeOverlay(QWidget):
    def __init__(self, screen: object, screen_bounds: tuple[int, int, int, int]) -> None:
        super().__init__(None)
        self.screen = screen
        self.screen_bounds = screen_bounds
        self.gaze_point: tuple[float, float] | None = None
        flags = (
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowDoesNotAcceptFocus
            | Qt.WindowType.WindowTransparentForInput
            | Qt.WindowType.BypassWindowManagerHint
        )
        self.setWindowFlags(flags)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.winId()
        self.windowHandle().setScreen(screen)
        self.setGeometry(*screen_bounds)

    def set_gaze(self, point: tuple[float, float] | None) -> None:
        self.gaze_point = point
        self.update()

    def paintEvent(self, event: object) -> None:
        if self.gaze_point is None:
            return
        sx, sy, sw, sh = self.screen_bounds
        gx, gy = self.gaze_point
        if not (sx <= gx < sx + sw and sy <= gy < sy + sh):
            return
        center_x, center_y = round(gx - sx), round(gy - sy)
        left = min(max(center_x - SCREENSHOT_WIDTH // 2, 0), sw - SCREENSHOT_WIDTH)
        top = min(max(center_y - SCREENSHOT_HEIGHT // 2, 0), sh - SCREENSHOT_HEIGHT)
        painter = QPainter(self)
        painter.setPen(QPen(QColor(20, 20, 24, 220), 4))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(left, top, SCREENSHOT_WIDTH, SCREENSHOT_HEIGHT)
        painter.setPen(QPen(QColor(96, 220, 255, 245), 2))
        painter.drawRect(left, top, SCREENSHOT_WIDTH, SCREENSHOT_HEIGHT)
        painter.end()


class HotkeyBridge(QWidget):
    screenshot_requested = Signal()
    quit_requested = Signal()

    def __init__(self) -> None:
        super().__init__()
        self.listener = None
        self.last_request = 0.0
        self.request_lock = Lock()

    def start(self) -> None:
        try:
            from pynput import keyboard
        except ImportError as exc:
            raise RuntimeError(
                "Global Space/Enter screenshot keys need pynput (pip install pynput). "
                "They generally require an X11 session; Wayland may block global hooks."
            ) from exc

        screenshot_keys = {keyboard.Key.space, keyboard.Key.enter}
        keypad_enter = getattr(keyboard.Key, "num_enter", None)
        if keypad_enter is not None:
            screenshot_keys.add(keypad_enter)

        def on_press(key: object) -> None:
            if key == keyboard.Key.esc:
                self.quit_requested.emit()
                return
            if key in screenshot_keys:
                now = time.monotonic()
                with self.request_lock:
                    if now - self.last_request < 0.5:
                        return
                    self.last_request = now
                self.screenshot_requested.emit()

        self.listener = keyboard.Listener(on_press=on_press)
        self.listener.start()

    def stop(self) -> None:
        if self.listener is not None:
            self.listener.stop()
            self.listener = None


class OverlayApplication:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.application = QApplication.instance() or QApplication([])
        self.model, self.checkpoint, self.device = load_checkpoint(args.checkpoint)
        self.camera_ids = [str(item) for item in self.checkpoint.get("camera_ids", [])]
        if len(self.camera_ids) != 2:
            raise ValueError("Checkpoint does not identify exactly two cameras")
        self.expected_screens = sorted(tuple(map(int, row)) for row in self.checkpoint["screen_geometries"])
        qt_screens = self.application.screens()
        self.screen_geometries = [
            (
                screen.geometry().x(), screen.geometry().y(),
                screen.geometry().width(), screen.geometry().height(),
            )
            for screen in qt_screens
        ]
        print(
            "Detected Qt screens: " + "; ".join(
                f"{screen.name()}: {geometry}"
                for screen, geometry in zip(qt_screens, self.screen_geometries)
            ),
            flush=True,
        )
        if sorted(self.screen_geometries) != self.expected_screens:
            raise RuntimeError(
                "Current monitor geometry differs from the CNN training geometry. "
                f"Checkpoint: {self.expected_screens}; current: {sorted(self.screen_geometries)}"
            )
        saved_desktop = tuple(map(int, self.checkpoint["desktop_geometry"]))
        self.geometry = desktop_geometry(self.screen_geometries)
        if self.geometry != saved_desktop:
            raise RuntimeError("Current desktop bounds do not match the CNN checkpoint")
        qt_screens = self.application.screens()
        self.overlay = GazeOverlay(qt_screens[0], self.geometry)
        self.camera_threads: list[CameraThread] = []
        self.latest: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
        self.last_pair: tuple[float, float] | None = None
        self.filtered_point: tuple[float, float] | None = None
        self.last_prediction_log = 0.0
        self.screenshot_number = 0
        cameras = discover_cameras()
        if set(cameras) != set(self.camera_ids):
            raise RuntimeError(
                f"C920 camera IDs do not match checkpoint. Expected {self.camera_ids}; "
                f"found {sorted(cameras)}"
            )
        self.bridge = HotkeyBridge()
        self.bridge.screenshot_requested.connect(self.save_screenshots)
        self.bridge.quit_requested.connect(self.application.quit)
        self.bridge.start()

        for serial in self.camera_ids:
            thread = CameraThread(serial, cameras[serial], args.landmarker)
            thread.sample_ready.connect(self.on_camera_sample)
            thread.failure.connect(self.on_camera_failure)
            thread.status.connect(self.on_status)
            self.camera_threads.append(thread)
            thread.start()

        self.timer = QTimer()
        self.timer.timeout.connect(self.update_prediction)
        self.timer.start(30)
        self.overlay.show()
        self.overlay.raise_()
        self.application.aboutToQuit.connect(self.shutdown)
        session = os.environ.get("XDG_SESSION_TYPE", "unknown")
        print(
            f"Using checkpoint desktop geometry {self.geometry}; camera order {self.camera_ids}.",
            flush=True,
        )
        print(
            f"Gaze overlay running on {session}; click-through marker enabled. "
            f"Space or Enter saves a clean {SCREENSHOT_WIDTH}x{SCREENSHOT_HEIGHT} gaze-area screenshot; "
            "the key is still delivered to the underlying app.",
            flush=True,
        )
        if session.lower() == "wayland":
            print(
                "Warning: Wayland compositors may block global hotkeys, screenshots, "
                "or always-on-top click-through surfaces.",
                file=sys.stderr,
                flush=True,
            )

    def on_status(self, message: str) -> None:
        print(message, flush=True)

    def on_camera_failure(self, serial: str, message: str) -> None:
        print(f"Camera {serial} error: {message}", file=sys.stderr, flush=True)

    def on_camera_sample(
        self, serial: str, eyes: np.ndarray, features: np.ndarray, timestamp: float
    ) -> None:
        self.latest[serial] = (eyes, features, timestamp)

    def update_prediction(self) -> None:
        if not all(serial in self.latest for serial in self.camera_ids):
            return
        rows = [self.latest[serial] for serial in self.camera_ids]
        now = time.monotonic()
        if any(now - row[2] > 0.3 for row in rows):
            self.latest.clear()
            self.last_pair = None
            self.filtered_point = None
            self.overlay.set_gaze(None)
            return
        timestamps = (rows[0][2], rows[1][2])
        if self.last_pair is not None and not all(
            current > previous for current, previous in zip(timestamps, self.last_pair)
        ):
            return
        self.last_pair = timestamps
        images = np.stack((rows[0][0], rows[1][0])).astype(np.float32)
        features = np.concatenate((rows[0][1], rows[1][1])).astype(np.float32)
        try:
            point = predict(self.model, self.device, images, features, self.geometry)
        except (RuntimeError, ValueError) as exc:
            print(f"Prediction error: {exc}", file=sys.stderr, flush=True)
            return
        raw_point = point
        candidates = [
            (
                min(max(point[0], sx), sx + width - 1),
                min(max(point[1], sy), sy + height - 1),
            )
            for sx, sy, width, height in self.screen_geometries
        ]
        selected_screen = min(
            range(len(candidates)),
            key=lambda index: (candidates[index][0] - point[0]) ** 2
            + (candidates[index][1] - point[1]) ** 2,
        )
        point = candidates[selected_screen]
        if self.filtered_point is None:
            self.filtered_point = point
        else:
            alpha = 0.35
            self.filtered_point = (
                self.filtered_point[0] + alpha * (point[0] - self.filtered_point[0]),
                self.filtered_point[1] + alpha * (point[1] - self.filtered_point[1]),
            )
        self.overlay.set_gaze(self.filtered_point)
        if now - self.last_prediction_log >= 1.0:
            self.last_prediction_log = now
            print(
                f"Gaze prediction raw=({raw_point[0]:.0f},{raw_point[1]:.0f}) "
                f"marker=({self.filtered_point[0]:.0f},{self.filtered_point[1]:.0f}) "
                f"monitor={selected_screen + 1}/{len(candidates)}",
                flush=True,
            )

    def save_screenshots(self) -> None:
        if self.filtered_point is None:
            print("Screenshot skipped: gaze position is not available yet.", file=sys.stderr, flush=True)
            return
        self.args.screenshots.mkdir(parents=True, exist_ok=True)
        gx, gy = self.filtered_point
        left = round(gx - SCREENSHOT_WIDTH / 2)
        top = round(gy - SCREENSHOT_HEIGHT / 2)
        left = min(max(left, self.geometry[0]), self.geometry[0] + self.geometry[2] - SCREENSHOT_WIDTH)
        top = min(max(top, self.geometry[1]), self.geometry[1] + self.geometry[3] - SCREENSHOT_HEIGHT)

        self.overlay.hide()
        self.application.processEvents()
        try:
            screenshot = QPixmap(SCREENSHOT_WIDTH, SCREENSHOT_HEIGHT)
            screenshot.fill(Qt.GlobalColor.transparent)
            painter = QPainter(screenshot)
            for screen in self.application.screens():
                sx, sy, sw, sh = (
                    screen.geometry().x(), screen.geometry().y(),
                    screen.geometry().width(), screen.geometry().height(),
                )
                overlap_left = max(left, sx)
                overlap_top = max(top, sy)
                overlap_right = min(left + SCREENSHOT_WIDTH, sx + sw)
                overlap_bottom = min(top + SCREENSHOT_HEIGHT, sy + sh)
                if overlap_left >= overlap_right or overlap_top >= overlap_bottom:
                    continue
                capture = screen.grabWindow(
                    0,
                    overlap_left - sx,
                    overlap_top - sy,
                    overlap_right - overlap_left,
                    overlap_bottom - overlap_top,
                )
                if capture.isNull():
                    print(f"Screenshot capture failed for monitor {screen.name()}.", file=sys.stderr, flush=True)
                    continue
                painter.drawPixmap(
                    overlap_left - left,
                    overlap_top - top,
                    capture,
                )
            painter.end()
        finally:
            self.overlay.show()
            self.overlay.raise_()
            self.application.processEvents()

        stamp = time.strftime("%Y%m%d-%H%M%S")
        self.screenshot_number += 1
        path = self.args.screenshots / f"gaze-{stamp}-{self.screenshot_number:04d}.png"
        if not screenshot.save(str(path), "PNG"):
            print(f"Could not save screenshot: {path}", file=sys.stderr, flush=True)
        else:
            print(f"Saved gaze-area screenshot: {path} ({SCREENSHOT_WIDTH}x{SCREENSHOT_HEIGHT} at {left},{top})", flush=True)

    def shutdown(self) -> None:
        if getattr(self, "shutdown_complete", False):
            return
        self.shutdown_complete = True
        self.timer.stop()
        self.bridge.stop()
        for thread in self.camera_threads:
            thread.stop()
        self.overlay.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--landmarker", type=Path, default=DEFAULT_LANDMARKER)
    parser.add_argument("--screenshots", type=Path, default=DEFAULT_SCREENSHOTS)
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        parser.error(f"CNN checkpoint not found: {args.checkpoint}; run train_gaze_cnn.py first")
    if not args.landmarker.is_file():
        parser.error(f"Face Landmarker model not found: {args.landmarker}")
    try:
        overlay = OverlayApplication(args)
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))
    application = QApplication.instance()
    previous_sigint = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGINT, lambda signum, frame: application.quit())
    interrupt_timer = QTimer()
    interrupt_timer.start(250)
    result = application.exec()
    interrupt_timer.stop()
    signal.signal(signal.SIGINT, previous_sigint)
    overlay.shutdown()
    raise SystemExit(result)


if __name__ == "__main__":
    main()
