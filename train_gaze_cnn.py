#!/usr/bin/env python3
"""Train BattleGazer's eye-image CNN and export a standalone checkpoint."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch import nn


CHECKPOINT_FORMAT = "battlegazer-eye-gaze-cnn"
CHECKPOINT_VERSION = 1
EYE_CROP_WIDTH = 32
EYE_CROP_HEIGHT = 24
GAZE_FEATURE_COUNT = 22
BATCH_SIZE = 128
DEFAULT_EPOCHS = 100
DEFAULT_ARCHIVE = Path.home() / ".config" / "battlegazer" / "nn-calibration.npz"
DEFAULT_CHECKPOINT = Path.home() / ".config" / "battlegazer" / "gaze-cnn.pt"


class EyeGazeCNN(nn.Module):
    """CNN matching the network used by BattleGazer's calibration app."""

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


def desktop_geometry(screen_geometries: np.ndarray) -> tuple[int, int, int, int]:
    screens = np.asarray(screen_geometries, dtype=np.int64)
    if screens.ndim != 2 or screens.shape[1] != 4 or len(screens) == 0:
        raise ValueError("Archive screen_geometries must have shape (n, 4)")
    if np.any(screens[:, 2:] <= 0):
        raise ValueError("Archive contains invalid screen dimensions")
    left = int(screens[:, 0].min())
    top = int(screens[:, 1].min())
    right = int((screens[:, 0] + screens[:, 2]).max())
    bottom = int((screens[:, 1] + screens[:, 3]).max())
    return left, top, right - left, bottom - top


def read_training_archive(
    path: Path, limit_samples: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[int, int, int, int], list[str], list[list[int]]]:
    if not path.is_file():
        raise FileNotFoundError(f"Training archive not found: {path}")
    with np.load(path, allow_pickle=False) as archive:
        required = ("images", "image_features", "targets", "camera_ids", "screen_geometries")
        missing = [name for name in required if name not in archive]
        if missing:
            raise ValueError(f"Training archive is missing fields: {', '.join(missing)}")
        images = np.asarray(archive["images"], dtype=np.float32)
        features = np.asarray(archive["image_features"], dtype=np.float32)
        targets = np.asarray(archive["targets"], dtype=np.float32)
        camera_ids = [str(item) for item in archive["camera_ids"].tolist()]
        screens = np.asarray(archive["screen_geometries"], dtype=np.int64)

    expected_images = (2, 2, EYE_CROP_HEIGHT, EYE_CROP_WIDTH)
    if images.ndim != 5 or images.shape[1:] != expected_images:
        raise ValueError(f"Expected images with shape (n, {expected_images})")
    if features.shape != (len(images), GAZE_FEATURE_COUNT):
        raise ValueError("Image features must have shape (n, 22) and align with images")
    if targets.shape != (len(images), 2):
        raise ValueError("Targets must have shape (n, 2) and align with images")
    if len(images) < 3:
        raise ValueError("At least three paired image samples are required")
    if len(camera_ids) != 2:
        raise ValueError("Checkpoint metadata requires exactly two camera IDs")
    if not np.isfinite(images).all() or not np.isfinite(features).all() or not np.isfinite(targets).all():
        raise ValueError("Training archive contains non-finite samples")
    geometry = desktop_geometry(screens)

    if limit_samples is not None:
        if limit_samples < 3:
            raise ValueError("--limit-samples must be at least 3")
        count = min(limit_samples, len(images))
        images, features, targets = images[:count], features[:count], targets[:count]

    screen_sample_counts = []
    for x, y, width, height in screens:
        on_screen = (
            (targets[:, 0] >= x) & (targets[:, 0] < x + width)
            & (targets[:, 1] >= y) & (targets[:, 1] < y + height)
        )
        screen_sample_counts.append(int(np.count_nonzero(on_screen)))
    if any(count == 0 for count in screen_sample_counts):
        raise ValueError(
            "Training archive has no gaze targets on every monitor "
            f"(sample counts by screen: {screen_sample_counts}); collect calibration samples "
            "on both monitors and retrain"
        )

    return images, features, targets, geometry, camera_ids, screens.tolist()


def save_checkpoint(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w+b", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False
        ) as temporary:
            temporary_path = temporary.name
            torch.save(payload, temporary)
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temporary_path, path)
        temporary_path = None
    finally:
        if temporary_path is not None:
            try:
                os.unlink(temporary_path)
            except FileNotFoundError:
                pass


def load_checkpoint(path: Path, device: str | torch.device | None = None) -> tuple[EyeGazeCNN, dict[str, object]]:
    selected_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:  # Compatibility with PyTorch releases predating weights_only.
        payload = torch.load(path, map_location="cpu")
    if not isinstance(payload, dict):
        raise ValueError("Checkpoint must contain a metadata dictionary")
    if payload.get("format") != CHECKPOINT_FORMAT or payload.get("version") != CHECKPOINT_VERSION:
        raise ValueError("Unsupported CNN checkpoint format or version")
    geometry = payload.get("desktop_geometry")
    if not isinstance(geometry, (tuple, list)) or len(geometry) != 4 or min(geometry[2:]) <= 0:
        raise ValueError("Checkpoint has invalid desktop geometry")
    state = payload.get("model_state_dict")
    if not isinstance(state, dict):
        raise ValueError("Checkpoint has no model weights")
    model = EyeGazeCNN().to(selected_device)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model, payload


def predict(
    model: EyeGazeCNN,
    images: np.ndarray,
    gaze_features: Sequence[float],
    checkpoint: dict[str, object],
) -> tuple[float, float]:
    device = next(model.parameters()).device
    eye_row = np.asarray(images, dtype=np.float32)
    feature_row = np.asarray(gaze_features, dtype=np.float32)
    if eye_row.shape != (2, 2, EYE_CROP_HEIGHT, EYE_CROP_WIDTH):
        raise ValueError("Expected two cameras with two eye crops of shape (24, 32)")
    if feature_row.shape != (GAZE_FEATURE_COUNT,):
        raise ValueError("Expected 22 paired gaze features")
    if not np.isfinite(eye_row).all() or not np.isfinite(feature_row).all():
        raise ValueError("Inference inputs contain non-finite values")
    with torch.no_grad():
        normalized = model(
            torch.as_tensor(eye_row[None], dtype=torch.float32, device=device),
            torch.as_tensor(feature_row[None], dtype=torch.float32, device=device),
        )[0].cpu().numpy()
    origin_x, origin_y, width, height = map(int, checkpoint["desktop_geometry"])
    return float(origin_x + normalized[0] * width), float(origin_y + normalized[1] * height)


def train(
    archive_path: Path,
    checkpoint_path: Path,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = BATCH_SIZE,
    device_name: str = "auto",
    limit_samples: int | None = None,
    seed: int = 42,
) -> dict[str, object]:
    if epochs < 1 or batch_size < 1:
        raise ValueError("Epochs and batch size must be positive")
    if device_name != "cuda":
        raise ValueError("CNN training is configured to run on CUDA; use --device cuda")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for CNN training but is not available")
    device = torch.device("cuda")

    images, features, targets, geometry, camera_ids, screens = read_training_archive(
        archive_path, limit_samples,
    )
    dataset_mib = (images.nbytes + features.nbytes + targets.nbytes) / (1024 ** 2)
    print(
        f"Training {len(images)} paired image samples for {epochs} epochs on {device}; "
        f"uploading {dataset_mib:.1f} MiB of aligned training data to CUDA.",
        flush=True,
    )
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    origin_x, origin_y, width, height = geometry
    normalized_targets = targets - np.asarray((origin_x, origin_y), dtype=np.float32)
    normalized_targets /= np.asarray((width, height), dtype=np.float32)

    # Keep the entire training set resident on CUDA so shuffled image batches are
    # gathered there instead of using PyTorch's multithreaded CPU advanced indexing.
    image_tensor = torch.from_numpy(np.ascontiguousarray(images)).to(device)
    feature_tensor = torch.from_numpy(np.ascontiguousarray(features)).to(device)
    label_tensor = torch.from_numpy(np.ascontiguousarray(normalized_targets)).to(device)
    if not (image_tensor.is_cuda and feature_tensor.is_cuda and label_tensor.is_cuda):
        raise RuntimeError("Training tensors failed to upload to CUDA")
    torch.cuda.synchronize()
    print(
        f"CUDA training tensors resident: {torch.cuda.memory_allocated(device) / (1024 ** 2):.1f} MiB.",
        flush=True,
    )
    del images, features, targets, normalized_targets
    pixel_scale = torch.tensor((width, height), dtype=torch.float32, device=device)
    model = EyeGazeCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003, weight_decay=1e-4)
    loss_function = nn.MSELoss()
    generator = torch.Generator(device="cuda").manual_seed(seed)
    final_loss = float("nan")
    final_error = float("nan")

    model.train()
    for epoch in range(epochs):
        order = torch.randperm(len(image_tensor), generator=generator, device=device)
        epoch_loss = torch.zeros((), dtype=torch.float32, device=device)
        epoch_error = torch.zeros((), dtype=torch.float32, device=device)
        seen = 0
        for start in range(0, len(image_tensor), batch_size):
            indices = order[start:start + batch_size]
            batch_images = image_tensor[indices]
            batch_features = feature_tensor[indices]
            batch_targets = label_tensor[indices]
            optimizer.zero_grad(set_to_none=True)
            predictions = model(batch_images, batch_features)
            loss = loss_function(predictions, batch_targets)
            loss.backward()
            optimizer.step()

            count = len(indices)
            pixel_errors = (predictions.detach() - batch_targets) * pixel_scale
            epoch_loss += loss.detach() * count
            epoch_error += torch.linalg.vector_norm(pixel_errors, dim=1).sum()
            seen += count
        # Synchronize once per epoch to display the CUDA-accumulated metrics.
        final_loss, final_error = (
            (epoch_loss / seen).item(), (epoch_error / seen).item()
        )
        print(
            f"Full-data CNN epoch {epoch + 1}/{epochs} | "
            f"training MSE (normalized) {final_loss:.6f} | "
            f"mean training error {final_error:.1f} px",
            flush=True,
        )

    model.eval()
    payload: dict[str, object] = {
        "format": CHECKPOINT_FORMAT,
        "version": CHECKPOINT_VERSION,
        "architecture": "EyeGazeCNN-v1",
        "input_image_shape": [2, 2, EYE_CROP_HEIGHT, EYE_CROP_WIDTH],
        "gaze_feature_count": GAZE_FEATURE_COUNT,
        "camera_ids": camera_ids,
        "screen_geometries": screens,
        "desktop_geometry": list(geometry),
        "epochs": epochs,
        "training_samples": len(image_tensor),
        "training_mse_normalized": final_loss,
        "mean_training_error_px": final_error,
        "model_state_dict": {
            name: value.detach().cpu().clone()
            for name, value in model.state_dict().items()
        },
    }
    save_checkpoint(checkpoint_path, payload)

    # Re-open the just-written artifact and exercise one inference before declaring success.
    reloaded_model, reloaded_payload = load_checkpoint(checkpoint_path, device)
    test_images = image_tensor[0].detach().cpu().numpy()
    test_features = feature_tensor[0].detach().cpu().numpy()
    test_prediction = predict(reloaded_model, test_images, test_features, reloaded_payload)
    if not np.isfinite(test_prediction).all():
        raise RuntimeError("Saved CNN checkpoint produced non-finite test prediction")
    print(
        f"Saved and verified checkpoint: {checkpoint_path} "
        f"(sample prediction {test_prediction[0]:.1f}, {test_prediction[1]:.1f})",
        flush=True,
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_ARCHIVE, help="paired CNN training archive")
    parser.add_argument("--output", type=Path, default=DEFAULT_CHECKPOINT, help="output weights checkpoint")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS, help="full-data training epochs (default: 40)")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--device", choices=("cuda",), default="cuda", help="training runs on CUDA")
    parser.add_argument("--limit-samples", type=int, help="train on the first N rows (for quick smoke tests only)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--inspect", type=Path, help="print metadata from an existing checkpoint instead of training")
    args = parser.parse_args()

    try:
        if args.inspect is not None:
            _, payload = load_checkpoint(args.inspect, "cpu")
            metadata = {key: value for key, value in payload.items() if key != "model_state_dict"}
            print(json.dumps(metadata, indent=2))
            return
        train(
            args.data, args.output, epochs=args.epochs, batch_size=args.batch_size,
            device_name=args.device, limit_samples=args.limit_samples, seed=args.seed,
        )
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        print(f"CNN export failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
