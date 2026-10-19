#!/usr/bin/env python3
"""Compare CNN learning-rate policies using spatially held-out gaze targets."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch import nn

import train_gaze_cnn as trainer


BASE_LEARNING_RATE = 0.003
LEARNING_RATE_POLICIES = (
    "fixed-0.003",
    "fixed-0.001",
    "fixed-0.0003",
    "cosine-0.003",
    "step-0.003",
)


def read_validation_archive(
    path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[int, int, int, int], list[str], list[list[int]]]:
    try:
        return trainer.read_training_archive(path)
    except ValueError as exc:
        if "missing fields: image_features" not in str(exc):
            raise

    with np.load(path, allow_pickle=False) as archive:
        required = ("images", "features", "feature_targets", "targets", "camera_ids", "screen_geometries")
        missing = [name for name in required if name not in archive]
        if missing:
            raise ValueError(f"Training archive is missing fields: {', '.join(missing)}")
        images = np.asarray(archive["images"], dtype=np.float32)
        features = np.asarray(archive["features"], dtype=np.float32)
        feature_targets = np.asarray(archive["feature_targets"], dtype=np.float64)
        targets = np.asarray(archive["targets"], dtype=np.float64)
        camera_ids = [str(item) for item in archive["camera_ids"].tolist()]
        screens = np.asarray(archive["screen_geometries"], dtype=np.int64)

    expected_images = (2, 2, trainer.EYE_CROP_HEIGHT, trainer.EYE_CROP_WIDTH)
    if images.ndim != 5 or images.shape[1:] != expected_images:
        raise ValueError(f"Expected images with shape (n, {expected_images})")
    if targets.shape != (len(images), 2):
        raise ValueError("Targets must have shape (n, 2) and align with images")
    if features.ndim != 2 or features.shape[1] != trainer.GAZE_FEATURE_COUNT:
        raise ValueError("Regression features must have shape (n, 22)")
    if feature_targets.shape != (len(features), 2):
        raise ValueError("Regression features and feature_targets do not align")
    if len(images) < 4:
        raise ValueError("At least four paired image samples are required for validation")
    if len(camera_ids) != 2:
        raise ValueError("Archive metadata requires exactly two camera IDs")
    if not all(np.isfinite(array).all() for array in (images, features, feature_targets, targets)):
        raise ValueError("Training archive contains non-finite samples")

    matched_indices = []
    for image_target in targets:
        matches = np.flatnonzero(np.all(np.isclose(feature_targets, image_target, rtol=0, atol=1e-3), axis=1))
        if len(matches) != 1:
            raise ValueError(
                "Archive has no image_features array; each image target must match exactly "
                "one feature_target within 0.001 px to recover its paired gaze features"
            )
        matched_indices.append(int(matches[0]))
    if len(set(matched_indices)) != len(matched_indices):
        raise ValueError("Multiple image samples match the same regression feature row")

    geometry = trainer.desktop_geometry(screens)
    if screens.ndim != 2 or screens.shape[1] != 4 or len(screens) == 0 or np.any(screens[:, 2:] <= 0):
        raise ValueError("Archive contains invalid screen geometries")
    for x, y, width, height in screens:
        on_screen = (
            (targets[:, 0] >= x) & (targets[:, 0] < x + width)
            & (targets[:, 1] >= y) & (targets[:, 1] < y + height)
        )
        if not np.any(on_screen):
            raise ValueError("Training archive has no image targets on every monitor")

    print(
        f"Recovered {len(matched_indices)} paired image features by unique target match; "
        "archive left unchanged.",
        flush=True,
    )
    return images, features[matched_indices], targets.astype(np.float32), geometry, camera_ids, screens.tolist()


def spatial_validation_folds(
    targets: np.ndarray,
    geometry: tuple[int, int, int, int],
    grid_size: int = 3,
) -> list[tuple[np.ndarray, np.ndarray]]:
    if grid_size < 2:
        raise ValueError("Spatial validation grid must be at least 2 by 2")
    points = np.asarray(targets, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
        raise ValueError("Validation targets must be a finite (n, 2) array")
    if len(points) < 4:
        raise ValueError("At least four image samples are required for spatial validation")

    origin_x, origin_y, width, height = geometry
    normalized = (points - np.asarray((origin_x, origin_y))) / np.asarray((width, height))
    columns = np.clip((normalized[:, 0] * grid_size).astype(int), 0, grid_size - 1)
    rows = np.clip((normalized[:, 1] * grid_size).astype(int), 0, grid_size - 1)
    groups: dict[tuple[int, int], list[int]] = defaultdict(list)
    for index, cell in enumerate(zip(columns, rows)):
        groups[cell].append(index)

    folds = []
    all_indices = np.arange(len(points))
    for cell in sorted(groups):
        validation_indices = np.asarray(groups[cell], dtype=np.int64)
        training_indices = np.setdiff1d(all_indices, validation_indices, assume_unique=True)
        if len(training_indices) >= 3:
            folds.append((training_indices, validation_indices))
    if len(folds) < 2:
        raise ValueError(
            "Need at least two occupied spatial cells that each leave three or more "
            "training samples; collect targets across more screen regions"
        )
    return folds


def _policy_optimizer(
    policy: str, parameters: Sequence[torch.nn.Parameter], epochs: int
) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler | None]:
    learning_rate = {
        "fixed-0.003": BASE_LEARNING_RATE,
        "fixed-0.001": 0.001,
        "fixed-0.0003": 0.0003,
        "cosine-0.003": BASE_LEARNING_RATE,
        "step-0.003": BASE_LEARNING_RATE,
    }[policy]
    optimizer = torch.optim.Adam(parameters, lr=learning_rate, weight_decay=1e-4)
    if policy == "cosine-0.003":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epochs, eta_min=learning_rate * 0.1
        )
    elif policy == "step-0.003":
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=max(1, epochs // 2), gamma=0.1
        )
    else:
        scheduler = None
    return optimizer, scheduler


def _evaluate(
    model: trainer.EyeGazeCNN,
    images: torch.Tensor,
    features: torch.Tensor,
    targets: torch.Tensor,
    pixel_scale: torch.Tensor,
    batch_size: int,
) -> np.ndarray:
    model.eval()
    errors = []
    with torch.no_grad():
        for start in range(0, len(images), batch_size):
            stop = start + batch_size
            predictions = model(images[start:stop], features[start:stop])
            errors.append(
                torch.linalg.vector_norm(
                    (predictions - targets[start:stop]) * pixel_scale,
                    dim=1,
                ).cpu().numpy()
            )
    return np.concatenate(errors) if errors else np.empty(0, dtype=np.float64)


class ProgressReporter:
    def __init__(self, total_epochs: int) -> None:
        self.total_epochs = total_epochs
        self.completed_epochs = 0
        self.started_at = time.monotonic()
        self.interactive = sys.stdout.isatty()
        self.report_interval = max(1, total_epochs // 100)

    @staticmethod
    def _format_duration(seconds: float) -> str:
        seconds = max(0, int(seconds))
        hours, remainder = divmod(seconds, 3600)
        minutes, seconds = divmod(remainder, 60)
        if hours:
            return f"{hours}h{minutes:02d}m"
        if minutes:
            return f"{minutes}m{seconds:02d}s"
        return f"{seconds}s"

    def update(
        self,
        seed_index: int,
        seed_count: int,
        fold_index: int,
        fold_count: int,
        policy: str,
        epoch: int,
        epoch_count: int,
    ) -> None:
        self.completed_epochs += 1
        if not self.interactive and (
            self.completed_epochs % self.report_interval != 0
            and epoch != epoch_count
        ):
            return
        elapsed = time.monotonic() - self.started_at
        fraction = self.completed_epochs / self.total_epochs
        remaining = elapsed / self.completed_epochs * (self.total_epochs - self.completed_epochs)
        message = (
            f"seed {seed_index + 1}/{seed_count} · fold {fold_index + 1}/{fold_count} · "
            f"{policy} · epoch {epoch}/{epoch_count} · "
            f"{self.completed_epochs}/{self.total_epochs} ({fraction:.1%}) · "
            f"elapsed {self._format_duration(elapsed)} · "
            f"ETA {self._format_duration(remaining)}"
        )
        ending = "\r" if self.interactive else "\n"
        print(message, end=ending, flush=True)
        if self.completed_epochs == self.total_epochs and self.interactive:
            print(flush=True)


def compare_learning_rates(
    archive_path: Path,
    epochs: int = 20,
    batch_size: int = trainer.BATCH_SIZE,
    seeds: int = 3,
    grid_size: int = 3,
    device_name: str = "auto",
) -> dict[str, object]:
    if epochs < 1 or batch_size < 1 or seeds < 1:
        raise ValueError("Epochs, batch size, and seeds must be positive")
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")

    images, features, targets, geometry, camera_ids, screens = read_validation_archive(archive_path)
    folds = spatial_validation_folds(targets, geometry, grid_size)
    device = torch.device(device_name)
    origin_x, origin_y, width, height = geometry
    normalized_targets = targets - np.asarray((origin_x, origin_y), dtype=np.float32)
    normalized_targets /= np.asarray((width, height), dtype=np.float32)

    image_tensor = torch.as_tensor(images, dtype=torch.float32, device=device)
    feature_tensor = torch.as_tensor(features, dtype=torch.float32, device=device)
    label_tensor = torch.as_tensor(normalized_targets, dtype=torch.float32, device=device)
    pixel_scale = torch.tensor((width, height), dtype=torch.float32, device=device)
    loss_function = nn.MSELoss()
    errors_by_policy: dict[str, list[float]] = {policy: [] for policy in LEARNING_RATE_POLICIES}
    repeat_means: dict[str, list[float]] = {policy: [] for policy in LEARNING_RATE_POLICIES}
    progress = ProgressReporter(seeds * len(folds) * len(LEARNING_RATE_POLICIES) * epochs)

    print(
        f"Spatial CV: {len(images)} paired samples, {len(folds)} held-out cells, "
        f"{seeds} initialization seed(s), {epochs} epochs, device={device}.",
        flush=True,
    )
    print(
        f"Training progress: 0/{progress.total_epochs} epochs (0.0%), "
        "seed/fold/policy/epoch and ETA will update below.",
        flush=True,
    )
    if len(images) < 30 or len(folds) < 5:
        print(
            "Warning: this is a small validation set; treat policy differences as preliminary.",
            flush=True,
        )

    for seed_index in range(seeds):
        seed = 1000 + seed_index
        seed_errors: dict[str, list[float]] = {policy: [] for policy in LEARNING_RATE_POLICIES}
        for fold_index, (training_indices, validation_indices) in enumerate(folds):
            train_ids = torch.as_tensor(training_indices, dtype=torch.long, device=device)
            validation_ids = torch.as_tensor(validation_indices, dtype=torch.long, device=device)
            train_images = image_tensor[train_ids]
            train_features = feature_tensor[train_ids]
            train_targets = label_tensor[train_ids]
            validation_images = image_tensor[validation_ids]
            validation_features = feature_tensor[validation_ids]
            validation_targets = label_tensor[validation_ids]

            run_seed = seed + fold_index * 100
            torch.manual_seed(run_seed)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(run_seed)
            initial_model = trainer.EyeGazeCNN().to(device)
            initial_state = {
                name: value.detach().clone() for name, value in initial_model.state_dict().items()
            }
            del initial_model
            order_generator = torch.Generator(device=device).manual_seed(run_seed)
            epoch_orders = [
                torch.randperm(len(training_indices), generator=order_generator, device=device)
                for _ in range(epochs)
            ]

            for policy in LEARNING_RATE_POLICIES:
                model = trainer.EyeGazeCNN().to(device)
                model.load_state_dict(initial_state)
                optimizer, scheduler = _policy_optimizer(policy, model.parameters(), epochs)
                model.train()
                for epoch_index, order in enumerate(epoch_orders):
                    for start in range(0, len(training_indices), batch_size):
                        indices = order[start:start + batch_size]
                        optimizer.zero_grad(set_to_none=True)
                        predictions = model(train_images[indices], train_features[indices])
                        loss = loss_function(predictions, train_targets[indices])
                        loss.backward()
                        optimizer.step()
                    if scheduler is not None:
                        scheduler.step()
                    progress.update(
                        seed_index, seeds, fold_index, len(folds), policy,
                        epoch_index + 1, epochs,
                    )
                errors = _evaluate(
                    model, validation_images, validation_features, validation_targets,
                    pixel_scale, batch_size,
                )
                seed_errors[policy].extend(map(float, errors))
                errors_by_policy[policy].extend(map(float, errors))
                del model, optimizer, scheduler
            del initial_state

        for policy, errors in seed_errors.items():
            repeat_means[policy].append(float(np.mean(errors)))
        print(f"Completed validation seed {seed_index + 1}/{seeds}.", flush=True)

    results = {}
    for policy in LEARNING_RATE_POLICIES:
        values = np.asarray(errors_by_policy[policy], dtype=np.float64)
        repeat_values = np.asarray(repeat_means[policy], dtype=np.float64)
        results[policy] = {
            "mean_error_px": float(values.mean()),
            "median_error_px": float(np.median(values)),
            "p90_error_px": float(np.percentile(values, 90)),
            "seed_mean_error_px": repeat_values.tolist(),
            "seed_mean_std_px": float(repeat_values.std(ddof=1)) if len(repeat_values) > 1 else 0.0,
        }
    ranked = sorted(results, key=lambda policy: results[policy]["mean_error_px"])
    print("\nHeld-out spatial error (lower is better):")
    for policy in ranked:
        result = results[policy]
        print(
            f"{policy:14s} mean={result['mean_error_px']:.1f}px "
            f"median={result['median_error_px']:.1f}px "
            f"p90={result['p90_error_px']:.1f}px "
            f"seed SD={result['seed_mean_std_px']:.1f}px"
        )
    print(f"Best policy in this comparison: {ranked[0] if ranked else 'none'} (validation only; not applied to training).")

    return {
        "archive": str(archive_path),
        "samples": len(images),
        "held_out_spatial_cells": len(folds),
        "seeds": seeds,
        "epochs": epochs,
        "batch_size": batch_size,
        "device": str(device),
        "camera_ids": camera_ids,
        "screen_geometries": screens,
        "results": results,
        "ranked_policies": ranked,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=trainer.DEFAULT_ARCHIVE, help="paired CNN archive")
    parser.add_argument("--epochs", type=int, default=trainer.DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=trainer.BATCH_SIZE)
    parser.add_argument("--seeds", type=int, default=3, help="independent initializations per spatial split")
    parser.add_argument("--grid-size", type=int, default=3, help="spatial holdout grid width/height")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--output", type=Path, help="optional JSON report path; no files are written by default")
    args = parser.parse_args()

    try:
        if args.output is not None:
            if args.output.resolve() == args.data.resolve():
                raise ValueError("Validation report path must not be the training archive")
            if args.output.exists():
                raise FileExistsError(f"Refusing to overwrite validation report: {args.output}")
        report = compare_learning_rates(
            args.data,
            epochs=args.epochs,
            batch_size=args.batch_size,
            seeds=args.seeds,
            grid_size=args.grid_size,
            device_name=args.device,
        )
        if args.output is not None:
            with args.output.open("x", encoding="utf-8") as report_file:
                json.dump(report, report_file, indent=2)
                report_file.write("\n")
            print(f"Wrote validation report: {args.output}")
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        print(f"Learning-rate validation failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
