"""Create a random contact sheet from BattleGazer's saved paired eye crops."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
from PIL import Image


EYE_WIDTH = 32
EYE_HEIGHT = 24
SCALE = 3
EYE_PAIR_WIDTH = EYE_WIDTH * SCALE * 2
CAMERA_PAIR_HEIGHT = EYE_HEIGHT * SCALE
CAMERA_GAP = 2
TILE_WIDTH = EYE_PAIR_WIDTH
TILE_HEIGHT = CAMERA_PAIR_HEIGHT * 2 + CAMERA_GAP
CELL_PADDING = 4


def positive_int(value: str) -> int:
    """Parse a positive integer for a command-line option."""
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be an integer") from exc
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return parsed


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Choose random paired samples from BattleGazer's NPZ archive and "
            "save a PNG contact sheet. Each tile shows both eyes for each camera."
        )
    )
    parser.add_argument(
        "--archive",
        type=Path,
        default=Path.home() / ".config" / "battlegazer" / "nn-calibration.npz",
        help="sample archive (default: ~/.config/battlegazer/nn-calibration.npz)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("eye-contact-sheet.png"),
        help="output PNG path (default: ./eye-contact-sheet.png)",
    )
    parser.add_argument(
        "--count", type=positive_int, default=200,
        help="maximum number of distinct samples (default: 200)",
    )
    parser.add_argument(
        "--columns", type=positive_int, default=10,
        help="number of tiles per row (default: 10)",
    )
    parser.add_argument(
        "--seed", type=int, default=None,
        help="optional random seed for reproducible sample selection",
    )
    return parser


def build_contact_sheet(
    samples: np.ndarray,
    columns: int,
    seed: int | None = None,
    count: int = 200,
) -> tuple[Image.Image, np.ndarray]:
    """Build a sheet from an (n, 2, 2, 24, 32) array of normalized crops."""
    if samples.ndim != 5 or samples.shape[1:] != (2, 2, EYE_HEIGHT, EYE_WIDTH):
        raise ValueError(
            "Expected images with shape (n, 2, 2, 24, 32); "
            f"got {samples.shape}"
        )
    if len(samples) == 0:
        raise ValueError("The archive contains no eye-crop samples")
    if columns < 1:
        raise ValueError("columns must be at least 1")
    if count < 1:
        raise ValueError("count must be at least 1")

    count = min(count, len(samples))
    rng = np.random.default_rng(seed)
    selected_indices = rng.choice(len(samples), size=count, replace=False)
    selected = samples[selected_indices]
    if not np.isfinite(selected).all():
        raise ValueError("Selected eye-crop samples contain non-finite values")

    rows = math.ceil(count / columns)
    cell_width = TILE_WIDTH + 2 * CELL_PADDING
    cell_height = TILE_HEIGHT + 2 * CELL_PADDING
    sheet = Image.new(
        "L", (columns * cell_width, rows * cell_height), color=96
    )
    eye_size = (EYE_WIDTH * SCALE, EYE_HEIGHT * SCALE)

    for tile_index, sample in enumerate(selected):
        tile = Image.new("L", (TILE_WIDTH, TILE_HEIGHT), color=96)
        for camera_index in range(2):
            camera_y = camera_index * (CAMERA_PAIR_HEIGHT + CAMERA_GAP)
            for eye_index in range(2):
                crop = np.clip(
                    np.rint(sample[camera_index, eye_index] * 255.0), 0, 255
                ).astype(np.uint8)
                eye_image = Image.fromarray(crop).resize(
                    eye_size, resample=Image.Resampling.NEAREST
                )
                tile.paste(eye_image, (eye_index * eye_size[0], camera_y))
        tile_y = (tile_index // columns) * cell_height + CELL_PADDING
        tile_x = (tile_index % columns) * cell_width + CELL_PADDING
        sheet.paste(tile, (tile_x, tile_y))

    return sheet, selected_indices


def main() -> int:
    parser = make_parser()
    args = parser.parse_args()

    if args.columns < 1:
        parser.error("--columns must be at least 1")

    try:
        with np.load(args.archive, allow_pickle=False) as archive:
            if "images" not in archive:
                parser.error(f"Archive has no 'images' array: {args.archive}")
            samples = archive["images"]
        if samples.ndim != 5 or samples.shape[1:] != (2, 2, EYE_HEIGHT, EYE_WIDTH):
            parser.error(
                "Archive images must have shape (n, 2, 2, 24, 32); "
                f"got {samples.shape}"
            )
        if len(samples) == 0:
            parser.error(f"Archive contains no eye-crop samples: {args.archive}")
        if args.count > len(samples):
            print(
                f"Archive has only {len(samples)} samples; using all of them.",
                flush=True,
            )
        sheet, selected_indices = build_contact_sheet(
            samples, args.columns, args.seed, args.count
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        sheet.save(args.output, format="PNG")
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))

    count = len(selected_indices)
    rows = math.ceil(count / args.columns)
    print(
        f"Saved {count} paired samples ({args.columns} columns × {rows} rows) "
        f"to {args.output} ({sheet.width}×{sheet.height} pixels)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
