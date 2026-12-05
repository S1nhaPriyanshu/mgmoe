#!/usr/bin/env python3
"""Turn AI-generated owl mascot JPGs into clean, transparent pixel-art PNGs.

The generator renders "pixel art" at 1024x1024 as soft, JPEG-compressed blocks
that don't sit on an exact integer grid. This script:

1. Detects the pixel period and phase from the FFT of the image gradient.
2. Samples one colour per logical pixel (median of the block's inner area),
   which removes JPEG ringing.
3. Keys out the magenta (#ff00ff) background to transparency.
4. Quantises every frame to one shared limited palette (crisp, consistent colours).
5. Crops all frames to a common bounding box so the sprite doesn't jump.
6. Writes native-resolution frames, 4x previews and a horizontal sprite sheet
   plus a JSON descriptor for the GUI.

Usage:
    .venv/bin/python scripts/process_mascot.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "gui" / "assets" / "inbox" / "owl"
OUT_DIR = ROOT / "gui" / "assets" / "mascot"
STATES = ("idle", "sleep", "reading", "panic")
PALETTE_SIZE = 24
PADDING = 2  # logical pixels of transparent margin around the shared bbox
PREVIEW_SCALE = 4


def detect_grid(gray: np.ndarray) -> tuple[float, float, float, float]:
    """Return (period_x, phase_x, period_y, phase_y) of the pixel grid in source px."""
    out: list[float] = []
    for axis in (1, 0):  # x then y
        grad = np.abs(np.diff(gray, axis=axis)).sum(axis=1 - axis)
        grad = grad - grad.mean()
        spec = np.fft.rfft(grad)
        freqs = np.fft.rfftfreq(len(grad))
        band = (freqs > 1 / 40) & (freqs < 1 / 6)
        k = int(np.argmax(np.abs(spec) * band))
        period = 1.0 / freqs[k]
        # Gradient peaks sit on block edges; the phase of the dominant frequency
        # gives the edge offset within one period.
        edge_offset = (-np.angle(spec[k]) / (2 * np.pi)) * period % period
        out += [period, edge_offset + 0.5]  # +0.5: diff() shifts edges by half a px
    return out[0], out[1], out[2], out[3]


def sample_blocks(rgb: np.ndarray, px: float, ox: float, py: float, oy: float) -> np.ndarray:
    """Median-sample one colour per logical pixel. Returns an (H, W, 3) uint8 array."""
    h, w, _ = rgb.shape
    nx = int((w - ox) // px)
    ny = int((h - oy) // py)
    out = np.zeros((ny, nx, 3), dtype=np.uint8)
    qx, qy = px / 4, py / 4  # inner 50% of each block
    for j in range(ny):
        cy = oy + (j + 0.5) * py
        y0, y1 = int(round(cy - qy)), int(round(cy + qy)) + 1
        for i in range(nx):
            cx = ox + (i + 0.5) * px
            x0, x1 = int(round(cx - qx)), int(round(cx + qx)) + 1
            out[j, i] = np.median(rgb[y0:y1, x0:x1].reshape(-1, 3), axis=0)
    return out


def magenta_mask(rgb: np.ndarray) -> np.ndarray:
    """Boolean mask of background pixels (close to #ff00ff)."""
    r, g, b = (rgb[..., c].astype(int) for c in range(3))
    return (r > 170) & (b > 170) & (g < 110)


def to_rgba(rgb: np.ndarray) -> np.ndarray:
    """Attach an alpha channel with magenta keyed out."""
    alpha = np.where(magenta_mask(rgb), 0, 255).astype(np.uint8)
    return np.dstack([rgb, alpha])


def shared_palette(frames: list[np.ndarray], colors: int) -> Image.Image:
    """Build one adaptive palette from the opaque pixels of all frames."""
    opaque = np.concatenate([f[f[..., 3] == 255][:, :3] for f in frames])
    strip = Image.fromarray(opaque.reshape(1, -1, 3), "RGB")
    return strip.quantize(colors=colors, method=Image.Quantize.MEDIANCUT)


def apply_palette(frame: np.ndarray, pal_img: Image.Image) -> np.ndarray:
    """Map opaque pixels onto the shared palette (no dithering), keep alpha."""
    rgb = Image.fromarray(frame[..., :3], "RGB")
    q = rgb.quantize(palette=pal_img, dither=Image.Dither.NONE).convert("RGB")
    out = np.dstack([np.asarray(q), frame[..., 3]])
    out[out[..., 3] == 0] = 0  # clean fully-transparent pixels
    return out


def common_bbox(frames: list[np.ndarray]) -> tuple[int, int, int, int]:
    """Union bounding box (x0, y0, x1, y1) of opaque pixels, made square and padded."""
    x0 = y0 = 10**9
    x1 = y1 = -1
    for f in frames:
        ys, xs = np.nonzero(f[..., 3])
        x0, y0 = min(x0, xs.min()), min(y0, ys.min())
        x1, y1 = max(x1, xs.max() + 1), max(y1, ys.max() + 1)
    side = max(x1 - x0, y1 - y0) + 2 * PADDING
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    return cx - side // 2, cy - side // 2, cx - side // 2 + side, cy - side // 2 + side


def crop_padded(frame: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    """Crop to ``box``, padding with transparency where the box leaves the frame."""
    x0, y0, x1, y1 = box
    out = np.zeros((y1 - y0, x1 - x0, 4), dtype=np.uint8)
    sx0, sy0 = max(x0, 0), max(y0, 0)
    sx1, sy1 = min(x1, frame.shape[1]), min(y1, frame.shape[0])
    out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = frame[sy0:sy1, sx0:sx1]
    return out


def main() -> int:
    """Process all mascot states and write PNGs, sprite sheet and descriptor."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    frames: dict[str, np.ndarray] = {}
    for state in STATES:
        img = Image.open(SRC_DIR / f"owl_{state}.jpg").convert("RGB")
        rgb = np.asarray(img)
        px, ox, py, oy = detect_grid(np.asarray(img.convert("L"), dtype=float))
        frames[state] = to_rgba(sample_blocks(rgb, px, ox, py, oy))
        print(f"{state:8s} grid {px:.2f}x{py:.2f}px -> {frames[state].shape[1]}x{frames[state].shape[0]}")

    # Same logical size for every frame (grids can differ by one cell).
    h = min(f.shape[0] for f in frames.values())
    w = min(f.shape[1] for f in frames.values())
    frames = {k: v[:h, :w] for k, v in frames.items()}

    pal = shared_palette(list(frames.values()), PALETTE_SIZE)
    frames = {k: apply_palette(v, pal) for k, v in frames.items()}
    box = common_bbox(list(frames.values()))
    frames = {k: crop_padded(v, box) for k, v in frames.items()}

    side = next(iter(frames.values())).shape[0]
    sheet = np.concatenate([frames[s] for s in STATES], axis=1)
    for state, arr in frames.items():
        im = Image.fromarray(arr, "RGBA")
        im.save(OUT_DIR / f"owl_{state}.png")
        im.resize((side * PREVIEW_SCALE,) * 2, Image.NEAREST).save(OUT_DIR / f"owl_{state}@{PREVIEW_SCALE}x.png")
    Image.fromarray(sheet, "RGBA").save(OUT_DIR / "owl_sheet.png")

    descriptor = {
        "image": "owl_sheet.png",
        "frameSize": side,
        "frames": {s: {"x": i * side, "y": 0} for i, s in enumerate(STATES)},
        "rendering": "pixelated",
        "note": "Scale by integer factors with CSS image-rendering: pixelated.",
    }
    (OUT_DIR / "owl_sheet.json").write_text(json.dumps(descriptor, indent=2) + "\n", encoding="utf-8")
    print(f"frames {side}x{side}px, palette {PALETTE_SIZE} colours -> {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
