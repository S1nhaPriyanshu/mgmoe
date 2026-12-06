"""DICOM radiology viewer utilities: window/level presets, PHI stripping, and bbox extraction."""

from __future__ import annotations

import base64
import io
import json
import re
from typing import Any

import numpy as np
import pydicom
from PIL import Image

from .phi import HIPAA_DICOM_PHI_TAGS

# Standard radiology Window Center (WC) / Window Width (WW) presets in Hounsfield Units (HU).
WINDOW_PRESETS: dict[str, tuple[float | None, float | None]] = {
    "auto": (None, None),
    "lung": (-600.0, 1500.0),
    "bone": (300.0, 1500.0),
    "soft_tissue": (40.0, 400.0),
    "brain": (40.0, 80.0),
    "mediastinum": (50.0, 350.0),
}


def _first_number(val: Any) -> float | None:
    if val is None:
        return None
    if isinstance(val, (list, tuple, pydicom.multival.MultiValue)):
        return float(val[0]) if len(val) > 0 else None
    return float(val)


def _apply_window(arr: np.ndarray, wc: float, ww: float) -> np.ndarray:
    low = wc - ww / 2.0
    high = wc + ww / 2.0
    if high <= low:
        high = low + 1.0
    clipped = np.clip(arr, low, high)
    scaled = (clipped - low) / (high - low) * 255.0
    return scaled.astype(np.uint8)


def render_dicom_bytes(
    raw_bytes: bytes,
    preset: str = "auto",
    wc: float | None = None,
    ww: float | None = None,
    strip_phi: bool = True,
    max_dim: int = 1024,
) -> dict[str, Any]:
    """Decode a DICOM file, apply window/level, strip PHI metadata, and return PNG base64."""
    ds = pydicom.dcmread(io.BytesIO(raw_bytes), force=True)
    if not hasattr(ds, "PixelData"):
        raise ValueError("DICOM file does not contain PixelData")

    pixel_array = ds.pixel_array.astype(np.float32)
    if pixel_array.ndim == 3 and pixel_array.shape[0] > 1 and pixel_array.shape[-1] not in (3, 4):
        # Multi-frame stack: take middle slice for 2D preview
        pixel_array = pixel_array[pixel_array.shape[0] // 2]

    slope = float(getattr(ds, "RescaleSlope", 1.0) or 1.0)
    intercept = float(getattr(ds, "RescaleIntercept", 0.0) or 0.0)
    pixel_array = pixel_array * slope + intercept

    photometric = str(getattr(ds, "PhotometricInterpretation", "MONOCHROME2")).upper()

    if wc is not None and ww is not None:
        used_wc, used_ww = float(wc), float(ww)
        used_preset = "custom"
    elif preset in WINDOW_PRESETS and WINDOW_PRESETS[preset][0] is not None:
        used_wc, used_ww = WINDOW_PRESETS[preset]  # type: ignore[misc]
        used_preset = preset
    else:
        ds_wc = _first_number(getattr(ds, "WindowCenter", None))
        ds_ww = _first_number(getattr(ds, "WindowWidth", None))
        if ds_wc is not None and ds_ww is not None and ds_ww > 0:
            used_wc, used_ww = ds_wc, ds_ww
        else:
            p_min, p_max = float(np.percentile(pixel_array, 1)), float(np.percentile(pixel_array, 99))
            used_wc = (p_min + p_max) / 2.0
            used_ww = max(p_max - p_min, 1.0)
        used_preset = "auto"

    if pixel_array.ndim == 3 and pixel_array.shape[-1] in (3, 4):
        rgb = np.clip(pixel_array[..., :3], 0, 255).astype(np.uint8)
        img = Image.fromarray(rgb, mode="RGB")
    else:
        u8 = _apply_window(pixel_array, used_wc, used_ww)  # type: ignore[arg-type]
        if photometric == "MONOCHROME1":
            u8 = 255 - u8
        img = Image.fromarray(u8, mode="L")

    orig_w, orig_h = img.size
    if max(orig_w, orig_h) > max_dim:
        img.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    png_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    stripped_tags: list[str] = []
    if strip_phi:
        for tag_name in HIPAA_DICOM_PHI_TAGS:
            if hasattr(ds, tag_name):
                stripped_tags.append(tag_name)

    metadata = {
        "modality": str(getattr(ds, "Modality", "UNKNOWN")),
        "study_description": str(getattr(ds, "StudyDescription", "")),
        "series_description": str(getattr(ds, "SeriesDescription", "")),
        "body_part_examined": str(getattr(ds, "BodyPartExamined", "")),
        "rows": int(getattr(ds, "Rows", orig_h)),
        "columns": int(getattr(ds, "Columns", orig_w)),
        "photometric_interpretation": photometric,
        "phi_stripped": strip_phi,
        "stripped_phi_tags": stripped_tags,
    }

    return {
        "png_base64": png_b64,
        "data_url": f"data:image/png;base64,{png_b64}",
        "width": img.size[0],
        "height": img.size[1],
        "preset": used_preset,
        "window_center": round(float(used_wc), 2),  # type: ignore[arg-type]
        "window_width": round(float(used_ww), 2),  # type: ignore[arg-type]
        "metadata": metadata,
    }


_BBOX_JSON_RE = re.compile(
    r'\{"(?:box_2d|bbox)"\s*:\s*\[\s*(\d{1,4})\s*,\s*(\d{1,4})\s*,\s*(\d{1,4})\s*,\s*(\d{1,4})\s*\][^}]*\}',
)
_BBOX_RAW_RE = re.compile(r"\[\s*(\d{1,4})\s*,\s*(\d{1,4})\s*,\s*(\d{1,4})\s*,\s*(\d{1,4})\s*\]")


def extract_bounding_boxes(text: str) -> list[dict[str, Any]]:
    """Extract MedGemma-style normalized [ymin, xmin, ymax, xmax] (0-1000) bounding boxes."""
    if not text:
        return []

    boxes: list[dict[str, Any]] = []
    seen: set[tuple[int, int, int, int]] = set()

    for match in _BBOX_JSON_RE.finditer(text):
        try:
            obj = json.loads(match.group(0))
            coords = obj.get("box_2d") or obj.get("bbox")
            if isinstance(coords, list) and len(coords) == 4:
                ymin, xmin, ymax, xmax = (int(c) for c in coords)
                if 0 <= ymin < ymax <= 1000 and 0 <= xmin < xmax <= 1000:
                    key = (ymin, xmin, ymax, xmax)
                    if key not in seen:
                        seen.add(key)
                        boxes.append({
                            "box_2d": [ymin, xmin, ymax, xmax],
                            "label": str(obj.get("label", "Finding")),
                        })
        except Exception:
            continue

    if not boxes:
        for match in _BBOX_RAW_RE.finditer(text):
            ymin, xmin, ymax, xmax = (int(match.group(i)) for i in range(1, 5))
            if 0 <= ymin < ymax <= 1000 and 0 <= xmin < xmax <= 1000:
                key = (ymin, xmin, ymax, xmax)
                if key not in seen:
                    seen.add(key)
                    boxes.append({"box_2d": [ymin, xmin, ymax, xmax], "label": "Finding"})

    return boxes
