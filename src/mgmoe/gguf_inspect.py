"""Fast binary GGUF tensor-geometry reader without loading weights or vocab arrays."""

from __future__ import annotations

import math
import re
import struct
from pathlib import Path
from typing import BinaryIO

from gguf import GGML_QUANT_SIZES, GGMLQuantizationType, GGUFValueType
from pydantic import BaseModel

from mgmoe.config import MODEL_CATALOG

_EXPERT_TENSOR_RE = re.compile(r"^blk\.(\d+)\.ffn_.*_exps\.")
_LAYER_TENSOR_RE = re.compile(r"^blk\.(\d+)\.")

_WANTED_KV_SUFFIXES = (
    "attention.sliding_window",
    "attention.key_length",
    "attention.head_count_kv",
)

_SCALAR_STRUCTS: dict[int, tuple[str, int]] = {
    GGUFValueType.UINT8.value: ("<B", 1),
    GGUFValueType.INT8.value: ("<b", 1),
    GGUFValueType.UINT16.value: ("<H", 2),
    GGUFValueType.INT16.value: ("<h", 2),
    GGUFValueType.UINT32.value: ("<I", 4),
    GGUFValueType.INT32.value: ("<i", 4),
    GGUFValueType.FLOAT32.value: ("<f", 4),
    GGUFValueType.BOOL.value: ("<?", 1),
    GGUFValueType.UINT64.value: ("<Q", 8),
    GGUFValueType.INT64.value: ("<q", 8),
    GGUFValueType.FLOAT64.value: ("<d", 8),
}


class ModelGeometry(BaseModel):
    """Layer and tensor footprint geometry used for VRAM/RAM budgeting."""

    model_key: str
    estimated: bool
    is_moe: bool
    total_layers: int
    expert_layer_mib: list[float]
    mean_expert_layer_mib: float
    non_expert_mib: float
    mmproj_mib: float
    scratch_mib: float
    sliding_kv_layers: int
    global_kv_layers: int
    sliding_window: int
    sliding_kv_heads: int
    global_kv_heads: int
    head_dim: int
    global_head_dim: int
    attention_k_eq_v: bool


_GEOMETRY_CACHE: dict[tuple[str, int, int, str, str], ModelGeometry] = {}


def _read_u32(fh: BinaryIO) -> int:
    return struct.unpack("<I", fh.read(4))[0]


def _read_u64(fh: BinaryIO) -> int:
    return struct.unpack("<Q", fh.read(8))[0]


def _read_str(fh: BinaryIO) -> str:
    slen = _read_u64(fh)
    return fh.read(slen).decode("utf-8", errors="replace")


def _skip_value(fh: BinaryIO, vtype: int) -> None:
    """Skip one GGUF metadata value without decoding string/array payloads."""
    if vtype == GGUFValueType.STRING.value:
        fh.seek(_read_u64(fh), 1)
    elif vtype == GGUFValueType.ARRAY.value:
        elem_type = _read_u32(fh)
        count = _read_u64(fh)
        scalar = _SCALAR_STRUCTS.get(elem_type)
        if scalar is not None:
            fh.seek(count * scalar[1], 1)
        elif elem_type == GGUFValueType.STRING.value:
            for _ in range(count):
                fh.seek(_read_u64(fh), 1)
        else:
            for _ in range(count):
                _skip_value(fh, elem_type)
    else:
        scalar = _SCALAR_STRUCTS.get(vtype)
        if scalar is None:
            raise ValueError(f"Unsupported GGUF value type: {vtype}")
        fh.seek(scalar[1], 1)


def _fast_read_gguf(path: Path) -> tuple[dict[str, int | bool], list[tuple[str, int]]]:
    """Read wanted scalar KV metadata and ``(tensor_name, n_bytes)`` in milliseconds."""
    scalars: dict[str, int | bool] = {}
    tensors: list[tuple[str, int]] = []

    with path.open("rb") as fh:
        magic = fh.read(4)
        if magic != b"GGUF":
            raise ValueError(f"Not a valid GGUF file: {path}")
        version = _read_u32(fh)
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version {version} in {path}")

        tensor_count = _read_u64(fh)
        kv_count = _read_u64(fh)

        for _ in range(kv_count):
            key = _read_str(fh)
            vtype = _read_u32(fh)
            wanted_suffix = next((s for s in _WANTED_KV_SUFFIXES if key == s or key.endswith(f".{s}")), None)
            if wanted_suffix and vtype in _SCALAR_STRUCTS:
                fmt, size = _SCALAR_STRUCTS[vtype]
                val = struct.unpack(fmt, fh.read(size))[0]
                if isinstance(val, (bool, int)):
                    scalars[wanted_suffix] = val
            else:
                _skip_value(fh, vtype)

        for _ in range(tensor_count):
            name = _read_str(fh)
            n_dims = _read_u32(fh)
            dims = struct.unpack(f"<{n_dims}Q", fh.read(8 * n_dims))
            ggml_type = _read_u32(fh)
            _read_u64(fh)  # tensor data offset
            block_size, type_size = GGML_QUANT_SIZES[GGMLQuantizationType(ggml_type)]
            n_elems = math.prod(dims) if dims else 0
            n_bytes = (n_elems // block_size) * type_size
            tensors.append((name, n_bytes))

    return scalars, tensors


def inspect_gguf(
    path: Path,
    model_key: str,
    mmproj_path: Path | None = None,
) -> ModelGeometry:
    """Parse tensor byte sizes and Gemma 4 / MedGemma 2 metadata from a GGUF file (cached)."""
    st = path.stat()
    mm_str = str(mmproj_path) if mmproj_path and mmproj_path.exists() else ""
    cache_key = (str(path), st.st_mtime_ns, st.st_size, model_key, mm_str)
    cached = _GEOMETRY_CACHE.get(cache_key)
    if cached is not None:
        return cached

    spec = MODEL_CATALOG[model_key]
    scalars, tensors = _fast_read_gguf(path)

    expert_bytes: dict[int, int] = {}
    non_expert_bytes = 0
    max_layer_idx = -1

    for name, nbytes in tensors:
        m_exp = _EXPERT_TENSOR_RE.match(name)
        if m_exp:
            idx = int(m_exp.group(1))
            expert_bytes[idx] = expert_bytes.get(idx, 0) + nbytes
            max_layer_idx = max(max_layer_idx, idx)
        else:
            non_expert_bytes += nbytes
            m_blk = _LAYER_TENSOR_RE.match(name)
            if m_blk:
                max_layer_idx = max(max_layer_idx, int(m_blk.group(1)))

    total_layers = max(max_layer_idx + 1, spec.total_layers)
    is_moe = len(expert_bytes) > 0

    mib = 1024.0 * 1024.0
    per_layer_mib = (
        [round(expert_bytes.get(i, 0) / mib, 2) for i in range(total_layers)]
        if is_moe
        else [0.0] * total_layers
    )
    mean_exp = (
        round(sum(per_layer_mib) / len(per_layer_mib), 2) if is_moe and per_layer_mib else 0.0
    )

    sw = scalars.get("attention.sliding_window")
    h_dim = scalars.get("attention.key_length")
    head_count_kv = scalars.get("attention.head_count_kv")
    mmproj_mib = (
        round(mmproj_path.stat().st_size / mib, 1)
        if mmproj_path and mmproj_path.exists()
        else spec.approx_mmproj_mib
    )

    geom = ModelGeometry(
        model_key=model_key,
        estimated=False,
        is_moe=is_moe,
        total_layers=total_layers,
        expert_layer_mib=per_layer_mib,
        mean_expert_layer_mib=mean_exp,
        non_expert_mib=round(non_expert_bytes / mib, 1),
        mmproj_mib=mmproj_mib,
        scratch_mib=spec.approx_scratch_mib,
        sliding_kv_layers=spec.sliding_kv_layers,
        global_kv_layers=spec.global_kv_layers,
        sliding_window=int(sw) if isinstance(sw, int) and sw > 0 else spec.sliding_window,
        sliding_kv_heads=(
            int(head_count_kv)
            if isinstance(head_count_kv, int) and head_count_kv > 0
            else spec.sliding_kv_heads
        ),
        global_kv_heads=spec.global_kv_heads,
        head_dim=int(h_dim) if isinstance(h_dim, int) and h_dim > 0 else spec.head_dim,
        global_head_dim=spec.global_head_dim,
        attention_k_eq_v=spec.attention_k_eq_v,
    )
    _GEOMETRY_CACHE[cache_key] = geom
    return geom


def get_model_geometry(
    model_key: str,
    gguf_path: Path | None = None,
    mmproj_path: Path | None = None,
) -> ModelGeometry:
    """Return exact geometry if ``gguf_path`` exists, else catalog fallback geometry."""
    if gguf_path and gguf_path.exists():
        return inspect_gguf(gguf_path, model_key=model_key, mmproj_path=mmproj_path)

    spec = MODEL_CATALOG[model_key]
    return ModelGeometry(
        model_key=model_key,
        estimated=True,
        is_moe=spec.is_moe,
        total_layers=spec.total_layers,
        expert_layer_mib=(
            [spec.approx_expert_layer_mib] * spec.total_layers
            if spec.is_moe
            else [0.0] * spec.total_layers
        ),
        mean_expert_layer_mib=spec.approx_expert_layer_mib,
        non_expert_mib=spec.approx_non_expert_mib,
        mmproj_mib=spec.approx_mmproj_mib,
        scratch_mib=spec.approx_scratch_mib,
        sliding_kv_layers=spec.sliding_kv_layers,
        global_kv_layers=spec.global_kv_layers,
        sliding_window=spec.sliding_window,
        sliding_kv_heads=spec.sliding_kv_heads,
        global_kv_heads=spec.global_kv_heads,
        head_dim=spec.head_dim,
        global_head_dim=spec.global_head_dim,
        attention_k_eq_v=spec.attention_k_eq_v,
    )
