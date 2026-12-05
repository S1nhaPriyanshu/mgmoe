"""Configuration, filesystem paths, and MedGemma 2 model catalog."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def find_project_root() -> Path:
    """Locate the application directory containing ``pyproject.toml`` or ``gui/dist``."""
    here = Path(__file__).resolve()
    for parent in [here.parent, *here.parents]:
        if (
            (parent / "pyproject.toml").exists()
            or (parent / "gui" / "dist").exists()
            or (parent / "gui" / "assets").exists()
        ):
            return parent
    return Path.cwd()


def resolve_app_dir() -> Path:
    """Resolve the read-only application root (``MGMOE_APP_DIR`` or repo root)."""
    env_app = os.environ.get("MGMOE_APP_DIR")
    if env_app:
        return Path(env_app).expanduser().resolve()
    return find_project_root()


def resolve_data_dir(app_dir: Path | None = None) -> Path:
    """Resolve the writable data directory for runtimes, models, and benchmarks.

    Uses ``MGMOE_HOME`` if set, ``app_dir`` when running inside a local checkout
    that already holds ``runtime/``, ``models/``, or ``.git/``, and otherwise
    ``$XDG_DATA_HOME/mgmoe`` (default ``~/.local/share/mgmoe``).
    """
    env_home = os.environ.get("MGMOE_HOME")
    if env_home:
        return Path(env_home).expanduser().resolve()
    base = app_dir or resolve_app_dir()
    if (
        (base / "runtime").exists()
        or (base / "models").exists()
        or (base / ".git").exists()
        or (base / "scripts" / "install_linux.sh").exists()
    ):
        return base
    xdg_data = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
    return xdg_data.expanduser().resolve() / "mgmoe"


APP_DIR = resolve_app_dir()
DATA_DIR = resolve_data_dir(APP_DIR)
PROJECT_ROOT = APP_DIR
RUNTIME_DIR = DATA_DIR / "runtime" / "llama.cpp"
MODELS_DIR = DATA_DIR / "models"
BENCH_DIR = DATA_DIR / "bench"
PROFILES_PATH = DATA_DIR / "profiles.json"
GUI_DIR = APP_DIR / "gui"
GUI_DIST_DIR = GUI_DIR / "dist"
GUI_ASSETS_DIR = GUI_DIR / "assets"


@dataclass(frozen=True)
class ModelSpec:
    """Static catalog specification and fallback geometry for a MedGemma 2 build."""

    key: str
    display_name: str
    role: str
    hf_repo: str
    gguf_glob: str
    mmproj_glob: str | None
    is_moe: bool
    total_layers: int
    sliding_kv_layers: int
    global_kv_layers: int
    sliding_window: int
    sliding_kv_heads: int
    global_kv_heads: int
    head_dim: int
    global_head_dim: int
    attention_k_eq_v: bool
    default_ctx: int
    max_ctx: int
    supports_audio: bool
    # Analytical fallback footprint (MiB) used before the GGUF is downloaded locally.
    approx_file_gib: float
    approx_non_expert_mib: float
    approx_expert_layer_mib: float
    approx_mmproj_mib: float
    approx_scratch_mib: float


MODEL_CATALOG: dict[str, ModelSpec] = {
    "e4b": ModelSpec(
        key="e4b",
        display_name="MedGemma 2 E4B (UD-Q4_K_XL)",
        role="daily_driver",
        hf_repo="unsloth/medgemma-2-E4B-it-GGUF",
        gguf_glob="*UD-Q4_K_XL*.gguf",
        mmproj_glob="*mmproj*.gguf",
        is_moe=False,
        total_layers=42,
        sliding_kv_layers=20,
        global_kv_layers=4,
        sliding_window=512,
        sliding_kv_heads=2,
        global_kv_heads=2,
        head_dim=256,
        global_head_dim=512,
        attention_k_eq_v=False,
        default_ctx=16384,
        max_ctx=131072,
        supports_audio=True,
        approx_file_gib=5.13,
        approx_non_expert_mib=5253.0,
        approx_expert_layer_mib=0.0,
        approx_mmproj_mib=1024.0,
        approx_scratch_mib=400.0,
    ),
    "26b": ModelSpec(
        key="26b",
        display_name="MedGemma 2 26B MoE (UD-Q4_K_XL)",
        role="heavy_mode",
        hf_repo="unsloth/medgemma-2-26B-A4B-it-GGUF",
        gguf_glob="*UD-Q4_K_XL*.gguf",
        mmproj_glob="*mmproj*.gguf",
        is_moe=True,
        total_layers=30,
        sliding_kv_layers=25,
        global_kv_layers=5,
        sliding_window=1024,
        sliding_kv_heads=8,
        global_kv_heads=2,
        head_dim=256,
        global_head_dim=512,
        attention_k_eq_v=True,
        default_ctx=16384,
        max_ctx=131072,
        supports_audio=False,
        approx_file_gib=15.83,  # 17.0 GB decimal
        approx_non_expert_mib=1777.0,
        approx_expert_layer_mib=481.2,
        approx_mmproj_mib=1100.0,
        approx_scratch_mib=750.0,
    ),
    "26b-q3": ModelSpec(
        key="26b-q3",
        display_name="MedGemma 2 26B MoE (UD-Q3_K_XL)",
        role="ram_fallback",
        hf_repo="unsloth/medgemma-2-26B-A4B-it-GGUF",
        gguf_glob="*UD-Q3_K_XL*.gguf",
        mmproj_glob="*mmproj*.gguf",
        is_moe=True,
        total_layers=30,
        sliding_kv_layers=25,
        global_kv_layers=5,
        sliding_window=1024,
        sliding_kv_heads=8,
        global_kv_heads=2,
        head_dim=256,
        global_head_dim=512,
        attention_k_eq_v=True,
        default_ctx=16384,
        max_ctx=131072,
        supports_audio=False,
        approx_file_gib=12.01,  # 12.9 GB decimal
        approx_non_expert_mib=1600.0,
        approx_expert_layer_mib=356.8,
        approx_mmproj_mib=1100.0,
        approx_scratch_mib=750.0,
    ),
}

DEFAULT_MODEL_KEY = "e4b"
DEFAULT_LLAMA_PORT = 8081
DEFAULT_GUI_PORT = 8742
