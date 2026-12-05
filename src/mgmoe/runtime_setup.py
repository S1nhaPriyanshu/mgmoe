"""Zero-sudo prebuilt llama.cpp runtime bootstrapper for Linux x86_64."""

from __future__ import annotations

import shutil
import subprocess
import tarfile
import tempfile
import urllib.request
from collections.abc import Callable
from pathlib import Path

from mgmoe.config import RUNTIME_DIR
from mgmoe.probe import LlamaRuntimeInfo, probe_llama_runtime

DEFAULT_LLAMA_RELEASE = "b12977"

BACKEND_ARCHIVES: dict[str, list[str]] = {
    "cuda-12.8": [
        "llama-{rel}-bin-ubuntu-cuda-12.8-x64.tar.gz",
        "cudart-llama-{rel}-bin-ubuntu-cuda-12.8-x64.tar.gz",
    ],
    "vulkan": [
        "llama-{rel}-bin-ubuntu-vulkan-x64.tar.gz",
    ],
    "cpu": [
        "llama-{rel}-bin-ubuntu-x64.tar.gz",
    ],
}


def _has_libvulkan() -> bool:
    """Check whether ``libvulkan.so.1`` is installed on the host."""
    try:
        out = subprocess.check_output(["ldconfig", "-p"], text=True, timeout=5)
        return "libvulkan.so.1" in out
    except Exception:  # noqa: BLE001
        return False


def detect_best_backend() -> str:
    """Choose the best prebuilt llama.cpp backend for the current Linux laptop."""
    if shutil.which("nvidia-smi"):
        try:
            res = subprocess.run(
                ["nvidia-smi", "-L"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if res.returncode == 0 and "GPU" in res.stdout:
                return "cuda-12.8"
        except Exception:  # noqa: BLE001
            pass
    if _has_libvulkan():
        return "vulkan"
    return "cpu"


def install_llama_runtime(
    backend: str = "auto",
    release: str = DEFAULT_LLAMA_RELEASE,
    progress_cb: Callable[[str], None] | None = None,
) -> LlamaRuntimeInfo:
    """Download and extract prebuilt Ubuntu x64 ``llama.cpp`` binaries into ``RUNTIME_DIR``."""
    chosen = detect_best_backend() if backend == "auto" else backend
    if chosen not in BACKEND_ARCHIVES:
        raise ValueError(
            f"Unsupported backend {chosen!r}; expected one of {list(BACKEND_ARCHIVES)}"
        )

    def _emit(msg: str) -> None:
        if progress_cb:
            progress_cb(msg)

    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    archives = [tmpl.format(rel=release) for tmpl in BACKEND_ARCHIVES[chosen]]
    base_url = f"https://github.com/ggml-org/llama.cpp/releases/download/{release}"

    with tempfile.TemporaryDirectory(prefix="mgmoe-llama-") as tmp_dir:
        tmp_path = Path(tmp_dir)
        for name in archives:
            url = f"{base_url}/{name}"
            tar_path = tmp_path / name
            _emit(f"Downloading {url} ...")
            urllib.request.urlretrieve(url, tar_path)  # noqa: S310 - HTTPS GitHub release URL
            _emit(f"Extracting {name} -> {RUNTIME_DIR}")
            with tarfile.open(tar_path, "r:gz") as tf:
                tf.extractall(RUNTIME_DIR, filter="data")

    info = probe_llama_runtime()
    if not info.found:
        raise RuntimeError(f"llama-server was not found under {RUNTIME_DIR} after extraction")
    _emit(f"Runtime ready ({chosen}): {info.server_path}")
    return info
