"""Hardware, runtime, and local model file probing."""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

from pydantic import BaseModel

from mgmoe.config import MODEL_CATALOG, MODELS_DIR, RUNTIME_DIR


class GpuInfo(BaseModel):
    """NVIDIA GPU telemetry from ``nvidia-smi``."""

    available: bool
    name: str = "Unavailable"
    memory_total_mib: int = 0
    memory_used_mib: int = 0
    memory_free_mib: int = 0
    driver_version: str = ""
    compute_apps: list[dict[str, str | int]] = []


class RamInfo(BaseModel):
    """Host memory metrics from ``/proc/meminfo``."""

    total_mib: int
    available_mib: int
    swap_total_mib: int
    swap_free_mib: int


class CpuInfo(BaseModel):
    """Host CPU topology separating hybrid P-cores and E-cores."""

    model_name: str
    logical_cpus: int
    p_core_cpus: list[int]
    e_core_cpus: list[int]


class LlamaRuntimeInfo(BaseModel):
    """Discovered ``llama.cpp`` binaries and supported CLI flags."""

    found: bool
    server_path: str | None = None
    bench_path: str | None = None
    lib_dir: str | None = None
    devices: list[str] = []
    supported_flags: list[str] = []


class LocalModelFiles(BaseModel):
    """Local GGUF and mmproj presence for one catalog entry."""

    key: str
    display_name: str
    role: str
    is_moe: bool
    downloaded: bool
    gguf_path: str | None = None
    gguf_size_mib: float = 0.0
    mmproj_path: str | None = None
    mmproj_size_mib: float = 0.0
    downloading: bool = False
    partial_mib: float = 0.0


class SystemProbe(BaseModel):
    """Aggregated hardware, runtime, and model state."""

    gpu: GpuInfo
    ram: RamInfo
    cpu: CpuInfo
    llama: LlamaRuntimeInfo
    models: list[LocalModelFiles]


def probe_gpu() -> GpuInfo:
    """Query the first NVIDIA GPU via ``nvidia-smi``."""
    try:
        res = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.used,memory.free,driver_version",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
        first = res.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in first.split(",")]
        apps_res = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=process_name,used_memory",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        apps: list[dict[str, str | int]] = []
        if apps_res.returncode == 0:
            for line in apps_res.stdout.strip().splitlines():
                if "," in line:
                    pname, pmem = [x.strip() for x in line.rsplit(",", 1)]
                    apps.append(
                        {
                            "name": Path(pname.split()[0]).name,
                            "used_mib": int(pmem) if pmem.isdigit() else 0,
                        }
                    )
        return GpuInfo(
            available=True,
            name=parts[0],
            memory_total_mib=int(parts[1]),
            memory_used_mib=int(parts[2]),
            memory_free_mib=int(parts[3]),
            driver_version=parts[4],
            compute_apps=apps,
        )
    except Exception:  # noqa: BLE001
        return GpuInfo(available=False)


def probe_ram() -> RamInfo:
    """Parse ``/proc/meminfo`` for host RAM and swap in MiB."""
    vals: dict[str, int] = {}
    with open("/proc/meminfo", encoding="utf-8") as fh:
        for line in fh:
            if ":" not in line:
                continue
            key, rest = line.split(":", 1)
            num = rest.strip().split()[0]
            if num.isdigit():
                vals[key] = int(num) // 1024
    return RamInfo(
        total_mib=vals.get("MemTotal", 0),
        available_mib=vals.get("MemAvailable", 0),
        swap_total_mib=vals.get("SwapTotal", 0),
        swap_free_mib=vals.get("SwapFree", 0),
    )


_CPU_CACHE: CpuInfo | None = None
_RUNTIME_CACHE: tuple[tuple[str, int] | None, LlamaRuntimeInfo] | None = None


def probe_cpu() -> CpuInfo:
    """Detect logical CPU count and hybrid P-core vs E-core CPU IDs (cached)."""
    global _CPU_CACHE
    if _CPU_CACHE is not None:
        return _CPU_CACHE
    model_name = "Unknown CPU"
    try:
        out = subprocess.check_output(["lscpu"], text=True, timeout=5)
        for line in out.splitlines():
            if line.startswith("Model name:"):
                model_name = line.split(":", 1)[1].strip()
                break
    except Exception:  # noqa: BLE001
        pass

    p_cores: list[int] = []
    e_cores: list[int] = []
    logical = os.cpu_count() or 1
    try:
        out = subprocess.check_output(
            ["lscpu", "-e=CPU,MAXMHZ"],
            text=True,
            timeout=5,
        )
        entries: list[tuple[int, float]] = []
        for line in out.splitlines()[1:]:
            cols = line.split()
            if len(cols) >= 2 and cols[0].isdigit():
                try:
                    entries.append((int(cols[0]), float(cols[1])))
                except ValueError:
                    pass
        if entries:
            logical = len(entries)
            max_mhz = max(mhz for _, mhz in entries)
            # P-cores sit in the upper boost tier (within 20% of top MAXMHZ).
            threshold = max_mhz * 0.80
            p_cores = [cpu for cpu, mhz in entries if mhz >= threshold]
            e_cores = [cpu for cpu, mhz in entries if mhz < threshold]
    except Exception:  # noqa: BLE001
        p_cores = list(range(logical))

    if not p_cores:
        p_cores = list(range(logical))

    _CPU_CACHE = CpuInfo(
        model_name=model_name,
        logical_cpus=logical,
        p_core_cpus=p_cores,
        e_core_cpus=e_cores,
    )
    return _CPU_CACHE


def find_llama_binaries() -> tuple[Path | None, Path | None, str | None]:
    """Locate ``llama-server``, ``llama-bench``, and shared library directories."""
    if not RUNTIME_DIR.exists():
        return None, None, None
    server = next(RUNTIME_DIR.rglob("llama-server"), None)
    bench = next(RUNTIME_DIR.rglob("llama-bench"), None)
    so_dirs = sorted({str(p.parent) for p in RUNTIME_DIR.rglob("*.so*") if p.is_file()})
    if server and str(server.parent) not in so_dirs:
        so_dirs.append(str(server.parent))
    lib_dir = os.pathsep.join(so_dirs) if so_dirs else None
    return server, bench, lib_dir


def llama_env(lib_dir: Path | str | None) -> dict[str, str]:
    """Return an environment dictionary with ``LD_LIBRARY_PATH`` configured."""
    env = os.environ.copy()
    if lib_dir:
        prev = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = f"{lib_dir}:{prev}" if prev else str(lib_dir)
    return env


def probe_llama_flags(server_path: Path, lib_dir: Path | str | None) -> list[str]:
    """Parse supported CLI flags from ``llama-server --help``."""
    try:
        res = subprocess.run(
            [str(server_path), "--help"],
            capture_output=True,
            text=True,
            env=llama_env(lib_dir),
            timeout=10,
            check=False,
        )
        text = res.stdout + "\n" + res.stderr
        flags = set(re.findall(r"(?<![\w-])(--?[a-zA-Z0-9][a-zA-Z0-9-]*)", text))
        return sorted(flags)
    except Exception:  # noqa: BLE001
        return []


def probe_llama_devices(server_path: Path, lib_dir: Path | str | None) -> list[str]:
    """List compute devices seen by ``llama-server --list-devices``."""
    try:
        res = subprocess.run(
            [str(server_path), "--list-devices"],
            capture_output=True,
            text=True,
            env=llama_env(lib_dir),
            timeout=10,
            check=False,
        )
        lines = []
        for line in (res.stdout + "\n" + res.stderr).splitlines():
            s = line.strip()
            if s.startswith(("CUDA", "Vulkan", "ROCm", "CPU")) or "RTX" in s or "NVIDIA" in s:
                lines.append(s)
        return lines
    except Exception:  # noqa: BLE001
        return []


def probe_llama_runtime() -> LlamaRuntimeInfo:
    """Inspect the local ``runtime/llama.cpp`` installation (cached by binary mtime)."""
    global _RUNTIME_CACHE
    server, bench, lib_dir = find_llama_binaries()
    if not server or not server.exists():
        return LlamaRuntimeInfo(found=False)

    cache_key = (str(server), server.stat().st_mtime_ns)
    if _RUNTIME_CACHE is not None and _RUNTIME_CACHE[0] == cache_key:
        return _RUNTIME_CACHE[1]

    flags = probe_llama_flags(server, lib_dir)
    devices = probe_llama_devices(server, lib_dir)
    info = LlamaRuntimeInfo(
        found=True,
        server_path=str(server),
        bench_path=str(bench) if bench and bench.exists() else None,
        lib_dir=str(lib_dir) if lib_dir else None,
        devices=devices,
        supported_flags=flags,
    )
    _RUNTIME_CACHE = (cache_key, info)
    return info


def find_local_model_files(model_key: str) -> LocalModelFiles:
    """Check whether the GGUF (and mmproj) for ``model_key`` exist under ``models/``."""
    spec = MODEL_CATALOG[model_key]
    model_dir = MODELS_DIR / model_key
    gguf_path: Path | None = None
    mmproj_path: Path | None = None
    incomplete_bytes = 0

    if model_dir.exists():
        candidates = [
            p
            for p in sorted(model_dir.rglob(spec.gguf_glob))
            if "mmproj" not in p.name.lower()
        ]
        if candidates:
            gguf_path = candidates[0]
        if spec.mmproj_glob:
            mm_candidates = sorted(model_dir.rglob(spec.mmproj_glob))
            if mm_candidates:
                mmproj_path = mm_candidates[0]
        for inc in model_dir.rglob("*.incomplete"):
            try:
                incomplete_bytes += inc.stat().st_size
            except OSError:
                pass

    return LocalModelFiles(
        key=spec.key,
        display_name=spec.display_name,
        role=spec.role,
        is_moe=spec.is_moe,
        downloaded=gguf_path is not None,
        gguf_path=str(gguf_path) if gguf_path else None,
        gguf_size_mib=round(gguf_path.stat().st_size / (1024 * 1024), 1)
        if gguf_path
        else 0.0,
        mmproj_path=str(mmproj_path) if mmproj_path else None,
        mmproj_size_mib=round(mmproj_path.stat().st_size / (1024 * 1024), 1)
        if mmproj_path
        else 0.0,
        downloading=incomplete_bytes > 0,
        partial_mib=round(incomplete_bytes / (1024 * 1024), 1),
    )


def probe_system() -> SystemProbe:
    """Collect a full hardware, runtime, and model snapshot."""
    return SystemProbe(
        gpu=probe_gpu(),
        ram=probe_ram(),
        cpu=probe_cpu(),
        llama=probe_llama_runtime(),
        models=[find_local_model_files(k) for k in MODEL_CATALOG],
    )
