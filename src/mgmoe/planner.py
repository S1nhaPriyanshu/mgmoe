"""Deterministic VRAM/RAM planner and KV-cache budget math for MedGemma 2."""

from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel

from mgmoe.config import DEFAULT_LLAMA_PORT, MODEL_CATALOG
from mgmoe.gguf_inspect import ModelGeometry
from mgmoe.probe import SystemProbe

# GGML bytes per element including quantization block scales.
KV_BYTES_PER_ELEMENT: dict[str, float] = {
    "f16": 2.0,
    "q8_0": 34.0 / 32.0,  # 1.0625
    "q4_0": 18.0 / 32.0,  # 0.5625
}


class LaunchPlan(BaseModel):
    """Computed resource allocation and ``llama-server`` configuration."""

    model_key: str
    display_name: str
    is_moe: bool
    estimated_geometry: bool
    ctx_len: int
    kv_type: str
    vision: bool
    mmproj_on_cpu: bool
    reserve_mib: int
    free_vram_mib: int
    usable_vram_mib: int
    total_layers: int
    gpu_expert_layers: int
    cpu_expert_layers: int  # passed as --n-cpu-moe / -ncmoe
    ngl: int
    threads: int
    batch_size: int
    ubatch_size: int
    vram_non_expert_mib: float
    vram_experts_mib: float
    vram_kv_mib: float
    vram_mmproj_mib: float
    vram_scratch_mib: float
    vram_total_mib: float
    vram_fits: bool
    ram_available_mib: int
    ram_experts_mib: float
    ram_mmproj_mib: float
    ram_total_needed_mib: float
    ram_verdict: Literal["ok", "tight", "thrash_risk"]
    recommended_fallback: str | None = None
    warnings: list[str] = []
    cli_preview: list[str] = []


def compute_kv_cache_mib(
    geom: ModelGeometry,
    ctx_len: int,
    kv_type: str = "q8_0",
) -> float:
    """Compute exact KV cache size in MiB for Gemma 4 / MedGemma 2 models."""
    bpe = KV_BYTES_PER_ELEMENT.get(kv_type.lower(), KV_BYTES_PER_ELEMENT["q8_0"])
    mib = 1024.0 * 1024.0

    local_tokens = min(ctx_len, geom.sliding_window)
    # Sliding-window layers always store separate K and V.
    local_elems = (
        geom.sliding_kv_layers
        * local_tokens
        * geom.sliding_kv_heads
        * geom.head_dim
        * 2
    )
    # Global layers unify K=V when attention_k_eq_v is True (MedGemma 2 26B).
    global_kv_mult = 1 if geom.attention_k_eq_v else 2
    global_elems = (
        geom.global_kv_layers
        * ctx_len
        * geom.global_kv_heads
        * geom.global_head_dim
        * global_kv_mult
    )
    return round((local_elems + global_elems) * bpe / mib, 2)


def build_plan(
    probe: SystemProbe,
    geom: ModelGeometry,
    model_key: str,
    ctx_len: int = 16384,
    kv_type: str = "q8_0",
    vision: bool = False,
    reserve_mib: int = 400,
    ncmoe_override: int | None = None,
    threads: int | None = None,
    port: int = DEFAULT_LLAMA_PORT,
) -> LaunchPlan:
    """Compute a deterministic GPU/RAM split and safety verdict."""
    spec = MODEL_CATALOG[model_key]
    free_vram = probe.gpu.memory_free_mib if probe.gpu.available else 0
    usable_vram = max(0, free_vram - reserve_mib)
    kv_mib = compute_kv_cache_mib(geom, ctx_len=ctx_len, kv_type=kv_type)

    # On 26B MoE, offload mmproj to CPU so we don't sacrifice 2-3 GPU expert layers.
    mmproj_on_cpu = bool(vision and geom.is_moe)
    vram_mmproj = geom.mmproj_mib if (vision and not mmproj_on_cpu) else 0.0
    ram_mmproj = geom.mmproj_mib if (vision and mmproj_on_cpu) else 0.0

    p_cores = len(probe.cpu.p_core_cpus)
    chosen_threads = threads if threads is not None else max(1, min(8, p_cores))
    batch_size = 2048 if geom.is_moe else 1024
    ubatch_size = 1024 if geom.is_moe else 512

    warnings: list[str] = []
    recommended_fallback: str | None = None

    if not geom.is_moe:
        gpu_experts = 0
        cpu_experts = 0
        vram_experts = 0.0
        ram_experts = 0.0
        vram_total = (
            geom.non_expert_mib + kv_mib + vram_mmproj + geom.scratch_mib
        )
        vram_fits = vram_total <= usable_vram
        if not vram_fits:
            warnings.append(
                f"E4B needs ~{vram_total:.0f} MiB VRAM vs {usable_vram} MiB usable; "
                "disable vision or lower context."
            )
    else:
        fixed_vram = geom.non_expert_mib + kv_mib + vram_mmproj + geom.scratch_mib
        budget_for_experts = max(0.0, usable_vram - fixed_vram)
        if ncmoe_override is not None:
            cpu_experts = max(0, min(geom.total_layers, int(ncmoe_override)))
            gpu_experts = geom.total_layers - cpu_experts
        else:
            layer_cost = geom.mean_expert_layer_mib or 481.2
            gpu_experts = max(
                0,
                min(geom.total_layers, math.floor(budget_for_experts / layer_cost)),
            )
            cpu_experts = geom.total_layers - gpu_experts

        # Layer indices are ordered 0..total_layers-1; llama.cpp puts the first
        # `gpu_experts` layers on GPU and the remaining `cpu_experts` on CPU.
        vram_experts = round(sum(geom.expert_layer_mib[:gpu_experts]), 1)
        ram_experts = round(sum(geom.expert_layer_mib[gpu_experts:]), 1)
        vram_total = fixed_vram + vram_experts
        vram_fits = vram_total <= usable_vram
        if not vram_fits:
            warnings.append(
                f"Selected split ({gpu_experts} GPU / {cpu_experts} CPU) needs "
                f"{vram_total:.0f} MiB VRAM > {usable_vram} MiB usable. Increase -ncmoe."
            )

    ram_total_needed = round(ram_experts + ram_mmproj, 1)
    ram_avail = probe.ram.available_mib
    if ram_total_needed == 0:
        ram_verdict: Literal["ok", "tight", "thrash_risk"] = "ok"
    elif ram_total_needed + 1024 <= ram_avail:
        ram_verdict = "ok"
    elif ram_total_needed <= ram_avail:
        ram_verdict = "tight"
        warnings.append(
            f"Host RAM is tight ({ram_total_needed / 1024:.1f} GiB experts vs "
            f"{ram_avail / 1024:.1f} GiB available). Close browser/Discord to avoid paging."
        )
    else:
        ram_verdict = "thrash_risk"
        warnings.append(
            f"Thrash risk: offloaded experts need {ram_total_needed / 1024:.1f} GiB RAM "
            f"but only {ram_avail / 1024:.1f} GiB is available. llama.cpp will re-read from NVMe."
        )
        if model_key == "26b":
            recommended_fallback = "26b-q3"
            warnings.append(
                "Switch to '26b-q3' (UD-Q3_K_XL, 12.9 GB) or free host RAM before launching."
            )

    if geom.estimated:
        warnings.append(
            "Using analytical footprint estimates because local GGUF has not been downloaded yet."
        )

    cli_preview = [
        "llama-server",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "-m",
        f"models/{model_key}/{spec.gguf_glob.replace('*', '')}",
        "-ngl",
        "99",
        "-c",
        str(ctx_len),
        "-ctk",
        kv_type,
        "-ctv",
        kv_type,
        "-fa",
        "on",
        "-t",
        str(chosen_threads),
        "-b",
        str(batch_size),
        "-ub",
        str(ubatch_size),
        "--fit",
        "off",
        "--jinja",
    ]
    if geom.is_moe:
        cli_preview.extend(["-ncmoe", str(cpu_experts), "--no-op-offload"])
    if vision:
        cli_preview.extend(["--mmproj", f"models/{model_key}/mmproj.gguf"])
        if mmproj_on_cpu:
            cli_preview.append("--no-mmproj-offload")

    return LaunchPlan(
        model_key=model_key,
        display_name=spec.display_name,
        is_moe=geom.is_moe,
        estimated_geometry=geom.estimated,
        ctx_len=ctx_len,
        kv_type=kv_type,
        vision=vision,
        mmproj_on_cpu=mmproj_on_cpu,
        reserve_mib=reserve_mib,
        free_vram_mib=free_vram,
        usable_vram_mib=usable_vram,
        total_layers=geom.total_layers,
        gpu_expert_layers=gpu_experts,
        cpu_expert_layers=cpu_experts,
        ngl=99,
        threads=chosen_threads,
        batch_size=batch_size,
        ubatch_size=ubatch_size,
        vram_non_expert_mib=round(geom.non_expert_mib, 1),
        vram_experts_mib=vram_experts,
        vram_kv_mib=kv_mib,
        vram_mmproj_mib=round(vram_mmproj, 1),
        vram_scratch_mib=round(geom.scratch_mib, 1),
        vram_total_mib=round(vram_total, 1),
        vram_fits=vram_fits,
        ram_available_mib=ram_avail,
        ram_experts_mib=ram_experts,
        ram_mmproj_mib=round(ram_mmproj, 1),
        ram_total_needed_mib=ram_total_needed,
        ram_verdict=ram_verdict,
        recommended_fallback=recommended_fallback,
        warnings=warnings,
        cli_preview=cli_preview,
    )
