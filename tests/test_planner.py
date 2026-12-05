"""Unit tests for Gemma 4 / MedGemma 2 KV cache math and GPU/RAM offloading planner."""

from __future__ import annotations

import pytest

from mgmoe.gguf_inspect import get_model_geometry
from mgmoe.planner import build_plan, compute_kv_cache_mib
from mgmoe.probe import CpuInfo, GpuInfo, LlamaRuntimeInfo, RamInfo, SystemProbe


def _fake_probe(
    free_vram_mib: int = 7600,
    ram_avail_mib: int = 12000,
    ram_total_mib: int = 16000,
) -> SystemProbe:
    return SystemProbe(
        gpu=GpuInfo(
            available=True,
            name="NVIDIA GeForce RTX 4070 Laptop GPU",
            memory_total_mib=8188,
            memory_used_mib=8188 - free_vram_mib,
            memory_free_mib=free_vram_mib,
            driver_version="595.91.07",
        ),
        ram=RamInfo(
            total_mib=ram_total_mib,
            available_mib=ram_avail_mib,
            swap_total_mib=511,
            swap_free_mib=511,
        ),
        cpu=CpuInfo(
            model_name="13th Gen Intel(R) Core(TM) i7-13700HX",
            logical_cpus=24,
            p_core_cpus=list(range(16)),
            e_core_cpus=list(range(16, 24)),
        ),
        llama=LlamaRuntimeInfo(
            found=True,
            server_path="/opt/llama/llama-server",
            supported_flags=["--n-cpu-moe", "-ncmoe", "--no-op-offload", "--fit", "--jinja", "-fa", "-ctk", "-ctv", "--no-mmproj-offload"],
        ),
        models=[],
    )


def test_e4b_kv_cache_matches_gemma4_spec() -> None:
    geom = get_model_geometry("e4b")
    kv_16k = compute_kv_cache_mib(geom, ctx_len=16384, kv_type="q8_0")
    kv_32k = compute_kv_cache_mib(geom, ctx_len=32768, kv_type="q8_0")
    assert kv_16k == pytest.approx(146.625, abs=0.05)
    assert kv_32k == pytest.approx(282.625, abs=0.05)


def test_26b_kv_cache_unified_kv_matches_spec() -> None:
    geom = get_model_geometry("26b")
    kv_16k = compute_kv_cache_mib(geom, ctx_len=16384, kv_type="q8_0")
    kv_128k_q8 = compute_kv_cache_mib(geom, ctx_len=131072, kv_type="q8_0")
    kv_128k_q4 = compute_kv_cache_mib(geom, ctx_len=131072, kv_type="q4_0")
    assert kv_16k == pytest.approx(191.25, abs=0.05)
    assert kv_128k_q8 == pytest.approx(786.25, abs=0.05)
    assert kv_128k_q4 == pytest.approx(416.25, abs=0.05)


def test_26b_split_at_7200_usable_vram_gives_ncmoe_21() -> None:
    # 7600 free - 400 reserve = 7200 MiB usable -> 9 GPU / 21 CPU (-ncmoe 21)
    probe = _fake_probe(free_vram_mib=7600, ram_avail_mib=16000)
    geom = get_model_geometry("26b")
    plan = build_plan(probe, geom, model_key="26b", ctx_len=16384, kv_type="q8_0", reserve_mib=400)
    assert plan.gpu_expert_layers == 9
    assert plan.cpu_expert_layers == 21
    assert plan.vram_fits is True
    assert plan.ram_verdict == "ok"


def test_26b_thrash_risk_recommends_26b_q3_on_16gb_host() -> None:
    probe = _fake_probe(free_vram_mib=7526, ram_avail_mib=7600)
    geom = get_model_geometry("26b")
    plan = build_plan(probe, geom, model_key="26b", ctx_len=16384)
    assert plan.ram_verdict == "thrash_risk"
    assert plan.recommended_fallback == "26b-q3"
    assert any("26b-q3" in w for w in plan.warnings)


def test_26b_vision_offloads_mmproj_to_cpu() -> None:
    probe = _fake_probe(free_vram_mib=7526, ram_avail_mib=14000)
    geom = get_model_geometry("26b")
    plan = build_plan(probe, geom, model_key="26b", vision=True)
    assert plan.mmproj_on_cpu is True
    assert plan.vram_mmproj_mib == 0.0
    assert "--no-mmproj-offload" in plan.cli_preview
