"""Command-line interface for ``mgmoe``."""

from __future__ import annotations

import argparse
import signal
import sys
import time
from pathlib import Path

from mgmoe.autotune import run_bench_sweep
from mgmoe.config import DEFAULT_GUI_PORT, DEFAULT_LLAMA_PORT, DEFAULT_MODEL_KEY, MODEL_CATALOG
from mgmoe.desktop import launch_gui
from mgmoe.downloader import pull_model
from mgmoe.gguf_inspect import get_model_geometry
from mgmoe.launcher import MANAGER
from mgmoe.mcp_server import run_mcp
from mgmoe.planner import build_plan
from mgmoe.probe import find_local_model_files, probe_system
from mgmoe.runtime_setup import DEFAULT_LLAMA_RELEASE, install_llama_runtime


def _compute_plan(args: argparse.Namespace):
    probe = probe_system()
    files = find_local_model_files(args.model)
    geom = get_model_geometry(
        args.model,
        gguf_path=Path(files.gguf_path) if files.gguf_path else None,
        mmproj_path=Path(files.mmproj_path) if files.mmproj_path else None,
    )
    plan = build_plan(
        probe,
        geom,
        model_key=args.model,
        ctx_len=args.ctx,
        kv_type=args.kv,
        vision=args.vision,
        ncmoe_override=args.ncmoe,
        threads=args.threads,
        port=getattr(args, "port", DEFAULT_LLAMA_PORT),
    )
    return probe, geom, plan


def _cmd_probe(_: argparse.Namespace) -> int:
    p = probe_system()
    print(f"GPU    : {p.gpu.name} ({p.gpu.memory_free_mib}/{p.gpu.memory_total_mib} MiB free, driver {p.gpu.driver_version})")
    print(f"RAM    : {p.ram.available_mib}/{p.ram.total_mib} MiB available (swap {p.ram.swap_free_mib}/{p.ram.swap_total_mib} MiB)")
    print(f"CPU    : {p.cpu.model_name} ({len(p.cpu.p_core_cpus)} P-core threads: {p.cpu.p_core_cpus})")
    print(f"llama  : {'OK ' + (p.llama.server_path or '') if p.llama.found else 'MISSING'}")
    if p.llama.devices:
        print(f"Devices: {', '.join(p.llama.devices)}")
    print(f"Flags  : {len(p.llama.supported_flags)} detected")
    for m in p.models:
        state = f"downloaded ({m.gguf_size_mib:.0f} MiB)" if m.downloaded else "not downloaded"
        print(f"Model  : {m.key:7s} [{m.role}] -> {state}")
    return 0


def _cmd_plan(args: argparse.Namespace) -> int:
    _, _, plan = _compute_plan(args)
    print(f"Plan   : {plan.display_name}")
    print(f"Context: {plan.ctx_len} tokens ({plan.kv_type} KV = {plan.vram_kv_mib} MiB), vision={plan.vision}")
    if plan.is_moe:
        print(f"MoE    : {plan.gpu_expert_layers} GPU / {plan.cpu_expert_layers} CPU (-ncmoe {plan.cpu_expert_layers})")
    print(f"VRAM   : {plan.vram_total_mib:.0f} / {plan.usable_vram_mib} MiB usable (fits={plan.vram_fits})")
    print(f"HostRAM: {plan.ram_total_needed_mib:.0f} MiB needed / {plan.ram_available_mib} MiB available -> verdict={plan.ram_verdict}")
    if plan.recommended_fallback:
        print(f"Hint   : Consider `--model {plan.recommended_fallback}` (UD-Q3_K_XL, 12.9 GB)")
    for w in plan.warnings:
        print(f"Warn   : {w}")
    print("Command:", " ".join(plan.cli_preview))
    return 0


def _cmd_pull(args: argparse.Namespace) -> int:
    res = pull_model(
        args.model,
        include_mmproj=not args.no_mmproj,
        progress_cb=lambda m: print(f"[pull] {m}"),
    )
    print("Downloaded:", res)
    return 0


def _cmd_up(args: argparse.Namespace) -> int:
    probe, _, plan = _compute_plan(args)
    for w in plan.warnings:
        print(f"[warn] {w}", file=sys.stderr)
    status = MANAGER.start(plan, probe, port=args.port, wait_ready=True)
    print(f"Ready at {status.base_url} (pid={status.pid}, ncmoe={status.ncmoe}). Ctrl+C to stop.")

    def _stop(*_) -> None:
        MANAGER.stop()
        raise SystemExit(0)

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)
    while True:
        time.sleep(1.0)


def _cmd_down(_: argparse.Namespace) -> int:
    MANAGER.stop()
    print("Stopped.")
    return 0


def _cmd_status(_: argparse.Namespace) -> int:
    print(MANAGER.status().model_dump_json(indent=2))
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    probe, _, plan = _compute_plan(args)
    res = run_bench_sweep(plan, probe)
    print(res.model_dump_json(indent=2))
    return 0


def _cmd_gui(args: argparse.Namespace) -> int:
    launch_gui(port=args.port, browser_only=args.browser)
    return 0


def _cmd_setup_runtime(args: argparse.Namespace) -> int:
    info = install_llama_runtime(
        backend=args.backend,
        release=args.release,
        progress_cb=lambda m: print(f"[setup-runtime] {m}"),
    )
    print(f"Devices: {', '.join(info.devices) or 'CPU'}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Construct the ``mgmoe`` argument parser."""
    p = argparse.ArgumentParser(prog="mgmoe", description="MedGemma 2 8GB VRAM orchestrator")
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("probe", help="inspect GPU, RAM, P-cores, llama.cpp, and local models")

    def _add_plan_args(sp: argparse.ArgumentParser, default_model: str = DEFAULT_MODEL_KEY) -> None:
        sp.add_argument("--model", choices=list(MODEL_CATALOG), default=default_model)
        sp.add_argument("--ctx", type=int, default=16384)
        sp.add_argument("--kv", choices=["q8_0", "q4_0", "f16"], default="q8_0")
        sp.add_argument("--vision", action="store_true")
        sp.add_argument("--ncmoe", type=int, default=None)
        sp.add_argument("--threads", type=int, default=None)

    _add_plan_args(sub.add_parser("plan", help="compute VRAM/RAM split without launching"))

    sp_pull = sub.add_parser("pull", help="download a MedGemma 2 GGUF from Hugging Face")
    sp_pull.add_argument("model", choices=list(MODEL_CATALOG), nargs="?", default=DEFAULT_MODEL_KEY)
    sp_pull.add_argument("--no-mmproj", action="store_true")

    sp_up = sub.add_parser("up", help="launch llama-server on 127.0.0.1")
    _add_plan_args(sp_up)
    sp_up.add_argument("--port", type=int, default=DEFAULT_LLAMA_PORT)

    sub.add_parser("down", help="stop llama-server")
    sub.add_parser("status", help="print live server status")

    sp_bench = sub.add_parser("bench", help="sweep ncmoe and thread counts via llama-bench")
    _add_plan_args(sp_bench, default_model="26b")

    sp_gui = sub.add_parser("gui", help="open the Lamplit Terminal desktop GUI")
    sp_gui.add_argument("--port", type=int, default=DEFAULT_GUI_PORT)
    sp_gui.add_argument("--browser", action="store_true", help="open in system browser instead of pywebview")

    sp_setup = sub.add_parser(
        "setup-runtime",
        help="download prebuilt llama.cpp binaries (CUDA/Vulkan/CPU) with no sudo",
    )
    sp_setup.add_argument(
        "--backend",
        choices=["auto", "cuda-12.8", "vulkan", "cpu"],
        default="auto",
    )
    sp_setup.add_argument("--release", default=DEFAULT_LLAMA_RELEASE)

    sub.add_parser("mcp", help="run the stdio MCP server for Antigravity IDE")
    return p


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = build_parser()
    args = parser.parse_args(argv)
    handlers = {
        "probe": _cmd_probe,
        "plan": _cmd_plan,
        "pull": _cmd_pull,
        "up": _cmd_up,
        "down": _cmd_down,
        "status": _cmd_status,
        "bench": _cmd_bench,
        "gui": _cmd_gui,
        "setup-runtime": _cmd_setup_runtime,
        "mcp": lambda _: run_mcp() or 0,
    }
    return handlers[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
