"""Stdio MCP server exposing ``mgmoe`` planning, lifecycle, and benchmark tools."""

from __future__ import annotations

from mcp.server.mcpserver import MCPServer

from mgmoe.autotune import run_bench_sweep
from mgmoe.config import DEFAULT_LLAMA_PORT, DEFAULT_MODEL_KEY
from mgmoe.gguf_inspect import get_model_geometry
from mgmoe.launcher import MANAGER
from mgmoe.planner import build_plan
from mgmoe.probe import find_local_model_files, probe_system

mcp = MCPServer("mgmoe")


def _make_plan(
    model_key: str,
    ctx_len: int = 16384,
    kv_type: str = "q8_0",
    vision: bool = False,
    ncmoe_override: int | None = None,
) -> tuple[dict, object, object]:
    probe = probe_system()
    files = find_local_model_files(model_key)
    from pathlib import Path

    geom = get_model_geometry(
        model_key,
        gguf_path=Path(files.gguf_path) if files.gguf_path else None,
        mmproj_path=Path(files.mmproj_path) if files.mmproj_path else None,
    )
    plan = build_plan(
        probe,
        geom,
        model_key=model_key,
        ctx_len=ctx_len,
        kv_type=kv_type,
        vision=vision,
        ncmoe_override=ncmoe_override,
    )
    return plan.model_dump(), plan, probe


@mcp.tool()
def probe() -> dict:
    """Inspect GPU VRAM, host RAM, P-core topology, llama.cpp flags, and local models."""
    return probe_system().model_dump()


@mcp.tool()
def plan(
    model_key: str = DEFAULT_MODEL_KEY,
    ctx_len: int = 16384,
    kv_type: str = "q8_0",
    vision: bool = False,
    ncmoe_override: int | None = None,
) -> dict:
    """Compute a deterministic GPU/RAM split and thrash-risk verdict for MedGemma 2."""
    data, _, _ = _make_plan(model_key, ctx_len, kv_type, vision, ncmoe_override)
    return data


@mcp.tool()
def start(
    model_key: str = DEFAULT_MODEL_KEY,
    ctx_len: int = 16384,
    kv_type: str = "q8_0",
    vision: bool = False,
    ncmoe_override: int | None = None,
    port: int = DEFAULT_LLAMA_PORT,
) -> dict:
    """Start llama-server on 127.0.0.1 using the computed VRAM/RAM split."""
    _, plan_obj, probe_obj = _make_plan(model_key, ctx_len, kv_type, vision, ncmoe_override)
    status = MANAGER.start(plan_obj, probe_obj, port=port, wait_ready=True)
    return status.model_dump()


@mcp.tool()
def stop() -> dict:
    """Stop the active llama-server process cleanly."""
    return MANAGER.stop().model_dump()


@mcp.tool()
def status() -> dict:
    """Return live server state, tok/s, and major page-fault thrash metrics."""
    return MANAGER.status().model_dump()


@mcp.tool()
def logs(tail: int = 100) -> list[str]:
    """Return the last ``tail`` lines of llama-server output."""
    return MANAGER.get_logs(tail=tail)


@mcp.tool()
def bench(
    model_key: str = "26b",
    ctx_len: int = 16384,
) -> dict:
    """Run a llama-bench sweep over ncmoe and P-core thread counts."""
    _, plan_obj, probe_obj = _make_plan(model_key, ctx_len=ctx_len)
    return run_bench_sweep(plan_obj, probe_obj).model_dump()


@mcp.tool()
def clinical_calc(calculator: str, params: dict) -> dict:
    """Run a deterministic clinical calculator (e.g., egfr_ckd_epi_2021, curb65, meld_na)."""
    from .clinical import run_calculator

    return run_calculator(calculator, params)


@mcp.tool()
def parse_clinical_record(text: str, fmt: str = "auto", redact_phi: bool = True) -> dict:
    """Parse FHIR R4 JSON or HL7 v2 text into compact Markdown with optional HIPAA PHI redaction."""
    from .clinical import parse_clinical_record as _parse

    return _parse(text, fmt=fmt, redact_phi=redact_phi)


@mcp.tool()
def redact_phi(text: str) -> dict:
    """Redact HIPAA Safe Harbor identifiers (SSN, MRN, phone, email, DOB, dates, addresses) from text."""
    from .clinical import redact_phi_text

    return redact_phi_text(text)


@mcp.tool()
def inspect_dicom(path: str, preset: str = "auto", strip_phi: bool = True) -> dict:
    """Inspect a local DICOM file, returning de-identified metadata and window/level parameters."""
    from pathlib import Path
    from .clinical import render_dicom_bytes

    raw = Path(path).read_bytes()
    res = render_dicom_bytes(raw, preset=preset, strip_phi=strip_phi)
    res.pop("png_base64", None)
    res.pop("data_url", None)
    return res


def run_mcp() -> None:
    """Run the stdio MCP server."""
    mcp.run(transport="stdio")
