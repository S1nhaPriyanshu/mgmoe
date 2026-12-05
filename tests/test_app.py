"""Tests for proxy thought-block stripping, launcher command safety, and FastAPI routes."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from mgmoe.gguf_inspect import get_model_geometry
from mgmoe.launcher import build_llama_command
from mgmoe.planner import build_plan
from mgmoe.probe import CpuInfo, GpuInfo, LlamaRuntimeInfo, LocalModelFiles, RamInfo, SystemProbe
from mgmoe.proxy import extract_and_strip_thoughts, prepare_chat_payload
from mgmoe.server import create_app


def test_strip_thought_blocks_preserves_visible_answer() -> None:
    raw = "<|channel>thought\nLet's compute eGFR.\n<channel|>\nEstimated GFR is 72 mL/min."
    visible, thought = extract_and_strip_thoughts(raw)
    assert visible == "Estimated GFR is 72 mL/min."
    assert "compute eGFR" in thought


def test_prepare_chat_payload_strips_history_and_sets_defaults() -> None:
    payload = {
        "messages": [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "<|channel>thought\nsecret\n<channel|>Hello!"},
            {"role": "user", "content": "Next"},
        ]
    }
    out = prepare_chat_payload(payload, enable_thinking=False)
    assert out["messages"][1]["content"] == "Hello!"
    assert out["temperature"] == 1.0
    assert out["top_p"] == 0.95
    assert out["top_k"] == 64
    assert out["chat_template_kwargs"]["enable_thinking"] is False


def test_build_llama_command_binds_loopback_and_filters_flags(tmp_path: Path) -> None:
    fake_gguf = tmp_path / "model.gguf"
    fake_gguf.write_bytes(b"GGUF")
    probe = SystemProbe(
        gpu=GpuInfo(available=True, memory_free_mib=7526, memory_total_mib=8188),
        ram=RamInfo(total_mib=15676, available_mib=9000, swap_total_mib=511, swap_free_mib=511),
        cpu=CpuInfo(model_name="i7", logical_cpus=16, p_core_cpus=[0, 1, 2, 3], e_core_cpus=[]),
        llama=LlamaRuntimeInfo(
            found=True,
            server_path="/tmp/llama-server",
            supported_flags=["--n-cpu-moe", "--fit", "-fa", "-ctk", "-ctv"],
        ),
        models=[],
    )
    geom = get_model_geometry("26b")
    plan = build_plan(probe, geom, model_key="26b")

    fake_files = LocalModelFiles(
        key="26b",
        display_name="26B",
        role="heavy_mode",
        is_moe=True,
        downloaded=True,
        gguf_path=str(fake_gguf),
    )
    with patch("mgmoe.launcher.find_local_model_files", return_value=fake_files):
        cmd = build_llama_command(plan, probe, port=8081)

    assert "--host" in cmd and cmd[cmd.index("--host") + 1] == "127.0.0.1"
    assert "--n-cpu-moe" in cmd
    # --no-op-offload wasn't in supported_flags so it must not be emitted.
    assert "--no-op-offload" not in cmd


def test_fastapi_endpoints_return_200() -> None:
    app = create_app()
    client = TestClient(app)

    r_models = client.get("/api/models")
    assert r_models.status_code == 200
    keys = [m["key"] for m in r_models.json()["models"]]
    assert keys == ["e4b", "26b", "26b-q3"]

    r_probe = client.get("/api/probe")
    assert r_probe.status_code == 200

    r_plan = client.post("/api/plan", json={"model_key": "26b", "ctx_len": 16384})
    assert r_plan.status_code == 200
    assert r_plan.json()["plan"]["total_layers"] == 30

    r_root = client.get("/")
    assert r_root.status_code == 200
    assert "Lamplit Terminal" in r_root.text


def test_cli_and_mcp_import_cleanly() -> None:
    import mgmoe.cli as cli_mod
    import mgmoe.mcp_server as mcp_mod

    assert callable(cli_mod.main)
    assert callable(mcp_mod.run_mcp)


def test_shutdown_endpoint_stops_manager_and_calls_hook() -> None:
    import threading
    import time

    called = threading.Event()
    app = create_app(on_shutdown=called.set)
    with patch("mgmoe.server.MANAGER.stop") as mock_stop:
        client = TestClient(app)
        resp = client.post("/api/shutdown")
        assert resp.status_code == 200
        assert resp.json()["shutting_down"] is True
        time.sleep(0.35)
        assert mock_stop.called
        assert called.is_set()


def test_lifespan_stops_manager_on_exit() -> None:
    app = create_app()
    with patch("mgmoe.server.MANAGER.stop") as mock_stop:
        with TestClient(app) as client:
            assert client.get("/api/status").status_code == 200
        assert mock_stop.called


