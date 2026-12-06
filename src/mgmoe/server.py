"""FastAPI backend, OpenAI-compatible proxy, WebSocket telemetry, and GUI host."""

from __future__ import annotations

import asyncio
import json
import os
import signal
import threading
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from mgmoe.autotune import list_bench_history, load_profiles, run_bench_sweep
from mgmoe.config import (
    DEFAULT_LLAMA_PORT,
    DEFAULT_MODEL_KEY,
    GUI_ASSETS_DIR,
    GUI_DIST_DIR,
    MODEL_CATALOG,
)
from mgmoe.downloader import pull_model
from mgmoe.gguf_inspect import get_model_geometry
from mgmoe.launcher import MANAGER
from mgmoe.planner import build_plan
from mgmoe.probe import find_local_model_files, probe_gpu, probe_ram, probe_system
from mgmoe.proxy import extract_and_strip_thoughts, prepare_chat_payload


class PlanRequest(BaseModel):
    """Parameters for computing or launching a model plan."""

    model_key: str = DEFAULT_MODEL_KEY
    ctx_len: int = 16384
    kv_type: str = "q8_0"
    vision: bool = False
    reserve_mib: int = 400
    ncmoe_override: int | None = None
    threads: int | None = None


class PullRequest(BaseModel):
    """Parameters for downloading a model from Hugging Face."""

    model_key: str = DEFAULT_MODEL_KEY
    include_mmproj: bool = True


_pull_lock = threading.Lock()
_pull_state: dict[str, Any] = {
    "active": False,
    "model_key": None,
    "messages": [],
    "error": None,
}


def _resolve_plan(req: PlanRequest):
    if req.model_key not in MODEL_CATALOG:
        raise HTTPException(status_code=404, detail=f"Unknown model key: {req.model_key}")
    probe = probe_system()
    files = find_local_model_files(req.model_key)
    geom = get_model_geometry(
        req.model_key,
        gguf_path=Path(files.gguf_path) if files.gguf_path else None,
        mmproj_path=Path(files.mmproj_path) if files.mmproj_path else None,
    )
    plan = build_plan(
        probe,
        geom,
        model_key=req.model_key,
        ctx_len=req.ctx_len,
        kv_type=req.kv_type,
        vision=req.vision,
        reserve_mib=req.reserve_mib,
        ncmoe_override=req.ncmoe_override,
        threads=req.threads,
    )
    return probe, geom, plan


def create_app(
    on_shutdown: Callable[[], None] | None = None,
    exit_on_disconnect_s: float | None = None,
) -> FastAPI:
    """Construct the FastAPI application with REST, OpenAI proxy, WS, and GUI mounts."""

    @asynccontextmanager
    async def _lifespan(_: FastAPI):
        try:
            yield
        finally:
            MANAGER.stop()

    app = FastAPI(title="mgmoe — Lamplit Terminal", version="0.1.0", lifespan=_lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://127.0.0.1:5173", "http://localhost:5173"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    ws_state: dict[str, Any] = {"clients": 0, "ever_connected": False, "exit_task": None}

    def _trigger_shutdown() -> None:
        MANAGER.stop()
        if on_shutdown is not None:
            on_shutdown()
        elif "PYTEST_CURRENT_TEST" not in os.environ:
            os.kill(os.getpid(), signal.SIGTERM)

    @app.get("/api/probe")
    def api_probe() -> dict[str, Any]:
        return probe_system().model_dump()

    @app.get("/api/models")
    def api_models() -> dict[str, Any]:
        items = []
        for key, spec in MODEL_CATALOG.items():
            files = find_local_model_files(key)
            geom = get_model_geometry(
                key,
                gguf_path=Path(files.gguf_path) if files.gguf_path else None,
                mmproj_path=Path(files.mmproj_path) if files.mmproj_path else None,
            )
            items.append(
                {
                    "key": key,
                    "display_name": spec.display_name,
                    "role": spec.role,
                    "hf_repo": spec.hf_repo,
                    "is_moe": spec.is_moe,
                    "supports_audio": spec.supports_audio,
                    "default_ctx": spec.default_ctx,
                    "max_ctx": spec.max_ctx,
                    "approx_file_gib": spec.approx_file_gib,
                    "files": files.model_dump(),
                    "geometry": geom.model_dump(),
                }
            )
        return {"default_model": DEFAULT_MODEL_KEY, "models": items}

    @app.post("/api/plan")
    def api_plan(req: PlanRequest) -> dict[str, Any]:
        _, geom, plan = _resolve_plan(req)
        return {"plan": plan.model_dump(), "geometry": geom.model_dump()}

    @app.post("/api/start")
    def api_start(req: PlanRequest) -> dict[str, Any]:
        probe, _, plan = _resolve_plan(req)
        try:
            status = MANAGER.start(
                plan,
                probe,
                port=DEFAULT_LLAMA_PORT,
                wait_ready=False,
            )
            return {"status": status.model_dump(), "plan": plan.model_dump()}
        except FileNotFoundError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/api/stop")
    def api_stop() -> dict[str, Any]:
        return {"status": MANAGER.stop().model_dump()}

    @app.post("/api/shutdown")
    def api_shutdown() -> dict[str, Any]:
        """Stop ``llama-server`` and shut down the ``mgmoe`` backend."""
        MANAGER.stop()
        threading.Timer(0.2, _trigger_shutdown).start()
        return {"shutting_down": True}

    @app.get("/api/status")
    def api_status() -> dict[str, Any]:
        return {"status": MANAGER.status().model_dump()}

    @app.get("/api/logs")
    def api_logs(tail: int = 200) -> dict[str, Any]:
        return {"lines": MANAGER.get_logs(tail=tail)}

    @app.get("/api/pull")
    def api_pull_status() -> dict[str, Any]:
        with _pull_lock:
            return dict(_pull_state)

    @app.post("/api/pull")
    def api_pull(req: PullRequest) -> dict[str, Any]:
        if req.model_key not in MODEL_CATALOG:
            raise HTTPException(status_code=404, detail=f"Unknown model key: {req.model_key}")
        with _pull_lock:
            if _pull_state["active"]:
                raise HTTPException(status_code=409, detail="A download is already in progress")
            _pull_state.update(
                {"active": True, "model_key": req.model_key, "messages": [], "error": None}
            )

        def _worker() -> None:
            def _cb(msg: str) -> None:
                with _pull_lock:
                    _pull_state["messages"].append(msg)

            try:
                pull_model(req.model_key, include_mmproj=req.include_mmproj, progress_cb=_cb)
            except Exception as exc:  # noqa: BLE001
                with _pull_lock:
                    _pull_state["error"] = str(exc)
            finally:
                with _pull_lock:
                    _pull_state["active"] = False

        threading.Thread(target=_worker, daemon=True).start()
        return {"started": True, "model_key": req.model_key}

    @app.get("/api/profiles")
    def api_profiles() -> dict[str, Any]:
        return {"profiles": load_profiles(), "history": list_bench_history()}

    @app.post("/api/bench")
    def api_bench(req: PlanRequest) -> dict[str, Any]:
        probe, _, plan = _resolve_plan(req)
        try:
            MANAGER.stop()
            result = run_bench_sweep(plan, probe)
            return result.model_dump()
        except FileNotFoundError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.get("/v1/models")
    async def openai_models() -> JSONResponse:
        st = MANAGER.status()
        if st.state != "ready" or not st.base_url:
            return JSONResponse({"object": "list", "data": []})
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(f"{st.base_url}/v1/models")
            return JSONResponse(resp.json(), status_code=resp.status_code)

    @app.post("/v1/chat/completions")
    async def openai_chat_completions(payload: dict[str, Any]):
        st = MANAGER.status()
        if st.state != "ready" or not st.base_url:
            raise HTTPException(status_code=503, detail="llama-server is not ready")

        enable_thinking = bool(payload.pop("enable_thinking", True))
        prepared = prepare_chat_payload(payload, enable_thinking=enable_thinking)
        stream = bool(prepared.get("stream", False))
        target_url = f"{st.base_url}/v1/chat/completions"

        if not stream:
            MANAGER.set_generation_metrics(True)
            t0 = time.monotonic()
            try:
                async with httpx.AsyncClient(timeout=300.0) as client:
                    resp = await client.post(target_url, json=prepared)
                    data = resp.json()
                    usage = data.get("usage") or {}
                    comp_toks = int(usage.get("completion_tokens", 0))
                    dt = max(0.05, time.monotonic() - t0)
                    tok_s = comp_toks / dt if comp_toks else None
                    MANAGER.set_generation_metrics(False, tok_s)
                    return JSONResponse(data, status_code=resp.status_code)
            except Exception:
                MANAGER.set_generation_metrics(False)
                raise

        async def _stream_sse() -> AsyncIterator[bytes]:
            MANAGER.set_generation_metrics(True)
            t0 = time.monotonic()
            tokens = 0
            reported_tok_s: float | None = None
            try:
                async with httpx.AsyncClient(timeout=300.0) as client:
                    async with client.stream("POST", target_url, json=prepared) as resp:
                        async for line in resp.aiter_lines():
                            if line.startswith("data: "):
                                body = line[6:].strip()
                                if body != "[DONE]":
                                    try:
                                        chunk = json.loads(body)
                                        choices = chunk.get("choices") or []
                                        if choices:
                                            delta = choices[0].get("delta") or {}
                                            if delta.get("content") or delta.get("reasoning_content"):
                                                tokens += 1
                                        timings = chunk.get("timings") or {}
                                        if timings.get("predicted_per_second"):
                                            reported_tok_s = float(timings["predicted_per_second"])
                                    except Exception:  # noqa: BLE001
                                        pass
                                yield (line + "\n").encode("utf-8")
                            else:
                                yield (line + "\n").encode("utf-8")
            finally:
                dt = max(0.05, time.monotonic() - t0)
                final_tok_s = reported_tok_s if reported_tok_s is not None else (tokens / dt if tokens else None)
                MANAGER.set_generation_metrics(False, final_tok_s)

        return StreamingResponse(_stream_sse(), media_type="text/event-stream")

    @app.websocket("/ws/logs")
    async def ws_logs(ws: WebSocket) -> None:
        await ws.accept()
        q, backlog = MANAGER.subscribe_logs()
        try:
            for line in backlog[-200:]:
                await ws.send_text(line)
            while True:
                line = await q.get()
                await ws.send_text(line)
        except WebSocketDisconnect:
            pass
        finally:
            MANAGER.unsubscribe_logs(q)

    @app.websocket("/ws/telemetry")
    async def ws_telemetry(ws: WebSocket) -> None:
        await ws.accept()
        ws_state["clients"] += 1
        ws_state["ever_connected"] = True
        if ws_state["exit_task"] is not None:
            ws_state["exit_task"].cancel()
            ws_state["exit_task"] = None
        try:
            while True:
                st = MANAGER.status()
                gpu = probe_gpu()
                ram = probe_ram()
                if st.state == "error" or st.thrashing:
                    mood = "panic"
                elif st.state == "stopped":
                    mood = "sleep"
                elif st.generating:
                    mood = "reading"
                else:
                    mood = "idle"
                await ws.send_json(
                    {
                        "server": st.model_dump(),
                        "gpu": gpu.model_dump(),
                        "ram": ram.model_dump(),
                        "owl_mood": mood,
                    }
                )
                await asyncio.sleep(1.0)
        except WebSocketDisconnect:
            pass
        finally:
            ws_state["clients"] = max(0, ws_state["clients"] - 1)
            if (
                exit_on_disconnect_s is not None
                and ws_state["ever_connected"]
                and ws_state["clients"] == 0
            ):

                async def _delayed_exit() -> None:
                    await asyncio.sleep(exit_on_disconnect_s)
                    if ws_state["clients"] == 0:
                        _trigger_shutdown()

                ws_state["exit_task"] = asyncio.create_task(_delayed_exit())

    if GUI_ASSETS_DIR.exists():
        app.mount("/assets", StaticFiles(directory=str(GUI_ASSETS_DIR)), name="assets")
    if (GUI_DIST_DIR / "index.html").exists():
        app.mount("/", StaticFiles(directory=str(GUI_DIST_DIR), html=True), name="gui")
    else:

        @app.get("/", response_class=HTMLResponse)
        def gui_not_built() -> HTMLResponse:
            return HTMLResponse(
                "<!doctype html><html><head><title>mgmoe — Lamplit Terminal</title></head>"
                "<body><h1>mgmoe — Lamplit Terminal</h1>"
                "<p>Frontend bundle not built yet. Run <code>cd gui && npm install && npm run build</code>.</p>"
                "</body></html>"
            )

    return app


__all__ = ["create_app", "extract_and_strip_thoughts"]
