"""Subprocess lifecycle manager, log streamer, and thrash detector for ``llama-server``."""

from __future__ import annotations

import asyncio
import atexit
import collections
import ctypes
import os
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Literal

import httpx
from pydantic import BaseModel

from mgmoe.config import DEFAULT_LLAMA_PORT
from mgmoe.planner import LaunchPlan
from mgmoe.probe import SystemProbe, find_local_model_files, llama_env


class ServerStatus(BaseModel):
    """Live runtime status of the managed ``llama-server`` process."""

    state: Literal["stopped", "starting", "ready", "error"]
    model_key: str | None = None
    pid: int | None = None
    port: int = DEFAULT_LLAMA_PORT
    base_url: str | None = None
    uptime_s: float = 0.0
    ncmoe: int | None = None
    ctx_len: int | None = None
    majflt_total: int = 0
    majflt_rate: float = 0.0
    thrashing: bool = False
    generating: bool = False
    last_tok_s: float = 0.0
    last_error: str | None = None


def read_proc_majflt(pid: int) -> int:
    """Read major page faults (field 12, 1-indexed) from ``/proc/<pid>/stat``."""
    try:
        raw = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
        # comm field (2) can contain spaces/parens, so split after the last ')'.
        rparen = raw.rfind(")")
        if rparen == -1:
            return 0
        fields = raw[rparen + 2 :].split()
        # After state (index 0 = field 3), majflt (field 12) is index 9.
        return int(fields[9]) if len(fields) > 9 else 0
    except Exception:  # noqa: BLE001
        return 0


def build_llama_command(
    plan: LaunchPlan,
    probe: SystemProbe,
    port: int = DEFAULT_LLAMA_PORT,
) -> list[str]:
    """Build a feature-detected ``llama-server`` command bound to ``127.0.0.1``."""
    if not probe.llama.found or not probe.llama.server_path:
        raise RuntimeError("llama-server binary not found under runtime/llama.cpp")

    files = find_local_model_files(plan.model_key)
    if not files.downloaded or not files.gguf_path:
        raise FileNotFoundError(
            f"Model '{plan.model_key}' is not downloaded. Run `mgmoe pull {plan.model_key}` first."
        )

    flags = set(probe.llama.supported_flags)
    cmd: list[str] = []

    if probe.cpu.p_core_cpus:
        cpu_list = ",".join(str(c) for c in probe.cpu.p_core_cpus)
        cmd.extend(["taskset", "-c", cpu_list])

    cmd.extend(
        [
            probe.llama.server_path,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "-m",
            files.gguf_path,
            "-ngl",
            str(plan.ngl),
            "-c",
            str(plan.ctx_len),
            "-t",
            str(plan.threads),
            "-b",
            str(plan.batch_size),
            "-ub",
            str(plan.ubatch_size),
        ]
    )

    if "-ctk" in flags:
        cmd.extend(["-ctk", plan.kv_type])
    if "-ctv" in flags:
        cmd.extend(["-ctv", plan.kv_type])
    if "-fa" in flags:
        cmd.extend(["-fa", "on"])
    if "--fit" in flags:
        cmd.extend(["--fit", "off"])
    if "--jinja" in flags:
        cmd.append("--jinja")

    if plan.is_moe:
        if "--n-cpu-moe" in flags:
            cmd.extend(["--n-cpu-moe", str(plan.cpu_expert_layers)])
        elif "-ncmoe" in flags:
            cmd.extend(["-ncmoe", str(plan.cpu_expert_layers)])
        if "--no-op-offload" in flags:
            cmd.append("--no-op-offload")

    if plan.vision and files.mmproj_path:
        cmd.extend(["--mmproj", files.mmproj_path])
        if plan.mmproj_on_cpu and "--no-mmproj-offload" in flags:
            cmd.append("--no-mmproj-offload")

    return cmd


class LlamaManager:
    """Singleton supervisor for a single loopback ``llama-server`` process."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._status = ServerStatus(state="stopped")
        self._started_at: float = 0.0
        self._logs: deque[str] = collections.deque(maxlen=800)
        self._subscribers: set[tuple[asyncio.AbstractEventLoop, asyncio.Queue[str]]] = set()
        self._last_majflt: int = 0
        self._last_majflt_ts: float = 0.0

    def _append_log(self, line: str) -> None:
        text = line.rstrip("\r\n")
        self._logs.append(text)
        for loop, q in list(self._subscribers):
            if not loop.is_closed():
                loop.call_soon_threadsafe(q.put_nowait, text)

    def subscribe_logs(self) -> tuple[asyncio.Queue[str], list[str]]:
        """Subscribe the caller's asyncio loop to live log lines and return backlog."""
        loop = asyncio.get_running_loop()
        q: asyncio.Queue[str] = asyncio.Queue(maxsize=500)
        sub = (loop, q)
        with self._lock:
            self._subscribers.add(sub)
            backlog = list(self._logs)
        return q, backlog

    def unsubscribe_logs(self, q: asyncio.Queue[str]) -> None:
        """Remove a WebSocket log subscriber queue."""
        with self._lock:
            self._subscribers = {s for s in self._subscribers if s[1] is not q}

    def get_logs(self, tail: int = 200) -> list[str]:
        """Return the last ``tail`` log lines."""
        with self._lock:
            return list(self._logs)[-tail:]

    def set_generation_metrics(self, generating: bool, tok_s: float | None = None) -> None:
        """Update live generation state and tok/s reported to telemetry."""
        with self._lock:
            self._status.generating = generating
            if tok_s is not None and tok_s > 0:
                self._status.last_tok_s = round(tok_s, 2)

    def _pump_output(self, proc: subprocess.Popen[str]) -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            self._append_log(line)
        rc = proc.wait()
        with self._lock:
            if self._proc is proc:
                if self._status.state != "stopped":
                    self._append_log(f"[mgmoe] llama-server exited with code {rc}")
                    self._status.state = "error" if rc != 0 else "stopped"
                    if rc != 0:
                        self._status.last_error = f"llama-server exited with code {rc}"
                self._status.pid = None
                self._status.generating = False

    def start(
        self,
        plan: LaunchPlan,
        probe: SystemProbe,
        port: int = DEFAULT_LLAMA_PORT,
        wait_ready: bool = True,
        timeout_s: float = 120.0,
    ) -> ServerStatus:
        """Stop any existing server and start ``llama-server`` with ``plan``."""
        self.stop()
        cmd = build_llama_command(plan, probe, port=port)
        env = llama_env(probe.llama.lib_dir)

        with self._lock:
            self._logs.clear()
            self._append_log("[mgmoe] launching: " + " ".join(cmd))
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                env=env,
                preexec_fn=_linux_pdeathsig if sys.platform.startswith("linux") else None,
            )
            self._proc = proc
            self._started_at = time.monotonic()
            self._last_majflt = 0
            self._last_majflt_ts = self._started_at
            self._status = ServerStatus(
                state="starting",
                model_key=plan.model_key,
                pid=proc.pid,
                port=port,
                base_url=f"http://127.0.0.1:{port}",
                ncmoe=plan.cpu_expert_layers if plan.is_moe else 0,
                ctx_len=plan.ctx_len,
            )
            threading.Thread(
                target=self._pump_output,
                args=(proc,),
                daemon=True,
            ).start()

        if wait_ready:
            self._wait_for_health(proc, port=port, timeout_s=timeout_s)
        return self.status()

    def _wait_for_health(
        self,
        proc: subprocess.Popen[str],
        port: int,
        timeout_s: float,
    ) -> None:
        deadline = time.monotonic() + timeout_s
        url = f"http://127.0.0.1:{port}/health"
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(
                    f"llama-server exited prematurely (code {proc.returncode}). Check logs."
                )
            try:
                resp = httpx.get(url, timeout=1.5)
                if resp.status_code == 200:
                    data = resp.json()
                    if data.get("status") == "ok":
                        with self._lock:
                            self._status.state = "ready"
                        self._append_log("[mgmoe] llama-server is ready")
                        return
            except Exception:  # noqa: BLE001
                pass
            time.sleep(0.5)
        raise TimeoutError(f"llama-server did not become healthy within {timeout_s}s")

    def stop(self) -> ServerStatus:
        """Terminate the running ``llama-server`` cleanly."""
        with self._lock:
            proc = self._proc
            if proc is None or proc.poll() is not None:
                self._proc = None
                self._status = ServerStatus(state="stopped")
                return self._status
            self._status.state = "stopped"
            self._append_log("[mgmoe] stopping llama-server...")

        proc.terminate()
        try:
            proc.wait(timeout=8.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=3.0)

        with self._lock:
            self._proc = None
            self._status = ServerStatus(state="stopped")
            return self._status

    def status(self) -> ServerStatus:
        """Return live status including major page-fault rate for thrash detection."""
        with self._lock:
            proc = self._proc
            if proc is not None and proc.poll() is None:
                now = time.monotonic()
                self._status.uptime_s = round(now - self._started_at, 1)
                majflt = read_proc_majflt(proc.pid)
                dt = max(0.2, now - self._last_majflt_ts)
                rate = max(0.0, (majflt - self._last_majflt) / dt)
                self._last_majflt = majflt
                self._last_majflt_ts = now
                self._status.majflt_total = majflt
                self._status.majflt_rate = round(rate, 2)
                self._status.thrashing = rate > 25.0
                if self._status.state == "starting":
                    try:
                        r = httpx.get(f"{self._status.base_url}/health", timeout=0.6)
                        if r.status_code == 200 and r.json().get("status") == "ok":
                            self._status.state = "ready"
                    except Exception:  # noqa: BLE001
                        pass
            return self._status.model_copy()


def _linux_pdeathsig() -> None:
    """Ask the Linux kernel to send SIGTERM to ``llama-server`` if parent dies."""
    try:
        ctypes.CDLL("libc.so.6").prctl(1, signal.SIGTERM)
    except Exception:  # noqa: BLE001
        pass


MANAGER = LlamaManager()
atexit.register(MANAGER.stop)
