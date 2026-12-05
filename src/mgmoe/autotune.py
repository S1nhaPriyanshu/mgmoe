"""``llama-bench`` parameter sweep, major-page-fault detection, and profile cache."""

from __future__ import annotations

import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from mgmoe.config import BENCH_DIR, PROFILES_PATH
from mgmoe.launcher import read_proc_majflt
from mgmoe.planner import LaunchPlan
from mgmoe.probe import SystemProbe, find_local_model_files, llama_env


class BenchTrial(BaseModel):
    """Result of one ``llama-bench`` configuration run."""

    model_key: str
    ncmoe: int
    threads: int
    pp_tok_s: float
    tg_tok_s: float
    majflt: int
    thrashing: bool
    raw_output: str = ""


class BenchSuiteResult(BaseModel):
    """Aggregated sweep results and winning profile."""

    model_key: str
    created_at: str
    best: BenchTrial | None
    trials: list[BenchTrial]
    saved_profile_path: str


def load_profiles() -> dict[str, Any]:
    """Load saved auto-tune profiles from ``profiles.json``."""
    if not PROFILES_PATH.exists():
        return {}
    return json.loads(PROFILES_PATH.read_text(encoding="utf-8"))


def save_profile(model_key: str, trial: BenchTrial) -> None:
    """Persist the winning ``ncmoe`` and ``threads`` profile for ``model_key``."""
    profiles = load_profiles()
    profiles[model_key] = {
        "ncmoe": trial.ncmoe,
        "threads": trial.threads,
        "pp_tok_s": trial.pp_tok_s,
        "tg_tok_s": trial.tg_tok_s,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    PROFILES_PATH.write_text(json.dumps(profiles, indent=2) + "\n", encoding="utf-8")


def _parse_llama_bench_json(stdout: str) -> tuple[float, float]:
    """Extract (pp_tok_s, tg_tok_s) from ``llama-bench -o json`` output."""
    pp_speed = 0.0
    tg_speed = 0.0
    try:
        rows = json.loads(stdout)
        for row in rows:
            avg = float(row.get("avg_ts", 0.0))
            n_prompt = int(row.get("n_prompt", 0))
            n_gen = int(row.get("n_gen", 0))
            if n_prompt > 0 and n_gen == 0:
                pp_speed = avg
            elif n_gen > 0 and n_prompt == 0:
                tg_speed = avg
    except Exception:  # noqa: BLE001
        pass
    return round(pp_speed, 2), round(tg_speed, 2)


def run_bench_sweep(
    plan: LaunchPlan,
    probe: SystemProbe,
    ncmoe_values: list[int] | None = None,
    thread_values: list[int] | None = None,
) -> BenchSuiteResult:
    """Run ``llama-bench`` across candidate splits and thread counts."""
    if not probe.llama.bench_path:
        raise RuntimeError("llama-bench binary not found under runtime/llama.cpp")

    files = find_local_model_files(plan.model_key)
    if not files.downloaded or not files.gguf_path:
        raise FileNotFoundError(f"Model '{plan.model_key}' is not downloaded.")

    if ncmoe_values is None:
        if plan.is_moe:
            lo = max(0, plan.cpu_expert_layers - 2)
            hi = min(plan.total_layers, plan.cpu_expert_layers + 2)
            ncmoe_values = list(range(lo, hi + 1))
        else:
            ncmoe_values = [0]

    if thread_values is None:
        max_p = len(probe.cpu.p_core_cpus) or 8
        thread_values = sorted({t for t in (6, 8, min(12, max_p)) if t <= max_p}) or [plan.threads]

    flags = set(probe.llama.supported_flags)
    env = llama_env(probe.llama.lib_dir)
    trials: list[BenchTrial] = []

    for ncmoe in ncmoe_values:
        for threads in thread_values:
            cmd: list[str] = []
            if probe.cpu.p_core_cpus:
                cmd.extend(["taskset", "-c", ",".join(str(c) for c in probe.cpu.p_core_cpus)])
            cmd.extend(
                [
                    probe.llama.bench_path,
                    "-m",
                    files.gguf_path,
                    "-ngl",
                    "99",
                    "-t",
                    str(threads),
                    "-p",
                    "512",
                    "-n",
                    "128",
                    "-r",
                    "2",
                    "-o",
                    "json",
                ]
            )
            if "-fa" in flags:
                cmd.extend(["-fa", "1"])
            if plan.is_moe:
                cmd.extend(["-ncmoe", str(ncmoe)])

            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=env,
            )
            peak_faults = 0
            start_ts = time.monotonic()
            while proc.poll() is None:
                peak_faults = max(peak_faults, read_proc_majflt(proc.pid))
                time.sleep(0.2)
            stdout, stderr = proc.communicate()
            elapsed = max(0.5, time.monotonic() - start_ts)
            pp_s, tg_s = _parse_llama_bench_json(stdout)
            thrashing = (peak_faults / elapsed) > 25.0 or (tg_s > 0 and tg_s < 8.0 and plan.is_moe)

            trials.append(
                BenchTrial(
                    model_key=plan.model_key,
                    ncmoe=ncmoe,
                    threads=threads,
                    pp_tok_s=pp_s,
                    tg_tok_s=tg_s,
                    majflt=peak_faults,
                    thrashing=thrashing,
                    raw_output=stderr.strip()[:400],
                )
            )

    healthy = [t for t in trials if not t.thrashing and t.tg_tok_s > 0]
    candidates = healthy or [t for t in trials if t.tg_tok_s > 0]
    best = max(candidates, key=lambda t: t.tg_tok_s) if candidates else None
    if best:
        save_profile(plan.model_key, best)

    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_file = BENCH_DIR / f"bench_{plan.model_key}_{stamp}.json"
    result = BenchSuiteResult(
        model_key=plan.model_key,
        created_at=stamp,
        best=best,
        trials=trials,
        saved_profile_path=str(PROFILES_PATH),
    )
    out_file.write_text(result.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return result


def list_bench_history() -> list[dict[str, Any]]:
    """Return saved benchmark runs sorted newest-first."""
    if not BENCH_DIR.exists():
        return []
    items: list[dict[str, Any]] = []
    for path in sorted(BENCH_DIR.glob("bench_*.json"), reverse=True)[:10]:
        try:
            items.append(json.loads(path.read_text(encoding="utf-8")))
        except Exception:  # noqa: BLE001
            continue
    return items
