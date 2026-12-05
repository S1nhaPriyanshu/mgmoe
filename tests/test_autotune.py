"""Unit tests for llama-bench JSON parsing, profile persistence, and proc majflt."""

from __future__ import annotations

import json
import os
from pathlib import Path

from mgmoe import autotune
from mgmoe.launcher import read_proc_majflt


def test_parse_llama_bench_json_extracts_pp_and_tg() -> None:
    sample = json.dumps(
        [
            {"n_prompt": 512, "n_gen": 0, "avg_ts": 312.456},
            {"n_prompt": 0, "n_gen": 128, "avg_ts": 26.789},
        ]
    )
    pp, tg = autotune._parse_llama_bench_json(sample)
    assert pp == 312.46
    assert tg == 26.79


def test_save_and_load_profile_roundtrip(tmp_path: Path, monkeypatch) -> None:
    prof_file = tmp_path / "profiles.json"
    monkeypatch.setattr(autotune, "PROFILES_PATH", prof_file)
    trial = autotune.BenchTrial(
        model_key="26b",
        ncmoe=21,
        threads=8,
        pp_tok_s=310.0,
        tg_tok_s=26.5,
        majflt=0,
        thrashing=False,
    )
    autotune.save_profile("26b", trial)
    loaded = autotune.load_profiles()
    assert loaded["26b"]["ncmoe"] == 21
    assert loaded["26b"]["threads"] == 8
    assert loaded["26b"]["tg_tok_s"] == 26.5


def test_read_proc_majflt_on_self() -> None:
    val = read_proc_majflt(os.getpid())
    assert isinstance(val, int)
    assert val >= 0
