# Technical Audit & Measured Proof: MedGemma 2 on 8 GB VRAM

This document records the architectural rationale, **locally measured GGUF header geometry**, **parser benchmarks**, and **8 GB VRAM + 16 GB RAM planning proof** behind `mgmoe`. Every local measurement below was captured directly from `mgmoe` running against downloaded Unsloth MedGemma 2 GGUF checkpoints on an 8 GB laptop GPU; third-party/vendor figures are explicitly separated as external references.

---

## 1. Local Testbed & Measured GGUF Header Geometry

### Verified Workstation (`mgmoe probe`)
- **GPU:** NVIDIA GeForce RTX 4070 Laptop GPU (`8,188 MiB` total VRAM; `7,556 MiB` free / `7,156 MiB` usable after `400 MiB` reserve)
- **Host RAM:** `15,676 MiB` total (`~6.2–6.4 GiB` available during desktop session)
- **CPU:** 13th Gen Intel Core i7-13700HX (`16` P-core threads `[0..15]`, `8` E-core threads)
- **Inference Runtime:** `llama.cpp` `llama-b12977` (`431` CLI flags detected)

### Actual GGUF Measurements (`mgmoe.gguf_inspect.inspect_gguf`)

Inspecting the actual Unsloth GGUF headers on disk highlights why `mgmoe` parses real tensor metadata instead of relying solely on pre-download estimates (`MODEL_CATALOG` in `src/mgmoe/config.py`):

| Model Key | Local GGUF File | Disk Size | Parse Time | Layers (`total` / `sliding` / `global`) | `head_dim` (`sliding` / `global`) | `k_eq_v` | Non-Expert (MiB) | Mean Expert / Layer (MiB) | Total Experts (MiB) |
| :--- | :--- | ---: | ---: | --- | --- | --- | ---: | ---: | ---: |
| `e4b` | `medgemma-2-E4B-it-UD-Q4_K_XL.gguf` | `4,889 MiB` | `121.9 ms` | `42` / `20` (`sw=512`) / `4` | `512` / `512` | `False` | `4,873.7` | `—` (dense) | `—` |
| `26b-q3` | `medgemma-2-26B-A4B-it-UD-Q3_K_XL.gguf` | `12,309 MiB` | `127.7 ms` | `30` / `25` (`sw=1024`) / `5` | `512` / `512` | `True` | `2,001.5` | `343.08` | `10,292.51` |
| `26b` | `medgemma-2-26B-A4B-it-UD-Q4_K_XL.gguf` | `16,223 MiB` | `128.8 ms` | `30` / `25` (`sw=1024`) / `5` | `512` / `512` | `True` | `2,459.2` | `458.29` | `13,748.63` |

> **Why GGUF inspection matters:** Pre-download `config.py` fallback geometry assumes `head_dim=256` on sliding layers (producing `146.63 MiB` for E4B and `191.25 MiB` for 26B at 16K `q8_0`, verified in `tests/test_planner.py`). Reading the real GGUF files shows `head_dim=512` across sliding layers (`kv_16k_q8 = 157.25 MiB` for E4B and `297.50 MiB` for 26B) and reveals that `26b` `UD-Q4_K_XL` holds `2,459.2 MiB` in non-expert tensors rather than the `1,777 MiB` analytical estimate.

---

## 2. Fast Binary GGUF Parser Proof (`82.9x` Measured Speedup)

MedGemma 2 / Gemma 4 GGUFs embed a **262,144-token** vocabulary inside `tokenizer.ggml.*` metadata arrays. `mgmoe`'s custom binary reader (`_fast_read_gguf` in `src/mgmoe/gguf_inspect.py`) skips string array decoding via `seek()` and computes tensor byte sizes directly from `GGML_QUANT_SIZES`, avoiding `mmap` handle retention.

Measured directly on `medgemma-2-26B-A4B-it-UD-Q3_K_XL.gguf` (`658` tensors):

| Reader Implementation | Measured Time | Tensors Parsed | Relative Speed |
| :--- | ---: | ---: | ---: |
| `mgmoe.gguf_inspect._fast_read_gguf` | **`116.4 ms`** | `658` | **`82.9x` faster** |
| `gguf.GGUFReader` (upstream Python reader) | `9,649.1 ms` | `658` | `1.0x` baseline |

Reproduce locally (when `26b-q3` is downloaded):
```bash
python3 -c '
import time
from pathlib import Path
from gguf import GGUFReader
from mgmoe.gguf_inspect import _fast_read_gguf

p = next(Path("models/26b-q3").glob("*.gguf"))
t0 = time.perf_counter(); _fast_read_gguf(p); fast = (time.perf_counter() - t0) * 1000
t1 = time.perf_counter(); GGUFReader(str(p), "r"); slow = (time.perf_counter() - t1) * 1000
print(f"fast={fast:.1f}ms slow={slow:.1f}ms speedup={slow/fast:.1f}x")
'
```

---

## 3. Exact KV-Cache & Hybrid VRAM/RAM Split Proof

### Measured KV-Cache Scaling (`compute_kv_cache_mib`, `q8_0` = `34/32` B/elem)

| Model Key | `16,384` tokens (`q8_0`) | `32,768` tokens (`q8_0`) | `131,072` tokens (`q8_0`) | Architectural Mechanism |
| :--- | ---: | ---: | ---: | :--- |
| `e4b` (real GGUF, `head_dim=512`) | `157.25 MiB` | `293.25 MiB` | `1,109.25 MiB` | 20 sliding (`sw=512`) + 4 global layers (`num_kv_shared_layers=18`) |
| `e4b` (analytical `head_dim=256`, unit-tested) | `146.63 MiB` | `282.63 MiB` | `1,098.63 MiB` | Tested in `tests/test_planner.py::test_e4b_kv_cache_matches_gemma4_spec` |
| `26b` / `26b-q3` (real GGUF, `head_dim=512`) | `297.50 MiB` | `382.50 MiB` | `892.50 MiB` | 25 sliding (`sw=1024`) + 5 global layers (`attention_k_eq_v=true`) |
| `26b` (analytical `head_dim=256`, unit-tested) | `191.25 MiB` | `276.25 MiB` | `786.25 MiB` | Tested in `tests/test_planner.py::test_26b_kv_cache_unified_kv_matches_spec` |

### Measured `mgmoe plan` Outputs on 8 GB VRAM (`7,156 MiB` Usable)

Captured directly from `mgmoe plan --model <key>` (`ctx_len=16384`, `kv_type=q8_0`, `vision=False`):

| Model Key | Split (`-ncmoe`) | VRAM Used / Usable | Host RAM Needed (Experts) | Planner Verdict |
| :--- | --- | --- | ---: | --- |
| `e4b` | Dense (all 42 layers on GPU) | `5,431 / 7,156 MiB` (`fits=True`) | `0 MiB` | `ok` (wholly in VRAM) |
| `26b-q3` | `11 GPU / 19 CPU` (`-ncmoe 19`) | `6,826 / 7,156 MiB` (`fits=True`) | `6,515 MiB` | `ok` with >=7 GiB free RAM; flags `thrash_risk` when desktop session leaves `6,359 MiB` free |
| `26b` | `7 GPU / 23 CPU` (`-ncmoe 23`) | `6,683 / 7,156 MiB` (`fits=True`) | `10,572 MiB` | `thrash_risk` on 16 GB host (`6,451 MiB` free); recommends `26b-q3` |

When `vision=True` on `26b` / `26b-q3`, `mgmoe` passes `--no-mmproj-offload` so the `~1.1 GiB` vision encoder remains in system RAM rather than displacing 2–3 GPU expert layers (`tests/test_planner.py::test_26b_vision_offloads_mmproj_to_cpu`).

---

## 4. Inference Runtime Decisions & Guardrails

1. **Why `llama.cpp` (`-ncmoe`) over NVMe streaming or wrapper servers:**
   - Pinning shared weights, attention, routers, and KV cache in 8 GB VRAM while offloading routed experts (`-ncmoe`) keeps active RAM reads low because MedGemma 2 26B activates 8 of 128 routed experts per token.
   - `mgmoe` verifies required runtime flags on startup (`--n-cpu-moe` / `-ncmoe`, `--no-op-offload`, `--fit`, `--jinja`, `-fa`, `-ctk`, `-ctv`, `--no-mmproj-offload`) in `src/mgmoe/probe.py`.
2. **Thrash Guard (`src/mgmoe/launcher.py` & `src/mgmoe/autotune.py`):**
   - Polls field 12 (`majflt`) of `/proc/<pid>/stat` to detect SSD page-fault thrashing (`majflt/s`) in real time rather than letting offloaded experts silently spill to swap/NVMe.
3. **P-Core Pinning (`src/mgmoe/probe.py`):**
   - Parses `lscpu -e=CPU,MAXMHZ` to separate high-frequency performance cores (`[0..15]` on i7-13700HX) from efficiency cores and pins `llama-server` via `taskset -c`.
4. **Loopback Sandbox & Thought-Block Stripping (`src/mgmoe/proxy.py` & `src/mgmoe/server.py`):**
   - Both `llama-server` (`127.0.0.1:8081`) and `mgmoe` (`127.0.0.1:8742`) bind strictly to loopback.
   - Prior `<|channel>thought...<channel|>` reasoning blocks are stripped from multi-turn assistant history before forwarding to `llama-server` (`tests/test_app.py::test_strip_thought_blocks_preserves_visible_answer`).
5. **Antigravity IDE MCP Integration (`src/mgmoe/mcp_server.py`):**
   - Configure `~/.gemini/config/mcp_config.json` (or `.agents/mcp_config.json`) using stdio:
     ```json
     {
       "mcpServers": {
         "mgmoe": {
           "command": "mgmoe",
           "args": ["mcp"]
         }
       }
     }
     ```

---

## 5. Verification Commands

Run the deterministic unit & integration suite (`22 passed` verified):
```bash
pip install -e ".[dev]"
pytest -v
```

Verify live hardware probe and deterministic split planning on your workstation:
```bash
mgmoe probe
mgmoe plan --model e4b
mgmoe plan --model 26b-q3
mgmoe plan --model 26b
```

---

## 6. External References

- Google Research — [Introducing MedGemma 2](https://research.google/blog/introducing-medgemma-2-our-most-capable-open-model-for-health-ai-developers/) & [MedGemma Model Card](https://developers.google.com/health-ai-developer-foundations/medgemma/model-card)
- Hugging Face Checkpoints — [`unsloth/medgemma-2-E4B-it-GGUF`](https://huggingface.co/unsloth/medgemma-2-E4B-it-GGUF), [`unsloth/medgemma-2-26B-A4B-it-GGUF`](https://huggingface.co/unsloth/medgemma-2-26B-A4B-it-GGUF), [`litert-community/medgemma-2-e4b-it-litert-lm`](https://huggingface.co/litert-community/medgemma-2-e4b-it-litert-lm)
- `llama.cpp` Operational Issues Tracked — [Audio RMSNorm (`#21334`)](https://github.com/ggml-org/llama.cpp/discussions/21334), [mmproj Sleep Margin (`#26401`)](https://github.com/ggml-org/llama.cpp/issues/26401), [MoE Op-Offload NaNs (`#32778`)](https://github.com/ggml-org/llama.cpp/issues/32778), [Slot Restore (`#26676`)](https://github.com/ggml-org/llama.cpp/issues/26676)
- Third-Party Community 8 GB MoE Reference — [Gemma 4 26B-A4B on RTX 3050 8 GB (Dev.to GDE)](https://dev.to/gde/can-a-26b-moe-run-on-an-8-gb-gpu-gemma-4-26b-a4b-on-an-rtx-3050-2efn) *(external benchmark, separate from `mgmoe` local measurements above)*
