# Architecture

`mgmoe` orchestrates **MedGemma 2 E4B** (dense 42-layer edge model) and **MedGemma 2 26B MoE** (30-layer Mixture-of-Experts, 8 of 128 routed experts active per token) on an 8 GB VRAM workstation without custom C++ compilation.

## System Overview

```mermaid
flowchart LR
  CLI["CLI / Desktop (.desktop)"] --> API["FastAPI + OpenAI Proxy (127.0.0.1:8742)"]
  GUI["Lamplit Terminal (Svelte 5 + GSAP)"] <-->|REST + WebSockets| API
  MCP["Antigravity MCP (stdio)"] --> PLAN["Planner & Probe"]
  API --> PLAN
  PLAN -->|Fast binary GGUF| GGUF["gguf_inspect.py"]
  PLAN -->|nvidia-smi / meminfo / lscpu| PROBE["probe.py"]
  API --> MGR["LlamaManager (127.0.0.1:8081)"]
  MGR -->|taskset P-cores| LLAMA["llama-server (CUDA / Vulkan / CPU)"]
```

## Key Engineering Decisions

### 1. Gemma 4 / MedGemma 2 KV-Cache Math (`planner.py`)
Both MedGemma 2 checkpoints inherit the Gemma 4 architecture:
- **5:1 Sliding-Window Interleaving:** Local sliding layers cap KV storage at `min(ctx_len, sw)` (`sw=512` for E4B, `sw=1024` for 26B). Only global attention layers grow linearly with `ctx_len`.
- **E4B KV Sharing:** `num_kv_shared_layers=18` leaves 24 unshared KV layers (20 sliding, 4 global). At 16K `Q8_0`, KV cache is **146.6 MiB**.
- **26B Unified `K=V`:** `attention_k_eq_v=true` halves global KV storage across the 5 global layers. At 16K `Q8_0`, KV cache is **191.25 MiB** (and only **786.25 MiB** at 128K).

### 2. Hybrid VRAM / RAM Budget Solver (`planner.py`)
For 26B MoE, ~89% of weights live in routed experts (`blk.N.ffn_*_exps`). Keeping embeddings, norms, routers, attention, shared experts, and KV cache on GPU, the planner computes:

```text
usable_vram = free_vram_mib - reserve_mib (400 MiB)
gpu_experts = floor((usable_vram - non_expert - kv - mmproj_vram - scratch) / mean_expert_layer_mib)
ncmoe       = total_layers - gpu_experts
```

If `vision=True` on 26B, `--no-mmproj-offload` keeps the ~1.1 GB vision encoder on CPU so you don't sacrifice 2–3 GPU expert layers.

### 3. Fast Binary GGUF Reader (`gguf_inspect.py`)
Gemma 4 / MedGemma 2 models have a **262,144-token** vocabulary. Standard `gguf.GGUFReader` decodes all 262k strings in Python (~10.6s per model). `_fast_read_gguf()` reads only the binary GGUF v2/v3 header, skips `tokenizer.ggml.*` arrays with `seek()`, and computes tensor byte sizes directly from `GGML_QUANT_SIZES` in **~110 ms** with zero `mmap` retention.

### 4. Thrash Guard & P-Core Pinning (`launcher.py`)
- **SSD Thrash Detection:** Reads field 12 (`majflt`) from `/proc/<pid>/stat` every second. Sustained `majflt_rate > 25/s` flags `thrashing=True` and switches the owl mascot to `panic`.
- **Hybrid CPU Pinning:** `probe_cpu()` parses `lscpu -e=CPU,MAXMHZ` to separate Intel P-cores from E-cores and wraps `llama-server` with `taskset -c <p_cores>`.
- **Single-Model Exclusivity:** `LlamaManager.start()` cleanly terminates any active `llama-server` before launching another so E4B and 26B never collide in 8 GB VRAM.

### 5. Thought-Block Hygiene (`proxy.py`, `server.py`)
`/v1/chat/completions` strips `<|channel>thought...<channel|>` blocks from prior assistant turns before forwarding multi-turn history, applies MedGemma 2 sampling defaults (`temperature=1.0, top_p=0.95, top_k=64`), and tracks `delta.reasoning_content` + `timings.predicted_per_second` for accurate `tok/s` telemetry.

### 6. Local-First Clinical Studio (`src/mgmoe/clinical/`)
- **Deterministic Calculators (`calculators.py`):** 8 clinical scores (`egfr_ckd_epi_2021`, `cockcroft_gault`, `anion_gap_corrected_na`, `cha2ds2_vasc`, `curb65`, `wells_pe`, `meld_na`, `map_bmi_bsa`) computed purely in Python with zero LLM math.
- **DICOM & Bounding Boxes (`dicom_io.py`):** Applies HU window/level presets (`auto`, `lung`, `bone`, `soft_tissue`, `brain`, `mediastinum`), strips `HIPAA_DICOM_PHI_TAGS` from returned metadata, and extracts `[ymin, xmin, ymax, xmax]` (0–1000) bounding boxes.
- **FHIR/HL7 & Safe Harbor PHI (`fhir_hl7.py`, `phi.py`):** Converts verbose FHIR R4 Bundles and HL7 v2 messages into compact Markdown tables with token-reduction metrics and regex-based HIPAA Safe Harbor PHI redaction.
- **E4B Audio & Watermarked Export (`audio_io.py`, `templates.py`):** Resamples WAV dictation to 16 kHz mono 16-bit PCM (`<= 30s`) using `numpy` (Python 3.14-compatible, no `audioop`) and exports `md`/`json`/`html` drafts with a mandatory clinical review watermark.
