# `mgmoe` — MedGemma 2 (E4B & 26B MoE) on 8 GB VRAM

[![CI](https://github.com/S1nhaPriyanshu/mgmoe/actions/workflows/ci.yml/badge.svg)](https://github.com/S1nhaPriyanshu/mgmoe/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-c5a059?style=flat-square&logo=python&logoColor=16130f)
![License: MIT](https://img.shields.io/badge/License-MIT-7d8f69?style=flat-square)

`mgmoe` is a local-first Linux launcher, deterministic VRAM/RAM budget planner, auto-tuner, stdio MCP server, and **"Lamplit Terminal"** desktop GUI + **Clinical Studio** (dark academia × retro playful) for running **Google MedGemma 2 E4B** and **MedGemma 2 26B MoE** on an 8 GB consumer GPU.

## Highlights

- **8 GB VRAM + 16 GB RAM Hybrid MoE Offloading:** Runs **MedGemma 2 E4B** (`UD-Q4_K_XL`, ~5.13 GB) wholly in VRAM at full GPU speed, and runs **MedGemma 2 26B MoE** (`UD-Q3_K_XL` / `UD-Q4_K_XL`) by pinning shared/attention/KV layers on GPU and offloading routed experts (`-ncmoe`) to system RAM.
- **Fast Binary GGUF Inspector:** Reads tensor sizes and Gemma 4 metadata in ~110 ms without decoding 262,144 tokenizer entries or leaking `mmap` handles.
- **Thrash Guard:** Monitors `/proc/<pid>/stat` major page faults (`majflt/s`) so you know immediately if offloaded experts spill to NVMe SSD.
- **100% Local Sandbox (`127.0.0.1`):** Both `mgmoe` and `llama-server` bind strictly to loopback. Nothing leaves your machine after weights are downloaded.
- **Zero-`sudo` Linux App:** Installs into `~/.local/bin/` and your desktop application menu, with auto-detection for CUDA 12.8, Vulkan, or CPU `llama.cpp` binaries.
- **Local-First Clinical Studio:** Built-in DICOM viewer (HU window/level presets, HIPAA PHI tag stripping, `[ymin, xmin, ymax, xmax]` bounding-box extraction), FHIR R4 / HL7 v2 parser with compact Markdown summaries & token-reduction metrics, deterministic HIPAA Safe Harbor PHI redaction, 8 deterministic clinical calculators (zero LLM math), 6 clinical prompt templates with E4B/26B routing hints & watermarked draft export (`md`/`json`/`html`), E4B 16 kHz mono WAV dictation prep, and synthetic de-identified `samples/` fixtures.
- **Antigravity IDE MCP Server:** Exposes 11 tools over stdio: `probe`, `plan`, `start`, `stop`, `status`, `logs`, `bench`, `clinical_calc`, `parse_clinical_record`, `redact_phi`, and `inspect_dicom`.

## Supported Models

| Key | Checkpoint (`unsloth/*`) | Size | Active Params | Best For | Verified 8 GB Laptop Speed |
| --- | --- | --- | --- | --- | --- |
| `e4b` | `medgemma-2-E4B-it-UD-Q4_K_XL.gguf` (+ `mmproj`) | ~5.13 GB | 4.5B | Daily driver: fast text, vision, 16 kHz audio | Fits 100% in 8 GB VRAM |
| `26b-q3` | `medgemma-2-26B-A4B-it-UD-Q3_K_XL.gguf` (+ `mmproj`) | ~12.9 GB | 3.8B | 16 GB RAM laptops needing 26B reasoning | **16.35 tok/s** decode (`-ncmoe 30` on RTX 4070 Laptop) |
| `26b` | `medgemma-2-26B-A4B-it-UD-Q4_K_XL.gguf` (+ `mmproj`) | ~17.0 GB | 3.8B | Heavy clinical reasoning (best with 24–32 GB RAM) | Hybrid GPU + RAM |

## Quick Install (Linux x86_64, No `sudo`)

### From Source
```bash
git clone https://github.com/S1nhaPriyanshu/mgmoe.git
cd mgmoe

# 1. Fetch fonts, Pixelarticons, and CC0 textures
python3 scripts/fetch_assets.py

# 2. Build the Svelte GUI
cd gui && npm install && npm run build && cd ..

# 3. Install into ~/.local/bin and your desktop app menu
./scripts/install_linux.sh --link --with-runtime
```

### From Portable Bundle (Other Laptops)
Build `dist/mgmoe-0.1.0-linux-x64.tar.gz` with `./scripts/build_linux_bundle.sh`, copy it to any x86_64 Linux laptop (Python 3.11+ with `venv` and `pip`), and run:
```bash
tar -xzf mgmoe-0.1.0-linux-x64.tar.gz
cd mgmoe-0.1.0-linux-x64
./install.sh --with-runtime
```

See [docs/INSTALL.md](docs/INSTALL.md) for CUDA/Vulkan/CPU details and troubleshooting.

## CLI Reference

| Command | Description |
| --- | --- |
| `mgmoe probe` | Inspect GPU VRAM, Host RAM, P-core IDs, `llama.cpp` flags, and local models |
| `mgmoe plan --model 26b-q3` | Compute deterministic `-ncmoe` split, KV cache, and RAM-thrash verdict |
| `mgmoe pull e4b` | Download GGUF + `mmproj` from Hugging Face (resumable) |
| `mgmoe gui` | Launch **Lamplit Terminal** (`pywebview` window or browser at `127.0.0.1:8742`) |
| `mgmoe up --model e4b` | Start `llama-server` headless on `127.0.0.1:8081` |
| `mgmoe bench --model 26b-q3` | Sweep `-ncmoe` and P-core thread counts via `llama-bench` |
| `mgmoe down` | Stop `llama-server` cleanly |
| `mgmoe setup-runtime` | Download prebuilt `llama.cpp` (`auto`, `cuda-12.8`, `vulkan`, or `cpu`) |
| `mgmoe mcp` | Run the stdio MCP server for Antigravity IDE |

## Antigravity MCP Configuration

Add to `~/.gemini/config/mcp_config.json` (or `.agents/mcp_config.json`):

```json
{
  "mcpServers": {
    "mgmoe": {
      "command": "/path/to/.local/bin/mgmoe",
      "args": ["mcp"]
    }
  }
}
```

## Repository Layout

```text
├── .github/workflows/ci.yml   # Python pytest + Svelte GUI build CI
├── docs/
│   ├── ARCHITECTURE.md        # System diagram, KV math, fast GGUF reader, thrash guard
│   ├── TECHNICAL_AUDIT.md     # Measured GGUF geometry, 82.9x parser benchmark & plan proof
│   ├── INSTALL.md             # Zero-sudo Linux & portable bundle setup
│   └── USAGE.md               # Non-technical GUI guide, CLI, OpenAI API & MCP usage
├── gui/
│   ├── assets/                # manifest.toml, ATTRIBUTIONS.md, custom pixel owl mascot
│   └── src/                   # Svelte 5 + GSAP "Lamplit Terminal" frontend
├── packaging/linux/           # Freedesktop .desktop template
├── samples/                   # Synthetic de-identified DICOM, FHIR R4, HL7 v2 & 16 kHz WAV fixtures
├── scripts/                   # Asset fetcher, mascot processor, sample generator, Linux installer & bundler
├── src/mgmoe/                 # Core Python package (CLI, FastAPI, planner, launcher, MCP, clinical/)
└── tests/                     # Pytest suite (planner, GGUF reader, proxy, API, clinical, packaging)
```

## Documentation & Policies

- [Technical Audit & Measured Proof](docs/TECHNICAL_AUDIT.md)
- [Architecture Deep Dive](docs/ARCHITECTURE.md)
- [Installation Guide](docs/INSTALL.md)
- [Usage Guide](docs/USAGE.md)
- [Contributing](CONTRIBUTING.md)
- [Security & Clinical Safety Policy](SECURITY.md)
- [Third-Party Asset Attributions](gui/assets/ATTRIBUTIONS.md)

## Verification

```bash
pip install -e ".[dev]"
pytest -v
```

Unit and integration tests (`tests/`) pass locally (`29 passed`).

> **Clinical Disclaimer:** MedGemma 2 is a developer foundation model, not a certified medical device. Always validate outputs with qualified clinical oversight.
