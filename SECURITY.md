# Security & Clinical Safety Policy

## Local-First Privacy Architecture

- **Loopback only:** Both `mgmoe` (FastAPI) and `llama-server` bind strictly to `127.0.0.1` (`localhost`). No prompts, clinical notes, or images are transmitted over the network after model weights are downloaded.
- **Zero-`sudo` runtime:** `scripts/install_linux.sh` and `mgmoe setup-runtime` install everything under `~/.local/` without root privileges.
- **Multiturn thought hygiene:** Hidden `<|channel>thought...<channel|>` reasoning blocks are stripped from assistant history before forwarding follow-up turns.

## Clinical & Medical Disclaimer

MedGemma 2 is a research and developer foundation model, **not** a cleared or certified medical device. Do not use `mgmoe` for autonomous diagnosis, triage, or clinical decision-making without qualified clinician oversight and local institutional validation.

## Reporting a Vulnerability

Please open a private security advisory on GitHub (or contact the repository maintainers directly) with reproduction steps. Do not include real Protected Health Information (PHI) in issues or bug reports.
