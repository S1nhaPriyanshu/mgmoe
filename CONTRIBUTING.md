# Contributing to `mgmoe`

Contributions are welcome!

## Development Setup

```bash
git clone https://github.com/S1nhaPriyanshu/mgmoe.git
cd mgmoe

# 1. Create Python venv (3.11+) and install editable package + test deps
python3 -m venv --system-site-packages .venv
.venv/bin/pip install -e .

# 2. Fetch third-party fonts, Pixelarticons, and CC0 textures
python3 scripts/fetch_assets.py

# 3. Install frontend deps and build the Svelte GUI
cd gui && npm install && npm run build && cd ..
```

## Running Tests

```bash
.venv/bin/pytest -v
```

## Code Style

- **Python:** PEP 8, type annotations, and concise docstrings on all public modules, classes, and functions. Keep `llama-server` and FastAPI bound to `127.0.0.1`.
- **Frontend:** Svelte 5 runes (`$state`, `$derived`, `$effect`), modular components under `gui/src/components/`, and respect `@media (prefers-reduced-motion: reduce)`.
