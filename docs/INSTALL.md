# Installation Guide (Linux x86_64)

`mgmoe` installs without `sudo` under `~/.local/` and stores models/runtimes in `~/.local/share/mgmoe` (or your repo directory when installed with `--link`).

## Prerequisites
- **OS:** Ubuntu / Kubuntu / Debian / Fedora / Arch (x86_64)
- **Python:** 3.11+ with `venv` and `pip`
- **Node.js:** 20+ (only needed when building from source; portable `.tar.gz` bundles already include `gui/dist/`)
- **GPU (optional but recommended):** NVIDIA GPU with driver `>= 570` (for CUDA 12.8) or Vulkan-capable GPU

## Option 1: Install from Source (Development / Local Repo)

```bash
git clone https://github.com/S1nhaPriyanshu/mgmoe.git
cd mgmoe

# Fetch fonts, Pixelarticons, and CC0 textures
python3 scripts/fetch_assets.py

# Build the Svelte frontend
cd gui && npm install && npm run build && cd ..

# Install CLI + desktop menu entry + auto-download llama.cpp
./scripts/install_linux.sh --link --with-runtime
```

## Option 2: Install on Another Laptop (Portable Bundle)

1. Build the portable archive on a machine with Node.js:
   ```bash
   ./scripts/build_linux_bundle.sh
   # Creates dist/mgmoe-0.1.0-linux-x64.tar.gz (~8.4 MB)
   ```
2. Copy `dist/mgmoe-0.1.0-linux-x64.tar.gz` to the target laptop and run:
   ```bash
   tar -xzf mgmoe-0.1.0-linux-x64.tar.gz
   cd mgmoe-0.1.0-linux-x64
   ./install.sh --with-runtime
   ```

`--with-runtime` runs `mgmoe setup-runtime --backend auto`, which picks:
- `cuda-12.8` if `nvidia-smi -L` reports an NVIDIA GPU
- `vulkan` if `libvulkan.so.1` is present
- `cpu` otherwise

## Desktop Window (`pywebview` vs Browser)
- If your system has `WebKit2` GI typelibs (`gir1.2-webkit2-4.1`) or `PyQt6-WebEngine`, `mgmoe gui` opens a native desktop window.
- Otherwise, `mgmoe gui` automatically opens `http://127.0.0.1:8742` in your default browser (and uses zero extra WebView RAM).

## Uninstall

```bash
./scripts/uninstall_linux.sh                 # keeps downloaded models
./scripts/uninstall_linux.sh --purge-models  # removes everything
```
