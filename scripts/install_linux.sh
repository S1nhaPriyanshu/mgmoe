#!/usr/bin/env bash
# Zero-sudo Linux installer for mgmoe — Lamplit Terminal.
# Supports both:
#   --link          Reuse this repository checkout & .venv (ideal on your dev laptop)
#   (default)       Standalone install into ~/.local/share/mgmoe (for any Linux laptop)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -f "${SCRIPT_DIR}/pyproject.toml" ]]; then
  SRC_ROOT="${SCRIPT_DIR}"
else
  SRC_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
fi

PREFIX="${HOME}/.local"
DATA_ROOT="${XDG_DATA_HOME:-${HOME}/.local/share}/mgmoe"
STATE_ROOT="${XDG_STATE_HOME:-${HOME}/.local/state}/mgmoe"
LINK_MODE=0
WITH_RUNTIME=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --link) LINK_MODE=1; shift ;;
    --with-runtime) WITH_RUNTIME=1; shift ;;
    --prefix) PREFIX="$2"; shift 2 ;;
    -h|--help)
      cat <<'EOF'
Usage: install_linux.sh [--link] [--with-runtime] [--prefix DIR]

Options:
  --link           Link to this repo checkout and .venv (reuses existing models/ & runtime/)
  --with-runtime   Auto-download prebuilt llama.cpp (CUDA/Vulkan/CPU) with no sudo
  --prefix DIR     Install bin/ and share/ entries under DIR (default: ~/.local)
EOF
      exit 0
      ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

BIN_DIR="${PREFIX}/bin"
APPS_DIR="${PREFIX}/share/applications"
ICON_256="${PREFIX}/share/icons/hicolor/256x256/apps"
ICON_96="${PREFIX}/share/icons/hicolor/96x96/apps"

mkdir -p "${BIN_DIR}" "${APPS_DIR}" "${ICON_256}" "${ICON_96}" "${STATE_ROOT}"

if [[ ${LINK_MODE} -eq 1 ]]; then
  APP_DIR="${SRC_ROOT}"
  MGMOE_HOME_VAL="${SRC_ROOT}"
  VENV_DIR="${SRC_ROOT}/.venv"
  if [[ ! -x "${VENV_DIR}/bin/mgmoe" ]]; then
    python3 -m venv --system-site-packages "${VENV_DIR}"
    "${VENV_DIR}/bin/pip" install --upgrade pip >/dev/null
    "${VENV_DIR}/bin/pip" install -e "${APP_DIR}"
  fi
else
  APP_DIR="${DATA_ROOT}/app"
  MGMOE_HOME_VAL="${DATA_ROOT}"
  VENV_DIR="${DATA_ROOT}/venv"

  echo "[mgmoe] installing application files -> ${APP_DIR}"
  rm -rf "${APP_DIR}"
  mkdir -p "${APP_DIR}/gui"
  cp "${SRC_ROOT}/pyproject.toml" "${APP_DIR}/"
  cp -r "${SRC_ROOT}/src" "${APP_DIR}/"
  if [[ -d "${SRC_ROOT}/gui/dist" ]]; then
    cp -r "${SRC_ROOT}/gui/dist" "${APP_DIR}/gui/"
  else
    echo "ERROR: gui/dist is missing. Run 'npm run build' in gui/ first." >&2
    exit 1
  fi

  # Copy only runtime-referenced assets (skip inbox/, licenses/, and normal/roughness maps).
  mkdir -p "${APP_DIR}/gui/assets/fonts" "${APP_DIR}/gui/assets/icons" "${APP_DIR}/gui/assets/mascot" "${APP_DIR}/gui/assets/textures"
  cp "${SRC_ROOT}/gui/assets/fonts/"*.ttf "${APP_DIR}/gui/assets/fonts/"
  cp -r "${SRC_ROOT}/gui/assets/icons/pixelarticons" "${APP_DIR}/gui/assets/icons/"
  cp "${SRC_ROOT}/gui/assets/mascot/owl_"* "${APP_DIR}/gui/assets/mascot/"
  for tex in paper006 leather037 wood051; do
    if [[ -d "${SRC_ROOT}/gui/assets/textures/${tex}" ]]; then
      mkdir -p "${APP_DIR}/gui/assets/textures/${tex}"
      cp "${SRC_ROOT}/gui/assets/textures/${tex}/"*_Color.jpg "${APP_DIR}/gui/assets/textures/${tex}/"
    fi
  done

  echo "[mgmoe] creating Python virtual environment -> ${VENV_DIR}"
  python3 -m venv --system-site-packages "${VENV_DIR}"
  "${VENV_DIR}/bin/pip" install --upgrade pip >/dev/null
  "${VENV_DIR}/bin/pip" install "${APP_DIR}"
fi

# CLI wrapper
cat > "${BIN_DIR}/mgmoe" <<EOF
#!/usr/bin/env bash
export MGMOE_APP_DIR="${APP_DIR}"
export MGMOE_HOME="${MGMOE_HOME_VAL}"
exec "${VENV_DIR}/bin/mgmoe" "\$@"
EOF
chmod +x "${BIN_DIR}/mgmoe"

# GUI launcher wrapper (used by the .desktop menu entry)
cat > "${BIN_DIR}/mgmoe-gui" <<EOF
#!/usr/bin/env bash
export MGMOE_APP_DIR="${APP_DIR}"
export MGMOE_HOME="${MGMOE_HOME_VAL}"
export MGMOE_EXIT_ON_CLOSE=1
mkdir -p "${STATE_ROOT}"
exec "${VENV_DIR}/bin/mgmoe" gui "\$@" >>"${STATE_ROOT}/gui.log" 2>&1
EOF
chmod +x "${BIN_DIR}/mgmoe-gui"

# Icons
cp "${SRC_ROOT}/gui/assets/mascot/owl_idle@4x.png" "${ICON_256}/mgmoe.png"
cp "${SRC_ROOT}/gui/assets/mascot/owl_idle.png" "${ICON_96}/mgmoe.png"

# Desktop entry
DESKTOP_PATH="${APPS_DIR}/mgmoe.desktop"
sed "s|@EXEC_GUI@|${BIN_DIR}/mgmoe-gui|g" \
  "${SRC_ROOT}/packaging/linux/mgmoe.desktop.in" > "${DESKTOP_PATH}"
chmod 644 "${DESKTOP_PATH}"

if command -v desktop-file-validate >/dev/null 2>&1; then
  desktop-file-validate "${DESKTOP_PATH}"
fi
if command -v update-desktop-database >/dev/null 2>&1; then
  update-desktop-database "${APPS_DIR}" >/dev/null 2>&1 || true
fi

if [[ ${WITH_RUNTIME} -eq 1 ]]; then
  echo "[mgmoe] downloading prebuilt llama.cpp runtime..."
  "${BIN_DIR}/mgmoe" setup-runtime
fi

echo ""
echo "[mgmoe] Installed successfully!"
echo "  CLI command : ${BIN_DIR}/mgmoe"
echo "  App menu    : mgmoe — Lamplit Terminal (${DESKTOP_PATH})"
echo "  Data dir    : ${MGMOE_HOME_VAL}"
if [[ ":${PATH}:" != *":${BIN_DIR}:"* ]]; then
  echo "  Note        : add '${BIN_DIR}' to your PATH if 'mgmoe' is not found in a new shell."
fi
