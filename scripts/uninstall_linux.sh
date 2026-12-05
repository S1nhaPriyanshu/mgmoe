#!/usr/bin/env bash
# Cleanly remove mgmoe desktop integration, wrappers, and app/venv directories.
# Preserves downloaded models unless --purge-models is passed.
set -euo pipefail

PREFIX="${HOME}/.local"
DATA_ROOT="${XDG_DATA_HOME:-${HOME}/.local/share}/mgmoe"
PURGE_MODELS=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --purge-models) PURGE_MODELS=1; shift ;;
    --prefix) PREFIX="$2"; shift 2 ;;
    -h|--help)
      echo "Usage: uninstall_linux.sh [--purge-models] [--prefix DIR]"
      exit 0
      ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

rm -f "${PREFIX}/bin/mgmoe" "${PREFIX}/bin/mgmoe-gui"
rm -f "${PREFIX}/share/applications/mgmoe.desktop"
rm -f "${PREFIX}/share/icons/hicolor/256x256/apps/mgmoe.png"
rm -f "${PREFIX}/share/icons/hicolor/96x96/apps/mgmoe.png"
rm -rf "${DATA_ROOT}/app" "${DATA_ROOT}/venv"

if [[ ${PURGE_MODELS} -eq 1 ]]; then
  rm -rf "${DATA_ROOT}"
  echo "[mgmoe] removed application, runtime, and models from ${DATA_ROOT}"
else
  echo "[mgmoe] uninstalled wrappers and app files (kept any models in ${DATA_ROOT}/models)"
fi

if command -v update-desktop-database >/dev/null 2>&1; then
  update-desktop-database "${PREFIX}/share/applications" >/dev/null 2>&1 || true
fi
