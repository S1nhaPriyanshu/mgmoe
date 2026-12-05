#!/usr/bin/env bash
# Build a portable Linux x86_64 tarball (dist/mgmoe-<ver>-linux-x64.tar.gz)
# that can be copied to any Ubuntu/Debian/Fedora/Arch laptop and installed with ./install.sh.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VERSION="0.1.0"
PKG_NAME="mgmoe-${VERSION}-linux-x64"
STAGE="${ROOT}/dist/${PKG_NAME}"
OUT_TAR="${ROOT}/dist/${PKG_NAME}.tar.gz"

echo "[bundle] building Svelte frontend..."
(cd "${ROOT}/gui" && npm run build)

rm -rf "${STAGE}"
mkdir -p "${STAGE}/gui/assets/fonts" "${STAGE}/gui/assets/icons" "${STAGE}/gui/assets/mascot" "${STAGE}/gui/assets/textures" "${STAGE}/packaging/linux"

cp "${ROOT}/pyproject.toml" "${ROOT}/README.md" "${STAGE}/"
cp -r "${ROOT}/src" "${STAGE}/"
cp -r "${ROOT}/gui/dist" "${STAGE}/gui/"
cp "${ROOT}/packaging/linux/mgmoe.desktop.in" "${STAGE}/packaging/linux/"

# Copy runtime-needed GUI assets without heavy normal/roughness maps or raw inbox images.
cp "${ROOT}/gui/assets/fonts/"*.ttf "${STAGE}/gui/assets/fonts/"
cp "${ROOT}/gui/assets/ATTRIBUTIONS.md" "${STAGE}/gui/assets/"
cp -r "${ROOT}/gui/assets/icons/pixelarticons" "${STAGE}/gui/assets/icons/"
cp "${ROOT}/gui/assets/mascot/owl_"* "${STAGE}/gui/assets/mascot/"
for tex in paper006 leather037 wood051; do
  mkdir -p "${STAGE}/gui/assets/textures/${tex}"
  cp "${ROOT}/gui/assets/textures/${tex}/"*_Color.jpg "${STAGE}/gui/assets/textures/${tex}/"
done

cp "${ROOT}/scripts/install_linux.sh" "${STAGE}/install.sh"
cp "${ROOT}/scripts/uninstall_linux.sh" "${STAGE}/uninstall.sh"
chmod +x "${STAGE}/install.sh" "${STAGE}/uninstall.sh"

mkdir -p "${ROOT}/dist"
tar -C "${ROOT}/dist" -czf "${OUT_TAR}" "${PKG_NAME}"
rm -rf "${STAGE}"

ls -lh "${OUT_TAR}"
