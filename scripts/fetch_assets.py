#!/usr/bin/env python3
"""Fetch third-party GUI assets declared in ``gui/assets/manifest.toml``.

Features
--------
* Standard library only (Python 3.11+ for ``tomllib``).
* Idempotent: assets already recorded in ``manifest.lock.json`` with matching
  files on disk are skipped unless ``--force`` is passed.
* Zip archives can be filtered with glob patterns and flattened into a folder.
* Writes ``manifest.lock.json`` (SHA-256 of every fetched archive/file) and
  regenerates ``ATTRIBUTIONS.md`` so licences always travel with the assets.

Usage
-----
    python3 scripts/fetch_assets.py            # fetch missing assets
    python3 scripts/fetch_assets.py --force    # re-download everything
    python3 scripts/fetch_assets.py --only font-vt323 icons-pixelarticons
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import io
import json
import sys
import time
import tomllib
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = ROOT / "gui" / "assets"
MANIFEST_PATH = ASSETS_DIR / "manifest.toml"
LOCK_PATH = ASSETS_DIR / "manifest.lock.json"
ATTRIBUTIONS_PATH = ASSETS_DIR / "ATTRIBUTIONS.md"

USER_AGENT = "mgmoe-asset-fetcher/0.1 (+local build script)"
RETRIES = 3
TIMEOUT_S = 60


@dataclass(frozen=True)
class Asset:
    """One entry of the manifest."""

    id: str
    kind: str
    url: str
    dest: str
    license: str
    author: str
    source: str
    extract: list[str] = field(default_factory=list)

    @property
    def dest_path(self) -> Path:
        """Absolute destination path, guaranteed to stay inside ASSETS_DIR."""
        path = (ASSETS_DIR / self.dest).resolve()
        if ASSETS_DIR.resolve() not in path.parents and path != ASSETS_DIR.resolve():
            raise ValueError(f"[{self.id}] dest escapes assets dir: {self.dest}")
        return path


def load_manifest(path: Path = MANIFEST_PATH) -> list[Asset]:
    """Parse the TOML manifest into Asset objects and check ids are unique."""
    with path.open("rb") as fh:
        raw = tomllib.load(fh)
    assets = [Asset(**entry) for entry in raw.get("asset", [])]
    ids = [a.id for a in assets]
    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        raise ValueError(f"duplicate asset ids in manifest: {sorted(dupes)}")
    return assets


def load_lock() -> dict[str, dict]:
    """Return the lockfile contents (empty dict if absent)."""
    if LOCK_PATH.exists():
        return json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    return {}


def save_lock(lock: dict[str, dict]) -> None:
    """Persist the lockfile with stable key ordering."""
    LOCK_PATH.write_text(json.dumps(lock, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def download(url: str) -> bytes:
    """Download ``url`` with simple exponential-backoff retries."""
    last_err: Exception | None = None
    for attempt in range(1, RETRIES + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=TIMEOUT_S) as resp:
                return resp.read()
        except (urllib.error.URLError, TimeoutError) as err:
            last_err = err
            time.sleep(2 ** attempt)
    raise RuntimeError(f"failed to download {url}: {last_err}")


def sha256(data: bytes) -> str:
    """Hex SHA-256 digest of ``data``."""
    return hashlib.sha256(data).hexdigest()


def extract_members(data: bytes, patterns: list[str], dest_dir: Path) -> list[str]:
    """Extract zip members that match any glob in ``patterns`` into ``dest_dir``.

    Members are flattened (directory structure dropped). Returns written names.
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            if not any(fnmatch.fnmatch(info.filename, pat) for pat in patterns):
                continue
            name = Path(info.filename).name
            (dest_dir / name).write_bytes(zf.read(info))
            written.append(name)
    if not written:
        raise RuntimeError(f"no zip members matched {patterns}")
    return sorted(written)


def is_present(asset: Asset, lock: dict[str, dict]) -> bool:
    """True if the asset is in the lockfile and its files exist on disk."""
    entry = lock.get(asset.id)
    if not entry or entry.get("url") != asset.url:
        return False
    if asset.extract:
        return all((asset.dest_path / n).exists() for n in entry.get("files", []))
    return asset.dest_path.exists()


def fetch_asset(asset: Asset) -> dict:
    """Download (and optionally extract) one asset, returning its lock entry."""
    data = download(asset.url)
    entry = {"url": asset.url, "sha256": sha256(data), "license": asset.license}
    if asset.extract:
        entry["files"] = extract_members(data, asset.extract, asset.dest_path)
    else:
        asset.dest_path.parent.mkdir(parents=True, exist_ok=True)
        asset.dest_path.write_bytes(data)
    return entry


def write_attributions(assets: list[Asset]) -> None:
    """Regenerate ATTRIBUTIONS.md grouped by asset kind (licence files skipped)."""
    lines = [
        "# Third-party asset attributions",
        "",
        "Generated by `scripts/fetch_assets.py` from `manifest.toml`. Do not edit by hand.",
        "",
        "| Asset | Kind | Author | Licence | Source |",
        "| --- | --- | --- | --- | --- |",
    ]
    for a in sorted(assets, key=lambda x: (x.kind, x.id)):
        if a.kind == "license":
            continue
        lines.append(f"| `{a.id}` | {a.kind} | {a.author} | {a.license} | <{a.source}> |")
    lines += [
        "",
        "Project-original assets: the pixel owl mascot (AI-generated, then cleaned up by "
        "`scripts/process_mascot.py`), procedural grain and the CSS/SVG effects.",
        "",
    ]
    ATTRIBUTIONS_PATH.write_text("\n".join(lines), encoding="utf-8")


def parse_args(argv: list[str]) -> argparse.Namespace:
    """CLI argument parsing."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--force", action="store_true", help="re-download even if present")
    p.add_argument("--only", nargs="*", default=None, help="restrict to these asset ids")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Entry point: fetch assets, update lockfile and attributions."""
    args = parse_args(sys.argv[1:] if argv is None else argv)
    assets = load_manifest()
    selected = [a for a in assets if args.only is None or a.id in args.only]
    lock = load_lock()
    failures = 0

    for asset in selected:
        if not args.force and is_present(asset, lock):
            print(f"  skip  {asset.id}")
            continue
        try:
            lock[asset.id] = fetch_asset(asset)
            n = len(lock[asset.id].get("files", [])) or 1
            print(f"  ok    {asset.id} ({n} file{'s' if n > 1 else ''})")
        except Exception as err:  # noqa: BLE001 - report and continue with other assets
            failures += 1
            print(f"  FAIL  {asset.id}: {err}", file=sys.stderr)
        save_lock(lock)  # persist progress after every asset

    write_attributions(assets)
    print(f"\n{len(selected) - failures}/{len(selected)} assets ready -> {ASSETS_DIR}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
