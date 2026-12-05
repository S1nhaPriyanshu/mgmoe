"""Hugging Face GGUF downloader with resume and progress tracking."""

from __future__ import annotations

import fnmatch
from collections.abc import Callable
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

from mgmoe.config import MODEL_CATALOG, MODELS_DIR


def list_repo_matches(model_key: str, include_mmproj: bool = True) -> dict[str, str | None]:
    """Resolve the GGUF and optional mmproj filenames in the Hugging Face repo."""
    spec = MODEL_CATALOG[model_key]
    api = HfApi()
    files = api.list_repo_files(repo_id=spec.hf_repo)

    gguf_matches = [
        f
        for f in sorted(files)
        if fnmatch.fnmatch(Path(f).name, spec.gguf_glob)
        and "mmproj" not in f.lower()
    ]
    if not gguf_matches:
        raise FileNotFoundError(
            f"No file matching {spec.gguf_glob!r} found in {spec.hf_repo}"
        )

    mmproj_file: str | None = None
    if include_mmproj and spec.mmproj_glob:
        mm_matches = [
            f
            for f in sorted(files)
            if fnmatch.fnmatch(Path(f).name, spec.mmproj_glob)
        ]
        # Prefer BF16 or F16 mmproj if multiple exist.
        for pref in ("BF16", "F16"):
            preferred = [m for m in mm_matches if pref in m.upper()]
            if preferred:
                mmproj_file = preferred[0]
                break
        if mmproj_file is None and mm_matches:
            mmproj_file = mm_matches[0]

    return {"gguf": gguf_matches[0], "mmproj": mmproj_file}


def pull_model(
    model_key: str,
    include_mmproj: bool = True,
    progress_cb: Callable[[str], None] | None = None,
) -> dict[str, str | None]:
    """Download the GGUF (and optional mmproj) for ``model_key`` into ``models/``."""
    spec = MODEL_CATALOG[model_key]
    dest_dir = MODELS_DIR / model_key
    dest_dir.mkdir(parents=True, exist_ok=True)

    def _emit(msg: str) -> None:
        if progress_cb:
            progress_cb(msg)

    _emit(f"Inspecting Hugging Face repo {spec.hf_repo}...")
    matches = list_repo_matches(model_key, include_mmproj=include_mmproj)
    gguf_filename = matches["gguf"]
    assert gguf_filename is not None

    _emit(f"Downloading {gguf_filename} -> {dest_dir}")
    gguf_local = hf_hub_download(
        repo_id=spec.hf_repo,
        filename=gguf_filename,
        local_dir=str(dest_dir),
    )

    mmproj_local: str | None = None
    if matches["mmproj"]:
        _emit(f"Downloading {matches['mmproj']} -> {dest_dir}")
        mmproj_local = hf_hub_download(
            repo_id=spec.hf_repo,
            filename=matches["mmproj"],
            local_dir=str(dest_dir),
        )

    _emit(f"Ready: {gguf_local}")
    return {"gguf_path": gguf_local, "mmproj_path": mmproj_local}
