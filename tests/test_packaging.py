"""Unit tests for XDG data dir resolution, backend auto-detection, and desktop packaging."""

from __future__ import annotations

import subprocess
from pathlib import Path

from mgmoe.config import resolve_app_dir, resolve_data_dir
from mgmoe.runtime_setup import detect_best_backend


def test_resolve_data_dir_uses_xdg_for_standalone_install(tmp_path: Path, monkeypatch) -> None:
    app_dir = tmp_path / "share" / "mgmoe" / "app"
    app_dir.mkdir(parents=True)
    xdg_dir = tmp_path / "xdg_data"
    monkeypatch.delenv("MGMOE_HOME", raising=False)
    monkeypatch.setenv("XDG_DATA_HOME", str(xdg_dir))

    assert resolve_data_dir(app_dir) == (xdg_dir / "mgmoe").resolve()


def test_resolve_data_dir_respects_mgmoe_home_override(tmp_path: Path, monkeypatch) -> None:
    custom = tmp_path / "custom_home"
    monkeypatch.setenv("MGMOE_HOME", str(custom))
    assert resolve_data_dir(tmp_path) == custom.resolve()


def test_resolve_app_dir_respects_env(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("MGMOE_APP_DIR", str(tmp_path))
    assert resolve_app_dir() == tmp_path.resolve()


def test_detect_best_backend_falls_back_cleanly(monkeypatch) -> None:
    monkeypatch.setattr("mgmoe.runtime_setup.shutil.which", lambda _: None)
    monkeypatch.setattr("mgmoe.runtime_setup._has_libvulkan", lambda: False)
    assert detect_best_backend() == "cpu"

    monkeypatch.setattr("mgmoe.runtime_setup._has_libvulkan", lambda: True)
    assert detect_best_backend() == "vulkan"


def test_detect_best_backend_prefers_cuda_when_nvidia_smi_lists_gpu(monkeypatch) -> None:
    monkeypatch.setattr("mgmoe.runtime_setup.shutil.which", lambda _: "/usr/bin/nvidia-smi")
    monkeypatch.setattr(
        "mgmoe.runtime_setup.subprocess.run",
        lambda *a, **kw: subprocess.CompletedProcess(
            args=a[0], returncode=0, stdout="GPU 0: NVIDIA GeForce RTX 4070 Laptop GPU"
        ),
    )
    assert detect_best_backend() == "cuda-12.8"


def test_desktop_template_contains_required_keys() -> None:
    tpl = Path(__file__).resolve().parent.parent / "packaging" / "linux" / "mgmoe.desktop.in"
    text = tpl.read_text(encoding="utf-8")
    assert "Type=Application" in text
    assert "Exec=@EXEC_GUI@" in text
    assert "Icon=mgmoe" in text
