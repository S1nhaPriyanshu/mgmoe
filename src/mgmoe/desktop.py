"""Launch the FastAPI backend + Lamplit Terminal GUI in pywebview or a browser."""

from __future__ import annotations

import os
import signal
import socket
import threading
import time
import webbrowser

import uvicorn

from mgmoe.config import DEFAULT_GUI_PORT
from mgmoe.launcher import MANAGER
from mgmoe.server import create_app


def _port_open(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        return sock.connect_ex((host, port)) == 0


def _wait_port(host: str, port: int, timeout_s: float = 10.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if _port_open(host, port):
            return
        time.sleep(0.1)


def _open_window_or_browser(url: str) -> bool:
    """Open native pywebview window if available; return False if browser fallback used."""
    try:
        import webview  # noqa: PLC0415

        webview.create_window(
            "mgmoe — Lamplit Terminal",
            url,
            width=1360,
            height=880,
            min_size=(1040, 700),
            background_color="#16130f",
        )
        try:
            webview.start(gui="gtk")
            return True
        except Exception:
            webview.start()
            return True
    except Exception as exc:
        print(
            f"[mgmoe] pywebview native window unavailable ({exc}); "
            f"opening browser at {url}"
        )
        webbrowser.open(url)
        return False


def launch_gui(
    port: int = DEFAULT_GUI_PORT,
    browser_only: bool = False,
) -> None:
    """Start the FastAPI server on ``127.0.0.1`` and open the desktop window."""
    url = f"http://127.0.0.1:{port}/"
    if _port_open("127.0.0.1", port):
        print(f"[mgmoe] already running at {url}")
        if browser_only or not _open_window_or_browser(url):
            if browser_only:
                webbrowser.open(url)
        return

    exit_on_close = os.environ.get("MGMOE_EXIT_ON_CLOSE") == "1"
    server_ref: list[uvicorn.Server] = []

    def _request_exit(*_) -> None:
        MANAGER.stop()
        if server_ref:
            server_ref[0].should_exit = True

    app = create_app(
        on_shutdown=_request_exit,
        exit_on_disconnect_s=15.0 if exit_on_close else None,
    )
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    server_ref.append(server)

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, _request_exit)
        except ValueError:
            pass

    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    _wait_port("127.0.0.1", port)

    try:
        if browser_only:
            webbrowser.open(url)
            print(f"Lamplit Terminal running at {url} (Ctrl+C to quit)")
            while thread.is_alive() and not server.should_exit:
                time.sleep(0.5)
        else:
            opened_native = _open_window_or_browser(url)
            if not opened_native:
                while thread.is_alive() and not server.should_exit:
                    time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        MANAGER.stop()
        server.should_exit = True
