"""Owned headless viewers and settled screenshots: the pixel evidence for the canonical viewer's goldens."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from jaxtyping import UInt8
from PIL import Image
from rerun.experimental import ViewerClient

STOCK_VIEWER: Path = Path(sys.executable).parent / "rerun"
"""This environment's stock viewer, from the conda rerun-sdk at the same Rerun release."""


def free_port() -> int:
    """A free loopback port for an owned viewer."""
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return int(listener.getsockname()[1])


def spawn_viewer(binary: Path, state_dir: Path) -> ViewerClient:
    """Start an owned headless viewer on a free port; the client is a context manager that stops it.

    The viewer keeps its config, data, cache and state (persisted blueprints, recent catalog sources) under
    ``state_dir`` (the caller owns it, e.g. under pytest's ``tmp_path``), never the user's: a saved blueprint would change
    what it draws.

    The viewer must report the SDK's Rerun release, or its pixels prove nothing about this release. Its startup line
    "Headless viewer running at ..." is also a toast for about 4 s, over the top-right view, so a capture would depend
    on timing; ``re_viewer::headless=warn`` silences that one line and keeps every other INFO line.
    """
    isolated: dict[str, str] = {f"XDG_{kind}_HOME": str(state_dir / kind.lower()) for kind in ("CONFIG", "DATA", "CACHE", "STATE")}
    if sys.platform == "darwin":
        # eframe ignores XDG on macOS: its storage (Rerun's persisted blueprints) is $HOME/Library/Application Support.
        isolated["HOME"] = str(state_dir / "home")
    with patch.dict(os.environ, {"RUST_LOG": "info,re_viewer::headless=warn", **isolated}):
        viewer: ViewerClient = ViewerClient.spawn(headless=True, port=free_port(), executable_path=str(binary), hide_welcome_screen=True)
    version: str | None = viewer.get_state().viewer_version
    if version != rr.__version__:
        viewer.close()
        raise RuntimeError(f"{binary} is Rerun {version}; the SDK is {rr.__version__}")
    return viewer


def capture(
    viewer: ViewerClient, view: rrb.View | None, path: Path, timeout_s: float = 60.0, *, blank_ok: bool = False
) -> UInt8[np.ndarray, "h w 3"]:
    """Screenshot one view (or, with ``view=None``, the whole window) until two captures in a row are equal and not blank;
    return the settled pixels.

    Args:
        viewer: An owned viewer that already has the recording open.
        view: The blueprint view to capture; ``None`` for the whole window (e.g. a catalog segment whose blueprint ids are
            not known up front).
        path: Where the screenshot PNG is written (overwritten on each attempt).
        timeout_s: How long to wait for the pixels to settle.
        blank_ok: Accept a blank view once it has stayed the same for two seconds (a negative control that must draw
            nothing); otherwise a blank view is still loading. A missing view or a timeout raises either way.

    Returns:
        The settled RGB pixels, ``(h, w, 3)`` uint8.
    """
    deadline: float = time.monotonic() + timeout_s
    previous: UInt8[np.ndarray, "h w 3"] | None = None
    same: int = 0
    while time.monotonic() < deadline:
        if view is not None and not any(state.view_id == view.id for state in viewer.get_state().views):
            time.sleep(0.1)
            continue
        path.unlink(missing_ok=True)
        try:
            viewer.save_screenshot(str(path), view_id=None if view is None else view.id)
        except ConnectionError as error:
            if "not found" not in str(error):
                raise
            time.sleep(0.1)
            continue
        # save_screenshot returns once the viewer has written the file.
        with Image.open(path) as screenshot:
            pixels: UInt8[np.ndarray, "h w 3"] = np.asarray(screenshot.convert("RGB"), dtype=np.uint8)
        if int(pixels.max()) - int(pixels.min()) > 20:
            if previous is not None and np.array_equal(previous, pixels):
                return pixels
            previous = pixels
        elif blank_ok:
            same = same + 1 if previous is not None and np.array_equal(previous, pixels) else 0
            previous = pixels
            if same >= 20:  # 2 s of 0.1 s polls
                return pixels
        time.sleep(0.1)
    raise RuntimeError(f"Viewer pixels did not settle: {path}")


class ViewerUi:
    """Pointer input for an owned viewer, through the binary's own MCP server (`<binary> mcp`, stdio JSON-RPC): the
    Python ViewerClient has no click or hover. A context manager; positions are the window's logical points."""

    def __init__(self, binary: Path, viewer: ViewerClient) -> None:
        self.process = subprocess.Popen([str(binary), "mcp"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self.next_id = 0
        self.rpc(
            "initialize", {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "canonical-viewer-tests", "version": "1"}}
        )
        self.send({"jsonrpc": "2.0", "method": "notifications/initialized"})
        port: str = viewer.url.split("://", 1)[1].split("/", 1)[0]
        self.tool("viewer_connect", {"endpoint": f"http://{port}"})

    def __enter__(self) -> "ViewerUi":
        return self

    def __exit__(self, *exc: object) -> None:
        self.process.kill()
        self.process.wait()

    def send(self, message: dict[str, Any]) -> None:
        assert self.process.stdin is not None
        self.process.stdin.write((json.dumps(message) + "\n").encode())
        self.process.stdin.flush()

    def rpc(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        self.next_id += 1
        self.send({"jsonrpc": "2.0", "id": self.next_id, "method": method, "params": params})
        assert self.process.stdout is not None
        while True:
            line: bytes = self.process.stdout.readline()
            if not line:
                raise RuntimeError(f"the viewer's MCP server closed during {method}")
            if line.lstrip().startswith(b"{"):
                message: dict[str, Any] = json.loads(line)
                if message.get("id") == self.next_id:
                    if "error" in message:
                        raise RuntimeError(f"{method}: {message['error']}")
                    return message["result"]

    def tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        result: dict[str, Any] = self.rpc("tools/call", {"name": name, "arguments": arguments})
        if result.get("isError"):
            raise RuntimeError(f"{name}: {result.get('content')}")
        return result

    def double_click(self, x: float, y: float) -> None:
        """Rest the pointer on (x, y), let a full frame render (a screenshot forces one: picking reads the frame drawn
        under the pointer, and a headless viewer may not draw one otherwise), then double-click."""
        self.tool("ui_hover", {"pos": {"x": x, "y": y}})
        self.tool("ui_wait_for", {"min_steps": 10, "timeout_secs": 30})
        with tempfile.TemporaryDirectory() as folder:
            self.tool("viewer_save_screenshot", {"file_path": str(Path(folder) / "frame.png")})
        self.tool("ui_click", {"pos": {"x": x, "y": y}, "count": 2})
        self.tool("ui_wait_for", {"min_steps": 60, "timeout_secs": 30})

    def hover(self, x: float, y: float, path: Path) -> UInt8[np.ndarray, "h w 3"]:
        """Rest the pointer on (x, y); return the window once the hover has been drawn (the first forced frame picks,
        the next one shows what the pick highlights)."""
        self.tool("ui_hover", {"pos": {"x": x, "y": y}})
        # The pick under the pointer comes back from the GPU some frames later (more on a busy machine), and its
        # highlight is drawn the frame after that: wait until two screenshots in a row agree (at most 10 rounds).
        previous: UInt8[np.ndarray, "h w 3"] | None = None
        pixels: UInt8[np.ndarray, "h w 3"] | None = None
        for _ in range(10):
            self.tool("ui_wait_for", {"min_steps": 15, "timeout_secs": 30})
            self.tool("viewer_save_screenshot", {"file_path": str(path), "max_size": 0})
            with Image.open(path) as screenshot:
                pixels = np.asarray(screenshot.convert("RGB"), dtype=np.uint8)
            if previous is not None and np.array_equal(previous, pixels):
                break
            previous = pixels
        assert pixels is not None
        return pixels

    def click(self, x: float, y: float, viewer: ViewerClient, *, tries: int = 3) -> list[str]:
        """Click (x, y) and return the selection. A headless viewer reads GPU picking a frame late, so a click can land
        before the pick under the pointer is known and select what lies behind it (the image); such a miss is clicked
        again, up to ``tries`` times. A wrong pick is returned as it is."""
        selected: list[str] = []
        for _ in range(tries):
            self.hover(x, y, Path(tempfile.gettempdir()) / "viewer-ui-click.png")
            self.tool("ui_click", {"pos": {"x": x, "y": y}})
            self.tool("ui_wait_for", {"min_steps": 15, "timeout_secs": 30})
            selected = [str(item) for item in viewer.get_selection().items]
            if not any("/image" in item or "SelectedView" in item for item in selected):
                break
        return selected
