"""Compare canonical 2D depth and segmentation tooltips to stock Rerun across a GOP boundary.

Each view frames itself around one image. An owned viewer and its MCP server expose the same
Position, Depth, Label and Val fields a user sees when hovering over a pixel.
"""

import json
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from canonical_viewer.pixels import spawn_viewer
from test_viewer_pixels import (
    FRAME_NS,
    HEIGHT,
    LABELS,
    MASK_ENCODINGS,
    SHOWN_FRAMES,
    TIMELINE,
    WIDTH,
    DepthMode,
    depth_sequence,
    lerobot_codes,
    lerobot_metres,
    masks,
    write_mask,
)
from test_viewer_pixels import write_scene as write_depth

from depth_video_viewer.encode import to_codes

pytestmark = pytest.mark.golden

VIEW_NAME = "depth"
HOVERS = ((3, 40, 30), (12, 44, 24))
"""(frame, x, y): a plane pixel in the first GOP, then a pixel of the moving disc after a seek into the second GOP."""


class McpSession:
    """A `rerun-canonical mcp` server over stdio, connected to one viewer; calls its tools and returns their JSON results."""

    def __init__(self, binary: Path, endpoint: str) -> None:
        self.process = subprocess.Popen([str(binary), "mcp", "--endpoint", endpoint, "--toolsets", "viewer,egui"], stdin=subprocess.PIPE,
                                        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)  # fmt: skip
        self.next_id = 0
        self._request(
            "initialize", {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "depth-video-hover", "version": "0"}}
        )
        self._send({"jsonrpc": "2.0", "method": "notifications/initialized"})
        self.call("viewer_connect")

    def _send(self, message: dict[str, Any]) -> None:
        assert self.process.stdin is not None
        self.process.stdin.write(json.dumps(message) + "\n")
        self.process.stdin.flush()

    def _request(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        self.next_id += 1
        self._send({"jsonrpc": "2.0", "id": self.next_id, "method": method, "params": params})
        assert self.process.stdout is not None
        while line := self.process.stdout.readline():
            reply: dict[str, Any] = json.loads(line)
            if reply.get("id") == self.next_id:
                return reply["result"]
        raise RuntimeError(f"rerun-canonical mcp exited during {method}")

    def call(self, tool: str, **arguments: Any) -> dict[str, Any]:
        result = self._request("tools/call", {"name": tool, "arguments": arguments})
        if result.get("isError"):
            raise RuntimeError(f"{tool}: {result['content']}")
        return result.get("structuredContent") or json.loads(result["content"][0]["text"])

    def close(self) -> None:
        assert self.process.stdin is not None
        self.process.stdin.close()
        self.process.wait(timeout=10)


def _walk(nodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [found for node in nodes for found in (node, *_walk(node.get("children", [])))]


def hover_readout(mcp: McpSession, x: int, y: int, view_name: str) -> tuple[dict[str, str], bool]:
    """Hover source pixel (x, y) of the image, fitted (aspect kept, centred) into the view; return the tooltip's
    label/value pairs and whether the view shows "No data available."."""
    tree = mcp.call("ui_widget_tree", role="Pane", label_contains=view_name, limit=1000)
    pane = next(node for node in _walk(tree["nodes"]) if node.get("role") == "Pane" and node.get("label") == view_name)
    bounds = mcp.call("ui_get_widget", id=pane["id"])["node"]["bounds"]
    scale: float = min(bounds["w"] / WIDTH, bounds["h"] / HEIGHT)
    left: float = bounds["x"] + (bounds["w"] - scale * WIDTH) / 2
    top: float = bounds["y"] + (bounds["h"] - scale * HEIGHT) / 2
    mcp.call("ui_hover", pos={"x": left + scale * (x + 0.5), "y": top + scale * (y + 0.5)})
    mcp.call("ui_wait_for", min_steps=10, timeout_secs=10)  # the tooltip appears after a short hover delay
    widgets = _walk(mcp.call("ui_widget_tree", limit=1000)["nodes"])
    no_data: bool = any("No data available." in (node.get("label") or "") + (node.get("value") or "") for node in widgets)
    labels: list[str] = [node["value"].strip() for tooltip in widgets if tooltip.get("role") == "Tooltip"
                         for node in _walk(tooltip.get("children", [])) if node.get("role") == "Label" and node.get("value")]  # fmt: skip
    return dict(zip(labels[::2], labels[1::2], strict=False)), no_data


Point = tuple[int, int, int]
Tooltips = dict[Point, dict[str, str]]


def read_tooltips(binary: Path, path: Path, view_name: str, points: tuple[Point, ...], reference: Tooltips) -> Tooltips:
    """Wait for asynchronous decoding to reach the stock tooltip, including after a seek."""
    results: Tooltips = {}
    with spawn_viewer(binary, path.with_suffix(".state")) as viewer:
        viewer.open(str(path))
        mcp = McpSession(binary, viewer.url)
        try:
            for frame, x, y in points:
                viewer.set_time(TIMELINE, duration=np.timedelta64(frame * FRAME_NS, "ns"), play_state="paused")
                deadline: float = time.monotonic() + 60.0
                tooltip, no_data = hover_readout(mcp, x, y, view_name)
                expected = reference.get((frame, x, y))
                while (not tooltip or (expected is not None and tooltip != expected)) and time.monotonic() < deadline:
                    tooltip, no_data = hover_readout(mcp, x, y, view_name)
                assert not no_data, f"{path.name}, frame {frame}: No data available."
                assert tooltip.get("Position") == f"{x}, {y}", tooltip
                if expected is not None:
                    assert tooltip == expected, (path.name, frame, tooltip, expected)
                results[frame, x, y] = tooltip
        finally:
            mcp.close()
    return results


def depth_tooltips(binary: Path, tmp_path: Path, mode: DepthMode) -> Tooltips:
    """Compare the video tooltip to the stock image before checking the physical units."""
    reference: Tooltips = {}
    for as_video in (False, True):
        path: Path = tmp_path / f"{mode}-{as_video}.rrd"
        write_depth(path, mode, as_video, hover=True)
        results = read_tooltips(binary, path, VIEW_NAME, HOVERS, reference)
        if not as_video:
            reference = results
    return reference


def test_depth_video_hover_reads_the_png_codes(canonical_viewer: Path, tmp_path: Path) -> None:
    """Catch a linear AV1 tooltip that reports the wrong code or depth scale after a seek."""
    codes, unit_mm = to_codes(depth_sequence())
    for (frame, x, y), tooltip in depth_tooltips(canonical_viewer, tmp_path, "linear").items():
        code: int = int(codes[frame, y, x])
        assert tooltip["Val"] == str(code), tooltip
        assert float(tooltip["Depth"].replace(" ", "")) == pytest.approx(code * unit_mm / 1000.0, rel=1e-5), tooltip


def test_lerobot_hover(canonical_viewer: Path, tmp_path: Path) -> None:
    """Catch tooltips showing raw 12-bit codes or treating the disc's zero code as missing depth."""
    metres = lerobot_metres(lerobot_codes())
    for (frame, x, y), tooltip in depth_tooltips(canonical_viewer, tmp_path, "lerobot").items():
        assert float(tooltip["Depth"].replace(" ", "")) == pytest.approx(float(metres[frame, y, x]), rel=1e-5), tooltip


def test_segmentation_hover(canonical_viewer: Path, tmp_path: Path) -> None:
    """Catch picking palette colours instead of class IDs, missing annotations and stale labels after a seek."""
    reference: Tooltips = {}
    labels = masks()
    points = tuple((frame, x, 24) for frame in SHOWN_FRAMES for x in (4, 24, 44))
    for encoding in MASK_ENCODINGS:
        path: Path = tmp_path / f"{encoding}.rrd"
        write_mask(path, encoding)
        results = read_tooltips(canonical_viewer, path, "mask", points, reference)
        for frame, x, y in points:
            tooltip = results[frame, x, y]
            index: int = int(labels[frame, y, x])
            assert tooltip["Label"] == LABELS[index] and tooltip["Val"] == str(index), (encoding, frame, tooltip)
        if encoding == "stock":
            reference = results
