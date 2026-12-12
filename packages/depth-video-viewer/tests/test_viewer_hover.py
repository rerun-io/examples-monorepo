"""Hovering a 2D `DepthVideoStream` shows the tooltip that the PNG `EncodedDepthImage` of the same codes shows.

The 2D view holds only the depth (no other entity, no explicit visual bounds), so the view's bounds and the hover readout
both come from the depth-video visualizer. The test drives an owned headless rerun-canonical through its own MCP server
(`rerun-canonical mcp`, egui toolset, stdio JSON-RPC): it hovers one source pixel and reads the tooltip's Position, Depth
and Val labels, at a frame in the first GOP and after a seek into the second.
"""

import json
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import rerun as rr
import rerun.blueprint as rrb
from canonical_viewer.pixels import spawn_viewer
from jaxtyping import Int64
from test_viewer_pixels import DEPTH, FRAME_NS, FRAMES, GOP, HEIGHT, PINHOLE, TIMELINE, WIDTH, depth_sequence

from depth_video_viewer.apis.comparison import png_u16
from depth_video_viewer.encode import LinearCodes, encode_av1, to_codes
from depth_video_viewer.log import DepthVideoProperties, log_depth_video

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


def write_scene(path: Path, as_video: bool) -> None:
    """The golden's depth sequence alone in one 2D view, as AV1 video or as 16-bit PNGs."""
    codes, unit_mm = to_codes(depth_sequence())
    times_ns: Int64[np.ndarray, "n"] = np.arange(FRAMES, dtype=np.int64) * FRAME_NS
    meter: float = 1000.0 / unit_mm
    code_range: tuple[float, float] = (0.0, 1500.0 / unit_mm)
    recording = rr.RecordingStream("depth-video-hover", recording_id=f"depth-video-hover-{as_video}")
    recording.save(path)
    recording.send_blueprint(rrb.Blueprint(rrb.Spatial2DView(origin=PINHOLE, name=VIEW_NAME), collapse_panels=True))
    recording.log(PINHOLE, rr.Pinhole(focal_length=60.0, width=WIDTH, height=HEIGHT), static=True)
    if as_video:
        props = DepthVideoProperties(LinearCodes(meter), rr.components.Colormap.Turbo, code_range, point_fill_ratio=1.0)
        log_depth_video(DEPTH, encode_av1(codes, gop=GOP), times_ns, props, timeline=TIMELINE, recording=recording)
    else:
        recording.log(DEPTH, rr.EncodedDepthImage.from_fields(media_type="image/png", meter=meter, depth_range=code_range, colormap="turbo",
                                                              point_fill_ratio=1.0), static=True)  # fmt: skip
        recording.send_columns(DEPTH, indexes=[rr.TimeColumn(TIMELINE, duration=times_ns.astype("timedelta64[ns]"))],
                               columns=rr.EncodedDepthImage.columns(blob=[png_u16(frame) for frame in codes]))  # fmt: skip
    recording.flush()
    recording.disconnect()


def hover_readout(mcp: McpSession, x: int, y: int) -> tuple[dict[str, str], bool]:
    """Hover source pixel (x, y) of the image, fitted (aspect kept, centred) into the view; return the tooltip's
    label/value pairs and whether the view shows "No data available."."""
    tree = mcp.call("ui_widget_tree", role="Pane", label_contains=VIEW_NAME, limit=1000)
    pane = next(node for node in _walk(tree["nodes"]) if node.get("role") == "Pane" and node.get("label") == VIEW_NAME)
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


def test_depth_video_hover_reads_the_png_codes(canonical_viewer: Path, tmp_path: Path) -> None:
    codes, unit_mm = to_codes(depth_sequence())
    readouts: dict[tuple[bool, int], tuple[dict[str, str], bool]] = {}
    # PNG first: its tooltip (stock DepthImage) is the reference the video's tooltip must reach once its frame has decoded.
    for as_video in (False, True):
        recording_path: Path = tmp_path / f"hover-{'video' if as_video else 'png'}.rrd"
        write_scene(recording_path, as_video)
        with spawn_viewer(canonical_viewer, tmp_path / f"{'video' if as_video else 'png'}-state") as viewer:
            viewer.open(str(recording_path))
            mcp = McpSession(canonical_viewer, viewer.url)
            try:
                for frame, x, y in HOVERS:
                    viewer.set_time(TIMELINE, duration=np.timedelta64(frame * FRAME_NS, "ns"), play_state="paused")
                    expected: dict[str, str] | None = readouts[False, frame][0] if as_video else None
                    deadline: float = time.monotonic() + 60.0
                    readout = hover_readout(mcp, x, y)
                    while (not readout[0] or readout[0] != (expected or readout[0])) and time.monotonic() < deadline:
                        readout = hover_readout(mcp, x, y)
                    readouts[as_video, frame] = readout
            finally:
                mcp.close()

    for frame, x, y in HOVERS:
        code = int(codes[frame, y, x])
        (png, png_no_data), (video, video_no_data) = readouts[False, frame], readouts[True, frame]
        assert png.get("Position") == f"{x}, {y}" and png.get("Val") == str(code), f"frame {frame}: PNG reference tooltip {png}"
        assert float(png["Depth"].replace(" ", "")) == pytest.approx(code * unit_mm / 1000.0, rel=1e-5), png
        assert video == png, f"frame {frame}: video tooltip {video}, PNG tooltip {png}"
        assert not png_no_data and not video_no_data, f"frame {frame}: 'No data available.' shown (PNG {png_no_data}, video {video_no_data})"
