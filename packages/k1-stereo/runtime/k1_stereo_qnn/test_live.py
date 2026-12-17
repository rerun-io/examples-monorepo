"""Loopback test for live --stride, --tee-listen, --depth-connect and --duration 0.

A fake X5 server streams real NV12 packets from the K1 capture with synthetic
chrony-like timestamps. A tee client and a K1DEP001 depth server check that the
runner forwards every packet and emits depth for every stride-th pair with the
exact k1-slam-rs pair time. The QNN CPU subtraction graph (test_graph.so)
gives left - right luma as disparity, so depth codes are recomputed exactly.

Also checks replay --x5 tcp:IP:PORT with --depth-out against the same fake X5 server.

Usage: python test_live.py RUNNER MODEL_LIB [CAPTURE]  (k1-stereo-dev python; LD_LIBRARY_PATH must reach the QNN CPU backend)
"""

from __future__ import annotations

import json
import math
import os
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from k1_stereo.calib import RectifiedStereoCalib, parse_x5_calib_payload
from k1_stereo.depth_stream import FLOAT32_METRES, K1DepFrame, K1DepHeader, read_k1dep
from k1_stereo.rrd_stream import pack_x5_calib, pack_x5_frame_header

FRAME_PERIOD_NS: int = 16_666_667


@dataclass(slots=True)
class Capture:
    """Calibration and NV12 payloads read from the recorded X5 stream."""

    head: bytes
    """8-byte X5 calibration header (magic, payload size)."""
    calib: bytes
    """CalibPayload bytes."""
    rect: RectifiedStereoCalib
    """Rectified calibration the runner reads from the CalibPayload."""
    eyes: tuple[list[bytes], list[bytes]] = field(default_factory=lambda: ([], []))
    """NV12 payloads per channel (0 = left, 1 = right)."""


def load_capture(path: Path) -> Capture:
    """Read the X5 header, calibration and every packet payload from a capture."""
    data: bytes = path.read_bytes()
    size: int = struct.unpack_from("<I", data, 4)[0]
    calib: bytes = data[8 : 8 + size]
    cap: Capture = Capture(data[:8], calib, parse_x5_calib_payload(data[: 8 + size]).rectified)
    pos: int = 8 + size
    while pos < len(data):
        channel: int = data[pos + 4]
        length: int = struct.unpack_from("<I", data, pos + 21)[0]
        cap.eyes[channel].append(data[pos + 25 : pos + 25 + length])
        pos += 25 + length
    return cap


def synthetic_capture() -> Capture:
    """Build a valid 544x448 X5 calibration payload and synthetic NV12 stereo frames."""
    rect: RectifiedStereoCalib = RectifiedStereoCalib(544, 448, 207.543, 207.543, 232.8936, 228.9288, 0.0698242)
    width, height = rect.width, rect.height
    packed: bytes = pack_x5_calib(rect)
    cap: Capture = Capture(packed[:8], packed[8:], rect)
    pixels: int = width * height
    chroma: bytes = bytes([128]) * (pixels // 2)
    row_base: bytes = bytes((x * 7 + 20) % 220 + 20 for x in range(width))
    for k in range(6):
        left_y: bytearray = bytearray(pixels)
        right_y: bytearray = bytearray(pixels)
        shift: int = 4 + (k % 3) * 6
        for y in range(height):
            offset: int = y * width
            val: int = (y + k * 13) & 0x1F
            left_y[offset : offset + width] = bytes((b + val) & 0xFF for b in row_base)
            right_y[offset : offset + width] = bytes(max(0, ((b + val) & 0xFF) - shift) for b in row_base)
        cap.eyes[0].append(bytes(left_y) + chroma)
        cap.eyes[1].append(bytes(right_y) + chroma)
    return cap


def resolve_capture(argv: list[str]) -> Capture:
    """Load capture from argv[3] or K1_CAPTURE when given, else build a synthetic capture."""
    capture_arg: str | None = argv[3] if len(argv) > 3 else os.environ.get("K1_CAPTURE")
    if capture_arg:
        return load_capture(Path(capture_arg))
    return synthetic_capture()


def pair_time(left_ns: int, right_ns: int) -> int:
    """k1-slam-rs x5_t_ns: left + (right - left) / 2 with division toward zero."""
    diff: int = right_ns - left_ns
    half: int = abs(diff) // 2
    return left_ns + (half if diff >= 0 else -half)


def f32(value: float) -> float:
    """Round a double to the nearest float32."""
    return struct.unpack("<f", struct.pack("<f", value))[0]


def code_lut(cap: Capture, meter: float) -> dict[int, int]:
    """K1DEP001 code for every integer disparity left - right in [-255, 255], in float32 like the runner."""
    focal_baseline: float = f32(cap.rect.fx * cap.rect.baseline_m)
    lut: dict[int, int] = {}
    for disparity in range(-255, 256):
        if disparity <= 0.5:
            lut[disparity] = 0
            continue
        z_m: float = f32(focal_baseline / disparity)
        scaled: float = f32(z_m * f32(meter))
        lut[disparity] = 1023 if not scaled < 1023 else min(1023, max(1, math.floor(scaled + 0.5)))
    return lut


def free_port() -> int:
    """Return a loopback TCP port that was free a moment ago."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def recv_exact(sock: socket.socket, n: int) -> bytes:
    """Read exactly n bytes or fewer at EOF."""
    chunks: list[bytes] = []
    while n:
        chunk: bytes = sock.recv(min(n, 1 << 20))
        if not chunk:
            break
        chunks.append(chunk)
        n -= len(chunk)
    return b"".join(chunks)


@dataclass(slots=True)
class Packet:
    """One X5 packet as sent (header + NV12 payload)."""

    channel: int
    """0 = left, 1 = right."""
    t_ns: int
    """X5 hardware timestamp."""
    payload: bytes
    """NV12 bytes."""

    def encode(self, frame_id: int, width: int, height: int) -> bytes:
        """Serialize the 25-byte X5 frame header followed by the payload."""
        return pack_x5_frame_header(self.channel, frame_id, self.t_ns, width, height, len(self.payload)) + self.payload


@dataclass(slots=True)
class X5Server:
    """Fake X5 camera board: calibration, then 60 fps stereo packets."""

    cap: Capture
    """Source of calibration and payloads."""
    pairs: int | None
    """Pairs to send before closing; None streams until the runner disconnects."""
    stray_after: int | None = None
    """Insert one unpaired left packet after this pair index."""
    go: threading.Event = field(default_factory=threading.Event)
    """Set when the tee client is attached; streaming starts then."""
    sent: list[Packet] = field(default_factory=list)
    """Every packet sent, in order."""
    expected_times: list[int] = field(default_factory=list)
    """k1-slam-rs pair time of every pair sent."""
    left_payloads: list[bytes] = field(default_factory=list)
    """Left NV12 payload of every pair sent."""
    right_payloads: list[bytes] = field(default_factory=list)
    """Right NV12 payload of every pair sent."""
    port: int = 0
    """Listening port."""
    sock: socket.socket = field(default_factory=socket.socket)
    """Listening socket."""
    thread: threading.Thread | None = None
    """Background streaming thread."""
    error: BaseException | None = None
    """First uncaught exception from the background streaming thread."""

    def start(self) -> None:
        """Listen on an ephemeral port and serve one runner connection in the background."""
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(1)
        self.port = self.sock.getsockname()[1]
        self.thread = threading.Thread(target=self.serve, daemon=True)
        self.thread.start()

    def serve(self) -> None:
        """Send calibration, wait for the tee client, then stream pairs at 60 fps."""
        conn: socket.socket | None = None
        try:
            conn, _ = self.sock.accept()
            conn.sendall(self.cap.head + self.cap.calib)
            assert self.go.wait(20), "tee client never attached"
            frame_id: int = 0
            k: int = 0
            next_send: float = time.monotonic()
            try:
                while self.pairs is None or k < self.pairs:
                    right_ns: int = time.time_ns() - 25_000_000
                    # Odd skews with both orders: left later by 1001 ns, or earlier by 7 ns.
                    left_ns: int = right_ns + 1001 if k % 2 == 0 else right_ns - 7
                    left: Packet = Packet(0, left_ns, self.cap.eyes[0][k % len(self.cap.eyes[0])])
                    right: Packet = Packet(1, right_ns, self.cap.eyes[1][(k + 1) % len(self.cap.eyes[1])])
                    ordered: list[Packet] = [right, left] if k % 2 == 0 else [left, right]
                    if self.stray_after is not None and k == self.stray_after + 1:
                        ordered.insert(0, Packet(0, right_ns - 8_000_000, self.cap.eyes[0][0]))
                    for packet in ordered:
                        conn.sendall(packet.encode(frame_id, self.cap.rect.width, self.cap.rect.height))
                        self.sent.append(packet)
                        frame_id += 1
                    self.expected_times.append(pair_time(left_ns, right_ns))
                    self.left_payloads.append(left.payload)
                    self.right_payloads.append(right.payload)
                    k += 1
                    next_send += FRAME_PERIOD_NS / 1e9
                    time.sleep(max(0.0, next_send - time.monotonic()))
            except (BrokenPipeError, ConnectionResetError):
                pass
        except BaseException as exc:
            self.error = exc
        finally:
            if conn is not None:
                conn.close()
            self.sock.close()


def connect_tee(port: int, timeout_s: float = 30.0) -> socket.socket:
    """Connect to --tee-listen, retrying until the runner listens."""
    deadline: float = time.monotonic() + timeout_s
    while True:
        try:
            sock: socket.socket = socket.create_connection(("127.0.0.1", port), timeout=1)
            sock.settimeout(None)
            return sock
        except OSError:
            assert time.monotonic() < deadline, "runner never opened --tee-listen"
            time.sleep(0.02)


@dataclass(slots=True)
class TeeClient:
    """Stands in for k1-slam-rs on the --tee-listen port and records every byte."""

    port: int
    """Tee port of the runner."""
    data: bytearray = field(default_factory=bytearray)
    """Everything received."""
    thread: threading.Thread | None = None
    """Background receive thread."""
    error: BaseException | None = None
    """First uncaught exception from the background receive thread."""

    def attach(self, timeout_s: float = 30.0) -> None:
        """Connect once the runner listens, then receive in the background."""
        sock: socket.socket = connect_tee(self.port, timeout_s)

        def receive() -> None:
            try:
                with sock:
                    while chunk := sock.recv(1 << 20):
                        self.data += chunk
            except BaseException as exc:
                self.error = exc

        self.thread = threading.Thread(target=receive, daemon=True)
        self.thread.start()


@dataclass(slots=True)
class DepthServer:
    """Stands in for the depth receiver: one connection, parsed K1DEP001 stream."""

    header: K1DepHeader | None = None
    """Parsed stream header."""
    frames: list[K1DepFrame] = field(default_factory=list)
    """Frames in arrival order."""
    port: int = 0
    """Listening port."""
    sock: socket.socket = field(default_factory=socket.socket)
    """Listening socket."""
    thread: threading.Thread | None = None
    """Background receive thread."""
    error: BaseException | None = None
    """First uncaught exception from the background receive thread."""

    def start(self) -> None:
        """Listen on an ephemeral port and parse one connection in the background."""
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(1)
        self.port = self.sock.getsockname()[1]
        self.thread = threading.Thread(target=self.serve, daemon=True)
        self.thread.start()

    def serve(self) -> None:
        """Read the stream header, then frames until EOF."""
        try:
            conn, _ = self.sock.accept()
            with conn, conn.makefile("rb") as stream:
                self.header, frames = read_k1dep(stream)
                self.frames.extend(frames)
        except BaseException as exc:
            self.error = exc
        finally:
            self.sock.close()


@dataclass(slots=True)
class Run:
    """Outcome of one runner invocation."""

    summary: dict[str, object]
    """Parsed JSON summary."""
    x5: X5Server
    """Fake camera state."""
    tee: TeeClient
    """Tee recording."""
    depth: DepthServer
    """Depth stream recording."""
    elapsed_s: float
    """Runner wall time from launch."""
    stderr: str
    """Runner stderr."""


def run_runner(
    runner: str,
    model_lib: str,
    cap: Capture,
    extra: list[str],
    pairs: int | None,
    stop_after_s: float | None,
    stray_after: int | None,
    calibration_probe: bool = False,
) -> Run:
    """Start the fake servers, run the runner and collect everything it emitted.

    With calibration_probe, act like k1-slam-rs startup: a first tee client reads only the
    X5 header and CalibPayload and hangs up; 100 ms later the recording client connects.
    """
    x5: X5Server = X5Server(cap, pairs, stray_after)
    x5.start()
    depth: DepthServer = DepthServer()
    depth.start()
    tee: TeeClient = TeeClient(free_port())
    args: list[str] = [
        runner, "live", "--backend", "cpu", "--model-lib", model_lib, "--x5", f"127.0.0.1:{x5.port}",
        "--tee-listen", f"127.0.0.1:{tee.port}", "--depth-connect", f"127.0.0.1:{depth.port}",
        "--luma-only", "--perf-profile", "none", *extra,
    ]  # fmt: skip
    start: float = time.monotonic()
    proc: subprocess.Popen[str] = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if calibration_probe:
        probe: socket.socket = connect_tee(tee.port)
        x5.go.set()  # the runner accepts tee clients when packets arrive
        with probe:
            probe.settimeout(10)
            greeting: bytes = recv_exact(probe, len(cap.head) + len(cap.calib))
        assert greeting == cap.head + cap.calib, "probe client got a bad calibration"
        time.sleep(0.1)
        tee.attach()
    else:
        tee.attach()
        x5.go.set()
    if stop_after_s is not None:
        time.sleep(stop_after_s)
        proc.send_signal(signal.SIGTERM)
    try:
        out, err = proc.communicate(timeout=60)
    except subprocess.TimeoutExpired:
        proc.kill()
        out, err = proc.communicate()
    elapsed_s: float = time.monotonic() - start
    if proc.returncode != 0:
        sys.exit(f"FAIL runner exit {proc.returncode}\n{' '.join(args)}\n{err}")
    for name, worker in (("x5", x5), ("depth", depth), ("tee", tee)):
        assert worker.thread is not None
        worker.thread.join(10)
        assert not worker.thread.is_alive(), f"{name} thread hung after runner exit"
        if worker.error is not None:
            raise worker.error
    summary: dict[str, object] = json.loads(out)
    return Run(summary, x5, tee, depth, elapsed_s, err)


def check_tee(run: Run, cap: Capture, count: int | None = None) -> None:
    """The tee must carry the calibration and every X5 packet byte for byte."""
    packets: list[Packet] = run.x5.sent if count is None else run.x5.sent[:count]
    expected: bytes = cap.head + cap.calib + b"".join(p.encode(i, cap.rect.width, cap.rect.height) for i, p in enumerate(packets))
    assert bytes(run.tee.data) == expected, f"tee bytes differ ({len(run.tee.data)} vs {len(expected)})"


def check_depth(run: Run, cap: Capture, stride: int, meter: float, every_selected: bool) -> None:
    """Check the K1DEP001 header and every frame: index, flags, exact t_ns of a stride-selected pair and every code.

    With every_selected, frame i must come from pair i * stride (no pair dropped).
    """
    head: K1DepHeader | None = run.depth.header
    r: RectifiedStereoCalib = cap.rect
    assert head == K1DepHeader(r.width, r.height, f32(r.fx), f32(r.fy), f32(r.cx), f32(r.cy), f32(r.baseline_m), f32(meter), 0), head
    lut: dict[int, int] = code_lut(cap, meter)
    pixels: int = cap.rect.width * cap.rect.height
    pair_of_time: dict[int, int] = {t: k for k, t in enumerate(run.x5.expected_times)}
    assert len(pair_of_time) == len(run.x5.expected_times)
    last: int = -1
    for i, frame in enumerate(run.depth.frames):
        assert frame.index == i and frame.depth.dtype == np.dtype("<u2") and frame.depth.size == pixels
        assert frame.t_ns in pair_of_time, f"frame {i}: t_ns {frame.t_ns} is not an X5 pair time"
        k: int = pair_of_time[frame.t_ns]
        assert k % stride == 0 and k > last and (not every_selected or k == i * stride), f"frame {i} came from pair {k}"
        last = k
        left: bytes = run.x5.left_payloads[k]
        right: bytes = run.x5.right_payloads[k]
        want: list[int] = [lut[a - b] for a, b in zip(left[:pixels], right[:pixels], strict=True)]
        assert frame.depth.reshape(-1).tolist() == want, f"frame {i}: depth codes differ"


def check_replay_tcp(runner: str, model_lib: str, cap: Capture) -> None:
    """replay --x5 tcp:IP:PORT reads the X5 server until it closes; --depth-out has every pair in float32 metres."""
    x5: X5Server = X5Server(cap, 12)
    x5.start()
    x5.go.set()
    with tempfile.TemporaryDirectory() as tmp:
        out: Path = Path(tmp) / "depth.k1dep"
        args: list[str] = [
            runner, "replay", "--backend", "cpu", "--model-lib", model_lib, "--x5", f"tcp:127.0.0.1:{x5.port}",
            "--warmup", "3", "--perf-profile", "none", "--depth-out", str(out),
        ]  # fmt: skip
        proc: subprocess.CompletedProcess[str] = subprocess.run(args, capture_output=True, text=True, timeout=60)
        if proc.returncode != 0:
            sys.exit(f"FAIL runner exit {proc.returncode}\n{' '.join(args)}\n{proc.stderr}")
        assert x5.thread is not None
        x5.thread.join(10)
        if x5.error is not None:
            raise x5.error
        with out.open("rb") as f:
            header, stream = read_k1dep(f)
            frames: list[K1DepFrame] = list(stream)
    summary: dict[str, object] = json.loads(proc.stdout)
    assert summary["frames"] == 12 and header.flags == FLOAT32_METRES and header.meter == 1, (summary, header)
    assert [f.index for f in frames] == list(range(12)) and [f.t_ns for f in frames] == x5.expected_times
    pixels: int = cap.rect.width * cap.rect.height
    focal_baseline: np.float32 = np.float32(f32(cap.rect.fx * cap.rect.baseline_m))
    for k, frame in enumerate(frames):
        left: np.ndarray = np.frombuffer(x5.left_payloads[k][:pixels], np.uint8).astype(np.float32)
        right: np.ndarray = np.frombuffer(x5.right_payloads[k][:pixels], np.uint8).astype(np.float32)
        disparity: np.ndarray = left - right
        want: np.ndarray = np.where(disparity > 0.5, focal_baseline / np.maximum(disparity, 1), 0).astype(np.float32)
        assert np.array_equal(frame.depth.reshape(-1), want), f"replay frame {k}: depth differs"
    print("PASS replay --x5 tcp: 12 pairs to EOF, --depth-out 12 float32 maps with exact X5 t_ns and every pixel")


def main() -> None:
    """Run the four live scenarios and print PASS lines."""
    runner, model_lib = sys.argv[1], sys.argv[2]
    cap: Capture = resolve_capture(sys.argv)
    check_replay_tcp(runner, model_lib, cap)

    for mode in ([], ["--pipeline"]):
        name: str = "pipeline" if mode else "serial"
        run: Run = run_runner(runner, model_lib, cap, ["--stride", "4", "--duration", "0", *mode], 24, None, stray_after=10)
        s: dict[str, object] = run.summary
        assert len(run.x5.sent) == 49 and len(run.x5.expected_times) == 24
        assert s["x5_packets_received"] == 49 and s["tee_packets_forwarded"] == 49, s
        assert s["stride"] == 4 and s["pairs_received"] == 24 and s["pairs_selected"] == 6, s
        assert s["frames"] == 6 and s["pairs_processed"] == 6 and s["pairs_dropped"] == 0, s
        assert s["depth_frames_sent"] == 6 and s["depth_frames_dropped"] == 0 and s["camera_clock_estimated"] is False, s
        check_tee(run, cap)
        assert len(run.depth.frames) == 6, len(run.depth.frames)
        check_depth(run, cap, 4, 125.0, every_selected=True)
        print(
            f"PASS live {name} --stride 4 --duration 0: tee 49/49 packets byte-identical (24 pairs + 1 unpaired), "
            f"6/24 pairs inferred, 6 K1DEP001 frames with exact X5 t_ns and all {cap.rect.width * cap.rect.height} codes"
        )

    run = run_runner(runner, model_lib, cap, ["--stride", "4", "--duration", "0", "--pipeline", "--depth-meter", "100"], None, 2.0, None)
    s = run.summary
    sent: int = len(run.x5.sent)
    assert run.elapsed_s < 10, run.elapsed_s
    assert s["x5_packets_received"] == s["tee_packets_forwarded"] and s["x5_packets_received"] >= 100, s
    assert s["pairs_selected"] == (s["pairs_received"] + 3) // 4 and s["frames"] == s["depth_frames_sent"] > 20, s
    assert s["depth_frames_dropped"] == 0 and len(run.depth.frames) == s["depth_frames_sent"], s
    received: int = int(s["x5_packets_received"])
    assert sent >= received
    check_tee(run, cap, received)
    check_depth(run, cap, 4, 100.0, every_selected=s["pairs_dropped"] == 0)
    print(
        f"PASS live --duration 0 stops cleanly on SIGTERM: {s['x5_packets_received']} packets tee'd, "
        f"{s['pairs_received']} pairs -> {s['depth_frames_sent']} depth frames (meter 100, {s['pairs_dropped']} pairs dropped), "
        f"all byte-identical / exact t_ns, wall {s['wall_s']:.2f} s"
    )

    run = run_runner(runner, model_lib, cap, ["--stride", "4", "--duration", "0", "--pipeline"], None, 2.0, None, calibration_probe=True)
    s = run.summary
    received = int(s["x5_packets_received"])
    encoded: list[bytes] = [p.encode(i, cap.rect.width, cap.rect.height) for i, p in enumerate(run.x5.sent[:received])]
    data: bytes = bytes(run.tee.data)
    assert data.startswith(cap.head + cap.calib), "second tee client got no fresh calibration"
    stream: bytes = data[len(cap.head) + len(cap.calib) :]
    packet_size: int = len(encoded[0])
    assert len(stream) > 0 and len(stream) % packet_size == 0, (len(stream), packet_size)
    first: int = received - len(stream) // packet_size
    assert first > 0 and b"".join(encoded[first:]) == stream, (
        "second tee client stream is not every packet from its attach to the end"
    )
    assert received - first >= 100 and s["tee_clients"] == 2, (received, first, s)
    assert "tee client disconnected; waiting for reconnect" in run.stderr and "k1_stereo_qnn:" not in run.stderr
    assert s["frames"] == s["depth_frames_sent"] > 20 and s["depth_frames_dropped"] == 0, s
    check_depth(run, cap, 4, 125.0, every_selected=s["pairs_dropped"] == 0)
    print(
        f"PASS live tee reconnect like k1-slam-rs: client 1 read header+calib and closed, client 2 got a fresh "
        f"header+calib and packets {first}..{received - 1} ({received - first}) byte-identical; rc=0, "
        f"{s['depth_frames_sent']} depth frames"
    )

    run = run_runner(runner, model_lib, cap, ["--stride", "2", "--duration", "2"], None, None, None)
    s = run.summary
    assert 1.9 < float(s["wall_s"]) < 3.5 and s["x5_packets_received"] == s["tee_packets_forwarded"], s
    assert s["pairs_selected"] == (s["pairs_received"] + 1) // 2 and s["depth_frames_sent"] == s["frames"] > 30, s
    check_depth(run, cap, 2, 125.0, every_selected=s["pairs_dropped"] == 0)
    print(f"PASS live --duration 2 still ends on time: wall {s['wall_s']:.2f} s, {s['frames']} depth frames at --stride 2")


if __name__ == "__main__":
    main()
