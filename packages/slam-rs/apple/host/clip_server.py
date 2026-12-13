"""Transport only (milestone M3): serves one ARKitScenes catalog segment as a slam-rs clip over HTTP for the iPad app.
No SLAM runs here.

    GET /clip/<id>/calib.json | clip.json | imu.csv | gt.csv     whole files
    GET /clip/<id>/frames?start=i&count=n                        raw gray8 bytes of frames [i, i+n), tightly packed
                                                                 (headers X-Frame-Width, X-Frame-Height, X-Frame-Start,
                                                                 X-Frame-Count; count is clamped to the clip's end)

On the first request for an id the clip is built from the catalog (`catalog_clip.ensure_clip`, about 1 min) and cached
on disk under /home/pablo/data/ipad-slam/clips/<id>/; later requests read the files.

Run (dl-server, from the repo root; stop with Ctrl-C):
    pixi run -e slam-rs-dev --frozen python packages/slam-rs/apple/host/clip_server.py --port 8790
"""

from __future__ import annotations

import json
import re
import sys
import threading
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import tyro

sys.path.insert(0, str(Path(__file__).parent))
from catalog_clip import CATALOG_URL, CLIPS_ROOT, ensure_clip  # noqa: E402

FILES = {"calib.json": "application/json", "clip.json": "application/json", "imu.csv": "text/csv", "gt.csv": "text/csv"}
ROUTE = re.compile(r"^/clip/(\d+)/(calib\.json|clip\.json|imu\.csv|gt\.csv|frames)$")


@dataclass(frozen=True, slots=True)
class Config:
    host: str = "0.0.0.0"
    port: int = 8790
    clips_root: Path = CLIPS_ROOT
    catalog_url: str = CATALOG_URL


class ClipStore:
    """Builds each clip once (one lock per id) and keeps its clip.json in memory."""

    def __init__(self, root: Path, catalog_url: str) -> None:
        self.root, self.catalog_url = root, catalog_url
        self._locks: dict[str, threading.Lock] = {}
        self._guard = threading.Lock()
        self._info: dict[str, dict] = {}

    def get(self, video_id: str) -> tuple[Path, dict]:
        with self._guard:
            lock = self._locks.setdefault(video_id, threading.Lock())
        with lock:
            if video_id not in self._info:
                d = ensure_clip(video_id, self.root, self.catalog_url)
                self._info[video_id] = json.loads((d / "clip.json").read_text())
        return self.root / video_id, self._info[video_id]


def make_handler(store: ClipStore) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _send(self, code: int, body: bytes, ctype: str, extra: dict[str, str] | None = None) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802 (http.server's name)
            url = urlparse(self.path)
            m = ROUTE.match(url.path)
            if m is None:
                self._send(404, b"not found\n", "text/plain")
                return
            video_id, what = m.groups()
            try:
                d, info = store.get(video_id)
            except ValueError as e:
                self._send(404, f"{e}\n".encode(), "text/plain")
                return
            if what in FILES:
                self._send(200, (d / what).read_bytes(), FILES[what])
                return
            q = parse_qs(url.query)
            try:
                start = int(q.get("start", ["0"])[0])
                count = int(q.get("count", ["1"])[0])
            except ValueError:
                self._send(400, b"start and count must be integers\n", "text/plain")
                return
            n = info["framesets"]
            if start < 0 or count < 1 or start >= n:
                self._send(416, f"frames [{start}, {start}+{count}) outside [0, {n})\n".encode(), "text/plain")
                return
            count = min(count, n - start)
            w, h = info["resolution_wh"][0]
            with open(d / "frames.u8", "rb") as f:
                f.seek(start * w * h)
                body = f.read(count * w * h)
            self._send(200, body, "application/octet-stream",
                       {"X-Frame-Width": str(w), "X-Frame-Height": str(h), "X-Frame-Start": str(start), "X-Frame-Count": str(count)})

    return Handler


def main(cfg: Config) -> None:
    server = ThreadingHTTPServer((cfg.host, cfg.port), make_handler(ClipStore(cfg.clips_root, cfg.catalog_url)))
    print(f"clip server on http://{cfg.host}:{cfg.port}/clip/<video_id>/...", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main(tyro.cli(Config))
