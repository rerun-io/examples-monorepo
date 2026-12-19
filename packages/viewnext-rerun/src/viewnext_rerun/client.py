"""Render studio templates through the running app's HTTP API."""

import json
import shutil
import subprocess
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import requests

from viewnext_rerun.studio import Mode, StudioRequest, space_dir, studio_request


@dataclass(frozen=True, slots=True)
class Example:
    name: str
    template: str
    mode: Mode
    count: int | None
    resolution: str = "480p"
    fresh_caption: bool = False


EXAMPLES: tuple[Example, ...] = (
    Example("single-photo-image", "courtyard-athens", "image", 8),
    Example("single-photo-video", "courtyard-athens", "video", 49),
    Example("sparse-multi-photo-image", "church-nave", "image", 8),
    Example("caption-path-image", "library-asikkala", "image", 8, fresh_caption=True),
)


def templates_dir() -> Path:
    return space_dir() / "studio" / "templates"


def upload(base: str, blob: bytes, name: str) -> str:
    response = requests.post(f"{base}/v1/uploads", files={"file": (name, blob)}, timeout=120)
    response.raise_for_status()
    return response.json()["url"]


def download(url: str, timeout_s: float) -> bytes:
    response = requests.get(url, timeout=timeout_s)
    response.raise_for_status()
    return response.content


def fresh(blob: bytes, nonce: str) -> bytes:
    return blob + b"\0viewnext-local fresh caption " + nonce.encode()


class MemorySampler:
    def __init__(self) -> None:
        self.min_available_kib: int | None = None
        self.total_kib: int = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            total: int | None = None
            avail: int | None = None
            for line in Path("/proc/meminfo").read_text().splitlines():
                if line.startswith("MemTotal:"):
                    total = int(line.split()[1])
                elif line.startswith("MemAvailable:"):
                    avail = int(line.split()[1])
                if total is not None and avail is not None:
                    break
            if total is not None and avail is not None:
                self.total_kib = total
                self.min_available_kib = avail if self.min_available_kib is None else min(self.min_available_kib, avail)
            self._stop.wait(1.0)

    def __enter__(self) -> "MemorySampler":
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._stop.set()
        self._thread.join()

    def summary(self) -> dict[str, float]:
        gib, low = 1024**2, self.min_available_kib or 0
        return {"min_mem_available_gib": round(low / gib, 1), "peak_used_gib": round((self.total_kib - low) / gib, 1), "mem_total_gib": round(self.total_kib / gib, 1)}


def smi_peak_mib(output: str) -> int | None:
    samples: list[int] = [int(line) for line in output.split() if line.isdigit()]
    return max(samples) if samples else None


class GpuSampler:
    def __init__(self) -> None:
        self.peak_mib: int | None = None
        self._process: subprocess.Popen[str] | None = None

    def __enter__(self) -> "GpuSampler":
        if (smi := shutil.which("nvidia-smi")) is not None:
            self._process = subprocess.Popen([smi, "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-lms", "200"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        return self

    def __exit__(self, *_: object) -> None:
        if self._process is not None:
            self._process.terminate()
            try:
                stdout = self._process.communicate(timeout=10)[0]
            except subprocess.TimeoutExpired:
                self._process.kill()
                stdout = self._process.communicate()[0]
            self.peak_mib = smi_peak_mib(stdout)


def render(base: str, example: Example, out: Path, seed: int, prompt: str | None, timeout_s: float) -> dict[str, Any]:
    req: StudioRequest = studio_request(json.loads((templates_dir() / f"{example.template}.pctool.json").read_text()), mode=example.mode, count=example.count)
    nonce: str = str(time.time_ns())
    blobs: list[bytes] = [fresh(b, nonce) for b in req.images] if example.fresh_caption else req.images
    started: float = time.time()
    with MemorySampler() as mem, GpuSampler() as gpu:
        urls = [upload(base, blob, f"{i:02d}.jpg") for i, blob in enumerate(blobs)]
        body = {"mode": example.mode, "image_url": urls[0], "extra_image_urls": urls[1:], "cameras_json_url": upload(base, json.dumps(req.cameras).encode(), "cameras.json"), "prompt": prompt, "resolution": example.resolution, "aspect_ratio": req.aspect_ratio, "seed": seed}
        if "request_id" not in (job := requests.post(f"{base}/v1/generate", json=body, timeout=60).json()):
            raise RuntimeError(f"/v1/generate refused the request: {job}")
        print(f"{example.name}: request {job['request_id']} ({example.template}, {len(urls)} photos, {example.mode} {len(req.cameras['targets']['path']['c2w'])}, {example.resolution}{', fresh caption' if example.fresh_caption else ''})", flush=True)
        phase: str | None = None
        while job["status"] == "IN_PROGRESS":
            if time.time() - started > timeout_s:
                raise TimeoutError(f"{example.name}: no result after {timeout_s:.0f} s (phase {job.get('phase')})")
            time.sleep(0.05)
            job = requests.get(f"{base}/v1/requests/{job['request_id']}", timeout=60).json()
            if (new_phase := job.get("phase")) != phase:
                phase = new_phase
                print(f"  {time.time() - started:6.1f} s  {phase}", flush=True)
    wall = time.time() - started
    out.mkdir(parents=True, exist_ok=True)
    # A shorter run into the same folder must not leave views of the earlier one behind.
    for stale in out.glob("view-*.jpg"):
        stale.unlink()
    for i, img in enumerate(job.get("images", [])):
        (out / f"view-{i:02d}.jpg").write_bytes(download(base + img["url"], 120.0))
    if job.get("video"):
        (out / "video.mp4").write_bytes(download(base + job["video"]["url"], 600.0))
    for i, b in enumerate(req.images):
        (out / f"input-{i:02d}.jpg").write_bytes(b)
    (out / "cameras.json").write_text(json.dumps(req.cameras, indent=1))
    summary = {"example": asdict(example), "request_id": job["request_id"], "status": job["status"], "wall_s": round(wall, 1), **mem.summary(), "gpu_used_peak_mib": gpu.peak_mib, "timings": job.get("timings"), "prompt": job.get("prompt"), "error": job.get("error")}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    (out / "request.json").write_text(json.dumps({"body": body, "result": job}, indent=1))
    print(f"{example.name}: {job['status']} in {wall:.0f} s, MemAvailable low {summary['min_mem_available_gib']} GiB -> {out}", flush=True)
    if job["status"] == "FAILED":
        print(f"  error: {job.get('error')}", flush=True)
    return job
