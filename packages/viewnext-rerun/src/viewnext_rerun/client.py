"""Render studio templates through the running app's HTTP API."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import requests

from viewnext_rerun.studio import DEFAULT_PORT, Mode, StudioRequest, space_dir, studio_request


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


def template_names() -> list[str]:
    return sorted(p.name.removesuffix(".pctool.json") for p in templates_dir().glob("*.pctool.json"))


def upload(base: str, blob: bytes, name: str) -> str:
    response = requests.post(f"{base}/v1/uploads", files={"file": (name, blob)}, timeout=120)
    response.raise_for_status()
    return response.json()["url"]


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
            fields = {k: int(v.split()[0]) for line in Path("/proc/meminfo").read_text().splitlines() for k, v in [line.split(":", 1)]}
            self.total_kib, avail = fields["MemTotal"], fields["MemAvailable"]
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
            self.peak_mib = smi_peak_mib(self._process.communicate(timeout=10)[0])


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
    for i, img in enumerate(job.get("images", [])):
        (out / f"view-{i:02d}.jpg").write_bytes(requests.get(base + img["url"], timeout=120).content)
    if job.get("video"):
        (out / "video.mp4").write_bytes(requests.get(base + job["video"]["url"], timeout=600).content)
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


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    opts: list[tuple[tuple[str, ...], dict[str, Any]]] = [(("--url",), {"default": f"http://127.0.0.1:{os.environ.get('VIEWNEXT_PORT', DEFAULT_PORT)}"}), (("--examples",), {"action": "store_true", "help": f"the example set: {[e.name for e in EXAMPLES]}"}), (("--only",), {"action": "append", "default": []}), (("--template",), {"action": "append", "default": []}), (("--all-templates",), {"action": "store_true"}), (("--mode",), {"choices": ["image", "video"], "default": "image"}), (("--resolution",), {"choices": ["480p", "768p"], "default": "480p"}), (("--count", "--views"), {"type": int, "default": None}), (("--prompt",), {"default": None}), (("--seed",), {"type": int, "default": 0}), (("--fresh-caption",), {"action": "store_true"}), (("--out",), {"type": Path, "default": Path(os.environ.get("VIEWNEXT_DATA", "outputs"))}), (("--timeout",), {"type": float, "default": 1800.0})]
    for args_k, kw in opts:
        p.add_argument(*args_k, **kw)
    args = p.parse_args()
    if args.examples:
        runs = [e for e in EXAMPLES if not args.only or e.name in args.only]
    else:
        if not (names := template_names() if args.all_templates else args.template):
            p.error(f"pass --examples, or name a --template (one of {template_names()}), or --all-templates")
        runs = [Example(f"client/{n}-{args.mode}-{args.resolution}{'-fresh' if args.fresh_caption else ''}", n, args.mode, args.count, args.resolution, args.fresh_caption) for n in names]
    sys.exit(1 if sum(render(args.url.rstrip("/"), ex, args.out / ex.name, args.seed, args.prompt, args.timeout)["status"] != "COMPLETED" for ex in runs) else 0)


if __name__ == "__main__":
    main()
