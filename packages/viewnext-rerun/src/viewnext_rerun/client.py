"""Render studio templates through the running app's HTTP API."""

import contextlib
import json
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import requests
from serde import from_dict
from serde.json import from_json, to_json

from viewnext_rerun.lift_blob import Lift, unpack_lifts
from viewnext_rerun.project import Project, image_media_type, made_by, project_from_photos, with_new_geometry
from viewnext_rerun.records import CamerasPayload, GenerateResult, RenderSummary, TargetPath
from viewnext_rerun.studio import ASPECTS, Mode, StudioRequest, photo_bytes, space_dir, studio_request
from viewnext_rerun.watchdog import meminfo_kib

POLL_INTERVAL_S: float = 0.25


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


def upload(http: requests.Session, base: str, blob: bytes, name: str) -> str:
    response = http.post(f"{base}/v1/uploads", files={"file": (name, blob)}, timeout=120)
    response.raise_for_status()
    return response.json()["url"]


def download(http: requests.Session, url: str, timeout_s: float) -> bytes:
    response = http.get(url, timeout=timeout_s)
    response.raise_for_status()
    return response.content


def job_view(response: requests.Response) -> GenerateResult:
    response.raise_for_status()
    return from_dict(GenerateResult, response.json())


def fresh(blob: bytes, nonce: str) -> bytes:
    return blob + b"\0viewnext-local fresh caption " + nonce.encode()


class MemorySampler:
    def __init__(self) -> None:
        self.min_available_kib: int | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            avail: int = meminfo_kib(Path("/proc/meminfo").read_text(), "MemAvailable")
            self.min_available_kib = avail if self.min_available_kib is None else min(self.min_available_kib, avail)
            self._stop.wait(1.0)

    def __enter__(self) -> "MemorySampler":
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._stop.set()
        self._thread.join()

    def min_available_gib(self) -> float | None:
        return None if self.min_available_kib is None else round(self.min_available_kib / 1024**2, 1)


def smi_peak_mib(output: str) -> int | None:
    samples: list[int] = [int(line) for line in output.split() if line.isdigit()]
    return max(samples) if samples else None


class GpuSampler:
    def __init__(self) -> None:
        self.peak_mib: int | None = None
        self._process: subprocess.Popen[str] | None = None

    def __enter__(self) -> "GpuSampler":
        if (smi := shutil.which("nvidia-smi")) is not None:
            query: list[str] = [smi, "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-lms", "200"]
            self._process = subprocess.Popen(query, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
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


def lift_photos(base: str, names: list[str], photos: list[bytes], geometry: str | None) -> list[Lift]:
    """Solve several photos with the running service; `geometry=None` takes the service's default model.

    Raises:
        RuntimeError: With the service's own message when the model fails.
    """
    files = [("images", (name, photo)) for name, photo in zip(names, photos, strict=True)]
    with requests.Session() as http:
        response = http.post(f"{base}/studio/api/lift_multi", files=files, data={"geometry": geometry} if geometry else {}, timeout=600)
    if response.status_code != 200:
        try:
            detail: str = response.json()["detail"]
        except (requests.JSONDecodeError, KeyError):
            detail = f"HTTP {response.status_code}"
        raise RuntimeError(f"no geometry for the {len(photos)} photos: {detail}")
    return unpack_lifts(response.content)


def template_project(template: str) -> Project:
    return json.loads((templates_dir() / f"{template}.pctool.json").read_text())


def photos_project(base: str, photos: list[Path], geometry: str | None) -> Project:
    """A scene from photo files, with a camera path through the photos."""
    names: list[str] = [photo.name for photo in photos]
    blobs: list[bytes] = [photo.read_bytes() for photo in photos]
    for photo, blob in zip(photos, blobs, strict=True):
        try:
            image_media_type(blob)
        except ValueError as error:
            raise ValueError(f"{photo}: {error}") from error
    return project_from_photos(names, blobs, lift_photos(base, names, blobs, geometry))


def recomputed_project(base: str, project: Project, geometry: str) -> Project:
    """The project with its photos solved again by `geometry`; its path stays, because every model's scene is in metres."""
    placed = [view for view in project["views"] if made_by(view) is not None]
    if len(placed) < 2:
        raise ValueError("this template starts from one photo, which uses MoGe-2 alone: a geometry model changes nothing there")
    return with_new_geometry(project, lift_photos(base, [view["name"] for view in placed], [photo_bytes(view) for view in placed], geometry))


def render(base: str, example: Example, out: Path, seed: int, prompt: str | None, timeout_s: float, *, sample_memory: bool = False, project: Project | None = None) -> GenerateResult:
    """Render `example` and save its views or video, inputs, `cameras.json` and `summary.json` in `out`.

    `sample_memory` also records the host MemAvailable low and the GPU memory peak (for benchmarks).
    `project` replaces the example's template, and is saved as `scene.viewnext.json`, which the studio opens.
    """
    scene: Project = template_project(example.template) if project is None else project
    req: StudioRequest = studio_request(scene, mode=example.mode, count=example.count)
    geometry: str | None = next((name for view in scene["views"] if (name := made_by(view)) is not None), None)
    job: GenerateResult = render_request(base, example, req, out, seed, prompt, timeout_s, sample_memory=sample_memory, geometry=geometry)
    if project is not None:
        (out / "scene.viewnext.json").write_text(json.dumps(project))
    return job


def save_request(folder: Path, req: StudioRequest) -> None:
    """Save a request: `cameras.json` and one `input-NN.jpg` per input camera, whatever the photos' format is."""
    folder.mkdir(parents=True, exist_ok=True)
    for i, blob in enumerate(req.images):
        (folder / f"input-{i:02d}.jpg").write_bytes(blob)
    (folder / "cameras.json").write_text(to_json(req.cameras))


def read_request(folder: Path) -> StudioRequest:
    """The request that `save_request` left in `folder`."""
    cameras: CamerasPayload = from_json(CamerasPayload, (folder / "cameras.json").read_text())
    path: TargetPath = cameras.targets.path
    # The model's own canvas may be named instead of the studio's size: 1376x768 for 16:9.
    aspect: str | None = next((name for name, (width, height) in ASPECTS.items() if abs(path.width / path.height / (width / height) - 1.0) < 0.01), None)
    if aspect is None:
        raise ValueError(f"{folder}: the target cameras are {path.width}x{path.height}, not one of the studio's shapes {sorted(ASPECTS)}")
    return StudioRequest([(folder / f"input-{i:02d}.jpg").read_bytes() for i in range(len(cameras.inputs))], cameras, aspect)


def render_request(
    base: str, example: Example, req: StudioRequest, out: Path, seed: int, prompt: str | None, timeout_s: float, *, sample_memory: bool = False, geometry: str | None = None
) -> GenerateResult:
    """Render `req` and save the same files as `render`; `example` gives the mode, the resolution and the names, and `geometry` only goes in the summary."""
    nonce: str = str(time.time_ns())
    blobs: list[bytes] = [fresh(b, nonce) for b in req.images] if example.fresh_caption else req.images
    started: float = time.time()
    mem: MemorySampler | None = MemorySampler() if sample_memory else None
    gpu: GpuSampler | None = GpuSampler() if sample_memory else None
    with requests.Session() as http, mem or contextlib.nullcontext(), gpu or contextlib.nullcontext():
        urls: list[str] = [upload(http, base, blob, f"{i:02d}.jpg") for i, blob in enumerate(blobs)]
        body = {
            "mode": example.mode, "image_url": urls[0], "extra_image_urls": urls[1:], "cameras_json_url": upload(http, base, to_json(req.cameras).encode(), "cameras.json"),
            "prompt": prompt, "resolution": example.resolution, "aspect_ratio": req.aspect_ratio, "seed": seed,
        }
        job: GenerateResult = job_view(http.post(f"{base}/v1/generate", json=body, timeout=60))
        caption_note: str = ", fresh caption" if example.fresh_caption else ""
        targets: int = len(req.cameras.targets.path.c2w)
        print(f"{example.name}: request {job.request_id} ({example.template}, {len(urls)} photos, {example.mode} {targets}, {example.resolution}{caption_note})", flush=True)
        phase: str | None = None
        while job.status == "IN_PROGRESS":
            if time.time() - started > timeout_s:
                raise TimeoutError(f"{example.name}: no result after {timeout_s:.0f} s (phase {job.phase})")
            time.sleep(POLL_INTERVAL_S)
            job = job_view(http.get(f"{base}/v1/requests/{job.request_id}", timeout=60))
            if job.phase != phase:
                phase = job.phase
                print(f"  {time.time() - started:6.1f} s  {phase}", flush=True)
        wall: float = time.time() - started
        out.mkdir(parents=True, exist_ok=True)
        # A shorter run into the same folder must not leave views of the earlier one behind.
        for stale in out.glob("view-*.jpg"):
            stale.unlink()
        for i, img in enumerate(job.images):
            (out / f"view-{i:02d}.jpg").write_bytes(download(http, base + img.url, 120.0))
        if job.video is not None:
            (out / "video.mp4").write_bytes(download(http, base + job.video.url, 600.0))
    save_request(out, req)
    summary = RenderSummary(
        example=example.name, template=example.template, mode=example.mode, resolution=example.resolution, request_id=job.request_id,
        status=job.status, wall_s=round(wall, 1), prompt=job.prompt, error=job.error, timings=job.timings,
        geometry=geometry,
        min_mem_available_gib=None if mem is None else mem.min_available_gib(), gpu_used_peak_mib=None if gpu is None else gpu.peak_mib,
    )
    (out / "summary.json").write_text(to_json(summary))
    print(f"{example.name}: {job.status} in {wall:.0f} s -> {out}", flush=True)
    if job.status == "FAILED":
        print(f"  error: {job.error}", flush=True)
    return job
