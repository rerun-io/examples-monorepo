"""Opt-in fast watermark and parallel still / ultrafast MP4 encoders."""

import io
import zipfile
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


@lru_cache(maxsize=8)
def _alpha(width: int, height: int) -> tuple[tuple[int, int, int, int], Image.Image]:
    from viewnext.watermark import OPACITY, _mask  # pyrefly: ignore[missing-import]

    box, cov = _mask(width, height)
    return box, Image.fromarray(np.rint(cov[..., 0] * (255 * OPACITY)).astype(np.uint8))


def watermark(image: Image.Image) -> Image.Image:
    box, alpha = _alpha(*image.size)
    out: Image.Image = image.convert("RGB")
    out.paste((255, 255, 255), box, alpha)
    return out


def encode_jpeg(image: Image.Image) -> bytes:
    with io.BytesIO() as buf:
        watermark(image).save(buf, format="JPEG", quality=94)
        return buf.getvalue()


def encode_stills(stills: Iterable[Image.Image], output_dir: Path, job_id: str, *, workers: int = 4, zip_name: str | None = None, file_prefix: str | None = None) -> list[str]:
    names: list[str] = []
    prefix: str = file_prefix if file_prefix is not None else f"{job_id}-"
    with ThreadPoolExecutor(max_workers=workers) as pool, zipfile.ZipFile(output_dir / (zip_name or f"{job_id}.zip"), "w") as arc:
        for i, data in enumerate(pool.map(encode_jpeg, stills)):
            name: str = f"{prefix}{i:02d}.jpg"
            (output_dir / name).write_bytes(data)
            arc.writestr(f"viewnext-view-{i + 1:02d}.jpg", data)
            names.append(name)
    return names


@lru_cache(maxsize=8)
def _alpha_numpy(width: int, height: int) -> tuple[tuple[int, int, int, int], np.ndarray, np.ndarray]:
    from viewnext.watermark import OPACITY, _mask  # pyrefly: ignore[missing-import]

    box, cov = _mask(width, height)
    a: np.ndarray = (cov[..., 0] * OPACITY).astype(np.float32)[..., None]
    return box, a, 1.0 - a


def watermark_array(image: Image.Image) -> np.ndarray:
    arr: np.ndarray = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
    (x0, y0, x1, y1), a, inv = _alpha_numpy(arr.shape[1], arr.shape[0])
    arr[y0:y1, x0:x1] = np.rint(arr[y0:y1, x0:x1] * inv + 255.0 * a).astype(np.uint8)
    return arr


def encode_mp4(frames: Iterable[Image.Image], path: Path, fps: int | float) -> None:
    import av

    frame_list: list[Image.Image] = list(frames)
    if not frame_list:
        return
    w, h = frame_list[0].size
    with ThreadPoolExecutor(max_workers=4) as pool:
        rgb_frames: list[np.ndarray] = list(pool.map(watermark_array, frame_list))
    codecs: tuple[tuple[str, dict[str, object]], ...] = (
        ("libx264", {"preset": "ultrafast", "crf": "18", "threads": "8"}),
        ("h264_nvenc", {"preset": "p1", "cq": "19"}),
    )
    for codec, opts in codecs:
        try:
            with av.open(str(path), mode="w") as container:
                stream: Any = container.add_stream(codec, rate=int(round(fps)))
                stream.width, stream.height, stream.pix_fmt, stream.options = w, h, "yuv420p", opts
                for rgb in rgb_frames:
                    for pkt in stream.encode(av.VideoFrame.from_ndarray(rgb, format="rgb24")):
                        container.mux(pkt)
                for pkt in stream.encode():
                    container.mux(pkt)
            return
        except Exception:
            if codec == "h264_nvenc":
                raise


def install_fast_postprocess(app: object) -> None:
    app.watermark = watermark  # type: ignore[attr-defined]
    app._fast_encode_stills = encode_stills  # type: ignore[attr-defined]
    app._fast_encode_mp4 = encode_mp4  # type: ignore[attr-defined]
