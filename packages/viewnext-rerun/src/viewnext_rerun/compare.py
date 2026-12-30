"""Compare a run's views or video frames against a reference run (PSNR, SSIM, LPIPS + contact sheet)."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from jaxtyping import Float64, UInt8
from PIL import Image

FRAME_PATTERN, SHEET_FRAMES = "frame-*.png", (0, 24, 48)


@dataclass(frozen=True, slots=True)
class ViewPair:
    name: str
    ours: Path
    ref: Path


@dataclass(frozen=True, slots=True)
class ViewScore:
    name: str
    lpips: float
    ssim: float
    psnr: float


@dataclass(frozen=True, slots=True)
class Summary:
    views: int
    lpips_mean: float
    lpips_worst: float
    ssim_mean: float
    ssim_worst: float
    psnr_mean: float
    psnr_worst: float


def pair_views(ours: Path, ref: Path, pattern: str = "view-*.jpg") -> list[ViewPair]:
    mine, theirs = {p.name for p in ours.glob(pattern)}, {p.name for p in ref.glob(pattern)}
    if mine != theirs or not mine:
        raise ValueError(f"views differ: only ours {sorted(mine - theirs)}, only reference {sorted(theirs - mine)}")
    return [ViewPair(name, ours / name, ref / name) for name in sorted(mine)]


def aggregate(scores: list[ViewScore]) -> Summary:
    lp, ss, ps = [s.lpips for s in scores], [s.ssim for s in scores], [s.psnr for s in scores]
    return Summary(len(scores), float(np.mean(lp)), max(lp), float(np.mean(ss)), min(ss), float(np.mean(ps)), min(ps))


def _rgb(path: Path) -> UInt8[np.ndarray, "h w 3"]:
    with Image.open(path) as img:
        return np.asarray(img.convert("RGB"))


def contact_sheet(pairs: list[ViewPair], tile_width: int = 320, gain: int = 4) -> Image.Image:
    tiles: list[list[Image.Image]] = [[], [], []]
    for pair in pairs:
        ref, ours = _rgb(pair.ref), _rgb(pair.ours)
        diff = np.clip(np.abs(ref.astype(np.int16) - ours.astype(np.int16)) * gain, 0, 255).astype(np.uint8)
        h = round(ref.shape[0] * tile_width / ref.shape[1])
        for row, arr in zip(tiles, (ref, ours, diff), strict=True):
            row.append(Image.fromarray(arr).resize((tile_width, h), Image.Resampling.BILINEAR))
    h = tiles[0][0].size[1]
    sheet = Image.new("RGB", (tile_width * len(pairs), 3 * h))
    for r, row in enumerate(tiles):
        for c, tile in enumerate(row):
            sheet.paste(tile, (c * tile_width, r * h))
    return sheet


def frame_picks(count: int, picks: tuple[int, ...] = SHEET_FRAMES) -> list[int]:
    return sorted({min(i, count - 1) for i in picks})


def temporal_curve(frames: list[UInt8[np.ndarray, "h w 3"]]) -> Float64[np.ndarray, "t"]:
    return np.array(
        [np.abs(frames[i + 1].astype(np.float32) - frames[i].astype(np.float32)).mean() for i in range(len(frames) - 1)],
        dtype=np.float64,
    )


def read_frames(video: Path) -> list[UInt8[np.ndarray, "h w 3"]]:
    import imageio.v3 as iio

    return list(iio.imread(video, plugin="pyav"))


def write_frames(frames: list[UInt8[np.ndarray, "h w 3"]], folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for i, frame in enumerate(frames):
        Image.fromarray(frame).save(folder / f"frame-{i:02d}.png")


def score(pairs: list[ViewPair], device: str = "cuda") -> list[ViewScore]:
    from typing import Any

    import torch
    from torchmetrics.functional.image import peak_signal_noise_ratio, structural_similarity_index_measure
    from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

    dev = "cpu" if (device == "cuda" and not torch.cuda.is_available()) else device
    lpips_m = LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True).to(dev)
    with torch.no_grad():
        scores: list[ViewScore] = []
        for p in pairs:
            o = torch.from_numpy(_rgb(p.ours).copy()).permute(2, 0, 1)[None].float().div(255).to(dev)
            r = torch.from_numpy(_rgb(p.ref).copy()).permute(2, 0, 1)[None].float().div(255).to(dev)
            ssim_val: Any = structural_similarity_index_measure(o, r, data_range=1.0)
            scores.append(ViewScore(p.name, float(lpips_m(o, r)), float(ssim_val), float(peak_signal_noise_ratio(o, r, data_range=1.0))))
        return scores


def run_compare(ours: Path, ref: Path, out: Path, sheet: Path | None = None, tile_width: int = 320, video: bool = False) -> None:
    out.mkdir(parents=True, exist_ok=True)
    extra: dict[str, object] = {}
    if video:
        ours_f, ref_f = read_frames(ours / "video.mp4"), read_frames(ref / "video.mp4")
        if len(ours_f) != len(ref_f):
            raise ValueError(f"frame counts differ: ours {len(ours_f)}, reference {len(ref_f)}")
        write_frames(ours_f, out / "frames-ours")
        write_frames(ref_f, out / "frames-ref")
        pairs = pair_views(out / "frames-ours", out / "frames-ref", pattern=FRAME_PATTERN)
        oc, rc = temporal_curve(ours_f), temporal_curve(ref_f)
        extra = {"temporal": {"ours": oc.round(3).tolist(), "ref": rc.round(3).tolist(), "max_gap": float(np.abs(oc - rc).max())}}
        sheet_pairs = [pairs[i] for i in frame_picks(len(pairs))]
    else:
        pairs = sheet_pairs = pair_views(ours, ref)
    scores = score(pairs)
    summary = aggregate(scores)
    (out / "metrics.json").write_text(json.dumps({"ours": str(ours), "ref": str(ref), "summary": asdict(summary), **extra, "views": [asdict(s) for s in scores]}, indent=1))
    image = contact_sheet(sheet_pairs, tile_width=tile_width)
    image.save(out / "contact-sheet.jpg", quality=85)
    if sheet is not None:
        sheet.parent.mkdir(parents=True, exist_ok=True)
        image.save(sheet, quality=80)
    print(json.dumps(asdict(summary)), flush=True)

