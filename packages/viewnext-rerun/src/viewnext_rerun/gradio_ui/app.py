"""Gradio + Rerun UI calling the ViewNeXt HTTP generation service."""

import json
import os
import shutil
import subprocess
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import gradio as gr
import requests
import rerun as rr
from gradio_rerun import Rerun

from viewnext_rerun.client import template_names, templates_dir, upload
from viewnext_rerun.rerun_log import log_run
from viewnext_rerun.studio import DEFAULT_PORT, Mode, StudioRequest, studio_request

APPLICATION_ID: str = "viewnext-rerun"
POLL_INTERVAL_S: float = 0.25


def optimize_rrd(raw_rrd: Path, out_rrd: Path) -> Path:
    """Compact ``raw_rrd`` with ``rerun rrd optimize`` when the CLI supports it."""
    if shutil.which("rerun") is not None:
        proc: subprocess.CompletedProcess[str] = subprocess.run(
            ["rerun", "rrd", "optimize", str(raw_rrd), "-o", str(out_rrd)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and out_rrd.is_file():
            raw_rrd.unlink(missing_ok=True)
            return out_rrd
    raw_rrd.replace(out_rrd)
    return out_rrd


def stream_template_run(
    service_url: str,
    runs_dir: Path,
    template: str,
    mode: Mode,
    count: int,
    resolution: str,
    seed: int,
    prompt: str,
) -> Iterator[tuple[bytes, str, str | None, str]]:
    """Submit a template render job to ``service_url`` and stream Rerun bytes on completion."""
    base: str = service_url.rstrip("/")
    runs_dir.mkdir(parents=True, exist_ok=True)
    run_id: str = f"{template}-{mode}-{int(time.time())}"
    out_dir: Path = runs_dir / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    prompt_val: str | None = prompt.strip() or None
    log_lines: list[str] = []

    try:
        tpl_path: Path = templates_dir() / f"{template}.pctool.json"
        req: StudioRequest = studio_request(json.loads(tpl_path.read_text()), mode=mode, count=int(count))
        t0: float = time.perf_counter()
        log_lines.append(f"Submitting {template} ({mode}, {resolution}) to {base}")
        yield b"", f"Uploading conditioning inputs ({len(req.images)} views)...", None, "\n".join(log_lines)

        urls: list[str] = [upload(base, blob, f"{i:02d}.jpg") for i, blob in enumerate(req.images)]
        cam_url: str = upload(base, json.dumps(req.cameras).encode(), "cameras.json")
        body: dict[str, Any] = {
            "mode": mode,
            "image_url": urls[0],
            "extra_image_urls": urls[1:],
            "cameras_json_url": cam_url,
            "prompt": prompt_val,
            "resolution": resolution,
            "aspect_ratio": req.aspect_ratio,
            "seed": int(seed),
        }
        job: dict[str, Any] = requests.post(f"{base}/v1/generate", json=body, timeout=60).json()
        if "request_id" not in job:
            raise RuntimeError(f"/v1/generate refused request: {job}")

        req_id: str = str(job["request_id"])
        last_phase: str | None = None
        while job.get("status") == "IN_PROGRESS":
            phase: str | None = job.get("phase")
            if phase != last_phase:
                last_phase = phase
                log_lines.append(f"{time.perf_counter() - t0:6.1f} s  {phase}")
            yield b"", f"Running `{req_id}`: {phase or 'starting'} ({time.perf_counter() - t0:.0f} s)", None, "\n".join(log_lines)
            time.sleep(POLL_INTERVAL_S)
            job = requests.get(f"{base}/v1/requests/{req_id}", timeout=60).json()

        if job.get("status") != "COMPLETED":
            raise RuntimeError(f"Generation failed ({job.get('status')}): {job.get('error')}")

        for idx, img in enumerate(job.get("images", [])):
            (out_dir / f"view-{idx:02d}.jpg").write_bytes(requests.get(base + img["url"], timeout=120).content)
        if job.get("video"):
            (out_dir / "video.mp4").write_bytes(requests.get(base + job["video"]["url"], timeout=600).content)
        for idx, img_bytes in enumerate(req.images):
            (out_dir / f"input-{idx:02d}.jpg").write_bytes(img_bytes)
        (out_dir / "cameras.json").write_text(json.dumps(req.cameras, indent=1))

        rec: rr.RecordingStream = rr.RecordingStream(application_id=APPLICATION_ID, recording_id=run_id)
        stream: rr.BinaryStream = rec.binary_stream()
        raw_rrd: Path = out_dir / "raw.rrd"
        final_rrd: Path = out_dir / f"{run_id}.rrd"
        rec.set_sinks(stream, rr.FileSink(str(raw_rrd)))
        logged: int = log_run(out_dir, mode=mode, prompt=job.get("prompt"), recording=rec)
        data: bytes = stream.read() or b""
        optimize_rrd(raw_rrd, final_rrd)
        wall_s: float = time.perf_counter() - t0
        log_lines.append(f"Completed in {wall_s:.1f} s ({logged} items logged to {final_rrd.name})")
        yield data, f"Done in {wall_s:.1f} s ({logged} {'frames' if mode == 'video' else 'views'}).", str(final_rrd), "\n".join(log_lines)
    except Exception as exc:
        log_lines.append(f"ERROR: {exc}")
        yield b"", f"**Error:** `{exc}`", None, "\n".join(log_lines)


def build(*, service_url: str | None = None, out_dir: Path | None = None) -> gr.Blocks:
    """Build the Gradio + Rerun ViewNeXt web application.

    Args:
        service_url: Base URL of the running ViewNeXt inference server.
        out_dir: Output root for generated media and ``.rrd`` recordings.

    Returns:
        Configured Gradio ``Blocks`` UI.
    """
    url: str = service_url or f"http://127.0.0.1:{os.environ.get('VIEWNEXT_PORT', DEFAULT_PORT)}"
    runs_dir: Path = out_dir if out_dir is not None else (Path(os.environ.get("VIEWNEXT_DATA", "data/outputs")) / "gradio")
    templates: list[str] = template_names()
    default_tpl: str | None = templates[0] if templates else None

    with gr.Blocks(title="Rerun x ViewNeXt") as demo:
        gr.Markdown("# ViewNeXt × Rerun\nGenerate novel views or camera flythroughs and inspect 3D camera frustums + video in Rerun.")
        with gr.Row():
            with gr.Column(scale=1, min_width=340):
                template: gr.Dropdown = gr.Dropdown(label="Studio Template", choices=templates, value=default_tpl)
                mode: gr.Radio = gr.Radio(label="Mode", choices=["image", "video"], value="image")
                count: gr.Slider = gr.Slider(label="Views / Video Frames", minimum=6, maximum=145, step=1, value=8)
                resolution: gr.Radio = gr.Radio(label="Resolution", choices=["480p", "768p"], value="480p")
                seed: gr.Number = gr.Number(label="Seed", value=0, precision=0)
                prompt: gr.Textbox = gr.Textbox(label="Prompt override (optional)", lines=2, placeholder="Leave empty to auto-caption with Gemma 4 E4B")
                run_btn: gr.Button = gr.Button("Generate", variant="primary")
                status: gr.Markdown = gr.Markdown("Ready.")
                rrd_file: gr.File = gr.File(label="Download .rrd Recording", interactive=False)
                run_log: gr.Textbox = gr.Textbox(label="Log", lines=8, max_lines=12, interactive=False)
            with gr.Column(scale=3):
                viewer: Rerun = Rerun(
                    streaming=True,
                    panel_states={"time": "collapsed", "blueprint": "hidden", "selection": "hidden"},
                    height=700,
                )

        def _on_run(tpl: str, m: str, c: float, res: str, s: float, p: str) -> Iterator[tuple[bytes, str, str | None, str]]:
            mode_lit: Mode = "video" if m == "video" else "image"
            yield from stream_template_run(url, runs_dir, tpl, mode_lit, int(c), res, int(s), p)

        run_btn.click(
            _on_run,
            inputs=[template, mode, count, resolution, seed, prompt],
            outputs=[viewer, status, rrd_file, run_log],
        )
    return demo


def launch(demo: gr.Blocks, *, server_name: str = "127.0.0.1", server_port: int = 7872, share: bool = False) -> None:
    """Launch the ViewNeXt Gradio + Rerun Blocks app."""
    demo.queue(max_size=2, default_concurrency_limit=1)
    demo.launch(server_name=server_name, server_port=server_port, share=share, show_error=True)
