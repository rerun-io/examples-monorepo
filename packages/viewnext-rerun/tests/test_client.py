"""Tests for ViewNeXt HTTP client rendering and Rerun API runner (mocked server)."""

import base64
import io
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import requests
from PIL import Image
from serde.json import from_json
from simplecv.rerun_log_utils import RerunTyroConfig

from viewnext_rerun import client
from viewnext_rerun.apis.run import Config as RunConfig
from viewnext_rerun.apis.run import main as run_main
from viewnext_rerun.records import CameraInput, CamerasPayload, CameraTargets, RenderSummary, TargetPath
from viewnext_rerun.studio import StudioRequest


def _response(*, json_data: Any = None, content: bytes = b"", status: int = 200) -> requests.Response:
    response = requests.Response()
    response.status_code, response.url = status, "http://test"
    response._content = json.dumps(json_data).encode() if json_data is not None else content
    return response


def test_examples_match_four_benchmarks() -> None:
    names = [ex.name for ex in client.EXAMPLES]
    assert names == ["single-photo-image", "single-photo-video", "sparse-multi-photo-image", "caption-path-image"]
    assert client.smi_peak_mib("24100\n24500\n") == 24500


def _serve_tiny_template(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, download_status: int = 200, generate_status: int = 200) -> None:
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (10, 20, 30)).save(buf, format="JPEG")
    jpg_bytes: bytes = buf.getvalue()
    eye: list[float] = np.eye(4, dtype=float).T.reshape(-1).tolist()
    k: list[list[float]] = [[320.0, 0.0, 32.0], [0.0, 320.0, 32.0], [0.0, 0.0, 1.0]]
    tpl_dir = tmp_path / "templates"
    tpl_dir.mkdir()
    (tpl_dir / "tiny.pctool.json").write_text(
        json.dumps(
            {
                "settings": {"aspect": "1:1", "frames": 24},
                "views": [
                    {
                        "name": "cam0",
                        "c2w": eye,
                        "header": {"K": k, "width": 64, "height": 64},
                        "dataURL": "data:image/jpeg;base64," + base64.b64encode(jpg_bytes).decode(),
                    }
                ],
                "keys": [{"position": [0.0, 0.0, 0.0], "quaternion": [0.0, 0.0, 0.0, 1.0], "fov": 60.0} for _ in range(6)],
            }
        )
    )
    monkeypatch.setattr(client, "templates_dir", lambda: tpl_dir)

    uploads: list[str] = []

    class FakeSession(requests.Session):
        def post(self, url: str | bytes, *_args: Any, **_kw: Any) -> requests.Response:  # pyrefly: ignore[bad-override]
            if str(url).endswith("/v1/uploads"):
                uploads.append(f"/v1/files/{len(uploads):032x}.dat")
                return _response(json_data={"url": uploads[-1]})
            return _response(json_data={"request_id": "req-1", "status": "IN_PROGRESS", "phase": "queued"}, status=generate_status)

        def get(self, url: str | bytes, *_args: Any, **_kw: Any) -> requests.Response:  # pyrefly: ignore[bad-override]
            if str(url).endswith("/v1/requests/req-1"):
                return _response(
                    json_data={
                        "request_id": "req-1",
                        "status": "COMPLETED",
                        "prompt": "tiny brick wall",
                        "images": [{"url": f"/v1/outputs/out-{i}.jpg", "content_type": "image/jpeg"} for i in range(6)],
                        "archive": {"url": "/v1/outputs/req-1.zip", "content_type": "application/zip"},
                        "timings": {"total_s": 1.2, "profile": {"vae_decode_s": 0.3}},
                    }
                )
            return _response(content=jpg_bytes if download_status < 400 else b"Internal Server Error", status=download_status)

    monkeypatch.setattr(client.requests, "Session", FakeSession)
    monkeypatch.setattr(client, "POLL_INTERVAL_S", 0.0)


def test_render_and_api_run_with_mocked_http(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _serve_tiny_template(tmp_path, monkeypatch)
    out_dir = tmp_path / "render_out"
    rrd_path = tmp_path / "smoke.rrd"
    cfg = RunConfig(
        rr_config=RerunTyroConfig(headless=True, save=rrd_path, application_id="viewnext-test"),
        template="tiny",
        mode="image",
        count=6,
        out=out_dir,
    )
    result_dir = run_main(cfg)
    assert result_dir == out_dir
    assert (out_dir / "view-05.jpg").is_file()
    summary: RenderSummary = from_json(RenderSummary, (out_dir / "summary.json").read_text())
    assert (summary.request_id, summary.status, summary.prompt) == ("req-1", "COMPLETED", "tiny brick wall")
    assert summary.min_mem_available_gib is None and summary.gpu_used_peak_mib is None
    assert from_json(CamerasPayload, (out_dir / "cameras.json").read_text()).inputs[0].K[0][0] == 320.0
    assert rrd_path.is_file() and rrd_path.stat().st_size > 0


def test_a_failed_download_raises_instead_of_saving_the_error_body(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _serve_tiny_template(tmp_path, monkeypatch, download_status=500)
    out_dir = tmp_path / "render_out"
    with pytest.raises(requests.HTTPError):
        client.render("http://test", client.Example("tiny", "tiny", "image", 6), out_dir, seed=0, prompt=None, timeout_s=5.0)
    assert not list(out_dir.glob("view-*.jpg"))


def test_views_of_an_earlier_longer_run_are_removed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _serve_tiny_template(tmp_path, monkeypatch)
    out_dir = tmp_path / "render_out"
    out_dir.mkdir()
    (out_dir / "view-07.jpg").write_bytes(b"stale")
    client.render("http://test", client.Example("tiny", "tiny", "image", 6), out_dir, seed=0, prompt=None, timeout_s=5.0)
    assert sorted(p.name for p in out_dir.glob("view-*.jpg")) == [f"view-{i:02d}.jpg" for i in range(6)]


def test_photos_with_known_cameras_render_without_a_project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _serve_tiny_template(tmp_path, monkeypatch)
    pose: list[list[float]] = np.eye(4).tolist()
    lens: list[list[float]] = [[500.0, 0.0, 688.0], [0.0, 505.0, 384.0], [0.0, 0.0, 1.0]]
    cameras = CamerasPayload(
        convention="metres",
        fps=24,
        inputs=[CameraInput(image="inputs/00.png", name="rig_01", c2w=pose, K=lens, width=1376, height=768)],
        targets=CameraTargets(path=TargetPath(kind="views", width=1376, height=768, c2w=[pose] * 6, K=[lens] * 6)),
    )
    request = StudioRequest(images=[b"photo"], cameras=cameras, aspect_ratio="16:9")
    out_dir = tmp_path / "out"
    job = client.render_request("http://test", client.Example("ring", "cameras", "image", None, "768p"), request, out_dir, seed=3, prompt="a hall", timeout_s=5.0)
    assert job.status == "COMPLETED"
    assert len(list(out_dir.glob("view-*.jpg"))) == 6 and (out_dir / "input-00.jpg").read_bytes() == b"photo"
    assert from_json(CamerasPayload, (out_dir / "cameras.json").read_text()) == cameras
    assert from_json(RenderSummary, (out_dir / "summary.json").read_text()).resolution == "768p"


def test_a_refused_generate_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _serve_tiny_template(tmp_path, monkeypatch, generate_status=422)
    with pytest.raises(requests.HTTPError):
        client.render("http://test", client.Example("tiny", "tiny", "image", 6), tmp_path / "out", seed=0, prompt=None, timeout_s=5.0)


def test_a_failed_geometry_model_reaches_the_command_line_in_its_own_words(monkeypatch: pytest.MonkeyPatch) -> None:
    answers: list[dict[str, str]] = []

    class Refusing(requests.Session):
        def post(self, url: str | bytes, *_args: Any, data: Any = None, **_kw: Any) -> requests.Response:  # pyrefly: ignore[bad-override]
            answers.append(data)
            return _response(json_data={"detail": "LoopMap ran out of GPU memory on 2 photos."}, status=500)

    monkeypatch.setattr(client.requests, "Session", Refusing)
    with pytest.raises(RuntimeError, match="LoopMap ran out of GPU memory"):
        client.lift_photos("http://test", ["a.jpg", "b.jpg"], [b"a", b"b"], "loopmap")
    with pytest.raises(RuntimeError):
        client.lift_photos("http://test", ["a.jpg", "b.jpg"], [b"a", b"b"], None)
    assert answers == [{"geometry": "loopmap"}, {}]


def test_a_photo_format_the_recording_cannot_hold_is_refused_before_any_work(tmp_path: Path) -> None:
    (tmp_path / "a.jpg").write_bytes(b"\xff\xd8\xffphoto")
    (tmp_path / "b.webp").write_bytes(b"RIFF\0\0\0\0WEBP")
    with pytest.raises(ValueError, match="b.webp: neither PNG nor JPEG"):
        client.photos_project("http://no.service.is.asked", [tmp_path / "a.jpg", tmp_path / "b.webp"], None)


def test_a_geometry_model_for_a_one_photo_template_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _serve_tiny_template(tmp_path, monkeypatch)
    config = RunConfig(rr_config=RerunTyroConfig(headless=True, application_id="viewnext-test"), template="tiny", geometry="loopmap", out=tmp_path / "out")
    with pytest.raises(ValueError, match="one photo"):
        run_main(config)
