"""Tests for ViewNeXt HTTP client rendering and Rerun API runner (mocked server)."""

import io
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image
from simplecv.rerun_log_utils import RerunTyroConfig

from viewnext_rerun import client
from viewnext_rerun.apis.run import Config as RunConfig
from viewnext_rerun.apis.run import main as run_main


class _Resp:
    def __init__(self, *, json_data: Any = None, content: bytes = b"") -> None:
        self._json = json_data
        self.content = content

    def raise_for_status(self) -> None:
        return None

    def json(self) -> Any:
        return self._json


def test_examples_match_four_benchmarks() -> None:
    names = [ex.name for ex in client.EXAMPLES]
    assert names == ["single-photo-image", "single-photo-video", "sparse-multi-photo-image", "caption-path-image"]
    assert client.smi_peak_mib("24100\n24500\n") == 24500


def test_render_and_api_run_with_mocked_http(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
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
                        "dataURL": "data:image/jpeg;base64," + __import__("base64").b64encode(jpg_bytes).decode(),
                    }
                ],
                "keys": [{"position": [0.0, 0.0, 0.0], "quaternion": [0.0, 0.0, 0.0, 1.0], "fov": 60.0} for _ in range(6)],
            }
        )
    )
    monkeypatch.setattr(client, "templates_dir", lambda: tpl_dir)

    uploads: list[str] = []

    def fake_post(url: str, **_: Any) -> _Resp:
        if url.endswith("/v1/uploads"):
            idx = len(uploads)
            uploads.append(f"/v1/files/{idx:032x}.dat")
            return _Resp(json_data={"url": uploads[-1]})
        return _Resp(json_data={"request_id": "req-1", "status": "IN_PROGRESS", "phase": "queued"})

    polls = {"n": 0}

    def fake_get(url: str, **_: Any) -> _Resp:
        if url.endswith("/v1/requests/req-1"):
            polls["n"] += 1
            return _Resp(
                json_data={
                    "request_id": "req-1",
                    "status": "COMPLETED",
                    "prompt": "tiny brick wall",
                    "images": [{"url": f"/v1/files/out-{i}.jpg"} for i in range(6)],
                    "timings": {"total_s": 1.2},
                }
            )
        return _Resp(content=jpg_bytes)

    monkeypatch.setattr(client.requests, "post", fake_post)
    monkeypatch.setattr(client.requests, "get", fake_get)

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
    assert (out_dir / "summary.json").is_file()
    assert rrd_path.is_file() and rrd_path.stat().st_size > 0
