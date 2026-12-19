"""Pyserde schema validation tests for ViewNeXt records."""

import json

import pytest
from serde import SerdeError
from serde.json import from_json, to_json

from viewnext_rerun.records import CamerasPayload, GenerateResult, RenderSummary


def test_cameras_payload_roundtrip() -> None:
    raw: dict[str, object] = {
        "convention": "OpenCV c2w",
        "fps": 24,
        "inputs": [{"image": "inputs/00.png", "name": "cam0", "c2w": [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]], "K": [[320.0, 0.0, 320.0], [0.0, 320.0, 240.0], [0.0, 0.0, 1.0]], "width": 640, "height": 480}],
        "targets": {
            "path": {
                "kind": "views",
                "width": 640,
                "height": 480,
                "c2w": [[[1.0, 0.0, 0.0, 0.2], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]],
                "K": [[[320.0, 0.0, 320.0], [0.0, 320.0, 240.0], [0.0, 0.0, 1.0]]],
                "guide": ["guide/0000.png"],
            }
        },
        "keyframes": [{"c2w": [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]], "vfov": 60.0}],
    }
    parsed: CamerasPayload = from_json(CamerasPayload, json.dumps(raw))
    assert parsed.fps == 24
    assert len(parsed.inputs) == 1
    assert parsed.targets.path.width == 640
    assert to_json(parsed)


def test_the_job_view_ignores_fields_we_do_not_read() -> None:
    res: GenerateResult = from_json(
        GenerateResult,
        '{"request_id": "r1", "status": "COMPLETED", "created_at": 1.0, "charged_cents": 0, "notice": "n",'
        ' "images": [{"url": "/v1/outputs/a.jpg", "content_type": "image/jpeg"}], "timings": {"profile": {"dit_s": 5.4}, "windows": []}}',
    )
    assert (res.request_id, res.status, res.images[0].url, res.video) == ("r1", "COMPLETED", "/v1/outputs/a.jpg", None)


def test_an_unknown_job_status_is_refused() -> None:
    with pytest.raises(SerdeError):
        from_json(GenerateResult, '{"request_id": "r1", "status": "DONE"}')


def test_the_summary_round_trips_and_refuses_unknown_fields() -> None:
    summary = RenderSummary(
        example="single-photo-image", template="courtyard-athens", mode="image", resolution="480p", request_id="r1",
        status="COMPLETED", wall_s=5.4, prompt="a courtyard", error=None, timings={"profile": {"dit_s": 5.4}},
    )
    assert from_json(RenderSummary, to_json(summary)) == summary
    with pytest.raises(SerdeError):
        from_json(RenderSummary, to_json(summary)[:-1] + ', "extra": 1}')
