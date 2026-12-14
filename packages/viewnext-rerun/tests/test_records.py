"""Pyserde schema validation tests for ViewNeXt records."""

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
    import json

    parsed: CamerasPayload = from_json(CamerasPayload, json.dumps(raw))
    assert parsed.fps == 24
    assert len(parsed.inputs) == 1
    assert parsed.targets.path.width == 640
    assert to_json(parsed)


def test_generate_result_and_summary_roundtrip() -> None:
    res: GenerateResult = from_json(
        GenerateResult,
        '{"request_id": "r1", "status": "COMPLETED", "images": [{"url": "/v1/files/a.jpg"}], "timings": {"total_s": 5.4}}',
    )
    assert res.request_id == "r1"
    assert res.images[0].url == "/v1/files/a.jpg"
    summary: RenderSummary = RenderSummary(template="courtyard-athens", mode="image", request_id="r1", status="COMPLETED", wall_s=5.4, outputs=["view-00.jpg"])
    assert "courtyard-athens" in to_json(summary)
