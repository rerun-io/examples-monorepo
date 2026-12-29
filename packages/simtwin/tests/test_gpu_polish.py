import pytest

from simtwin.apis.gpu_polish import Config


@pytest.mark.parametrize("kwargs", [{"scale": 0.0}, {"samples": 0}, {"max_seconds": 901}])
def test_invalid_budget(kwargs):
    with pytest.raises(ValueError):
        Config(**kwargs)


@pytest.mark.integration
def test_cpu_polish(tmp_path):
    import numpy as np
    from PIL import Image

    from simtwin.apis.gpu_polish import main
    from simtwin.paths import DEFAULT_BLENDER_BIN, DEFAULT_FORM_HOI_RAW_ROOT, MAIN_EPISODE
    from simtwin.types import RoomEvalReport, load_json_record

    config = Config(device="cpu", samples=4, scale=0.25, out=tmp_path)
    for asset in (
        DEFAULT_BLENDER_BIN,
        DEFAULT_FORM_HOI_RAW_ROOT / MAIN_EPISODE,
        config.work / "person/person_track.rrd",
        config.work / "room_objects/compiled_manifest.json",
        config.work / "room_evidence/room_cloud.ply",
    ):
        if not asset.exists():
            pytest.skip(f"Missing {asset}")
    main(config)
    for name in ("front", "back", "left", "right", "overview", "hero_7s", "hero_16s"):
        with Image.open(tmp_path / f"{name}.png") as image:
            assert np.asarray(image.convert("RGB")).std() > 10
    report = load_json_record(RoomEvalReport, tmp_path / "room_eval.json")
    assert report.depth_median_abs_err_m is not None
    assert len(report.per_view_psnr_db) == 4
