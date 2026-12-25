"""The Marigold V2 demo logs every output, and its point clouds hold only surfaces."""

from pathlib import Path

import numpy as np
import rerun as rr
import rerun.chunk as rrc
from jaxtyping import Float32
from numpy import ndarray

from monopriors.apis.marigold_v2_inference import MarigoldV2Prediction, log_marigold_v2_pred
from monopriors.depth_utils import inverse_depth_edges_mask
from monopriors.models.albedo import AlbedoPrediction
from monopriors.models.relative_depth import RelativeDepthPrediction
from monopriors.models.surface_normal import SurfaceNormalPrediction

H, W = 24, 32


def relative(depth: Float32[ndarray, "h w"]) -> RelativeDepthPrediction:
    K_33: Float32[ndarray, "3 3"] = np.array([[30.0, 0.0, W / 2], [0.0, 30.0, H / 2], [0.0, 0.0, 1.0]], dtype=np.float32)
    return RelativeDepthPrediction(disparity=30.0 / depth, depth=depth, K_33=K_33, confidence=None)


def test_every_output_is_logged_and_sky_and_edges_give_no_points(tmp_path: Path) -> None:
    depth: Float32[ndarray, "h w"] = np.full((H, W), 2.0, dtype=np.float32)
    depth[:, 16:] = 6.0  # a step
    depth[:8] = np.inf  # sky
    pred: MarigoldV2Prediction = MarigoldV2Prediction(
        depth=relative(depth),
        see_through_depth=relative(np.full((H, W), 3.0, dtype=np.float32)),
        normal=SurfaceNormalPrediction(normal_hw3=np.zeros((H, W, 3), dtype=np.float32), confidence_hw1=np.ones((H, W, 1), dtype=np.float32)),
        albedo=AlbedoPrediction(albedo_hw3=np.full((H, W, 3), 0.5, dtype=np.float32)),
    )
    rrd: Path = tmp_path / "demo.rrd"
    with rr.RecordingStream("test_marigold_v2_demo") as rec:
        rec.save(str(rrd))
        log_marigold_v2_pred(Path("world"), pred, np.zeros((H, W, 3), dtype=np.uint8))
    n_points: dict[str, int] = {}
    entities: set[str] = set()
    reader: rrc.RrdReader = rrc.RrdReader(str(rrd))
    for store in reader.recordings():
        for chunk in reader.stream(store=store).to_chunks():
            entities.add(str(chunk.entity_path))
            batch = chunk.to_record_batch()
            if "Points3D:positions" in batch.schema.names:
                n_points[str(chunk.entity_path)] = len(batch.column("Points3D:positions")[0])
    assert {f"/world/camera/pinhole/{name}" for name in ("image", "depth", "see_through_depth", "normals", "albedo")} <= entities
    assert n_points == {"/world/see_through_depth/point_cloud": H * W, "/world/depth/point_cloud": 15 * (W - 2)}


def test_a_grazing_floor_is_not_an_edge() -> None:
    rows: Float32[ndarray, "h"] = np.arange(1, 201, dtype=np.float32)
    floor: Float32[ndarray, "h w"] = np.repeat((300.0 / rows)[:, None], 50, axis=1).astype(np.float32)
    floor[100:, 25:] /= 2.0
    edges = inverse_depth_edges_mask(floor)
    assert not edges[1:99].any()
    assert edges[101:199, 24:26].all() and not edges[101:199, :23].any()
