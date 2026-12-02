"""Writer cases for lens-viewer's parity test: real logged lenses, projected by the writers' own code.

For each lens model of the simplecv lens contract (exoego:v2 section 4) one real recording, read the way its writer
logs it: the ``DistortionModel`` name, the ``DistortionCoefficients`` and the ``Pinhole``'s ``fx fy cx cy``. A fan of
camera-frame points is projected by the writer's Python model (dataforge ``DoubleSphere``, simplecv
``project_fisheye62`` and ``project_brown_conrady_grid``, insta360_io ``MeiCamera`` behind simplecv's
``MeiParameters``); points the writer cannot place inside the image are left out. lens-viewer's Rust test
(``packages/lens-viewer/tests/writer_parity.rs``) reads the cases and projects the same points through its contract
reader. The pixi task ``lens-viewer-writer-parity`` runs both.
"""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import rerun.chunk as rrc
from insta360_io import InsvReader, MeiCamera
from jaxtyping import Bool, Float64
from numpy import ndarray
from serde import serde
from serde.json import to_json
from simplecv.camera_parameters import BrownConradyDistortion, Extrinsics, Fisheye62Parameters, Intrinsics, KannalaBrandtDistortion, PinholeParameters
from simplecv.catalog_calibration import CatalogCameraCalibration, camera_models_from_static_table
from simplecv.rrd_query_utils import first_valid_value
from simplecv.sensors.camera.brown_conrady import project_brown_conrady_grid
from simplecv.sensors.camera.fisheye62 import project_fisheye62

from dataforge.das_ego.source import DoubleSphere


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class SegmentCase:
    """A straight 3D segment and the curve its writer's model draws of it inside the image."""

    a: list[float]
    """Start, camera frame, metres."""
    b: list[float]
    """End, camera frame, metres."""
    pixels: list[list[float] | None]
    """The writer's pixels of ``SEGMENT_SAMPLES`` evenly spaced points of the segment, in order; ``None`` where the
    point is outside the image or the model has no pixel for it."""


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class WriterCase:
    """One logged camera and the pixels its writer's model gives a fan of camera-frame points."""

    source: str
    """The recording and camera entity the lens comes from."""
    model: str
    """``simplecv.components.DistortionModel`` as logged."""
    coefficients: list[float]
    """``simplecv.components.DistortionCoefficients`` as logged."""
    focal_and_principal_point: list[float]
    """``fx, fy, cx, cy`` of the logged ``Pinhole``."""
    points: list[list[float]]
    """Camera-frame points (x right, y down, z forward), metres."""
    pixels: list[list[float]]
    """The writer's pixel for each point."""
    width: int
    """Image width, pixels."""
    height: int
    """Image height, pixels."""
    segments: list[SegmentCase]
    """The room's grid lines (``room()``) through the writer's model."""


@dataclass(frozen=True, slots=True)
class Config:
    out: Path
    """JSON file the cases are written to."""
    genrobot_base: Path = Path("/mnt/nas/datasets/dataforge-genrobot-rrd/base/genrobot__000e6aac95f54aad8bdcd119606a8fde.rrd")
    """A GenRobot base layer: double sphere (``ds_coefficients`` on the camera node)."""
    umetrack_base: Path = Path("/mnt/nas/datasets/dataforge-umetrack-rrd/base/umetrack__real__hand_hand__testing__user_05__recording_00.rrd")
    """An UmeTrack base layer: ``kannala_brandt`` (Fisheye62)."""
    euroc_base: Path = Path("/mnt/nas/ssd-8tb/datasets/dataforge-vslam-lab-rrd/base/vslam-lab-euroc__MH_01_easy.rrd")
    """A VSLAM-LAB EuRoC base layer: ``brown_conrady`` (radtan4)."""
    insta360_clip: Path = Path("/mnt/nas/ssd-8tb/datasets/insta360/samples/x5-public/vid_20250416_143628_00_005.insv")
    """A public Insta360 X5 clip: ``mei_v6_unified`` as insta360_io's reader logs it."""


def fan(max_angle_deg: float) -> Float64[ndarray, "n 3"]:
    """104 points at 1.5 m: 13 angles off the optical axis up to ``max_angle_deg``, 8 directions around it."""
    theta: Float64[ndarray, "13"] = np.deg2rad(np.linspace(0.0, max_angle_deg, 13))
    phi: Float64[ndarray, "8"] = np.deg2rad(np.arange(8) * 45.0 + 10.0)
    t: Float64[ndarray, "13 8"]
    p: Float64[ndarray, "13 8"]
    t, p = np.meshgrid(theta, phi, indexing="ij")
    rays: Float64[ndarray, "13 8 3"] = np.stack([np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)], axis=-1)
    return 1.5 * rays.reshape(-1, 3)


SEGMENT_SAMPLES = 1001


def room() -> list[tuple[Float64[ndarray, "3"], Float64[ndarray, "3"]]]:
    """Straight lines a lens must bend: a 2 m cube around the camera, each wall gridded at 0.5 m (60 segments)."""
    grid: Float64[ndarray, "5"] = np.linspace(-1.0, 1.0, 5)
    segments: list[tuple[Float64[ndarray, "3"], Float64[ndarray, "3"]]] = []
    for axis in range(3):
        u, v = [other for other in range(3) if other != axis]
        for wall in (-1.0, 1.0):
            for along, across in ((u, v), (v, u)):
                for value in grid:
                    a: Float64[ndarray, "3"] = np.zeros(3)
                    a[axis], a[across], a[along] = wall, value, -1.0
                    b: Float64[ndarray, "3"] = a.copy()
                    b[along] = 1.0
                    segments.append((a, b))
    return segments


def case(
    source: str,
    *,
    model: str,
    coefficients: Float64[ndarray, " c"],
    intrinsics: Intrinsics,
    project: Callable[[Float64[ndarray, "n 3"]], Float64[ndarray, "n 2"]],
    max_angle_deg: float,
) -> WriterCase:
    """A fan of points (``fan(max_angle_deg)``) and the room's lines through the writer's ``project``; points the
    writer places outside the image are dropped. ``intrinsics`` gives the fx fy cx cy the viewer reads from the
    ``Pinhole`` and the image size."""
    width: int = int(intrinsics.width)
    height: int = int(intrinsics.height)

    def in_image(pixels: Float64[ndarray, "n 2"]) -> Bool[ndarray, " n"]:
        return np.isfinite(pixels).all(axis=1) & (pixels[:, 0] >= 0) & (pixels[:, 0] <= width) & (pixels[:, 1] >= 0) & (pixels[:, 1] <= height)

    points: Float64[ndarray, "n 3"] = fan(max_angle_deg)
    pixels: Float64[ndarray, "n 2"] = project(points)
    placed: Bool[ndarray, " n"] = in_image(pixels)
    segments: list[SegmentCase] = []
    for a, b in room():
        samples: Float64[ndarray, "s 3"] = a + np.linspace(0.0, 1.0, SEGMENT_SAMPLES)[:, None] * (b - a)
        curve: Float64[ndarray, "s 2"] = project(samples)
        inside: Bool[ndarray, " s"] = in_image(curve)
        if inside.sum() >= 2:
            segments.append(
                SegmentCase(a=a.tolist(), b=b.tolist(), pixels=[xy.tolist() if ok else None for xy, ok in zip(curve, inside, strict=True)])
            )
    k: Float64[ndarray, "3 3"] | None = intrinsics.k_matrix
    if k is None:
        raise ValueError(f"{source}: the Pinhole has no K")
    return WriterCase(
        source=source,
        model=model,
        coefficients=[float(value) for value in coefficients],
        focal_and_principal_point=[float(k[0, 0]), float(k[1, 1]), float(k[0, 2]), float(k[1, 2])],
        points=points[placed].tolist(),
        pixels=pixels[placed].tolist(),
        width=width,
        height=height,
        segments=segments,
    )


def static_table(path: Path, entities: list[str]) -> pa.Table:
    """The static columns under ``entities`` of one recording."""
    store: rrc.LazyStore = rrc.RrdReader(path).store()
    chunks: list[rrc.Chunk] = store.stream().filter(content=[f"{entity}/**" for entity in entities], is_static=True).to_chunks()
    return rrc.ChunkStore.from_chunks(chunks).reader(index=None).to_arrow_table()


def logged_lens(path: Path, entity: str) -> CatalogCameraCalibration:
    """The camera at ``entity`` as simplecv's catalog reader reads it back."""
    return camera_models_from_static_table(static_table(path, [entity]), [entity], str(path))[entity]


def genrobot(path: Path) -> WriterCase:
    entity: str = "/world/rig_00/cam_00"
    ds: DoubleSphere = DoubleSphere.from_coefficients(first_valid_value(static_table(path, [entity]).column(f"{entity}:ds_coefficients")))
    contract: tuple[str, Float64[ndarray, " 2"]] = ds.catalog_distortion()
    logged: Intrinsics = logged_lens(path, entity).pinhole.intrinsics
    # fx fy cx cy at the lens's full precision; the logged Pinhole holds the same values as float32.
    intrinsics: Intrinsics = Intrinsics.from_focal_principal_point(
        camera_conventions="RDF", fl_x=ds.fx, fl_y=ds.fy, cx=ds.cx, cy=ds.cy, width=logged.width, height=logged.height
    )
    return case(f"{path.name}:{entity}", model=contract[0], coefficients=contract[1], intrinsics=intrinsics, project=ds.project, max_angle_deg=100.0)


def umetrack(path: Path) -> WriterCase:
    entity: str = "/world/rig_00/cam_00"
    lens: CatalogCameraCalibration = logged_lens(path, entity)
    if lens.distortion is None or lens.distortion.model != "kannala_brandt":
        raise ValueError(f"{path}:{entity}: expected a kannala_brandt lens, read {lens.distortion}")
    camera: Fisheye62Parameters = Fisheye62Parameters(
        name=entity,
        extrinsics=lens.pinhole.extrinsics,
        intrinsics=lens.pinhole.intrinsics,
        distortion=KannalaBrandtDistortion(*(float(value) for value in lens.distortion.coefficients)),
    )
    return case(
        f"{path.name}:{entity}",
        model=lens.distortion.model,
        coefficients=lens.distortion.coefficients,
        intrinsics=lens.pinhole.intrinsics,
        project=lambda points: project_fisheye62(points, camera),
        max_angle_deg=85.0,
    )


def euroc(path: Path) -> WriterCase:
    entity: str = "/world/rig_00/cam_00"
    lens: CatalogCameraCalibration = logged_lens(path, entity)
    if lens.distortion is None or lens.distortion.model != "brown_conrady":
        raise ValueError(f"{path}:{entity}: expected a brown_conrady lens, read {lens.distortion}")
    camera: PinholeParameters = PinholeParameters(
        name=entity,
        extrinsics=Extrinsics(cam_R_world=np.eye(3), cam_t_world=np.zeros(3)),
        intrinsics=lens.pinhole.intrinsics,
        distortion=BrownConradyDistortion(*(float(value) for value in lens.distortion.coefficients)),
    )
    return case(
        f"{path.name}:{entity}",
        model=lens.distortion.model,
        coefficients=lens.distortion.coefficients,
        intrinsics=lens.pinhole.intrinsics,
        project=lambda points: project_brown_conrady_grid(points[None], [camera])[0, 0],
        max_angle_deg=45.0,
    )


def insta360(path: Path) -> WriterCase:
    reader: InsvReader = InsvReader(path, entity_path="/world/rig_00", videos=False)
    entity: str = reader.cam(0)
    table: pa.Table = rrc.ChunkStore.from_chunks(list(reader.static_chunks())).reader(index=None).to_arrow_table()
    lens: CatalogCameraCalibration = camera_models_from_static_table(table, [entity], str(path))[entity]
    if lens.distortion is None or lens.mei is None:
        raise ValueError(f"{path}:{entity}: expected a Mei lens, read {lens.distortion}")
    camera: MeiCamera = MeiCamera(lens.mei.model, lens.mei.gamma_x, lens.mei.gamma_y, lens.mei.cx, lens.mei.cy, lens.mei.sphere_coefficients())
    return case(
        f"{path.name}:{entity}",
        model=lens.distortion.model,
        coefficients=lens.distortion.coefficients,
        intrinsics=lens.pinhole.intrinsics,
        project=lambda points: camera.project(points)[0],
        # Up to the X5's 100-degree half field, past 90 degrees (rays behind the lens plane).
        max_angle_deg=99.5,
    )


def main(config: Config) -> None:
    sources: list[Path] = [config.genrobot_base, config.umetrack_base, config.euroc_base, config.insta360_clip]
    missing: list[str] = [str(path) for path in sources if not path.is_file()]
    if missing:
        raise SystemExit(f"lens-viewer writer cases need these recordings (NAS), missing: {', '.join(missing)}")
    cases: list[WriterCase] = [
        genrobot(config.genrobot_base),
        umetrack(config.umetrack_base),
        euroc(config.euroc_base),
        insta360(config.insta360_clip),
    ]
    config.out.parent.mkdir(parents=True, exist_ok=True)
    config.out.write_text(to_json(cases))
    for written in cases:
        print(f"{written.model:16s} {len(written.points):4d} points  {written.source}")
