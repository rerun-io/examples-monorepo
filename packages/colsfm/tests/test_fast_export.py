from pathlib import Path

import numpy as np
import pycolmap
import pytest
from conftest import build_reconstruction  # pyrefly: ignore[missing-import]
from mapping_helpers import SyntheticRig  # pyrefly: ignore[missing-import]

from colsfm.benchmark import read_run
from colsfm.export import KEYFRAME_METADATA_SUBPATH, ExportFormat, write_colmap_model
from colsfm.frames_meta import write_frames_meta
from colsfm.rerun_layer import write_run_layer


@pytest.mark.parametrize("fmt", ["text", "binary", "both"])
def test_export_roundtrip(tmp_path: Path, synthetic_rig: SyntheticRig, fmt: ExportFormat) -> None:
    model = build_reconstruction(synthetic_rig.frames_meta, error_px=0.3)
    sparse = write_colmap_model(tmp_path, model, fmt)
    assert (sparse / "images.txt").exists() == (fmt != "binary")
    assert (sparse / "images.bin").exists() == (fmt != "text")
    loaded = pycolmap.Reconstruction(sparse)
    assert loaded.num_points3D() == model.num_points3D()
    assert loaded.num_reg_images() == model.num_reg_images()


def test_layer_needs_no_sparse_directory_when_preloaded(tmp_path: Path, synthetic_rig: SyntheticRig) -> None:
    model = build_reconstruction(synthetic_rig.frames_meta, error_px=0.3)
    sparse = write_colmap_model(tmp_path, model)
    write_frames_meta(tmp_path / KEYFRAME_METADATA_SUBPATH, synthetic_rig.frames_meta)
    artifacts = read_run(tmp_path, "colsfm")
    disk = write_run_layer(tmp_path, tmp_path / "disk.rrd", segment="test")
    sparse.rename(tmp_path / "hidden")
    memory = write_run_layer(tmp_path, tmp_path / "memory.rrd", segment="test", artifacts=artifacts)
    assert memory.num_rig_poses == disk.num_rig_poses
    assert memory.num_points == disk.num_points == model.num_points3D()
    assert memory.metrics == disk.metrics


def test_alignment_transforms_model_and_metadata_together(synthetic_rig: SyntheticRig) -> None:
    from colsfm.prior_alignment import align_reconstruction, transform_frames_meta

    meta = synthetic_rig.frames_meta
    model = build_reconstruction(meta, error_px=0.3)
    model.transform(pycolmap.Sim3d(1.2, pycolmap.Rotation3d(), np.ones(3)))
    images = {image.name: image for image in model.images.values()}
    shifted = meta.with_camera_to_world({k.keyframe_id: images[k.image_name].cam_from_world().inverse() for k in meta.keyframes})
    alignment = align_reconstruction(model, meta)
    aligned = transform_frames_meta(shifted, alignment.sim3d())
    assert alignment.scale == pytest.approx(1 / 1.2)
    for frame in aligned.keyframes:
        np.testing.assert_allclose(frame.world_T_cam.translation, images[frame.image_name].projection_center(), atol=1e-6)


def test_changing_format_does_not_leave_a_stale_model(tmp_path: Path, synthetic_rig: SyntheticRig) -> None:
    model = build_reconstruction(synthetic_rig.frames_meta, error_px=0.3)
    sparse = write_colmap_model(tmp_path, model, "binary")
    model.delete_point3D(next(iter(model.points3D)))
    write_colmap_model(tmp_path, model, "text")
    assert pycolmap.Reconstruction(sparse).num_points3D() == model.num_points3D()


def test_tum_alignment_applies_to_vehicle_centres_before_export(tmp_path: Path, synthetic_rig: SyntheticRig) -> None:
    from colsfm.export import write_pose_files
    from colsfm.prior_alignment import _transform_tum

    transform = pycolmap.Sim3d(1.25, pycolmap.Rotation3d(), np.ones(3))
    expected = write_pose_files(tmp_path / "old", synthetic_rig.frames_meta)
    for path in expected:
        _transform_tum(path, transform)
    actual = write_pose_files(tmp_path / "new", synthetic_rig.frames_meta, alignment=transform)
    for before, after in zip(expected, actual, strict=True):
        np.testing.assert_allclose(np.loadtxt(before), np.loadtxt(after), atol=1e-12)
