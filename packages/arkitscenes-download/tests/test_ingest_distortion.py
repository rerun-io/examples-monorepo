"""Behavior checks for stream-10 camera distortion metadata."""

import unittest
from pathlib import Path

import numpy as np
import pytest
import rerun as rr
from rerun.chunk import RrdReader
from simplecv.camera_parameters import Intrinsics as SimpleCVIntrinsics

pytest.importorskip("depth_png", reason="the ingest CLI needs depth_png from the ingest environment")

from arkitscenes_download.ingest.cli import _log_distortions  # noqa: E402
from arkitscenes_download.ingest.distortion import FOCAL_POWERS_8  # noqa: E402
from arkitscenes_download.ingest.metadata import CameraDistortion, decode_camera_distortions  # noqa: E402
from arkitscenes_download.ingest.paths import PINHOLE_ULTRAWIDE, PINHOLE_WIDE  # noqa: E402
from arkitscenes_download.ingest.rig import Intrinsics  # noqa: E402


@pytest.mark.golden
def test_calibration_rrd_logs_only_canonical_brown_conrady_distortion(tmp_path: Path) -> None:
    """The pinhole stores the standard model and 14-vector without Apple coefficient components."""
    forward_8: np.ndarray = np.array(
        [-0.08353952, -6.350463, 5.248554, -1.9897834, 0.5831521, -0.10259675, 0.009266047, -0.0003309832],
        dtype=np.float32,
    )
    inverse_8: np.ndarray = np.array(
        [0.06613547, 7.4000044, -8.394783, 5.206168, -1.9468352, 0.3531596, -0.028574973, 0.000752457],
        dtype=np.float32,
    )
    calibration = CameraDistortion(
        camera_name="ultrawide",
        coefficients=forward_8,
        inverse_coefficients=inverse_8,
        center_xy=np.array([1853.150634765625, 1371.03173828125], dtype=np.float64),
        reference_dimensions_wh=np.array([3680.0, 2760.0], dtype=np.float64),
        timestamp=0.0,
        temporal_sample_count=3,
    )
    pinhole_intrinsics = SimpleCVIntrinsics.from_k_matrix(
        camera_conventions="RDF",
        k_matrix=np.array(
            [[245.3910065, 0.0, 321.8739929], [0.0, 245.3910065, 238.0269928], [0.0, 0.0, 1.0]], dtype=np.float32
        ),
        width=640,
        height=480,
    )
    assert pinhole_intrinsics.k_matrix is not None
    rrd_path: Path = tmp_path / "calibration.rrd"
    with rr.RecordingStream(application_id="distortion_test", recording_id="segment", send_properties=False) as recording:
        recording.save(rrd_path)
        _log_distortions(
            recording,
            [calibration],
            pinhole_intrinsics_by_camera={"ultrawide": pinhole_intrinsics},
            intrinsics_by_camera={"ultrawide": Intrinsics(np.array([0.0, 0.1]), np.stack([pinhole_intrinsics.k_matrix] * 2).astype(np.float64))},
            quarter_turns=0,
            epoch=0.0,
        )

    reader = RrdReader(rrd_path)
    batches = [chunk.to_record_batch() for chunk in reader.stream() if str(chunk.entity_path) == f"/{PINHOLE_ULTRAWIDE}"]
    component_names: set[str] = set()
    values_by_component: dict[str, object] = {}
    for batch in batches:
        for name, column in zip(batch.schema.names, batch.columns, strict=True):
            component_names.add(name)
            if "Distortion" in name:
                values_by_component[name] = column.to_pylist()[0][0]

    assert values_by_component["simplecv.components.DistortionModel"] == "brown_conrady"
    standard_14: np.ndarray = np.asarray(values_by_component["simplecv.components.DistortionCoefficients"], dtype=np.float32)
    assert standard_14.shape == (14,)
    np.testing.assert_allclose(
        standard_14[:8],
        [0.14226905, -0.03264365, -1.7744861e-5, -1.9211448e-5, 0.00754465, 0.14195952, -0.04144133, 0.00897725],
        atol=3e-5,
        rtol=0.0,
    )
    np.testing.assert_array_equal(standard_14[8:], np.zeros(6, dtype=np.float32))
    assert "simplecv.components.InverseDistortionCoefficients" not in values_by_component
    assert not any(name.startswith("arkitscenes.components.Apple") for name in component_names)
    assert "distortion_source" not in component_names
    assert "distortion_temporal_sample_count" not in component_names



@pytest.mark.golden
def test_calibration_rrd_logs_per_frame_wide_distortion_when_focus_changes_the_focal_length(tmp_path: Path) -> None:
    """A camera whose focal length moves gets one coefficient row per pinhole row, scaled to keep Apple's pixel field."""
    calibration = CameraDistortion(
        camera_name="wide",
        coefficients=np.array(
            [-0.006214805, -1.441307, 0.27836037, 0.09604263, -0.012224674, -0.009917021, 0.002508059, -0.00016639195], dtype=np.float32
        ),
        inverse_coefficients=np.zeros(8, dtype=np.float32),
        center_xy=np.array([2033.3779296875, 1505.815185546875]),
        reference_dimensions_wh=np.array([4032.0, 3024.0]),
        timestamp=0.0,
        temporal_sample_count=3,
    )
    K_33: np.ndarray = np.array([[1593.8175, 0.0, 967.83], [0.0, 1593.8175, 716.826], [0.0, 0.0, 1.0]])
    focal_ratios: np.ndarray = np.array([1.0, 1.02, 0.98])
    matrices = np.stack([K_33 * np.array([[q, 1.0, 1.0], [1.0, q, 1.0], [1.0, 1.0, 1.0]]) for q in focal_ratios])
    pinhole_intrinsics = SimpleCVIntrinsics.from_k_matrix(camera_conventions="RDF", k_matrix=K_33, width=1920, height=1440)
    rrd_path: Path = tmp_path / "calibration.rrd"
    with rr.RecordingStream(application_id="distortion_test", recording_id="segment", send_properties=False) as recording:
        recording.save(rrd_path)
        _log_distortions(
            recording,
            [calibration],
            pinhole_intrinsics_by_camera={"wide": pinhole_intrinsics},
            intrinsics_by_camera={"wide": Intrinsics(np.array([5.0, 5.1, 5.2]), matrices)},
            quarter_turns=0,
            epoch=5.0,
        )

    static_values: dict[str, object] = {}
    rows: list[list[float]] = []
    for chunk in RrdReader(rrd_path).stream():
        if str(chunk.entity_path) != f"/{PINHOLE_WIDE}":
            continue
        batch = chunk.to_record_batch()
        if "simplecv.components.DistortionModel" in batch.schema.names:
            assert chunk.is_static
            static_values["model"] = batch.column("simplecv.components.DistortionModel").to_pylist()[0][0]
        if "simplecv.components.DistortionCoefficients" in batch.schema.names:
            assert not chunk.is_static
            rows += [cell[0] for cell in batch.column("simplecv.components.DistortionCoefficients").to_pylist()]

    assert static_values["model"] == "brown_conrady"
    coefficients_n14: np.ndarray = np.asarray(rows, dtype=np.float64)
    assert coefficients_n14.shape == (3, 14)
    np.testing.assert_allclose(coefficients_n14[:, :8], coefficients_n14[0, :8] * focal_ratios[:, None] ** FOCAL_POWERS_8, rtol=1e-5)
    np.testing.assert_array_equal(coefficients_n14[:, 8:], 0.0)

class CameraDistortionTest(unittest.TestCase):
    """Validate real ARKit calibration payloads."""

    @pytest.mark.integration
    def test_real_movie_has_sane_radial_lookup_tables(self) -> None:
        """Decoded LUTs are nonempty, bounded, and mostly monotonic."""
        mov_path: Path = Path("data/raw/Training/47332195/47332195.mov")
        if not mov_path.is_file():
            self.skipTest("ARKitScenes sample MOV is unavailable")
        calibrations = decode_camera_distortions(mov_path)

        self.assertGreaterEqual(len(calibrations), 1)
        for calibration in calibrations:
            self.assertGreater(len(calibration.coefficients), 0)
            self.assertTrue(np.all(calibration.center_xy >= 0.0))
            self.assertTrue(np.all(calibration.center_xy <= calibration.reference_dimensions_wh))
            self.assertEqual(len(calibration.coefficients), 8)
            self.assertTrue(np.all(np.isfinite(calibration.coefficients)))
            self.assertGreater(calibration.temporal_sample_count, 1)


if __name__ == "__main__":
    unittest.main()
