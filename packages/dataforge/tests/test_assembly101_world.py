"""Which way an Assembly101 recording's world lies, read off its exo cameras."""

import numpy as np
import pytest
from conftest import read_chunks
from scipy.spatial.transform import Rotation

from dataforge import writing
from dataforge.datasets.assembly101_world import RIG_CENTRES, TurnedWorld, log_turned_world, turned_world


def test_a_world_that_lies_as_usual_needs_no_transform() -> None:
    small_turn = Rotation.from_euler("z", 0.6, degrees=True)
    assert turned_world(RIG_CENTRES) is None
    assert turned_world(small_turn.apply(RIG_CENTRES) + 0.05) is None


def test_a_turned_world_is_carried_into_the_rig_frame(tmp_path) -> None:
    world_R_rig = Rotation.from_rotvec([0.3, -1.1, 2.0])
    centres = world_R_rig.apply(RIG_CENTRES) + [0.5, -1.0, 0.2]
    turned: TurnedWorld | None = turned_world(centres)
    assert turned is not None
    assert turned.angle_deg == pytest.approx(np.degrees(world_R_rig.magnitude()), abs=1e-6)
    assert turned.residual_m < 1e-9
    np.testing.assert_allclose(turned.rig_T_world.dst_R_src @ world_R_rig.apply([0.0, 1.0, 0.0]), [0.0, 1.0, 0.0], atol=1e-9)
    np.testing.assert_allclose(centres @ turned.rig_T_world.dst_R_src.T + turned.rig_T_world.dst_t_src, RIG_CENTRES, atol=1e-9)
    path = tmp_path / "s.rrd"
    with writing.recording_to(path, recording_id="s", send_properties=False) as recording:
        log_turned_world(recording, turned)
    chunks = {str(chunk.entity_path): chunk for chunk in read_chunks(path)}
    assert chunks["/world"].is_static
    assert "/__properties/world" in chunks


def test_cameras_that_are_not_the_rig_are_refused() -> None:
    centres = RIG_CENTRES.copy()
    centres[3] += [0.0, 1.0, 0.0]
    with pytest.raises(ValueError, match="known rig"):
        turned_world(centres)
