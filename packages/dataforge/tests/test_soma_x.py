"""The CPU half of the SOMA-X hand_mesh layer: the writer and the joint check against a source's own joints."""

from pathlib import Path

import numpy as np
import rerun as rr
import rerun.chunk as rrc

from dataforge import schema, soma_x

FRAMES: int = 3


def hand_mesh_layer(path: Path) -> Path:
    """A ``hand_mesh`` layer of both hands as the soma_x step writes it: a 4-vertex mesh, 3 joints, one untrusted frame."""
    recording = rr.RecordingStream("dataforge", recording_id="gsi-robocap__ep_test", send_properties=False)
    recording.save(str(path))
    skeleton = soma_x.HandSkeleton(
        faces=np.array([[0, 1, 2], [1, 2, 3]], dtype=np.uint32), parents=np.array([0, 0, 1]), joint_names=("Hand", "A", "B")
    )
    trusted = np.array([True, False, True])
    for side in ("left", "right"):
        fit = soma_x.HandFit(
            times_ns=np.arange(FRAMES, dtype=np.int64) * 33_333_333,
            frame_indices=np.arange(FRAMES, dtype=np.int64),
            trusted=trusted,
            vertices=np.zeros((2, 4, 3), dtype=np.float32),
            joints=np.zeros((2, 3, 3), dtype=np.float32),
            rotations=np.zeros((FRAMES, 3, 3), dtype=np.float32),
            root_translation=np.zeros((FRAMES, 3), dtype=np.float32),
            identity=np.zeros(10, dtype=np.float32),
            fit_error_mm=np.array([1.0, 4.0, 1.5], dtype=np.float32),
            joint_error_mm=np.array([0.5, 0.6, 0.4], dtype=np.float32),
        )
        source = soma_x.HandSource(model="MANO", encoding={"betas": "10 coefficients"}, temporal={"betas": np.zeros((FRAMES, 10), dtype=np.float32)})
        soma_x.log_hand_fit(recording, side, fit=fit, skeleton=skeleton, source=source)
    recording.flush()
    return path


def test_an_untrusted_frame_clears_the_mesh_and_keeps_its_errors(tmp_path: Path) -> None:
    layer: Path = hand_mesh_layer(tmp_path / "hand_mesh.rrd")
    cleared: list[int] = []
    for chunk in rrc.RrdReader(layer).stream().filter(content=schema.hand_mesh_path("left"), is_static=False).to_chunks():
        batch = chunk.to_record_batch()
        clear: str = next(name for name in batch.schema.names if name.endswith("Clear:is_recursive"))
        frames: list[int] = batch.column(schema.FRAME_INDEX).to_pylist()
        cleared += [frame for frame, value in zip(frames, batch.column(clear).to_pylist(), strict=True) if value is not None]
    assert cleared == [1], "only the untrusted frame carries a Clear"
    store: rrc.ChunkStore = rrc.RrdReader(layer).stream().collect()
    params = store.reader(index=schema.FRAME_INDEX, contents=soma_x.params_path("left")).to_arrow_table().sort_by(schema.FRAME_INDEX)
    assert params.column(f"{soma_x.params_path('left')}:fit_error_mm").to_pylist() == [[1.0], [4.0], [1.5]]
