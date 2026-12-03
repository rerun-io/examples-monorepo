"""Label ``Field`` values and the curation file name: the two places a silent mistake would train on wrong or stale labels."""

from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest

pytest.importorskip("rerun.experimental.dataloader", reason="rerun.experimental.dataloader is required by this test module")

from rerun.experimental.dataloader import DecodeRequest, FieldBatch  # noqa: E402


def test_row_values_follow_the_rows_of_a_sliced_column_and_keep_null_and_empty_rows_as_empty() -> None:
    """A fetch block's column is usually a slice of a larger Arrow buffer; a null row (a mesh Clear) must not skip the sample."""
    from handtrack.data.label_fields import RowValues

    points = pa.array([[[9.0, 9.0]], [[1.0, 2.0], [3.0, 4.0]], None, [], [[5.0, 6.0]], [[7.0, 8.0]]], type=pa.list_(pa.list_(pa.float32(), 2)))
    column = points.slice(1)  # rows 0..4 of the batch = rows 1..5 of the buffer
    requests = [
        DecodeRequest(0, "s", np.int64(10), (0,), (0,), False),
        DecodeRequest(1, "s", np.int64(13), (1, 2, 3), (1, 2, 3), False),  # a window over the null, the empty and a full row
    ]
    decoded = RowValues().decode(FieldBatch(column=column, is_windowed=True), requests)
    assert [row.tolist() for row in decoded[0]] == [[1.0, 2.0, 3.0, 4.0]]
    assert [row.tolist() for row in decoded[1]] == [[], [], [5.0, 6.0]]


def test_a_changed_seed_reach_or_span_rule_names_another_curation_file(monkeypatch: pytest.MonkeyPatch) -> None:
    """A curation is reused when its file exists, so every setting that changes its frames must change its name."""
    import handtrack.data.rerun_source as rerun_source

    segments = ["a", "b"]
    base: Path = rerun_source.curation_path(Path("/m"), "d", segments, seed=0, reach=0)
    assert base == rerun_source.curation_path(Path("/m"), "d", list(segments), seed=0, reach=0)
    changed: set[Path] = {rerun_source.curation_path(Path("/m"), "d", segments, seed=1, reach=0),
                          rerun_source.curation_path(Path("/m"), "d", segments, seed=0, reach=20),
                          rerun_source.curation_path(Path("/m"), "d", ["a"], seed=0, reach=0)}
    for setting in ("SPAN_FRAMES", "SPAN_EVERY", "MAX_SPANS"):
        monkeypatch.setattr(rerun_source, setting, getattr(rerun_source, setting) + 1)
        changed.add(rerun_source.curation_path(Path("/m"), "d", segments, seed=0, reach=0))
        monkeypatch.undo()
    assert base not in changed and len(changed) == 6


def test_a_group_without_any_mesh_reads_as_meshless_from_producer_shaped_samples() -> None:
    """A group of samples whose meshes are all Clear/empty must not read as finite zero-vertex meshes (the topology fixes the vertex
    count), and the producers' samples carry camera frames beside the label columns."""
    from handtrack.data.label_fields import rows_from_samples

    mesh = "/world/gt/hands/left/mesh:Mesh3D:vertex_positions"
    confidence = "/world/gt/hands/left/confidence:Scalars:scalars"
    samples = [{"cam0": object(), mesh: (np.zeros(0, dtype=np.float32),), confidence: (np.ones(1, dtype=np.float32),)} for _ in range(2)]
    rows = rows_from_samples([10, 11], samples, [mesh, confidence], {}, mesh_vertices=778)
    assert rows.values(mesh).shape == (2, 778, 3) and np.isnan(rows.values(mesh)).all()
    assert not rows.has(mesh).any()
    assert rows.has(confidence).all()


def test_a_table_without_any_mesh_reads_as_meshless_at_the_topology_size() -> None:
    # coco133_labels reads a segment's rows with rows_from_table: all-null (Clear) or absent mesh columns must keep the dataset's
    # vertex count, as rows_from_samples does, not infer 0 vertices from the rows.
    from handtrack.data.label_fields import rows_from_table

    mesh: str = "/world/gt/hands/left/mesh:Mesh3D:vertex_positions"
    absent: str = "/world/gt/hands/right/mesh:Mesh3D:vertex_positions"
    table = pa.table({"frame_index": pa.array([0, 1, 2], pa.int64()), mesh: pa.array([None] * 3, type=pa.list_(pa.list_(pa.float32(), 3)))})
    rows = rows_from_table(table, [mesh, absent], mesh_vertices=4)
    for column in (mesh, absent):
        values, ok = rows.columns[column]
        assert values.shape == (3, 4, 3) and np.isnan(values).all() and not ok.any()
