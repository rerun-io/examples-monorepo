"""AssemblyHands-X: the label reader's door, the clock, discovery against the parent's tree, and the tier selection."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from conftest import MemoryNpz, register_synthetic_numpy

from dataforge import paths, tiers, transports
from dataforge.datasets import assemblyhands_x_body
from dataforge.datasets.assemblyhands_x import AssemblyhandsXConfig
from dataforge.datasets.assemblyhands_x_body import full_pose
from dataforge.datasets.assemblyhands_x_source import LABEL_DIR, SmplxLabels, read_labels
from dataforge.smplx_body import FORWARD_BATCH
from dataforge.transports import HfFileInfo

SEQUENCES: tuple[str, str, str] = (
    *AssemblyhandsXConfig().smoke_segments,
    "nusar-2021_action_both_9026-c12b_9026_user_id_2021-02-03_171236",
)


def label_arrays(rows: int = 4, first: int = 263) -> dict[str, Any]:
    """A release file's arrays, each value its own."""
    rng: np.random.Generator = np.random.default_rng(0)
    return {
        "frame_ids": np.array([f"{first + 2 * row:06d}" for row in range(rows)]),
        "betas": rng.normal(size=10).astype(np.float32),
        "transl": rng.normal(size=(rows, 3)).astype(np.float32),
        "global_orient": rng.normal(size=(rows, 3)).astype(np.float32),
        "body_pose": rng.normal(size=(rows, 21, 3)).astype(np.float32),
        "left_hand_pose": rng.normal(size=(rows, 15, 3)).astype(np.float32),
        "right_hand_pose": rng.normal(size=(rows, 15, 3)).astype(np.float32),
    }


def write_labels(path: Path, arrays: dict[str, Any]) -> Path:
    return register_synthetic_numpy(path, MemoryNpz(arrays))


def test_labels_keep_the_shipped_values_and_take_their_time_from_the_frame_id(tmp_path: Path) -> None:
    arrays: dict[str, Any] = label_arrays()
    labels: SmplxLabels = read_labels(write_labels(tmp_path / "a.npz", arrays))
    assert labels.frames.tolist() == [263, 265, 267, 269]
    assert labels.times_ns.tolist() == [4383333333, 4416666667, 4450000000, 4483333333]  # id / 60 s, not row / 30 s
    for name in ("betas", "transl", "global_orient", "body_pose", "left_hand_pose", "right_hand_pose"):
        assert getattr(labels, name).dtype == np.float32
        np.testing.assert_array_equal(getattr(labels, name), arrays[name])


def test_the_full_pose_puts_the_hands_after_a_zero_jaw_and_eyes(tmp_path: Path) -> None:
    arrays: dict[str, Any] = label_arrays(rows=2)
    pose: np.ndarray = full_pose(read_labels(write_labels(tmp_path / "a.npz", arrays)))
    np.testing.assert_array_equal(pose[:, :3], arrays["global_orient"])
    np.testing.assert_array_equal(pose[1, 3:6], arrays["body_pose"][1, 0])
    assert not pose[:, 66:75].any()
    np.testing.assert_array_equal(pose[1, 75:78], arrays["left_hand_pose"][1, 0])
    np.testing.assert_array_equal(pose[1, 162:165], arrays["right_hand_pose"][1, 14])


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"frame_ids": np.array(["000001", "000003", "000003", "000005"])}, "increase by 2"),
        ({"frame_ids": np.array(["000001", "000003", "000007", "000009"])}, "increase by 2"),
        ({"frame_ids": np.array([1, 3, 5, 7])}, "decimal strings"),
        ({"frame_ids": np.array(["000001", "000003", "000005"])}, "3 frame ids"),
        ({"frame_ids": np.array(["1", "3", "5", "x"])}, "decimal strings"),
        ({"transl": np.zeros((4, 3))}, "float32"),
        ({"transl": np.full((4, 3), np.nan, dtype=np.float32)}, "non-finite values in transl"),
        ({"betas": np.zeros(16, dtype=np.float32)}, "betas"),
        ({"body_pose": np.zeros((4, 63), dtype=np.float32)}, "body_pose"),
        ({"expression": np.zeros((4, 10), dtype=np.float32)}, "expression"),
    ],
)
def test_a_file_that_departs_from_the_release_is_refused_by_name(tmp_path: Path, change: dict[str, Any], message: str) -> None:
    path: Path = write_labels(tmp_path / "odd.npz", {**label_arrays(), **change})
    with pytest.raises(ValueError, match=rf"(?s)odd\.npz.*{message}"):
        read_labels(path)


@pytest.fixture
def config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AssemblyhandsXConfig:
    """Three labelled sequences; the parent's tier tree holds the first two."""
    monkeypatch.setenv("DATAFORGE_OUTPUT_ROOT", str(tmp_path / "tier/assemblyhands-x"))
    for sequence in SEQUENCES:
        write_labels(tmp_path / "raw" / LABEL_DIR / f"{sequence}.npz", label_arrays())
    for sequence in SEQUENCES[:2]:
        base: Path = tmp_path / f"tier/assembly101/base/assembly101__{sequence}.rrd"
        base.parent.mkdir(parents=True, exist_ok=True)
        base.touch()
    return AssemblyhandsXConfig(root=tmp_path / "raw")


def test_discover_takes_the_sequences_the_parent_has_and_counts_the_others(config: AssemblyhandsXConfig, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    pairs = config.setup().selected()
    assert [identity.recording_id for identity, _ in pairs] == [f"assembly101__{sequence}" for sequence in SEQUENCES[:2]]
    assert capsys.readouterr().out == f"assemblyhands-x: 1 of 3 sequences have no assembly101 base in {tmp_path / 'tier/assembly101'}\n"


def test_naming_a_sequence_the_parent_lacks_is_an_error(config: AssemblyhandsXConfig) -> None:
    config.sequences = (SEQUENCES[2],)
    with pytest.raises(FileNotFoundError, match="9026-c12b"):
        config.setup().selected()
    config.sequences = ("no-labels",)
    with pytest.raises(ValueError, match="no-labels"):
        config.setup().selected()


def test_a_tier_takes_the_labelled_sequences_its_parent_has(config: AssemblyhandsXConfig, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    listing: list[HfFileInfo] = [HfFileInfo(f"{LABEL_DIR}/{sequence}.npz", 7_000_000, "0" * 64, "0" * 40) for sequence in SEQUENCES]
    monkeypatch.setattr(transports, "hf_list_files", lambda repo, revision, folder: listing)
    selected, rows = tiers.pick(config, "small")
    assert set(selected.sequences or ()) == {row.key for row in rows} == set(SEQUENCES[:2])
    assert "1 of 3 sequences have no assembly101 base" in capsys.readouterr().out
    assert tiers.narrow(config, "smoke").sequences == SEQUENCES[:2]
    full, rows = tiers.pick(config, "full")
    assert full.sequences is None and {row.key for row in rows} == set(SEQUENCES[:2])


def test_an_output_root_without_the_parent_beside_it_names_the_rule(config: AssemblyhandsXConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATAFORGE_OUTPUT_ROOT", str(tmp_path / "rrd"))
    with pytest.raises(FileNotFoundError, match=r"folder assembly101 beside .*DATAFORGE_OUTPUT_ROOT.*--parent-root"):
        config.setup().selected()


def test_the_mesh_rows_are_every_third_label_row_across_forward_batches(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class Model(torch.nn.Module):
        """Every vertex and joint at the row's ``transl``."""

        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("faces_tensor", torch.zeros((20908, 3), dtype=torch.int64))

        def forward(self, *, transl: torch.Tensor, **_: torch.Tensor) -> SimpleNamespace:
            return SimpleNamespace(joints=transl[:, None].expand(-1, 144, -1), vertices=transl[:, None].expand(-1, 10475, -1))

    monkeypatch.setattr(assemblyhands_x_body, "neutral_layer", lambda *_args: Model())
    rows: int = FORWARD_BATCH + 5  # the batch is no multiple of 3, so the second one starts between two mesh rows
    labels: SmplxLabels = read_labels(write_labels(tmp_path / "a.npz", label_arrays(rows)))
    posed = assemblyhands_x_body.pose_body(labels, tmp_path)
    assert posed.mesh_rows.tolist() == list(range(0, rows, 3))
    np.testing.assert_array_equal(posed.vertices[:, 0], labels.transl[posed.mesh_rows])


def test_convert_refuses_nothing_of_the_parents_and_leaves_soma_to_the_gpu_step(config: AssemblyhandsXConfig, tmp_path: Path) -> None:
    dataset = config.setup()
    identity, _ = dataset.selected()[0]
    targets, pending = dataset.pending_layers(identity, force=True, roots=[config.root])
    assert pending == [paths.BODY_POSE_LAYER, paths.BODY_MESH_LAYER, paths.PROJECTIONS_LAYER, "soma"]
    assert targets["base"] == tmp_path / f"tier/assembly101/base/{identity.recording_id}.rrd"
    command: list[str] = dataset.gpu_command((SEQUENCES[0],))
    assert command[command.index("--root") + 1] == str(config.root)
    assert command[-2:] == ["--sequences", SEQUENCES[0]]
