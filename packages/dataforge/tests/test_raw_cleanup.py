"""``dataforge-convert`` deletes a sequence's raw files once its layers are written, unless ``--keep-raw``."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import rerun as rr

from dataforge import paths
from dataforge.apis import convert
from dataforge.datasets.robocap import RobocapConfig, RobocapDataset
from dataforge.identity import SequenceIdentity


def run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, keep_raw: bool = False, failing: str | None = None, outside: bool = False, gpu_reads_raw: bool = False
) -> list[str]:
    """Convert sequences ``s0`` and ``s1``: each has its own raw file, both share ``shared.bin``. Returns what each convert saw."""
    raw: Path = tmp_path / "raw"
    for name in ("s0/own.bin", "s1/own.bin", "shared.bin"):
        (raw / name).parent.mkdir(parents=True, exist_ok=True)
        (raw / name).write_bytes(b"x")
    monkeypatch.setenv("DATAFORGE_OUTPUT_ROOT", str(tmp_path / "out"))
    identities = [SequenceIdentity("robocap", (f"s{index}",)) for index in range(2)]
    monkeypatch.setattr(RobocapDataset, "discover", lambda self: [(identity, identity.parts[0]) for identity in identities])

    def raw_files(self: RobocapDataset, identity: SequenceIdentity, source: str) -> tuple[Path, ...]:
        return (raw / source / "own.bin", (tmp_path / "elsewhere.bin") if outside else raw / "shared.bin")

    seen: list[str] = []

    def fake_convert(self: RobocapDataset, identity: SequenceIdentity, source: str, *, force: bool) -> Path:
        seen.append(f"{source}: shared {'present' if (raw / 'shared.bin').exists() else 'gone'}")
        if source == failing:
            raise RuntimeError("bad sequence")
        target = paths.rrd_path(tmp_path / "out", layer="base", identity=identity)
        with self.layer_recording(identity, "base", target) as recording:
            recording.send_property("capture", rr.AnyValues(num_frames=1))
            rr.send_columns("/value", indexes=[rr.TimeColumn("video_time", duration=[0.0])], columns=rr.Scalars.columns(scalars=[0.0]), recording=recording)
        return target

    monkeypatch.setattr(RobocapDataset, "raw_files", raw_files)
    monkeypatch.setattr(RobocapDataset, "convert", fake_convert)
    monkeypatch.setattr(RobocapDataset, "gpu_reads_raw", gpu_reads_raw)
    if gpu_reads_raw:  # one GPU layer, "gpu", that convert leaves to the GPU step (``write_gpu_layer`` stands in for it)
        monkeypatch.setattr(RobocapDataset, "layers", (*paths.LAYERS, "gpu"))
        monkeypatch.setattr(RobocapDataset, "gpu_layers", ("gpu",))
    convert.main(convert.Config(dataset=RobocapConfig(root=raw), keep_raw=keep_raw))
    return seen


def test_a_converted_sequence_leaves_no_raw_file_and_shared_ones_go_after_their_last_user(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert run(tmp_path, monkeypatch) == ["s0: shared present", "s1: shared present"]
    assert (tmp_path / "raw").is_dir()
    assert list((tmp_path / "raw").iterdir()) == []


def test_a_failed_sequence_keeps_its_raw_files_and_the_shared_ones(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(SystemExit, match="1 of 2"):
        run(tmp_path, monkeypatch, failing="s1")
    left: list[str] = sorted(path.relative_to(tmp_path / "raw").as_posix() for path in (tmp_path / "raw").rglob("*") if path.is_file())
    assert left == ["s1/own.bin", "shared.bin"]


def test_keep_raw_keeps_every_raw_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run(tmp_path, monkeypatch, keep_raw=True)
    assert sorted(path.name for path in (tmp_path / "raw").rglob("*.bin")) == ["own.bin", "own.bin", "shared.bin"]


def test_a_raw_file_outside_the_raw_root_is_refused_before_any_convert(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "elsewhere.bin").write_bytes(b"x")
    with pytest.raises(ValueError, match="outside"):
        run(tmp_path, monkeypatch, outside=True)
    assert (tmp_path / "elsewhere.bin").is_file()


def test_a_dataset_keeps_its_raw_files_unless_it_names_them() -> None:
    dataset = RobocapConfig().setup()
    assert dataset.raw_files(SequenceIdentity("robocap", ("s0",)), object()) == ()


def test_raw_removal_never_touches_a_path_outside_the_root_through_a_symlink(tmp_path: Path) -> None:
    """``raw/session`` links outside the root and ``outside/frame`` links back in: nothing outside may be deleted."""
    raw, outside = tmp_path / "raw", tmp_path / "outside"
    raw.mkdir()
    outside.mkdir()
    (raw / "retained").write_bytes(b"x")
    (raw / "session").symlink_to(outside)
    (outside / "frame").symlink_to(raw / "retained")
    paths.remove_raw(raw / "session" / "frame", root=raw)
    assert outside.is_dir() and (outside / "frame").is_symlink()


def test_a_partial_umetrack_rebuild_keeps_the_raw_files_its_other_layers_read(tmp_path: Path) -> None:
    from dataforge.datasets.umetrack import UmetrackConfig

    identity = SequenceIdentity("umetrack", ("real", "hand_hand", "training", "user_03", "recording_05"))
    source = tmp_path / "real/hand_hand/training/user_03/recording_05.json"
    assert UmetrackConfig(root=tmp_path).setup().raw_files(identity, source) != ()
    assert UmetrackConfig(root=tmp_path, only_layers=("base", "projections")).setup().raw_files(identity, source) == ()


def test_epfl_names_only_the_raw_files_under_its_root(tmp_path: Path) -> None:
    """A separate ``--video-root`` is not the raw root: its videos stay, the poses and annotations under ``root`` go."""
    from dataforge.datasets.epfl import EpflConfig

    dataset = EpflConfig(root=tmp_path / "raw", video_root=tmp_path / "videos").setup()
    files = dataset.raw_files(SequenceIdentity("epfl", ("train", "YH2040", "s")), "train/YH2040/s")
    assert files and all(path.is_relative_to(tmp_path / "raw") for path in files)


def raw_left(tmp_path: Path) -> list[str]:
    return sorted(path.relative_to(tmp_path / "raw").as_posix() for path in (tmp_path / "raw").rglob("*") if path.is_file())


def test_a_dataset_whose_gpu_step_reads_the_raw_keeps_it_through_convert(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Catches convert deleting FORM-HOI's extracted episodes before ``dataforge-form-hoi-body`` reads their SOMA parameters:
    the tier then registered the episodes without a ``soma`` layer, and writing it later meant downloading the raw again."""
    run(tmp_path, monkeypatch, gpu_reads_raw=True)
    assert raw_left(tmp_path) == ["s0/own.bin", "s1/own.bin", "shared.bin"]


def write_gpu_layer(
    tmp_path: Path, sequence: str, content: bytes | None = None, *, recording_id: str | None = None, frames: int = 1, lod: str | None = None
) -> None:
    """What the GPU step leaves for one segment: a real ``gpu`` layer rrd (or raw ``content`` bytes when specified)."""
    target: Path = tmp_path / "out" / "gpu" / f"robocap__{sequence}.rrd"
    target.parent.mkdir(parents=True, exist_ok=True)
    if content is not None:
        target.write_bytes(content)
        return
    with rr.RecordingStream("test", recording_id=recording_id or f"robocap__{sequence}") as recording:
        recording.save(target, write_footer=True)
        if lod is not None:
            recording.send_property("gpu", rr.AnyValues(lod=lod))
        if frames > 0:
            rr.send_columns(
                "/gpu/values",
                indexes=[rr.TimeColumn("video_time", duration=[float(i) for i in range(frames)])],
                columns=rr.Scalars.columns(scalars=[0.0] * frames),
                recording=recording,
            )


def test_the_tier_deletes_the_raw_after_the_gpu_step_but_not_a_failed_segments(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Catches the raw kept for the GPU step never deleted, and a file a failed segment shares deleted with the others."""
    from dataforge.apis.tier import remove_converted_raw

    run(tmp_path, monkeypatch, gpu_reads_raw=True)
    write_gpu_layer(tmp_path, "s0")
    remove_converted_raw(RobocapConfig(root=tmp_path / "raw").setup(), ["robocap__s0"])
    assert raw_left(tmp_path) == ["s1/own.bin", "shared.bin"]


def test_a_gpu_step_that_wrote_nothing_leaves_the_raw_and_fails_the_tier(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Catches N-P1-1: ``dataforge-form-hoi-body`` read another raw root, wrote no ``soma`` layer and exited 0, and the
    cleanup then deleted every converted episode's raw, the only input of that layer. A segment keeps its raw unless each
    GPU layer is written and non-empty, and the cleanup fails naming the segments without one."""
    from dataforge.apis.tier import remove_converted_raw

    run(tmp_path, monkeypatch, gpu_reads_raw=True)
    write_gpu_layer(tmp_path, "s1", content=b"")  # an empty file is not a written layer
    with pytest.raises(SystemExit, match=r"(?s)robocap__s0: gpu.*robocap__s1: gpu"):
        remove_converted_raw(RobocapConfig(root=tmp_path / "raw").setup(), ["robocap__s0", "robocap__s1"])
    assert raw_left(tmp_path) == ["s0/own.bin", "s1/own.bin", "shared.bin"]


def test_a_dropped_gpu_layer_keeps_the_raw(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Catches the cleanup taking a layer whose newest version is a ``DROPPED`` tombstone (a rebuild that no longer has it)
    for a written GPU layer, through the older ``.rrd`` beneath it, and deleting the raw that layer needs."""
    from dataforge.apis.tier import remove_converted_raw

    run(tmp_path, monkeypatch, gpu_reads_raw=True)
    write_gpu_layer(tmp_path, "s0")
    paths.drop_layer(tmp_path / "out" / "gpu" / "robocap__s0.rrd", stamp="20991231-000000-000000")
    with pytest.raises(SystemExit, match=r"robocap__s0: gpu \(no file\)"):
        remove_converted_raw(RobocapConfig(root=tmp_path / "raw").setup(), ["robocap__s0"])
    assert raw_left(tmp_path) == ["s0/own.bin", "s1/own.bin", "shared.bin"]


def write_gpu_layer_with_lod(tmp_path: Path, sequence: str, lod: str, *, frames: int = 1, recording_id: str | None = None) -> None:
    """A real ``gpu`` layer rrd whose properties say its level of detail (``gpu:lod``), as the ``soma`` layer's do."""
    write_gpu_layer(tmp_path, sequence, lod=lod, frames=frames, recording_id=recording_id)


def test_a_gpu_layer_must_match_recording_id_and_have_temporal_frames(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Catches P0-2: property-only, wrong recording_id, missing base count, duplicate indices, extra rows, wrong
    component, or missing static topology must never authorize deleting raw."""
    import numpy as np

    from dataforge.apis.tier import remove_converted_raw
    from dataforge.layer_validation import LayerSpec

    run(tmp_path, monkeypatch, gpu_reads_raw=True)
    monkeypatch.setattr(RobocapDataset, "gpu_layer_specs", {"gpu": LayerSpec(properties={"gpu:lod": "xlo"})})
    # Property-only file (no temporal rows) must keep the raw.
    write_gpu_layer_with_lod(tmp_path, "s0", "xlo", frames=0)
    with pytest.raises(SystemExit, match=r"robocap__s0: gpu \(no temporal data\)"):
        remove_converted_raw(RobocapConfig(root=tmp_path / "raw").setup(), ["robocap__s0"])
    assert raw_left(tmp_path) == ["s0/own.bin", "s1/own.bin", "shared.bin"]
    # Wrong recording_id must keep the raw.
    write_gpu_layer_with_lod(tmp_path, "s0", "xlo", frames=1, recording_id="robocap__other")
    with pytest.raises(SystemExit, match=r"robocap__s0: gpu \(wrong recording_id"):
        remove_converted_raw(RobocapConfig(root=tmp_path / "raw").setup(), ["robocap__s0"])
    assert raw_left(tmp_path) == ["s0/own.bin", "s1/own.bin", "shared.bin"]
    # Base missing capture:num_frames must keep the raw.
    base = tmp_path / "out" / "base" / "robocap__s0.rrd"
    with rr.RecordingStream("test", recording_id="robocap__s0") as rec:
        rec.save(base, write_footer=True)
        rr.send_columns("/value", indexes=[rr.TimeColumn("video_time", duration=[0.0])], columns=rr.Scalars.columns(scalars=[0.0]), recording=rec)
    write_gpu_layer_with_lod(tmp_path, "s0", "xlo", frames=1)
    with pytest.raises(SystemExit, match=r"base missing positive capture:num_frames"):
        remove_converted_raw(RobocapConfig(root=tmp_path / "raw").setup(), ["robocap__s0"])
    assert raw_left(tmp_path) == ["s0/own.bin", "s1/own.bin", "shared.bin"]
    # Base with capture:num_frames=5 and 30 Hz frame clock rejects duplicate indices, extra rows, wrong component, missing/empty static, or wrong video_time.
    from dataforge import logging_toolkit as lt
    from dataforge.clocks import frame_times

    base_ids: np.ndarray = np.arange(5, dtype=np.int64)
    base_times: np.ndarray = frame_times(base_ids, 30)
    with rr.RecordingStream("test", recording_id="robocap__s0") as rec:
        rec.save(base, write_footer=True)
        rec.send_property("capture", rr.AnyValues(num_frames=5))
        rr.send_columns(
            "/value",
            indexes=[lt.frame_index_column(base_ids), lt.time_column(base_times)],
            columns=rr.Scalars.columns(scalars=[0.0] * 5),
            recording=rec,
        )
    monkeypatch.setattr(
        RobocapDataset,
        "gpu_layer_specs",
        {
            "gpu": LayerSpec(
                properties={"gpu:lod": "xlo"},
                temporal_components={"/gpu/mesh": ("Mesh3D:vertex_positions",)},
                static_components={"/gpu/mesh": ("Mesh3D:triangle_indices",)},
            )
        },
    )
    target = tmp_path / "out" / "gpu" / "robocap__s0.rrd"

    def write_mesh(
        frame_ids: list[int],
        *,
        with_static: bool = True,
        empty_static: bool = False,
        wrong_comp: bool = False,
        zero_times: bool = False,
        wrong_rate: bool = False,
        empty_verts: bool = False,
    ) -> None:
        with rr.RecordingStream("test", recording_id="robocap__s0") as rec:
            rec.save(target, write_footer=True)
            rec.send_property("gpu", rr.AnyValues(lod="xlo"))
            if with_static:
                tris: list[list[int]] = [] if empty_static else [[0, 1, 2]]
                rr.log("/gpu/mesh", rr.Mesh3D.from_fields(triangle_indices=tris), static=True, recording=rec)
            ids_arr: np.ndarray = np.array(frame_ids, dtype=np.int64)
            if zero_times:
                times_ns: np.ndarray = np.zeros(len(frame_ids), dtype=np.int64)
            elif wrong_rate:
                times_ns = ids_arr * 1_000_000_000  # 1 Hz [0, 1s, 2s, ...] instead of base's 30 Hz clock
            else:
                times_ns = frame_times(ids_arr, 30)
            idx = [lt.frame_index_column(ids_arr), lt.time_column(times_ns)]
            if wrong_comp:
                rr.send_columns("/gpu/mesh", indexes=idx, columns=rr.Scalars.columns(scalars=[0.0] * len(frame_ids)), recording=rec)
            elif empty_verts:
                verts = np.zeros((0, 3), dtype=np.float32)
                rr.send_columns("/gpu/mesh", indexes=idx, columns=rr.Mesh3D.columns(vertex_positions=verts).partition([0] * len(frame_ids)), recording=rec)
            else:
                verts = np.zeros((len(frame_ids), 3, 3), dtype=np.float32)
                rr.send_columns("/gpu/mesh", indexes=idx, columns=rr.Mesh3D.columns(vertex_positions=verts.reshape(-1, 3)).partition([3] * len(frame_ids)), recording=rec)

    write_mesh([0, 1, 2, 3, 3])
    with pytest.raises(SystemExit, match=r"incomplete frames for /gpu/mesh:Mesh3D:vertex_positions"):
        remove_converted_raw(RobocapConfig(root=tmp_path / "raw").setup(), ["robocap__s0"])
    write_mesh([0, 1, 2, 3, 4, 5])
    with pytest.raises(SystemExit, match=r"incomplete frames for /gpu/mesh:Mesh3D:vertex_positions"):
        remove_converted_raw(RobocapConfig(root=tmp_path / "raw").setup(), ["robocap__s0"])
    write_mesh([0, 1, 2, 3, 4], wrong_comp=True)
    with pytest.raises(SystemExit, match=r"missing temporal component /gpu/mesh:Mesh3D:vertex_positions"):
        remove_converted_raw(RobocapConfig(root=tmp_path / "raw").setup(), ["robocap__s0"])
    write_mesh([0, 1, 2, 3, 4], with_static=False)
    with pytest.raises(SystemExit, match=r"missing static /gpu/mesh components"):
        remove_converted_raw(RobocapConfig(root=tmp_path / "raw").setup(), ["robocap__s0"])
    write_mesh([0, 1, 2, 3, 4], empty_static=True)
    with pytest.raises(SystemExit, match=r"missing static /gpu/mesh components"):
        remove_converted_raw(RobocapConfig(root=tmp_path / "raw").setup(), ["robocap__s0"])
    write_mesh([0, 1, 2, 3, 4], zero_times=True)
    with pytest.raises(SystemExit, match=r"mismatched video_time"):
        remove_converted_raw(RobocapConfig(root=tmp_path / "raw").setup(), ["robocap__s0"])
    write_mesh([0, 1, 2, 3, 4], wrong_rate=True)
    with pytest.raises(SystemExit, match=r"mismatched video_time"):
        remove_converted_raw(RobocapConfig(root=tmp_path / "raw").setup(), ["robocap__s0"])
    write_mesh([0, 1, 2, 3, 4], empty_verts=True)
    with pytest.raises(SystemExit, match=r"missing temporal component /gpu/mesh:Mesh3D:vertex_positions"):
        remove_converted_raw(RobocapConfig(root=tmp_path / "raw").setup(), ["robocap__s0"])
    assert raw_left(tmp_path) == ["s0/own.bin", "s1/own.bin", "shared.bin"]
    # Exact 0..4 frames + matching 30 Hz timestamps + non-empty vertices & static topology deletes the raw.
    write_mesh([0, 1, 2, 3, 4])
    remove_converted_raw(RobocapConfig(root=tmp_path / "raw").setup(), ["robocap__s0"])
    assert raw_left(tmp_path) == ["s1/own.bin", "shared.bin"]


def test_stale_registered_gpu_layer_refuses_silent_skip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Catches P1-5: a local versioned GPU rebuild must not silently SKIP-register when catalog holds the older file,
    even with no raw directory left on disk (never relies on dataset.selected())."""
    import pyarrow as pa

    from dataforge.apis import tier as tier_api
    from dataforge.datasets.form_hoi import FormHoiConfig

    monkeypatch.setenv("DATAFORGE_OUTPUT_ROOT", str(tmp_path / "out"))
    old_soma = tmp_path / "out" / "soma" / "form-hoi__ep1.rrd"
    new_soma = tmp_path / "out" / "soma" / "v20991231-000000-000000" / "form-hoi__ep1.rrd"
    old_soma.parent.mkdir(parents=True, exist_ok=True)
    new_soma.parent.mkdir(parents=True, exist_ok=True)
    old_soma.write_bytes(b"old")
    new_soma.write_bytes(b"new")

    class FakeQuery:
        def select(self, *cols: str) -> FakeQuery:
            return self

        def to_arrow_table(self) -> pa.Table:
            return pa.table(
                {
                    "rerun_segment_id": ["form-hoi__ep1"],
                    "rerun_layer_names": [["soma"]],
                    "rerun_storage_urls": [[old_soma.as_uri()]],
                }
            )

    class FakeEntry:
        def segment_table(self) -> FakeQuery:
            return FakeQuery()

    class FakeClient:
        def __init__(self, url: str) -> None:
            pass

        def get_dataset(self, name: str) -> FakeEntry:
            return FakeEntry()

    monkeypatch.setattr(tier_api, "CatalogClient", FakeClient)
    ds = FormHoiConfig(root=tmp_path / "raw").setup()
    with pytest.raises(SystemExit, match=r"dataforge-register --replace"):
        tier_api.check_stale_catalog_gpu_layers(ds, ["form-hoi__ep1"], tier="smoke", catalog_url="rerun+http://127.0.0.1:1")

    # Absent catalog dataset (first-time tier creation) returns cleanly; transient catalog errors propagate (never fail open).
    class MissingDatasetClient:
        def __init__(self, url: str) -> None:
            pass

        def get_dataset(self, name: str) -> object:
            raise LookupError(f"No dataset found with name {name!r}")

    monkeypatch.setattr(tier_api, "CatalogClient", MissingDatasetClient)
    tier_api.check_stale_catalog_gpu_layers(ds, ["form-hoi__ep1"], tier="smoke", catalog_url="rerun+http://127.0.0.1:1")

    class BrokenCatalogClient:
        def __init__(self, url: str) -> None:
            pass

        def get_dataset(self, name: str) -> object:
            raise ConnectionError("catalog unavailable")

    monkeypatch.setattr(tier_api, "CatalogClient", BrokenCatalogClient)
    with pytest.raises(ConnectionError, match="catalog unavailable"):
        tier_api.check_stale_catalog_gpu_layers(ds, ["form-hoi__ep1"], tier="smoke", catalog_url="rerun+http://127.0.0.1:1")


def test_a_gpu_layer_of_an_older_layout_keeps_the_raw(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Catches W9 P2-1: any existing version of a GPU layer counted as written, so a ``soma`` layer left at ``low`` from before
    the ``xlo`` layout let the cleanup delete the raw the new layer still needs. A layer of the current layout lets it go."""
    from dataforge.apis.tier import remove_converted_raw
    from dataforge.layer_validation import LayerSpec

    run(tmp_path, monkeypatch, gpu_reads_raw=True)
    monkeypatch.setattr(RobocapDataset, "gpu_layer_specs", {"gpu": LayerSpec(properties={"gpu:lod": "xlo"})})
    write_gpu_layer_with_lod(tmp_path, "s0", "low")
    with pytest.raises(SystemExit, match=r"robocap__s0: gpu \(older layout: gpu:lod 'low', expected 'xlo'\)"):
        remove_converted_raw(RobocapConfig(root=tmp_path / "raw").setup(), ["robocap__s0"])
    assert raw_left(tmp_path) == ["s0/own.bin", "s1/own.bin", "shared.bin"]
    write_gpu_layer_with_lod(tmp_path, "s0", "xlo")
    remove_converted_raw(RobocapConfig(root=tmp_path / "raw").setup(), ["robocap__s0"])
    assert raw_left(tmp_path) == ["s1/own.bin", "shared.bin"]


def test_form_hoi_takes_only_an_xlo_soma_layer_as_written() -> None:
    """Catches the FORM-HOI cleanup accepting a ``soma`` layer of any level of detail (W9 P2-1)."""
    from dataforge.datasets.form_hoi import FormHoiDataset

    assert FormHoiDataset.gpu_layer_specs["soma"].properties == {"soma:lod": "xlo"}


def test_the_cleanup_deletes_the_segments_with_their_gpu_layer_and_keeps_the_others(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Catches one segment without its GPU layer making the cleanup keep (or delete) every segment's raw."""
    from dataforge.apis.tier import remove_converted_raw

    run(tmp_path, monkeypatch, gpu_reads_raw=True)
    write_gpu_layer(tmp_path, "s0")
    with pytest.raises(SystemExit, match=r"robocap__s1: gpu"):
        remove_converted_raw(RobocapConfig(root=tmp_path / "raw").setup(), ["robocap__s0", "robocap__s1"])
    assert raw_left(tmp_path) == ["s1/own.bin", "shared.bin"]


def test_form_hoi_runs_its_own_gpu_step_and_gsi_keeps_dataforge_soma_x() -> None:
    """Catches the tier running ``dataforge-soma-x --dataset form-hoi`` (it has no FORM-HOI reader) instead of the body step,
    and (N-P1-1) the body step reading the default raw root while the tier converted under an explicit ``--root``."""
    from dataforge.datasets.form_hoi import FormHoiConfig
    from dataforge.datasets.gsi_robocap import GsiRobocapConfig

    form_hoi = FormHoiConfig(root=Path("/elsewhere/form-hoi")).setup()
    assert form_hoi.gpu_layers == ("soma",) and form_hoi.gpu_reads_raw
    assert form_hoi.gpu_command(("a",)) == [
        "pixi", "run", "--frozen", "-e", "dataforge-soma-x", "dataforge-form-hoi-body", "--root", "/elsewhere/form-hoi", "--sequences", "a"
    ]  # fmt: skip
    gsi = GsiRobocapConfig().setup()
    assert not gsi.gpu_reads_raw
    assert gsi.gpu_command(None) == ["pixi", "run", "--frozen", "-e", "dataforge-soma-x", "dataforge-soma-x", "--dataset", gsi.config.name]


def test_the_tier_runs_the_gpu_step_then_the_raw_cleanup_and_no_cleanup_after_a_failed_step(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Catches the tier deleting the raw before the GPU step read it, or after the step failed (N-P2-4): the order is convert,
    GPU step, raw cleanup, register; a failed step stops the tier with the raw in place; ``--keep-raw`` skips the cleanup."""
    import subprocess

    from dataforge.apis import tier as tier_api
    from dataforge.datasets.form_hoi import FormHoiConfig

    steps: list[str] = []
    failing: list[bool] = [False]

    real_run = subprocess.run

    def gpu_step(command: list[str], **kwargs: object) -> object:
        if command[0] != "pixi":  # the run record's git calls
            return real_run(command, **kwargs)  # pyrefly: ignore[no-matching-overload]
        steps.append(command[5])
        if failing[0]:
            raise subprocess.CalledProcessError(1, command)
        return None

    class MissingDatasetClient:
        def __init__(self, url: str) -> None:
            pass

        def get_dataset(self, name: str) -> object:
            steps.append(f"catalog-check {name}")
            raise LookupError(f"No dataset found with name {name!r}")

    monkeypatch.setattr(tier_api, "CatalogClient", MissingDatasetClient)
    monkeypatch.setattr(tier_api.tiers, "pick", lambda dataset, tier, confirm: (dataset, []))
    # The raw-space refusal is tested on its own; this test is about the step order, so the host's free disk must not decide it.
    real_disk_usage = shutil.disk_usage
    monkeypatch.setattr(tier_api.shutil, "disk_usage", lambda path: real_disk_usage(path)._replace(free=10**15))
    monkeypatch.setattr(tier_api, "convert_overlapped", lambda *args: (steps.append("convert"), tier_api.Overlap(converted=["form-hoi__a"]))[1])
    monkeypatch.setattr(tier_api.subprocess, "run", gpu_step)
    monkeypatch.setattr(tier_api, "remove_converted_raw", lambda dataset, converted: steps.append(f"raw cleanup {converted}"))
    monkeypatch.setattr(tier_api.register, "main", lambda config: steps.append("register"))
    monkeypatch.setattr(tier_api.preview, "main", lambda config: steps.append("preview"))

    def run(*, keep_raw: bool = False) -> None:
        steps.clear()
        tier_api.main(tier_api.Config(catalog_url="rerun+http://127.0.0.1:1", dataset=FormHoiConfig(root=tmp_path / "raw"), keep_raw=keep_raw))

    run()
    assert steps == ["convert", "dataforge-form-hoi-body", "catalog-check dataforge-form-hoi-smoke", "raw cleanup ['form-hoi__a']", "register", "preview", "register"]
    run(keep_raw=True)
    assert steps == ["convert", "dataforge-form-hoi-body", "catalog-check dataforge-form-hoi-smoke", "register", "preview", "register"]
    failing[0] = True
    with pytest.raises(subprocess.CalledProcessError):
        run()
    assert steps == ["convert", "dataforge-form-hoi-body"]


def test_a_tier_that_holds_the_raw_for_its_gpu_step_says_so_and_refuses_a_selection_that_does_not_fit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Catches N-P2-1: FORM-HOI keeps the whole selection's raw until ``dataforge-form-hoi-body`` has run, which the
    ``(ahead + 1) x batch-gb`` bound of the tier docstring hid; a full tier is 4.5 TB of raw."""
    from collections import namedtuple

    from dataforge.apis import tier as tier_api
    from dataforge.datasets.base import RemoteSequence
    from dataforge.datasets.form_hoi import FormHoiConfig

    usage = namedtuple("usage", "total used free")
    monkeypatch.setenv("DATAFORGE_OUTPUT_ROOT", str(tmp_path / "out"))
    dataset = FormHoiConfig(root=tmp_path / "raw").setup()
    rows = [RemoteSequence(key, 300 * 10**9, (key,), "g") for key in ("a", "b")]
    # Two 300 GB rows on same disk: 600 GB raw + 72 GB output + 300 GB transient tar = 972 GB (+ 100 GB floor = 1072 GB).
    monkeypatch.setattr(tier_api.shutil, "disk_usage", lambda path: usage(0, 0, 1100 * 10**9))
    tier_api.hold_raw_for_gpu_step(dataset, rows)
    assert "holds the raw of all 2 row(s) until that step has run" in capsys.readouterr().out
    monkeypatch.setattr(tier_api.shutil, "disk_usage", lambda path: usage(0, 0, 1000 * 10**9))
    with pytest.raises(SystemExit, match="does not fit"):
        tier_api.hold_raw_for_gpu_step(dataset, rows)


def test_tier_scopes_gpu_and_register_to_converted_tier_selection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Catches P0-1: tiers.pick() narrows smoke/small to specific sequences while config.dataset.sequences stays None;
    the GPU step, cleanup, register and preview must receive only the converted recording IDs, never unrelated raw episodes."""
    import subprocess
    from dataclasses import replace

    from dataforge.apis import tier as tier_api
    from dataforge.datasets.form_hoi import FormHoiConfig

    seen_gpu: list[list[str]] = []
    seen_reg: list[tuple[str, ...] | None] = []
    seen_prev: list[tuple[str, ...] | None] = []
    real_run = subprocess.run

    def fake_run(command: list[str], **kwargs: object) -> object:
        if command[0] != "pixi":
            return real_run(command, **kwargs)  # pyrefly: ignore[no-matching-overload]
        seen_gpu.append(command)
        return None

    picked = replace(FormHoiConfig(root=tmp_path / "raw"), sequences=("ep_ok", "ep_fail"))
    monkeypatch.setattr(tier_api.tiers, "pick", lambda dataset, tier, confirm: (picked, []))
    from dataforge.datasets.form_hoi import FormHoiDataset

    seen_catalog: list[str] = []

    class MissingDatasetClient:
        def __init__(self, url: str) -> None:
            pass

        def get_dataset(self, name: str) -> object:
            seen_catalog.append(name)
            raise LookupError(f"No dataset found with name {name!r}")

    monkeypatch.setattr(tier_api, "CatalogClient", MissingDatasetClient)
    monkeypatch.setattr(FormHoiDataset, "remote_sequences", lambda self: [])
    real_disk_usage = shutil.disk_usage
    monkeypatch.setattr(tier_api.shutil, "disk_usage", lambda path: real_disk_usage(path)._replace(free=10**15))
    monkeypatch.setattr(
        tier_api, "convert_overlapped", lambda *args: tier_api.Overlap(converted=["form-hoi__ep_ok"], failed={"ep_fail": "boom"})
    )
    monkeypatch.setattr(tier_api.subprocess, "run", fake_run)
    monkeypatch.setattr(tier_api, "remove_converted_raw", lambda dataset, converted: None)
    monkeypatch.setattr(tier_api.register, "main", lambda cfg: seen_reg.append(cfg.dataset.sequences))
    monkeypatch.setattr(tier_api.preview, "main", lambda cfg: seen_prev.append(cfg.dataset.sequences))

    tier_api.main(tier_api.Config(tier="smoke", catalog_url="rerun+http://127.0.0.1:1", dataset=FormHoiConfig(root=tmp_path / "raw")))
    assert seen_catalog == ["dataforge-form-hoi-smoke"]
    assert seen_gpu and seen_gpu[0][-2:] == ["--sequences", "form-hoi__ep_ok"]
    assert seen_reg == [("form-hoi__ep_ok",), ("form-hoi__ep_ok",)]
    assert seen_prev == [("form-hoi__ep_ok",)]


def form_hoi_hold(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    free_gb: int,
    extracted: tuple[str, ...],
    output_shares_disk: bool,
    converted: tuple[str, ...] | None = None,
) -> None:
    """``hold_raw_for_gpu_step`` on FORM-HOI rows ``a`` and ``b`` of 300 GB each, with ``extracted`` already under the raw root."""
    from collections import namedtuple

    from dataforge.apis import tier as tier_api
    from dataforge.datasets.base import RemoteSequence
    from dataforge.datasets.form_hoi import FormHoiConfig

    usage = namedtuple("usage", "total used free")
    monkeypatch.setenv("DATAFORGE_OUTPUT_ROOT", str(tmp_path / "out"))
    dataset = FormHoiConfig(root=tmp_path / "raw").setup()
    import json

    from dataforge.datasets.form_hoi import EXTRACTED_MANIFEST
    from dataforge.datasets.form_hoi_source import RELEASE_FILES, VIEWS, camera_name

    for key in extracted:
        ep = tmp_path / "raw" / key
        files: list[str] = list(RELEASE_FILES)
        for view in VIEWS:
            cam = camera_name(view)
            files += [f"videos/{cam}.mp4", f"human_masks/{cam}.h5", f"object_masks/{cam}.h5", f"depth/{cam}.h5", f"depth/{cam}.ffv1.abc.mkv"]
        for rel in files:
            p = ep / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"x")
        (ep / EXTRACTED_MANIFEST).write_text(json.dumps({"files": sorted(files)}))
    for key in extracted if converted is None else converted:
        for layer in dataset.layers:
            target = tmp_path / "out" / layer / f"form-hoi__{key}.rrd"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"x")
    monkeypatch.setattr(tier_api.shutil, "disk_usage", lambda path: usage(0, 0, free_gb * 10**9))
    monkeypatch.setattr(tier_api, "same_device", lambda path, other: output_shares_disk)
    tier_api.hold_raw_for_gpu_step(dataset, [RemoteSequence(key, 300 * 10**9, (key,), "g") for key in ("a", "b")])


def test_a_rerun_after_a_failed_gpu_step_counts_only_the_raw_still_to_fetch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Catches W9 P1-1 and P1-4: ``a`` is extracted and converted, so only ``b`` (300 GB raw + 36 GB output + 300 GB
    transient tar = 636 GB) needs to fit above the 100 GB floor (750 GB free fits ``b``, not both rows at 972 GB)."""
    form_hoi_hold(tmp_path, monkeypatch, free_gb=750, extracted=("a",), output_shares_disk=True)


def test_existing_raw_without_output_still_counts_its_output_space(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Catches P1-4: 600 GB of already-extracted raw with no output yet still needs 72 GB of output above the 100 GB floor."""
    with pytest.raises(SystemExit, match="does not fit"):
        form_hoi_hold(tmp_path, monkeypatch, free_gb=130, extracted=("a", "b"), converted=(), output_shares_disk=True)


def test_the_raw_check_counts_the_output_on_the_same_disk(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Catches W9 P1-1 and P1-4: 600 GB raw + 300 GB transient tar (900 GB) fits 1050 GB free on another disk (950 GB
    above floor), while raw + tar + 72 GB output (972 GB) on the same disk does not."""
    with pytest.raises(SystemExit, match="does not fit"):
        form_hoi_hold(tmp_path, monkeypatch, free_gb=1050, extracted=(), output_shares_disk=True)
    form_hoi_hold(tmp_path / "other", monkeypatch, free_gb=1050, extracted=(), output_shares_disk=False)


def test_final_sweep_does_not_unlink_a_raw_file_recreated_after_batch_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A path already unlinked by batch cleanup must only have empty parents pruned at the end, never unlinked again."""
    from concurrent.futures import Future

    from simplecv.run_record import start_run

    from dataforge.apis import tier as tier_api
    from dataforge.apis.convert import ConvertRecord
    from dataforge.datasets.base import RemoteSequence

    raw: Path = tmp_path / "raw"
    (raw / "s0").mkdir(parents=True)
    (raw / "s1").mkdir(parents=True)
    own0: Path = raw / "s0/own.bin"
    own1: Path = raw / "s1/own.bin"
    shared_file: Path = raw / "shared.bin"
    for p in (own0, own1, shared_file):
        p.write_bytes(b"original")
    monkeypatch.setenv("DATAFORGE_OUTPUT_ROOT", str(tmp_path / "out"))

    class _SyncPool:
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            pass

        def __enter__(self) -> "_SyncPool":
            return self

        def __exit__(self, *_args: object) -> None:
            pass

        def submit(self, fn: object, *args: object) -> Future[ConvertRecord]:
            fut: Future[ConvertRecord] = Future()
            assert callable(fn)
            fut.set_result(fn(*args))
            return fut

    def fake_discover(self: RobocapDataset) -> list[tuple[SequenceIdentity, str]]:
        keys = self.config.sequences or ("s0", "s1")
        return [(SequenceIdentity("robocap", (k,)), k) for k in keys]

    def fake_raw_files(self: RobocapDataset, _identity: SequenceIdentity, source: str) -> tuple[Path, ...]:
        return (raw / source / "own.bin", shared_file)

    recreated: list[bool] = [False]

    def fake_convert_in_batch(
        _cfg: object, _run_start: object, identity: SequenceIdentity, _source: object, _version: object
    ) -> ConvertRecord:
        if identity.parts == ("s1",) and not recreated[0]:
            # Batch 0 already unlinked own0 while deferring shared_file; recreate own0 before batch 1 and the final sweep.
            assert not own0.exists()
            assert shared_file.is_file(), "shared file must stay deferred until the final sweep"
            own0.parent.mkdir(parents=True, exist_ok=True)
            own0.write_bytes(b"recreated-during-run")
            recreated[0] = True
        return ConvertRecord(
            dataset="robocap",
            recording_id=identity.recording_id,
            converter_version="test",
            started_at="2026-01-01T00:00:00Z",
            stage_s={},
            total_s=0.0,
            capture_s=None,
            layer_bytes={},
            host="test",
            skipped=False,
        )

    monkeypatch.setattr(RobocapDataset, "download", lambda self: None)
    monkeypatch.setattr(RobocapDataset, "discover", fake_discover)
    monkeypatch.setattr(RobocapDataset, "raw_files", fake_raw_files)
    monkeypatch.setattr(RobocapDataset, "remote_files", lambda self: None)
    monkeypatch.setattr(tier_api, "ProcessPoolExecutor", _SyncPool)
    monkeypatch.setattr(tier_api, "convert_in_batch", fake_convert_in_batch)

    rows = [
        RemoteSequence("s0", 10, ("s0/own.bin",), "g0"),
        RemoteSequence("s1", 10, ("s1/own.bin",), "g1"),
    ]
    cfg = tier_api.Config(tier="smoke", catalog_url="rerun+http://127.0.0.1:1", dataset=RobocapConfig(root=raw), batch_gb=1e-9, processes=1)
    run_start = start_run(cfg, source=Path(__file__), environment="test")
    tier_api.convert_overlapped(RobocapConfig(root=raw), rows, cfg, run_start)

    assert recreated[0]
    assert own0.is_file() and own0.read_bytes() == b"recreated-during-run", "recreated file must not be unlinked twice"
    assert not own1.exists() and not own1.parent.exists(), "unrecreated empty parent should be pruned"
    assert not shared_file.exists(), "deferred shared file must be removed in the final sweep"
