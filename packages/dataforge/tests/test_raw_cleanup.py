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


def write_gpu_layer(tmp_path: Path, sequence: str, content: bytes = b"rrd") -> None:
    """What the GPU step leaves for one segment: its ``gpu`` layer file."""
    target: Path = tmp_path / "out" / "gpu" / f"robocap__{sequence}.rrd"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(content)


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


def write_gpu_layer_with_lod(tmp_path: Path, sequence: str, lod: str) -> None:
    """A real ``gpu`` layer rrd whose properties say its level of detail (``gpu:lod``), as the ``soma`` layer's do."""
    target: Path = tmp_path / "out" / "gpu" / f"robocap__{sequence}.rrd"
    target.parent.mkdir(parents=True, exist_ok=True)
    with rr.RecordingStream("test", recording_id=sequence) as recording:
        recording.save(target)
        recording.send_property("gpu", rr.AnyValues(lod=lod))


def test_a_gpu_layer_of_an_older_layout_keeps_the_raw(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Catches W9 P2-1: any existing version of a GPU layer counted as written, so a ``soma`` layer left at ``low`` from before
    the ``xlo`` layout let the cleanup delete the raw the new layer still needs. A layer of the current layout lets it go."""
    from dataforge.apis.tier import remove_converted_raw

    run(tmp_path, monkeypatch, gpu_reads_raw=True)
    monkeypatch.setattr(RobocapDataset, "gpu_layer_properties", {"gpu": {"gpu:lod": "xlo"}})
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

    assert FormHoiDataset.gpu_layer_properties == {"soma": {"soma:lod": "xlo"}}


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
    assert steps == ["convert", "dataforge-form-hoi-body", "raw cleanup ['form-hoi__a']", "register", "preview", "register"]
    run(keep_raw=True)
    assert steps == ["convert", "dataforge-form-hoi-body", "register", "preview", "register"]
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
    monkeypatch.setattr(tier_api.shutil, "disk_usage", lambda path: usage(0, 0, 800 * 10**9))
    tier_api.hold_raw_for_gpu_step(dataset, rows)
    assert "holds the raw of all 2 row(s) until that step has run" in capsys.readouterr().out
    monkeypatch.setattr(tier_api.shutil, "disk_usage", lambda path: usage(0, 0, 600 * 10**9))
    with pytest.raises(SystemExit, match="does not fit"):
        tier_api.hold_raw_for_gpu_step(dataset, rows)


def form_hoi_hold(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, free_gb: int, extracted: tuple[str, ...], output_shares_disk: bool) -> None:
    """``hold_raw_for_gpu_step`` on FORM-HOI rows ``a`` and ``b`` of 300 GB each, with ``extracted`` already under the raw root."""
    from collections import namedtuple

    from dataforge.apis import tier as tier_api
    from dataforge.datasets.base import RemoteSequence
    from dataforge.datasets.form_hoi import FormHoiConfig

    usage = namedtuple("usage", "total used free")
    dataset = FormHoiConfig(root=tmp_path / "raw").setup()
    for key in extracted:
        (tmp_path / "raw" / key).mkdir(parents=True)
    monkeypatch.setattr(tier_api.shutil, "disk_usage", lambda path: usage(0, 0, free_gb * 10**9))
    monkeypatch.setattr(tier_api, "same_device", lambda path, other: output_shares_disk)
    tier_api.hold_raw_for_gpu_step(dataset, [RemoteSequence(key, 300 * 10**9, (key,), "g") for key in ("a", "b")])


def test_a_rerun_after_a_failed_gpu_step_counts_only_the_raw_still_to_fetch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Catches W9 P1-1: the rerun of a tier whose body step failed was refused, because the check counted the raw it had kept
    on disk (``a``, already extracted) against a free space that this raw had already shrunk. 400 GB free holds ``b`` and
    its output (336 GB) above the 100 GB floor, not both rows (672 GB)."""
    form_hoi_hold(tmp_path, monkeypatch, free_gb=450, extracted=("a",), output_shares_disk=True)


def test_the_raw_check_counts_the_output_on_the_same_disk(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Catches W9 P1-1: the check ignored the converted tree on the raw disk (``final_per_raw`` 0.12 of the raw): 600 GB of
    raw fits 650 GB above the floor, raw plus output (672 GB) does not; on another disk the output does not count."""
    with pytest.raises(SystemExit, match="does not fit"):
        form_hoi_hold(tmp_path, monkeypatch, free_gb=750, extracted=(), output_shares_disk=True)
    form_hoi_hold(tmp_path / "other", monkeypatch, free_gb=750, extracted=(), output_shares_disk=False)
