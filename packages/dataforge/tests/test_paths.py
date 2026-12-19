import re
from pathlib import Path

import pytest

from dataforge import paths
from dataforge.identity import SequenceIdentity
from dataforge.paths import BASE_LAYER, GT_LAYER, SIDECAR_DIR, layer_targets, output_root, raw_root, require_outside, rrd_path, sidecar_path


def test_output_root_defaults_to_package_local_data(monkeypatch) -> None:
    monkeypatch.delenv("DATAFORGE_OUTPUT_ROOT", raising=False)
    root: Path = output_root()
    assert root == Path("data/dataforge/rrd")


def test_output_root_env_override(monkeypatch) -> None:
    monkeypatch.setenv("DATAFORGE_OUTPUT_ROOT", "/mnt/nas/datasets/dataforge/rrd")
    assert output_root() == Path("/mnt/nas/datasets/dataforge/rrd")


def test_raw_root_defaults_and_overrides(monkeypatch) -> None:
    monkeypatch.delenv("DATAFORGE_RAW_ROOT", raising=False)
    assert raw_root() == Path("data/raw")
    monkeypatch.setenv("DATAFORGE_RAW_ROOT", "/mnt/nas/datasets")
    assert raw_root() == Path("/mnt/nas/datasets")


def test_rrd_paths_are_layer_major() -> None:
    identity: SequenceIdentity = SequenceIdentity(dataset="msd", parts=("MI_valid_01",))
    root: Path = Path("/out")
    assert rrd_path(root, layer=BASE_LAYER, identity=identity) == root / "base" / f"{identity.recording_id}.rrd"
    assert rrd_path(root, layer=GT_LAYER, identity=identity) == root / "gt" / f"{identity.recording_id}.rrd"


def test_sidecars_are_grouped_per_recording_and_are_not_a_layer() -> None:
    """A sidecar is an *input* a derived layer rebuilds from, so it sits outside the layers.

    Keyed by recording id rather than by layer, because one sequence's sidecars
    serve every derived layer of it; ``register`` walks ``LAYERS`` and so never
    sees this directory.
    """
    identity: SequenceIdentity = SequenceIdentity(dataset="msd-index", parts=("MIO_others", "MIO09"))
    root: Path = Path("/out")

    assert sidecar_path(root, identity, "gt.csv") == root / "sidecars" / identity.recording_id / "gt.csv"
    assert SIDECAR_DIR not in (BASE_LAYER, GT_LAYER)


def test_layer_targets_keep_previews_in_their_own_tree(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("DATAFORGE_OUTPUT_ROOT", str(tmp_path))
    identity: SequenceIdentity = SequenceIdentity(dataset="hocap", parts=("subject_5", "test"))
    full: dict[str, Path] = layer_targets(identity, (BASE_LAYER, GT_LAYER), frame_limit=None)
    limited: dict[str, Path] = layer_targets(identity, (BASE_LAYER, GT_LAYER), frame_limit=2)
    assert list(full) == list(limited) == [BASE_LAYER, GT_LAYER]
    assert full[BASE_LAYER] == rrd_path(tmp_path, layer=BASE_LAYER, identity=identity)
    assert limited[BASE_LAYER] == rrd_path(tmp_path / "preview-first2", layer=BASE_LAYER, identity=identity)
    with pytest.raises(ValueError, match="frame_limit must be positive, got 0"):
        layer_targets(identity, (BASE_LAYER,), frame_limit=0)


def test_require_outside_follows_symlinks_into_protected_roots(tmp_path: Path) -> None:
    raw: Path = tmp_path / "raw"
    raw.mkdir()
    (tmp_path / "out").symlink_to(raw, target_is_directory=True)
    require_outside([tmp_path / "elsewhere" / "base.rrd"], roots=[raw])
    with pytest.raises(ValueError, match="refusing to write beneath protected input"):
        require_outside([tmp_path / "elsewhere" / "base.rrd", tmp_path / "out" / "base.rrd"], roots=[raw])


def test_every_layer_name_is_distinct_and_the_nas_is_a_protected_root() -> None:
    layers = [value for name, value in vars(paths).items() if name.endswith("_LAYER")]
    assert {paths.BODY_POSE_LAYER, paths.BODY_MESH_LAYER, paths.ACTIONS_LAYER} <= set(layers)
    assert len(set(layers)) == len(layers)
    assert all(re.fullmatch(r"[a-z]+(_[a-z]+)*", layer) for layer in layers)
    with pytest.raises(ValueError, match="refusing to write beneath protected input"):
        require_outside([paths.NAS_ROOT / "dataforge" / "rrd"], roots=[paths.NAS_ROOT])


def test_the_nas_work_share_is_writable_but_raw_trees_inside_it_stay_protected() -> None:
    work: Path = Path("/mnt/nas/ssd-8tb")
    require_outside([work / "selfcap" / "runs" / "easy26"], roots=paths.NAS_RAW_ROOTS)
    for raw in paths.NAS_RAW_ROOTS:
        with pytest.raises(ValueError, match="refusing to write beneath protected input"):
            require_outside([raw / "rrd"], roots=paths.NAS_RAW_ROOTS)
    with pytest.raises(ValueError, match="refusing to write beneath protected input"):
        require_outside([work / "selfcap" / "raw" / "out"], roots=[*paths.NAS_RAW_ROOTS, work / "selfcap" / "raw"])


def test_a_rebuilt_layer_file_lives_in_a_version_dir_and_the_newest_one_wins(tmp_path: Path) -> None:
    """A registered rrd is never rewritten: a rebuild lands in ``v<stamp>/`` beside it, and registration takes the newest."""
    for relative in ("vslam-lab__a.rrd", "vslam-lab__b.rrd", "v20261202-010000-000000/vslam-lab__a.rrd", "v20261202-020000-000000/vslam-lab__a.rrd"):
        (tmp_path / relative).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / relative).touch()
    assert paths.layer_files(tmp_path, "vslam-lab") == [tmp_path / "v20261202-020000-000000/vslam-lab__a.rrd", tmp_path / "vslam-lab__b.rrd"]


def test_a_rebuild_never_writes_over_a_registered_file(tmp_path: Path) -> None:
    """Rewriting a file a catalog holds open leaves the server reading a stale NFS handle (Harmony4D's preview, 2026-12-01)."""
    first: Path = tmp_path / "ds__seg.rrd"
    assert paths.rebuild_target(tmp_path, "ds__seg", force=False, stamp="s1") == first
    first.touch()
    assert paths.rebuild_target(tmp_path, "ds__seg", force=False, stamp="s2", registered={first}) is None, "built once: skip"
    assert paths.rebuild_target(tmp_path, "ds__seg", force=True, stamp="s2", registered={first}) == tmp_path / "vs2/ds__seg.rrd"
    first.unlink()
    with pytest.raises(ValueError, match="registered"):
        paths.rebuild_target(tmp_path, "ds__seg", force=False, stamp="s3", registered={first})


def test_the_guard_sees_a_registered_file_through_a_relative_output_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Catalog URLs are absolute; an output root given as a relative path must not slip past the guard."""
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="registered"):
        paths.rebuild_target(Path("preview"), "ds__seg", force=False, stamp="s1", registered={tmp_path / "preview/ds__seg.rrd"})


def test_layer_files_takes_each_segments_current_version_in_one_listing(tmp_path: Path) -> None:
    """Several versions, a tombstone beside a rebuild in its own run, a later rebuild after a drop, a flat-only segment."""
    for relative in (
        "ds__flat.rrd",
        "ds__new.rrd", "v1/ds__new.rrd", "v3/ds__new.rrd", "v2/ds__new.rrd",
        "ds__dropped.rrd", "v1/ds__dropped.rrd", "v2/ds__dropped.rrd", "v2/ds__dropped.dropped",
        "ds__revived.rrd", "v1/ds__revived.dropped", "v2/ds__revived.rrd",
        "v1/ds__versioned_only.rrd",
        "v1/ds__tombstone_only.dropped",
        "other__x.rrd", "v9/other__x.rrd",
    ):  # fmt: skip
        (tmp_path / relative).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / relative).touch()
    expected: list[Path] = [tmp_path / p for p in ("ds__flat.rrd", "v3/ds__new.rrd", "v2/ds__revived.rrd", "v1/ds__versioned_only.rrd")]
    assert paths.layer_files(tmp_path, "ds") == expected
    stems: list[str] = ["dropped", "flat", "new", "revived", "tombstone_only", "versioned_only"]
    current: list[Path] = [paths.current_version(tmp_path / f"ds__{stem}.rrd") for stem in stems]
    assert [path for path in current if path.suffix == ".rrd"] == expected, "the same answer as current_version per segment"


def test_layer_files_finds_a_dataset_whose_recording_ids_are_unscoped(tmp_path: Path) -> None:
    """GSI's layers are named by GSI's own recording ids (``ep_<id>``), with no ``gsi-robocap__`` prefix."""
    for relative in ("ep_a.rrd", "ep_b.rrd", "v1/ep_b.rrd", "v1/ep_c.dropped", "ep_c.rrd", "ds__x.rrd"):
        (tmp_path / relative).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / relative).touch()
    assert paths.layer_files(tmp_path, "gsi-robocap") == [tmp_path / "ep_a.rrd", tmp_path / "v1/ep_b.rrd"]
    assert paths.layer_files(tmp_path, "ds") == [tmp_path / "ds__x.rrd"]
    assert paths.layer_files(tmp_path, "*") == [tmp_path / "ds__x.rrd", tmp_path / "ep_a.rrd", tmp_path / "v1/ep_b.rrd"]


def test_a_dropped_layer_is_a_tombstone_registration_skips(tmp_path: Path) -> None:
    """A rebuild that no longer has a layer cannot delete the registered file: it marks the layer dropped in its version."""
    first: Path = tmp_path / "ds__a.rrd"
    first.touch()
    (tmp_path / "ds__b.rrd").touch()
    paths.drop_layer(first, stamp="s1")
    assert first.is_file(), "the registered file stays"
    assert paths.layer_files(tmp_path, "ds") == [tmp_path / "ds__b.rrd"]
    assert paths.write_target(first, force=False, stamp="s2") == tmp_path / "vs2/ds__a.rrd", "a later run writes beside it"
