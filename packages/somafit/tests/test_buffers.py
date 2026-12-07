"""The buffer contracts between Python and the native runtimes: GPU arena copies, compiled dimensions, and safetensors door validation."""

import dataclasses
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import orjson
import pytest
from assets import soma_tables
from helpers import fitter, mano, tables
from numpy import ndarray
from safetensors import safe_open
from safetensors.numpy import save_file

if TYPE_CHECKING:
    from somafit.tables import HandTables


def plan(slots: dict[str, tuple[int, int]]) -> dict[str, tuple[int, int, int]]:
    """``_somafit_mojo.plan_arena`` of every arena slot, by name: ``(start float, floats, copy bytes)``."""
    from somafit import _somafit_mojo

    names: list[str] = _somafit_mojo.arena_slots()
    planned, total = _somafit_mojo.plan_arena(tuple(slots[name] for name in names))
    by_name: dict[str, tuple[int, int, int]] = dict(zip(names, planned, strict=True))
    ends: list[int] = [start + max(floats, 1) for start, floats, _ in planned]
    assert all(start % 4 == 0 for start, _, _ in planned), "every slot starts on a 16-byte boundary"
    assert all(planned[k + 1][0] >= ends[k] for k in range(len(planned) - 1)) and ends[-1] <= total, "slots do not overlap"
    assert all(floats * 4 >= copy for _, floats, copy in planned), "a copy fits its slot"
    return by_name


def test_the_arena_copies_exactly_the_source_bytes_of_odd_sized_and_empty_buffers() -> None:
    from somafit import _somafit_mojo

    slots: dict[str, tuple[int, int]] = {name: (4096 * (k + 1), 64) for k, name in enumerate(_somafit_mojo.arena_slots())}
    slots["rest"] = (0x10000, 2859)
    slots["bind"] = (0x20000, 650)
    slots["mu"] = (0x30000, 0)
    slots["moments"] = (0, 1000)
    planned = plan(slots)
    assert planned["rest"][1:] == (715, 2859)
    assert planned["bind"][1:] == (163, 650)
    assert planned["mu"][1:] == (0, 0)
    assert planned["moments"][1:] == (250, 0)
    assert planned["rbf_val"][1:] == (16, 64)


def test_load_tables_refuses_mismatched_hash_layout_dims_or_corrupt_header(tmp_path: Path) -> None:
    from somafit.tables import EXPECTED_SOMA_ASSET_HASH, LAYOUT_VERSION, SOMA_X_REVISION, CompiledDims, load_tables

    base_meta: dict[str, str] = {
        "layout_version": str(LAYOUT_VERSION),
        "soma_revision": SOMA_X_REVISION,
        "soma_asset_hash": EXPECTED_SOMA_ASSET_HASH,
        "dims": orjson.dumps(CompiledDims.native().soma_header_dims()).decode(),
        "joint_names_right": orjson.dumps([f"J{i}" for i in range(25)]).decode(),
    }
    dummy = {"right.faces": np.zeros((1, 3), dtype=np.uint32)}

    bad_layout: Path = tmp_path / "bad_layout.safetensors"
    save_file(dummy, str(bad_layout), metadata={**base_meta, "layout_version": str(LAYOUT_VERSION + 1)})
    with pytest.raises(ValueError, match="layout_version"):
        load_tables(bad_layout, "right")

    bad_hash: Path = tmp_path / "bad_hash.safetensors"
    save_file(dummy, str(bad_hash), metadata={**base_meta, "soma_asset_hash": "0" * 64})
    with pytest.raises(ValueError, match="soma_asset_hash"):
        load_tables(bad_hash, "right")

    bad_dims_dict = {**CompiledDims.native().soma_header_dims(), "xlo_verts": 135}
    bad_dims: Path = tmp_path / "bad_dims.safetensors"
    save_file(dummy, str(bad_dims), metadata={**base_meta, "dims": orjson.dumps(bad_dims_dict).decode()})
    with pytest.raises(ValueError, match="header dims"):
        load_tables(bad_dims, "right")

    no_meta: Path = tmp_path / "no_meta.safetensors"
    save_file(dummy, str(no_meta))
    with pytest.raises(ValueError, match="missing safetensors header metadata"):
        load_tables(no_meta, "right")

    missing_fields: Path = tmp_path / "missing_fields.safetensors"
    save_file(dummy, str(missing_fields), metadata=base_meta)
    with pytest.raises(ValueError, match="invalid somafit tables"):
        load_tables(missing_fields, "right")


@pytest.mark.integration
@pytest.mark.usefixtures("assets")
def test_the_arena_copies_each_production_table_exactly() -> None:
    from somafit import _somafit_mojo

    cpu = fitter("cpu", "right", True)
    names: list[str] = _somafit_mojo.arena_slots()
    slots: dict[str, tuple[int, int]] = dict(zip(names, cpu._host_slots(names), strict=True))
    planned = plan(slots)
    for name in names:
        address, size = slots[name]
        assert planned[name][2] == (size if address else 0), name
    assert np.array_equal([planned[name][1] for name in names], [-(-slots[name][1] // 4) for name in names])


@pytest.mark.integration
@pytest.mark.usefixtures("assets")
def test_tables_that_do_not_fit_the_compiled_kernels_are_refused_naming_their_source(tmp_path: Path) -> None:
    from somafit.tables import CompiledDims, check_mano, check_tables, load_tables

    right: HandTables = tables("right")
    right_mano = mano("right", True)
    dims = CompiledDims.native()
    assert (dims.mid_verts, dims.xlo_verts, dims.kept_verts, dims.num_joints) == (right.num_mid_verts, right.num_xlo_verts, len(right.kept_vids), 25)
    check_tables(right, dims, source="SOMA")
    check_mano(right_mano, dims, source="MANO")

    def refused_soma(what: str, *, changed_tables: "HandTables" = right, **changed_dims: int) -> None:
        with pytest.raises(ValueError, match=rf"^SOMA: does not fit .*{what}"):
            check_tables(changed_tables, dataclasses.replace(dims, **changed_dims), source="SOMA")

    def refused_mano(what: str, **changed_dims: int) -> None:
        with pytest.raises(ValueError, match=rf"^MANO: does not fit .*{what}"):
            check_mano(right_mano, dataclasses.replace(dims, **changed_dims), source="MANO")

    refused_soma("2859 mid vertices, not 2860", mid_verts=2860)
    refused_soma("134 xlo vertices, not 133", xlo_verts=133)
    refused_soma("2821 kept mid vertices, not 2822", kept_verts=2822)
    refused_soma("per vertex, not 7", lbs_k=7)
    refused_soma("refit weights per row, not 4", refit_k=4)
    refused_soma("not 4 levels", refit_levels=4)
    refused_soma("at most 4", refit_level_joints=4)
    refused_soma("must be in 5..300", rbf_max_n=300)
    refused_soma("106 co-occurring bone pairs, more than 105", npair_max=105)
    refused_mano("shapedirs has shape .*, not \\(778, 3, 11\\)", num_betas=11)
    refused_mano("J_regressor .* weights|J_regressor has shape", mano_joints=17)
    refused_mano("posedirs has shape \\(135, 2334\\)", mano_pose_features=136)

    # Also verify a real safetensors file with a wrong shape or unknown field is rejected at the door by pyserde
    with safe_open(str(soma_tables()), framework="numpy") as f:
        meta = f.metadata()
        tensors = {k: f.get_tensor(k) for k in list(f.keys())}
    bad_shape_tensors = {**tensors, "right.mano_bary": tensors["right.mano_bary"][:, :3]}
    bad_shape: Path = tmp_path / "bad_shape.safetensors"
    save_file(bad_shape_tensors, str(bad_shape), metadata=meta)
    with pytest.raises(ValueError, match="invalid somafit tables"):
        load_tables(bad_shape, "right")
    extra_field: Path = tmp_path / "extra_field.safetensors"
    save_file({**tensors, "right.unexpected_table": np.zeros(1, dtype=np.float32)}, str(extra_field), metadata=meta)
    with pytest.raises(ValueError, match="invalid somafit tables"):
        load_tables(extra_field, "right")


def test_the_runtimes_take_their_buffers_and_counts_by_name() -> None:
    from somafit import _somafit_mojo

    names: list[str] = _somafit_mojo.host_slots()
    assert names[: len(_somafit_mojo.arena_slots())] == _somafit_mojo.arena_slots() and len(set(names)) == len(names)
    slots: tuple[tuple[int, int], ...] = tuple((0, 0) for _ in names)
    counts: dict[str, int] = dict.fromkeys(
        (
            "rbf_nc",
            "rs_nk",
            "rs_nc",
            "nrows",
            "bw_nc",
            "npairs",
            "blkc_n",
            "chol_nblocks",
            "m_reg_nc",
            "m_rs_nk",
            "m_rs_nc",
            "x_reg_nc",
            "x_rs_nk",
            "x_rs_nc",
        ),
        1,
    )
    runtime = _somafit_mojo.create_cpu_runtime(slots, (), counts, 8)
    assert _somafit_mojo.cpu_lanes(runtime) == 8
    with pytest.raises(Exception, match="one of 16, 8, 1, got 4"):
        _somafit_mojo.set_cpu_lanes(runtime, 4)
    with pytest.raises(Exception, match="host buffers"):
        _somafit_mojo.create_cpu_runtime(slots[:-1], (), counts, 16)
    misspelt = {("n_rows" if key == "nrows" else key): value for key, value in counts.items()}
    with pytest.raises(Exception, match="nrows"):
        _somafit_mojo.create_cpu_runtime(slots, (), misspelt, 16)
    with pytest.raises(Exception, match="expected 14 table counts, got 15"):
        _somafit_mojo.create_cpu_runtime(slots, (), {**counts, "extra": 1}, 16)


@pytest.mark.golden
@pytest.mark.usefixtures("assets")
def test_the_exporter_writes_the_pinned_tables_from_the_pinned_soma_x_snapshot(tmp_path: Path) -> None:
    """``tools/export_tables.py`` on the pinned SOMA-X snapshot reproduces the pinned file: its header and every table, bit for bit."""
    from assets import MANO_DIR, soma_assets

    output: Path = tmp_path / "somafit_tables.safetensors"
    exporter: Path = Path(__file__).resolve().parents[1] / "tools" / "export_tables.py"
    subprocess.run(
        [sys.executable, str(exporter), "--soma-assets", str(soma_assets()), "--mano-dir", str(MANO_DIR), "--output", str(output)], check=True
    )
    with safe_open(str(soma_tables()), framework="numpy") as pinned, safe_open(str(output), framework="numpy") as exported:
        assert exported.metadata() == pinned.metadata()
        keys: list[str] = sorted(pinned.keys())
        assert sorted(exported.keys()) == keys
        for key in keys:
            want: ndarray = pinned.get_tensor(key)
            got: ndarray = exported.get_tensor(key)
            assert got.dtype == want.dtype and np.array_equal(got, want), key
