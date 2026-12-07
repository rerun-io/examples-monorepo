"""The buffer contracts between Python and the native runtimes: what the GPU arena copies from each host buffer, and the
compiled dimensions every table must fit."""

import dataclasses
import re
from functools import cache
from typing import TYPE_CHECKING

import numpy as np
import pytest
from assets import mano_model, soma_assets
from helpers import fitter, mano

if TYPE_CHECKING:
    from somafit._static_tables import StaticHandTables


def plan(slots: dict[str, tuple[int, int]], *, identity_on_gpu: bool) -> dict[str, tuple[int, int, int]]:
    """``_somafit_mojo.plan_arena`` of every arena slot, by name: ``(start float, floats, copy bytes)``."""
    from somafit import _somafit_mojo

    names: list[str] = _somafit_mojo.arena_slots()
    planned, total = _somafit_mojo.plan_arena(tuple(slots[name] for name in names), identity_on_gpu)
    by_name: dict[str, tuple[int, int, int]] = dict(zip(names, planned, strict=True))
    ends: list[int] = [start + max(floats, 1) for start, floats, _ in planned]
    assert all(start % 4 == 0 for start, _, _ in planned), "every slot starts on a 16-byte boundary"
    assert all(planned[k + 1][0] >= ends[k] for k in range(len(planned) - 1)) and ends[-1] <= total, "slots do not overlap"
    assert all(floats * 4 >= copy for _, floats, copy in planned), "a copy fits its slot"
    return by_name


def test_the_arena_copies_exactly_the_source_bytes_of_odd_sized_and_empty_buffers() -> None:
    """The kept mask (2,859 bytes) and the uint16 packed block table (650 bytes) are not whole floats: the slots are padded
    on the device, the copies read exactly the host bytes. An empty buffer copies nothing; a device-only one (address 0)
    gets its slot and no copy."""
    from somafit import _somafit_mojo

    slots: dict[str, tuple[int, int]] = {name: (4096 * (k + 1), 64) for k, name in enumerate(_somafit_mojo.arena_slots())}
    slots["kept"] = (0x10000, 2859)
    slots["pk_rc"] = (0x20000, 650)
    slots["rest4"] = (0x30000, 0)
    slots["rbf_A"] = (0, 1000)
    planned = plan(slots, identity_on_gpu=True)
    assert planned["kept"][1:] == (715, 2859)
    assert planned["pk_rc"][1:] == (163, 650)
    assert planned["rest4"][1:] == (0, 0)
    assert planned["rbf_A"][1:] == (250, 0)
    assert planned["rest"][1:] == (16, 64)

    # Where the identity runs on the CPU (an Apple GPU), its slots hold nothing and copy nothing.
    apple = plan(slots, identity_on_gpu=False)
    assert apple["kept"][1:] == (715, 2859) and apple["betas"][1:] == (0, 0) and apple["mano_shapedirs"][1:] == (0, 0)


@pytest.mark.integration
@pytest.mark.usefixtures("assets")
def test_the_arena_copies_each_production_table_exactly() -> None:
    from somafit import _somafit_mojo

    cpu = fitter("cpu", "right", True)  # rest4 exists only for the GPU: empty here
    names: list[str] = _somafit_mojo.arena_slots()
    slots: dict[str, tuple[int, int]] = dict(zip(names, cpu._host_slots(names), strict=True))
    planned = plan(slots, identity_on_gpu=True)
    assert cpu._tables.skin.kept.nbytes == 2859 and cpu._tables.solver.pk_rc.nbytes == 650
    assert planned["kept"][2] == 2859 and planned["pk_rc"][2] == 650 and planned["rest4"][2] == 0
    for name in names:
        address, size = slots[name]
        assert planned[name][2] == (size if address else 0), name
    assert np.array_equal([planned[name][1] for name in names], [-(-slots[name][1] // 4) for name in names])


@cache
def right_tables() -> "StaticHandTables":
    """The right hand's tables, built without a runtime (no native kernel runs)."""
    from somafit._static_tables import build_static_tables

    return build_static_tables("right", mano=mano("right", True), mano_model=mano_model("right"), soma_assets=soma_assets(), fix_left_shapedirs=True)


@pytest.mark.integration
@pytest.mark.usefixtures("assets")
def test_tables_that_do_not_fit_the_compiled_kernels_are_refused_naming_their_source() -> None:
    """A vertex count, a kept-vertex count, a skinning width, the refit levels, an RBF regressor or the pair count that the
    kernels are not compiled for would let them index past a buffer: the check refuses them before any address is handed."""
    from somafit._static_tables import CompiledDims, check_tables

    tables = right_tables()
    dims = CompiledDims.native()
    assert (dims.mid_verts, dims.xlo_verts, dims.kept_verts, dims.num_joints) == (tables.V, tables.X, len(tables.skin.kept_vids), 25)
    check_tables(tables, dims, soma_source="SOMA", mano_source="MANO")

    def refused(source: str, what: str, *, tables: "StaticHandTables" = tables, **changed: int) -> None:
        with pytest.raises(ValueError, match=rf"^{source}: does not fit .*{what}"):
            check_tables(tables, dataclasses.replace(dims, **changed), soma_source="SOMA", mano_source="MANO")

    refused("SOMA", "2859 mid vertices, not 2860", mid_verts=2860)
    refused("SOMA", "134 xlo vertices, not 133", xlo_verts=133)
    refused("SOMA", "2821 kept mid vertices, not 2822", kept_verts=2822)
    refused("SOMA", "per vertex, not 7", lbs_k=7)
    refused("SOMA", "refit weights per row, not 4", refit_k=4)
    refused("SOMA", "not 4 levels", refit_levels=4)
    refused("SOMA", "at most 4", refit_level_joints=4)
    refused("SOMA", "must be in 5..300", rbf_max_n=300)
    refused("SOMA", "106 co-occurring bone pairs, more than 105", npair_max=105)
    refused("MANO", "shapedirs has shape .*, not \\(778, 3, 11\\)", num_betas=11)
    refused("MANO", "J_regressor .* weights", mano_joints=17)
    refused("MANO", "posedirs has shape \\(135, 2334\\)", mano_pose_features=136)
    refused("SOMA", "2858 mid vertices", tables=dataclasses.replace(tables, V=2858))
    refused("SOMA", "2820 kept", tables=dataclasses.replace(tables, skin=dataclasses.replace(tables.skin, kept_vids=tables.skin.kept_vids[:-1])))
    refused("SOMA", "113 co-occurring", tables=dataclasses.replace(tables, solver=dataclasses.replace(tables.solver, npairs=113)))
    grown = tables.transfer.rbf_off.copy()
    grown[4:] += 321 - (grown[4] - grown[3])  # joint 3 gets 321 control vertices
    refused("SOMA", "RBF control vertices", tables=dataclasses.replace(tables, transfer=dataclasses.replace(tables.transfer, rbf_off=grown)))


@pytest.mark.integration
@pytest.mark.usefixtures("assets")
def test_a_build_against_other_compiled_dimensions_names_the_asset(monkeypatch: pytest.MonkeyPatch) -> None:
    from somafit import _static_tables

    other = dataclasses.replace(_static_tables.CompiledDims.native(), xlo_verts=135)
    monkeypatch.setattr(_static_tables.CompiledDims, "native", classmethod(lambda cls: other))
    with pytest.raises(ValueError, match=rf"^{re.escape(str(soma_assets()))} \(right hand\): .*134 xlo vertices, not 135"):
        _static_tables.build_static_tables(
            "right", mano=mano("right", True), mano_model=mano_model("right"), soma_assets=soma_assets(), fix_left_shapedirs=True
        )


def test_the_runtimes_take_their_buffers_and_counts_by_name() -> None:
    """Both runtimes resolve every host buffer by its ``host_slots()`` name and every count by key, once at creation: a
    missing or misspelt count, a wrong buffer list or an unsupported lane width is refused before any fit."""
    from somafit import _somafit_mojo

    names: list[str] = _somafit_mojo.host_slots()
    assert names[: len(_somafit_mojo.arena_slots())] == _somafit_mojo.arena_slots() and len(set(names)) == len(names)
    slots: tuple[tuple[int, int], ...] = tuple((0, 0) for _ in names)  # never read: no fit runs
    counts: dict[str, int] = dict.fromkeys(
        ("rbf_nc", "rs_nk", "rs_nc", "nrows", "bw_nc", "npairs", "blkc_n", "m_reg_nc", "m_rs_nk", "m_rs_nc", "x_reg_nc", "x_rs_nk",
         "x_rs_nc", "pair_nc", "r5_nc", "chol_nblocks", "n_nz_blks", "l8_ngroups"),
        1,
    )  # fmt: skip
    runtime = _somafit_mojo.create_cpu_runtime(slots, (), counts, 8)
    assert _somafit_mojo.cpu_lanes(runtime) == 8
    with pytest.raises(Exception, match="one of 16, 8, 1, got 4"):
        _somafit_mojo.set_cpu_lanes(runtime, 4)
    with pytest.raises(Exception, match="host buffers"):
        _somafit_mojo.create_cpu_runtime(slots[:-1], (), counts, 16)
    misspelt = {("n_rows" if key == "nrows" else key): value for key, value in counts.items()}
    with pytest.raises(Exception, match="nrows"):  # the KeyError, as the extension raises it
        _somafit_mojo.create_cpu_runtime(slots, (), misspelt, 16)
    with pytest.raises(Exception, match="18 named table counts, got 19"):
        _somafit_mojo.create_cpu_runtime(slots, (), {**counts, "extra": 1}, 16)

