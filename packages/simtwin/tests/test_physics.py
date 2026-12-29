from importlib import import_module

import trimesh

from simtwin.physics import hollow
from simtwin.verify_physics import repair, repair_notes, settle

mj = import_module("mujoco")


def test_box_repair_and_settle():
    m = mj.MjModel.from_xml_string(
        '<mujoco><worldbody><geom type="plane" size="3 3 .1"/>'
        + "".join(f'<body name="b{i}" pos="{i * 0.19} 0 .1"><freejoint/><geom type="box" size=".1 .1 .1"/></body>' for i in range(2))
        + "</worldbody></mujoco>"
    )
    d = mj.MjData(m)
    initial = d.qpos.copy()
    before, after, _ = repair(m, d)
    assert repair_notes(m, initial, d.qpos).startswith("QP repair displacement: median 5.10 mm, max 5.10 mm across 2 moved")
    assert before == 1 and after == 0
    assert settle(m, d)[0] == []


def test_hollow():
    box = trimesh.creation.box()
    assert not hollow([box])
    assert hollow([box.apply_translation([1, 0, 0])])


def test_manifest_sweeps(tmp_path):
    import numpy as np

    from simtwin.physics import compile_scene
    from simtwin.types import CompiledObjectInstance, CompiledSceneManifest, JointSpec, PhysicalMaterial, RoomFrameRecord

    paths = []
    for i, key in enumerate(("root", "drawer", "door")):
        path = tmp_path / f"{key}.stl"
        trimesh.creation.box([0.1] * 3).apply_translation([0, i * 0.5, 0]).export(path)
        paths.append(str(path))
    joints = tuple(
        JointSpec(k, k, "frame", child, (0.0, 0.0, 1.0) if k == "hinge" else (1.0, 0.0, 0.0), (0.0, 0.0, 0.0), 0.0, 0.1)
        for k, child in [("slide", "drawer"), ("hinge", "door")]
    )
    obj = CompiledObjectInstance(
        "desk",
        "desk",
        "desk",
        "",
        tuple(paths),
        (2.0, 0.0, 0.5),
        (1.0, 0.0, 0.0, 0.0),
        PhysicalMaterial("wood", 600.0, 0.4),
        3.0,
        False,
        "observed",
        joints,
    )
    frame = RoomFrameRecord(np.eye(4), np.eye(4), (0.0, 0.0, 1.0, 0.0), (0.0, 0.0, 0.0))
    xml = tmp_path / "scene.xml"
    box = trimesh.creation.box()
    compile_scene(xml, box, [box], np.eye(4), [], [], CompiledSceneManifest("test", frame, (obj,), {}))
    model = mj.MjModel.from_xml_path(str(xml))
    _, sweeps, _ = settle(model, mj.MjData(model))
    assert len(sweeps) == 2 and all(s.held_under_gravity and s.sweep_collision_free for s in sweeps)


def test_rim_grip_releases_and_caps_force():
    import numpy as np

    from simtwin.physics import RimGrip

    model = mj.MjModel.from_xml_string(
        '<mujoco><worldbody><body name="bin"><freejoint name="drag"/><geom type="box" size=".1 .1 .1"/></body>'
        + "".join(f'<body name="person_{i}" mocap="true" pos="2 0 0"><geom type="capsule" size=".03 .02"/></body>' for i in (8, 14))
        + "</worldbody></mujoco>"
    )
    state = mj.MjData(model)
    grip = RimGrip(model, -0.1)
    assert not grip.apply(model, state)
    state.mocap_pos[1] = [0.14, 0, -0.09]
    assert grip.apply(model, state)
    state.mocap_pos[1, 1] += 0.03
    assert grip.apply(model, state)
    assert np.isclose(np.linalg.norm(state.xfrc_applied[grip.bin, :3]), 60)
    state.mocap_pos[1, 0] = 0.2
    assert not grip.apply(model, state)
    assert not state.xfrc_applied.any()
    weld = RimGrip(model, -0.1, welded_grip=True)
    state.mocap_pos[1] = [0.14, 0, -0.09]
    assert weld.apply(model, state)
    state.mocap_quat[1] = [0, 0, 0, 1]
    assert weld.apply(model, state)
    wrench = state.xfrc_applied[weld.bin]
    assert np.linalg.norm(wrench[:3]) <= 90.00001
    assert np.isclose(np.linalg.norm(wrench[3:] - np.cross(weld.local, wrench[:3])), 18)
    state.mocap_pos[1, 0] = 1
    assert not weld.apply(model, state)
    assert not state.xfrc_applied.any()


def test_net_repair_includes_height_and_stationary_objects():
    model = mj.MjModel.from_xml_string(
        "<mujoco><worldbody>"
        + "".join(f'<body name="b{i}"><freejoint/><geom size=".1"/></body>' for i in range(3))
        + "</worldbody></mujoco>"
    )
    data = mj.MjData(model)
    initial = data.qpos.copy()
    data.qpos[:3] = [0.003, 0.004, 0.012]
    data.qpos[7] = 1e-9
    notes = repair_notes(model, initial, data.qpos)
    assert "median 13.00 mm, max 13.00 mm across 1 moved" in notes
    assert "All 3 free objects: median 0.00 mm, max 13.00 mm" in notes
    assert "b2=0.0" in notes
