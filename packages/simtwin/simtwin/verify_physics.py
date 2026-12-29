"""CPU contact projection and passive motion checks."""

from importlib import import_module

import numpy as np
from scipy import sparse

from simtwin.types import JointSweepResult

mj = import_module("mujoco")
clarabel = import_module("clarabel")


def penetrations(m, d):
    mj.mj_forward(m, d)
    return [c for c in d.contact if c.dist < -0.001]


def repair(m, d):
    """Separate overlapping groups of convex parts along horizontal footprint axes."""
    roots = {int(m.jnt_bodyid[j]): int(m.jnt_qposadr[j]) for j in np.flatnonzero(m.jnt_type == 0)}
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    before = len({tuple(c.geom) for c in penetrations(m, d)})
    # Keep tabletop items on their nearest support as the desks move.
    tables = [b for b in roots if m.body(b).name.startswith(("wall_table_", "workstation_desk_"))]
    supports = {}
    for b in roots:
        if tables and d.xpos[b, 2] > 0.7:
            table = min(tables, key=lambda t: np.linalg.norm(d.xpos[b, :2] - d.xpos[t, :2]))
            supports[b] = table
    constraints = {}
    for _ in range(40):
        for b, t in supports.items():
            geoms = np.where(m.geom_bodyid == t)[0]
            top = max(geoms, key=lambda g: d.geom_xpos[g, 2])
            vertices = world_vertices(m, d, top)
            axes = d.xmat[t].reshape(3, 3)[:2, :2]
            extent = np.ptp(vertices[:, :2] @ axes, axis=0) / 2
            offset = (d.xpos[b, :2] - d.geom_xpos[top, :2]) @ axes
            limit = np.maximum(0, extent - 0.16)
            a = roots[b]
            d.qpos[a : a + 2] += axes @ (np.clip(offset, -limit, limit) - offset)
            d.qpos[a + 2] = vertices[:, 2].max()
        contacts = penetrations(m, d)
        groups = {}
        for c in contacts:
            pair = tuple(int(i) for i in m.body_rootid[m.geom_bodyid[c.geom]])
            if pair[0] == pair[1] or not any(i in roots for i in pair):
                continue
            groups.setdefault(pair, []).append(c.geom.copy())
        if not groups:
            break
        for (a, b), pairs in groups.items():
            axes = np.vstack([d.xmat[i].reshape(3, 3).T[:2, :2] for i in (a, b)])
            axes = np.vstack([axes, -axes])
            axes = axes[np.linalg.norm(axes, axis=1) > 0.99]
            u, v = [np.vstack([world_vertices(m, d, g) for g in np.unique(ids)])[:, :2] @ axes.T for ids in np.array(pairs).T]
            gaps = u.max(0) - v.min(0)
            k = gaps.argmin()
            row = np.zeros((len(roots), 2))
            for i, sign in ((a, 1), (b, -1)):
                if i in roots:
                    row[list(roots).index(i)] = sign * axes[k]
            constraints[a, b] = (row.ravel(), -gaps[k] - 0.0002)
        rows, bounds = zip(*constraints.values(), strict=True)
        n = 2 * len(roots)
        sol = clarabel.DefaultSolver(
            sparse.eye(n, format="csc"),
            np.zeros(n),
            sparse.csc_matrix(np.stack(rows)),
            np.array(bounds),
            [clarabel.NonnegativeConeT(len(rows))],
            settings,
        ).solve()
        if str(sol.status) not in ("Solved", "AlmostSolved"):
            break
        for address, delta in zip(roots.values(), np.reshape(sol.x, (-1, 2)), strict=True):
            d.qpos[address : address + 2] += delta
        constraints = {key: (row, bound - row @ sol.x) for key, (row, bound) in constraints.items()}
        mj.mj_forward(m, d)
    count = len({tuple(c.geom) for c in penetrations(m, d)})
    return before, count, max([0.0] + [-1000 * c.dist for c in d.contact])


def world_vertices(m, d, g):
    mesh = m.geom_dataid[g]
    if mesh >= 0:
        start = m.mesh_vertadr[mesh]
        points = m.mesh_vert[start : start + m.mesh_vertnum[mesh]]
    else:
        points = np.indices((2, 2, 2)).reshape(3, -1).T * 2 - 1
        points = points * m.geom_size[g]
    return points @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]


def settle(m, d):
    initial = d.qpos.copy()
    baseline = {tuple(c.geom): -c.dist for c in penetrations(m, d)}
    mj.mj_step(m, d, nstep=round(10 / m.opt.timestep))
    if not np.isfinite(d.qpos).all() or d.warning.number.any():
        raise ValueError("invalid settling state")
    unstable = []
    sweeps = []
    drift = []
    for j, a in enumerate(m.jnt_qposadr):
        name = m.body(m.body_rootid[m.jnt_bodyid[j]]).name
        if m.jnt_type[j] == 0:
            distance = np.linalg.norm(initial[a : a + 3] - d.qpos[a : a + 3])
            angle = 2 * np.arccos(np.clip(abs(initial[a + 3 : a + 7] @ d.qpos[a + 3 : a + 7]), 0, 1))
            drift.append(f"{name} {distance * 1000:.5f} mm {angle:.6f} rad")
            if distance >= 0.005 or angle > 0.01:
                unstable.append(name)
        else:
            change = abs(d.qpos[a] - initial[a])
            drift.append(f"{m.joint(j).name} {change:.6f}")
            probe = mj.MjData(m)
            probe.qpos[:] = initial
            target = max(m.jnt_range[j], key=lambda x: abs(x - initial[a]))
            worst = 0.0
            for value in np.linspace(initial[a], target, 5)[1:]:
                probe.qpos[a] = value
                for c in penetrations(m, probe):
                    worst = max(worst, -c.dist - baseline.get(tuple(c.geom), 0.0))
            sweeps.append(
                JointSweepResult(name, m.joint(j).name, bool(change <= (0.005 if m.jnt_type[j] == 2 else 0.01)), worst <= 0.001, float(worst * 1000))
            )
    return unstable, tuple(sweeps), ", ".join(drift)


def repair_notes(m, initial, repaired) -> str:
    """Net translation through repair, including support placement, before any dynamics."""
    distances = {}
    for j in np.flatnonzero(m.jnt_type == 0):
        a = m.jnt_qposadr[j]
        name = m.body(m.jnt_bodyid[j]).name or f"joint_{j}"
        distances[name] = float(1000 * np.linalg.norm(repaired[a : a + 3] - initial[a : a + 3]))
    values = list(distances.values())
    moved = [x for x in values if x >= 0.05]
    worst = ", ".join(f"{k} {v:.2f} mm" for k, v in sorted(distances.items(), key=lambda item: -item[1])[:3] if v >= 0.05)
    return (
        f"QP repair displacement: median {np.median(moved or [0]):.2f} mm, max {max(moved, default=0):.2f} mm across {len(moved)} moved free objects. Largest shifts: {worst or 'none >= 0.05 mm'}. "
        f"All {len(values)} free objects: median {np.median(values or [0]):.2f} mm, max {max(values, default=0):.2f} mm. "
        "Settling measured after QP repair. Net translation (mm): " + ", ".join(f"{key}={value}" for key, value in distances.items())
    )
