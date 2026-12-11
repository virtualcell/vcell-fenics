"""S5 (ADR 028 spike): the per-compartment sliver transfer once the moving membrane is remeshed (decision 2 (b)).

The furrow partition (CSG, h), its nodes moved by the furrow's ring velocity (cut off toward the box, so the box
stays) to time t; the membrane remeshed by (c2) (local operations, vertices on the old triangles, curvature-adapted);
the skeleton's box faces kept; the partition refilled by Netgen in the spawned child; then `Transfer3D` per
compartment (inside, outside): each compartment's total, the uncorrected change, the correction's path, and the
error of a linear and a Gaussian field.

Usage: s5_bulk.py h t
"""

import sys
import time
from pathlib import Path

import basix.ufl
import numpy as np
import ufl
from dolfinx.mesh import create_mesh
from mpi4py import MPI

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from isoremesh import Reference, enclosed_volume, remesh  # noqa: E402

from vcell_fenics.backend.label_surfaces import LabelBoundary  # noqa: E402
from vcell_fenics.backend.multi_compartment import realize_multi_compartment  # noqa: E402
from vcell_fenics.backend.partition_remesh_3d import refill_in_child, skeleton_3d  # noqa: E402
from vcell_fenics.core.supermesh_transfer_3d import Transfer3D  # noqa: E402


h, t_end = float(sys.argv[1]), float(sys.argv[2])
from vcell_fenics.cli import load_pair  # noqa: E402

desc = load_pair(HERE / "furrow_math.yaml", HERE / "furrow_geom.yaml").geometry
g = realize_multi_compartment(desc, h=h, comm=MPI.COMM_SELF)
bd0 = skeleton_3d(g)  # unmoved; its membrane points moved below, its box points kept


def v(p: np.ndarray) -> np.ndarray:
    rr = np.sqrt(p[:, 0] ** 2 + p[:, 2] ** 2)
    s = -np.exp(-p[:, 1] ** 2 / 0.25) * np.tanh(rr / 5) / (rr + 1e-12)
    return np.stack([s * p[:, 0], 0 * s, s * p[:, 2]], 1)


def vol(p: np.ndarray, c: np.ndarray) -> np.ndarray:
    a, b, cc, d = (p[c[:, k]] for k in range(4))
    return np.einsum("ij,ij->i", b - a, np.cross(cc - a, d - a)) / 6.0


on_membrane = np.zeros(len(bd0.points), dtype=bool)
on_membrane[np.unique(bd0.elements[(bd0.pairs >= 0).all(axis=1)])] = True
xs = bd0.points.copy()
t, dt = 0.0, 0.05
while t < t_end - 1e-9:
    xm_ = xs[on_membrane]
    xs[on_membrane] = xm_ + dt * v(xm_ + 0.5 * dt * v(xm_))
    t += dt
bd = LabelBoundary(dim=3, points=xs, elements=bd0.elements, pairs=bd0.pairs)
x, cells, mat = refill_in_child(bd, h)  # the "old" partition: the moved skeleton refilled (increment 1's state)
region = mat.astype(np.int64) - 1
print(f"furrow partition h={h}, membrane moved to t={t_end}: old partition {len(cells)} tets (a refill)")
inner = (bd.pairs >= 0).all(axis=1)
mem = bd.elements[inner].copy()
sw = bd.pairs[inner, 0] > bd.pairs[inner, 1]
mem[sw] = mem[sw][:, ::-1]  # normal from region 0 into region 1
used, loc = np.unique(mem, return_inverse=True)
xm, Tm = bd.points[used], loc.reshape(-1, 3)
inside = 0 if enclosed_volume(xm, Tm) > 0 else 1  # region 0 is inside iff the 0->1 normal points out
t0 = time.perf_counter()
xn, Tn = remesh(xm, Tm, h, Reference(xm, Tm, "pl"), iterations=6, chord=0.025 * h)
t_surface = time.perf_counter() - t0
# the new skeleton: the kept box faces plus the new membrane (pairs (0, 1), the normal from 0 into 1)
box = ~inner
bx_used, bx_loc = np.unique(bd.elements[box], return_inverse=True)
pts = np.vstack([bd.points[bx_used], xn])
els = np.vstack([bx_loc.reshape(-1, 3), Tn + len(bx_used)])
pairs = np.vstack([bd.pairs[box], np.tile([0, 1], (len(Tn), 1))])
new_bd = LabelBoundary(dim=3, points=pts, elements=els.astype(np.int64), pairs=pairs.astype(np.int64))
t0 = time.perf_counter()
p2, c2, m2 = refill_in_child(new_bd, h)
t_fill = time.perf_counter() - t0
print(f"  membrane {len(Tm)} -> {len(Tn)} triangles in {t_surface:.1f}s; refill {len(c2)} tets in {t_fill:.1f}s")
dom = ufl.Mesh(basix.ufl.element("Lagrange", "tetrahedron", 1, shape=(3,)))


def submesh(p: np.ndarray, c: np.ndarray):  # type: ignore[no-untyped-def]
    u, li = np.unique(c, return_inverse=True)
    return create_mesh(MPI.COMM_SELF, li.reshape(-1, 4).astype(np.int64), dom, p[u])


fields = {
    "linear": lambda p: 1.0 + 0.1 * p[:, 0] + 0.05 * p[:, 1] - 0.02 * p[:, 2],
    "gauss": lambda p: np.exp(-((p[:, 0] - 4.0) ** 2 + p[:, 1] ** 2 + p[:, 2] ** 2) / 4.0),
    "near0": lambda p: np.maximum(0.0, 1.0 - np.abs(p[:, 1]) / 1.5),  # non-negative, zero away from the neck
}
for r in (0, 1):
    name = "inside" if r == inside else "outside"
    old = submesh(x, cells[region == r])
    new = submesh(p2, c2[m2 == r + 1])
    t0 = time.perf_counter()
    tr = Transfer3D(old, new)
    tb = time.perf_counter() - t0
    vo, vn = float(np.abs(vol(tr.x_old, tr.cells_old)).sum()), float(np.abs(vol(tr.x_new, tr.cells_new)).sum())
    print(
        f"  {name}: {len(tr.cells_old)} -> {len(tr.cells_new)} tets, built in {tb:.2f}s; V_new/V_old-1 {vn / vo - 1:+.2e}; "
        f"old-only mass share {tr.uncovered.sum() / tr.m_old.sum():.2e}; new nodes uncovered {int((~tr.covered).sum())}, "
        f"layer {tr.layer.mean():.3f}"
    )
    for fname, f in fields.items():
        co = f(tr.x_old)
        cn, rep = tr.project_and_correct(co)
        exact = f(tr.x_new)
        tot_old, tot_new = float(tr.m_old @ co), float(tr.m_new @ cn)
        err = np.sqrt(tr.m_new @ (cn - exact) ** 2 / (tr.m_new @ exact**2))
        print(
            f"    {fname}: total {abs(tot_new - tot_old) / abs(tot_old):.1e} (uncorrected {rep.uncorrected:+.2e}), "
            f"{rep.projection}, correction {rep.how}, largest increment {rep.largest_increment:.3f}; "
            f"L2rel vs exact {err:.2e}; min {cn.min():.3g}"
        )
