"""S5 (ADR 028 spike): the moving membrane's surface remesh, (c1) the single-domain lattice pipeline on the enclosed
region and (c2) local operations, on the 3D furrow's degraded membrane (CSG and image skeletons, as S2 moves them),
and the conservative surface transfer of a membrane species between the old and new surfaces.

Usage: s5_furrow.py KIND h t [voxel]   (KIND csg | image)
"""

import sys
import time
from pathlib import Path

import numpy as np
from mpi4py import MPI

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
from isoremesh import Reference, edge_lengths, enclosed_volume, quality, remesh, vertex_normals  # noqa: E402
from surface_transfer import SurfaceTransfer, tri_areas  # noqa: E402

from tests.image_moving_helpers import rasterize  # noqa: E402
from vcell_fenics.backend.multi_compartment import realize_multi_compartment  # noqa: E402
from vcell_fenics.backend.partition_remesh_3d import skeleton_3d  # noqa: E402
from vcell_fenics.backend.remesh_3d import _sharpest_fold, snap_to_surface  # noqa: E402
from vcell_fenics.cli import load_simtask  # noqa: E402

kind, h, t_end = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
voxel = float(sys.argv[4]) if len(sys.argv) > 4 else h
C = (0.173, -0.091, 0.057)
furrow = HERE.parents[1] / "tests/fixtures/simtask/furrow3d_SimID_516481304_0__0.simtask.xml"
BALL = "<AnalyticExpression>(((x ^ 2.0) + (y ^ 2.0) + (z ^ 2.0)) &lt; 30.0)</AnalyticExpression>"


def membrane() -> tuple[np.ndarray, np.ndarray]:
    text = furrow.read_text().replace(
        BALL,
        f"<AnalyticExpression>((((x - {C[0]}) ^ 2.0) + ((y - {C[1]}) ^ 2.0) + ((z - {C[2]}) ^ 2.0)) &lt; 30.0)"
        "</AnalyticExpression>",
    )
    if kind == "image":
        n = round(20.0 / voxel) + 1
        text = rasterize(
            text,
            lambda x, y: np.zeros(x.shape, dtype=np.int64),
            n,
            {"Cyt": 1, "EC": 2},
            labels_3d=lambda x, y, z: np.where((x - C[0]) ** 2 + (y - C[1]) ** 2 + (z - C[2]) ** 2 < 30.0, 1, 2),
        )
    out = Path(f"/private/tmp/claude-504/s5_{kind}_{h}_{voxel}.simtask.xml")
    out.write_text(text)
    g = realize_multi_compartment(load_simtask(out).geometry, h=h, comm=MPI.COMM_SELF)
    bd = skeleton_3d(g)
    inner = (bd.pairs >= 0).all(axis=1)
    tri = bd.elements[inner].copy()
    swap = bd.pairs[inner, 0] > bd.pairs[inner, 1]
    tri[swap] = tri[swap][:, ::-1]
    used, local = np.unique(tri, return_inverse=True)
    x, T = bd.points[used].copy(), local.reshape(-1, 3).astype(np.int64)
    if enclosed_volume(x, T) < 0:
        T = T[:, ::-1].copy()
    return x, T


def v(x: np.ndarray) -> np.ndarray:
    rr = np.sqrt(x[:, 0] ** 2 + x[:, 2] ** 2)
    s = -np.exp(-x[:, 1] ** 2 / 0.25) * np.tanh(rr / 5) / (rr + 1e-12)
    return np.stack([s * x[:, 0], 0 * s, s * x[:, 2]], 1)


def field(x: np.ndarray) -> np.ndarray:
    return 2.0 + 0.2 * x[:, 0] + np.sin(0.5 * x[:, 1]) * np.cos(0.4 * x[:, 2])


def l2(x: np.ndarray, T: np.ndarray, c: np.ndarray) -> float:
    A = tri_areas(x, T)
    err = 0.0
    for i, j in ((0, 1), (1, 2), (2, 0)):
        mid = 0.5 * (x[T[:, i]] + x[T[:, j]])
        err += float((A / 3 * (0.5 * (c[T[:, i]] + c[T[:, j]]) - field(mid)) ** 2).sum())
    return float(np.sqrt(err / A.sum()))


def describe(label: str, x: np.ndarray, T: np.ndarray, xo: np.ndarray, To: np.ndarray, seconds: float) -> None:
    q = quality(x, T)
    e = edge_lengths(x, T)
    back = snap_to_surface(xo, x, T)  # old vertices to the new surface
    fwd = snap_to_surface(x, xo, To)
    print(
        f"  {label}: {len(x)} vertices {len(T)} tris in {seconds:.1f}s; quality min {q.min():.3f} (1% {np.percentile(q, 1):.3f}); "
        f"edges {e.min() / h:.2f}-{e.max() / h:.2f} h (ratio {e.max() / e.min():.1f}); fold cos {_sharpest_fold(x, T):.3f}; "
        f"distance new->old max {np.linalg.norm(fwd - x, axis=1).max() / h:.3g} h, old->new max "
        f"{np.linalg.norm(back - xo, axis=1).max() / h:.3g} h; V_new/V_old-1 {enclosed_volume(x, T) / enclosed_volume(xo, To) - 1:+.2e}; "
        f"A_new/A_old-1 {tri_areas(x, T).sum() / tri_areas(xo, To).sum() - 1:+.2e}"
    )


def offset_to(x: np.ndarray, T: np.ndarray, target: float, measure) -> tuple[np.ndarray, float]:  # type: ignore[no-untyped-def]
    """A uniform normal offset δ making measure(x + δ n) = target (secant)."""
    n = vertex_normals(x, T)
    d0, d1 = 0.0, 1e-3 * h
    f0, f1 = measure(x, T) - target, measure(x + d1 * n, T) - target
    for _ in range(30):
        if abs(f1) < 1e-14 * abs(target) or f1 == f0:
            break
        d0, d1, f0 = d1, d1 - f1 * (d1 - d0) / (f1 - f0), f1
        f1 = measure(x + d1 * n, T) - target
    return x + d1 * n, d1


def transfer(label: str, xo: np.ndarray, To: np.ndarray, xn: np.ndarray, Tn: np.ndarray) -> None:
    t0 = time.perf_counter()
    st = SurfaceTransfer(xo, To, xn, Tn, gap=h * float(__import__("os").environ.get("GAPF", "1")), normalize=__import__("os").environ.get("NORM", "1") == "1")
    tb = time.perf_counter() - t0
    co = field(xo)
    ratio = st.w / st.m_new
    low = int((ratio < 0.5).sum())
    msg = []
    for name, kw in (("cons", {}), ("lumped", {"lumped": True}), ("consistent", {"consistent": True})):
        cn = st.project(co, **kw)
        a, b = st.totals(co, cn)
        msg.append(f"{name} total {abs(b - a) / abs(a):.1e} L2rel {l2(xn, Tn, cn) / 2.0:.2e} min {cn.min():.3f}")
    one = st.project(np.ones(len(xo)))
    print(
        f"    transfer {label}: B in {tb:.2f}s; old coverage [{st.coverage_old.min():.6f}, {st.coverage_old.max():.6f}]; "
        f"w/m [{ratio.min():.3f}, {ratio.max():.3f}], nodes w/m<0.5: {low}; constant 1 -> [{one.min():.4f}, {one.max():.4f}]"
    )
    print(f"      {'; '.join(msg)}; interpolant L2rel {l2(xn, Tn, field(xn)) / 2.0:.2e} (old {l2(xo, To, co) / 2.0:.2e})")


xo, To = membrane()
t, dt = 0.0, 0.05
while t < t_end - 1e-9:
    xo = xo + dt * v(xo + 0.5 * dt * v(xo))
    t += dt
e0 = edge_lengths(xo, To)
print(f"{kind} h={h} voxel={voxel} t={t_end}: old membrane {len(xo)} vertices, {len(To)} tris")
describe("old", xo, To, xo, To, 0.0)

# (c2) local operations, target L = h, the vertices on the old triangles (pl) or on its Phong lift
import os  # noqa: E402

modes = os.environ.get("MODES", "pl,phong").split(",")
for mode in modes:
    t0 = time.perf_counter()
    adaptive = mode.endswith("+adapt")
    xn, Tn = remesh(
        xo, To, h, Reference(xo, To, mode.split("+")[0]), iterations=6, chord=float(os.environ.get("CHORD", "0.025")) * h if adaptive else None
    )
    describe(f"c2/{mode}", xn, Tn, xo, To, time.perf_counter() - t0)
    transfer(f"c2/{mode}", xo, To, xn, Tn)
    if mode.startswith("pl"):
        xa, delta = offset_to(xn, Tn, tri_areas(xo, To).sum(), lambda x, T: tri_areas(x, T).sum())
        print(
            f"    area restored by a normal offset {delta / h:+.2e} h: V_new/V_old-1 "
            f"{enclosed_volume(xa, Tn) / enclosed_volume(xo, To) - 1:+.2e}"
        )
        transfer("c2/pl+area", xo, To, xa, Tn)
        xv, delta = offset_to(xn, Tn, enclosed_volume(xo, To), enclosed_volume)
        print(
            f"    volume restored by a normal offset {delta / h:+.2e} h: A_new/A_old-1 "
            f"{tri_areas(xv, Tn).sum() / tri_areas(xo, To).sum() - 1:+.2e}"
        )

if os.environ.get("C1", "1") != "1":
    sys.exit(0)
# (c1) the single-domain lattice pipeline on the enclosed region (remesh_3d._remesh_serial)
try:
    import basix.ufl
    import ufl
    from dolfinx.mesh import create_mesh

    from vcell_fenics.backend.label_surfaces import LabelBoundary
    from vcell_fenics.backend.partition_remesh_3d import refill_in_child
    from vcell_fenics.backend.remesh_3d import _remesh_serial, outward_boundary

    t0 = time.perf_counter()
    bd = LabelBoundary(dim=3, points=xo, elements=To, pairs=np.tile([0, -1], (len(To), 1)))
    p, c, _ = refill_in_child(bd, h)
    dom = ufl.Mesh(basix.ufl.element("Lagrange", "tetrahedron", 1, shape=(3,)))
    region = create_mesh(MPI.COMM_SELF, c, dom, p)
    t1 = time.perf_counter()
    newp, newc = _remesh_serial(region, h, min_h=None, lattice=0.5)
    newmesh = create_mesh(MPI.COMM_SELF, newc, dom, newp)
    xn, Tn = outward_boundary(newmesh)
    describe(f"c1 (fill {t1 - t0:.1f}s, remesh)", xn, Tn, xo, To, time.perf_counter() - t1)
    print(f"    c1 volume mesh: {len(newc)} tets vs the region's {len(c)}")
    transfer("c1", xo, To, xn, Tn)
except Exception as exc:  # noqa: BLE001
    print(f"  c1 failed: {type(exc).__name__}: {str(exc)[:300]}")
