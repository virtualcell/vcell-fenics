"""S2 (ADR 028 spike): the moving membrane's degradation on realized 3D partitions (analytic CSG route, analytic label
route, rasterized image), under the 3D furrow's ring velocity, no slide, the explicit midpoint rule, Δt = 0.05 to
t = 12. As-built edge statistics, and the time each relative criterion would fire for candidate factors.

Usage: s2_criteria.py KIND h [voxel]   KIND: csg | label | image
"""

import sys
from pathlib import Path

import numpy as np
from mpi4py import MPI

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests.image_moving_helpers import rasterize  # noqa: E402
from vcell_fenics.backend.multi_compartment import realize_multi_compartment  # noqa: E402
from vcell_fenics.backend.partition_remesh_3d import skeleton_3d  # noqa: E402
from vcell_fenics.cli import load_simtask  # noqa: E402
from vcell_fenics.formalism.geometry_schema import GeometryDescription  # noqa: E402

kind, h = sys.argv[1], float(sys.argv[2])
voxel = float(sys.argv[3]) if len(sys.argv) > 3 else h
C = (0.173, -0.091, 0.057)
root = Path(__file__).resolve().parents[2]
furrow = root / "tests/fixtures/simtask/furrow3d_SimID_516481304_0__0.simtask.xml"
BALL = "<AnalyticExpression>(((x ^ 2.0) + (y ^ 2.0) + (z ^ 2.0)) &lt; 30.0)</AnalyticExpression>"


def description() -> GeometryDescription:
    text = furrow.read_text().replace(
        BALL,
        f"<AnalyticExpression>((((x - {C[0]}) ^ 2.0) + ((y - {C[1]}) ^ 2.0) + ((z - {C[2]}) ^ 2.0)) &lt; 30.0)"
        "</AnalyticExpression>",
    )
    if kind == "image":
        n = round(20.0 / voxel) + 1

        def labels(x, y, z):  # type: ignore[no-untyped-def]
            return np.where((x - C[0]) ** 2 + (y - C[1]) ** 2 + (z - C[2]) ** 2 < 30.0, 1, 2)

        text = rasterize(text, lambda x, y: np.zeros(x.shape, dtype=np.int64), n, {"Cyt": 1, "EC": 2}, labels_3d=labels)
    out = Path(f"/private/tmp/claude-504/s2_{kind}_{h}_{voxel}.simtask.xml")
    out.write_text(text)
    return load_simtask(out).geometry


desc = description()
if kind == "label":
    from vcell_fenics.backend import realize as R

    orig = R.has_junction
    R.has_junction = lambda *a, **k: True  # force the label route for the analytic ball
geometry = realize_multi_compartment(desc, h=h, comm=MPI.COMM_SELF)
bd = skeleton_3d(geometry)
inner = (bd.pairs >= 0).all(axis=1)
tri = bd.elements[inner]
swap = bd.pairs[inner, 0] > bd.pairs[inner, 1]
tri[swap] = tri[swap][:, ::-1]
used, local = np.unique(tri, return_inverse=True)
T = local.reshape(-1, 3)
x = bd.points[used].copy()
tets = geometry.parent_mesh.topology.index_map(3).size_local
print(f"{kind} h={h} voxel={voxel}: {tets} tets, membrane {len(T)} triangles, {len(x)} vertices")


def stats(x: np.ndarray) -> tuple[float, float, float, float, float]:
    a, b, c = x[T[:, 0]], x[T[:, 1]], x[T[:, 2]]
    A = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    L = np.stack([np.linalg.norm(b - a, axis=1), np.linalg.norm(c - b, axis=1), np.linalg.norm(a - c, axis=1)])
    q = 4 * np.sqrt(3) * A / (L**2).sum(0)
    return float(q.min()), float(L.max()), float(L.min()), float(A.sum()), float(np.percentile(q, 1))


def v(x: np.ndarray) -> np.ndarray:
    rr = np.sqrt(x[:, 0] ** 2 + x[:, 2] ** 2)
    s = -np.exp(-x[:, 1] ** 2 / 0.25) * np.tanh(rr / 5) / (rr + 1e-12)
    return np.stack([s * x[:, 0], 0 * s, s * x[:, 2]], 1)


from vcell_fenics.backend.remesh_3d import _sharpest_fold  # noqa: E402

f0 = _sharpest_fold(x, T)
print(f"  as built: sharpest fold cos {f0:.3f}")
q0, L0, s0, A0, q1 = stats(x)
r0 = L0 / s0
print(
    f"  as built: quality min {q0:.3f} (1st pct {q1:.3f}); longest {L0 / h:.2f} h; shortest {s0 / h:.3f} h; "
    f"ratio {r0:.2f}; area {A0:.2f}"
)
crit = {
    "q<0.1(abs)": lambda q, L, s: q < 0.1,
    "q<0.5q0": lambda q, L, s: q < 0.5 * q0,
    "q<0.25q0": lambda q, L, s: q < 0.25 * q0,
    "L>1.46L0": lambda q, L, s: L > 1.46 * L0,
    "L>2L0": lambda q, L, s: L > 2 * L0,
    "L>2h(abs)": lambda q, L, s: L > 2 * h,
    "s<0.5s0": lambda q, L, s: s < 0.5 * s0,
    "s<0.25s0": lambda q, L, s: s < 0.25 * s0,
    "s<h/4(abs)": lambda q, L, s: s < h / 4,
    "ratio>2r0": lambda q, L, s: L / s > 2 * r0,
    "ratio>4r0": lambda q, L, s: L / s > 4 * r0,
    "fold<cos30": lambda q, L, s: _sharpest_fold(x, T) < np.cos(np.radians(30)),
    "fold<cos60": lambda q, L, s: _sharpest_fold(x, T) < 0.5,
}
fired: dict[str, float] = {}
dt, t = 0.05, 0.0
rows = []
while t < 12 + 1e-9:
    q, L, s, A, _ = stats(x)
    for k, f in crit.items():
        if k not in fired and f(q, L, s):
            fired[k] = round(t, 2)
    if abs(t / 2 - round(t / 2)) < 1e-6:
        rows.append(f"t={t:4.1f} q {q:.3f} L/L0 {L / L0:.2f} s/s0 {s / s0:.3f} ratio/r0 {L / s / r0:.2f} A/A0 {A / A0:.3f}")
    x = x + dt * v(x + 0.5 * dt * v(x))
    t += dt
print("  " + "\n  ".join(rows))
print("  fires at:", {k: fired.get(k, "never") for k in crit})
