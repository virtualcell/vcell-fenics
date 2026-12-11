"""S3 (ADR 028 spike): Netgen on degraded 3D skeletons through the spawned child (decision 1.1 (b)).

Usage: s3_child.py CASE [h]   (also under `mpiexec -n 2`: rank 0 spawns, rank 1 waits on the broadcast)
CASE: unmoved | kink | twist3 | collapse | touch | sliver
For each case: which pre-check fires first (orientation by the divergence theorem, collapsed triangles, fold),
then the child forced past the pre-checks: its outcome, and the parent's survival.
"""

import sys
import time

import numpy as np
from mpi4py import MPI
from netgen.csg import CSGeometry, OrthoBrick, Pnt, Sphere

from vcell_fenics.backend.label_surfaces import LabelBoundary
from vcell_fenics.backend.partition_remesh import PartitionRemeshError
from vcell_fenics.backend.partition_remesh_3d import LAST, _check_orientation_3d, precheck_3d, refill_in_child

comm = MPI.COMM_WORLD
case = sys.argv[1]
h = float(sys.argv[2]) if len(sys.argv) > 2 else 0.1


def build_skeleton() -> tuple[LabelBoundary, np.ndarray, np.ndarray]:
    geo = CSGeometry()
    box = OrthoBrick(Pnt(-1, -1, -1), Pnt(1, 1, 1))
    ball = Sphere(Pnt(0, 0, 0), 0.5)
    geo.Add(ball)
    geo.Add(box - ball)
    ng = geo.GenerateMesh(maxh=h)
    x = np.array(ng.Coordinates(), dtype=float)
    E = ng.Elements3D().NumPy()
    cells = np.array(E["nodes"][:, :4], dtype=np.int64) - 1
    mat = np.array(E["index"], dtype=np.int64) - 1
    r = np.linalg.norm(x, axis=1)
    w = np.clip(1.0 - np.abs(r - 0.5) / 0.4, 0.0, 1.0)
    x = x.copy()
    if case == "kink":  # the ADR's probe: x stretched 1.6x on the upper half only
        x[:, 0] += 0.6 * x[:, 0] * w * (x[:, 2] > 0)
    elif case == "twist3":
        ang = 3.0 * w * np.clip(x[:, 2] / 0.5, -1, 1)
        c, s = np.cos(ang), np.sin(ang)
        x = np.stack([c * x[:, 0] - s * x[:, 1], s * x[:, 0] + c * x[:, 1], x[:, 2]], axis=1)
    elif case == "touch":  # the membrane pushed toward the x+ face until it is within 0.01 of it (no inversion)
        on = np.abs(r - 0.5) < 1e-9
        pole = on & (x[:, 0] > 0.45)
        x[pole, 0] += 0.49 - 0.0 * x[pole, 0]  # the cap near x = 0.5 pushed to ~0.99
    # skeleton (as skel3d.py)
    local = np.array([[1, 2, 3, 0], [0, 2, 3, 1], [0, 1, 3, 2], [0, 1, 2, 3]])
    faces = cells[:, local[:, :3]].reshape(-1, 3)
    apex = cells[:, local[:, 3]].ravel()
    region = np.repeat(mat, 4)
    key = np.sort(faces, axis=1)
    _, inv, counts = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    order = np.argsort(inv, kind="stable")
    starts = np.concatenate([[0], np.cumsum(counts)])
    els, pairs = [], []
    for f in range(len(counts)):
        idx = order[starts[f] : starts[f + 1]]
        i = idx[0]
        if counts[f] == 1:
            a, b = region[i], -1
        else:
            j = idx[1]
            if region[i] == region[j]:
                continue
            a, b = region[i], region[j]
        tri = faces[i]
        n = np.cross(x[tri[1]] - x[tri[0]], x[tri[2]] - x[tri[0]])
        if np.dot(n, x[apex[i]] - x[tri[0]]) > 0:
            tri = tri[::-1]
        els.append(tri)
        pairs.append((a, b))
    els = np.array(els)
    pairs = np.array(pairs)
    if case == "collapse":  # one membrane vertex moved onto the midpoint of the opposite edge of a triangle
        m = np.flatnonzero((pairs >= 0).all(axis=1))[0]
        t = els[m]
        x[t[0]] = 0.5 * (x[t[1]] + x[t[2]])
    if case == "sliver":  # a membrane triangle made a needle: area 1e-7 h^2 but not below the 1e-8 h^2 test
        m = np.flatnonzero((pairs >= 0).all(axis=1))[0]
        t = els[m]
        mid = 0.5 * (x[t[1]] + x[t[2]])
        x[t[0]] = mid + 1e-6 * h * (x[t[0]] - mid) / np.linalg.norm(x[t[0]] - mid)
    used, li = np.unique(els, return_inverse=True)
    bd = LabelBoundary(dim=3, points=x[used].copy(), elements=li.reshape(-1, 3).astype(np.int64), pairs=pairs)
    a, b, c, d = (x[cells[:, k]] for k in range(4))
    vol = np.einsum("ij,ij->i", b - a, np.cross(c - a, d - a)) / 6.0
    return bd, mat, vol


report: dict[str, object] = {"case": case, "ranks": comm.size}
bd: LabelBoundary | None = None
if comm.rank == 0:
    bd, mat, vol = build_skeleton()
    report["inverted_tets"] = int((np.sign(vol) != np.sign(np.median(vol))).sum())
    for name, check in (
        ("orientation", lambda: _check_orientation_3d(bd, mat, np.abs(vol))),
        ("collapsed+fold", lambda: precheck_3d(bd, h)),
    ):
        try:
            out = check()
            report[name] = f"pass {out if out else ''}"
        except PartitionRemeshError as e:
            report[name] = f"FIRES: {e}"
# forced past the pre-checks: the child, on rank 0; its outcome broadcast before any collective
outcome: object = None
if comm.rank == 0:
    t0 = time.perf_counter()
    try:
        assert bd is not None
        p, c, m = refill_in_child(bd, h)
        outcome = f"filled: {len(c)} tets; child {LAST}"
    except Exception as e:  # noqa: BLE001
        outcome = f"named stop ({type(e).__name__}): {e}"
    report["child_wall"] = round(time.perf_counter() - t0, 3)
outcome = comm.bcast(outcome, root=0)
comm.Barrier()
if comm.rank == 0:
    report["outcome"] = outcome
    for k, v in report.items():
        print(f"{k}: {v}", flush=True)
print(f"rank {comm.rank}: alive after the child, got the outcome ({str(outcome)[:30]}...)", flush=True)
