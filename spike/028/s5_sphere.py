"""S5 (ADR 028 spike): the surface transfer between two unrelated triangulations of a sphere / an ellipsoid, both with
their vertices on the smooth surface (each the convex hull of a Fibonacci point set; the new one rotated and with a
different count). Conservation, the area change, the constant's change (the remesh-induced dilution) and the L2
error of a smooth field against h, for the conservative projection, its lumped variant and the consistent one."""

import sys
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parent))
from surface_transfer import SurfaceTransfer, tri_areas  # noqa: E402


def fib(n: int, axes: tuple[float, float, float], rot: Rotation | None = None) -> tuple[np.ndarray, np.ndarray]:
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    th = np.pi * (1 + 5**0.5) * i
    u = np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], 1)
    if rot is not None:
        u = rot.apply(u)
    T = ConvexHull(u).simplices
    x = u * np.array(axes)
    # outward orientation
    n = np.cross(x[T[:, 1]] - x[T[:, 0]], x[T[:, 2]] - x[T[:, 0]])
    flip = np.einsum("ij,ij->i", n, x[T].mean(1)) < 0
    T[flip] = T[flip][:, ::-1]
    return x, T


def field(x: np.ndarray) -> np.ndarray:
    return 1.0 + 0.5 * x[:, 0] + np.sin(2.0 * x[:, 1]) * np.cos(1.5 * x[:, 2])


def l2(x: np.ndarray, T: np.ndarray, c: np.ndarray, exact) -> float:  # type: ignore[no-untyped-def]
    # 6-point-free: edge-midpoint quadrature (exact for P2) on each flat triangle
    A = tri_areas(x, T)
    err = 0.0
    for i, j in ((0, 1), (1, 2), (2, 0)):
        mid = 0.5 * (x[T[:, i]] + x[T[:, j]])
        e = 0.5 * (c[T[:, i]] + c[T[:, j]]) - exact(mid)
        err += float((A / 3 * e**2).sum())
    return float(np.sqrt(err))


rot = Rotation.from_euler("xyz", [0.3, 0.7, 1.1])
for name, axes in (("sphere", (1.0, 1.0, 1.0)), ("ellipsoid", (1.0, 0.7, 0.5))):
    print(name)
    for h in (0.2, 0.1, 0.05, 0.025):
        n_old = int(4 * np.pi / (h * h * np.sqrt(3) / 4) / 2)
        xo, To = fib(n_old, axes)
        xn, Tn = fib(int(n_old * 1.13), axes, rot)
        st = SurfaceTransfer(xo, To, xn, Tn, gap=2 * h)
        co = field(xo)
        out = {}
        for label, kw in (("cons", {}), ("lumped", {"lumped": True}), ("consistent", {"consistent": True})):
            cn = st.project(co, **kw)
            t_old, t_new = st.totals(co, cn)
            out[label] = (abs(t_new - t_old) / abs(t_old), l2(xn, Tn, cn, field))
        interp = l2(xn, Tn, field(xn), field)
        one = st.project(np.ones(len(xo)))
        cov = st.coverage_old
        ratio = st.w / st.m_new
        print(
            f"  h={h}: old {len(To)} new {len(Tn)} tris; A_new/A_old-1 {st.area_new / st.area_old - 1:+.2e}; "
            f"old coverage [{cov.min():.12f}, {cov.max():.12f}]; w/m [{ratio.min():.4f}, {ratio.max():.4f}]; "
            f"constant 1 -> [{one.min():.6f}, {one.max():.6f}]"
        )
        print(
            "     total rel / L2 err: "
            + "; ".join(f"{k} {v[0]:.1e} / {v[1]:.2e}" for k, v in out.items())
            + f"; interpolant L2 {interp:.2e}"
        )
