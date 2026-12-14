"""The 3D moving membrane's fitted normal (vcell-fenics ADR 029 decisions 1 (b), 5 and 6, the per-node rate test).

Each node's discrete dilution rate under one move by ``s·n`` (``v = w``: the species ride the nodes), the moment
carry's ``M⁻¹ dM/dt 1``, against the exact ``s·H`` (H the sum of the principal curvatures): no time stepping. The
fitted normal must converge in angle at about second order, and its rate's largest error must fall with h and stay
within 5× of the exact normal's own floor (the P1 surface's pointwise error). The area-weighted normal stalls
(ADR 029's table). On thin ellipsoids, which no mesh here resolves, the guard and the diagnostic are checked, not the
order."""

from __future__ import annotations

import functools
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.linalg import spsolve

from vcell_fenics.backend.fitted_normal import H_KAPPA_WARNING, NormalFitFailed, Stencils, SurfaceFit, fit_normals

Array = NDArray[np.float64]


def _icosphere(level: int) -> tuple[Array, NDArray[np.int64]]:
    p = (1 + 5**0.5) / 2
    corners: list[tuple[float, float, float]] = [
        (-1, p, 0),
        (1, p, 0),
        (-1, -p, 0),
        (1, -p, 0),
        (0, -1, p),
        (0, 1, p),
        (0, -1, -p),
        (0, 1, -p),
    ]
    corners += [(p, 0, -1), (p, 0, 1), (-p, 0, -1), (-p, 0, 1)]
    v = [np.array(c, dtype=np.float64) / np.linalg.norm(c) for c in corners]
    f = [[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2]]
    f += [[10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11]]
    f += [[6, 2, 10], [8, 6, 7], [9, 8, 1]]
    for _ in range(level):
        cache: dict[tuple[int, int], int] = {}

        def mid(a: int, b: int, cache: dict[tuple[int, int], int] = cache) -> int:
            key = (min(a, b), max(a, b))
            if key not in cache:
                m = (v[a] + v[b]) / 2
                v.append(m / np.linalg.norm(m))
                cache[key] = len(v) - 1
            return cache[key]

        refined = []
        for a, b, c in f:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            refined += [[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]
        f = refined
    return np.array(v), np.asarray(f, dtype=np.int64)


@functools.cache
def _realized(h: float) -> tuple[Array, NDArray[np.int64]]:
    """The realized ball's membrane (Netgen, R = 0.5), its nodes on the unit sphere."""

    from tests.test_partition_remesh_3d import _ball_in_box
    from vcell_fenics.backend.multi_compartment import realize_multi_compartment

    mesh = realize_multi_compartment(_ball_in_box(), h=h).mesh_of("pm")
    n = mesh.topology.index_map(2).size_local
    x = np.asarray(mesh.geometry.x, dtype=np.float64)
    return x / np.linalg.norm(x, axis=1, keepdims=True), np.asarray(mesh.geometry.dofmap, dtype=np.int64)[:n]


def _outward(x: Array, t: NDArray[np.int64]) -> NDArray[np.int64]:
    f = np.cross(x[t[:, 1]] - x[t[:, 0]], x[t[:, 2]] - x[t[:, 0]])
    t = t.copy()
    flip = np.einsum("ij,ij->i", f, x[t].mean(axis=1)) < 0
    t[flip] = t[flip][:, ::-1]
    return t


def _area_normal(x: Array, t: NDArray[np.int64]) -> Array:
    f = np.cross(x[t[:, 1]] - x[t[:, 0]], x[t[:, 2]] - x[t[:, 0]])
    n = np.zeros_like(x)
    for k in range(3):
        np.add.at(n, t[:, k], f)
    result: Array = n / np.linalg.norm(n, axis=1, keepdims=True)
    return result


def _mass(x: Array, t: NDArray[np.int64]) -> csr_matrix:
    area = 0.5 * np.linalg.norm(np.cross(x[t[:, 1]] - x[t[:, 0]], x[t[:, 2]] - x[t[:, 0]]), axis=1)
    local = (np.ones((3, 3)) + np.eye(3)) / 12.0
    rows, cols = np.repeat(t, 3, axis=1).ravel(), np.tile(t, (1, 3)).ravel()
    return coo_matrix(((area[:, None, None] * local).ravel(), (rows, cols)), shape=(len(x), len(x))).tocsr()


def _rate(x: Array, t: NDArray[np.int64], w: Array, dt: float = 1e-6) -> Array:
    """Each node's dilution rate when the nodes (and the species with them) move at ``w``."""

    change = (_mass(x + dt * w, t) - _mass(x - dt * w, t)) / (2 * dt)
    result: Array = spsolve(_mass(x, t).tocsc(), np.asarray(change.sum(axis=1)).ravel())
    return result


def _exact(axes: Array, x: Array) -> tuple[Array, Array]:
    """The ellipsoid's unit normal and the sum of its principal curvatures at ``x`` (on it)."""

    d = 1.0 / axes**2
    g = x * d
    gn = np.linalg.norm(g, axis=1)
    return g / gn[:, None], (gn**2 * d.sum() - np.sum(g * g * d, axis=1)) / gn**3


def _errors(x: Array, t: NDArray[np.int64], axes: Array) -> dict[str, float]:
    """The fitted normal's largest angle error and each normal's largest relative rate error, for the speed
    ``s = 0.2 (1 + z + 1.2 xy)`` (uniform 0.2 on a sphere)."""

    x = x * axes
    t = _outward(x, t)
    sphere = bool(np.all(axes == axes[0]))
    s = 0.2 * np.ones(len(x)) if sphere else 0.2 * (1.0 + x[:, 2] + 1.2 * x[:, 0] * x[:, 1])
    n_exact, curvature = _exact(axes, x)
    exact = s * curvature
    scale = float(np.abs(exact).max())
    area = _area_normal(x, t)
    fitted, report = fit_normals(x, area, Stencils(t, len(x)))
    assert report.fallbacks == 0, report

    def rate_error(n: Array) -> float:
        return float(np.abs(_rate(x, t, s[:, None] * n) - exact).max() / scale)

    return {
        "angle": float(np.arccos(np.clip(np.sum(fitted * n_exact, axis=1), -1.0, 1.0)).max()),
        "fitted": rate_error(fitted),
        "area": rate_error(area),
        "exact": rate_error(n_exact),
    }


def _order(coarse: float, fine: float, ratio: float = 2.0) -> float:
    return float(np.log(coarse / fine) / np.log(ratio))


@pytest.mark.parametrize("axes", [(0.5, 0.5, 0.5), (0.6, 0.5, 0.4)], ids=["sphere", "ellipsoid"])
def test_the_fitted_normal_converges_on_icospheres_and_its_rate_stays_near_the_exact_normals(
    axes: tuple[float, float, float],
) -> None:
    errors = [_errors(*_icosphere(level), np.array(axes)) for level in (3, 4, 5)]
    for level, e in zip((3, 4, 5), errors, strict=True):
        print(f"icosphere {level} {axes}: " + ", ".join(f"{k} {v:.2e}" for k, v in e.items()))
    assert _order(errors[1]["angle"], errors[2]["angle"]) >= 1.7
    assert errors[0]["fitted"] > errors[1]["fitted"] > errors[2]["fitted"]
    if axes[0] == axes[2]:  # a sphere: the exact normal is exact here (no floor), so the fit's rate converges
        assert _order(errors[1]["fitted"], errors[2]["fitted"]) >= 1.7
    else:  # within 5× the exact normal's own floor (ADR 029 decision 6; measured 3.3× at worst)
        for e in errors:
            assert e["fitted"] <= 5.0 * e["exact"]


@pytest.mark.parametrize("axes", [(0.5, 0.5, 0.5), (0.6, 0.5, 0.4)], ids=["sphere", "ellipsoid"])
def test_the_fitted_normal_converges_on_realized_meshes_where_the_area_normal_stalls(
    axes: tuple[float, float, float],
) -> None:
    errors = {h: _errors(*_realized(h), np.array(axes)) for h in (0.2, 0.1, 0.05)}
    for h, e in errors.items():
        print(f"realized h = {h} {axes}: " + ", ".join(f"{k} {v:.2e}" for k, v in e.items()))
    assert errors[0.2]["fitted"] > errors[0.1]["fitted"] > errors[0.05]["fitted"]
    assert errors[0.05]["area"] > 0.1  # today's normal, not converging (ADR 029's table: 0.34 / 0.33)
    for h in (0.1, 0.05):  # below h = 0.2, within 5× the exact normal's floor (ADR 029 decision 6)
        assert errors[h]["fitted"] <= 5.0 * max(errors[h]["exact"], 2e-3)  # 2e-3: the sphere, as above


@pytest.mark.parametrize(("thin", "level"), [(0.1, 5), (0.05, 3)])
def test_on_a_thin_ellipsoid_the_guard_and_the_diagnostic_report_what_the_mesh_does_not_resolve(
    thin: float, level: int
) -> None:
    x, t = _icosphere(level)
    x = x * np.array([0.6, 0.5, thin])
    t = _outward(x, t)
    area = _area_normal(x, t)
    fitted, report = fit_normals(x, area, Stencils(t, len(x)))
    print(f"(0.6, 0.5, {thin}) icosphere {level}: {report}")
    assert report.h_kappa_max > H_KAPPA_WARNING
    angle = np.arccos(np.clip(np.sum(fitted * area, axis=1), -1.0, 1.0))
    assert float(angle.max()) <= 0.35 + 1e-12  # the guard: never more than 20° from the area-weighted normal
    if thin == 0.05:
        assert report.fallbacks > 0  # the fit folds on the rim at level 3; those nodes keep the area normal
        kept = np.all(np.abs(fitted - area) < 1e-14, axis=1)
        assert int(kept.sum()) >= report.fallbacks  # (a node on a symmetry axis fits to its area normal too)


def test_a_node_of_valence_four_fits_over_its_2_ring_and_a_degenerate_stencil_keeps_the_area_normal() -> None:
    # an octahedron: every node has 4 neighbours, so it fits over its 2-ring (the 5 others), whose offsets in the
    # tangent plane are the 4 neighbours' and the opposite pole's (0, 0): 4 distinct points for 5 coefficients, a
    # rank-deficient system, so every node keeps the area-weighted normal (here the radial one), never a NaN
    x = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype=np.float64)
    t = _outward(x, np.array([[0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4], [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5]]))
    area = _area_normal(x, t)
    stencils = Stencils(t, len(x))
    assert stencils.two_ring.all() and (stencils.count == 5).all()
    fitted, report = fit_normals(x, area, stencils)
    assert np.isfinite(fitted).all()
    assert np.allclose(np.linalg.norm(fitted, axis=1), 1.0)
    assert np.allclose(fitted, x, atol=1e-12)
    assert report.fallbacks == 6 and report.two_ring == 6


def test_in_2d_the_fit_is_never_built(monkeypatch: pytest.MonkeyPatch) -> None:
    # ADR 029 decision 3: 2D keeps its polygon normal, bit for bit (checked once against origin/main at 9b6ea02 on a
    # 2D normal-law partition run and a 2D single-domain front: every array equal). Here: neither 2D path builds a fit.
    from tests import test_backend_front_on_membrane as single
    from tests import test_moving_partition as partition
    from vcell_fenics.backend import fitted_normal

    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("a 2D front built the 3D fit")

    monkeypatch.setattr(fitted_normal.SurfaceFit, "__init__", refuse)
    problem = single._problem("0.2 * geom.normal", dim=2)
    single._run(problem, 2)
    partition._run("0.2 * geom.normal", {"rho": ("pm", "0.1", "1.0")}, strides=2, t=0.1)


def test_a_non_finite_coordinate_stops_the_fit_by_name() -> None:
    # review finding 1: checked before the SVD (which would raise LinAlgError), named on every rank
    from mpi4py import MPI

    x, t = _icosphere(2)
    t = _outward(x, t)
    area = _area_normal(x, t)
    x[3] = np.nan
    with pytest.raises(NormalFitFailed, match="non-finite"):
        fit_normals(x, area, Stencils(t, len(x)))
    fit = SurfaceFit(MPI.COMM_WORLD, np.arange(len(x)), np.ones(len(x), dtype=bool), t)
    with pytest.raises(NormalFitFailed, match="non-finite"):
        fit(x, area)


_NAN_ON_RANK_1 = """
import numpy as np
from mpi4py import MPI
from tests.test_fitted_normal import _area_normal, _icosphere, _outward
from vcell_fenics.backend.fitted_normal import NormalFitFailed, SurfaceFit

comm = MPI.COMM_WORLD
x, t = _icosphere(2)
t = _outward(x, t)
area = _area_normal(x, t)
nodes = np.arange(len(x))
fit = SurfaceFit(comm, nodes, nodes % 2 == comm.rank, t[comm.rank :: 2])  # every node local, half owned per rank
if comm.rank == 1:
    x[1] = np.nan  # a node rank 1 owns
try:
    fit(x, area)
    print(f"rank {comm.rank}: no error", flush=True)
except NormalFitFailed as error:
    print(f"rank {comm.rank}: NormalFitFailed: {error}", flush=True)
"""


def test_a_failed_fit_on_rank_0_stops_both_ranks_by_name(tmp_path: Path) -> None:
    # review finding 1: the failure is broadcast from rank 0, so rank 1 does not hang in the scatter
    script = tmp_path / "nan.py"
    script.write_text(_NAN_ON_RANK_1)
    mpiexec = Path(sys.executable).parent / "mpiexec"
    root = Path(__file__).resolve().parent.parent
    result = subprocess.run(
        [str(mpiexec), "-n", "2", sys.executable, str(script)],
        capture_output=True,
        text=True,
        timeout=300,
        cwd=root,
        env={**os.environ, "PYTHONPATH": str(root)},
    )
    assert result.returncode == 0, (result.stdout + result.stderr)[-3000:]
    for rank in (0, 1):
        assert f"rank {rank}: NormalFitFailed: the moving membrane's fitted normal" in result.stdout, result.stdout
