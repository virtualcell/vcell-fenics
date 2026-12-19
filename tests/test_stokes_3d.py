"""The Stokes and multiphase drivers on fixed 3D domains, and on two ranks against one (ADR 032 increment M2,
verification matrix row 14).

Four drivers, each against a manufactured solution on the unit cube:

- **Taylor–Hood, Dirichlet** (`solve_incompressible_stokes`): ADR 032 X2's case, `u* = curl(0, 0, sin πx sin πy
  sin πz)`, `p* = cos πx sin πy · z`, the velocity held on the whole boundary.
- **Taylor–Hood, Nitsche normal slip** (`solve_incompressible_stokes_slip`), **H(div) BDM/DG**
  (`solve_incompressible_stokes_hdiv_slip`) and the **two-phase mixture** (`solve_two_phase_stokes`, a Nitsche slip
  per phase): free slip on the cube's faces needs `u·n = 0` and a zero tangential traction there. The fields

      U = (sin πx cos πy cos πz, cos πx sin πy cos πz, −2 cos πx cos πy sin πz),
      V = (sin πx cos πy cos πz, −cos πx sin πy cos πz, 0)

  are divergence-free, vanish normally on every face, and their tangential strains (`ε_xy`, `ε_xz` on `x = 0, 1`,
  and so on) and normal derivatives of the tangential components vanish there too. So each is an exact free-slip
  solution for the symmetric-gradient (Taylor–Hood, two-phase) and the gradient (H(div)) viscous forms alike, with
  `p* = cos πx cos πy cos πz` and the forcing built from them. The two-phase case takes `v_n = U`, `v_s = V`, with a
  drag `ξ = 5` and unequal viscosities, so the drag, the shared pressure and both slips are exercised.

The pressure is compared with its mean removed (the drivers pin one node, or for H(div) none).

**Two ranks against one.** The same unit-cube mesh distributed over two ranks; every driver's velocity and pressure
compared node by node (Taylor–Hood: at the dofs; H(div): its BDM velocity and DG pressure evaluated at each cell's
centroid). The three pinned drivers pin the pressure at the same node at any rank count (ADR 032 decision 4), so their
pressures are compared as they are; the H(div) pressure, which has no pin, with its mean removed.
"""

from __future__ import annotations

import json
import logging
import math
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import ufl
from dolfinx import fem
from dolfinx.mesh import Mesh, create_unit_cube
from mpi4py import MPI
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from vcell_fenics.backend._typing import UflExpr
from vcell_fenics.backend.multiphase import solve_two_phase_stokes
from vcell_fenics.backend.stokes import solve_incompressible_stokes, solve_incompressible_stokes_slip
from vcell_fenics.backend.stokes_hdiv import solve_incompressible_stokes_hdiv_slip

CASES = ("dirichlet", "slip", "two_phase", "hdiv")
_ROOT = Path(__file__).resolve().parent.parent


def _integral(mesh: Mesh, form: UflExpr) -> float:
    return float(mesh.comm.allreduce(fem.assemble_scalar(fem.form(form)), op=MPI.SUM))


def _l2(mesh: Mesh, field: UflExpr) -> float:
    return math.sqrt(_integral(mesh, ufl.inner(field, field) * ufl.dx(domain=mesh)))


def _mean_free_error(mesh: Mesh, p_h: fem.Function, p_star: UflExpr) -> float:
    dx = ufl.dx(domain=mesh)
    volume = _integral(mesh, 1.0 * dx)
    shift = (_integral(mesh, p_h * dx) - _integral(mesh, p_star * dx)) / volume
    return _l2(mesh, p_h - p_star - shift)


def _free_slip_fields(mesh: Mesh) -> tuple[UflExpr, UflExpr, UflExpr]:
    x = ufl.SpatialCoordinate(mesh)
    s = [ufl.sin(math.pi * x[i]) for i in range(3)]
    c = [ufl.cos(math.pi * x[i]) for i in range(3)]
    big_u = ufl.as_vector([s[0] * c[1] * c[2], c[0] * s[1] * c[2], -2.0 * c[0] * c[1] * s[2]])
    big_v = ufl.as_vector([s[0] * c[1] * c[2], -c[0] * s[1] * c[2], 0.0 * x[0]])
    return big_u, big_v, c[0] * c[1] * c[2]


def _stress_forcing(u: UflExpr, p: UflExpr, nu: float) -> UflExpr:
    return -ufl.div(2.0 * nu * ufl.sym(ufl.grad(u))) + ufl.grad(p)


def solve_case(case: str, n: int, comm: MPI.Comm = MPI.COMM_WORLD) -> dict[str, Any]:
    """Solve `case` on the unit cube of `n`³ × 6 tetrahedra. Returns the errors, the global dof count and the
    discrete fields (`velocities`: one or two vector Functions; `pressure`)."""

    mesh = create_unit_cube(comm, n, n, n)
    dx = ufl.dx(domain=mesh)
    normal = ufl.FacetNormal(mesh)
    if case == "dirichlet":
        x = ufl.SpatialCoordinate(mesh)
        psi = ufl.sin(math.pi * x[0]) * ufl.sin(math.pi * x[1]) * ufl.sin(math.pi * x[2])
        u_star = ufl.as_vector([psi.dx(1), -psi.dx(0), 0.0 * x[0]])
        p_star = ufl.cos(math.pi * x[0]) * ufl.sin(math.pi * x[1]) * x[2]
        u, p = solve_incompressible_stokes(mesh, forcing=_stress_forcing(u_star, p_star, 1.0), velocity=u_star)
        velocities, exacts = [u], [u_star]
    elif case == "slip":
        u_star, _, p_star = _free_slip_fields(mesh)
        u, p = solve_incompressible_stokes_slip(
            mesh, forcing=_stress_forcing(u_star, p_star, 1.0), normal_velocity=ufl.dot(u_star, normal)
        )
        velocities, exacts = [u], [u_star]
    elif case == "two_phase":
        v_n, v_s, p_star = _free_slip_fields(mesh)
        drag, nu_n, nu_s = 5.0, 1.0, 0.5
        un, us, p = solve_two_phase_stokes(
            mesh,
            drag=drag,
            forcing_n=_stress_forcing(v_n, p_star, nu_n) + drag * (v_n - v_s),
            forcing_s=_stress_forcing(v_s, p_star, nu_s) + drag * (v_s - v_n),
            normal_velocity_n=ufl.dot(v_n, normal),
            normal_velocity_s=ufl.dot(v_s, normal),
            viscosity_n=nu_n,
            viscosity_s=nu_s,
        )
        velocities, exacts = [un, us], [v_n, v_s]
    elif case == "hdiv":
        u_star, _, p_star = _free_slip_fields(mesh)
        zero = fem.Function(fem.functionspace(mesh, ("Lagrange", 1, (3,))))  # u*·n = 0 on every face
        forcing = -ufl.div(ufl.grad(u_star)) + ufl.grad(p_star)  # H(div) uses the gradient form ν ∇u : ∇v
        u, p = solve_incompressible_stokes_hdiv_slip(mesh, boundary_velocity=zero, forcing=forcing)
        velocities, exacts = [u], [u_star]
    else:
        raise ValueError(case)
    dofs = sum(v.function_space.dofmap.index_map.size_global * v.function_space.dofmap.index_map_bs for v in velocities)
    dofs += p.function_space.dofmap.index_map.size_global
    return {
        "mesh": mesh,
        "dofs": dofs,
        "velocity_error": max(_l2(mesh, v - e) for v, e in zip(velocities, exacts, strict=True)),
        "pressure_error": _mean_free_error(mesh, p, p_star),
        "divergence": _l2(mesh, ufl.div(sum(velocities[1:], velocities[0]))),
        "normal_flux": math.sqrt(
            _integral(mesh, sum(ufl.dot(v, normal) ** 2 for v in velocities) * ufl.ds(domain=mesh))
        ),
        "velocities": velocities,
        "pressure": p,
        "mean_pressure": _integral(mesh, p * dx) / _integral(mesh, 1.0 * dx),
    }


def _centroid_values(mesh: Mesh, field: fem.Function) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """`field` at each owned cell's centroid: (centroids, values)."""

    tdim = mesh.topology.dim
    cells = np.arange(mesh.topology.index_map(tdim).size_local, dtype=np.int32)
    nodes = mesh.geometry.x[mesh.geometry.dofmap[cells]]
    centroids = nodes.mean(axis=1)
    values = field.eval(centroids, cells)
    return centroids, np.asarray(values, dtype=np.float64).reshape(len(cells), -1)


def _owned_nodal(field: fem.Function) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    space = field.function_space
    size, bs = space.dofmap.index_map.size_local, space.dofmap.index_map_bs
    return space.tabulate_dof_coordinates()[:size], field.x.array[: size * bs].reshape(size, bs).copy()


def gathered_fields(case: str, result: dict[str, Any]) -> dict[str, tuple[NDArray[np.float64], NDArray[np.float64]]]:
    """Every field of a solved case as (points, values), gathered on rank 0 (other ranks get an empty dict)."""

    mesh: Mesh = result["mesh"]
    sample: Callable[[fem.Function], tuple[NDArray[np.float64], NDArray[np.float64]]]
    sample = (lambda f: _centroid_values(mesh, f)) if case == "hdiv" else _owned_nodal
    named = {f"velocity{i}": v for i, v in enumerate(result["velocities"])} | {"pressure": result["pressure"]}
    out: dict[str, tuple[NDArray[np.float64], NDArray[np.float64]]] = {}
    for name, field in named.items():
        points, values = sample(field)
        parts = mesh.comm.gather((points, values))
        if mesh.comm.rank == 0 and parts is not None:
            out[name] = (np.vstack([q for q, _ in parts]), np.vstack([v for _, v in parts]))
    return out


_PROBE = """
import sys
import numpy as np
from mpi4py import MPI
from tests.test_stokes_3d import gathered_fields, solve_case
n, folder = int(sys.argv[1]), sys.argv[2]
for case in sys.argv[3:]:
    fields = gathered_fields(case, solve_case(case, n))
    if MPI.COMM_WORLD.rank == 0:
        arrays = {f"{k}_x": v[0] for k, v in fields.items()} | {f"{k}_v": v[1] for k, v in fields.items()}
        np.savez(f"{folder}/{case}.npz", **arrays)
"""


def run_probe(cases: tuple[str, ...], n: int, ranks: int, folder: Path) -> dict[str, dict[str, NDArray[np.float64]]]:
    """Solve each of `cases` at `n` in one `mpiexec -n ranks` process and load its gathered fields."""

    folder.mkdir(parents=True, exist_ok=True)
    mpiexec = Path(sys.executable).parent / "mpiexec"
    done = subprocess.run(
        [str(mpiexec), "-n", str(ranks), sys.executable, "-c", _PROBE, str(n), str(folder), *cases],
        capture_output=True,
        text=True,
        timeout=1800,
        cwd=_ROOT,
    )
    assert done.returncode == 0, done.stderr[-3000:]
    loaded: dict[str, dict[str, NDArray[np.float64]]] = {}
    for case in cases:
        with np.load(folder / f"{case}.npz") as data:
            loaded[case] = {k: np.asarray(data[k]) for k in data.files}
    return loaded


def rank_gaps(case: str, one: dict[str, NDArray[np.float64]], two: dict[str, NDArray[np.float64]]) -> dict[str, float]:
    """The largest node-by-node difference of each field, relative to the field's largest value."""

    gaps: dict[str, float] = {}
    for key in sorted(k[:-2] for k in one if k.endswith("_x")):
        x1, v1, x2, v2 = one[f"{key}_x"], one[f"{key}_v"], two[f"{key}_x"], two[f"{key}_v"]
        assert x1.shape == x2.shape, key
        distance, twin = cKDTree(x1).query(x2)
        assert float(distance.max()) < 1e-12, (key, float(distance.max()))  # the same nodes
        a, b = v1[twin], v2
        scale = np.abs(a).max()
        if key == "pressure" and case == "hdiv":
            # No pin: the direct solve of the singular system leaves an arbitrary constant (measured 1e2 to 6e2 at
            # n = 4 and 6, on fields of order 1), different at each rank count. Compared with it removed, relative
            # to the field as solved, whose round-off that constant sets.
            a, b = a - a.mean(), b - b.mean()
        gaps[key] = float(np.abs(b - a).max() / scale)
    return gaps


# --------------------------------------------------------------------------------------------------------------------
# Default suite: a coarse 3D solve of each driver, and two ranks against one at n = 4.
# --------------------------------------------------------------------------------------------------------------------

# (velocity, pressure) bounds at n = 4: about twice the errors measured there (2026-12-19). The orders are the
# integration tests' job.
_COARSE = {"dirichlet": (0.05, 0.5), "slip": (0.03, 0.08), "two_phase": (0.03, 0.08), "hdiv": (0.03, 1.0)}


@pytest.mark.parametrize("case", CASES)
def test_each_stokes_driver_solves_a_3d_manufactured_flow(case: str, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO, logger="vcell_fenics.backend.solver_checks"):
        result = solve_case(case, 4)
    velocity_bound, pressure_bound = _COARSE[case]
    assert result["velocity_error"] < velocity_bound, result["velocity_error"]
    assert result["pressure_error"] < pressure_bound, result["pressure_error"]
    if case == "hdiv":  # pointwise divergence-free, and v·n = 0 strongly (ADR 032 decision 5)
        assert result["divergence"] < 1e-9 and result["normal_flux"] < 1e-9, result
    logged = [r.getMessage() for r in caplog.records if "dofs" in r.getMessage()]
    assert logged and "MUMPS memory" in logged[-1] and "None" not in logged[-1], logged  # ADR 032 decision 3.2


def test_the_3d_stokes_drivers_on_two_ranks_match_one_node_by_node(tmp_path: Path) -> None:
    # One process per rank count runs all four drivers on the unit cube at n = 4 (2.3k to 9k dofs each).
    one = run_probe(CASES, 4, 1, tmp_path / "one")
    two = run_probe(CASES, 4, 2, tmp_path / "two")
    gaps = {case: rank_gaps(case, one[case], two[case]) for case in CASES}
    print("two ranks against one, node by node (relative to each field's max):", json.dumps(gaps))
    # ADR 031 decision 6's target. Measured at n = 8 (2026-12-19): <= 9.5e-12 with the global pin. With the per-rank
    # pin it replaced, the pressure differed by 0.37-0.92 of its max and the slip velocities by up to 1.7e-2.
    assert max(max(g.values()) for g in gaps.values()) < 1e-9, gaps


# --------------------------------------------------------------------------------------------------------------------
# Integration: the orders in 3D (ADR 032 decision 5).
# --------------------------------------------------------------------------------------------------------------------

# (levels, velocity order floor, pressure order floor) on the last pair of levels. Measured 2026-12-19 (velocity,
# pressure): dirichlet 3.01, 3.31 (12 -> 16); slip 3.00, 2.14 and two_phase 2.99, 2.07 (8 -> 12); hdiv 3.25, 1.81
# (6 -> 8; 1.87 at 8 -> 10, approaching DG1's 2 from below, hence its lower floor).
_ORDERS: dict[str, tuple[tuple[int, ...], float, float]] = {
    "dirichlet": ((8, 12, 16), 2.7, 1.8),
    "slip": ((4, 8, 12), 2.7, 1.8),
    "two_phase": ((4, 8, 12), 2.7, 1.8),
    "hdiv": ((4, 6, 8), 2.7, 1.7),
}


@pytest.mark.integration
@pytest.mark.parametrize("case", CASES)
def test_a_3d_stokes_driver_converges_at_its_design_order(case: str) -> None:
    levels, velocity_floor, pressure_floor = _ORDERS[case]
    runs = [solve_case(case, n) for n in levels]
    rate = math.log(levels[-1] / levels[-2])
    velocity_order = math.log(runs[-2]["velocity_error"] / runs[-1]["velocity_error"]) / rate
    pressure_order = math.log(runs[-2]["pressure_error"] / runs[-1]["pressure_error"]) / rate
    table = [
        (n, r["dofs"], f"{r['velocity_error']:.3e}", f"{r['pressure_error']:.3e}")
        for n, r in zip(levels, runs, strict=True)
    ]
    print(f"{case}:", table, f"orders u {velocity_order:.2f} p {pressure_order:.2f}")
    assert velocity_order > velocity_floor, velocity_order
    assert pressure_order > pressure_floor, pressure_order
    if case == "hdiv":
        assert max(r["divergence"] for r in runs) < 1e-9 and max(r["normal_flux"] for r in runs) < 1e-9
