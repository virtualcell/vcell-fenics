"""The check after every PETSc solve (`backend/solver_checks.py`): a solve that failed without raising -- a
non-positive converged reason, or a "converged" solve with a non-finite solution -- raises `SolveFailed`, on every
rank together."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import ufl
from dolfinx import fem
from dolfinx.fem.petsc import LinearProblem, NonlinearProblem
from dolfinx.mesh import create_unit_square, exterior_facet_indices
from mpi4py import MPI

from vcell_fenics.backend.diagnostics import SolveError
from vcell_fenics.backend.linear_solvers import direct_lu
from vcell_fenics.backend.solver_checks import SolveFailed, check_ksp, solve_checked


def _poisson(coefficient: float, options: dict[str, object]) -> LinearProblem:
    """-div(k grad u) = 1 on the unit square, u = 0 on its boundary."""

    mesh = create_unit_square(MPI.COMM_WORLD, 8, 8)
    space = fem.functionspace(mesh, ("Lagrange", 1))
    mesh.topology.create_connectivity(1, 2)
    boundary = fem.locate_dofs_topological(space, 1, exterior_facet_indices(mesh.topology))
    u, v = ufl.TrialFunction(space), ufl.TestFunction(space)
    k = fem.Constant(mesh, coefficient)
    return LinearProblem(
        k * ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx,
        fem.Constant(mesh, 1.0) * v * ufl.dx,
        bcs=[fem.dirichletbc(fem.Function(space), boundary)],
        petsc_options_prefix=f"test_solver_checks_{id(k):x}_",
        petsc_options=options,
    )


def test_a_good_solve_passes() -> None:
    problem = _poisson(1.0, direct_lu(MPI.COMM_WORLD))
    solve_checked(problem, "the Poisson solve")
    assert np.isfinite(problem.x.array_r).all() and np.abs(problem.x.array_r).max() > 0.0


def test_a_solve_that_did_not_converge_raises() -> None:
    # CG stopped after one iteration: PETSc returns quietly with KSP_DIVERGED_ITS (-3)
    problem = _poisson(1.0, {"ksp_type": "cg", "pc_type": "none", "ksp_max_it": 1, "ksp_rtol": 1e-12})
    expected = r"the Poisson solve: the linear solve did not converge \(DIVERGED_(MAX_)?ITS?, reason -3"
    with pytest.raises(SolveFailed, match=expected):
        solve_checked(problem, "the Poisson solve")


def test_a_converged_solve_with_a_nan_solution_raises() -> None:
    # a NaN matrix through a preonly LU: PETSc reports CONVERGED_ITS (reason 4), the solution is all NaN
    problem = _poisson(float("nan"), direct_lu(MPI.COMM_WORLD))
    with pytest.raises(SolveFailed, match="non-finite") as raised:
        solve_checked(problem, "the Poisson solve")
    assert int(problem.solver.getConvergedReason()) > 0  # type: ignore[call-overload]  # the case the reason misses
    assert isinstance(raised.value, SolveError)  # reported by the CLI as a one-line error


def test_a_newton_solve_that_did_not_converge_raises() -> None:
    mesh = create_unit_square(MPI.COMM_WORLD, 4, 4)
    space = fem.functionspace(mesh, ("Lagrange", 1))
    u, v = fem.Function(space), ufl.TestFunction(space)
    u.x.array[:] = 1.0
    residual = (u**3 - 8.0) * v * ufl.dx  # u = 2, by Newton from 1, which one iteration does not reach
    problem = NonlinearProblem(
        residual,
        u,
        petsc_options_prefix="test_solver_checks_newton_",
        petsc_options={"snes_type": "newtonls", "snes_max_it": 1, "snes_rtol": 1e-12, **direct_lu(mesh.comm)},
    )
    with pytest.raises(SolveFailed, match=r"the cube root: the nonlinear \(Newton\) solve did not converge"):
        solve_checked(problem, "the cube root")


_ONE_RANK_NAN = """
import numpy as np
from mpi4py import MPI
from tests.test_backend_solver_checks import _poisson
from vcell_fenics.backend.linear_solvers import direct_lu
from vcell_fenics.backend.solver_checks import SolveFailed, check_ksp

problem = _poisson(1.0, direct_lu(MPI.COMM_WORLD))
problem.solve()
if MPI.COMM_WORLD.rank == 1:
    problem.x.array[0] = np.nan  # a non-finite entry on one rank only
try:
    check_ksp(problem.solver, problem.x, "the Poisson solve")
    print(f"RANK {MPI.COMM_WORLD.rank} passed", flush=True)
except SolveFailed:
    print(f"RANK {MPI.COMM_WORLD.rank} raised", flush=True)
"""


def test_a_nan_on_one_rank_raises_on_every_rank() -> None:
    mpiexec = Path(sys.executable).parent / "mpiexec"
    root = Path(__file__).resolve().parent.parent
    result = subprocess.run(
        [str(mpiexec), "-n", "2", sys.executable, "-c", _ONE_RANK_NAN],
        capture_output=True,
        text=True,
        timeout=300,
        cwd=root,
    )
    assert result.returncode == 0, result.stderr[-3000:]
    lines = sorted(ln for ln in result.stdout.splitlines() if ln.startswith("RANK "))
    assert lines == ["RANK 0 raised", "RANK 1 raised"], result.stdout


def test_check_ksp_reads_the_vector_it_is_given() -> None:
    problem = _poisson(1.0, direct_lu(MPI.COMM_WORLD))
    problem.solve()
    check_ksp(problem.solver, problem.x, "the Poisson solve")  # finite: passes
    problem.x.array[0] = np.inf
    with pytest.raises(SolveFailed, match="non-finite"):
        check_ksp(problem.solver, problem.x, "the Poisson solve")
