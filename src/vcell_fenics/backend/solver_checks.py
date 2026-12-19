"""Catching a PETSc solve that failed without saying so.

PETSc raises on a failed solve only when asked to (``ksp_error_if_not_converged``), and DOLFINx's
``LinearProblem.solve`` / ``NonlinearProblem.solve`` leave the check to the caller (their docstrings say so). Two
failures then pass silently, and both were seen in ``ForceBalanceMeshMotion`` (the leading-edge-spike test, 2026-12-13
diagnosis):

- a **non-positive converged reason**: a MUMPS factorization that fails (``INFOG(1) = -9``) leaves the KSP at
  ``DIVERGED_PC_FAILED`` (-11) and the solution untouched or garbage;
- a **"converged" solve whose solution is not finite**: a ``preonly`` KSP reports ``CONVERGED_ITS`` (4) after one
  application of its preconditioner whatever that produced, so PETSc's native LU of a matrix with NaN entries (a mesh
  cell of exactly zero area) returns an all-NaN solution with reason 4.

`check_ksp` / `check_snes` test both after a solve, and raise `SolveFailed` (a `SolveError`, which the CLI reports as a
one-line error) on every rank together: the reason is collective in PETSc, and the non-finite flag is reduced over the
solver's communicator, so no rank is left waiting in a later collective call. The cost is one reason query, one
``isfinite`` pass over the rank's owned entries and one small ``allreduce`` per solve. `solve_checked` runs a DOLFINx
problem's ``solve()`` and checks it.

A TS (method-of-lines) solve needs none of this: PETSc's ``TSSetErrorIfStepFails`` defaults to true, so a step that
cannot be taken raises, and its Newton solve rejects a non-finite residual (``DIVERGED_FNORM_NAN``) before that.

`solve_direct_logged` is `solve_checked` for a direct (MUMPS) solve whose cost is to be recorded: it logs, on rank 0
at INFO level, the system's size, the solve's wall time and MUMPS's memory (ADR 032 decision 3.2, which sets no dof
threshold and asks instead for the cost of each solve to be visible).
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from mpi4py import MPI
from petsc4py import PETSc

from vcell_fenics.backend.diagnostics import SolveError

if TYPE_CHECKING:
    from dolfinx.fem.petsc import LinearProblem, NonlinearProblem


class SolveFailed(SolveError):
    """A PETSc linear or nonlinear solve returned without raising, but failed: its converged reason is not positive,
    or its solution has a non-finite (NaN/Inf) entry. Raised on every rank together."""


def _reason_names(reasons: type) -> dict[int, str]:
    return {
        int(value): name for name, value in vars(reasons).items() if not name.startswith("_") and isinstance(value, int)
    }


_KSP_REASONS = _reason_names(PETSc.KSP.ConvergedReason)
_SNES_REASONS = _reason_names(PETSc.SNES.ConvergedReason)
_LINEAR_HINT = (
    "a direct solve fails so when the system is singular or its matrix not finite (a degenerate or inverted mesh cell, "
    "an unconstrained null space); an iterative one when it ran out of iterations"
)
_NEWTON_HINT = (
    "Newton did not reach its tolerance: the step may be too large for the nonlinearity, or the problem ill-posed"
)


def _check(
    kind: str, hint: str, reason: int, names: dict[int, str], solution: PETSc.Vec, comm: MPI.Comm, what: str
) -> None:
    # bit 1: the reason (the same on every rank in PETSc, reduced anyway); bit 2: a non-finite entry on some rank
    local = (1 if reason <= 0 else 0) | (0 if np.isfinite(solution.array_r).all() else 2)
    flags = comm.allreduce(local, op=MPI.BOR) if comm.size > 1 else local
    if not flags:
        return
    name = names.get(reason, "unknown")
    if flags & 1:
        raise SolveFailed(f"{what}: the {kind} solve did not converge ({name}, reason {reason}) -- {hint}")
    raise SolveFailed(
        f"{what}: the {kind} solve returned a non-finite (NaN/Inf) solution although PETSc reported {name} (reason "
        f"{reason}) -- the system's matrix or right-hand side is likely not finite (a degenerate mesh cell, a division "
        f"by zero in a coefficient)"
    )


def check_ksp(ksp: PETSc.KSP, solution: PETSc.Vec, what: str) -> None:
    """Raise `SolveFailed` (on every rank) if `ksp`'s last solve did not converge or left `solution` non-finite.
    `what` names the solve in the message."""

    reason = int(ksp.getConvergedReason())  # type: ignore[call-overload]  # petsc4py stubs the reason as an enum class
    _check("linear", _LINEAR_HINT, reason, _KSP_REASONS, solution, ksp.getComm().tompi4py(), what)


def check_snes(snes: PETSc.SNES, solution: PETSc.Vec, what: str) -> None:
    """Raise `SolveFailed` (on every rank) if `snes`'s last solve did not converge or left `solution` non-finite."""

    reason = int(snes.getConvergedReason())  # type: ignore[call-overload]  # petsc4py stubs the reason as an enum class
    _check("nonlinear (Newton)", _NEWTON_HINT, reason, _SNES_REASONS, solution, snes.getComm().tompi4py(), what)


def solve_checked(problem: LinearProblem | NonlinearProblem, what: str) -> None:
    """``problem.solve()``, then `check_ksp` or `check_snes` on its solver and solution vector."""

    problem.solve()
    solver = problem.solver
    if isinstance(solver, PETSc.SNES):
        check_snes(solver, problem.x, what)
    else:
        check_ksp(solver, problem.x, what)


_LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class DirectSolveCost:
    """The cost of one direct solve, as `solve_direct_logged` logs it.

    `seconds` is the wall time of ``problem.solve()`` (assembly, factorization and the triangular solves; the largest
    over the ranks). `peak_memory_mb` and `total_memory_mb` are MUMPS's INFOG(21) and INFOG(22): the memory, in
    millions of bytes, that its factorization actually used on the rank that used the most, and summed over the ranks.
    Both are `None` when the solve was not a MUMPS factorization."""

    what: str
    dofs: int
    seconds: float
    peak_memory_mb: int | None
    total_memory_mb: int | None


def solve_direct_logged(problem: LinearProblem, what: str) -> DirectSolveCost:
    """`solve_checked`, then log (rank 0, INFO, logger ``vcell_fenics.backend.solver_checks``) and return its
    `DirectSolveCost`."""

    comm = problem.x.getComm().tompi4py()
    start = time.perf_counter()
    solve_checked(problem, what)
    elapsed = time.perf_counter() - start
    seconds = float(comm.allreduce(elapsed, op=MPI.MAX)) if comm.size > 1 else elapsed
    peak: int | None = None
    total: int | None = None
    pc = problem.solver.getPC()
    if pc.getType() == "lu" and pc.getFactorSolverType() == "mumps":
        factor = pc.getFactorMatrix()
        peak, total = int(factor.getMumpsInfog(21)), int(factor.getMumpsInfog(22))
    cost = DirectSolveCost(
        what=what, dofs=int(problem.x.getSize()), seconds=seconds, peak_memory_mb=peak, total_memory_mb=total
    )
    if comm.rank == 0:
        _LOG.info(
            "%s: %d dofs on %d rank(s), %.3g s (assembly + factorization + solve), MUMPS memory %s MB peak per rank, "
            "%s MB in all",
            what,
            cost.dofs,
            comm.size,
            seconds,
            peak,
            total,
        )
    return cost
