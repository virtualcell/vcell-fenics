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
"""

from __future__ import annotations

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
