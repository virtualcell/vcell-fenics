"""Choosing a PETSc preconditioner that works at any MPI rank count.

The method-of-lines integrators default to GMRES + ILU (VCell's CVODE uses SPGMR + ILU). PETSc's ILU is
**sequential**: on a distributed (``mpiaij``) matrix ``PCSetUp`` fails with "Could not locate a solver type
for factorization type ILU and matrix type mpiaij" — found by the first MPI smoke run of the container
(integration step 10). PETSc's standard parallel stand-in is **block Jacobi**, whose default sub-solver
is an ILU(0) of each rank's diagonal block, so :func:`set_preconditioner` makes that substitution when the
matrix is distributed and leaves a serial run exactly as it was (bjacobi on one block *is* ILU, but the
serial path is kept byte-for-byte unchanged).

A direct ``lu`` needs no substitution: in parallel PETSc picks a distributed factorization package
(MUMPS in the conda-forge build) on its own.

The direct-solve options `direct_lu` (under MPI) and `DIRECT_MUMPS` turn off MUMPS's OpenMP tree parallelism
(`MUMPS_REPRODUCIBLE`), so a MUMPS solve gives the same bits on every run.
"""

from __future__ import annotations

from typing import Any

from mpi4py import MPI
from petsc4py import PETSc

# MUMPS's OpenMP tree parallelism (ICNTL(48); on by default in MUMPS >= 5.6 when it is built with OpenMP, as the
# conda-forge 5.8 build is) sums contributions in a thread-dependent order, so the same solve differs between runs in
# the last bits (~3e-15 on the force-balance Stokes solve; diagnosis of 2026-12-13, where OMP_NUM_THREADS=1 or this
# option made it bit-reproducible and OpenBLAS threads, PYTHONHASHSEED and ICNTL(7) did not). A deliberately
# unstable model grew that into different results from run to run. With it off, that solve is bit-reproducible
# (measured); MUMPS's MPI parallelism is not affected.
MUMPS_REPRODUCIBLE: dict[str, Any] = {"mat_mumps_icntl_48": 0}

# A direct solve by MUMPS at any rank count: the pivoting LU an indefinite (saddle-point) system needs. Copy it
# (`dict(DIRECT_MUMPS)`) or merge it into a new dict rather than handing the shared one to PETSc.
DIRECT_MUMPS: dict[str, Any] = {
    "ksp_type": "preonly",
    "pc_type": "lu",
    "pc_factor_mat_solver_type": "mumps",
    **MUMPS_REPRODUCIBLE,
}


def direct_lu(comm: MPI.Comm) -> dict[str, Any]:
    """The options of a direct solve by LU on `comm`. In serial PETSc factors with its own LU; on more than one rank it
    picks MUMPS on its own (module docstring), so the options then carry `MUMPS_REPRODUCIBLE` too. Only then: PETSc
    lists an option nothing read when it finalizes, and in serial nothing reads it."""

    options: dict[str, Any] = {"ksp_type": "preonly", "pc_type": "lu"}
    if comm.size > 1:
        options.update(MUMPS_REPRODUCIBLE)
    return options


def set_preconditioner(ksp: PETSc.KSP, pc_type: str) -> None:
    """``ksp.getPC().setType(pc_type)``, with ILU replaced by block-Jacobi/ILU(0) on more than one rank."""

    parallel = ksp.getComm().getSize() > 1
    ksp.getPC().setType("bjacobi" if parallel and pc_type == "ilu" else pc_type)
