"""Every CG + GAMG solve carries `linear_solvers.GAMG_REPRODUCIBLE`, so a mesh motion's harmonic extension, set up
again on the moved mesh, gives the same bits on every run.

With PETSc's default the re-set-up solve differed between runs in about 2 to 4 % of runs (the diagnosis in
`linear_solvers.py`), so one repeat of the same input in one process cannot catch a regression reliably. The fast
tests check the mechanism instead: the option is one GAMG reads, every GAMG option set in `src/` merges it, and the
solvers the moving paths build carry it. The integration test repeats the measured reproducer 300 times, where PETSc's
default differed 4 times out of 300 (so it would pass by luck about 2 % of the time without the option) and the option
0 times.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import ufl
from dolfinx import fem
from dolfinx import mesh as dmesh
from dolfinx.fem.petsc import LinearProblem
from mpi4py import MPI
from petsc4py import PETSc

from tests.test_moving_cell_species import _disk
from tests.test_moving_partition import _run
from vcell_fenics.backend import discrete, moving_partition
from vcell_fenics.backend.discrete import _HarmonicExtension
from vcell_fenics.backend.linear_solvers import GAMG_REPRODUCIBLE, unique_prefix
from vcell_fenics.backend.multi_compartment import realize_multi_compartment


def _gamg_reads(options: dict[str, Any]) -> dict[str, bool]:
    """Set up CG + GAMG on a small 1D Laplacian with ``options`` under a fresh prefix; for each option, whether
    PETSc queried it, and under "parsed as off" whether PETSc reads ``pc_gamg_reuse_interpolation`` as false."""
    n = 50
    A = PETSc.Mat().createAIJ((n, n), nnz=3, comm=PETSc.COMM_SELF)
    for i in range(n):
        A.setValue(i, i, 2.0)
        if i > 0:
            A.setValue(i, i - 1, -1.0)
        if i < n - 1:
            A.setValue(i, i + 1, -1.0)
    A.assemble()
    prefix = unique_prefix("gamg_probe")
    opts = PETSc.Options()
    for key, value in {"ksp_type": "cg", "pc_type": "gamg", **options}.items():
        opts.setValue(f"{prefix}{key}", value)
    ksp = PETSc.KSP().create(PETSc.COMM_SELF)
    ksp.setOptionsPrefix(prefix)
    ksp.setOperators(A)
    ksp.setFromOptions()
    ksp.setUp()
    read = {key: bool(opts.used(f"{prefix}{key}")) for key in options}
    read["parsed as off"] = opts.getBool(f"{prefix}pc_gamg_reuse_interpolation", default=True) is False
    for key in {"ksp_type", "pc_type", *options}:
        opts.delValue(f"{prefix}{key}")
    ksp.destroy()
    A.destroy()
    return read


def test_gamg_reads_the_reproducible_option_as_off() -> None:
    read = _gamg_reads({**GAMG_REPRODUCIBLE, "pc_gamg_reuse_interpolaton": False})  # the second misspelt
    # PETSc queries the real option and not the misspelt one (so "queried" tells them apart), and reads it as off
    assert read == {"pc_gamg_reuse_interpolation": True, "pc_gamg_reuse_interpolaton": False, "parsed as off": True}
    assert GAMG_REPRODUCIBLE == {"pc_gamg_reuse_interpolation": False}


def test_every_gamg_option_set_in_src_merges_the_reproducible_option() -> None:
    source = Path(__file__).resolve().parents[1] / "src" / "vcell_fenics"
    sites = [
        (f"{path.relative_to(source)}:{number}", line)
        for path in source.rglob("*.py")
        for number, line in enumerate(path.read_text().splitlines(), start=1)
        if re.search(r"""["']gamg["']""", line)
    ]
    assert sites  # the scan finds the extensions' option sets
    offenders = [site for site, line in sites if "**GAMG_REPRODUCIBLE" not in line]
    assert not offenders, offenders


class _Recorder:
    """Stands in for `LinearProblem` in a module, recording every ``petsc_options`` it is given."""

    def __init__(self) -> None:
        self.options: list[dict[str, Any]] = []

    def __call__(self, *args: Any, **kwargs: Any) -> LinearProblem:
        self.options.append(dict(kwargs.get("petsc_options") or {}))
        return LinearProblem(*args, **kwargs)


def _gamg_sets(recorded: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [options for options in recorded if options.get("pc_type") == "gamg"]


def test_the_moving_partitions_extension_carries_the_option(monkeypatch: pytest.MonkeyPatch) -> None:
    recorder = _Recorder()
    monkeypatch.setattr(moving_partition, "LinearProblem", recorder)
    _run("0.2 * geom.normal", {"u": ("cyto", "1.0", "1.0")}, h=0.2, t=0.05, strides=1)
    gamg = _gamg_sets(recorder.options)
    assert gamg
    assert all(options["pc_gamg_reuse_interpolation"] is False for options in gamg), gamg


def test_the_ale_harmonic_extension_carries_the_option(monkeypatch: pytest.MonkeyPatch) -> None:
    recorder = _Recorder()
    monkeypatch.setattr(discrete, "LinearProblem", recorder)
    mesh = dmesh.create_unit_square(MPI.COMM_WORLD, 4, 4)
    _HarmonicExtension(fem.functionspace(mesh, ("Lagrange", 1, (2,))))
    gamg = _gamg_sets(recorder.options)
    assert gamg
    assert all(options["pc_gamg_reuse_interpolation"] is False for options in gamg), gamg


@pytest.mark.integration
def test_a_re_set_up_extension_is_bit_reproducible() -> None:
    # The reproducer of the diagnosis: a vector P1 Laplacian with the front and the box held, solved, the mesh moved
    # by the solution, solved again on the same LinearProblem (which sets GAMG up again); each repeat is a fresh
    # problem from the same start, so every repeat must give the same bits.
    geometry = realize_multi_compartment(_disk(), h=0.3)
    parent = geometry.parent_mesh
    V = fem.functionspace(parent, ("Lagrange", 1, (2,)))
    parent.topology.create_connectivity(1, 2)
    box = dmesh.exterior_facet_indices(parent.topology)
    membrane = np.concatenate([geometry.facet_tags.find(m.facet_tag) for m in geometry.membranes.values()])
    front = fem.locate_dofs_topological(V, 1, membrane)
    fixed = np.setdiff1d(fem.locate_dofs_topological(V, 1, box), front).astype(np.int32)
    value = fem.Function(V)
    x = V.tabulate_dof_coordinates()
    value.x.array[:] = (0.01 * x[:, :2] * (1.0 + 0.3 * x[:, :1])).ravel()
    u, q = ufl.TrialFunction(V), ufl.TestFunction(V)
    zero = fem.Constant(parent, np.zeros(2))
    out = fem.Function(V)
    start = parent.geometry.x.copy()
    reference: np.ndarray | None = None
    differing = 0
    for _ in range(300):
        parent.geometry.x[:] = start
        problem = LinearProblem(
            ufl.inner(ufl.grad(u), ufl.grad(q)) * ufl.dx,
            ufl.inner(zero, q) * ufl.dx,
            u=out,
            bcs=[fem.dirichletbc(value, front), fem.dirichletbc(fem.Function(V), fixed)],
            petsc_options_prefix=unique_prefix("gamg_repeat"),
            petsc_options={"ksp_type": "cg", "pc_type": "gamg", "ksp_rtol": 1.0e-10, **GAMG_REPRODUCIBLE},
        )
        problem.solve()
        parent.geometry.x[:, :2] += out.x.array.reshape(-1, 2)
        problem.solve()
        if reference is None:
            reference = out.x.array.copy()
        elif not np.array_equal(out.x.array, reference):
            differing += 1
        del problem
    parent.geometry.x[:] = start
    assert differing == 0
