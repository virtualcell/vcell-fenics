"""The DiscreteProblem intermediate representation and its lowering.

Per ADR 004 (docs/decisions/004-discreteproblem-ir.md), a `DiscreteProblem` is
the FEniCSx-backend-internal representation of one coupled solve. It records the
spatial weak-form residual as a small enum of **tagged terms** — each carrying a
UFL integrand — plus a **time scheme** (`BackwardEuler`, or `QuasiStatic` for the cell force
balance T9, ADR 018 decision 5). Lowering applies
the scheme to the term list to compose the bilinear / linear forms and build a
DOLFINx `LinearProblem`.

The point of the IR is that the FEniCSx target assumptions (backward Euler,
natural-Neumann, the mass term, which spatial terms are present) are explicit and
inspectable — a test can assert "this problem has a DILUTION term" without solving,
and operator invariants (`K·1 ≈ 0`, `A·1 = M·1`) can be checked on the assembled
matrices independently of any solution.

This module owns no formalism types: the assembler (a separate module) builds the
UFL integrands from a MathDescription and hands them here as `Term`s. `BackwardEuler` lowers
time-dependent problems; `QuasiStatic` lowers a problem with no time derivative, solved afresh on the current
geometry at every step (the T9 force balance; its term builders are `backend/force_balance.py`).
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np
import ufl
from dolfinx import fem, la
from dolfinx.fem.petsc import LinearProblem
from dolfinx.mesh import Mesh, entities_to_geometry, exterior_facet_indices
from mpi4py import MPI
from petsc4py import PETSc
from scipy.spatial import cKDTree
from ufl.algorithms.check_arities import ArityMismatch, check_form_arity

from vcell_fenics.backend import front_step
from vcell_fenics.backend._typing import UflExpr
from vcell_fenics.backend.diagnostics import NonlinearTermError, nonlinear_backward_euler_message
from vcell_fenics.backend.linear_solvers import GAMG_REPRODUCIBLE, direct_lu, unique_prefix
from vcell_fenics.backend.solver_checks import check_ksp, solve_checked

# The messages of UFL's `lhs`/`rhs` split (`ufl.algorithms.formtransformations`) when an argument sits where a
# linear form cannot hold it: inside a nonlinear operator or a denominator, or in a sum whose terms carry
# different arguments (a product of two unknowns beside a linear term).
_UFL_NONLINEAR_SPLIT = (
    "Found Argument in",
    "sums with different Arguments",
    "non-zero components providing fewer arguments",
)


class TermKind(Enum):
    """The kinds of term a template can contribute. A closed set, extended deliberately as new templates land
    (ADR 004): T1/T2 first, then the cell force balance T9 (ADR 018 decision 6, ADR 019 decisions 2–4)."""

    TIME_DERIVATIVE = "time_derivative"
    DIFFUSION = "diffusion"
    ADVECTION = "advection"
    DILUTION = "dilution"
    SOURCE = "source"
    # Boundary contributions (integrated over a labelled boundary measure, not dx).
    NEUMANN = "neumann"
    ROBIN = "robin"
    # The cell force balance T9 (ADR 018 decision 6; ADR 019): each carries its own measure (a member's
    # cells, or a surface's facets). Their operator invariants differ, which is why each has its own tag.
    VISCOUS_STRESS = "viscous_stress"  # 2η dev ε(v):ε(φ) + η_b ∇·v ∇·φ, dev the 3D deviator
    VISCOUS_LAPLACIAN = "viscous_laplacian"  # η ∇v:∇φ + η_b ∇·v ∇·φ (ADR 019 decision 3)
    DRAG = "drag"  # ζ v·φ
    CELL_PRESSURE = "cell_pressure"  # −P ∇·φ, a load
    ACTIVE_STRESS = "active_stress"  # +σ_a ∇·φ, a load (ADR 019 decision 2)
    SURFACE_TENSION = "surface_tension"  # γ ∇_Γ·φ, a load
    TENSION_SEMI_IMPLICIT = "tension_semi_implicit"  # Δt γ ∇_Γv:∇_Γφ (ADR 018 decision 5)
    SURFACE_TRACTION = "surface_traction"  # −t·φ, a load (ADR 019 decision 4)


@dataclass(frozen=True)
class Term:
    """One tagged term of the spatial residual.

    `integrand` is a UFL expression — the term's contribution *before* the time
    scheme applies (so a diffusion term carries `D ∇u·∇w`, not `dt·D ∇u·∇w`). The
    `TIME_DERIVATIVE` marker carries no integrand; the scheme materialises the
    mass term from the problem's trial/test functions during lowering.
    """

    kind: TermKind
    integrand: UflExpr | None = None
    # The measure the integrand is integrated over; None means the problem's `dx`. The T9 terms set it: a
    # member's `dx(tag)`, a free membrane's `ds(tag)`, or a surface between members' `dS(tag)`.
    measure: ufl.Measure | None = None


@dataclass(frozen=True)
class BoundaryTerm:
    """A weak-form contribution integrated over a labelled boundary `measure` (a
    restricted `ds`) — for non-zero Neumann and Robin BCs.

    `integrand` is the *signed* residual contribution: the assembler bakes in the
    sign and coefficients, so lowering just adds `dt · integrand · measure` to the
    residual form. The implicit-in-`u` part of a Robin term lands in the bilinear
    form via the same `ufl.lhs`/`rhs` split the `SOURCE` term relies on. Dirichlet
    BCs are *strong* (they live in `DiscreteProblem.bcs`), not here; the implicit
    zero-Neumann default is simply the absence of any boundary term.
    """

    kind: TermKind
    integrand: UflExpr
    measure: ufl.Measure


@dataclass(frozen=True)
class BackwardEuler:
    """First-order implicit (backward-Euler) time scheme.

    Builds the per-step residual (multiplied through by `dt`, so the mass term
    keeps coefficient 1 — the convention the bespoke prototypes use, avoiding
    division by `dt`):

        F = (uⁿ⁺¹ − uⁿ)·w  +  dt·[ diffusion + dilution + advection ]  −  dt·source·w

    and splits it with `ufl.lhs` / `ufl.rhs`: terms in the trial function form the
    bilinear `a`, the rest form the linear `L`. Letting UFL do the split is what
    lets a `source` linear in the unknown(s) — including cross-variable coupling
    on a mixed space — land in `a` automatically, while a constant forcing lands
    in `L`, with no per-term bookkeeping here.
    """

    name: str = "backward_euler"

    def compose(self, problem: DiscreteProblem) -> tuple[ufl.Form, ufl.Form]:
        if TermKind.TIME_DERIVATIVE not in problem.term_kinds():
            raise NotImplementedError("steady-state lowering is not in the v1 backend yet")

        trial, test, dt = problem.trial, problem.test, problem.dt
        # On a **moving mesh that carries a dilution term** (bulk *or* membrane) the mass term is the
        # *conservative ALE* time term: the previous field is rescaled per cell by `|Kⁿ|/|Kⁿ⁺¹|`
        # (`motion.volume_ratio()` — cell volumes for a bulk, facet lengths/areas for a membrane) so its
        # mass on the moved mesh equals its integral on the pre-move mesh exactly. Dilution then lives
        # entirely in the changing measure — the explicit `ρ ∇·v` DILUTION term is dropped below — and mass
        # is conserved to solver precision, eliminating the O(dt) geometric-conservation-law drift the
        # same-mesh (uⁿ⁺¹−uⁿ)·w + ρ∇·v split incurs. The trigger is the DILUTION term itself (the "this
        # field dilutes" signal): a moving problem *without* one is left advective (mass follows the
        # measure — the classic bug; see test_omitting_dilution_doubles_mass), and a rigid motion gives
        # `volume_ratio ≡ 1`, so either way this reduces to the plain form.
        motion = problem._motion
        conservative = motion is not None and TermKind.DILUTION in problem.term_kinds()
        if conservative:
            assert motion is not None  # implied by `conservative`; narrows for the type checker
            previous = motion.volume_ratio() * problem.previous
        else:
            previous = problem.previous
        # mass: (uⁿ⁺¹ − r·uⁿ)·w. `inner` so a mixed/vector space (coupled species)
        # sums its components; for a scalar space it is just the product.
        form = ufl.inner(trial - previous, test) * problem.dx
        for term in problem.terms:
            if term.kind is TermKind.TIME_DERIVATIVE or term.integrand is None:
                continue
            if conservative and term.kind is TermKind.DILUTION:
                continue  # subsumed into the conservative time term's changing measure
            measure = problem.dx if term.measure is None else term.measure
            if term.kind is TermKind.SOURCE:
                form = form - dt * term.integrand * measure  # +s on the PDE's RHS ⇒ −s in the residual
            else:
                form = form + dt * term.integrand * measure  # diffusion, dilution, advection
        # Boundary contributions integrate over their own (restricted) measure; the
        # assembler has baked the residual sign into each integrand.
        for boundary in problem.boundary_terms:
            form = form + dt * boundary.integrand * boundary.measure
        return ufl.lhs(form), ufl.rhs(form)


@dataclass(frozen=True)
class QuasiStatic:
    """No time derivative: each step solves the residual on the current geometry,

        F = Σ_terms ∫ integrand · measure = 0,

    split with `ufl.lhs` / `ufl.rhs` as `BackwardEuler` does. The cell force balance T9 uses it (ADR 018 decision
    5): the velocity is solved afresh at every step, so it carries no state and no mass term. Time enters only
    through what the terms read (the semi-implicit tension's `Δt`, the lagged per-cell scalars). Each integrand
    is the signed residual contribution; a load (a pressure, a tension) is a term with no trial function and
    lands in the right-hand side."""

    name: str = "quasi_static"

    def compose(self, problem: DiscreteProblem) -> tuple[ufl.Form, ufl.Form]:
        if TermKind.TIME_DERIVATIVE in problem.term_kinds():
            raise TypeError("a quasi-static problem has no time derivative; use BackwardEuler")
        foreign = problem.term_kinds() - _QUASI_STATIC_KINDS
        if foreign:
            raise TypeError(
                f"the quasi-static scheme lowers the force-balance terms only, not {sorted(k.value for k in foreign)}"
            )
        form: ufl.Form | None = None
        for term in problem.terms:
            if term.integrand is None:
                raise TypeError(f"a quasi-static {term.kind.value} term needs an integrand")
            contribution = term.integrand * (problem.dx if term.measure is None else term.measure)
            form = contribution if form is None else form + contribution
        for boundary in problem.boundary_terms:
            contribution = boundary.integrand * boundary.measure
            form = contribution if form is None else form + contribution
        if form is None:
            raise TypeError("a quasi-static problem needs at least one term")
        lhs, rhs = ufl.lhs(form), ufl.rhs(form)
        if lhs.empty() or len(lhs.arguments()) < 2:
            raise TypeError("a quasi-static problem needs a term in the unknown (a viscous term)")
        if rhs.empty() or not rhs.arguments():
            # no load (driven by its boundary values alone): a zero right-hand side, so the problem still has one
            zero = fem.Constant(problem.V.mesh, np.zeros(problem.test.ufl_shape, dtype=PETSc.ScalarType))
            rhs = ufl.inner(zero, problem.test) * problem.dx
        return lhs, rhs


TimeScheme = BackwardEuler | QuasiStatic

# The kinds `QuasiStatic` lowers, each with the sign its builder baked in (the cell force balance, T9).
_QUASI_STATIC_KINDS: frozenset[TermKind] = frozenset(
    {
        TermKind.VISCOUS_STRESS,
        TermKind.VISCOUS_LAPLACIAN,
        TermKind.DRAG,
        TermKind.CELL_PRESSURE,
        TermKind.ACTIVE_STRESS,
        TermKind.SURFACE_TENSION,
        TermKind.TENSION_SEMI_IMPLICIT,
        TermKind.SURFACE_TRACTION,
    }
)


# A motion is "degenerate" once the spread of cell sizes (max/min cell volume)
# grows this many times beyond the initial mesh's. Scale-invariant: uniform
# dilation or contraction preserves the ratio and never trips it; only
# non-uniform distortion (cells collapsing / tangling) does. A future
# SolverConfiguration `ale.remesh_when_quality_below` (§3.4) would supply this.
_MAX_CELL_RATIO_GROWTH = 100.0


class MeshQualityError(RuntimeError):
    """Prescribed motion degraded the mesh beyond a usable state — a cell
    collapsed, inverted, or the mesh distorted badly. The backend moves nodes
    but never remeshes, so rather than silently solving on a broken mesh it
    fails here. Remeshing / field transfer is future work (§3.3)."""


def signed_cell_volumes(mesh: Mesh) -> np.ndarray:
    """Each affine simplex cell's signed volume (area in 2D) from its corner coordinates. A cell turned inside
    out changes sign, which an assembled ``1·dx`` cannot show: UFL integrates with ``|det J|``, so an inverted
    cell still reports a positive volume. Only for a mesh of full dimension (a bulk, not a membrane)."""

    tdim = mesh.topology.dim
    if tdim != mesh.geometry.dim:
        raise ValueError("signed cell volumes need a mesh of full dimension")
    corners = np.asarray(mesh.geometry.x, dtype=np.float64)[np.asarray(mesh.geometry.dofmap)][:, : tdim + 1, :tdim]
    volumes: np.ndarray = np.linalg.det(corners[:, 1:] - corners[:, :1]) / math.factorial(tdim)
    return volumes


def finite_extremes(values: np.ndarray, comm: MPI.Comm) -> tuple[float, float]:
    """The smallest and largest of `values` over every rank, so all ranks raise alike (or none does) and no
    collective call is left waiting. A non-finite value counts as the smallest (an invalid cell); a rank with no
    values contributes nothing."""

    local_min = float(values.min()) if values.size else math.inf
    local_max = float(values.max()) if values.size else -math.inf
    if values.size and not np.all(np.isfinite(values)):
        local_min = -math.inf
    return comm.allreduce(local_min, op=MPI.MIN), comm.allreduce(local_max, op=MPI.MAX)


class CellOrientation:
    """A moving bulk mesh's validity, against the mesh as it was built: every cell keeps the orientation it had
    (a mesh generator need not orient all cells alike) and a non-zero volume. `check` raises `MeshQualityError`
    otherwise, and returns the cell-size (max/min volume) ratio's growth since the mesh was built -- what a
    remesh trigger reads (1.0 undistorted)."""

    def __init__(self, mesh: Mesh) -> None:
        self._mesh = mesh
        volumes = signed_cell_volumes(mesh)
        self._sign = np.where(volumes < 0.0, -1.0, 1.0)
        low, high = self._extremes(np.abs(volumes))
        self._reference_ratio = high / low if low > 0.0 else 1.0

    def _extremes(self, volumes: np.ndarray) -> tuple[float, float]:
        return finite_extremes(volumes, self._mesh.comm)

    def check(self, what: str) -> float:
        volumes = signed_cell_volumes(self._mesh) * self._sign
        volumes = np.where(np.isfinite(volumes), volumes, -math.inf)
        v_min, v_max = self._extremes(volumes)
        if not v_min > 0.0 or not math.isfinite(v_max):
            bad = self._mesh.comm.allreduce(int(np.count_nonzero(~(volumes > 0.0))))
            raise MeshQualityError(
                f"{what}: {bad} cell(s) inverted or collapsed (smallest oriented volume {v_min:.3g}); "
                f"the motion has tangled the mesh."
            )
        return (v_max / v_min) / self._reference_ratio


class MeshTangled(MeshQualityError):
    """A move would have inverted or collapsed a cell; it was undone, so the mesh is still the valid one from
    before the move. A driver that can remesh does so and retries the step; one that cannot stops."""


class _HarmonicExtension:
    """Extends a boundary displacement into a bulk mesh's interior by a vector
    Laplace solve — the standard ALE mesh-motion fill (Approach A).

    Given a displacement field whose *boundary* values are the prescribed dt·v, it
    solves ∇²d = 0 with those values fixed on ∂Ω (Dirichlet) and overwrites the
    field with the harmonic result. So interior nodes follow the moving boundary
    *smoothly* rather than being dragged by the raw velocity formula — which for a
    codim-0 mesh is both the physically right ALE choice (interior motion is a mesh
    bookkeeping device, not a material velocity) and avoids interior singularities
    of the boundary velocity expression (e.g. `x / r(x)` at the centre).

    Bound to the mesh; the bilinear form re-assembles each solve, so a moving mesh
    is handled automatically.

    Solved by CG with algebraic multigrid, as the moving partition's extension is (`moving_partition.py`,
    `MovingPartition.__init__`: `ksp_type: cg`, `pc_type: gamg`, `ksp_rtol: 1e-10`, `GAMG_REPRODUCIBLE`), in place
    of a direct LU, whose cost grows fast with the mesh, in 3D above all: the explicit midpoint rule extends twice per
    step (ADR 027 decision 1, its implementation amendment decided by Jim 2026-12-11). A solve that does not converge
    is redone by LU, with an `ExtensionFallbackWarning`.
    """

    def __init__(self, space: fem.FunctionSpace) -> None:
        mesh = space.mesh
        tdim = mesh.topology.dim
        mesh.topology.create_connectivity(tdim - 1, tdim)
        facets = exterior_facet_indices(mesh.topology)
        boundary_dofs = fem.locate_dofs_topological(space, tdim - 1, facets)
        self._boundary = fem.Function(space)  # the prescribed boundary displacement (BC source)
        self._solution = fem.Function(space)  # the harmonic result
        bc = fem.dirichletbc(self._boundary, boundary_dofs)
        # the boundary's entries (unrolled): an iterative solve meets its Dirichlet rows only to its tolerance, so they
        # are set to the prescribed values after it, and the front moves exactly as prescribed
        bs = space.dofmap.index_map_bs
        self._boundary_entries = (bs * np.asarray(boundary_dofs)[:, None] + np.arange(bs)).ravel()
        u, w = ufl.TrialFunction(space), ufl.TestFunction(space)
        a = ufl.inner(ufl.grad(u), ufl.grad(w)) * ufl.dx
        zero = fem.Constant(mesh, np.zeros(mesh.geometry.dim, dtype=PETSc.ScalarType))
        L = ufl.inner(zero, w) * ufl.dx
        self._problem = LinearProblem(
            a,
            L,
            u=self._solution,
            bcs=[bc],
            petsc_options_prefix=unique_prefix("ale"),
            petsc_options={"ksp_type": "cg", "pc_type": "gamg", "ksp_rtol": 1.0e-10, **GAMG_REPRODUCIBLE},
        )
        self._a, self._L, self._bc = a, L, bc
        self._direct: LinearProblem | None = None  # the LU fallback, built on first need

    def fill(self, displacement: fem.Function) -> None:
        """Replace `displacement`'s interior with the harmonic extension of its
        boundary values (the boundary values themselves are preserved). Interior
        values of the input are ignored — only the boundary DOFs feed the BC."""

        self._boundary.x.array[:] = displacement.x.array
        self._solution.x.array[:] = 0.0
        self._problem.solve()
        reason = self._problem.solver.getConvergedReason()
        if reason <= 0:  # type: ignore[operator]  # petsc4py stubs ConvergedReason without comparison
            warnings.warn(
                f"the mesh motion's harmonic extension did not converge by CG + GAMG (KSP reason {reason}); "
                f"solved by LU instead",
                ExtensionFallbackWarning,
                stacklevel=2,
            )
            if self._direct is None:
                self._direct = LinearProblem(
                    self._a,
                    self._L,
                    u=self._solution,
                    bcs=[self._bc],
                    petsc_options_prefix=unique_prefix("ale_lu"),
                    petsc_options=direct_lu(self._solution.function_space.mesh.comm),
                )
            solve_checked(self._direct, "the mesh motion's harmonic extension (LU)")
        else:
            check_ksp(self._problem.solver, self._problem.x, "the mesh motion's harmonic extension")
        self._solution.x.array[self._boundary_entries] = self._boundary.x.array[self._boundary_entries]
        displacement.x.array[:] = self._solution.x.array


class ExtensionFallbackWarning(UserWarning):
    """The mesh motion's harmonic extension fell back from CG + GAMG to a direct LU solve (`_HarmonicExtension`)."""


def _boundary_loop(space: fem.FunctionSpace) -> np.ndarray | None:
    """The dofs of a 2D bulk mesh's boundary, ordered along it, for a vector P1 `space` (one dof block per
    vertex). None unless the boundary is a single closed loop (it is, for a volume driven by its membrane,
    ADR 013 decision 4). Topological, so computed once per mesh."""

    mesh = space.mesh
    if mesh.topology.dim != 2 or mesh.geometry.dim != 2 or mesh.comm.size != 1:
        return None
    mesh.topology.create_connectivity(1, 2)
    facets = exterior_facet_indices(mesh.topology)
    ends = mesh.geometry.x[entities_to_geometry(mesh, 1, facets)][:, :, :2]
    tree = cKDTree(space.tabulate_dof_coordinates()[:, :2])
    pairs = tree.query(ends.reshape(-1, 2))[1].reshape(-1, 2)
    neighbors: dict[int, list[int]] = {}
    for a, b in pairs:
        neighbors.setdefault(int(a), []).append(int(b))
        neighbors.setdefault(int(b), []).append(int(a))
    if any(len(nb) != 2 for nb in neighbors.values()):
        return None
    start = int(pairs[0, 0])
    order, prev, cur = [start], -1, start
    for _ in range(len(neighbors) - 1):
        nxt = neighbors[cur][0] if neighbors[cur][0] != prev else neighbors[cur][1]
        order.append(nxt)
        prev, cur = cur, nxt
    if len(set(order)) != len(neighbors) or start not in neighbors[cur]:
        return None  # more than one loop
    return np.asarray(order, dtype=np.intp)


def _arc_fractions(points: np.ndarray) -> np.ndarray:
    """Each node's arc-length position along the closed polyline `points` (N, 2), as a fraction of its length
    (the first node at 0)."""

    closed = np.vstack([points, points[:1]])
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(closed, axis=0), axis=1))])
    return np.asarray(arc[:-1] / arc[-1])


def _slid_to_fractions(points: np.ndarray, fractions: np.ndarray) -> np.ndarray:
    """The nodes of the closed curve through `points` (N, 2), slid along it so that each sits at its given
    fraction of the arc length, keeping their order and, on average, their place (the arc-length offset is the
    mean of the current ones, so the nodes do not drift around the loop). Where the nodes already sit at their
    fractions (a rigid motion, a uniform dilation) nothing moves.

    The nodes slide along the periodic cubic spline through them, parametrized by the polyline's arc length,
    not along the polyline: a node sliding along a straight segment cuts the corner it leaves, and repeated
    every step that shrank a curved domain steadily (1.7 % of its area by t = 2.5 on RacRho at h = 0.08)."""

    from scipy.interpolate import CubicSpline

    closed = np.vstack([points, points[:1]])
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(closed, axis=0), axis=1))])
    length = arc[-1]
    target = fractions * length
    target = (target + np.mean(arc[:-1] - target)) % length
    curve = CubicSpline(arc, closed, bc_type="periodic", axis=0)
    return np.asarray(curve(target))


def _front_edges(mesh: Mesh) -> tuple[np.ndarray, int]:
    """A moving mesh's front as edges on its geometry nodes, and its rank's own node count: a bulk's boundary
    facets' edges, or a membrane's cells' edges. Under MPI a rank holds only its own boundary facets; the step
    ratio sends each node's spacing to its owner (`front_step.step_ratio` with the geometry's index map)."""

    tdim = mesh.topology.dim
    if tdim == mesh.geometry.dim:
        mesh.topology.create_connectivity(tdim - 1, tdim)
        front = entities_to_geometry(mesh, tdim - 1, exterior_facet_indices(mesh.topology))
    else:
        cells = mesh.topology.index_map(tdim)
        front = entities_to_geometry(mesh, tdim, np.arange(cells.size_local + cells.num_ghosts, dtype=np.int32))
    return front_step.edges_of(front), int(mesh.geometry.index_map().size_local)


class _MeshMotion:
    """Advances mesh nodes by dt·velocity each step (prescribed motion, §1.10).

    The displacement is interpolated into a P1 vector field; its dof order does
    not match the mesh's geometry-node order (especially on a submesh), so a
    one-time topological permutation maps interpolated values onto geometry rows.
    The permutation is invariant under motion (it is purely topological), so it
    is computed once from the initial coordinates and reused.

    On a codim-0 (bulk) mesh the prescribed velocity only defines the *boundary*
    motion; the interior is filled by harmonic extension (`_HarmonicExtension`) so
    interior quality is preserved. On a codim-1 mesh (a membrane) every node is on
    the boundary, so the interpolated dt·v moves them all directly — the original
    behaviour, unchanged.

    After each move the mesh quality is checked (`MeshQualityError` on failure):
    a node-displacement scheme with no remeshing can only follow motions that
    keep the elements valid, so a tangling motion must fail loudly.
    """

    def __init__(
        self,
        mesh: Mesh,
        velocity: UflExpr,
        dt: fem.Constant,
        *,
        before_advance: Callable[[], None] | None = None,
        tangential_redistribution: bool = False,
    ) -> None:
        self._mesh = mesh
        self._dt = dt
        # Refreshes what the velocity reads from the current configuration (a membrane's normal, ADR 013)
        # before it is interpolated; called at the start of every `advance`.
        self._before_advance = before_advance
        self._gdim = mesh.geometry.dim
        space = fem.functionspace(mesh, ("Lagrange", 1, (self._gdim,)))
        self._displacement = fem.Function(space)
        # the velocity alone (the step scales it): the midpoint rule reads it twice per step (ADR 027 decision 1)
        self._velocity_values = fem.Function(space)
        self._velocity_expression = fem.Expression(velocity, space.element.interpolation_points)
        self._geom_from_dof = cKDTree(space.tabulate_dof_coordinates()).query(mesh.geometry.x)[1]
        # A bulk mesh (codim 0) has interior nodes to fill harmonically; a membrane
        # (codim 1) is all boundary, so dt·v moves every node directly.
        self._extension = _HarmonicExtension(space) if mesh.topology.dim == self._gdim else None
        # Tangential node motion along the boundary (2D bulk): each step the boundary nodes are slid along the
        # moved boundary back to the fractions of its length they had when this mesh was built. Only where the
        # boundary's tangential motion is free -- a volume driven by its membrane, whose material is at rest
        # and transported relative to the mesh (ADR 013) -- so the caller opts in. Without it, a front moving
        # only normally gathers the nodes of a retracting stretch together until the mesh degrades. A rigid
        # motion or a uniform dilation keeps the fractions, so it moves the nodes exactly as before.
        self._space = space
        self._loop = _boundary_loop(space) if tangential_redistribution and self._extension is not None else None
        self._fractions = (
            _arc_fractions(space.tabulate_dof_coordinates()[self._loop, : self._gdim])
            if self._loop is not None
            else None
        )
        dg0 = fem.functionspace(mesh, ("DG", 0))
        # Per-cell volume form (DG0 test function integrates to each cell's
        # volume); re-assembling after a move reports the deformed cell sizes.
        self._cell_volume_form = fem.form(ufl.TestFunction(dg0) * ufl.dx)
        # Per-cell |Kⁿ|/|Kⁿ⁺¹| (old/new cell volume), refreshed each `advance`. The conservative BE mass
        # term multiplies the carried previous field by this, so its mass integrated on the moved mesh
        # equals its integral on the pre-move mesh exactly — dilution then lives in the changing measure
        # (no explicit ρ∇·v term) and mass is conserved to solver precision, without the O(dt) GCL drift
        # the same-mesh time-term + `ρ∇·v` split incurs. 1.0 before the first move and for a rigid motion.
        self._volume_ratio = fem.Function(dg0)
        self._volume_ratio.x.array[:] = 1.0
        # Per-cell *GCL-consistent* dilution rate `ln(|Kⁿ⁺¹|/|Kⁿ|)/dt` (DG0), refreshed each `advance`.
        # The strided ALE-MOL (`TS`) path applies dilution *continuously* over a stride while the mesh
        # jumps *discretely* at its start; using this effective rate (not the instantaneous `∇·v`) makes
        # the continuous decay `exp(−d_eff·dt) = |Kⁿ|/|Kⁿ⁺¹|` exactly cancel the discrete swept-volume
        # jump, so mass is conserved (no O(dt) GCL drift). `→ ∇·v` as dt→0, so it is consistent. 0 before
        # the first move. (The backward-Euler path drops the dilution term entirely — see BackwardEuler.)
        self._effective_dilution = fem.Function(dg0)
        self._reference_ratio = self._cell_volume_ratio()
        # The assembled volumes above are |det J|, blind to an inverted cell; a bulk's orientation is checked too.
        self._orientation = CellOrientation(mesh) if mesh.topology.dim == self._gdim else None
        # The front's edges on geometry nodes, for the step ratio each move records (`front_step`): a bulk's
        # boundary facets, or every cell of a membrane.
        self._front_edges, self._front_owned = _front_edges(mesh)

    def advance(self, t: float | None = None, *, front_time: Callable[[float], None] | None = None) -> None:
        """Move the mesh by one step; ``t`` is the time the move ends, for the step ratio's record.

        Without ``front_time``: forward Euler, `dt·v` with `v` read as the velocity's coefficients stand (the
        older two-compartment and unknown-motion paths, unchanged by ADR 027).

        With ``front_time`` (ADR 027 decision 1, the single-domain route): the explicit midpoint rule. ``front_time(s)``
        sets the `sim.t` the velocity reads (and nothing else); the step's start is `t − dt`. `F₁` is read on `xⁿ`
        at `tⁿ` and the mesh moved by `D₁ = (dt/2)F₁`; `F₂` is read on `x^{n+½}` at `t^{n+½}` and the mesh moved by
        `D₂ = (dt/2)(2F₂ − F₁)`; each half is slid (2D) and harmonically extended on the mesh it starts from. The
        volume ratio, the effective dilution rate and the mesh velocity (`velocity()`) are taken over the whole
        step, `D₁ + D₂` (ADR 027 decision 2). A half-move that would invert a cell undoes both (the mesh restored to
        `xⁿ`) and raises `MeshTangled`, for the driver to remesh and redo the whole step (decision 4)."""
        gdim = self._gdim
        dt = float(self._dt.value)
        start = self._mesh.geometry.x[:, :gdim].copy()
        volumes_before = self._cell_volumes()
        if front_time is None:
            total = self._half_move(dt * self._evaluate(), start)
        else:
            t_end = 0.0 if t is None else float(t)
            front_time(t_end - dt)
            first = self._evaluate()
            total = self._half_move(0.5 * dt * first, start, span="half-move")
            front_time(t_end - 0.5 * dt)
            total = total + self._half_move(0.5 * dt * (2.0 * self._evaluate() - first), start)
        self._displacement.x.array[:] = total
        increment = total.reshape((-1, gdim))[self._geom_from_dof]
        ratio, node = front_step.step_ratio(
            start, increment, self._front_edges, self._front_owned, index_map=self._mesh.geometry.index_map()
        )
        front_step.record(self._mesh.comm, t, ratio, start[node].copy() if node >= 0 else None, span="step")
        volumes_after = self._cell_volumes()
        v_min, v_max = self._volume_extremes(volumes_after)
        if not (math.isfinite(v_min) and math.isfinite(v_max)) or v_min <= 0.0:
            raise MeshQualityError(
                f"prescribed motion produced a non-positive or non-finite cell volume (min={v_min:.3g}); "
                f"an element has collapsed or inverted."
            )
        # |Kⁿ|/|Kⁿ⁺¹| per cell: the P1 local mass matrix scales linearly with cell volume, so this ratio
        # rescales the carried previous field's mass on the moved mesh back to its pre-move value exactly.
        self._volume_ratio.x.array[:] = volumes_before / volumes_after
        # GCL-consistent continuous dilution rate for the strided TS path (see __init__): the log of the
        # *actual* per-cell swept-volume ratio over the stride, so exp(−d_eff·dt) undoes the mesh jump.
        self._effective_dilution.x.array[:] = np.log(volumes_after / volumes_before) / dt
        ratio = v_max / v_min
        if ratio > _MAX_CELL_RATIO_GROWTH * self._reference_ratio:
            raise MeshQualityError(
                f"prescribed motion degraded the mesh: cell-volume max/min ratio {ratio:.3g} exceeds "
                f"{_MAX_CELL_RATIO_GROWTH:g}x the initial {self._reference_ratio:.3g}. The backend moves nodes "
                f"but does not remesh; reduce the step, the motion magnitude, or use a better-behaved velocity."
            )

    def _evaluate(self) -> np.ndarray:
        """The velocity on the mesh as it is now, at the `sim.t` its coefficients hold (dof order, a copy): what it
        reads from the configuration (a membrane's normal) refreshed first."""
        if self._before_advance is not None:
            self._before_advance()
        self._velocity_values.interpolate(self._velocity_expression)
        return np.array(self._velocity_values.x.array, dtype=np.float64)

    def _half_move(self, displacement: np.ndarray, start: np.ndarray, *, span: front_step.Span = "step") -> np.ndarray:
        """Move the mesh by ``displacement`` (dof order) on its boundary: slid along the moved boundary (2D, opted
        in), harmonically extended into a bulk's interior. Returns the displacement made (dof order). A move that
        inverts a cell restores the mesh to ``start`` (the step's start, so a second half undoes both) and raises
        `MeshTangled`. ``span`` is what the displacement from ``start`` covers when it fails (the stop's message,
        ADR 030 decision 5): the first half of a midpoint step, or the whole step (forward Euler, or both halves)."""
        gdim = self._gdim
        self._displacement.x.array[:] = displacement
        if self._loop is not None and self._fractions is not None:
            nodal = self._displacement.x.array.reshape((-1, gdim))
            here = self._space.tabulate_dof_coordinates()[self._loop, :gdim]
            moved = here + nodal[self._loop]
            nodal[self._loop] = _slid_to_fractions(moved, self._fractions) - here
        if self._extension is not None:
            self._extension.fill(self._displacement)
        made = np.array(self._displacement.x.array, dtype=np.float64)
        self._mesh.geometry.x[:, :gdim] += made.reshape((-1, gdim))[self._geom_from_dof]
        if self._orientation is not None:
            try:
                self._orientation.check("prescribed motion")
            except MeshQualityError as error:
                # the failing move's ratio and neighbour strain, for the stop's message (ADR 030 decision 5)
                moved = (self._mesh.geometry.x[:, :gdim] - start)[: len(start)]
                ratio, _ = front_step.step_ratio(
                    start, moved, self._front_edges, self._front_owned, index_map=self._mesh.geometry.index_map()
                )
                edge_strain = front_step.strain(start, moved, self._front_edges, self._front_owned)
                front_step.record_failed(self._mesh.comm, None, ratio, edge_strain, span)
                self._mesh.geometry.x[:, :gdim] = start  # undone: the mesh stays valid for a remesh
                raise MeshTangled(str(error)) from error
        return made

    def velocity(self) -> UflExpr:
        """The mesh (frame) velocity of the step just taken — the moved node displacement over dt: the
        prescribed motion on the boundary, its harmonic extension inside a bulk. Zero before the first
        move. An Eulerian (lab-frame) species is transported relative to it (the ``advection`` slot)."""

        return self._displacement / self._dt

    def current_growth(self) -> float:
        """The cell-size (max/min volume) ratio relative to the fresh reference
        mesh: 1.0 when undistorted, rising as motion deforms the mesh. The ALE
        driver polls this to decide when to remesh, below the hard limit `advance`
        enforces."""
        return self._cell_volume_ratio() / self._reference_ratio

    def volume_ratio(self) -> fem.Function:
        """Per-cell `|Kⁿ|/|Kⁿ⁺¹|` (old/new cell volume), refreshed each `advance`. The conservative
        backward-Euler mass term (`BackwardEuler.compose`) multiplies the carried previous field by this
        so its mass on the moved mesh equals its pre-move mass exactly, making dilution implicit in the
        changing measure. 1.0 before the first move and for a rigid (`∇·v = 0`) motion."""
        return self._volume_ratio

    def effective_dilution_rate(self) -> fem.Function:
        """Per-cell `ln(|Kⁿ⁺¹|/|Kⁿ|)/dt` (DG0), refreshed each `advance` — the GCL-consistent dilution
        rate the **strided ALE-MOL (`TS`) path** uses so its continuous over-a-stride decay exactly
        cancels the discrete mesh jump (conservation to solver precision). `→ ∇·v` as dt→0. The DILUTION
        term (built in `assemble`) reads this; the backward-Euler path drops that term and conserves via
        `volume_ratio` instead. 0 before the first move (dilution is only assembled after a move)."""
        return self._effective_dilution

    def _cell_volumes(self) -> Any:
        """Per-cell volumes (DG0) on the current configuration — |K| for each cell, ghosts included. A cell is
        integrated on the rank that owns it, so the assembled entries of a ghost cell are 0 until the owners'
        values are sent forward: without that, under MPI every rank with ghosts saw a "volume" of 0, and the
        ratios below divided by it."""
        volumes = fem.assemble_vector(self._cell_volume_form)
        volumes.scatter_reverse(la.InsertMode.add)
        volumes.scatter_forward()
        return volumes.array

    def _volume_extremes(self, volumes: np.ndarray) -> tuple[float, float]:
        """The smallest and largest owned cell volume over every rank, so all ranks raise alike (a NaN counts as
        the smallest)."""
        return finite_extremes(
            volumes[: self._mesh.topology.index_map(self._mesh.topology.dim).size_local], self._mesh.comm
        )

    def _cell_volume_ratio(self) -> float:
        v_min, v_max = self._volume_extremes(self._cell_volumes())
        if not (math.isfinite(v_min) and math.isfinite(v_max)) or v_min <= 0.0:
            raise MeshQualityError(
                f"prescribed motion produced a non-positive or non-finite cell volume (min={v_min:.3g}); "
                f"an element has collapsed or inverted."
            )
        return v_max / v_min


@dataclass(eq=False)
class DiscreteProblem:
    """A single coupled solve: a function space, the tagged residual terms, a
    time scheme, and the DOLFINx solver state. Lowering happens at construction.

    `unknown` is the solution Function (also the LinearProblem's output);
    `previous` holds the prior time step. `trial` / `test` / `dx` are shared with
    the terms' integrands, so the scheme reuses the same objects.
    """

    variable_name: str
    V: fem.FunctionSpace
    trial: UflExpr
    test: UflExpr
    dx: ufl.Measure
    unknown: fem.Function
    previous: fem.Function
    dt: fem.Constant
    terms: tuple[Term, ...]
    scheme: TimeScheme
    bcs: list[fem.DirichletBC]
    # Non-zero Neumann / Robin contributions (Dirichlet BCs are strong, in `bcs`).
    boundary_terms: tuple[BoundaryTerm, ...] = ()
    # Prescribed substrate velocity (a UFL vector field). When set, each step
    # advances the mesh by dt·velocity before solving — the moving-subdomain
    # protocol of §1.10. None means a static subdomain.
    motion_velocity: UflExpr | None = None
    # The mesh-motion object. The assembler builds it *before* the dilution term so that term can read
    # the actual mesh (substrate) velocity (`substrate_velocity`, the harmonic extension for a bulk),
    # not the raw prescribed velocity. When omitted, it is created here from `motion_velocity` (the raw
    # velocity — correct for a membrane or affine bulk; a direct-construction convenience).
    motion: _MeshMotion | None = None
    # Whether `step()` moves the mesh (calls `motion.advance()`). Normally True. Set False when an
    # *external* driver already advanced this same `motion` before calling `step()` — e.g. the solved-
    # velocity `unknown_motion` path moves the membrane itself, then steps the receptor: the receptor
    # then only *reads* the motion's `volume_ratio` for the conservative time term, without moving again.
    owns_mesh_motion: bool = True
    # The moving surface that drives this volume's mesh when the volume's own material is at rest
    # (`motion: none`, ADR 013 decision 4). Kept so a rebuild after a remesh, which has no geometry,
    # still finds the velocity; None when the mesh follows the subdomain's own motion or is static.
    driving_surface: str | None = None
    # The bound time Constant `t` (compile context). A driver advances it via
    # `set_time` so a time-dependent expression — e.g. a Dirichlet g(t) — tracks it.
    time: fem.Constant | None = None
    # (value, expression) pairs for each Dirichlet BC: re-interpolating the value from
    # its expression re-evaluates g against the (advanced) time Constant.
    dirichlet_refreshers: tuple[tuple[fem.Function, fem.Expression], ...] = ()
    # Each species' diffusion coefficient that reads an unknown, in terms of `trial` (as the terms are): the
    # method of lines checks its sign after every accepted step (ADR 021 decision 4, `backend/diffusion_check.py`).
    diffusion_coefficients: tuple[tuple[str, UflExpr], ...] = ()
    # The PETSc options of the backward-Euler (and quasi-static) solve; None for `direct_lu` on the mesh's
    # communicator. The cell force balance passes `DIRECT_MUMPS`, one factorization at every rank count (ADR 031
    # decision 2 (iv) (b)).
    solver_options: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        # The backward-Euler `ufl.lhs`/`rhs` split is composed LAZILY (`_compose_backward_euler`), not
        # here. A model with a nonlinear source cannot be represented by that split — for a *polynomial*
        # nonlinearity (e.g. `c*c`) the split silently mis-buckets it (caught later by the arity check),
        # and for a *rational* one (a trial in a denominator, e.g. `c**2/(1+c**2)`) `ufl.lhs` raises
        # outright. Deferring the split means such a model can still be assembled and handed to the
        # method-of-lines integrator (`backend/reaction_diffusion.py`, which builds its own nonlinear
        # residual) — only a backward-Euler solve (or `bilinear_form`/`linear_form`) triggers the split.
        self._a: ufl.Form | None = None
        self._L: ufl.Form | None = None
        self._problem: LinearProblem | None = None
        if self.motion is not None:
            self._motion: _MeshMotion | None = self.motion
        elif self.motion_velocity is not None:
            self._motion = _MeshMotion(self.V.mesh, self.motion_velocity, self.dt)
        else:
            self._motion = None

    def _compose_backward_euler(self) -> tuple[ufl.Form, ufl.Form]:
        # The BE bilinear/linear forms, composed once on first use. Backward Euler can only assemble a
        # residual affine in the unknown; checking arity here, in pure UFL *before* `fem.form`/FFCx, gives
        # the modeller a named fix instead of a deep traceback (and never form-compiles a bad form, which
        # would poison the JIT cache). A rational nonlinearity instead makes `ufl.lhs` raise a `ValueError`
        # ("Argument in denominator"); both routes are reported as the same `NonlinearTermError`.
        a, ell = self._a, self._L
        if a is None or ell is None:
            try:
                a, ell = self.scheme.compose(self)
                check_form_arity(a, a.arguments())
            except ArityMismatch as nonlinear:
                raise NonlinearTermError(nonlinear_backward_euler_message()) from nonlinear
            except ValueError as error:
                # only UFL's own errors for an argument it cannot split off (ADR 021 decision 2): any other
                # ValueError is a defect, not a nonlinear model, and propagates as one
                if not any(fragment in str(error) for fragment in _UFL_NONLINEAR_SPLIT):
                    raise
                raise NonlinearTermError(nonlinear_backward_euler_message()) from error
            self._a, self._L = a, ell
        return a, ell

    def _backward_euler_problem(self) -> LinearProblem:
        if self._problem is None:
            a, ell = self._compose_backward_euler()
            self._problem = LinearProblem(
                a,
                ell,
                u=self.unknown,
                bcs=self.bcs,
                petsc_options_prefix=unique_prefix("dp"),
                petsc_options=(
                    direct_lu(self.unknown.function_space.mesh.comm)
                    if self.solver_options is None
                    else dict(self.solver_options)
                ),
            )
        return self._problem

    # -- inspection (structural verification, no solve) ----------------------

    def term_kinds(self) -> set[TermKind]:
        return {term.kind for term in self.terms}

    def boundary_kinds(self) -> set[TermKind]:
        """The kinds of boundary term present (NEUMANN / ROBIN). Empty when every
        boundary is the implicit zero-Neumann default or a strong Dirichlet."""

        return {boundary.kind for boundary in self.boundary_terms}

    def mesh_quality_growth(self) -> float:
        """How far the mesh has distorted since this problem was built, as a
        cell-size ratio growth factor (1.0 for a fresh or static mesh, larger as
        prescribed motion deforms it). The ALE driver (`backend/ale.py`) remeshes
        when this crosses a configured limit, kept well below the hard
        `MeshQualityError` threshold `_MeshMotion.advance` enforces."""

        return 1.0 if self._motion is None else self._motion.current_growth()

    def integrand_of(self, kind: TermKind) -> UflExpr:
        """The UFL integrand of the (unique) term of `kind`. For invariant tests
        that assemble a single term's matrix (e.g. the stiffness `K`)."""

        return next(term.integrand for term in self.terms if term.kind is kind)

    @property
    def bilinear_form(self) -> ufl.Form:
        return self._compose_backward_euler()[0]

    @property
    def linear_form(self) -> ufl.Form:
        return self._compose_backward_euler()[1]

    # -- solve / state -------------------------------------------------------

    def set_initial(self, value: float | Callable[[Any], Any]) -> None:
        if callable(value):
            self.unknown.interpolate(value)
        else:
            self.unknown.x.array[:] = float(value)
        self.previous.x.array[:] = self.unknown.x.array

    def interpolate_initial(self, ufl_expr: UflExpr) -> None:
        """Set the initial state from a compiled UFL expression. Handles
        spatially-varying ICs (a constant interpolates to a constant field), so
        it is the assembler's path for applying a MathDescription's IC."""

        expr = fem.Expression(ufl_expr, self.V.element.interpolation_points)
        self.unknown.interpolate(expr)
        self.previous.x.array[:] = self.unknown.x.array

    def step(self) -> None:
        """One backward-Euler step to the time the driver has set.

        **Precondition:** the driver calls `set_time(tⁿ⁺¹)` — the step's END time — before `step()`, as
        `ale.step_with_remeshing`, `solver.run`, `runner._step_backward_euler` and the MMS harness do. On a moving
        mesh the step derives tⁿ = tⁿ⁺¹ − dt and t^{n+½} from it; a driver that sets the time after the step reads
        the front a whole step late (at t^{n−1} and t^{n−½}). A static problem reads it only for its forms.

        On a moving subdomain (ADR 027 decisions 1 and 3 (a)): the mesh is moved first by the explicit midpoint rule
        (`_move`, the front read at `tⁿ` and `t^{n+½}`), the field values carried and the conservative mass term
        re-assembled on the new configuration via `motion.volume_ratio`; the Dirichlet values are refreshed at
        `tⁿ⁺¹` on the moved mesh; the forms (sources, fluxes, carriers, coefficients) read `sim.t = t^{n+½}`, the
        time the mesh velocity is centred on, so a carrier equal to a rigid front's velocity rides it exactly; and
        `sim.t` is restored to `tⁿ⁺¹` after the solve. When `owns_mesh_motion` is False an external driver already
        advanced this motion (and refreshed its swept measures): the step only reads them, at the time set."""
        moving = self._motion is not None and self.owns_mesh_motion
        t_end = self._move() if moving else None
        try:
            if t_end is not None and self.time is not None:
                self.set_time(t_end)  # the Dirichlet values at tⁿ⁺¹, on the moved mesh
                self.time.value = t_end - 0.5 * float(self.dt.value)  # the forms at t^{n+½}, without a refresh
            solve_checked(self._backward_euler_problem(), "the backward-Euler step")
        finally:
            if t_end is not None and self.time is not None:
                self.time.value = t_end  # the outputs and the next step's first evaluation read tⁿ⁺¹
        self.previous.x.array[:] = self.unknown.x.array

    def advance_mesh(self) -> None:
        """Move the mesh by one step of `dt` (prescribed motion, the explicit midpoint rule of `_move`), carrying the
        field values, **without** solving — the mesh-move half of `step` on its own. The method-of-lines ALE driver
        (`integrate_discrete_problem_moving`, `ale.stride_with_remeshing`) calls this once per stride, after
        `set_time` to the stride's end, and then `TS`-integrates the reaction–diffusion on the now-fixed
        configuration at the integrator's own stage times, so the move magnitude per stride is set via `dt`. `sim.t`
        and the Dirichlet values are left at the stride's end, refreshed on the moved mesh. Raises on a static
        subdomain (no prescribed motion)."""

        if self._motion is None:
            raise RuntimeError("advance_mesh requires a prescribed motion velocity; this subdomain is static")
        t_end = self._move()
        if t_end is not None:
            self.set_time(t_end)

    def _move(self) -> float | None:
        """Move the mesh by the explicit midpoint rule (ADR 027 decision 1): the driver has set `sim.t` to the step's
        end `tⁿ⁺¹`; the front is read at `tⁿ` and `t^{n+½}` (`_MeshMotion.advance`), the time Constant set for each
        evaluation without refreshing the Dirichlet values. Returns `tⁿ⁺¹` (None with no time Constant, whose front
        cannot read `sim.t`), with `sim.t` restored to it, also when the move fails."""
        assert self._motion is not None
        time = self.time
        if time is None:
            self._motion.advance(None, front_time=lambda _t: None)
            return None
        t_end = float(time.value)

        def front_time(t: float) -> None:
            time.value = t

        try:
            self._motion.advance(t_end, front_time=front_time)
        finally:
            time.value = t_end
        return t_end

    def set_time(self, t: float) -> None:
        """Advance the bound time `t` and refresh any time-dependent boundary values.

        Sets the compile context's time Constant and re-interpolates each Dirichlet value
        Function, so a `g(t)` reflects the new time. With no time-dependent expressions it is a
        cheap no-op refresh. The driver calls this each step (the backward-Euler loop) or each
        `TS` callback (method-of-lines), so the same model works under either integrator."""

        if self.time is not None:
            self.time.value = t
        for value, expression in self.dirichlet_refreshers:
            value.interpolate(expression)

    def total_mass(self) -> float:
        local = fem.assemble_scalar(fem.form(self.unknown * self.dx))
        return float(self.V.mesh.comm.allreduce(local, op=MPI.SUM))
