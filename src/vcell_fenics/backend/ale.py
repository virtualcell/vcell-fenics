"""ALE remesh driver: step a moving-mesh problem, remeshing before it tangles.

The v1 backend moves mesh nodes by `dt·v` each step and raises `MeshQualityError`
once the mesh distorts past a hard limit — it never remeshes. This module is the
layer above the per-step solve sketched in `docs/modeling/ale-remesh-driver.md`: it
monitors mesh quality and, before a step would tangle, swaps to a fresh mesh and
re-interpolates state conservatively, turning "fail loudly on tangling" into
"remesh at the step boundary and continue."

It composes the three pieces built earlier: the region remesher (`mesh_region_netgen`
in 2D, `remesh_region_3d` in 3D) makes a fresh mesh of the deformed configuration,
`rebuild_on_mesh` reassembles the build-once IR on it with conservative state transfer,
and the per-step backward-Euler solve is unchanged.

**Scope: a moving 2D region, either a codim-0 bulk or a codim-1 membrane, and a moving
3D bulk region** (rebuilt by `remesh_region_3d`, on rank 0 under MPI, and transferred by
libsupermesh's projection with the slivers' mass put back where it was lost, ADR 025
decisions 3.1 and 3.2; a moving 3D *surface* mesh raises `NotImplementedError`). A moving
*bulk* (its interior nodes carried by harmonic-extension mesh-motion) is remeshed
directly — the deformed boundary loop becomes the boundary of a fresh `mesh_region_netgen`
mesh, and the bulk field is transferred conservatively (`remap_bulk_function`). A
moving *membrane* is remeshed as the boundary of a freshly meshed region, with ρ
carried by the conservative surface remap. `_remesh` dispatches on codimension. The
genuine Approach-A case where ρ is a bulk *trace* (a surface PDE on bulk boundary
facets) is a separate modelling increment; its transfer would route through
`correct_surface_trace` (built, waiting), but the trace-PDE physics does not exist yet.

The remesh trigger is *proactive on accumulated distortion*: each step checks how
far the mesh has deformed since it was last built (`mesh_quality_growth`) and
remeshes on the still-valid geometry once it crosses `quality_limit`, kept well
below the hard `MeshQualityError` threshold so the following step is safe. (This is
simpler than the sketch's tentative look-ahead and, given the margin, equivalent —
it also avoids any rollback.) If a single step tangles the mesh anyway, the step is
genuinely too large and `StepTooLarge` is raised rather than looping remeshes
(subtlety 5).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from dolfinx import fem
from dolfinx.mesh import Mesh, create_submesh, exterior_facet_indices

from vcell_fenics.backend import front_step
from vcell_fenics.backend.assemble import assemble, rebuild_on_mesh
from vcell_fenics.backend.discrete import DiscreteProblem, MeshQualityError, MeshTangled
from vcell_fenics.backend.geometry import Geometry
from vcell_fenics.backend.reaction_diffusion import integrate_discrete_problem_stride
from vcell_fenics.backend.solver import SolverConfiguration
from vcell_fenics.backend.tolerances import SpeciesScales, ToleranceScaling
from vcell_fenics.core import BulkBoundaryTrace, ordered_membrane_loop
from vcell_fenics.formalism.schema import MathDescription

# how the run summary names the single-domain moving path's scheme (ADR 027 decision 6)
SCHEME_BACKWARD_EULER = "front: explicit midpoint (tⁿ, t^{n+½}); species: backward Euler, sim.t at t^{n+½}"
SCHEME_METHOD_OF_LINES = "front: explicit midpoint (tⁿ, t^{n+½}); species: method of lines on the moved mesh"


class StepTooLarge(RuntimeError):
    """A single step tangled the mesh even on a fresh configuration — remeshing
    cannot rescue a step this large, so reduce `dt` or sub-step (subtlety 5 of
    `docs/modeling/ale-remesh-driver.md`). The driver raises this instead of looping
    remeshes."""


@dataclass
class ALEState:
    """The evolving state of an ALE run: the assembled problem (bound to the current
    mesh), the MathDescription needed to reassemble after a remesh, the simulated
    time, and a count of remeshes performed (observable for tests / diagnostics)."""

    problem: DiscreteProblem
    md: MathDescription
    t: float = 0.0
    remesh_count: int = 0
    # the last remesh's field transfers (3D: `core.supermesh_transfer_3d.TransferReport`, on rank 0), for the log
    transfers: tuple[object, ...] = ()
    fresh_dihedral: float | None = None  # the current mesh's smallest dihedral angle when it was built (3D)
    steps: int = 0  # total inner TS steps (the method-of-lines driver); 0 for the backward-Euler driver

    @classmethod
    def initial(cls, md: MathDescription, geometry: Geometry, config: SolverConfiguration) -> ALEState:
        problem = assemble(md, geometry, dt=config.dt, fe_degree=config.fe_degree)
        return cls(problem=problem, md=md)

    def remesh(self, target_h: float) -> None:
        """Swap to a fresh mesh of the current (deformed) configuration at resolution
        `target_h`, conservatively transferring state. The build-once IR is rebuilt,
        not mutated (ADR 004)."""

        from vcell_fenics.core.supermesh_transfer_3d import take_reports

        new_mesh = _remesh(self.problem, target_h)
        take_reports()  # forget any transfer made outside a remesh
        self.problem = rebuild_on_mesh(self.problem, self.md, new_mesh)
        self.transfers = tuple(take_reports())
        self.remesh_count += 1
        self.fresh_dihedral = None  # measured on the next check


# A 3D remesh is triggered when the smallest dihedral angle has fallen to this fraction of the fresh
# mesh's own (a fresh Netgen mesh already has a few angles of a few degrees — an absolute threshold would
# remesh every step), or below the absolute floor.
_SLIVER_FRACTION = 0.25
_SLIVER_FLOOR_DEGREES = 1.0


def _min_dihedral_degrees(mesh: Mesh) -> float:
    """The smallest dihedral angle of a tetrahedral mesh, in degrees (180 for a non-tetrahedral mesh), over every
    rank (a collective under MPI, so every rank takes the same remesh decision)."""

    from mpi4py import MPI

    if mesh.topology.dim != 3:
        return 180.0
    n_cells = mesh.topology.index_map(3).size_local
    corners = np.asarray(mesh.geometry.x, dtype=np.float64)[np.asarray(mesh.geometry.dofmap)[:n_cells]]
    if n_cells == 0:
        return float(mesh.comm.allreduce(180.0, op=MPI.MIN))
    normals = []
    for face in ((1, 2, 3), (0, 2, 3), (0, 1, 3), (0, 1, 2)):
        a, b, c = (corners[:, k] for k in face)
        n = np.cross(b - a, c - a)
        normals.append(n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-300))
    # faces nearly parallel (|cos| → 1) mean a dihedral angle near 0 or 180: a flattened tetrahedron
    cosines = [np.abs(np.einsum("ij,ij->i", normals[i], normals[j])) for i in range(4) for j in range(i + 1, 4)]
    local = float(np.degrees(np.arccos(np.clip(np.max(cosines), -1.0, 1.0))))
    return float(mesh.comm.allreduce(local, op=MPI.MIN))


def _slivered(state: ALEState) -> bool:
    """Whether the moving tetrahedral mesh has grown slivers: its smallest dihedral angle has fallen
    below `_SLIVER_FRACTION` of what the mesh had when built, or below `_SLIVER_FLOOR_DEGREES` (never for
    2D meshes, whose shape the size ratio already tracks)."""

    mesh = state.problem.V.mesh
    if mesh.topology.dim != 3:
        return False
    current = _min_dihedral_degrees(mesh)
    if state.fresh_dihedral is None:
        state.fresh_dihedral = current
    return current < max(_SLIVER_FLOOR_DEGREES, _SLIVER_FRACTION * state.fresh_dihedral)


def step_with_remeshing(state: ALEState, *, quality_limit: float, target_h: float) -> ALEState:
    """Advance `state` by one `dt` (to `state.t + dt`, setting the problem's time), remeshing first if
    the moving mesh has distorted past `quality_limit` (a cell-size-ratio growth factor, e.g. 4.0) — or,
    on tetrahedra, grown slivers (its smallest dihedral angle down to a quarter of what it was when
    built, which a size ratio does not see: a flattened tetrahedron can keep its volume). Returns the
    same (mutated) state. Raises `StepTooLarge` if a step tangles the mesh anyway."""

    if state.problem.motion_velocity is not None and (
        state.problem.mesh_quality_growth() >= quality_limit or _slivered(state)
    ):
        state.remesh(target_h)  # swap on the still-valid geometry, before it tangles
    # The step's end, t + dt: `step` reads the front at t and t + dt/2 from it (the explicit midpoint rule), its
    # forms at t + dt/2 and its Dirichlet values at t + dt (ADR 027 decisions 1 and 3). Set on every step, and so
    # also right after a remesh, whose rebuilt problem starts its `sim.t` at 0.
    state.problem.set_time(state.t + float(state.problem.dt.value))
    try:
        try:
            state.problem.step()
        except MeshTangled:
            # one of the step's half-moves would have inverted a cell the quality trigger did not foresee; both were
            # undone, so remesh the still-valid mesh and take the whole step once more on the fresh one (ADR 027 d4)
            state.remesh(target_h)
            front_step.forget_failed()  # recovered: the undone move no longer explains a later stop (ADR 030)
            state.problem.set_time(state.t + float(state.problem.dt.value))
            state.problem.step()
    except MeshQualityError as exc:
        raise StepTooLarge(
            f"a single dt step tangled the mesh at t={state.t:.4g}; remeshing cannot rescue a step this large "
            f"— reduce dt or sub-step (ALE driver subtlety 5)."
        ) from exc
    state.t += float(state.problem.dt.value)
    return state


def run_with_remeshing(
    md: MathDescription,
    geometry: Geometry,
    config: SolverConfiguration,
    *,
    target_h: float,
    quality_limit: float = 4.0,
) -> ALEState:
    """Assemble and advance to `config.t_final`, remeshing whenever the moving mesh
    distorts past `quality_limit` — the remesh-and-continue analogue of `run`.
    Returns the final `ALEState` (its `problem.unknown` holds the final field, its
    `remesh_count` how many remeshes were needed)."""

    state = ALEState.initial(md, geometry, config)
    for _ in range(round(config.t_final / config.dt)):
        step_with_remeshing(state, quality_limit=quality_limit, target_h=target_h)
    return state


def stride_with_remeshing(
    state: ALEState,
    *,
    h: float,
    t_start: float,
    quality_limit: float,
    target_h: float,
    rtol: float = 1.0e-6,
    atol: float = 1.0e-8,
    dt_initial: float | None = None,
    tolerance_scaling: ToleranceScaling = "species",
    tolerance_scales: SpeciesScales | None = None,
) -> ALEState:
    """Advance `state` by one **method-of-lines stride** of length `h`, remeshing first if the moving
    mesh has distorted past `quality_limit`. The MOL analogue of `step_with_remeshing`: remesh on the
    still-valid geometry, move the mesh by one stride (`advance_mesh`, the explicit midpoint rule), then
    `TS`-integrate the reaction–diffusion–dilution over `[t_start, t_start+h]` on the now-fixed mesh —
    accumulating the TS step count into `state.steps`. Returns the same (mutated) state; raises
    `StepTooLarge` if the move tangles the mesh anyway."""

    if state.problem.mesh_quality_growth() >= quality_limit:
        state.remesh(target_h)  # swap on the still-valid geometry, before the move would tangle it
        state.problem.dt.value = h  # rebuild preserves dt; keep the stride magnitude explicit
    # The stride's end, as in `step_with_remeshing`: the move reads the front at the stride's start and midpoint
    # from it (ADR 027 decision 1), also right after a remesh, whose rebuilt problem starts its `sim.t` at 0.
    state.problem.set_time(t_start + h)
    try:
        try:
            state.problem.advance_mesh()
        except MeshTangled:
            # as in `step_with_remeshing`: the undone move is retried once on a fresh mesh of the valid geometry
            state.remesh(target_h)
            front_step.forget_failed()  # recovered: the undone move no longer explains a later stop (ADR 030)
            state.problem.dt.value = h
            state.problem.set_time(t_start + h)
            state.problem.advance_mesh()
    except MeshQualityError as exc:
        raise StepTooLarge(
            f"a single MOL stride tangled the mesh at t={state.t:.4g}; remeshing cannot rescue a stride "
            f"this large — reduce h (raise motion_steps) (ALE driver subtlety 5)."
        ) from exc
    state.steps += integrate_discrete_problem_stride(
        state.problem,
        t_start=t_start,
        t_final=t_start + h,
        rtol=rtol,
        atol=atol,
        dt_initial=dt_initial,
        tolerance_scaling=tolerance_scaling,
        tolerance_scales=tolerance_scales,
    )
    state.t = t_start + h
    return state


def run_moving_with_remeshing(
    md: MathDescription,
    geometry: Geometry,
    config: SolverConfiguration,
    *,
    motion_steps: int,
    target_h: float,
    quality_limit: float = 4.0,
    rtol: float = 1.0e-6,
    atol: float = 1.0e-8,
    dt_initial: float | None = None,
) -> ALEState:
    """Method-of-lines on a **moving** subdomain to `config.t_final`, **remeshing** whenever the moving
    mesh distorts past `quality_limit` — the large-deformation analogue of
    `integrate_discrete_problem_moving` (which fails once the mesh tangles).

    The run is `motion_steps` MOL strides of length `h = config.t_final / motion_steps`
    (`stride_with_remeshing`): each strides the mesh (the explicit midpoint rule) and `TS`-integrates the
    reaction–diffusion–dilution over the stride, swapping to a fresh mesh of the deformed
    configuration (conservative state transfer) before any stride that would move an over-distorted
    mesh. So MOL's adaptive high-order integration *within* a stride is kept while remeshing carries
    the geometry through arbitrarily large deformation. Returns the final `ALEState`: `problem.unknown`
    is the field, `remesh_count` the remeshes, `steps` the total TS steps, `t` the time reached. Raises
    `StepTooLarge` if a single stride tangles even a fresh mesh."""

    state = ALEState.initial(md, geometry, config)
    if state.problem.motion_velocity is None:
        raise NotImplementedError("run_moving_with_remeshing needs a moving subdomain; a static one uses run()")
    h = config.t_final / motion_steps
    state.problem.dt.value = h  # the per-stride mesh-move magnitude (advance_mesh moves by dt·v)
    scales = SpeciesScales()  # each species' running maximum, across strides and remeshes (ADR 022)
    for i in range(motion_steps):
        stride_with_remeshing(
            state,
            h=h,
            t_start=i * h,
            quality_limit=quality_limit,
            target_h=target_h,
            rtol=rtol,
            atol=atol,
            dt_initial=dt_initial,
            tolerance_scales=scales,
        )
    return state


def _remesh(problem: DiscreteProblem, target_h: float) -> Mesh:
    """A fresh mesh of the current (deformed) configuration at resolution `target_h`,
    dispatched on the subdomain's codimension:

    - **codim-0 (a moving bulk region).** The deformed boundary loop is recovered
      from the bulk mesh (`BulkBoundaryTrace.boundary_loop()`) and meshed directly:
      `mesh_region_netgen` returns the new bulk mesh, whose boundary is that same
      polyline, so the old and new meshes triangulate the same deformed polygon and the
      bulk transfer in `rebuild_on_mesh` (`remap_bulk_function`) conserves to round-off.
    - **codim-1 (a moving membrane).** Order the deformed loop off the membrane mesh,
      mesh the region it encloses, and extract that region's boundary as the new
      codim-1 submesh.

    The remesher is the **LGPL Netgen** `mesh_region_netgen` (ADR 008), not the GPL gmsh
    `mesh_region` (now test-only) — so the ALE driver carries no gmsh dependency. The
    default (boundary-resampling) path is all the driver needs; the gmsh-only
    `fix_boundary_nodes` interior fast path is not used here. Imported lazily so merely
    importing `backend` neither loads Netgen nor caps its thread pool.
    """

    from vcell_fenics.core.region_remesh_netgen import mesh_region_netgen

    mesh = problem.V.mesh
    gdim = mesh.geometry.dim
    if gdim == 3:
        if mesh.topology.dim != 3:
            raise NotImplementedError("remeshing a moving 3D membrane (a surface mesh) is not implemented yet")
        from vcell_fenics.backend.remesh_3d import RemeshError, remesh_region_3d
        from vcell_fenics.core.region_remesh_netgen import PinchOffError

        try:
            return remesh_region_3d(mesh, target_h)
        except (PinchOffError, RemeshError) as error:
            raise MeshQualityError(str(error)) from error  # the runner reports it with the time
    if mesh.topology.dim == gdim:
        loop = BulkBoundaryTrace(problem.V).boundary_loop()
        return mesh_region_netgen(loop, target_h)
    if mesh.topology.dim == gdim - 1:
        loop, _order = ordered_membrane_loop(fem.functionspace(mesh, ("Lagrange", 1)))
        bulk = mesh_region_netgen(loop, target_h)
        tdim = bulk.topology.dim
        bulk.topology.create_connectivity(tdim - 1, tdim)
        facets = exterior_facet_indices(bulk.topology)
        membrane, *_ = create_submesh(bulk, tdim - 1, facets)
        return membrane
    raise NotImplementedError(
        f"the ALE driver remeshes a codim-0 bulk or codim-1 membrane in 2D; got topology dim "
        f"{mesh.topology.dim} in {gdim}D"
    )
