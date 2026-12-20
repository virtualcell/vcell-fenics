"""Any number of compartments and membranes: the multi-compartment solver.

A VCell cell is rarely just a cytosol in extracellular space. A nucleus, an ER, organelles, or two cells side
by side give three or more compartments with a membrane between each adjacent pair; about a fifth of the saved
spatial BioModels are like that. This module solves them on one body-fitted partition of the box.

**Geometry** (:func:`realize_multi_compartment` → :class:`MultiCompartmentGeometry`). The realized partition
(any analytic, box-touching or image geometry) is kept as the *parent* mesh with its cell tags (one per
subvolume) and facet tags: each membrane (SurfaceClass) keeps its tag, and each box face is split by
compartment, so a compartment's species see only their own share of a face. Every compartment the math
needs gets a submesh and an `EntityMap` to the parent; every membrane with facets gets a codim-1 submesh.
A subvolume that carries nothing stays in the parent mesh with no unknowns: its membranes are plain walls
(or carry the single-sided flux the import writes for them).

**Unknowns.** One scalar P1 block per species on its own compartment or membrane mesh, and one Real per
region variable (§1.4.2 T5), in declaration order. All integrals are on the parent: a compartment's cells
``dx(tag)``, a membrane's interior facets ``dS(tag)``, a compartment's share of a box face ``ds(tag)``, and a
membrane species' own mass and surface diffusion on its membrane mesh.

**Coupling.** A membrane couples only its own two sides. On ``dS`` a compartment's function is read through a
**side-masked trace** ``f('+')·χ('+') + f('-')·χ('-')`` (χ the exact 0/1 indicator of the compartment): the
same value as ``f('+') + f('-')`` for a coefficient, and — unlike it — the right one for a test or trial
function, which DOLFINx 0.10 aliases to both restrictions (memory `project_interface_flux_overcount`). Each
jump-condition flux goes into its own species' block on its own side; a membrane species' reaction reads the
traces of both sides.

**Time.** Method of lines (PETSc TS adaptive BDF). The Jacobian is assembled exactly, except that DOLFINx
assembles a bulk-row × membrane-species column on ``dS`` as zero; so with membrane species the implicit
Jacobian is applied matrix-free (finite differences of the residual, as `integrate_membrane_coupled`) and the
assembled one preconditions it.

Box faces: a Dirichlet value (VCell's Value boundary) is a weak penalty on the compartment's share of that
face, a Neumann value (Flux) a boundary flux; a face the compartment does not touch has nothing to act on
(VCell's per-face boilerplate for an interior compartment) and is dropped.

**A moving membrane** (ADR 014, ``motion_membrane``): one membrane's prescribed velocity moves the partition,
stride by stride (`backend/moving_partition.py`), the box and every other membrane held fixed. Each compartment's
material is at rest: its species are transported relative to the moving mesh, ``−u (c − w)·∇q`` with ``c`` its
drift (0 by default), so a jump-condition flux is a total flux relative to the membrane. The moving membrane's
species ride its material velocity ``v`` relative to its sliding nodes, ``−ρ (v + d − w_Γ)·∇_Γ q``. Each stride
moves the mesh by half a stride, integrates on that midpoint mesh, and moves the other half, the front by the
explicit midpoint rule (ADR 027 decision 1): the first half by the front read at ``tⁿ``, the second by ``2F₂ − F₁``
with ``F₂`` read on the midpoint mesh at ``t^{n+½}`` (the species predicted there first when the front reads one),
prepared before the integration so that ``w``, ``v`` and ``w_Γ`` are the stride's whole move (decision 2: ``w =
(D₁ + D₂)/Δt``, ``v = F₂``, ``w_Γ = (D₁,Γ + D₂,Γ)/Δt``) and made after it; every move carries
each species' nodal moments exactly (``M⁺u⁺ = M⁻u⁻``, ADR 015), so every total is kept to round-off, and a fresh
integrator per stride keeps the BDF history from spanning a move. ``region_size(...)`` is re-measured after
every move, so a stride reads the sizes of the midpoint mesh it integrates on. Region variables and
non-diffusing species where the mesh moves are refused. A run is carried through remeshes in segments (ADR 016:
`stop_for_remesh`, `t_start`, `initial`, `pending_move`; the runner drives them).

**A cell force balance** (T9, ADR 021 decision 8): handed to ``cell_force_balance.py``, assembled on the member
compartment's own mesh. The member's species ride its velocity ``v`` in the conservative form ``−∫ u (v + w)·∇q``
(ADR 020 decision 2), and ``v`` is bound in the member's slots. The run strides on the fixed partition: ``v`` is
solved from the species before each stride and held over it, a fresh integrator per stride (ADR 021 decision 1).
The scope is ``member_species``'s: a fixed skeleton, one member, species elsewhere across a held membrane.

**A moving cell** (T9 with ``motion_membrane``; ADRs 023 and 024): the member's membrane moves, material or a growing
front, and the strides are `moving_cell.stride_moving_cell`'s, the explicit midpoint rule for the motion with a
predicted midpoint for the member's species (ADR 024 decision 2). The species ride ``v + d − w`` with ``w`` the
stride's own displacement over the integration interval (decision 3), and each move carries their moments. With no
species, no state, integrator or mass forms are built. The scope is ``moving_cell_scope``'s (decision 6).

Lab-frame ``advection`` and the interface value-equality constraint are refused.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import scifem
import ufl
from dolfinx import fem
from dolfinx import mesh as dmesh
from dolfinx.fem import petsc
from dolfinx.mesh import EntityMap, Mesh, MeshTags
from mpi4py import MPI
from petsc4py import PETSc
from ufl.algorithms import expand_derivatives

from vcell_fenics.backend._typing import UflExpr
from vcell_fenics.backend.compiler import CompileContext, compile_expression, region_size_symbol
from vcell_fenics.backend.diffusion_check import (
    DiffusionCoefficient,
    DiffusionSignCheck,
    DiffusionSignError,
    raised_by,
)
from vcell_fenics.backend.equations import as_field_equation
from vcell_fenics.backend.interface_coupled import (
    _RESERVOIR_PENALTY,
    _accumulate_ghosts,
    _interpolate_component_ics,
    _interpolate_ic,
    _MatrixFreeShiftedJacobian,
    _param_symbols,
    _refuse_lab_frame_advection,
    connected_region_count,
)
from vcell_fenics.backend.linear_solvers import KSP_RTOL, set_preconditioner
from vcell_fenics.backend.output_times import OutputMonitor
from vcell_fenics.backend.realize import (
    _FACE_NAMES_2D,
    _FACE_NAMES_3D,
    _FACE_TAG_BASE,
    RealizationError,
    _realize_2d_partition,
    _realize_3d_partition,
)
from vcell_fenics.backend.solver_checks import check_ksp
from vcell_fenics.backend.tolerances import SpeciesScales, ToleranceControl, ToleranceScaling, blocked_layout
from vcell_fenics.formalism.geometry_schema import GeometryDescription
from vcell_fenics.formalism.linearity import TRANSPORT_SLOTS, reads
from vcell_fenics.formalism.parser import parse
from vcell_fenics.formalism.schema import (
    BCDirichlet,
    BCInterfaceFlux,
    BCInterfaceValueEquality,
    BCNeumann,
    MathDescription,
    TemplateEquation,
)
from vcell_fenics.formalism.templates import CELL_FORCE_BALANCE
from vcell_fenics.formalism.validator import validate_or_raise

if TYPE_CHECKING:
    from vcell_fenics.backend.moving_partition import PendingMove
    from vcell_fenics.backend.partition_front_3d import FrontBaseline
    from vcell_fenics.backend.step_guard import StepGuard

# a compartment's share of a box face: its own facet tag (distinct from the membranes' and the faces')
_BOX_TAG_BASE = 10_000


def _box_tag(region_tag: int, face_index: int) -> int:
    return _BOX_TAG_BASE + 100 * region_tag + face_index


@dataclass(frozen=True)
class CompartmentPart:
    """A volume compartment: its submesh and entity map, its cell tag on the parent, and the facet tag of
    its share of each box face it touches."""

    name: str
    mesh: Mesh
    entity_map: EntityMap
    region_tag: int
    faces: dict[str, int]


@dataclass(frozen=True)
class MembranePart:
    """A membrane between two subvolumes: its codim-1 submesh and entity map, and its facet tag."""

    name: str
    inside: str
    outside: str
    mesh: Mesh
    entity_map: EntityMap
    facet_tag: int


@dataclass
class MultiCompartmentGeometry:
    """A realized partition of the box into any number of compartments and membranes (the module docstring).
    ``sizes`` holds every subvolume's volume (area in 2D) and every membrane's area (length), for
    `region_size(...)` — including subvolumes without a submesh."""

    name: str
    parent_mesh: Mesh
    cell_tags: MeshTags
    facet_tags: MeshTags
    compartments: dict[str, CompartmentPart]
    membranes: dict[str, MembranePart]
    region_tags: dict[str, int]
    sizes: dict[str, float] = field(default_factory=dict)
    h: float | None = None  # the mesh size it was realized at (the contact stop's scale, ADR 016 decision 5)
    # how the parent was meshed ("csg" or "label", `realize._Tagging.route`): a 3D refill fills alike (ADR 028 A2)
    route: str | None = None
    # the 3D moving front's as-built baseline (`partition_front_3d.FrontBaseline`), measured on the realized partition
    # and carried across every remesh (ADR 028 decision 5, A3)
    front_baseline: FrontBaseline | None = None
    # the moving membrane's narrowest gap as realized, when a renewal before the run replaced it (ADR 028 increment 2b,
    # A7): the contact threshold is taken from it, never from a gap the renewal narrowed
    realized_contact_gap: float | None = None

    def mesh_of(self, subdomain: str) -> Mesh:
        if subdomain in self.compartments:
            return self.compartments[subdomain].mesh
        if subdomain in self.membranes:
            return self.membranes[subdomain].mesh
        raise KeyError(f"{subdomain!r} is not a realized compartment or membrane of {self.name!r}")

    def entity_maps(self) -> list[EntityMap]:
        return [c.entity_map for c in self.compartments.values()] + [m.entity_map for m in self.membranes.values()]


def realize_multi_compartment(
    description: GeometryDescription,
    *,
    h: float,
    compartments: Collection[str] | None = None,
    resolution: int | None = None,
    comm: MPI.Comm = MPI.COMM_WORLD,
) -> MultiCompartmentGeometry:
    """Realize ``description`` (2D or 3D, two or more subvolumes) for the multi-compartment solver. Submeshes
    are made for the subvolumes in ``compartments`` (default: all) and for every membrane with facets."""

    if len(description.subvolumes) < 2:
        raise RealizationError(f"geometry {description.name!r} has one subvolume: there are no compartments to couple")
    face_names: tuple[str, ...]
    if description.dim == 3:
        parent, tagging = _realize_3d_partition(description, h=h, resolution=resolution, comm=comm)
        face_names = _FACE_NAMES_3D
    elif description.dim == 2:
        parent, tagging = _realize_2d_partition(description, h=h, resolution=resolution, comm=comm)
        face_names = _FACE_NAMES_2D
    else:
        raise NotImplementedError(f"multi-compartment realization of a {description.dim}D geometry is not implemented")
    return partition_geometry(description, parent, tagging, face_names, h=h, compartments=compartments, comm=comm)


def partition_geometry(
    description: GeometryDescription,
    parent: Mesh,
    tagging: Any,
    face_names: tuple[str, ...],
    *,
    h: float,
    compartments: Collection[str] | None = None,
    comm: MPI.Comm = MPI.COMM_WORLD,
) -> MultiCompartmentGeometry:
    """The multi-compartment geometry of a region-tagged parent mesh: the facet tags split by compartment, the
    submeshes and their maps, the sizes. The realization's tail, shared with the remesh (ADR 016 decision 4)."""

    tdim = parent.topology.dim
    parent.topology.create_connectivity(tdim - 1, tdim)
    facet_to_cell = parent.topology.connectivity(tdim - 1, tdim)
    cell_map = parent.topology.index_map(tdim)
    region_of_cell = np.zeros(cell_map.size_local + cell_map.num_ghosts, dtype=np.int32)
    region_of_cell[tagging.cell_tags.indices] = tagging.cell_tags.values
    offsets = np.asarray(facet_to_cell.offsets)
    links = np.asarray(facet_to_cell.array)

    # Facet tags: each membrane keeps its tag; each box face is split by the compartment beside it.
    indices: list[np.ndarray] = []
    values: list[np.ndarray] = []
    for tag in tagging.surface_tags.values():
        facets = tagging.facet_tags.find(tag)
        indices.append(facets)
        values.append(np.full(facets.size, tag, dtype=np.int32))
    for i in range(len(face_names)):
        facets = tagging.facet_tags.find(_FACE_TAG_BASE + i)
        regions = region_of_cell[links[offsets[facets]]]
        indices.append(facets)
        values.append((_BOX_TAG_BASE + 100 * regions + i).astype(np.int32))
    idx = np.concatenate(indices).astype(np.int32) if indices else np.empty(0, dtype=np.int32)
    val = np.concatenate(values).astype(np.int32) if values else np.empty(0, dtype=np.int32)
    order = np.argsort(idx)
    facet_tags = dmesh.meshtags(parent, tdim - 1, idx[order], val[order])

    def global_count(entities: np.ndarray) -> int:
        return int(comm.allreduce(int(entities.size), op=MPI.SUM))

    wanted = set(compartments) if compartments is not None else {sv.name for sv in description.subvolumes}
    parts: dict[str, CompartmentPart] = {}
    for sv in description.subvolumes:
        tag = tagging.region_tags[sv.name]
        cells = tagging.cell_tags.find(tag)
        if sv.name not in wanted or not global_count(cells):  # collective: every rank decides alike
            continue
        sub, emap, *_ = dmesh.create_submesh(parent, tdim, cells)
        faces = {
            face: _box_tag(tag, i)
            for i, face in enumerate(face_names)
            if global_count(facet_tags.find(_box_tag(tag, i)))
        }
        parts[sv.name] = CompartmentPart(name=sv.name, mesh=sub, entity_map=emap, region_tag=tag, faces=faces)

    membranes: dict[str, MembranePart] = {}
    for sc in description.surfaces:
        tag = tagging.surface_tags[sc.name]
        facets = facet_tags.find(tag)
        if not global_count(facets):
            continue  # the declared membrane has no realized interface (its subvolumes don't meet)
        sub, emap, *_ = dmesh.create_submesh(parent, tdim - 1, facets)
        membranes[sc.name] = MembranePart(
            name=sc.name, inside=sc.inside, outside=sc.outside, mesh=sub, entity_map=emap, facet_tag=tag
        )

    geometry = MultiCompartmentGeometry(
        name=description.name,
        parent_mesh=parent,
        cell_tags=tagging.cell_tags,
        facet_tags=facet_tags,
        compartments=parts,
        membranes=membranes,
        region_tags=dict(tagging.region_tags),
        h=h,
        route=getattr(tagging, "route", None),
    )
    geometry.sizes = _measures(geometry, tagging.surface_tags)
    return geometry


def _measures(geometry: MultiCompartmentGeometry, surface_tags: dict[str, int]) -> dict[str, float]:
    parent = geometry.parent_mesh
    one = fem.Constant(parent, PETSc.ScalarType(1.0))  # type: ignore[operator]
    cells = ufl.Measure("dx", domain=parent, subdomain_data=geometry.cell_tags)
    facets = ufl.Measure("dS", domain=parent, subdomain_data=geometry.facet_tags)

    def measure(form: UflExpr) -> float:
        return float(parent.comm.allreduce(float(np.real(fem.assemble_scalar(fem.form(form)))), op=MPI.SUM))

    sizes = {name: measure(one * cells(tag)) for name, tag in geometry.region_tags.items()}
    sizes |= {name: measure(one("+") * facets(tag)) for name, tag in surface_tags.items()}
    return sizes


def _indicator(parent: Mesh, cell_tags: MeshTags, region_tag: int) -> fem.Function:
    chi = fem.Function(fem.functionspace(parent, ("DG", 0)))
    chi.x.array[:] = 0.0
    chi.x.array[cell_tags.indices[cell_tags.values == region_tag]] = 1.0
    chi.x.scatter_forward()
    return chi


@dataclass
class MultiCompartmentResult:
    """The final state: every species and region variable by name (a Real for a region variable), and the
    subdomain each lives on."""

    fields: dict[str, fem.Function]
    subdomain_of: dict[str, str]
    steps: int
    final_time: float
    # A moving partition that stopped for a remesh (``stop_for_remesh``, ADR 016 decisions 2 and 4): the fields at
    # ``final_time`` on the last valid mesh, the half-move still to do (its end time and length) if the remesh
    # came between a stride's integration and its second half, and the integrator's last step size to carry on.
    needs_remesh: bool = False
    pending_move: PendingMove | tuple[float, float] | None = None
    last_dt: float | None = None
    # A cell force balance (T9): its velocity, solved from the final species (ADR 021 decision 8)
    velocity: fem.Function | None = None
    strides: int = 0  # strides integrated (a moving membrane or a force balance), each a fresh integrator
    solves: int = 0  # force-balance solves (a moving cell: two per stride, ADR 023 decision 3)


def _half_move(
    pending: PendingMove | tuple[float, float] | None, gdim: int
) -> PendingMove | tuple[float, float] | None:
    """A moving cell's pending half-move. In 2D its end time and length (ADR 024), made on the new mesh by forward
    Euler (ADR 027 decision 4), so a `PendingMove` (ADR 028 A1) is not one; in 3D the prepared move, a `PendingMove`
    (ADR 031 decision 5, which lifts this refusal in 3D only)."""

    if pending is None or isinstance(pending, tuple) or gdim == 3:
        return pending
    raise TypeError("a 2D moving cell's pending half-move is (end time, length), not a prescribed front's PendingMove")


def integrate_multi_compartment(
    md: MathDescription,
    geometry: MultiCompartmentGeometry,
    *,
    t_final: float,
    dt_initial: float | None = None,
    rtol: float = 1.0e-6,
    atol: float = 1.0e-8,
    ksp_type: str = "gmres",
    pc_type: str = "ilu",
    output_times: Sequence[float] = (),
    on_output: Callable[[float, dict[str, fem.Function]], None] | None = None,
    on_progress: Callable[[float], None] | None = None,
    motion_membrane: str | None = None,
    stride_ends: Sequence[float] = (),
    t_start: float = 0.0,
    initial: Mapping[str, fem.Function] | None = None,
    pending_move: PendingMove | tuple[float, float] | None = None,
    stop_for_remesh: bool = False,
    renew_membrane: bool = False,
    velocity_override: Callable[[float, fem.Function], None] | None = None,
    persistent_integrator: bool = False,
    tolerance_scaling: ToleranceScaling = "species",
    tolerance_scales: SpeciesScales | None = None,
    step_guard: StepGuard | None = None,
) -> MultiCompartmentResult:
    """Integrate ``md`` on ``geometry`` to ``t_final`` (the module docstring). ``on_output(t, fields)`` receives
    every species and region variable by name (snapshots valid for the call) at each of ``output_times``,
    recorded from the TS monitor so the step sequence is unchanged; ``on_progress(t)`` follows every step.

    ``motion_membrane`` names a membrane whose prescribed velocity moves the partition (the module docstring);
    ``stride_ends`` are then the strides' end times (each mesh move covers one), ending at ``t_final`` and
    including every output time, at which the output is recorded.

    A moving run continues after a remesh (ADR 016 decision 4) from ``t_start`` with ``initial``, each species'
    transferred scalar P1 field on this geometry, doing first any ``pending_move``. With ``stop_for_remesh`` it
    returns early, ``needs_remesh`` set, when a cell has shrunk below a quarter of its as-built area or a move would
    tangle the mesh (the move undone); without it, a tangle raises. A geometry that was just remeshed must take its
    first move: if that tangles, the front cannot advance (`FrontCannotAdvance`, decision 6).

    A cell force balance (T9) is handed to its own assembler (``cell_force_balance.py``) on the member
    compartment's mesh, in the scope of ``member_species`` (ADR 021 decisions 3 and 8). The member's species
    ride its velocity ``v`` in the conservative form ``−∫ u (v + w)·∇q`` (ADR 020 decision 2, the mesh at rest),
    and ``v`` may be read by any of the member's slots. The run then strides over ``stride_ends`` on the fixed
    partition: before each stride ``v`` is solved from the species, then held while a fresh integrator covers the
    stride (ADR 021 decision 1). ``on_output`` also receives ``v``, solved from the species at that time (ADR 020
    decision 5), and the result carries it. ``velocity_override(t, v)``, for verification, fills ``v`` at each
    solve in place of the force balance.

    ``persistent_integrator`` keeps one integrator across a force balance's strides instead of a fresh one per
    stride: its BDF history and order carry over the change of ``v`` between strides, and its error control
    meets the kink this puts in the species' rate. A solver option, off by default; refused with a moving
    membrane, whose mesh moves change the unknowns' meaning between strides.

    ``tolerance_scaling`` (ADR 022): ``"species"`` gives each species and region variable an absolute tolerance
    from its own running maximum and weighs them equally in the error norm (`backend/tolerances.py`);
    ``"scalar"`` keeps ``rtol`` and ``atol`` as given for every unknown. ``tolerance_scales`` carries the running
    maxima across calls (a restart after a remesh); the caller reads them for its summary.

    ``step_guard`` (vcell-fenics ADR 030) is a moving cell's time-step guard, carried across calls (a restart after a
    remesh) so its remembered stiffness bound survives; unguarded if None, as the stride was before ADR 030 (the
    runner always passes one). Other routes ignore it."""

    validate_or_raise(md)
    if persistent_integrator and motion_membrane is not None:
        raise ValueError(
            f"persistent_integrator with a moving membrane {motion_membrane!r}: each mesh move remaps the species, "
            f"so the integrator's history would describe another mesh; it restarts every stride"
        )
    template_eqs = [eq for eq in md.equations if isinstance(eq, TemplateEquation)]
    t9 = next((eq for eq in template_eqs if eq.template == CELL_FORCE_BALANCE), None)
    member: str | None = None
    cell_scope = None  # a moving cell (ADR 023; ADR 024): its member, membrane, kind and species
    if t9 is not None:
        if motion_membrane is not None:  # one cell moving, with or without species (ADR 024 decision 1)
            from vcell_fenics.backend.moving_cell import moving_cell_scope

            _check_stride_ends(stride_ends, t_final)
            cell_scope = moving_cell_scope(md, geometry, motion_membrane)
            member = cell_scope.member
        else:
            from vcell_fenics.backend.cell_force_balance import member_species

            member, _ = member_species(md, geometry)
            _check_stride_ends(stride_ends, t_final)
            if t_start != 0.0 or initial is not None or pending_move is not None or stop_for_remesh:
                raise NotImplementedError(
                    "a cell force balance runs from t = 0 on a fixed partition: no restart, pending move or remesh stop"
                )
        ends = [t_start, *stride_ends]
        missed = [
            t
            for t in output_times
            if t >= t_start - 1.0e-12 * max(1.0, abs(t_start))
            and not any(abs(t - e) <= 1.0e-12 * max(1.0, abs(e)) for e in ends)
        ]
        if on_output is not None and missed:
            raise ValueError(
                f"output times {missed} are not stride ends: a force balance records only at a stride's end"
            )
        if cell_scope is not None and not cell_scope.species:  # no species: no state, integrator or mass forms
            return _move_a_cell_alone(
                md,
                geometry,
                cell_scope,
                t_start=t_start,
                stride_ends=stride_ends,
                output_times=output_times,
                on_output=on_output,
                on_progress=on_progress,
                pending_move=_half_move(pending_move, geometry.parent_mesh.geometry.dim),
                stop_for_remesh=stop_for_remesh,
                renew_membrane=renew_membrane,
                fresh=initial is not None or pending_move is not None or t_start > 0.0,
                velocity_override=velocity_override,
                step_guard=step_guard,
            )
        template_eqs = [eq for eq in template_eqs if eq is not t9]
    elif velocity_override is not None:
        raise ValueError("velocity_override fills a cell force balance's velocity; this model has none")
    kind_of = {sd.name: sd.kind for sd in md.subdomains}
    region_eqs = [eq for eq in template_eqs if eq.template == "region_ode"]
    field_eqs = [as_field_equation(eq, kind_of[eq.subdomain]) for eq in template_eqs if eq.template != "region_ode"]
    for eq in field_eqs:
        _refuse_lab_frame_advection(eq)
        if eq.subdomain not in geometry.compartments and eq.subdomain not in geometry.membranes:
            raise NotImplementedError(
                f"species {eq.variable!r} lives on {eq.subdomain!r}, which geometry {geometry.name!r} does not realize "
                f"(compartments {sorted(geometry.compartments)}, membranes {sorted(geometry.membranes)})"
            )
    for eq in region_eqs:
        if eq.subdomain not in geometry.compartments and eq.subdomain not in geometry.membranes:
            raise NotImplementedError(
                f"region variable {eq.variable!r} lives on {eq.subdomain!r}, which is not realized"
            )
        pieces = connected_region_count(geometry.mesh_of(eq.subdomain))
        if pieces > 1:
            raise NotImplementedError(
                f"region variable {eq.variable!r} lives on {eq.subdomain!r}, realized as {pieces} disconnected "
                "regions; one value per region (per-region instancing) is not supported yet (#196)"
            )
    for bc in md.boundary_conditions:
        if isinstance(bc, BCInterfaceValueEquality):
            raise NotImplementedError("the interface value-equality constraint (u = k·u_adjacent) is not supported")
    if motion_membrane is not None:
        _refuse_on_a_moving_partition(geometry, motion_membrane, template_eqs, region_eqs, stride_ends, t_final)

    parent = geometry.parent_mesh
    tdim = parent.topology.dim
    parent.topology.create_connectivity(tdim - 1, tdim)
    cells = ufl.Measure("dx", domain=parent, subdomain_data=geometry.cell_tags)
    facets = ufl.Measure("dS", domain=parent, subdomain_data=geometry.facet_tags, metadata={"quadrature_degree": 4})
    box = ufl.Measure("ds", domain=parent, subdomain_data=geometry.facet_tags)

    # sim.t on the parent and on each membrane mesh (a Constant belongs to one mesh), set to each stage time
    time = fem.Constant(parent, PETSc.ScalarType(0.0))  # type: ignore[operator]
    # `region_size(...)` binds each subdomain's measure as a Constant per mesh; on a moving partition the
    # constants are re-measured after every move, so a stride reads the sizes of the mesh it integrates on
    params = _param_symbols(md, parent, geometry.sizes, time)
    ctx = CompileContext(parent, {"geom.x": ufl.SpatialCoordinate(parent), **params})
    membrane_times = {
        name: fem.Constant(m.mesh, PETSc.ScalarType(0.0))  # type: ignore[operator]
        for name, m in geometry.membranes.items()
    }
    surface_ctx = {
        name: CompileContext(
            m.mesh,
            {
                "geom.x": ufl.SpatialCoordinate(m.mesh),
                **_param_symbols(md, m.mesh, geometry.sizes, membrane_times[name]),
            },
        )
        for name, m in geometry.membranes.items()
    }
    size_constants = [
        (name, symbols[region_size_symbol(name)])
        for symbols in (params, *(c.symbols for c in surface_ctx.values()))
        for name in geometry.sizes
    ]

    def remeasure_sizes() -> None:
        """Each subdomain's measure on the mesh as it is now, into `geometry.sizes` and every bound Constant."""
        geometry.sizes |= _measures(geometry, {name: m.facet_tag for name, m in geometry.membranes.items()})
        for name, constant in size_constants:
            constant.value = geometry.sizes[name]

    # --- the blocks: P1 blocks for the species, then one Real per region variable. With membrane species the
    # Newton is matrix-free and assembles the residual once per Krylov iteration, a cost that grows with the
    # number of blocks: so one block per subdomain there, a component per species. Otherwise the Jacobian is
    # assembled exactly, and one scalar block per species keeps it sparse (a subdomain's species that never
    # meet have no block between them, where a vector block would couple every pair at every node).
    matrix_free = any(eq.subdomain in geometry.membranes for eq in field_eqs)
    members = {
        sub: [eq for eq in field_eqs if eq.subdomain == sub] for sub in dict.fromkeys(e.subdomain for e in field_eqs)
    }
    groups = list(members.values()) if matrix_free else [[eq] for eq in field_eqs]

    def field_space(group: list[TemplateEquation]) -> fem.FunctionSpace:
        n = len(group)
        element = ("Lagrange", 1, (n,)) if n > 1 else ("Lagrange", 1)
        return fem.functionspace(geometry.mesh_of(group[0].subdomain), element)

    spaces = [field_space(group) for group in groups]
    real = scifem.create_real_functionspace(parent)
    spaces += [real] * len(region_eqs)
    n_fields = len(groups)
    n_blocks = len(spaces)
    all_eqs = [*field_eqs, *region_eqs]
    names = [eq.variable for eq in all_eqs]
    states = [fem.Function(V) for V in spaces]
    rates = [fem.Function(V) for V in spaces]
    tests = [ufl.TestFunction(V) for V in spaces]
    trials = [ufl.TrialFunction(V) for V in spaces]
    sizes = [V.dofmap.index_map.size_local * V.dofmap.index_map_bs for V in spaces]
    offsets = [0]
    for size in sizes:
        offsets.append(offsets[-1] + size)
    subdomain_of = {eq.variable: eq.subdomain for eq in all_eqs}
    block_sub = [*(group[0].subdomain for group in groups), *(eq.subdomain for eq in region_eqs)]
    where: dict[str, tuple[int, int | None]] = {}  # a variable's block, and its component (None: the block is it)
    for blk, group in enumerate(groups):
        for j, eq in enumerate(group):
            where[eq.variable] = (blk, j if len(group) > 1 else None)
    for r, eq in enumerate(region_eqs):
        where[eq.variable] = (n_fields + r, None)

    def part(functions: Sequence[UflExpr], name: str) -> UflExpr:
        blk, j = where[name]
        return functions[blk] if j is None else functions[blk][j]

    region_value = {eq.variable: states[n_fields + r] for r, eq in enumerate(region_eqs)}
    region_on_facet = {name: u("+") for name, u in region_value.items()}

    chi = {
        name: _indicator(parent, geometry.cell_tags, part_.region_tag) for name, part_ in geometry.compartments.items()
    }

    # Each variable by name: a scalar P1 view of its block's component (a copy), or its Real.
    views = _Views(names, where, spaces, n_fields)
    # A cell force balance (ADR 021 decision 8): assembled on the member compartment's own mesh, reading the
    # member's species as they are (the states), so its velocity and the species share one mesh. On a moving cell
    # its semi-implicit tension takes each solve's half-move (ADR 023 decision 4).
    balance = None
    velocity: fem.Function | None = None
    if t9 is not None:
        from vcell_fenics.backend.cell_force_balance import assemble_cell_force_balance, build_members_mesh

        carried = {eq.variable: part(states, eq.variable) for eq in members.get(cast(str, member), [])}
        balance = assemble_cell_force_balance(
            md,
            geometry,
            prebuilt=build_members_mesh(md, geometry),
            fields=carried,
            semi_implicit_dt=1.0 if cell_scope is not None and cell_scope.tension else None,
        )
        velocity = balance.velocity

    motion = None
    w_cell: fem.Function | None = None  # a moving cell's mesh velocity for its species (ADR 024 decision 3)
    stride_w: fem.Function | None = None  # a prescribed front's, set per stride (ADR 027 decision 2)
    stride_v: fem.Function | None = None
    stride_w_membrane: fem.Function | None = None
    if motion_membrane is not None:
        from vcell_fenics.backend.moving_cell import NODE_MOTION_3D
        from vcell_fenics.backend.moving_partition import MovingPartition

        # the front reads the traces of the species beside the moving membrane only: a static subvolume's species
        # (a nucleus inside the moving cell, ADR 025 decision 1) has no nodes on it to trace
        beside = {geometry.membranes[motion_membrane].inside, geometry.membranes[motion_membrane].outside}
        bulk_species = [
            eq.variable for eq in field_eqs if eq.subdomain in geometry.compartments and eq.subdomain in beside
        ]
        if cell_scope is not None:
            assert balance is not None and velocity is not None and t9 is not None
            motion = MovingPartition(
                md,
                geometry,
                motion_membrane,
                traces={name: views.function(name) for name in bulk_species},
                vector_traces={t9.variable: velocity},
                velocity=f"trace({t9.variable})" if cell_scope.kind == "material" else None,
                node_motion=NODE_MOTION_3D,
            )
            size_constants += balance.size_constants
            w_cell = fem.Function(motion.parent_velocity.function_space, name="w_cell")
        else:
            motion = MovingPartition(
                md, geometry, motion_membrane, traces={name: views.function(name) for name in bulk_species}
            )
            # 3D: a driver whose remesh renews the moving membrane (``renew_membrane``, ADR 028 increment 2b) is
            # asked for a remesh when it degrades; any other stops by name (`MembraneDegraded`), as in increment 1
            motion.remesh_membrane = stop_for_remesh and renew_membrane
            # a prescribed front's stride velocities (ADR 027 decision 2), read by the forms in place of the
            # motion's own, which each `prepare` overwrites: the bulk's mesh velocity, the membrane's material velocity
            # and its slid nodes' velocity, each over the stride's whole displacement
            stride_w = fem.Function(motion.parent_velocity.function_space, name="w_stride")
            stride_v = fem.Function(motion.membrane_velocity.function_space, name="v_stride")
            stride_w_membrane = fem.Function(motion.membrane_mesh_velocity.function_space, name="w_membrane_stride")
        size_constants += motion.size_constants

    def trace(compartment: str, f: UflExpr) -> UflExpr:
        return f("+") * chi[compartment]("+") + f("-") * chi[compartment]("-")

    def bulk_ctx(compartment: str) -> CompileContext:
        """A compartment's own species (the states) and every region variable, beside the parameters; on a
        force balance's member, its velocity too (lagged: a coefficient, held over a stride)."""
        own_species = {eq.variable: part(states, eq.variable) for eq in members.get(compartment, [])}
        carrier = {cast(TemplateEquation, t9).variable: velocity} if compartment == member else {}
        return CompileContext(parent, {**ctx.symbols, **region_value, **own_species, **carrier})

    def membrane_ctx(membrane: str) -> CompileContext:
        """On a membrane's dS: both sides' species by their traces, its own species, every region variable."""
        m = geometry.membranes[membrane]
        symbols: dict[str, UflExpr] = {**ctx.symbols, **region_on_facet}
        for side in (m.inside, m.outside):
            if side in geometry.compartments:
                symbols |= {eq.variable: trace(side, part(states, eq.variable)) for eq in members.get(side, [])}
        symbols |= {eq.variable: part(states, eq.variable)("+") for eq in members.get(membrane, [])}
        return CompileContext(parent, symbols)

    # A block form integrates over ONE domain. So the residual is two blocked forms, assembled and summed:
    # `residual` on the parent (every bulk and region term, and every term on a membrane's dS) and `own` on a
    # membrane block's own mesh (its species' mass, surface diffusion and drift). A block with no terms in one
    # of them gets a structural zero there, so the two blocked vectors line up.
    zero = fem.Constant(parent, PETSc.ScalarType(0.0))  # type: ignore[operator]
    residual: list[UflExpr | None] = [None] * n_blocks
    own: dict[int, UflExpr] = {}

    def add(blk: int, form: UflExpr) -> None:
        current = residual[blk]
        residual[blk] = form if current is None else current + form

    signed: list[DiffusionCoefficient] = []  # diffusions that read a species, checked for sign (ADR 021 d4)
    for eq in field_eqs:
        blk, _ = where[eq.variable]
        w, u, rate = part(tests, eq.variable), part(states, eq.variable), part(rates, eq.variable)
        # The transport slots read the species (ADR 021 decision 2): a compartment's own species and the region
        # variables, or on a membrane its own species (the forms on its own mesh, where no region Real lives).
        # The Jacobian is `ufl.derivative` of the residual, so a coefficient that reads a species enters it.
        if eq.subdomain in geometry.compartments:
            dx = cells(geometry.compartments[eq.subdomain].region_tag)
            local = bulk_ctx(eq.subdomain)
        else:
            dx = ufl.Measure("dx", domain=geometry.membranes[eq.subdomain].mesh)
            on_membrane = surface_ctx[eq.subdomain]
            membrane_species = {e.variable: part(states, e.variable) for e in members.get(eq.subdomain, [])}
            elsewhere = frozenset(names) - membrane_species.keys()
            for slot in TRANSPORT_SLOTS & eq.terms.keys():
                if reads(parse(eq.terms[slot]), elsewhere):
                    raise NotImplementedError(
                        f"the {slot} of membrane species {eq.variable!r} reads a bulk species or a region variable; "
                        f"a membrane's transport is assembled on its own mesh, where only its own species are "
                        f"bound (ADR 021 decision 2)"
                    )
            local = CompileContext(on_membrane.mesh, {**on_membrane.symbols, **membrane_species})
        form = rate * w * dx
        if "diffusion" in eq.terms:
            d = compile_expression(parse(eq.terms["diffusion"]), local)
            form += d * ufl.dot(ufl.grad(u), ufl.grad(w)) * dx
            if reads(parse(eq.terms["diffusion"]), frozenset(names)):
                signed.append(DiffusionCoefficient(eq.variable, d, geometry.mesh_of(eq.subdomain)))
        drift = (
            compile_expression(parse(eq.terms["relative_advection"]), local)
            if "relative_advection" in eq.terms
            else None
        )
        if velocity is not None and eq.subdomain == member:
            # riding the force balance's velocity (ADR 020 decision 2): the material's velocity plus the drift,
            # relative to the mesh (at rest), integrated by parts, so ∫u is conserved by the transport and the
            # natural condition is zero total flux relative to the cell's boundary
            carrier = velocity if drift is None else velocity + drift
            if w_cell is not None:  # on a moving cell, relative to its moving mesh (ADR 024 decision 3)
                carrier = carrier - w_cell
            form += -u * ufl.dot(carrier, ufl.grad(w)) * dx
        elif motion is not None and eq.subdomain in geometry.compartments:
            # material at rest, on a moving mesh (ADR 014 decision 3): the carrier (the drift, 0 by default)
            # relative to the mesh, integrated by parts, so the natural flux is total and relative to the
            # moving membrane; the mass across a mesh move is carried by the moments (ADR 015)
            carrier = drift if drift is not None else ufl.as_vector([0.0] * parent.geometry.dim)
            mesh_w = stride_w if stride_w is not None else motion.parent_velocity
            form += -u * ufl.dot(carrier - mesh_w, ufl.grad(w)) * dx
        elif motion is not None and eq.subdomain == motion_membrane:
            # riding the membrane's material (decision 1) on nodes that slide along it (decision 4); a prescribed
            # front's over the stride's whole move (ADR 027 decision 2)
            material = stride_v if stride_v is not None else motion.membrane_velocity
            nodes_w = stride_w_membrane if stride_w_membrane is not None else motion.membrane_mesh_velocity
            carrier_m = material if drift is None else material + drift
            form += -u * ufl.dot(carrier_m - nodes_w, ufl.grad(w)) * dx
        elif drift is not None:  # drift relative to the (fixed) mesh
            form += ufl.dot(drift, ufl.grad(u)) * w * dx
        if eq.subdomain in geometry.compartments:
            if "source" in eq.terms:
                form += -compile_expression(parse(eq.terms["source"]), bulk_ctx(eq.subdomain)) * w * dx
            add(blk, form)
            continue
        own[blk] = own[blk] + form if blk in own else form
        dS = facets(geometry.membranes[eq.subdomain].facet_tag)
        add(blk, zero * w("+") * dS)
        if "source" in eq.terms:  # a membrane reaction reads both sides' traces: on the parent's dS
            add(blk, -compile_expression(parse(eq.terms["source"]), membrane_ctx(eq.subdomain)) * w("+") * dS)

    for r, eq in enumerate(region_eqs):
        blk = n_fields + r
        w = tests[blk]
        if eq.subdomain in geometry.compartments:
            measure = cells(geometry.compartments[eq.subdomain].region_tag)
            here, rate_here, rate_ctx = w, rates[blk], bulk_ctx(eq.subdomain)
        else:
            measure = facets(geometry.membranes[eq.subdomain].facet_tag)
            here, rate_here, rate_ctx = w("+"), rates[blk]("+"), membrane_ctx(eq.subdomain)
        form = rate_here * here * measure
        for slot in ("uniform_rate", "region_rate"):
            if slot in eq.terms:
                form += -compile_expression(parse(eq.terms[slot]), rate_ctx) * here * measure
        add(blk, form)

    # --- boundary conditions: membrane fluxes into their own side, box-face values and fluxes ------------
    face_names = _FACE_NAMES_3D if tdim == 3 else _FACE_NAMES_2D
    for bc in md.boundary_conditions:
        if not isinstance(bc, (BCInterfaceFlux, BCNeumann, BCDirichlet)) or bc.variable not in where:
            continue
        blk, _ = where[bc.variable]
        home = subdomain_of[bc.variable]
        w = part(tests, bc.variable)
        if bc.boundary in geometry.membranes and not isinstance(bc, BCDirichlet):
            m = geometry.membranes[bc.boundary]
            dS = facets(m.facet_tag)
            flux = compile_expression(parse(bc.expression), membrane_ctx(m.name))  # D∇u·n = flux INTO u's side
            if blk >= n_fields or home == m.name:  # a region variable's (or a membrane quantity's) own balance
                add(blk, -flux * w("+") * dS)
            elif home in (m.inside, m.outside):
                add(blk, -flux * trace(home, w) * dS)
            else:
                raise NotImplementedError(
                    f"flux BC on {bc.variable!r} at membrane {m.name!r}: {home!r} is not beside that membrane "
                    f"({m.inside!r} | {m.outside!r})"
                )
        elif bc.boundary in face_names and home in geometry.compartments and blk < n_fields:
            compartment = geometry.compartments[home]
            if bc.boundary not in compartment.faces:
                continue  # VCell's per-face boilerplate for a compartment that does not reach this face
            ds = box(compartment.faces[bc.boundary])
            value = compile_expression(parse(bc.expression), bulk_ctx(home))
            if isinstance(bc, BCDirichlet):  # a held value, weakly: β ∮ (u − g) w
                add(blk, _RESERVOIR_PENALTY * (part(states, bc.variable) - value) * w * ds)
            else:
                add(blk, -value * w * ds)
        elif bc.boundary in face_names and home in geometry.membranes:
            continue  # a membrane's edge on the box: VCell's per-face values for membrane species, no-flux here
        else:
            raise NotImplementedError(
                f"{type(bc).__name__} on {bc.variable!r} at {bc.boundary!r}: the multi-compartment solver applies "
                f"membrane fluxes ({sorted(geometry.membranes)}) and box-face values/fluxes ({list(face_names)})"
            )
    parent_forms = [form for form in residual if form is not None]
    assert len(parent_forms) == n_blocks  # every block has its mass (or a structural zero) on the parent

    # --- the Jacobian (exact but for DOLFINx's zero bulk × membrane-species block on dS) -----------------
    shift = fem.Constant(parent, PETSc.ScalarType(0.0))  # type: ignore[operator]
    shift_surface = {
        name: fem.Constant(m.mesh, PETSc.ScalarType(0.0))  # type: ignore[operator]
        for name, m in geometry.membranes.items()
    }

    def home_cells(blk: int) -> ufl.Measure:
        """Where a bulk block (or a region variable) lives on the parent: its compartment's cells, not the
        whole parent — its test function is defined only there."""
        sub = block_sub[blk]
        if sub in geometry.compartments:
            return cast(ufl.Measure, cells(geometry.compartments[sub].region_tag))
        return cast(ufl.Measure, ufl.dx(domain=parent))  # a Real on a membrane: one value, any cell

    def structural_diagonal(blk: int, on_parent: bool) -> UflExpr:
        """A zero diagonal block (DOLFINx places a row and a column by their blocks): on the parent a membrane
        block's is on its dS, elsewhere any block's on its home cells."""
        if on_parent and blk < n_fields and block_sub[blk] in geometry.membranes:
            dS = facets(geometry.membranes[block_sub[blk]].facet_tag)
            return zero * ufl.inner(trials[blk]("+"), tests[blk]("+")) * dS
        return zero * ufl.inner(trials[blk], tests[blk]) * home_cells(blk)

    def blocks_of(forms: Sequence[UflExpr], on_parent: bool) -> list[list[UflExpr | None]]:
        rows: list[list[UflExpr | None]] = []
        for i in range(n_blocks):
            row: list[UflExpr | None] = []
            for j in range(n_blocks):
                on_membrane = j < n_fields and block_sub[j] in geometry.membranes
                sigma = shift_surface[block_sub[j]] if on_membrane else shift
                # each part expanded on its own (ufl.derivative is lazy: an unrelated block is empty only once
                # expanded), or its zero integrals reach DOLFINx, compiled against the wrong mesh
                parts = [expand_derivatives(ufl.derivative(forms[i], v)) for v in (rates[j], states[j])]
                d_rate, d_state = (None if p.empty() else p for p in parts)
                if d_rate is not None and d_state is not None:
                    row.append(sigma * d_rate + d_state)
                elif d_rate is not None:
                    row.append(sigma * d_rate)
                else:
                    row.append(d_state)
            if row[i] is None:  # every row and column needs a block (a decoupled species' column is empty)
                row[i] = structural_diagonal(i, on_parent)
            rows.append(row)
        return rows

    emaps = geometry.entity_maps()
    residual_form = fem.form(parent_forms, entity_maps=emaps)
    jacobian_form = fem.form(cast(Any, blocks_of(parent_forms, True)), entity_maps=emaps)  # None: a zero block
    own_residual_form = own_jacobian_form = None
    if own:
        own_forms = [own.get(k, _zero_like(zero, tests[k]) * home_cells(k)) for k in range(n_blocks)]
        own_residual_form = fem.form(own_forms, entity_maps=emaps)
        own_jacobian_form = fem.form(cast(Any, blocks_of(own_forms, False)), entity_maps=emaps)

    # The matrices are made once (their sparsity is fixed) and assembled into in place: making one is a
    # sparsity build, which cost as much as the assembly itself when done per Jacobian evaluation.
    parent_matrix: PETSc.Mat = petsc.create_matrix(jacobian_form, kind="mpi")
    own_matrix: PETSc.Mat | None = petsc.create_matrix(own_jacobian_form, kind="mpi") if own_jacobian_form else None

    def assemble_jacobian(into: PETSc.Mat) -> None:
        """The Jacobian into ``into``, whose sparsity holds both groups'."""
        parent_matrix.zeroEntries()
        petsc.assemble_matrix(parent_matrix, jacobian_form)  # type: ignore[arg-type]  # singledispatch: the Mat overload
        parent_matrix.assemble()
        into.zeroEntries()
        into.axpy(1.0, parent_matrix, structure=PETSc.Mat.Structure.SUBSET_NONZERO_PATTERN)  # type: ignore[arg-type]
        if own_matrix is not None and own_jacobian_form is not None:
            own_matrix.zeroEntries()
            petsc.assemble_matrix(own_matrix, own_jacobian_form)  # type: ignore[arg-type]  # singledispatch: the Mat overload
            own_matrix.assemble()
            into.axpy(1.0, own_matrix, structure=PETSc.Mat.Structure.SUBSET_NONZERO_PATTERN)  # type: ignore[arg-type]
        into.assemble()

    for blk, group in enumerate(groups):
        ic_ctx = ctx if block_sub[blk] in geometry.compartments else surface_ctx[block_sub[blk]]
        if len(group) > 1:
            _interpolate_component_ics(states[blk], group, ic_ctx)
        else:
            _interpolate_ic(states[blk], group[0], ic_ctx)
    for r, eq in enumerate(region_eqs):
        states[n_fields + r].x.array[:] = _region_initial(eq, geometry, ctx, cells, facets)
    if initial is not None:  # a restart after a remesh: each species' transferred field, into its block
        for name in names:
            block, component = where[name]
            if block >= n_fields:
                continue
            given = initial[name].x.array
            if component is None:
                states[block].x.array[:] = given
            else:
                states[block].x.array[views._scalar[name][1]] = given
            states[block].x.scatter_forward()

    def scatter(x: PETSc.Vec, targets: Sequence[fem.Function]) -> None:
        for k, target in enumerate(targets):
            target.x.array[: sizes[k]] = x.array_r[offsets[k] : offsets[k + 1]]
            target.x.scatter_forward()  # ghosts too: a partition-boundary cell reads them

    def set_time(t: float) -> None:
        time.value = t
        for constant in membrane_times.values():
            constant.value = t

    def assemble_residual(state: PETSc.Vec, rate: PETSc.Vec, out: PETSc.Vec) -> None:
        scatter(state, states)
        scatter(rate, rates)
        b = _accumulate_ghosts(petsc.assemble_vector(residual_form, kind="mpi"))
        if own_residual_form is not None:
            own_b = _accumulate_ghosts(petsc.assemble_vector(own_residual_form, kind="mpi"))
            b.axpy(1.0, own_b)
            own_b.destroy()
        b.copy(out)
        b.destroy()

    def evaluate_residual(_ts: PETSc.TS, t: float, x: PETSc.Vec, x_dot: PETSc.Vec, result: PETSc.Vec) -> None:
        set_time(t)
        assemble_residual(x, x_dot, result)

    state_vec = petsc.create_vector(spaces, kind="mpi")
    for k, state in enumerate(states):
        state_vec.array[offsets[k] : offsets[k + 1]] = state.x.array[: sizes[k]]
    # ADR 022: each species' entries in the state vector, for its own tolerances. A block of `bs` species holds
    # them interleaved by node; a region variable's Real is one entry, on its owning rank.
    layout = blocked_layout(
        [
            (offsets[k], sizes[k], spaces[k].dofmap.index_map_bs, names_k)
            for k, names_k in enumerate(
                [*([eq.variable for eq in g] for g in groups), *([eq.variable] for eq in region_eqs)]
            )
        ]
    )
    tolerances = ToleranceControl(
        state_vec, layout, rtol=rtol, atol=atol, scaling=tolerance_scaling, scales=tolerance_scales
    )

    def at_state(t: float, x: PETSc.Vec) -> None:
        set_time(t)
        scatter(x, states)

    sign_check = DiffusionSignCheck(signed, refresh=at_state)

    def solve(ts: PETSc.TS) -> None:
        """`ts.solve`, with a diffusion that lost its sign named (ADR 021 decision 4)."""
        try:
            ts.solve(state_vec)
        except PETSc.Error as original:
            if (stopped := raised_by(original)) is not None:
                raise stopped from original
            if (reason := sign_check.explain(ts)) is not None:  # Newton's iterate crossed zero first
                raise DiffusionSignError(reason) from original
            raise

    shift.value = 1.0
    for constant in shift_surface.values():
        constant.value = 1.0
    # the preconditioner holds the union of both groups' sparsity (off-diagonal blocks too); each matrix is
    # assembled once first, so its sparsity is the full one (DOLFINx inserts every element entry)
    petsc.assemble_matrix(parent_matrix, jacobian_form)  # type: ignore[arg-type]  # singledispatch: the Mat overload
    parent_matrix.assemble()
    precond = parent_matrix.duplicate(copy=True)
    if own_matrix is not None:
        petsc.assemble_matrix(own_matrix, own_jacobian_form)  # type: ignore[arg-type]  # singledispatch: the Mat overload
        own_matrix.assemble()
        precond.axpy(1.0, own_matrix, structure=PETSc.Mat.Structure.DIFFERENT_NONZERO_PATTERN)  # type: ignore[arg-type]
    assemble_jacobian(precond)

    mf: _MatrixFreeShiftedJacobian | None = None
    operator = precond
    if matrix_free:
        mf = _MatrixFreeShiftedJacobian(assemble_residual, state_vec)
        vec_sizes = state_vec.getSizes()
        operator = PETSc.Mat().createPython((vec_sizes, vec_sizes), comm=parent.comm)  # type: ignore[arg-type]
        operator.setPythonContext(mf)
        operator.setUp()

    def evaluate_jacobian(
        _ts: PETSc.TS, t: float, x: PETSc.Vec, x_dot: PETSc.Vec, sigma: float, _mat: PETSc.Mat, pre: PETSc.Mat
    ) -> None:
        set_time(t)
        if mf is not None:
            mf.set_base(x, x_dot, sigma)
        scatter(x, states)
        shift.value = sigma
        for constant in shift_surface.values():
            constant.value = sigma
        assemble_jacobian(pre)

    def make_ts(t_start: float, t_end: float, dt: float) -> PETSc.TS:
        ts = PETSc.TS().create(parent.comm)
        ts.setProblemType(PETSc.TS.ProblemType.NONLINEAR)  # type: ignore[arg-type]
        ts.setType("bdf")
        ts.setIFunction(evaluate_residual, state_vec.duplicate())
        ts.setIJacobian(evaluate_jacobian, operator, precond)
        ts.setTime(t_start)
        ts.setTimeStep(dt)
        ts.setMaxTime(t_end)
        ts.setExactFinalTime(PETSc.TS.ExactFinalTime.MATCHSTEP)  # type: ignore[arg-type]
        tolerances.attach(ts)
        sign_check.attach(ts)  # before any output monitor, so a state whose diffusion went negative is not recorded
        ts.setMaxSNESFailures(-1)
        snes = ts.getSNES()
        snes.setUseEW(False)
        snes.getKSP().setType(ksp_type)
        snes.getKSP().setTolerances(rtol=KSP_RTOL)  # not PETSc's 1e-5: each step's residual is a mass error
        set_preconditioner(snes.getKSP(), pc_type)  # ILU → block-Jacobi/ILU(0) under MPI
        ts.setFromOptions()
        return ts

    if motion is not None or balance is not None:
        # Strides: a moving membrane, a cell force balance's velocity, or both (a moving cell, ADR 024, whose
        # strides are `moving_cell.stride_moving_cell`'s: below, after the shared pieces).
        # A moving membrane (ADR 015): each stride moves the mesh by half a stride, integrates the whole stride on
        # that midpoint mesh with a fresh integrator (so the BDF history never spans a move), then moves the
        # other half. Each move carries every species' nodal moments ∫φᵢu exactly, M⁺u⁺ = M⁻u⁻ with the mass
        # matrices on the mesh after and before it: the material is carried with the mesh by the move and
        # transported back relative to the mesh by the stride, and each species' total is kept exactly.
        # One mass matrix per mesh and block size, shared by the species on it, assembled once per move: the
        # mesh does not change between moves, so the matrix after one move is the one before the next.
        # A force balance's velocity (ADR 021 decisions 1 and 8): solved from the species before each stride and
        # held over it, so each stride's integrator sees a fixed operator; a fresh one per stride keeps the BDF
        # history from spanning a change of velocity.
        mass_key = [(id(V.mesh), V.dofmap.index_map_bs) for V in spaces[:n_fields]]
        mass_forms: dict[tuple[int, int], fem.Form] = {}
        for key, V in zip(mass_key, spaces[:n_fields], strict=True):
            if motion is not None and key not in mass_forms:
                mass_forms[key] = fem.form(ufl.inner(ufl.TrialFunction(V), ufl.TestFunction(V)) * ufl.dx)

        def assemble_masses() -> dict[tuple[int, int], PETSc.Mat]:
            matrices: dict[tuple[int, int], PETSc.Mat] = {}
            for key, form in mass_forms.items():
                matrix: PETSc.Mat = petsc.assemble_matrix(form)
                matrix.assemble()
                matrices[key] = matrix
            return matrices

        masses = assemble_masses()  # on the mesh as it is now

        def carry(apply: Callable[[], None]) -> None:
            """Make a mesh move (``apply``), carrying every species' nodal moments through it."""
            nonlocal masses
            scatter(state_vec, states)
            views.of(states)  # the bulk fields the front's velocity reads, as traces
            moments = []
            for k in range(n_fields):  # each node's moment on the mesh before the move
                b = masses[mass_key[k]].createVecLeft()
                masses[mass_key[k]].mult(states[k].x.petsc_vec, b)
                moments.append(b)
            try:
                apply()
            except Exception:  # undone (or a stop): the moments are not needed
                for b in moments:
                    b.destroy()
                raise
            for mass in masses.values():
                mass.destroy()
            masses = assemble_masses()
            for k, b in enumerate(moments):  # the same moments on the moved mesh
                # A mass matrix is well conditioned at any mesh size, so CG with a diagonal preconditioner
                # converges in a few tens of iterations; solved tightly, since each total is kept to the
                # residual. A fresh KSP per solve: a reused one once returned a wrong (doubled) membrane total
                # in the ADR 015 spike, not yet explained (ADR 015, "Not decided here").
                ksp = PETSc.KSP().create(parent.comm)
                ksp.setOperators(masses[mass_key[k]])
                ksp.setType("cg")
                ksp.getPC().setType("jacobi")
                ksp.setTolerances(rtol=1.0e-14, atol=1.0e-300, max_it=1000)
                ksp.setInitialGuessNonzero(True)  # the values before the move
                ksp.solve(b, states[k].x.petsc_vec)
                check_ksp(ksp, states[k].x.petsc_vec, "carrying the moments through a mesh move")
                states[k].x.scatter_forward()
                ksp.destroy()
                b.destroy()
            for k in range(n_fields):
                state_vec.array[offsets[k] : offsets[k + 1]] = states[k].x.array[: sizes[k]]

        def move(t_move: float, length: float, t_front: float | None = None, given: PendingMove | None = None) -> None:
            assert motion is not None
            if given is not None:  # a pending move as the stride prepared it (ADR 028 A1 (a′))
                carry(lambda: motion.advance_given(given))
            else:
                carry(lambda: motion.advance(t_move, length, t_front=t_front))
            remeasure_sizes()

        from vcell_fenics.backend.discrete import MeshTangled
        from vcell_fenics.backend.moving_partition import FrontCannotAdvance, PendingMove

        solved = False  # the velocity is the one solved from the species as they are now

        def solve_velocity(t_now: float) -> None:
            nonlocal solved
            assert balance is not None and velocity is not None
            scatter(state_vec, states)  # the force balance reads the species through the states
            if velocity_override is not None:
                velocity_override(t_now, velocity)
            else:
                balance.solve(t_now)
            solved = True

        def output_fields(t_now: float) -> dict[str, fem.Function]:
            """Every variable at ``t_now``; with a force balance, the velocity solved from these species (ADR 020
            decision 5): it carries the next stride, which reuses it."""
            scatter(state_vec, states)
            fields = views.of(states)
            if balance is not None:
                solve_velocity(t_now)
                fields[cast(TemplateEquation, t9).variable] = cast(fem.Function, velocity)
            return fields

        steps, strides, t = 0, 0, t_start
        dt = dt_initial if dt_initial is not None else (stride_ends[0] - t_start) / 10.0
        recorded = sorted(output_times) if on_output is not None else []
        if on_output is not None and recorded and t_start <= 0.0 and recorded[0] <= 0.0 and cell_scope is None:
            on_output(0.0, output_fields(0.0))
        fresh = initial is not None  # a geometry just remeshed: its first move must succeed

        def moved(t_move: float, length: float, t_front: float | None = None, given: PendingMove | None = None) -> bool:
            """Make a half-move ending at ``t_move``, its front reading `sim.t` at ``t_front``; False if the mesh needs
            a remesh first (it has degraded, or the move would have tangled it and was undone) and the caller should
            stop for one. Without a moving membrane, nothing."""
            nonlocal fresh
            if motion is None:
                return True
            if stop_for_remesh and not fresh and motion.degraded():
                return False
            try:
                move(t_move, length, t_front, given)
            except MeshTangled as error:
                if fresh:
                    from vcell_fenics.backend.moving_cell import cannot_advance

                    raise FrontCannotAdvance(cannot_advance(str(motion_membrane), t_move, error)) from error
                if not stop_for_remesh:
                    raise
                from vcell_fenics.backend.moving_partition import record_trigger

                record_trigger("a move that would have tangled the mesh, undone")
                return False
            fresh = False
            return True

        def at_output(time_now: float) -> bool:
            return any(abs(time_now - r) <= 1.0e-12 * max(1.0, abs(r)) for r in recorded)

        needs_remesh = False
        pending: PendingMove | tuple[float, float] | None = None
        kept: PETSc.TS | None = None  # the one integrator across strides (persistent_integrator)
        cell_solves = 0
        if cell_scope is not None:  # a moving cell's strides (ADR 024 decision 2), species and motion together
            from vcell_fenics.backend.moving_cell import CellSpecies, stride_moving_cell

            assert motion is not None and balance is not None and w_cell is not None and t9 is not None
            cell_w = w_cell

            def sync() -> None:
                scatter(state_vec, states)
                views.of(states)

            def integrate(t0: float, t1: float, w: np.ndarray) -> None:
                """The species over ``[t0, t1]`` on the mesh as it is, with the mesh velocity ``w`` and the
                velocity as last solved held; a fresh integrator, from ``t0``'s state."""
                nonlocal steps, dt
                cell_w.x.array[:] = w
                cell_w.x.scatter_forward()
                ts = make_ts(t0, t1, _first_step(dt, t0, t1))
                solve(ts)
                steps += ts.getStepNumber()
                dt = float(ts.getTimeStep())
                ts.destroy()

            def save() -> Callable[[], None]:
                saved = state_vec.copy()

                def restore() -> None:
                    state_vec.array[:] = saved.array_r
                    saved.destroy()
                    scatter(state_vec, states)

                return restore

            def species_fields() -> dict[str, fem.Function]:
                scatter(state_vec, states)
                return views.of(states)

            def checkpoint() -> Callable[[], None]:
                """The species and the integrator's carried state, for a rejected stride (ADR 030 decision 2): the
                state vector, the carried first step and the step count, and the tolerances' running maxima. The
                restore reassembles the mass matrices on the mesh as it then is (restored first)."""
                saved, saved_dt, saved_steps = state_vec.array_r.copy(), dt, steps
                restore_tolerances = tolerances.save()

                def restore() -> None:
                    nonlocal masses, dt, steps
                    state_vec.array[:] = saved
                    scatter(state_vec, states)
                    for mass in masses.values():
                        mass.destroy()
                    masses = assemble_masses()
                    dt, steps = saved_dt, saved_steps
                    restore_tolerances()

                return restore

            moving = stride_moving_cell(
                scope=cell_scope,
                velocity_name=t9.variable,
                balance=balance,
                motion=motion,
                remeasure=remeasure_sizes,
                species=CellSpecies(sync, carry, integrate, save, species_fields, checkpoint),
                t_start=t_start,
                stride_ends=stride_ends,
                output_times=output_times,
                on_output=on_output,
                on_progress=on_progress,
                pending_move=_half_move(pending_move, geometry.parent_mesh.geometry.dim),
                stop_for_remesh=stop_for_remesh,
                fresh=fresh or pending_move is not None or t_start > 0.0,
                velocity_override=velocity_override,
                step_guard=step_guard,
            )
            needs_remesh, pending, t = moving.needs_remesh, moving.pending_move, moving.final_time
            strides, cell_solves, solved = moving.strides, moving.solves, True

        def set_stride_velocities(w: np.ndarray, v: np.ndarray, w_membrane: np.ndarray) -> None:
            """The prescribed front's mesh and material velocities the next integration reads (ADR 027 decision 2)."""
            for target, values in ((stride_w, w), (stride_v, v), (stride_w_membrane, w_membrane)):
                assert target is not None
                target.x.array[:] = values
                target.x.scatter_forward()

        def integrate_fresh(t0: float, t1: float) -> None:
            """The species over ``[t0, t1]`` on the mesh as it is, with a fresh integrator."""
            nonlocal steps, dt
            ts = make_ts(t0, t1, _first_step(dt, t0, t1))
            solve(ts)
            steps += ts.getStepNumber()
            dt = float(ts.getTimeStep())
            ts.destroy()

        if pending_move is not None and cell_scope is None:  # the second half of a stride, left undone
            if isinstance(pending_move, PendingMove):
                # the membrane's move as the stride prepared it, by node identity (ADR 028 A1 (a′)): the midpoint rule
                # completed on the new mesh
                moved(pending_move.t_end, pending_move.length, given=pending_move)
            else:
                # made on the new mesh by forward Euler, the front read at the stride's midpoint (ADR 027 decision 4)
                t_move, length = pending_move
                moved(t_move, length, t_move - length)
            if on_progress is not None:
                on_progress(t)
            if on_output is not None and at_output(t):  # recorded once, on the new mesh, after the redone move
                on_output(t, output_fields(t))
        for t_end in stride_ends if cell_scope is None else ():
            if t_end <= t + 1.0e-12 * max(1.0, abs(t)):
                continue
            half = 0.5 * (t_end - t)
            # A prescribed front (ADR 027 decisions 1 and 2): the explicit midpoint rule, `sim.t` read at tⁿ and
            # t^{n+½}. D₁ = (Δt/2)·F₁ made now; D₂ = (Δt/2)(2F₂ − F₁) prepared on the midpoint mesh before the
            # integration, so that it integrates with the stride's whole displacement as its mesh velocity, and made
            # after it.
            if not moved(t + half, half, t):  # D₁ = (Δt/2)·F(xⁿ, mⁿ, tⁿ)
                needs_remesh = True
                break
            if motion is not None:
                first = motion.membrane_velocity.x.array.copy()  # F₁, as ADR 026's corner rule corrected it
                w_first = motion.parent_velocity.x.array.copy()  # D₁/(Δt/2)
                w_membrane_first = motion.membrane_mesh_velocity.x.array.copy()  # D₁,Γ/(Δt/2)
                restore_state: PETSc.Vec | None = None
                if motion.reads_species:
                    # the predictor (ADR 024 decision 2 (b)): the species over the first half on the midpoint mesh,
                    # whose traces the second evaluation reads; mⁿ (as carried to x^{n+½}) restored after it
                    restore_state = state_vec.copy()
                    set_stride_velocities(w_first, first, w_membrane_first)
                    integrate_fresh(t, t + half)
                scatter(state_vec, states)
                views.of(states)  # the traces the second evaluation reads
                motion.prepare(t_end, half, midpoint_of=first, t_front=t + half)  # D₂, unmade
                if restore_state is not None:
                    state_vec.array[:] = restore_state.array_r
                    restore_state.destroy()
                    scatter(state_vec, states)
                set_stride_velocities(
                    0.5 * (w_first + motion.parent_velocity.x.array),  # (D₁ + D₂)/Δt
                    0.5 * (first + motion.membrane_velocity.x.array),  # F₂: (2F₂ − F₁ + F₁)/2
                    0.5 * (w_membrane_first + motion.membrane_mesh_velocity.x.array),  # (D₁,Γ + D₂,Γ)/Δt
                )
            if balance is not None and not solved:
                solve_velocity(t)
            solved = False
            if kept is None:
                ts = make_ts(t, t_end, _first_step(dt, t, t_end))
                solve(ts)
                steps += ts.getStepNumber()
                dt = float(ts.getTimeStep())
                if persistent_integrator:
                    kept = ts
                else:
                    ts.destroy()
            else:  # the same integrator, its history carried over the new velocity
                before = kept.getStepNumber()
                kept.setMaxTime(t_end)
                solve(kept)
                steps += kept.getStepNumber() - before
                dt = float(kept.getTimeStep())
            strides += 1
            if motion is not None:
                # the second half-move, D₂ as prepared, carrying mⁿ⁺¹; or, if the mesh needs a remesh first, left
                # pending for the new mesh (forward Euler there, ADR 027 decision 4)
                moved_second = not (stop_for_remesh and motion.degraded())
                if moved_second:
                    try:
                        carry(motion.apply)
                    except MeshTangled:
                        if not stop_for_remesh:
                            raise
                        from vcell_fenics.backend.moving_partition import record_trigger

                        record_trigger("a move that would have tangled the mesh, undone")
                        moved_second = False
                if not moved_second:
                    # the prepared D₂ carried to the new mesh (ADR 028 A1 (a′)), not re-made there by forward Euler
                    needs_remesh, pending = True, motion.pending(t_end, half)
                    t = t_end
                    break
                remeasure_sizes()
            t = t_end
            if on_progress is not None:
                on_progress(t)
            if on_output is not None and at_output(t):
                on_output(t, output_fields(t))
        scatter(state_vec, states)
        final_velocity = None
        if balance is not None:
            if not solved:
                solve_velocity(t)
            final_velocity = _copy(cast(fem.Function, velocity))
        if kept is not None:
            kept.destroy()
        tolerances.destroy()
        for mass in masses.values():
            mass.destroy()
        for petsc_object in (state_vec, precond, parent_matrix, own_matrix):
            if petsc_object is not None:
                petsc_object.destroy()
        if operator is not precond:
            operator.destroy()
        final = {name: _copy(f) for name, f in views.of(states).items()}
        return MultiCompartmentResult(
            final,
            subdomain_of,
            steps,
            t,
            needs_remesh=needs_remesh,
            pending_move=pending,
            last_dt=dt,
            velocity=final_velocity,
            strides=strides,
            solves=cell_solves,
        )

    ts = make_ts(0.0, t_final, dt_initial if dt_initial is not None else t_final / 1.0e4)

    monitor: OutputMonitor | None = None
    work: PETSc.Vec | None = None
    if on_output is not None or on_progress is not None:
        snaps = [fem.Function(V) for V in spaces]
        work = state_vec.duplicate()

        def emit(t: float, x: PETSc.Vec) -> None:
            scatter(x, snaps)
            if on_output is not None:
                on_output(t, views.of(snaps))

        monitor = OutputMonitor(
            output_times if on_output is not None else (),
            t_start=0.0,
            t_final=t_final,
            work=work,
            emit=emit,
            progress=on_progress,
        )
        ts.setMonitor(monitor)

    solve(ts)
    steps, final_time = ts.getStepNumber(), float(ts.getTime())
    if monitor is not None:
        monitor.finish(ts, final_time, state_vec)
    scatter(state_vec, states)
    tolerances.destroy()
    for obj in (ts, state_vec, precond, parent_matrix, own_matrix, work):
        if obj is not None:
            obj.destroy()
    if operator is not precond:
        operator.destroy()
    final = {name: _copy(f) for name, f in views.of(states).items()}
    return MultiCompartmentResult(final, subdomain_of, steps, final_time)


def _move_a_cell_alone(
    md: MathDescription,
    geometry: MultiCompartmentGeometry,
    scope: Any,
    *,
    t_start: float,
    stride_ends: Sequence[float],
    output_times: Sequence[float],
    on_output: Callable[[float, dict[str, fem.Function]], None] | None,
    on_progress: Callable[[float], None] | None,
    pending_move: PendingMove | tuple[float, float] | None,
    stop_for_remesh: bool,
    fresh: bool,
    velocity_override: Callable[[float, fem.Function], None] | None,
    step_guard: Any = None,
    renew_membrane: bool = False,
) -> MultiCompartmentResult:
    """A moving cell with no species (ADR 023; ADR 024 decision 1): the force balance and the moving partition, and
    the moving cell's strides with no state vector, integrator, mass or transport forms."""

    from vcell_fenics.backend import moving_cell
    from vcell_fenics.backend.cell_force_balance import (
        assemble_cell_force_balance,
        build_members_mesh,
        t9_equation,
    )
    from vcell_fenics.backend.moving_cell import MovingCellScope, stride_moving_cell
    from vcell_fenics.backend.moving_partition import MovingPartition

    assert isinstance(scope, MovingCellScope)
    eq = t9_equation(md)
    balance = assemble_cell_force_balance(
        md, geometry, prebuilt=build_members_mesh(md, geometry), semi_implicit_dt=1.0 if scope.tension else None
    )
    motion = MovingPartition(
        md,
        geometry,
        scope.membrane,
        traces={},
        vector_traces={eq.variable: balance.velocity},
        velocity=f"trace({eq.variable})" if scope.kind == "material" else None,
        node_motion=moving_cell.NODE_MOTION_3D,  # 3D only (ADR 031 decision 3 (b)); read here, so a test can set it
    )
    # 3D: a driver whose remesh renews the moving membrane is asked for one when it degrades (ADR 028 increment 2b)
    motion.remesh_membrane = stop_for_remesh and renew_membrane
    size_constants = [*motion.size_constants, *balance.size_constants]
    surface_tags = {name: m.facet_tag for name, m in geometry.membranes.items()}

    def remeasure() -> None:
        geometry.sizes |= _measures(geometry, surface_tags)
        for name, constant in size_constants:
            constant.value = geometry.sizes[name]

    remeasure()  # the sizes of the geometry as handed over (a remeshed one included)
    moving = stride_moving_cell(
        scope=scope,
        velocity_name=eq.variable,
        balance=balance,
        motion=motion,
        remeasure=remeasure,
        species=None,
        t_start=t_start,
        stride_ends=stride_ends,
        output_times=output_times,
        on_output=on_output,
        on_progress=on_progress,
        pending_move=pending_move,
        stop_for_remesh=stop_for_remesh,
        fresh=fresh,
        velocity_override=velocity_override,
        step_guard=step_guard,
    )
    return MultiCompartmentResult(
        {},
        {},
        0,
        moving.final_time,
        needs_remesh=moving.needs_remesh,
        pending_move=moving.pending_move,
        velocity=_copy(moving.velocity),
        strides=moving.strides,
        solves=moving.solves,
    )


def _first_step(dt: float, t0: float, t1: float) -> float:
    """A stride's first integrator step: the step carried from the last, or the whole interval when it covers it
    to within round-off. The whole interval is ``t1 − t0`` itself, so ``t0`` plus the step lands exactly on ``t1``.

    The carried step is the previous integration's last, which the integrator clips to that interval: the stride
    ends ``T·k/n`` are not equally spaced in floating point (162 of E4's 600 strides at Δt = 0.05 are a few ulps
    longer than the one before), so a carried step can fall a few ulps short of this interval. ``min`` then took
    it, the integrator landed a few ulps short of ``t1``, took a step of ~1e-15 to reach it, and the BDF formula
    over that history gave NaN. Found on E4-ZS0 at steady state, where the corrector covers its stride in one
    step."""
    interval = t1 - t0
    return interval if dt >= interval * (1.0 - 1.0e-9) else dt


def _zero_like(zero: fem.Constant, test: UflExpr) -> UflExpr:
    """``0 · test`` summed over its components: a structural zero for a block of any shape."""
    return zero * (sum(test[i] for i in range(test.ufl_shape[0])) if test.ufl_shape else test)


def _refuse_on_a_moving_partition(
    geometry: MultiCompartmentGeometry,
    membrane: str,
    template_eqs: Sequence[TemplateEquation],
    region_eqs: Sequence[TemplateEquation],
    stride_ends: Sequence[float],
    t_final: float,
) -> None:
    """What a moving membrane cannot carry yet (ADR 014 decision 5), refused by name."""

    if membrane not in geometry.membranes:
        raise NotImplementedError(f"the moving membrane {membrane!r} has no realized facets in {geometry.name!r}")
    if region_eqs:
        raise NotImplementedError(
            f"region variables ({', '.join(eq.variable for eq in region_eqs)}) on a moving partition: their "
            "region's size changes in time (not supported yet)"
        )
    moved = {*geometry.compartments, membrane}
    for eq in template_eqs:
        if eq.template == "lumped_ode" and eq.subdomain in moved:
            raise NotImplementedError(
                f"a non-diffusing species ({eq.variable!r}) on {eq.subdomain!r}, which the moving membrane moves, is "
                "not supported yet: VCell sweeps it with the front, and pure advection needs stabilization (#186)"
            )
    _check_stride_ends(stride_ends, t_final)


def _check_stride_ends(stride_ends: Sequence[float], t_final: float) -> None:
    if (
        not stride_ends
        or abs(stride_ends[-1] - t_final) > 1.0e-12 * max(1.0, t_final)
        or any(b <= a for a, b in zip([0.0, *stride_ends], stride_ends, strict=False))
    ):
        raise ValueError(f"stride_ends must rise strictly from 0 to t_final={t_final}")


class _Views:
    """Each variable by name as its own Function: a scalar P1 copy of its block's component (the output
    and the result speak per species), or a region variable's Real itself."""

    def __init__(
        self,
        names: Sequence[str],
        where: dict[str, tuple[int, int | None]],
        spaces: Sequence[fem.FunctionSpace],
        n_fields: int,
    ) -> None:
        self._where = where
        self._scalar: dict[str, tuple[fem.Function, np.ndarray | None]] = {}
        collapsed: dict[int, list[tuple[fem.FunctionSpace, np.ndarray]]] = {}
        for name in names:
            blk, j = where[name]
            if blk >= n_fields:
                continue
            if j is None:
                self._scalar[name] = (fem.Function(spaces[blk], name=name), None)
                continue
            if blk not in collapsed:
                bs = spaces[blk].dofmap.index_map_bs
                collapsed[blk] = [spaces[blk].sub(k).collapse() for k in range(bs)]
            sub_space, dofs = collapsed[blk][j]
            self._scalar[name] = (fem.Function(sub_space, name=name), np.asarray(dofs))

    def function(self, name: str) -> fem.Function:
        """The scalar view of species ``name`` (filled by :meth:`of`)."""
        return self._scalar[name][0]

    def of(self, blocks: Sequence[fem.Function]) -> dict[str, fem.Function]:
        out: dict[str, fem.Function] = {}
        for name, (blk, _) in self._where.items():
            if name not in self._scalar:
                out[name] = blocks[blk]  # a region variable: its Real
                continue
            view, dofs = self._scalar[name]
            view.x.array[:] = blocks[blk].x.array if dofs is None else blocks[blk].x.array[dofs]
            out[name] = view
        return out


def _copy(f: fem.Function) -> fem.Function:
    g = fem.Function(f.function_space, name=f.name)
    g.x.array[:] = f.x.array
    return g


def _region_initial(
    eq: TemplateEquation,
    geometry: MultiCompartmentGeometry,
    ctx: CompileContext,
    cells: ufl.Measure,
    facets: ufl.Measure,
) -> float:
    """A region variable's initial value: its initial condition averaged over its region."""

    assert eq.initial_condition is not None  # the validator requires one (time-dependent)
    parent = geometry.parent_mesh
    ic = compile_expression(parse(eq.initial_condition), ctx)
    one = fem.Constant(parent, PETSc.ScalarType(1.0))  # type: ignore[operator]
    if eq.subdomain in geometry.compartments:
        measure = cells(geometry.compartments[eq.subdomain].region_tag)
    else:
        measure = facets(geometry.membranes[eq.subdomain].facet_tag)
        ic, one = ic("+"), one("+")
    total = parent.comm.allreduce(fem.assemble_scalar(fem.form(ic * measure)), op=MPI.SUM)
    size = parent.comm.allreduce(fem.assemble_scalar(fem.form(one * measure)), op=MPI.SUM)
    return float(np.real(total) / np.real(size))


def species_mass(result: MultiCompartmentResult, name: str) -> float:
    """∫ of a species over its compartment or membrane mesh (a region variable's value, not its amount)."""

    f = result.fields[name]
    mesh = f.function_space.mesh
    return float(
        mesh.comm.allreduce(float(np.real(fem.assemble_scalar(fem.form(f * ufl.dx(domain=mesh))))), op=MPI.SUM)
    )
