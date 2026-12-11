"""Prescribed motion of one membrane of a multi-compartment partition (ADR 014 decision 5).

The multi-compartment solver keeps every compartment and membrane on one parent mesh, with a submesh and an
`EntityMap` for each. This moves them together, one method-of-lines stride at a time:

1. **The front.** The membrane's prescribed velocity `v` is evaluated on the membrane mesh at the move's end:
   `geom.normal` is the membrane's normal out of its inside compartment (the area-weighted facet normal of the
   inside compartment's submesh, `BoundaryNormal`), `trace(X)` reads the bulk species `X` at the membrane's
   nodes, and `sim.t` the time the driver gives (`t_front`, the move's end time by default). The strides read it at
   each half-move's start, `tⁿ` and `t^{n+½}`, and combine the second evaluation with the first, the explicit
   midpoint rule (ADR 024 decision 2 for a moving cell, ADR 027 decision 1 for a prescribed front).
   Its displacement over a move of length `h` is `h·v`. `prepare` computes a move and `apply` makes it, so a
   driver can read the displacement before the mesh moves (ADR 024 decision 3); `advance` is both.
2. **The slide** (2D, decision 4). The membrane's nodes are slid along the moved membrane, along the periodic
   spline through them, back to the fractions of its length they had when the mesh was built; only the
   front's normal motion is physical, and the membrane's species are transported relative to the slide.
3. **The parent.** A harmonic extension of that displacement fills the parent's interior, with the box and
   every other membrane held fixed (a membrane without a velocity is static, as in VCell). Every mesh — the
   parent, each compartment's and each membrane's submesh — then takes the same displacement at its coincident
   nodes, so the topological `EntityMap`s stay valid.
4. **The checks.** The front must not come into contact with itself, the box or another membrane
   (`FrontContact`, 2D: ADR 016 decision 5), and the moved parent must keep every cell's orientation
   (`CellOrientation`): either stops the run.

The solver carries each species' nodal moments through every move (ADR 015) and reads `parent_velocity` (the
mesh velocity `w` in the bulk, the transport relative to the mesh `−u (c − w)·∇q`), `membrane_velocity` (the
material velocity `v` of the membrane's species) and the membrane's own `membrane_mesh_velocity` (the slid
nodes' velocity).
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping
from typing import Any

import numpy as np
import ufl
from dolfinx import fem, la
from dolfinx import mesh as dmesh
from dolfinx.fem.petsc import LinearProblem
from mpi4py import MPI
from numpy.typing import NDArray
from petsc4py import PETSc
from scipy.spatial import cKDTree

from vcell_fenics.backend import front_step
from vcell_fenics.backend.boundary_normal import BoundaryNormal
from vcell_fenics.backend.cell_force_balance import _is_zero
from vcell_fenics.backend.compiler import CompileContext, compile_expression, region_size_symbol
from vcell_fenics.backend.discrete import (
    _MAX_CELL_RATIO_GROWTH,
    CellOrientation,
    MeshQualityError,
    MeshTangled,
    _arc_fractions,
    _slid_to_fractions,
    signed_cell_volumes,
)
from vcell_fenics.backend.front_step import edges_of, step_ratio
from vcell_fenics.backend.front_update import (
    FrontLaw,
    entropy_corner,
    front_law,
    mentions_normal,
    ordered_loop,
    slide_akima,
)
from vcell_fenics.backend.geometry import prescribed_velocity
from vcell_fenics.backend.interface_coupled import _param_symbols
from vcell_fenics.formalism.linearity import reads
from vcell_fenics.formalism.parser import parse
from vcell_fenics.formalism.schema import BCDirichlet, MathDescription

# how the run summary names a prescribed front's stride on the moving partition (ADR 027 decision 6)
SCHEME = "front: explicit midpoint (tⁿ, t^{n+½}); species: symmetric split on the midpoint mesh, method of lines"
SCHEME_PREDICTED = SCHEME + ", a midpoint predictor for the front's species"


def front_reads_species(velocity: str, species: Collection[str]) -> bool:
    """Whether a front's velocity expression reads any of ``species`` (by `trace(X)`): then a prescribed stride
    predicts the species at its midpoint before the second evaluation (ADR 027 decision 1)."""
    return reads(parse(velocity), frozenset(species))


def prescribed_front_scheme(md: MathDescription, membrane: str) -> str:
    """The summary's name for the stride of the prescribed front on ``membrane`` (ADR 027 decision 6): with a midpoint
    predictor when its velocity reads a species (decision 1)."""
    sub = next(s for s in md.subdomains if s.name == membrane)
    velocity = prescribed_velocity(sub)
    species = [v.name for v in md.variables]
    return SCHEME_PREDICTED if velocity is not None and front_reads_species(velocity, species) else SCHEME


# a node of one mesh and its twin on another coincide to round-off (the submeshes copy the parent's geometry)
_COINCIDENT = 1.0e-9


SPIKE_LAST_REASON = "tangle (move undone)"


def _spike_min_dihedral(mesh: Any) -> float:
    """SPIKE (ADR 028 decision 5): the smallest dihedral angle (degrees), collective."""
    from vcell_fenics.backend.ale import _min_dihedral_degrees

    return _min_dihedral_degrees(mesh)


class FrontContact(MeshQualityError):
    """The moving membrane has come into contact with itself, the box or another membrane (ADR 016 decision 5).
    A remesh keeps every region's topology, so it cannot carry a run past contact: the run stops."""


class FrontCannotAdvance(MeshQualityError):
    """A freshly remeshed partition tangled on its very first move (ADR 016 decision 6): the cause is the front's
    own geometry (a valley its normal motion folds into a cusp, or two parts closing), not the mesh, so another
    remesh would not help and the run stops."""


# a cell that has shrunk below this fraction of its area when its mesh was built triggers a remesh (ADR 016
# decision 2): the single-mesh path's 4x limit, read per cell
REMESH_SHRINK = 0.25


def _point_segment_distances(points: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The distance from each `points[k]` to the segment `a[k]`–`b[k]`."""
    ab = b - a
    length2 = np.einsum("ij,ij->i", ab, ab)
    t = np.clip(np.einsum("ij,ij->i", points - a, ab) / np.where(length2 > 0.0, length2, 1.0), 0.0, 1.0)
    closest = a + t[:, None] * ab
    distances: np.ndarray = np.linalg.norm(points - closest, axis=1)
    return distances


def _nearest_segment_gap(
    points: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    cap: float,
    exclude: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
) -> float:
    """The smallest distance from any of `points` to any segment `a[j]`–`b[j]`, or `cap` if none is nearer.
    `exclude(i, j)` (vectorized over candidate pairs) drops pairs. Between non-crossing segments the smallest
    distance is attained at an endpoint, so checking every point of one set against the other set's segments,
    both ways, gives the polylines' gap."""
    if len(points) == 0 or len(a) == 0:
        return cap
    midpoints = 0.5 * (a + b)
    half = 0.5 * float(np.max(np.linalg.norm(b - a, axis=1)))
    tree = cKDTree(midpoints)
    near = tree.query_ball_point(points, cap + half)
    i = np.repeat(np.arange(len(points)), [len(n) for n in near])
    if i.size == 0:
        return cap
    j = np.concatenate([np.asarray(n, dtype=np.int64) for n in near])
    if exclude is not None:
        keep = ~exclude(i, j)
        i, j = i[keep], j[keep]
        if i.size == 0:
            return cap
    return min(cap, float(_point_segment_distances(points[i], a[j], b[j]).min()))


class _ContactCheck:
    """ADR 016 decision 5, in 2D: after each move, the moving membrane's gap to itself, to the box and to every
    other membrane. Two parts of the front count as separate only if they lie more than `h` apart along it. The
    run stops when a gap falls below `delta = min(h/4, g0/2)`, with `g0` the smallest such gap as built, so a
    geometry built with a narrow gap stops only close to true contact. Gaps are measured exactly between the
    polylines (every vertex against every segment, both ways), and only up to `h/2`, which bounds `delta`."""

    def __init__(
        self,
        front: np.ndarray,
        others: Mapping[str, tuple[np.ndarray, np.ndarray]],
        box: tuple[np.ndarray, np.ndarray],
        h: float,
    ) -> None:
        self._others = others
        self._box = box
        self._h = h
        self._cap = 0.5 * h
        g0, _ = self.gap(front)
        self.initial_gap = g0
        self.threshold = min(0.25 * h, 0.5 * g0)

    def gap(self, front: np.ndarray) -> tuple[float, str]:
        """The front's smallest gap (at most `h/2`) and what it is to."""
        cap, h = self._cap, self._h
        a, b = front, np.roll(front, -1, axis=0)
        lengths = np.linalg.norm(b - a, axis=1)
        s = np.concatenate([[0.0], np.cumsum(lengths)[:-1]])
        perimeter = float(lengths.sum())

        def along(x: np.ndarray, y: np.ndarray) -> np.ndarray:
            d = np.abs(x - y)
            result: np.ndarray = np.minimum(d, perimeter - d)
            return result

        def same_part(i: np.ndarray, j: np.ndarray) -> np.ndarray:
            ends = np.minimum(along(s[i], s[j]), along(s[i], s[(j + 1) % len(s)]))
            result: np.ndarray = ends <= h
            return result

        gaps = [(_nearest_segment_gap(a, a, b, cap, same_part), "itself")]
        lo, hi = self._box
        gaps.append((min(cap, float(np.min(np.minimum(front - lo, hi - front)))), "the box"))
        for name, (oa, ob) in self._others.items():
            g = min(_nearest_segment_gap(a, oa, ob, cap), _nearest_segment_gap(oa, a, b, cap))
            gaps.append((g, f"membrane {name!r}"))
        return min(gaps, key=lambda item: item[0])

    def check(self, front: np.ndarray, where: str, membrane: str) -> None:
        gap, what = self.gap(front)
        if gap < self.threshold:
            raise FrontContact(
                f"{where}: the moving membrane {membrane!r} has come within {gap:.3g} of {what} (the contact "
                f"threshold is {self.threshold:.3g} = min(h/4, half its narrowest gap as built, "
                f"{self.initial_gap:.3g}), at h = {self._h:g}). A remesh cannot carry a run past contact (vcell-fenics "
                f"ADR 016 decision 5); the prescribed motion brings the membrane into contact here."
            )


def _matching(points: np.ndarray, onto: np.ndarray, what: str) -> np.ndarray:
    """For each of `points`, the index of its coincident twin among `onto`."""
    distance, index = cKDTree(onto).query(points)
    if distance.size and float(distance.max()) > _COINCIDENT:
        raise RuntimeError(f"{what}: {int((distance > _COINCIDENT).sum())} nodes have no coincident twin")
    return np.asarray(index)


class _NodeCopy:
    """Copy node values onto `target` (a P1 function) from the coincident nodes of another mesh's field, under MPI.

    `nodes` are the target's nodes to fill (all its local ones by default). A rank copies those that have a twin
    among its own `source_xyz`. A node can lack one there, under MPI: a ghost membrane facet held through a cell on
    the other side, or an owned parent front node whose front facets live on another rank (`locate_dofs_topological`
    reports remote dofs). So every rank's copies are summed onto the owners with a count, averaged there, and
    sent forward to the ghosts. An owned node that no rank could fill is an error raised on every rank alike, so
    no rank is left waiting in a collective. On one process this is the plain copy."""

    def __init__(
        self,
        target: fem.Function,
        source_xyz: np.ndarray,
        what: str,
        *,
        nodes: np.ndarray | None = None,
    ) -> None:
        space = target.function_space
        self._bs = space.dofmap.index_map_bs
        gdim = space.mesh.geometry.dim
        all_xyz = space.tabulate_dof_coordinates()[:, :gdim]
        self._nodes = np.arange(all_xyz.shape[0], dtype=np.int64) if nodes is None else np.asarray(nodes, np.int64)
        distance, index = cKDTree(source_xyz).query(all_xyz[self._nodes]) if self._nodes.size else ([], [])
        have = np.asarray(distance) <= _COINCIDENT
        self._have = self._nodes[have]
        self._from = np.asarray(index, dtype=np.int64)[have]
        self._owned = space.dofmap.index_map.size_local
        self._count = fem.Function(space)
        counts = self._count.x.array.reshape((-1, self._bs))
        counts[self._have] = 1.0
        self._count.x.scatter_reverse(la.InsertMode.add)
        owned_counts = self._count.x.array.reshape((-1, self._bs))[: self._owned, 0]
        wanted = self._nodes[self._nodes < self._owned]
        missing = int(np.count_nonzero(owned_counts[wanted] == 0.0))
        missing = space.mesh.comm.allreduce(missing, op=MPI.SUM)
        if missing:
            raise RuntimeError(f"{what}: {missing} nodes have no coincident twin on any process")
        self._divisor = np.maximum(owned_counts, 1.0)
        self._filled = np.zeros(self._owned, dtype=bool)
        self._filled[wanted] = True

    def copy(self, target: fem.Function, source_values: np.ndarray) -> None:
        """Fill `target` at the nodes from `source_values`, node-major (one row of `bs` values per source node)."""

        values = target.x.array.reshape((-1, self._bs))
        values[self._nodes] = 0.0
        values[self._owned :] = 0.0  # a ghost sends only what this rank copied (the summing below adds every ghost)
        values[self._have] = np.asarray(source_values).reshape((-1, self._bs))[self._from]
        target.x.scatter_reverse(la.InsertMode.add)
        owned = target.x.array.reshape((-1, self._bs))[: self._owned]
        owned[self._filled] /= self._divisor[self._filled, None]
        target.x.scatter_forward()


class _FrontLoop:
    """The moving membrane's nodes as one closed loop, in order, on rank 0 (2D; ADR 026 decision 6).

    The loop is ordered once, by global node index, from every rank's owned edges. Each move then gathers the owned
    nodes' values to rank 0 in loop order (`gather`, collective: every rank calls it, a rank holding no piece of the
    membrane included) and sends rank 0's loop arrays back to every rank's owned and ghost nodes (`scatter`, `local`).
    On one process both are copies."""

    def __init__(self, space: fem.FunctionSpace, comm: MPI.Comm) -> None:
        self._comm = comm
        index_map = space.dofmap.index_map
        self._owned = index_map.size_local
        n_local = index_map.size_local + index_map.num_ghosts
        local_globals = np.asarray(index_map.local_to_global(np.arange(n_local, dtype=np.int32)), dtype=np.int64)
        tdim = space.mesh.topology.dim
        n_cells = space.mesh.topology.index_map(tdim).size_local
        edges = local_globals[np.asarray(space.dofmap.list)[:n_cells]]
        gathered = comm.gather(edges, root=0)
        reply: tuple[str, object]
        if comm.rank == 0:
            assert gathered is not None
            try:
                reply = ("ok", ordered_loop(np.concatenate(gathered, axis=0).astype(np.int64)))
            except ValueError as error:
                reply = ("error", str(error))
        else:
            reply = ("", None)
        kind, value = comm.bcast(reply, root=0)
        if kind == "error":
            raise ValueError(f"the moving membrane: {value}")
        order = np.asarray(value, dtype=np.int64)
        self.size = len(order)
        by_global = np.argsort(order)
        self._local_index: NDArray[np.int64] = by_global[np.searchsorted(order[by_global], local_globals)]

    def gather(self, *arrays: np.ndarray) -> list[np.ndarray] | None:
        """Each node-major array's owned rows, gathered to rank 0 in loop order (None on the other ranks)."""

        owned = self._local_index[: self._owned]
        gathered = self._comm.gather((owned, [np.asarray(a)[: self._owned] for a in arrays]), root=0)
        if self._comm.rank != 0:
            return None
        assert gathered is not None
        index = np.concatenate([g[0] for g in gathered])
        result = []
        for k, array in enumerate(arrays):
            loop = np.empty((self.size, *np.asarray(array).shape[1:]), dtype=np.float64)
            loop[index] = np.concatenate([g[1][k] for g in gathered], axis=0)
            result.append(loop)
        return result

    def scatter(self, payload: Any) -> Any:
        """Rank 0's `payload` on every rank (collective)."""

        return self._comm.bcast(payload, root=0)

    def local(self, loop_array: np.ndarray) -> np.ndarray:
        """A loop-ordered array's rows at this rank's local nodes, owned and ghost."""

        result: np.ndarray = np.asarray(loop_array)[self._local_index]
        return result


class MovingPartition:
    """Moves a `MultiCompartmentGeometry` under the prescribed velocity of its membrane `membrane` (the module
    docstring). `traces` maps each bulk species the velocity may read to its P1 field on its compartment's
    submesh (the solver's per-species views, refreshed before each move).

    A cell force balance's solved velocity (ADR 023 decision 2): `vector_traces` maps it by name to its vector P1
    field on the member's submesh, so the front law's `trace(v)` reads its values at the membrane's nodes, copied
    before each move as a species' trace is. `velocity` replaces the membrane's prescribed velocity: a material
    membrane, which moves with the member's material, is given `"trace(v)"`."""

    def __init__(
        self,
        md: MathDescription,
        geometry: object,
        membrane: str,
        *,
        traces: Mapping[str, fem.Function],
        vector_traces: Mapping[str, fem.Function] | None = None,
        velocity: str | None = None,
    ) -> None:
        from vcell_fenics.backend.multi_compartment import MultiCompartmentGeometry

        assert isinstance(geometry, MultiCompartmentGeometry)
        self._geometry = geometry
        sub = next(s for s in md.subdomains if s.name == membrane)
        velocity = velocity if velocity is not None else prescribed_velocity(sub)
        if velocity is None:
            raise ValueError(f"membrane {membrane!r} has no prescribed, non-zero velocity")
        part = geometry.membranes[membrane]
        if part.inside not in geometry.compartments:
            raise NotImplementedError(
                f"the moving membrane {membrane!r} needs its inside compartment {part.inside!r} realized (its "
                "normal is that compartment's outward one)"
            )
        parent = geometry.parent_mesh
        self._gdim = gdim = parent.geometry.dim
        tdim = parent.topology.dim
        parent.topology.create_connectivity(tdim - 1, tdim)
        mem_mesh = part.mesh

        # --- the front: v on the membrane, reading the normal, the traces and the time ---------------------
        self.time = fem.Constant(mem_mesh, PETSc.ScalarType(0.0))  # type: ignore[operator]
        V_m = fem.functionspace(mem_mesh, ("Lagrange", 1, (gdim,)))
        S_m = fem.functionspace(mem_mesh, ("Lagrange", 1))
        mem_xyz = V_m.tabulate_dof_coordinates()[:, :gdim]
        # each trace a node copy, MPI-safe (`_NodeCopy`): a solved velocity's components ride along, node-major
        self._traces: list[tuple[fem.Function, fem.Function, _NodeCopy]] = []
        trace_symbols: dict[str, fem.Function] = {}
        for name, source in [*traces.items(), *(vector_traces or {}).items()]:
            on_membrane = fem.Function(V_m if name in (vector_traces or {}) else S_m, name=name)
            source_xyz = source.function_space.tabulate_dof_coordinates()[:, :gdim]
            self._traces.append((source, on_membrane, _NodeCopy(on_membrane, source_xyz, f"trace of {name!r}")))
            trace_symbols[name] = on_membrane
        inside = geometry.compartments[part.inside].mesh
        inside.topology.create_connectivity(tdim - 1, tdim)
        exterior = dmesh.exterior_facet_indices(inside.topology)
        midpoints = dmesh.compute_midpoints(inside, tdim - 1, exterior)[:, :gdim]
        # every local membrane facet, ghosts included: a front facet owned on another rank can still bound a cell of
        # the inside compartment owned here, whose share of the area-weighted normal this rank assembles (each cell
        # on its owner, so nothing is counted twice)
        facet_map = mem_mesh.topology.index_map(tdim - 1)
        membrane_midpoints = dmesh.compute_midpoints(
            mem_mesh, tdim - 1, np.arange(facet_map.size_local + facet_map.num_ghosts, dtype=np.int32)
        )[:, :gdim]
        on_front = exterior[cKDTree(membrane_midpoints).query(midpoints)[0] < _COINCIDENT]
        self._inside_normal = BoundaryNormal(inside, on_front)
        self.normal = fem.Function(V_m, name="normal")
        inside_xyz = self._inside_normal.function.function_space.tabulate_dof_coordinates()[:, :gdim]
        self._normal_copy = _NodeCopy(self.normal, inside_xyz, "the membrane's normal")
        # the parameters, `region_size(...)` among them: its Constants (`size_constants`) are the solver's to
        # re-measure after each move, so the front reads the sizes of the mesh it moves from
        params = _param_symbols(md, mem_mesh, geometry.sizes, self.time)
        self.size_constants = [(name, params[region_size_symbol(name)]) for name in geometry.sizes]
        symbols = {
            **params,
            "geom.x": ufl.SpatialCoordinate(mem_mesh),
            "sim.t": self.time,
            "__normal__": self.normal,
            **trace_symbols,
        }
        # whether the front reads a species (`trace(X)`), known when it is compiled: only then does a prescribed
        # stride predict the species at its midpoint before the second evaluation (ADR 027 decision 1)
        self.reads_species = front_reads_species(velocity, traces)
        self.membrane_velocity = fem.Function(V_m, name="v")
        self._velocity = fem.Expression(
            compile_expression(parse(velocity), CompileContext(mem_mesh, symbols)), V_m.element.interpolation_points
        )
        self._membrane_displacement = fem.Function(V_m)
        self.membrane_mesh_velocity = fem.Function(V_m, name="w_membrane")
        # the front's edges, node pairs on V_m's dofs, for the step ratio each move records (`front_step`)
        self._front_edges = edges_of(V_m.dofmap.list)
        self._front_owned = V_m.dofmap.index_map.size_local

        # --- the slide: the membrane's nodes back to their fractions of its length (2D), on rank 0, as one loop
        # gathered from every rank (ADR 026 decision 6); and the front law's kind (decision 2) --------------
        comm = parent.comm
        self._comm = comm
        self._loop: _FrontLoop | None = None
        self._fractions: np.ndarray | None = None
        self.law: FrontLaw | None = None
        self._held_trace: fem.Function | None = None
        front_as_built: np.ndarray | None = None
        if gdim == 2:
            self._loop = _FrontLoop(V_m, comm)
            gathered = self._loop.gather(mem_xyz)
            if gathered is not None:
                front_as_built = gathered[0]
            solved = frozenset(vector_traces or {})
            held = frozenset(
                name
                for name in solved
                if any(
                    isinstance(bc, BCDirichlet)
                    and bc.variable == name
                    and bc.boundary == membrane
                    and _is_zero(parse(bc.expression))
                    for bc in md.boundary_conditions
                )
            )
            self.law = front_law(velocity, solved=solved, held=held)
            if self.law is not None and self.law.held is not None:
                self._held_trace = trace_symbols[self.law.held]
            front_step.note(
                f"the moving membrane {membrane!r}: "
                + (
                    f"a normal-law front ({self.law.kind}), moved with the entropy corner rule and an Akima slide "
                    "(vcell-fenics ADR 026)"
                    if self.law is not None
                    else "not a normal-law front, moved with the cubic-spline slide (vcell-fenics ADR 026 decision 2)"
                    + (
                        "; its law reads geom.normal but is not one of the accepted forms (s * geom.normal, "
                        "trace(v) ± s * geom.normal with v held at 0 on it)"
                        if mentions_normal(velocity)
                        else ""
                    )
                )
            )

        # --- the parent: a harmonic extension, the moving membrane's displacement on its facets, 0 elsewhere -
        V_p = fem.functionspace(parent, ("Lagrange", 1, (gdim,)))
        parent_xyz = V_p.tabulate_dof_coordinates()[:, :gdim]
        front_facets = geometry.facet_tags.find(part.facet_tag)
        fixed_facets = np.setdiff1d(
            np.concatenate(
                [dmesh.exterior_facet_indices(parent.topology)]
                + [geometry.facet_tags.find(m.facet_tag) for name, m in geometry.membranes.items() if name != membrane]
            ),
            front_facets,
        ).astype(np.int32)
        front_dofs = fem.locate_dofs_topological(V_p, tdim - 1, front_facets)
        fixed_dofs = np.setdiff1d(fem.locate_dofs_topological(V_p, tdim - 1, fixed_facets), front_dofs)
        # Under MPI a front node may have no membrane twin on this rank (a ghost, or an owned node whose front facets
        # are another rank's): `_NodeCopy` fills each from whichever rank holds its twin
        self._front_value = fem.Function(V_p)
        self._front_copy = _NodeCopy(self._front_value, mem_xyz, "the front's parent nodes", nodes=front_dofs)
        self._displacement = fem.Function(V_p)
        u, q = ufl.TrialFunction(V_p), ufl.TestFunction(V_p)
        zero = fem.Constant(parent, np.zeros(gdim, dtype=PETSc.ScalarType))
        self._extension = LinearProblem(
            ufl.inner(ufl.grad(u), ufl.grad(q)) * ufl.dx,
            ufl.inner(zero, q) * ufl.dx,
            u=self._displacement,
            bcs=[
                fem.dirichletbc(self._front_value, front_dofs),
                fem.dirichletbc(fem.Function(V_p), fixed_dofs.astype(np.int32)),
            ],
            petsc_options_prefix=f"vcellfenics_partition_motion_{id(self):x}_",
            # CG with algebraic multigrid: a direct solve grows as (cells)^2.5 in 3D (46 s per move at 136k cells,
            # against 0.8 s here, ADR 015). Each move's moments are carried exactly whatever mesh this yields, so
            # the extension need not be solved tightly.
            petsc_options={"ksp_type": "cg", "pc_type": "gamg", "ksp_rtol": 1.0e-10},
        )
        self.parent_velocity = fem.Function(V_p, name="w")

        # every mesh moves by the parent's displacement at its coincident nodes (topological, so computed once)
        meshes = [
            parent,
            *(c.mesh for c in geometry.compartments.values()),
            *(m.mesh for m in geometry.membranes.values()),
        ]
        self._moves = [(m, _matching(m.geometry.x[:, :gdim], parent_xyz, "a submesh")) for m in meshes]
        # The contact stop (ADR 016 decision 5), in 2D, on rank 0 from the gathered loop (ADR 026 decision 6); the
        # other membranes' segments and the box gathered once
        self._membrane = membrane
        self._contact: _ContactCheck | None = None
        if self._loop is not None:
            local_others = {}
            for name, m in geometry.membranes.items():
                if name == membrane:
                    continue
                x = m.mesh.geometry.x[:, :gdim]
                n_cells = m.mesh.topology.index_map(m.mesh.topology.dim).size_local
                segments = np.asarray(m.mesh.geometry.dofmap)[:n_cells]
                local_others[name] = (x[segments[:, 0]].copy(), x[segments[:, 1]].copy())
            all_others = comm.gather(local_others, root=0)
            # the box, reduced elementwise (a buffer reduction: the object `allreduce` cannot take MIN of arrays)
            lo = np.empty(gdim)
            hi = np.empty(gdim)
            comm.Allreduce(parent_xyz.min(axis=0) if parent_xyz.size else np.full(gdim, np.inf), lo, op=MPI.MIN)
            comm.Allreduce(parent_xyz.max(axis=0) if parent_xyz.size else np.full(gdim, -np.inf), hi, op=MPI.MAX)
            failure: str | None = None
            if comm.rank == 0:
                assert all_others is not None and front_as_built is not None
                try:  # on rank 0 only: a failure is broadcast, so no rank is left waiting
                    self._fractions = _arc_fractions(front_as_built)
                    others = {
                        name: (
                            np.concatenate([o[name][0] for o in all_others], axis=0),
                            np.concatenate([o[name][1] for o in all_others], axis=0),
                        )
                        for name in local_others
                    }
                    h_mesh = geometry.h
                    if h_mesh is None:  # a geometry built by hand: the front's own spacing stands in for h
                        spacing = np.linalg.norm(np.roll(front_as_built, -1, axis=0) - front_as_built, axis=1)
                        h_mesh = float(np.median(spacing))
                    self._contact = _ContactCheck(front_as_built, others, (np.asarray(lo), np.asarray(hi)), h_mesh)
                except Exception as error:
                    failure = f"{type(error).__name__}: {error}"
            failure = comm.bcast(failure, root=0)
            if failure is not None:
                raise RuntimeError(f"the moving membrane {membrane!r}: its front could not be set up: {failure}")
        # The moved parent's validity after every move: a move that tangles it, or distorts it past the hard limit,
        # is undone (`advance`), for a driver to remesh (ADR 016 decision 2) or stop.
        self._orientation = CellOrientation(parent)
        self._growth = 1.0
        # a move `prepare` computed, for `apply`: its end time, the parent's displacement, and (rank 0, 2D) the
        # moved front in loop order
        self._prepared: tuple[float, np.ndarray, np.ndarray | None] | None = None
        self._prepared_step: tuple[float, float, np.ndarray | None] | None = None  # its step ratio, for `apply`
        self._capped = 0  # the prepared move's capped corner nodes
        self._built_volume = np.abs(signed_cell_volumes(parent))
        # SPIKE (ADR 028 decision 5): the 3D dihedral trigger, relative to the fresh mesh, no absolute floor
        self._fresh_dihedral = _spike_min_dihedral(parent) if parent.topology.dim == 3 else None
        self.spike_reason = ""

    def degraded(self) -> bool:
        """Whether any cell has shrunk below `REMESH_SHRINK` of its area when this mesh was built (the original
        mesh, or the remesh that made it): the proactive remesh trigger (ADR 016 decision 2). Per cell, not the
        global size ratio, which a geometry's own small cells would hold back until a notch cell nearly inverts."""
        global SPIKE_LAST_REASON
        current = np.abs(signed_cell_volumes(self._geometry.parent_mesh))
        ratio = current / np.where(self._built_volume > 0.0, self._built_volume, 1.0)
        local = float(ratio.min()) if ratio.size else 1.0
        from mpi4py import MPI

        shrunk = bool(self._geometry.parent_mesh.comm.allreduce(local, op=MPI.MIN) < REMESH_SHRINK)
        if shrunk:
            SPIKE_LAST_REASON = f"volume ratio {local:.3g}"
            return True
        if self._fresh_dihedral is not None:
            now = _spike_min_dihedral(self._geometry.parent_mesh)
            if now < 0.25 * self._fresh_dihedral:
                SPIKE_LAST_REASON = f"dihedral {now:.3g} < 0.25 x fresh {self._fresh_dihedral:.3g}"
                return True
        return False

    def advance(
        self, t_end: float, h: float, *, midpoint_of: np.ndarray | None = None, t_front: float | None = None
    ) -> None:
        """Move every mesh by `h` times the front's velocity read at `t_end` (the module docstring): a whole stride,
        or half of one (ADR 015). `prepare` then `apply`.

        `midpoint_of`, the front's velocity of the stride's first half-move (`membrane_velocity` then), makes this
        the second half-move of the explicit midpoint rule (ADR 023 decision 3): the move is `h·(2F − midpoint_of)`
        with `F` the velocity read now, so the stride moves by `2h·F` read on the midpoint mesh. `t_front` is the
        time the front's `sim.t` reads, `t_end` by default (ADR 024 decision 2 reads it at the half-move's start).

        A move that would invert a cell, or distort the mesh past the hard limit, is undone, every mesh restored
        to its stored coordinates (not `x + d - d`, which is not bitwise `x`), and raises `MeshTangled`: a driver
        that can remesh does so and redoes the move (ADR 016 decision 2). Contact (`FrontContact`) is a stop."""
        self.prepare(t_end, h, midpoint_of=midpoint_of, t_front=t_front)
        self.apply()

    def prepare(
        self, t_end: float, h: float, *, midpoint_of: np.ndarray | None = None, t_front: float | None = None
    ) -> np.ndarray:
        """A move without making it (ADR 024 decision 3): the front's velocity on the mesh as it is now (reading the
        traces, copied now), the slide and the harmonic extension. Sets `membrane_velocity`,
        `membrane_mesh_velocity` and `parent_velocity` (the displacement over `h`), and returns a copy of the
        parent's displacement, node-major; `apply` makes this move."""
        gdim = self._gdim
        self.time.value = t_end if t_front is None else t_front
        for source, on_membrane, copier in self._traces:
            copier.copy(on_membrane, source.x.array)
        self._inside_normal.refresh()
        self._normal_copy.copy(self.normal, self._inside_normal.function.x.array)
        self.membrane_velocity.interpolate(self._velocity)
        self._check_held(gdim)

        here = self.membrane_velocity.function_space.tabulate_dof_coordinates()[:, :gdim]
        moved_front: np.ndarray | None = None
        if self._loop is not None:
            displacement, moved_front = self._front_move(here, h, midpoint_of)
        else:
            if midpoint_of is not None:
                self.membrane_velocity.x.array[:] = 2.0 * self.membrane_velocity.x.array - midpoint_of
            displacement = h * self.membrane_velocity.x.array.reshape((-1, gdim))
        self._membrane_displacement.x.array[:] = displacement.ravel()
        self.membrane_mesh_velocity.x.array[:] = displacement.ravel() / h
        nodes = self.membrane_velocity.function_space.dofmap.index_map
        ratio, node = step_ratio(here, displacement, self._front_edges, self._front_owned, index_map=nodes)
        # recorded when the move is applied (`apply`): a move prepared but left pending for a remesh is made afresh
        # on the new mesh and recorded there, once (ADR 027 review)
        self._prepared_step = (t_end, ratio, here[node].copy() if node >= 0 else None)

        self._front_copy.copy(self._front_value, displacement)
        self._extension.solve()
        parent_displacement = self._displacement.x.array.reshape((-1, gdim))
        self.parent_velocity.x.array[:] = parent_displacement.ravel() / h
        self._prepared = (t_end, parent_displacement.copy(), moved_front)
        return self._prepared[1].ravel().copy()

    def _check_held(self, gdim: int) -> None:
        """A held front's `trace(v)` must be zero (ADR 026 decision 2): its classification assumed it from the
        Dirichlet condition, and a solve that contradicts it stops the run (collective)."""

        if self._held_trace is None:
            return
        owned = self.membrane_velocity.function_space.dofmap.index_map.size_local
        trace = self._held_trace.x.array.reshape((-1, gdim))[:owned]
        speed = self.membrane_velocity.x.array.reshape((-1, gdim))[:owned]
        largest = float(np.linalg.norm(trace, axis=1).max()) if owned else 0.0
        scale = float(np.linalg.norm(speed, axis=1).max()) if owned else 0.0
        largest = self._comm.allreduce(largest, op=MPI.MAX)
        scale = self._comm.allreduce(scale, op=MPI.MAX)
        if largest > 1.0e-12 * max(1.0, scale):
            assert self.law is not None
            raise RuntimeError(
                f"the moving membrane {self._membrane!r} was classified as a front held at {self.law.held} = 0 "
                f"(vcell-fenics ADR 026 decision 2), but |trace({self.law.held})| reaches {largest:.3g} on it"
            )

    def _front_move(
        self, here: np.ndarray, h: float, midpoint_of: np.ndarray | None
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """The front's move, on rank 0 (ADR 026 decisions 1, 3 and 6): the entropy corner rule on a normal-law
        front's velocities, the midpoint combination from the corrected velocities, then the slide. Sets
        `membrane_velocity` to the velocity the move uses and returns the nodes' displacement over `h` (owned and
        ghost) and, on rank 0, the moved front in loop order. Collective."""

        assert self._loop is not None
        gdim = self._gdim
        velocity = self.membrane_velocity.x.array.reshape((-1, gdim))
        arrays = [here, velocity]
        if midpoint_of is not None:
            arrays.append(np.asarray(midpoint_of).reshape((-1, gdim)))
        gathered = self._loop.gather(*arrays)
        reply: tuple[str, object]
        moved_front: np.ndarray | None = None
        if self._comm.rank == 0:
            assert gathered is not None and self._fractions is not None
            try:
                points, u = gathered[0], gathered[1]
                capped = 0
                if self.law is not None:
                    u, _, capped = entropy_corner(points, u)
                combined = 2.0 * u - gathered[2] if midpoint_of is not None else u
                moved = points + h * combined
                slide = slide_akima if self.law is not None else _slid_to_fractions
                moved_front = slide(moved, self._fractions)
                reply = ("ok", (u, moved_front - points, capped))
            except Exception as error:  # every rank raises it, so none is left waiting
                reply = ("error", f"{type(error).__name__}: {error}")
        else:
            reply = ("", None)
        kind, value = self._loop.scatter(reply)
        if kind == "error":
            raise RuntimeError(f"the moving membrane {self._membrane!r}: its front update failed: {value}")
        u_loop, displacement_loop, capped = value
        self._capped = int(capped)  # recorded when the move is applied (`apply`), not when only prepared
        corrected = self._loop.local(u_loop)
        if midpoint_of is not None:
            corrected = 2.0 * corrected - np.asarray(midpoint_of).reshape((-1, gdim))
        self.membrane_velocity.x.array[:] = corrected.ravel()
        displacement: np.ndarray = np.array(self._loop.local(displacement_loop), dtype=np.float64)
        return displacement, moved_front

    def apply(self) -> None:
        """Make the move `prepare` computed, then check it (the module docstring, step 4). A move that tangles the
        mesh is undone and raises `MeshTangled`, as `advance`; contact (`FrontContact`) is a stop."""
        if self._prepared is None:
            raise RuntimeError("MovingPartition.apply: no move prepared")
        t_end, parent_displacement, moved_front = self._prepared
        self._prepared = None
        saved = [mesh.geometry.x.copy() for mesh, _ in self._moves]
        capped, self._capped = self._capped, 0
        try:
            self._apply(t_end, parent_displacement, moved_front)
        except FrontContact:
            raise
        except MeshQualityError as error:
            for (mesh, _), x in zip(self._moves, saved, strict=True):
                mesh.geometry.x[:] = x
            raise MeshTangled(str(error)) from error
        front_step.record_capped(capped)  # an applied move's capped corner nodes (ADR 026 decision 3)
        if self._prepared_step is not None:  # an applied move's step ratio (`front_step`)
            step_end, ratio, point = self._prepared_step
            self._prepared_step = None
            front_step.record(self._geometry.parent_mesh.comm, step_end, ratio, point)

    def _apply(self, t_end: float, parent_displacement: np.ndarray, moved_front: np.ndarray | None) -> None:
        gdim = self._gdim
        for mesh, index in self._moves:
            mesh.geometry.x[:, :gdim] += parent_displacement[index]
        where = f"the moving partition at t = {t_end:g}"
        if self._loop is not None:  # before the orientation, contact being the cause: on rank 0, broadcast
            outcome: tuple[str, str] | None = None
            if self._contact is not None and moved_front is not None:
                try:
                    self._contact.check(moved_front, where, self._membrane)
                except FrontContact as error:
                    outcome = ("contact", str(error))
                except Exception as error:  # broadcast too, so no rank is left waiting
                    outcome = ("error", f"{type(error).__name__}: {error}")
            outcome = self._comm.bcast(outcome, root=0)
            if outcome is not None:
                kind, message = outcome
                if kind == "contact":
                    raise FrontContact(message)
                raise RuntimeError(f"{where}: the contact check failed: {message}")
        self._growth = self._orientation.check(where)
        if self._growth > _MAX_CELL_RATIO_GROWTH:
            raise MeshQualityError(
                f"{where}: the motion has distorted the mesh (cell-size ratio grown {self._growth:.3g}x since it "
                f"was built), past the hard limit of {_MAX_CELL_RATIO_GROWTH:g}x."
            )

    def mesh_quality_growth(self) -> float:
        """The parent mesh's cell-size ratio growth since it was built (1.0 undistorted), as of the last stride:
        what a remesh trigger would read."""
        return self._growth
