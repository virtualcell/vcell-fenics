"""A locally conservative P1 transfer between two tetrahedral meshes of nearly the same region (ADR 025 decision 3.2;
#181), in serial and under MPI.

The 3D remesh (`backend.remesh_3d`) rebuilds a region's surface implicitly and restores its volume, so the new
region ``Ω_new`` and the old ``Ω_old`` differ by slivers about a lattice cell thick, while their interiors coincide.
The transfer is a supermesh (libsupermesh, `core.supermesh`) projection over their overlap, with the slivers' mass
corrected on the boundary layer only:

1. **The projection over the overlap.** ``B[j, i] = ∫_{Ω_old ∩ Ω_new} φ_new_j φ_old_i`` is assembled exactly on the
   supermesh, and ``w_j = Σ_i B[j, i] = ∫_{Ω_old ∩ Ω_new} φ_new_j`` is node ``j``'s covered mass. Each field takes
   ADR 016 decision 3's rule (as `backend.partition_remesh` does):
   - **the consistent projection** ``M c = B c_old`` (second order; a linear field reproduced exactly and the total
     kept to round-off on coinciding domains);
   - **the lumped variant** for a field that had no negative values and that the projection would make negative
     (below ``-1e-12`` of its largest magnitude): ``c_j = (B c_old)_j / w_j``, the average of the old field over node
     ``j``'s covered support, a convex combination of old values, so non-negative; wherever the support lies wholly
     inside the overlap (every interior node) ``w_j`` is the lumped mass ``m_j``, the standard lumped projection.
   The consistent projection is used as it comes (its total is exactly the overlap's mass, ``1ᵀMc = 1ᵀBc``); forced
   (``lumped=False``) on a field the rule would switch, it leaves negative values at the nodes no old cell covers (their
   rows of ``B`` are zero), which the default (``lumped=None``) avoids by switching. The lumped variant is normalized by
   each node's covered mass, and a node whose support misses the old region entirely (``w_j = 0``) takes the nearest
   covered node's value.
2. **The slivers' mass, put back where it was lost** (decided by Jim, 2026-12-10: local redistribution):
   - **old-only slivers:** old node ``i``'s mass outside the new region, ``(m_old_i − Σ_j B_ji)·c_i`` (exactly
     ``∫ c_old`` over ``Ω_old`` outside ``Ω_new``, node by node), is added to the new boundary nodes nearest it that
     face its way (outward normals agreeing, ``n_old · n_new > 0``, so mass does not cross a narrow groove or neck)
     and lie within two boundary edges (about two lattice cells) of the nearest such: 8 of them, in proportion to
     their lumped masses, or 16 or 32 if 8 would raise a receiving node by more than a quarter of the field's largest
     value around it;
   - **new-only slivers** (the lumped variant only): node ``j``'s mass beyond what its covered support saw,
     ``m_j c_j − (B c_old)_j`` (the normalization's extrapolation), is taken back from ``j``'s own neighbourhood (the
     nodes sharing a cell with it), in proportion to what each still holds, so no node gives more than it holds; a
     neighbourhood that holds too little gives all it has and the rest is taken from the next ring out, up to three
     rings (`take_back`).
   Both are mass changes converted to concentration by each node's lumped mass; the total is restored exactly with
   no factor, and nodes away from the slivers are untouched. There are **two paths**: this one, and the **layer
   factor** as its fallback, taken when the local correction cannot be made (a debt unmet within three rings, an
   increment over the bound even with 32 receivers, a lumped field of both signs, or the total missed by more than
   ``1e-12`` of ``Σ m |c|``): the boundary layer, the nodes not wholly covered or on the new boundary, scaled by one
   factor within [0.5, 2]; past it, a positive deficit is added by mass over the layer, a negative one scales the
   field, a zero field takes a uniform addition. The log names the path.

The supermesh, ``B`` and the masses are built once per pair of meshes (`Transfer3D`) and applied to every field: each
species' component and the previous step's field, as ADR 016's transfer does per compartment.

Under MPI every rank sends its owned geometry nodes (coordinates, by global index) and owned cells to rank 0, once per
pair of meshes, and each field's owned node values per application. Rank 0 builds the transfer, projects and
corrects, and every rank receives the values of its owned and ghost nodes. Every rank takes part in every collective;
a failure on rank 0, in the build or in an application, is shared as a message (which always pickles) and raised on
every rank before any goes on. The result does not depend on the partition.

Each application's report (`TransferReport`) gives the uncorrected relative change of the total, the layer's share
of the nodes, the projection used, the correction and how it was made, so a run can log it at each remesh.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from dolfinx import fem
from numpy.typing import NDArray
from scipy.spatial import cKDTree

Floats = NDArray[np.float64]
Ints = NDArray[np.int64]
Bools = NDArray[np.bool_]

Correction = Literal["none", "local", "layer scaled", "layer added", "global scaled", "global added"]
Projection = Literal["consistent", "lumped"]

# a projected field "goes negative" below this (relative to max |u|), as in `backend.partition_remesh`
NEGATIVE = 1.0e-12
# the boundary layer's factor stays within [1 / _CAP, _CAP]
_CAP = 2.0
# an old node's sliver mass is spread over this many nearest new boundary nodes facing its way, the fewest that keep
# every increment under _SPIKE of the field's largest value in the receiver's neighbourhood
_RECEIVERS = (8, 16, 32)
_SPIKE = 0.25
# the new boundary nodes searched for receivers
_CANDIDATES = 96


class TransferError(RuntimeError):
    """The transfer failed on rank 0 (raised on every rank)."""


@dataclass(frozen=True)
class TransferReport:
    """One field's transfer: the old total, the uncorrected relative change of the projected total, the boundary
    layer's share of the new nodes, the projection used, the relative correction made, and how (`Correction`); the
    largest change any node took from the correction, relative to the old field's largest magnitude, and where."""

    total: float
    uncorrected: float
    layer_share: float
    projection: Projection
    correction: float
    how: Correction
    seconds: float
    largest_change: float = 0.0
    largest_at: tuple[float, float, float] = (0.0, 0.0, 0.0)
    # the local correction's largest increment at a receiving node, relative to the field in its neighbourhood
    largest_increment: float = 0.0


_REPORTS: list[TransferReport] = []


def take_reports() -> list[TransferReport]:
    """The reports of the transfers made since the last call (on rank 0; empty elsewhere), and forget them."""

    out = list(_REPORTS)
    _REPORTS.clear()
    return out


def _local_to_global(index_map: Any) -> Ints:
    n = index_map.size_local + index_map.num_ghosts
    return np.asarray(index_map.local_to_global(np.arange(n, dtype=np.int32)), dtype=np.int64)


def _gather_geometry(mesh: Any) -> tuple[Floats, Ints, Ints]:
    """Rank 0's whole mesh in a canonical order, whatever the partition (as `backend.remesh_3d.gather_mesh`): the
    nodes in the order of their input indices and the cells in the lexicographic order of their sorted nodes; and,
    for each global geometry index, the node's canonical position (empties on the other ranks). The transfer's
    order-dependent steps (the take-back, the receivers' ties) then give the same result serial and parallel."""

    geometry_map = mesh.geometry.index_map()
    to_global = _local_to_global(geometry_map)
    owned = geometry_map.size_local
    inputs = np.asarray(mesh.geometry.input_global_indices, dtype=np.int64)[: len(to_global)]
    n_cells = mesh.topology.index_map(mesh.topology.dim).size_local
    cells = to_global[np.asarray(mesh.geometry.dofmap)[:n_cells]]
    x = np.asarray(mesh.geometry.x, dtype=np.float64)[:owned, :3]
    pieces = mesh.comm.gather((to_global[:owned], inputs[:owned], x, cells), root=0)
    if mesh.comm.rank != 0:
        return np.empty((0, 3)), np.empty((0, 4), dtype=np.int64), np.empty(0, dtype=np.int64)
    assert pieces is not None
    globals_ = np.concatenate([p[0] for p in pieces])
    order = np.argsort(np.concatenate([p[1] for p in pieces]), kind="stable")  # by input index
    position = np.empty(int(geometry_map.size_global), dtype=np.int64)
    position[globals_[order]] = np.arange(len(order))
    points = np.concatenate([p[2] for p in pieces])[order]
    all_cells = position[np.concatenate([p[3] for p in pieces])]
    key = np.sort(all_cells, axis=1)
    return points, all_cells[np.lexsort(key.T[::-1])].astype(np.int64), position


def _dof_nodes(V: fem.FunctionSpace) -> Ints:
    """Each local dof's local geometry node, for a scalar P1 space (a P1 dof sits on a vertex: the cell's dofs and
    geometry nodes are listed in the same order)."""

    mesh = V.mesh
    dofs = np.asarray(V.dofmap.list)
    nodes = np.asarray(mesh.geometry.dofmap)
    out = np.full(V.dofmap.index_map.size_local + V.dofmap.index_map.num_ghosts, -1, dtype=np.int64)
    out[dofs.ravel()] = nodes.ravel()
    return out


def outward_faces(x: Floats, cells: Ints) -> Ints:
    """The boundary triangles of the tetrahedral mesh ``(x, cells)``, each oriented outward (away from its
    tetrahedron's fourth vertex)."""

    local = np.array([[1, 2, 3, 0], [0, 2, 3, 1], [0, 1, 3, 2], [0, 1, 2, 3]])
    faces = cells[:, local[:, :3]].reshape(-1, 3)
    apex = cells[:, local[:, 3]].ravel()
    _, first, counts = np.unique(np.sort(faces, axis=1), axis=0, return_index=True, return_counts=True)
    boundary, apex = faces[first[counts == 1]], apex[first[counts == 1]]
    a, b, c = (x[boundary[:, k]] for k in range(3))
    inward = np.einsum("ij,ij->i", np.cross(b - a, c - a), x[apex] - a) > 0.0
    boundary[inward] = boundary[inward][:, ::-1]
    return np.asarray(boundary, dtype=np.int64)


def vertex_normals(x: Floats, faces: Ints) -> tuple[Ints, Floats]:
    """The boundary's nodes and their outward unit normals (area-weighted over the triangles ``faces``)."""

    a, b, c = (x[faces[:, k]] for k in range(3))
    face_normals = np.cross(b - a, c - a)
    normals = np.zeros_like(x)
    for k in range(3):
        np.add.at(normals, faces[:, k], face_normals)
    nodes = np.unique(faces)
    unit = normals[nodes] / np.maximum(np.linalg.norm(normals[nodes], axis=1, keepdims=True), 1e-300)
    return nodes.astype(np.int64), unit


def boundary_layer(cells: Ints, partial: Bools) -> Bools:
    """The nodes not wholly covered (``partial``) or on the boundary of the tetrahedral mesh ``cells``."""

    faces = np.sort(
        np.concatenate([cells[:, [1, 2, 3]], cells[:, [0, 2, 3]], cells[:, [0, 1, 3]], cells[:, [0, 1, 2]]]), axis=1
    )
    unique_faces, counts = np.unique(faces, axis=0, return_counts=True)
    layer = partial.copy()
    layer[unique_faces[counts == 1].ravel()] = True
    return layer


def take_back(held: Floats, debt: Floats, neighbours: Any, rings: int = 3) -> Floats | None:
    """``held`` (each node's non-negative mass) less ``debt`` (the mass each node must give back), each debt taken
    from its node's neighbourhood in proportion to what each neighbour still holds, so no node gives more than it
    holds: a neighbourhood that holds too little gives all it has and the rest is taken from the next ring out, up to
    ``rings`` rings. The total taken equals the total debt; None if some debt cannot be met within ``rings``."""

    available = held.copy()
    indptr, indices = neighbours.indptr, neighbours.indices
    tolerance = 1.0e-14 * max(float(np.abs(held).sum()), 1e-300)
    for j in np.flatnonzero(debt > 0.0):
        owed = float(debt[j])
        ring = np.unique(np.append(indices[indptr[j] : indptr[j + 1]], j))
        for _ in range(rings):
            have = available[ring]
            pool = float(have.sum())
            if pool >= owed:
                available[ring] = have - have * (owed / pool)
                owed = 0.0
                break
            available[ring] = 0.0
            owed -= pool
            ring = np.unique(np.concatenate([indices[indptr[r] : indptr[r + 1]] for r in ring]))
        if owed > tolerance:
            return None
    return available


def correct(c_new: Floats, masses: Floats, layer: Bools, total: float) -> tuple[Floats, Correction]:
    """``c_new`` with its total ``masses @ c_new`` restored to ``total`` (the module docstring's step 2)."""

    c = c_new.copy()
    raw = float(masses @ c)
    difference = total - raw
    if abs(difference) <= 1.0e-14 * max(abs(total), abs(raw), 1e-300):
        return c, "none"
    held = float(masses[layer] @ c[layer])
    layer_mass = float(masses[layer].sum())
    factor = 1.0 + difference / held if held != 0.0 else np.inf
    if held != 0.0 and 1.0 / _CAP <= factor <= _CAP:
        c[layer] *= factor
        return c, "layer scaled"
    if difference > 0.0 and layer_mass > 0.0:
        if held > 0.0:  # scale the layer by at most the cap, then add the rest uniformly by mass
            c[layer] *= _CAP
            difference = total - float(masses @ c)
        c[layer] += difference / layer_mass
        return c, "layer added"
    if raw != 0.0 and total / raw > 0.0:
        c *= total / raw
        return c, "global scaled"
    c += difference / float(masses.sum())
    return c, "global added"


class Transfer3D:
    """The transfer from one tetrahedral mesh to another, built once (the supermesh, ``B``, the masses, the boundary
    layer, on rank 0) and applied to any number of scalar P1 fields (the module docstring).

    ``correction=False`` leaves out the local correction's maps, for a transfer between two meshes of the same region
    that is only ever applied with ``conserve=False`` (the 3D partition's refill, vcell-fenics ADR 028 decision 2 (a):
    its old and new compartments are the same polyhedron, so the raw projection keeps the total and the caller checks
    it)."""

    def __init__(self, old_mesh: Any, new_mesh: Any, *, correction: bool = True) -> None:
        self.comm = new_mesh.comm
        self._correction = correction
        self.old_mesh, self.new_mesh = old_mesh, new_mesh
        self._old_l2g = _local_to_global(old_mesh.geometry.index_map())
        self._new_l2g = _local_to_global(new_mesh.geometry.index_map())
        self._old_owned = old_mesh.geometry.index_map().size_local
        self.n_old = int(old_mesh.geometry.index_map().size_global)
        x_old, cells_old, self._old_position = _gather_geometry(old_mesh)
        x_new, cells_new, self._new_position = _gather_geometry(new_mesh)
        self.seconds = self.local_seconds = 0.0
        failure: str | None = None
        if self.comm.rank == 0:
            try:
                self._build(x_old, cells_old, x_new, cells_new)
            except Exception as exc:  # shared as a message before any rank goes on (they would block in `apply`)
                failure = f"{type(exc).__name__}: {exc}"
        failure = self.comm.bcast(failure, root=0)
        if failure is not None:
            raise TransferError(f"building the 3D remesh transfer failed on rank 0: {failure}")

    def _build(self, x_old: Floats, cells_old: Ints, x_new: Floats, cells_new: Ints) -> None:
        from vcell_fenics.core.supermesh import mass_matrix, mixed_mass_matrix

        start = time.perf_counter()
        self.x_old, self.cells_old, self.x_new, self.cells_new = x_old, cells_old, x_new, cells_new
        self.mixed, _ = mixed_mass_matrix(x_old, cells_old, x_new, cells_new)
        self.mass_new = mass_matrix(x_new, cells_new)
        self.m_old = np.asarray(mass_matrix(x_old, cells_old).sum(axis=1)).ravel()
        self.m_new = np.asarray(self.mass_new.sum(axis=1)).ravel()
        self.w = np.asarray(self.mixed.sum(axis=1)).ravel()
        self.covered = self.w > 0.0
        partial = self.w < self.m_new * (1.0 - 1.0e-9)
        self.boundary_faces_new = outward_faces(x_new, cells_new)  # once (the layer and the local maps share it)
        self.layer = partial.copy()
        self.layer[self.boundary_faces_new.ravel()] = True
        self.nearest: Ints | None = None
        if not self.covered.all() and self.covered.any():
            _, nearest = cKDTree(x_new[self.covered]).query(x_new[~self.covered])
            self.nearest = np.asarray(nearest, dtype=np.int64)
        self.seconds = time.perf_counter() - start
        local_start = time.perf_counter()
        if self._correction:
            self._build_local()
        self.local_seconds = time.perf_counter() - local_start

    def _build_local(self) -> None:
        """The local correction's maps: ``uncovered`` (each old node's mass outside the new region); ``spreads`` (for
        8, 16 and 32 receivers: an old node's mass to that many nearest new boundary nodes that face the same way,
        ``n_old · n_new > 0``, and lie within two boundary edges of the nearest such, by their lumped masses; columns
        sum to 1); ``neighbours`` (the nodes sharing a cell, each with itself)."""

        from scipy.sparse import coo_matrix, csr_matrix

        n_new, n_old = len(self.x_new), len(self.x_old)
        self.uncovered = np.clip(self.m_old - np.asarray(self.mixed.sum(axis=0)).ravel(), 0.0, None)
        losing = np.flatnonzero(self.uncovered > 1.0e-14 * self.m_old.max())
        boundary, normals_new = vertex_normals(self.x_new, self.boundary_faces_new)
        old_faces = outward_faces(self.x_old, self.cells_old)
        old_boundary, normals_old = vertex_normals(self.x_old, old_faces)
        edges = self.x_new[self.boundary_faces_new] - np.roll(self.x_new[self.boundary_faces_new], 1, axis=1)
        reach = 2.0 * float(np.median(np.linalg.norm(edges, axis=2)))  # two boundary edges: about two lattice cells
        self.spreads: dict[int, csr_matrix] = {}
        if not (losing.size and boundary.size):
            self.spreads = {k: csr_matrix((n_new, n_old)) for k in _RECEIVERS}
        else:
            # the losing node's direction: its nearest old boundary node's outward normal
            _, nearest_old = cKDTree(self.x_old[old_boundary]).query(self.x_old[losing])
            facing = normals_old[np.asarray(nearest_old)]
            candidates = min(_CANDIDATES, boundary.size)
            distance, near = cKDTree(self.x_new[boundary]).query(self.x_old[losing], k=candidates)
            distance = np.asarray(distance).reshape(len(losing), candidates)
            near = np.asarray(near).reshape(len(losing), candidates)
            agrees = np.einsum("ikd,id->ik", normals_new[near], facing) > 0.0
            first = np.where(agrees, distance, np.inf).min(axis=1, keepdims=True)
            valid = agrees & (distance <= first + reach)
            if not valid.any(axis=1).all():
                missing = int((~valid.any(axis=1)).sum())
                raise ValueError(f"{missing} old nodes losing mass have no new boundary node facing their way nearby")
            order = np.argsort(np.where(valid, distance, np.inf), axis=1, kind="stable")
            for k in _RECEIVERS:
                take = order[:, :k]
                chosen = np.take_along_axis(valid, take, axis=1)
                receivers = boundary[np.take_along_axis(near, take, axis=1)]
                weights = np.where(chosen, self.m_new[receivers], 0.0)
                weights = weights / weights.sum(axis=1, keepdims=True)
                columns = np.repeat(losing, k)
                self.spreads[k] = coo_matrix(
                    (weights.ravel(), (receivers.ravel(), columns)), shape=(n_new, n_old)
                ).tocsr()
        rows = np.repeat(self.cells_new, 4, axis=1).ravel()
        cols = np.tile(self.cells_new, (1, 4)).ravel()
        adjacency = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n_new, n_new)).tocsr()
        adjacency.data[:] = 1.0
        self.neighbours = adjacency

    def _local(self, c_old: Floats, c_new: Floats, projection: Projection) -> tuple[Floats, float] | None:
        """The local correction (the module docstring's step 2) and its largest relative increment, or None when it
        cannot be made locally (the caller then takes the layer factor)."""

        scale = float(self.m_old @ np.abs(c_old))  # Σ m |c|: the round-off scale, a signed field included
        total = float(self.m_old @ c_old)
        base = c_new
        if projection == "lumped":  # the normalization's new-only mass, taken back from each node's neighbourhood
            if c_old.size and c_old.min() < 0.0:
                return None  # a signed field forced to lumped: no sign to keep, the layer factor serves
            held = self.m_new * c_new
            taken = take_back(held, held - self.mixed @ c_old, self.neighbours)
            if taken is None:
                return None
            base = np.where(taken != held, taken / self.m_new, c_new)  # nodes no debt reached keep their value
        # the old-only slivers' mass at the nearest boundary nodes facing the same way: the fewest receivers whose
        # increments stay under _SPIKE of the field's largest value in their neighbourhood
        magnitude = np.abs(c_new)
        neighbourhood = np.asarray(self.neighbours.multiply(magnitude[None, :]).max(axis=1).todense()).ravel()
        floor = 1.0e-6 * float(magnitude.max()) if magnitude.size else 0.0
        for k in _RECEIVERS:
            added = self.spreads[k] @ (self.uncovered * c_old)
            increment = np.abs(added) / self.m_new / np.maximum(neighbourhood, max(floor, 1e-300))
            largest = float(increment.max()) if increment.size else 0.0
            if largest <= _SPIKE:
                break
        else:
            return None
        c: Floats = np.asarray(base + added / self.m_new, dtype=np.float64)  # untouched nodes keep their bits
        if c_old.size and c_old.min() >= 0.0 and c.min() < -NEGATIVE * float(np.abs(c_old).max()):
            return None
        if abs(float(self.m_new @ c) - total) > 1.0e-12 * max(scale, 1e-300):
            return None
        return c, largest

    def project_and_correct(
        self, c_old: Floats, *, lumped: bool | None = None, conserve: bool = True, local: bool = True
    ) -> tuple[Floats, TransferReport]:
        """Rank 0's transfer of the whole-mesh nodal values ``c_old``: ``lumped=None`` takes ADR 016's per-field
        rule, ``True`` or ``False`` forces the lumped or the consistent projection; ``conserve=False`` leaves out the
        correction (the raw projection); ``local=False`` takes the layer factor instead of the local correction."""

        from vcell_fenics.core.supermesh import project

        start = time.perf_counter()
        total = float(self.m_old @ c_old)  # ∫ c_old: a P1 basis function's integral is its lumped mass
        projection: Projection = "consistent"
        if lumped:
            c_new, projection = self._lumped(c_old), "lumped"
        else:
            c_new = project(
                self.x_old, self.cells_old, c_old, self.x_new, self.cells_new, mixed=self.mixed, mass=self.mass_new
            )
            largest = float(np.abs(c_old).max()) if c_old.size else 0.0
            if lumped is None and c_old.size and c_old.min() >= 0.0 and c_new.min() < -NEGATIVE * largest:
                c_new, projection = self._lumped(c_old), "lumped"
        if projection == "lumped" and self.nearest is not None:  # a new-only node: the nearest covered value
            c_new[~self.covered] = c_new[self.covered][self.nearest]
        raw = float(self.m_new @ c_new)
        before = c_new
        how: Correction = "none"
        increment = 0.0
        if conserve and not self._correction:
            raise ValueError(
                "this transfer was built without its correction (correction=False): apply it with conserve=False"
            )
        if conserve:
            corrected = self._local(c_old, c_new, projection) if local else None
            if corrected is not None:
                (c_new, increment), how = corrected, "local"
            else:
                c_new, how = correct(c_new, self.m_new, self.layer, total)
        change = np.abs(c_new - before)
        scale = float(np.abs(c_old).max()) if c_old.size else 1.0
        where = int(np.argmax(change)) if change.size else 0
        report = TransferReport(
            total=total,
            uncorrected=(raw - total) / abs(total) if total != 0.0 else raw,
            layer_share=float(self.layer.mean()) if self.layer.size else 0.0,
            projection=projection,
            correction=(total - raw) / abs(total) if (how != "none" and total != 0.0) else 0.0,
            how=how,
            seconds=time.perf_counter() - start,
            largest_change=float(change[where]) / scale if change.size and scale else 0.0,
            largest_at=tuple(float(v) for v in self.x_new[where]) if change.size else (0.0, 0.0, 0.0),  # type: ignore[arg-type]
            largest_increment=increment,
        )
        return c_new, report

    def _lumped(self, c_old: Floats) -> Floats:
        c_new = np.zeros(len(self.x_new))
        c_new[self.covered] = (self.mixed @ c_old)[self.covered] / self.w[self.covered]
        return c_new

    def apply(
        self,
        u_old: fem.Function,
        V_new: fem.FunctionSpace,
        *,
        lumped: bool | None = None,
        conserve: bool = True,
        local: bool = True,
    ) -> fem.Function:
        """``u_old`` (a scalar P1 field on the old mesh) on ``V_new`` (a scalar P1 space on the new mesh)."""

        old_nodes = _dof_nodes(u_old.function_space)
        owned_dofs = u_old.function_space.dofmap.index_map.size_local
        owned_nodes = old_nodes[:owned_dofs]
        keep = owned_nodes < self._old_owned  # each owned geometry node once, from the rank that owns it
        values = np.asarray(u_old.x.array, dtype=np.float64)[:owned_dofs][keep]
        pieces = self.comm.gather((self._old_l2g[owned_nodes[keep]], values), root=0)
        result: tuple[str, Any] | None = None
        if self.comm.rank == 0:
            try:
                assert pieces is not None
                c_old = np.zeros(self.n_old)
                for ids, vs in pieces:
                    c_old[self._old_position[ids]] = vs  # by canonical position
                full, report = self.project_and_correct(c_old, lumped=lumped, conserve=conserve, local=local)
                _REPORTS.append(report)
                result = ("ok", full[self._new_position])  # back to global geometry order
            except Exception as exc:  # shared as a message: every rank raises below
                result = ("error", f"{type(exc).__name__}: {exc}")
        kind, payload = self.comm.bcast(result, root=0)
        if kind == "error":
            raise TransferError(f"the 3D remesh transfer failed on rank 0: {payload}")
        u_new = fem.Function(V_new, name=u_old.name)
        u_new.x.array[:] = payload[self._new_l2g[_dof_nodes(V_new)]]
        return u_new


def transfer_p1_3d(
    u_old: fem.Function, V_new: fem.FunctionSpace, *, lumped: bool | None = None, conserve: bool = True
) -> fem.Function:
    """``u_old`` (scalar P1 on a tetrahedral mesh) on ``V_new``'s mesh, building a `Transfer3D` for this one field
    (a remesh builds one and applies it to every field)."""

    return Transfer3D(u_old.function_space.mesh, V_new.mesh).apply(u_old, V_new, lumped=lumped, conserve=conserve)


__all__ = [
    "Transfer3D",
    "TransferError",
    "TransferReport",
    "boundary_layer",
    "correct",
    "outward_faces",
    "take_back",
    "take_reports",
    "transfer_p1_3d",
    "vertex_normals",
]
