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
   A node whose support misses the old region entirely (``w_j = 0``, a new-only sliver) takes the value of the
   nearest covered node.
2. **The slivers' mass, on the boundary layer.** The projected total differs from ``∫ c_old`` by the old-only
   slivers' mass, less what the new-only slivers took. That difference is put back on the **boundary layer** only:
   the new nodes whose support is not wholly covered (the slivers are about a lattice cell thick, so these form a band
   about a cell deep) or that lie on the new boundary. The layer is scaled by one factor between 0.5 and 2, which
   keeps every sign; the interior is untouched. Where that cannot carry the difference (a field vanishing near the
   boundary): a positive difference scales the layer by at most 2 and adds the rest uniformly over it, by mass
   ("layer added"); a negative one scales the whole field ("global scaled"), or, the projected field being zero,
   is added uniformly over it ("global added"). The way taken is reported, never silent.

The supermesh, ``B`` and the masses are built once per pair of meshes (`Transfer3D`) and applied to every field: each
species' component and the previous step's field, as ADR 016's transfer does per compartment.

Under MPI every rank sends its owned geometry nodes (coordinates, by global index) and owned cells to rank 0, once per
pair of meshes, and each field's owned node values per application. Rank 0 projects and corrects, and every rank
receives the values of its owned and ghost nodes. Every rank takes part in every collective; a failure on rank 0 is
raised on every rank (as a message, which always pickles). The result does not depend on the partition.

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

Correction = Literal["none", "layer scaled", "layer added", "global scaled", "global added"]
Projection = Literal["consistent", "lumped"]

# a projected field "goes negative" below this (relative to max |u|), as in `backend.partition_remesh`
NEGATIVE = 1.0e-12
# the boundary layer's factor stays within [1 / _CAP, _CAP]
_CAP = 2.0


class TransferError(RuntimeError):
    """The transfer failed on rank 0 (raised on every rank)."""


@dataclass(frozen=True)
class TransferReport:
    """One field's transfer: the old total, the uncorrected relative change of the projected total, the boundary
    layer's share of the new nodes, the projection used, the relative correction made, and how (`Correction`)."""

    total: float
    uncorrected: float
    layer_share: float
    projection: Projection
    correction: float
    how: Correction
    seconds: float


_REPORTS: list[TransferReport] = []


def take_reports() -> list[TransferReport]:
    """The reports of the transfers made since the last call (on rank 0; empty elsewhere), and forget them."""

    out = list(_REPORTS)
    _REPORTS.clear()
    return out


def _local_to_global(index_map: Any) -> Ints:
    n = index_map.size_local + index_map.num_ghosts
    return np.asarray(index_map.local_to_global(np.arange(n, dtype=np.int32)), dtype=np.int64)


def _gather_geometry(mesh: Any) -> tuple[Floats, Ints]:
    """Rank 0's whole mesh by global geometry index: the node coordinates and every rank's owned cells (empties
    elsewhere)."""

    geometry_map = mesh.geometry.index_map()
    to_global = _local_to_global(geometry_map)
    owned = geometry_map.size_local
    n_cells = mesh.topology.index_map(mesh.topology.dim).size_local
    cells = to_global[np.asarray(mesh.geometry.dofmap)[:n_cells]]
    x = np.asarray(mesh.geometry.x, dtype=np.float64)[:owned, :3]
    pieces = mesh.comm.gather((to_global[:owned], x, cells), root=0)
    if mesh.comm.rank != 0:
        return np.empty((0, 3)), np.empty((0, 4), dtype=np.int64)
    assert pieces is not None
    points = np.empty((int(geometry_map.size_global), 3))
    for ids, xs, _ in pieces:
        points[ids] = xs
    return points, np.concatenate([c for _, _, c in pieces]).astype(np.int64)


def _dof_nodes(V: fem.FunctionSpace) -> Ints:
    """Each local dof's local geometry node, for a scalar P1 space (a P1 dof sits on a vertex: the cell's dofs and
    geometry nodes are listed in the same order)."""

    mesh = V.mesh
    dofs = np.asarray(V.dofmap.list)
    nodes = np.asarray(mesh.geometry.dofmap)
    out = np.full(V.dofmap.index_map.size_local + V.dofmap.index_map.num_ghosts, -1, dtype=np.int64)
    out[dofs.ravel()] = nodes.ravel()
    return out


def boundary_layer(cells: Ints, partial: Bools) -> Bools:
    """The nodes not wholly covered (``partial``) or on the boundary of the tetrahedral mesh ``cells``."""

    faces = np.sort(
        np.concatenate([cells[:, [1, 2, 3]], cells[:, [0, 2, 3]], cells[:, [0, 1, 3]], cells[:, [0, 1, 2]]]), axis=1
    )
    unique_faces, counts = np.unique(faces, axis=0, return_counts=True)
    layer = partial.copy()
    layer[unique_faces[counts == 1].ravel()] = True
    return layer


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
    layer, on rank 0) and applied to any number of scalar P1 fields (the module docstring)."""

    def __init__(self, old_mesh: Any, new_mesh: Any) -> None:
        from vcell_fenics.core.supermesh import mass_matrix, mixed_mass_matrix

        self.comm = new_mesh.comm
        self.old_mesh, self.new_mesh = old_mesh, new_mesh
        self._old_l2g = _local_to_global(old_mesh.geometry.index_map())
        self._new_l2g = _local_to_global(new_mesh.geometry.index_map())
        self._old_owned = old_mesh.geometry.index_map().size_local
        self.n_old = int(old_mesh.geometry.index_map().size_global)
        x_old, cells_old = _gather_geometry(old_mesh)
        x_new, cells_new = _gather_geometry(new_mesh)
        self.seconds = 0.0
        if self.comm.rank != 0:
            return
        start = time.perf_counter()
        self.x_old, self.cells_old, self.x_new, self.cells_new = x_old, cells_old, x_new, cells_new
        self.mixed, _ = mixed_mass_matrix(x_old, cells_old, x_new, cells_new)
        self.mass_new = mass_matrix(x_new, cells_new)
        self.m_old = np.asarray(mass_matrix(x_old, cells_old).sum(axis=1)).ravel()
        self.m_new = np.asarray(self.mass_new.sum(axis=1)).ravel()
        self.w = np.asarray(self.mixed.sum(axis=1)).ravel()
        self.covered = self.w > 0.0
        partial = self.w < self.m_new * (1.0 - 1.0e-9)
        self.layer = boundary_layer(cells_new, partial)
        self.nearest: Ints | None = None
        if not self.covered.all() and self.covered.any():
            _, nearest = cKDTree(x_new[self.covered]).query(x_new[~self.covered])
            self.nearest = np.asarray(nearest, dtype=np.int64)
        self.seconds = time.perf_counter() - start

    def project_and_correct(
        self, c_old: Floats, *, lumped: bool | None = None, conserve: bool = True
    ) -> tuple[Floats, TransferReport]:
        """Rank 0's transfer of the whole-mesh nodal values ``c_old``: ``lumped=None`` takes ADR 016's per-field
        rule, ``True`` or ``False`` forces the lumped or the consistent projection; ``conserve=False`` leaves out the
        boundary layer's correction (the raw projection)."""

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
        if self.nearest is not None:  # a new-only sliver: the nearest covered node's value
            c_new[~self.covered] = c_new[self.covered][self.nearest]
        raw = float(self.m_new @ c_new)
        how: Correction = "none"
        if conserve:
            c_new, how = correct(c_new, self.m_new, self.layer, total)
        report = TransferReport(
            total=total,
            uncorrected=(raw - total) / abs(total) if total != 0.0 else raw,
            layer_share=float(self.layer.mean()) if self.layer.size else 0.0,
            projection=projection,
            correction=(total - raw) / abs(total) if (how != "none" and total != 0.0) else 0.0,
            how=how,
            seconds=time.perf_counter() - start,
        )
        return c_new, report

    def _lumped(self, c_old: Floats) -> Floats:
        c_new = np.zeros(len(self.x_new))
        c_new[self.covered] = (self.mixed @ c_old)[self.covered] / self.w[self.covered]
        return c_new

    def apply(
        self, u_old: fem.Function, V_new: fem.FunctionSpace, *, lumped: bool | None = None, conserve: bool = True
    ) -> fem.Function:
        """``u_old`` (a scalar P1 field on the old mesh) on ``V_new`` (a scalar P1 space on the new mesh)."""

        old_nodes = _dof_nodes(u_old.function_space)
        owned_dofs = u_old.function_space.dofmap.index_map.size_local
        local = old_nodes[:owned_dofs]
        keep = local < self._old_owned  # each owned geometry node once, from the rank that owns it
        values = np.asarray(u_old.x.array, dtype=np.float64)[:owned_dofs][keep]
        pieces = self.comm.gather((self._old_l2g[local[keep]], values), root=0)
        result: tuple[str, Any] | None = None
        if self.comm.rank == 0:
            try:
                assert pieces is not None
                c_old = np.zeros(self.n_old)
                for ids, vs in pieces:
                    c_old[ids] = vs
                full, report = self.project_and_correct(c_old, lumped=lumped, conserve=conserve)
                _REPORTS.append(report)
                result = ("ok", full)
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
    "take_reports",
    "transfer_p1_3d",
]
