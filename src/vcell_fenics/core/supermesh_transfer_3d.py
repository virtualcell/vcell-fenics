"""A locally conservative P1 transfer between two tetrahedral meshes of nearly the same region (ADR 025 decision 3.2;
#181), in serial and under MPI.

The 3D remesh (`backend.remesh_3d`) rebuilds a region's surface implicitly and restores its volume, so the new
region ``Ω_new`` and the old ``Ω_old`` differ by slivers about a lattice cell thick, while their interiors coincide.
The transfer is a supermesh (libsupermesh, `core.supermesh`) projection over their overlap, with the slivers' mass
corrected on the boundary layer only:

1. **The projection over the overlap.** ``B[j, i] = ∫_{Ω_old ∩ Ω_new} φ_new_j φ_old_i`` is assembled exactly on the
   supermesh, and ``w_j = Σ_i B[j, i] = ∫_{Ω_old ∩ Ω_new} φ_new_j`` is node ``j``'s covered mass.
   - **Lumped (the default, for positivity):** ``c_j = (B c_old)_j / w_j``, the average of the old field over node
     ``j``'s covered support: a convex combination of old values, so non-negative where the old field is, and where
     the support lies wholly inside the overlap (every interior node) ``w_j`` is its lumped mass ``m_j``, the
     standard lumped projection. On coinciding domains ``Σ_j m_j c_j = Σ B c_old = ∫ c_old``: the total is kept to
     round-off with no correction.
   - **Consistent:** ``M c = B c_old``, second order, reproducing linear fields exactly on coinciding domains; it
     may undershoot, and with mismatched domains ``M⁻¹`` spreads the slivers' deficit inward, so it is not the
     default.
   A node whose support misses the old region entirely (``w_j = 0``, a new-only sliver) takes the value of the
   nearest covered node.
2. **The slivers' mass, on the boundary layer.** The projected total differs from ``∫ c_old`` by the old-only
   slivers' mass, less what the new-only slivers took. That difference is put back on the **boundary layer** only:
   the new nodes whose support is not wholly covered (the slivers are about a lattice cell thick, so these form a band
   about a cell deep) or that lie on the new boundary. The layer is scaled by one factor, which keeps every sign; the
   interior is untouched. Should the layer hold too little of the field for a factor to carry the difference (a
   field vanishing near the boundary), a positive difference is added uniformly over the layer instead, and a
   negative one falls back to scaling the whole field (reported).

Under MPI every rank sends its owned nodes (coordinates, values, by global index) and owned cells (by global node
index) to rank 0, which projects and corrects, and sends every rank the values of its owned and ghost nodes. Every
rank takes part in every collective; the result does not depend on the partition.

Each transfer's report (`TransferReport`) gives the uncorrected relative change of the total, the layer's share of
the nodes, the correction and how it was made, so a run can log it at each remesh.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from dolfinx import fem
from numpy.typing import NDArray
from scipy.spatial import cKDTree

Floats = NDArray[np.float64]
Ints = NDArray[np.int64]

Correction = Literal["none", "layer scaled", "layer added", "global scaled"]


@dataclass(frozen=True)
class TransferReport:
    """One transfer: the old total, the uncorrected relative change of the projected total, the boundary layer's
    share of the new nodes, the relative correction made, and how (`Correction`)."""

    total: float
    uncorrected: float
    layer_share: float
    correction: float
    how: Correction
    seconds: float


_REPORTS: list[TransferReport] = []


def take_reports() -> list[TransferReport]:
    """The reports of the transfers made since the last call (on rank 0; empty elsewhere), and forget them."""

    out = list(_REPORTS)
    _REPORTS.clear()
    return out


def _gather_p1(V: fem.FunctionSpace, values: Floats | None) -> tuple[Floats, Ints, Floats | None, int]:
    """Rank 0's whole-mesh arrays of a scalar P1 space: node coordinates and the values given (by global dof
    index), the cells' global dof indices; and the global node count (on every rank). Other ranks get empties."""

    comm = V.mesh.comm
    index_map = V.dofmap.index_map
    n_owned = index_map.size_local
    to_global = np.asarray(index_map.local_to_global(np.arange(n_owned + index_map.num_ghosts, dtype=np.int32)))
    coords = np.asarray(V.tabulate_dof_coordinates()[:n_owned, :3], dtype=np.float64)
    cell_map = V.mesh.topology.index_map(V.mesh.topology.dim)
    cells = to_global[np.asarray(V.dofmap.list)[: cell_map.size_local]].astype(np.int64)
    owned_globals = to_global[:n_owned].astype(np.int64)
    owned_values = None if values is None else np.asarray(values[:n_owned], dtype=np.float64)
    n_global = int(index_map.size_global)
    pieces = comm.gather((owned_globals, coords, cells, owned_values), root=0)
    if comm.rank != 0:
        return np.empty((0, 3)), np.empty((0, 4), np.int64), None, n_global
    assert pieces is not None
    x = np.empty((n_global, 3))
    v = None if values is None else np.empty(n_global)
    all_cells = []
    for globals_, xs, cs, vs in pieces:
        x[globals_] = xs
        if v is not None and vs is not None:
            v[globals_] = vs
        all_cells.append(cs)
    return x, np.concatenate(all_cells), v, n_global


def _scatter_p1(V: fem.FunctionSpace, full: Floats | None, name: str) -> fem.Function:
    """A Function on ``V`` whose every local node (owned and ghost) takes rank 0's ``full`` value by global index."""

    comm = V.mesh.comm
    full = comm.bcast(full, root=0)
    index_map = V.dofmap.index_map
    to_global = np.asarray(
        index_map.local_to_global(np.arange(index_map.size_local + index_map.num_ghosts, dtype=np.int32))
    )
    u = fem.Function(V, name=name)
    assert full is not None
    u.x.array[:] = full[to_global]
    return u


def _lumped_masses(x: Floats, cells: Ints) -> Floats:
    from vcell_fenics.core.supermesh import mass_matrix

    return np.asarray(mass_matrix(x, cells).sum(axis=1)).ravel()


def project_and_correct(
    x_old: Floats,
    cells_old: Ints,
    c_old: Floats,
    x_new: Floats,
    cells_new: Ints,
    *,
    lumped: bool = True,
    conserve: bool = True,
    rel_tol: float = 1.0e-9,
) -> tuple[Floats, TransferReport]:
    """The transfer on whole-mesh arrays (the module docstring): ``c_old`` on ``(x_old, cells_old)`` to the nodes of
    ``(x_new, cells_new)``. ``conserve=False`` leaves out the boundary layer's correction (the raw projection)."""

    import time

    from vcell_fenics.core.supermesh import mixed_mass_matrix, project

    start = time.perf_counter()
    mixed, _covered = mixed_mass_matrix(x_old, cells_old, x_new, cells_new)
    m_old = _lumped_masses(x_old, cells_old)
    m_new = _lumped_masses(x_new, cells_new)
    total = float(m_old @ c_old)  # ∫ c_old: a P1 basis function's integral is its lumped mass
    w = np.asarray(mixed.sum(axis=1)).ravel()  # each new node's covered mass
    partial = w < m_new * (1.0 - rel_tol)
    covered = w > 0.0
    if lumped:
        c_new = np.zeros(len(x_new))
        c_new[covered] = (mixed @ c_old)[covered] / w[covered]
    else:
        c_new = project(x_old, cells_old, c_old, x_new, cells_new, mixed=mixed)
    if not covered.all() and covered.any():  # a new-only sliver: the nearest covered node's value
        _, nearest = cKDTree(x_new[covered]).query(x_new[~covered])
        c_new[~covered] = c_new[covered][nearest]
    raw = float(m_new @ c_new)
    uncorrected = (raw - total) / abs(total) if total != 0.0 else raw
    # the boundary layer: the nodes whose support is not wholly covered (the slivers' width) or on the new boundary
    tets = cells_new
    faces = np.sort(
        np.concatenate([tets[:, [1, 2, 3]], tets[:, [0, 2, 3]], tets[:, [0, 1, 3]], tets[:, [0, 1, 2]]]), axis=1
    )
    unique_faces, counts = np.unique(faces, axis=0, return_counts=True)
    layer = partial.copy()
    layer[unique_faces[counts == 1].ravel()] = True
    difference = total - raw
    how: Correction = "none"
    if conserve and abs(difference) > 1.0e-14 * max(abs(total), 1e-300):
        held = float(m_new[layer] @ c_new[layer])
        if held != 0.0 and 1.0 + difference / held > 0.5:
            c_new[layer] *= 1.0 + difference / held
            how = "layer scaled"
        elif difference > 0.0:
            c_new[layer] += difference / float(m_new[layer].sum())
            how = "layer added"
        elif raw != 0.0:
            c_new *= total / raw
            how = "global scaled"
    report = TransferReport(
        total=total,
        uncorrected=uncorrected,
        layer_share=float(layer.mean()) if len(layer) else 0.0,
        correction=(difference / abs(total) if total != 0.0 else difference) if how != "none" else 0.0,
        how=how,
        seconds=time.perf_counter() - start,
    )
    return c_new, report


def transfer_p1_3d(
    u_old: fem.Function, V_new: fem.FunctionSpace, *, lumped: bool = True, conserve: bool = True
) -> fem.Function:
    """``u_old`` (scalar P1 on a tetrahedral mesh) on ``V_new``'s mesh by the module docstring's transfer, on any
    number of ranks (gathered to rank 0). The report is kept for `take_reports`."""

    old_values = np.asarray(u_old.x.array, dtype=np.float64)
    x_old, cells_old, c_old, _ = _gather_p1(u_old.function_space, old_values)
    x_new, cells_new, _, _ = _gather_p1(V_new, None)
    full: Floats | None = None
    if V_new.mesh.comm.rank == 0:
        assert c_old is not None
        full, report = project_and_correct(x_old, cells_old, c_old, x_new, cells_new, lumped=lumped, conserve=conserve)
        _REPORTS.append(report)
    return _scatter_p1(V_new, full, u_old.name)


__all__ = ["TransferReport", "project_and_correct", "take_reports", "transfer_p1_3d"]
