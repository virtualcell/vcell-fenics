"""The 3D moving membrane's normal as a local quadratic fit (vcell-fenics ADR 029 decisions 1 (b), 2, 4 and 5).

On a 3D front moved by ``s · geom.normal`` the membrane's species ride the nodes (``v = w``, ADR 014), so each
node's dilution rate is that of the nodal velocity field. The area-weighted vertex normal (`BoundaryNormal`) is
wrong by O(h) at a node of valence 5 or 7, mostly tangentially, and that tangential noise has an O(1) surface
divergence: each node's dilution rate erred by up to 0.44 of ``2a/R`` on an expanding sphere, not falling with h
(ADR 029, Context). The normal here is the normal of a **local quadratic height-function fit** (Jiao & Zha 2008's
least-squares local polynomial fit): at each node, in the frame of its area-weighted normal ``n_a`` (tangents
``t₁, t₂``), the neighbours' offsets ``(U, V, Z)`` are fitted by ``Z ≈ c₀U + c₁V + c₂U² + c₃UV + c₄V²`` (through
the node, unweighted least squares), and the normal is ``n_a − c₀t₁ − c₁t₂``, normalized. A quadratic fit is
second order whatever the valence, given at least five points.

The stencil and the failure policy (decision 5 (ii), structural guards only):
- the node's **1-ring** (its edge neighbours); a node with fewer than ``MIN_VALENCE`` = 5 neighbours takes its
  **2-ring**;
- a **rank-deficient** fit, or a fitted normal more than ``FALLBACK_ANGLE`` (0.35 rad, 20°) from ``n_a`` (a fold,
  a crease, a surface the mesh does not resolve), keeps ``n_a`` at that node.

**The resolution diagnostic** (decision 5): ``h·κ``, the fit's span (its farthest neighbour in the tangent plane)
times the fit's largest principal curvature (of the Hessian ``[[2c₂, c₃], [c₃, 2c₄]]``), largest over the nodes,
and the number of nodes that fell back. Above ``H_KAPPA_WARNING`` = 1 the membrane is not resolved and the run's log
warns. Each evaluation is recorded process-wide (`record`); the runner resets the record at a run's start and puts
the run's largest in its summary (`summary`), as `front_step` does for the step ratio.

**Where it is computed** (decision 4 (a)): on rank 0 (`SurfaceFit`): the simplices gathered once per mesh (the
topology is fixed between remeshes, so the stencils are built once and cached; a remesh builds a new mesh and a
new `SurfaceFit`), the coordinates and area-weighted normals gathered at each evaluation, the fits batched (one
stacked SVD of the padded stencils), and the normals scattered back to every rank's owned and ghost nodes by global
index.

References: Jiao X, Zha H. Consistent computation of first- and second-order differential quantities for surface
meshes. *Proc. ACM Symp. Solid and Physical Modeling* 159–170 (2008) (*not read here*; the method as ADR 029
cites it)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from mpi4py import MPI
from numpy.typing import NDArray
from scipy.sparse import coo_matrix, csr_matrix

MIN_VALENCE = 5
"""A node with fewer neighbours than this fits over its 2-ring (five coefficients need five points)."""

FALLBACK_ANGLE = 0.35
"""Radians (20°): a fitted normal farther than this from the area-weighted one is not kept (decision 5 (ii))."""

H_KAPPA_WARNING = 1.0
"""Above this ``h·κ`` the membrane does not resolve its curvature, and the run's log warns (decision 5)."""

DESCRIPTION = "quadratic fit over the 1-ring (vcell-fenics ADR 029)"
"""How the run summary names the 3D moving membrane's ``geom.normal`` (decision 8)."""

WARNING = (
    f"the moving membrane's largest h·κ (fit span × fitted curvature) exceeds {H_KAPPA_WARNING:g}: the mesh does not "
    "resolve the membrane's curvature there, and its normal, and so its species' dilution, are not accurate "
    "(vcell-fenics ADR 029 decision 5); a smaller h is advised"
)

_RANK_TOLERANCE = 1.0e-3  # smallest/largest singular value of the span-scaled design matrix below which a fit is
# rejected: a condition number above 1e3. Measured (ADR 029 implementation notes): ≥ 0.22 on every resolved mesh,
# fresh or moved through a remesh; 6.1e-3 at worst on the unresolved (0.6, 0.5, 0.05) level 3


class NormalFitFailed(RuntimeError):
    """The fitted normal could not be computed (a non-finite coordinate or normal, or the fit itself failed): raised
    on every rank alike, so no rank is left waiting in a collective."""


@dataclass(frozen=True)
class FitReport:
    """One evaluation's diagnostic: the largest ``h·κ`` over the nodes, the nodes that kept the area-weighted normal,
    the nodes that fitted over their 2-ring, and the nodes fitted."""

    h_kappa_max: float
    fallbacks: int
    two_ring: int
    nodes: int


class Stencils:
    """Each node's fit stencil, padded: ``index[i, :count[i]]`` its 1-ring, or its 2-ring if it has fewer than
    `MIN_VALENCE` neighbours (built once per mesh)."""

    def __init__(self, triangles: NDArray[np.integer], n_nodes: int) -> None:
        tri = np.asarray(triangles, dtype=np.int64).reshape((-1, 3))
        rows = np.concatenate([tri[:, 0], tri[:, 1], tri[:, 2], tri[:, 1], tri[:, 2], tri[:, 0]])
        cols = np.concatenate([tri[:, 1], tri[:, 2], tri[:, 0], tri[:, 0], tri[:, 1], tri[:, 2]])
        adjacency = coo_matrix((np.ones(rows.size), (rows, cols)), shape=(n_nodes, n_nodes)).tocsr()
        adjacency.data[:] = 1.0
        valence = np.diff(adjacency.indptr)
        few = np.flatnonzero((valence > 0) & (valence < MIN_VALENCE))
        indptr, indices = adjacency.indptr, adjacency.indices
        lists: list[NDArray[np.int64]] = [indices[indptr[i] : indptr[i + 1]] for i in range(n_nodes)]
        self.two_ring = np.zeros(n_nodes, dtype=bool)
        if few.size:
            two: csr_matrix = (adjacency[few] @ adjacency + adjacency[few]).tocsr()
            for k, i in enumerate(few.tolist()):
                ring = two.indices[two.indptr[k] : two.indptr[k + 1]]
                lists[i] = ring[ring != i]
            self.two_ring[few] = True
        self.count = np.array([len(r) for r in lists], dtype=np.int64)
        width = max(int(self.count.max()) if n_nodes else 0, 5)
        self.index = np.zeros((n_nodes, width), dtype=np.int64)
        self.mask = np.zeros((n_nodes, width), dtype=bool)
        for i, ring in enumerate(lists):
            self.index[i, : len(ring)] = ring
            self.mask[i, : len(ring)] = True  # a padded entry reads node 0, masked out


def fit_normals(
    x: NDArray[np.floating], area_normal: NDArray[np.floating], stencils: Stencils
) -> tuple[NDArray[np.float64], FitReport]:
    """Each node's fitted unit normal (module docstring), vectorized over the nodes: ``x`` the nodes' coordinates,
    ``area_normal`` their area-weighted unit normals (orientation and frame), both node-major. A node with no
    neighbours (not on the surface) keeps ``area_normal``."""

    x = np.asarray(x, dtype=np.float64)
    a = np.asarray(area_normal, dtype=np.float64)
    bad = ~(np.isfinite(x).all(axis=1) & np.isfinite(a).all(axis=1))
    if bad.any():
        raise NormalFitFailed(
            f"the moving membrane's fitted normal (vcell-fenics ADR 029): {int(bad.sum())} node(s) have a non-finite "
            "coordinate or area-weighted normal"
        )
    a = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-300)
    n = len(x)
    e = np.zeros_like(a)
    use_x = np.abs(a[:, 0]) < 0.9
    e[use_x, 0] = 1.0
    e[~use_x, 1] = 1.0
    t1 = np.cross(a, e)
    t1 /= np.maximum(np.linalg.norm(t1, axis=1, keepdims=True), 1e-300)
    t2 = np.cross(a, t1)
    mask = stencils.mask
    d = (x[stencils.index] - x[:, None, :]) * mask[..., None]
    U = np.einsum("nkd,nd->nk", d, t1)
    V = np.einsum("nkd,nd->nk", d, t2)
    Z = np.einsum("nkd,nd->nk", d, a)
    span = np.sqrt(U * U + V * V).max(axis=1)
    scale = np.where(span > 0.0, span, 1.0)[:, None]
    Us, Vs, Zs = U / scale, V / scale, Z / scale
    design = np.stack([Us, Vs, Us * Us, Us * Vs, Vs * Vs], axis=2) * mask[..., None]
    u_, s, vt = np.linalg.svd(design, full_matrices=False)
    full_rank = (stencils.count >= 5) & (s[:, -1] > _RANK_TOLERANCE * np.maximum(s[:, 0], 1e-300))
    inverse = np.where(full_rank[:, None], 1.0 / np.where(s > 0.0, s, 1.0), 0.0)
    coefficients = np.einsum("nji,nj->ni", vt, inverse * np.einsum("nkj,nk->nj", u_, Zs))
    fitted = a - coefficients[:, 0, None] * t1 - coefficients[:, 1, None] * t2
    fitted /= np.linalg.norm(fitted, axis=1, keepdims=True)
    angle = np.arccos(np.clip(np.einsum("nd,nd->n", fitted, a), -1.0, 1.0))
    keep = full_rank & (angle <= FALLBACK_ANGLE)
    result = np.where(keep[:, None], fitted, a)
    # the fit's curvature in unscaled coordinates: Z = span·(c₂ (U/span)² + …), so each quadratic coefficient / span
    c2, c3, c4 = (coefficients[:, k] / scale[:, 0] for k in (2, 3, 4))
    mean, half_gap = c2 + c4, np.sqrt((c2 - c4) ** 2 + c3 * c3)
    kappa = np.maximum(np.abs(mean + half_gap), np.abs(mean - half_gap))  # |eigenvalues of [[2c₂, c₃], [c₃, 2c₄]]|
    h_kappa = np.where(full_rank, span * kappa, 0.0)
    on_surface = stencils.count > 0
    report = FitReport(
        h_kappa_max=float(h_kappa.max()) if n else 0.0,
        fallbacks=int(np.count_nonzero(on_surface & ~keep)),
        two_ring=int(np.count_nonzero(stencils.two_ring)),
        nodes=int(np.count_nonzero(on_surface)),
    )
    return result, report


class SurfaceFit:
    """The fit under MPI (decision 4 (a)): rank 0 holds the surface's triangles, by global node index, and its
    stencils; each evaluation gathers the owned nodes' coordinates and area-weighted normals to rank 0, fits there and
    scatters the normals back to each rank's local nodes, owned and ghost, by global index. Collective.

    ``local_globals`` are the global indices of this rank's surface nodes (owned and ghost, the rows of the arrays
    `__call__` takes), ``owned`` which of them this rank owns, and ``triangles`` this rank's share of the surface's
    triangles, as global indices (each triangle on one rank)."""

    def __init__(
        self,
        comm: MPI.Comm,
        local_globals: NDArray[np.integer],
        owned: NDArray[np.bool_],
        triangles: NDArray[np.integer],
    ) -> None:
        self._comm = comm
        self._globals = np.asarray(local_globals, dtype=np.int64)
        self._owned = np.asarray(owned, dtype=bool)
        gathered = comm.gather((np.asarray(triangles, dtype=np.int64).reshape((-1, 3)), self._globals), root=0)
        self._stencils: Stencils | None = None
        self._nodes: NDArray[np.int64] | None = None  # rank 0: the surface's global indices, sorted
        self._requests: list[NDArray[np.int64]] = []  # rank 0: each rank's local nodes, as compact indices
        if comm.rank == 0:
            assert gathered is not None
            all_triangles = np.concatenate([g[0] for g in gathered], axis=0)
            nodes = np.unique(np.concatenate([all_triangles.ravel(), *[g[1] for g in gathered]]))
            self._nodes = nodes
            self._stencils = Stencils(np.searchsorted(nodes, all_triangles), len(nodes))
            self._requests = [np.searchsorted(nodes, g[1]) for g in gathered]

    def __call__(
        self, xyz: NDArray[np.floating], area_normal: NDArray[np.floating]
    ) -> tuple[NDArray[np.float64], FitReport]:
        """The fitted normals at this rank's surface nodes (rows as ``local_globals``), and the evaluation's report
        (the same on every rank). ``xyz`` and ``area_normal`` are read at the owned rows only."""

        own = self._owned
        pieces = self._comm.gather(
            (self._globals[own], np.asarray(xyz, dtype=np.float64)[own, :3], np.asarray(area_normal)[own, :3]), root=0
        )
        outgoing: list[NDArray[np.float64]] | None = None
        outcome: tuple[str, Any] = ("", None)
        if self._comm.rank == 0:
            assert pieces is not None and self._nodes is not None and self._stencils is not None
            try:
                size = len(self._nodes)
                x, normal = np.zeros((size, 3)), np.zeros((size, 3))
                where = np.searchsorted(self._nodes, np.concatenate([p[0] for p in pieces]))
                x[where] = np.concatenate([p[1] for p in pieces], axis=0)
                normal[where] = np.concatenate([p[2] for p in pieces], axis=0)
                fitted, fit_report = fit_normals(x, normal, self._stencils)
                outgoing = [fitted[request] for request in self._requests]
                outcome = ("ok", fit_report)
            except NormalFitFailed as error:
                outcome = ("error", str(error))
            except Exception as error:  # broadcast, so no rank is left waiting in the scatter
                outcome = ("error", f"the moving membrane's fitted normal (vcell-fenics ADR 029): {error!r}")
        kind, value = self._comm.bcast(outcome, root=0)
        if kind == "error":
            raise NormalFitFailed(value)
        report: FitReport = value
        local: NDArray[np.float64] = self._comm.scatter(outgoing, root=0)
        record(report)
        return local, report


# --- the run's record (process-wide, one run at a time, as `front_step`'s) ------------------------------------------
_largest: FitReport | None = None
_fallbacks_max = 0
_evaluations = 0


def reset() -> None:
    """Forget every evaluation: the start of a run."""

    global _largest, _fallbacks_max, _evaluations
    _largest, _fallbacks_max, _evaluations = None, 0, 0


def record(report: FitReport) -> None:
    """Record one evaluation (the same on every rank)."""

    global _largest, _fallbacks_max, _evaluations
    _evaluations += 1
    _fallbacks_max = max(_fallbacks_max, report.fallbacks)
    if _largest is None or report.h_kappa_max > _largest.h_kappa_max:
        _largest = report


def summary() -> dict[str, object]:
    """The run summary's keys (decisions 5 and 8), empty if no 3D normal was fitted in this run."""

    if _largest is None:
        return {}
    keys: dict[str, object] = {
        "normal_3d": DESCRIPTION,
        "normal_fit_h_kappa_max": _largest.h_kappa_max,
        "normal_fit_fallback_nodes_max": _fallbacks_max,
        "normal_fit_evaluations": _evaluations,
    }
    if _largest.h_kappa_max > H_KAPPA_WARNING:
        keys["normal_fit_note"] = WARNING
    return keys


def warn_needed() -> bool:
    """Whether the run so far has gone above `H_KAPPA_WARNING`."""

    return _largest is not None and _largest.h_kappa_max > H_KAPPA_WARNING


__all__ = [
    "DESCRIPTION",
    "FALLBACK_ANGLE",
    "H_KAPPA_WARNING",
    "MIN_VALENCE",
    "WARNING",
    "FitReport",
    "NormalFitFailed",
    "Stencils",
    "SurfaceFit",
    "fit_normals",
    "record",
    "reset",
    "summary",
    "warn_needed",
]
