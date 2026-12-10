"""The shape a moving membrane must have: one closed curve in 2D, one closed surface in 3D (ADR 025 decision 2).

The moving paths carry one moving membrane that bounds one region: the slide and the contact check (ADR 014,
ADR 016) walk it as one loop, and the remeshes rebuild the region from it. A segmentation often gives something
else, and so can an analytic geometry: a pocket of the outside label inside the cell (two nested curves), the
cell's label in several pieces (curves side by side), a cell cut by the box (an open curve), or two parts that
touch along a vertex or an edge. This module says which, from the realized membrane mesh, so the runner can
refuse it by name before anything is assembled.

The check is written once for both dimensions. The membrane is a set of simplices of dimension ``d − 1`` in
``d``-space (segments in 2D, triangles in 3D); a *ridge* is a face of one of them (a vertex of a segment, an edge
of a triangle). A closed curve or surface has every ridge on exactly two simplices and is connected. A ridge on
one simplex is where the membrane ends (on the box); a ridge on more than two is where it touches itself. With
several closed components, each is oriented consistently (the boundary chain of a closed component sums to zero
on every ridge) and one encloses another when its winding number at the other's vertex is ±1 (the angle sum in
2D, the solid-angle sum of Van Oosterom and Strackee 1983 in 3D): nested components are holes, the others
pieces.

Under MPI each rank sends its owned membrane cells, as global geometry-node indices with their coordinates, to
rank 0, which decides and broadcasts the verdict: one check for serial and parallel runs, independent of the
slide (which runs on one process only).

Van Oosterom, A. and Strackee, J. (1983). The solid angle of a plane triangle. *IEEE Transactions on Biomedical
Engineering* BME-30(2), 125–126.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import factorial
from typing import Any

import numpy as np
from mpi4py import MPI
from numpy.typing import NDArray
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

IntArray = NDArray[np.int64]
FloatArray = NDArray[np.float64]


class MembraneShapeError(ValueError):
    """The moving membrane is not one closed curve (2D) or surface (3D); the message says what it is instead."""


@dataclass(frozen=True)
class MembraneShape:
    """What a membrane mesh is, topologically.

    ``open_ridges`` are ridges on one simplex (the membrane ends there: on the box, or where the region meets a
    third subvolume); ``branching_ridges`` on more than two, and ``pinched_vertices`` (3D) vertices whose triangles
    do not form one fan, where two parts of the surface meet at a single point (it touches itself either way).
    ``components`` counts the connected pieces. When the membrane is a union of
    closed manifolds, ``enclosed`` is each component's enclosed area (2D) or volume (3D), and ``inside[i]`` the
    component that ``i`` lies inside, if any (the innermost such)."""

    dim: int
    components: int
    open_ridges: int
    branching_ridges: int
    enclosed: tuple[float, ...] = ()
    inside: tuple[int | None, ...] = ()
    pinched_vertices: int = 0
    # a point of each open ridge (or, if none, of each branching ridge or pinched vertex): where to look
    ridge_points: FloatArray = field(default_factory=lambda: np.zeros((0, 0)))

    @property
    def closed(self) -> bool:
        return (
            self.components == 1 and self.open_ridges == 0 and self.branching_ridges == 0 and self.pinched_vertices == 0
        )

    @property
    def holes(self) -> int:
        return sum(1 for parent in self.inside if parent is not None)


def _ridges(cells: IntArray) -> tuple[IntArray, IntArray, IntArray, IntArray]:
    """Each cell's ridges (sorted vertex tuples), as (ridge id per cell-ridge, cell per cell-ridge, sign, the
    distinct ridges' vertices): the
    sign is the orientation the cell induces on the ridge relative to its sorted order, so that a consistently
    oriented closed component has its ridge signs summing to zero."""

    n, k = cells.shape
    faces = []
    signs = []
    for i in range(k):
        face = np.delete(cells, i, axis=1)
        order = np.argsort(face, axis=1)
        sorted_face = np.take_along_axis(face, order, axis=1)
        # the parity of the permutation that sorts the face, times (−1)^i from the boundary operator
        parity = np.ones(n, dtype=np.int64)
        for a in range(order.shape[1]):
            for b in range(a + 1, order.shape[1]):
                parity *= np.where(order[:, a] > order[:, b], -1, 1)
        faces.append(sorted_face)
        signs.append(parity * (-1) ** i)
    all_faces = np.concatenate(faces, axis=0)
    owner = np.tile(np.arange(n, dtype=np.int64), k)
    sign = np.concatenate(signs)
    unique, ridge = np.unique(all_faces, axis=0, return_inverse=True)
    return ridge.reshape(-1).astype(np.int64), owner, sign.astype(np.int64), unique.astype(np.int64)


def _orient(cells: IntArray, ridge: IntArray, owner: IntArray, sign: IntArray, n_ridges: int) -> IntArray | None:
    """Flip cells so every manifold ridge's two signs cancel; ``None`` if a component is not orientable."""

    n = cells.shape[0]
    flip = np.zeros(n, dtype=np.int64)  # 0 unset, ±1 the factor
    by_ridge: list[list[int]] = [[] for _ in range(n_ridges)]
    for j, r in enumerate(ridge):
        by_ridge[r].append(j)
    by_cell: list[list[int]] = [[] for _ in range(n)]
    for j, c in enumerate(owner):
        by_cell[c].append(j)
    for start in range(n):
        if flip[start]:
            continue
        flip[start] = 1
        stack = [start]
        while stack:
            c = stack.pop()
            for j in by_cell[c]:
                entries = by_ridge[ridge[j]]
                if len(entries) != 2:
                    continue
                other = entries[0] if entries[1] == j else entries[1]
                d = int(owner[other])
                want = -flip[c] * sign[j] * sign[other]  # flip[d]·sign[other] = −flip[c]·sign[j]
                if flip[d] == 0:
                    flip[d] = want
                    stack.append(d)
                elif flip[d] != want:
                    return None
    oriented = cells.copy()
    swap = flip < 0
    oriented[swap, 0], oriented[swap, 1] = cells[swap, 1], cells[swap, 0]
    return oriented


def _signed_measure(points: FloatArray, cells: IntArray) -> float:
    """The signed area (2D) or volume (3D) an oriented closed curve or surface encloses: the sum of
    ``det(x_0, …, x_{d−1}) / d!`` over its simplices (the origin as the cone's apex)."""

    d = points.shape[1]
    stacked = points[cells]  # (n, d, d)
    return float(np.linalg.det(stacked).sum() / factorial(d))


def _winding(points: FloatArray, cells: IntArray, x: FloatArray) -> float:
    """The winding number of an oriented closed curve (2D) or surface (3D) about the point ``x``."""

    rel = points[cells] - x  # (n, d, d)
    if points.shape[1] == 2:
        a, b = rel[:, 0, :], rel[:, 1, :]
        angle = np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(axis=1))
        return float(angle.sum() / (2.0 * np.pi))
    a, b, c = rel[:, 0, :], rel[:, 1, :], rel[:, 2, :]
    la, lb, lc = (np.linalg.norm(v, axis=1) for v in (a, b, c))
    numerator = np.einsum("ij,ij->i", a, np.cross(b, c))
    denominator = la * lb * lc + (a * b).sum(axis=1) * lc + (a * c).sum(axis=1) * lb + (b * c).sum(axis=1) * la
    return float((2.0 * np.arctan2(numerator, denominator)).sum() / (4.0 * np.pi))


def _pinched_vertices(
    cells: IntArray, ridge: IntArray, owner: IntArray, count: IntArray, ridge_vertices: IntArray
) -> list[int]:
    """The vertices of a triangulated surface whose triangles do not form one fan (3D): around a manifold vertex
    the triangles that share it are joined, edge by edge, into a single cycle; at a vertex where two parts of the
    surface meet only there they form two or more. Each (triangle, its vertex) pair is a node, and two triangles
    sharing an edge join their nodes at each of its two ends."""

    n, k = cells.shape
    shared = np.flatnonzero(count[ridge] == 2)
    order = shared[np.argsort(ridge[shared], kind="stable")]
    first, second = order[0::2], order[1::2]
    c1, c2 = owner[first], owner[second]
    ends = ridge_vertices[ridge[first]]  # (m, 2): the shared edge's two vertices
    a: list[NDArray[np.int64]] = []
    b: list[NDArray[np.int64]] = []
    for e in range(ends.shape[1]):
        v = ends[:, e]
        a.append(c1 * k + np.argmax(cells[c1] == v[:, None], axis=1))
        b.append(c2 * k + np.argmax(cells[c2] == v[:, None], axis=1))
    rows, cols = np.concatenate(a), np.concatenate(b)
    graph = coo_matrix((np.ones(rows.size), (rows, cols)), shape=(n * k, n * k)).tocsr()
    _, fan = connected_components(graph, directed=False)
    vertex = cells.reshape(-1)
    fans_per_vertex = np.unique(np.column_stack([vertex, fan]), axis=0)[:, 0]
    many = np.bincount(fans_per_vertex) > 1
    return [int(v) for v in np.flatnonzero(many)]


def classify(points: FloatArray, cells: IntArray) -> MembraneShape:
    """What the membrane with vertices ``points`` (``(m, d)``) and simplices ``cells`` (``(n, d)``) is."""

    points = np.asarray(points, dtype=np.float64)
    cells = np.asarray(cells, dtype=np.int64)
    d = points.shape[1]
    if cells.size == 0:
        return MembraneShape(dim=d, components=0, open_ridges=0, branching_ridges=0)
    if cells.shape[1] != d:
        raise ValueError(f"a membrane in {d}D is made of simplices with {d} vertices, got {cells.shape[1]}")
    ridge, owner, sign, ridge_vertices = _ridges(cells)
    n_ridges = int(ridge.max()) + 1
    count = np.bincount(ridge, minlength=n_ridges)
    open_r = np.flatnonzero(count == 1)
    branch_r = np.flatnonzero(count > 2)
    n = cells.shape[0]
    graph = coo_matrix((np.ones(ridge.size), (owner, n + ridge)), shape=(n + n_ridges, n + n_ridges)).tocsr()
    _, labels = connected_components(graph, directed=False)
    cell_labels = labels[:n]
    _, component = np.unique(cell_labels, return_inverse=True)
    n_components = int(component.max()) + 1

    def at(ridge_ids: IntArray) -> FloatArray:
        return points[ridge_vertices[ridge_ids, 0]] if ridge_ids.size else np.zeros((0, d))

    pinched = _pinched_vertices(cells, ridge, owner, count, ridge_vertices) if d == 3 and not branch_r.size else []
    shape = MembraneShape(
        dim=d,
        components=n_components,
        open_ridges=int(open_r.size),
        branching_ridges=int(branch_r.size),
        pinched_vertices=len(pinched),
        ridge_points=at(open_r)
        if open_r.size
        else at(branch_r)
        if branch_r.size
        else points[np.asarray(pinched, dtype=np.int64)].reshape(-1, d),
    )
    if open_r.size or branch_r.size or pinched:
        return shape
    oriented = _orient(cells, ridge, owner, sign, n_ridges)
    if oriented is None:
        return shape
    parts = [oriented[component == c] for c in range(n_components)]
    enclosed = tuple(abs(_signed_measure(points, p)) for p in parts)
    inside: list[int | None] = []
    for i, part in enumerate(parts):
        probe = points[part[0, 0]]
        hosts = [j for j, other in enumerate(parts) if j != i and abs(_winding(points, other, probe)) > 0.5]
        inside.append(min(hosts, key=lambda j: enclosed[j]) if hosts else None)
    return MembraneShape(
        dim=d,
        components=n_components,
        open_ridges=0,
        branching_ridges=0,
        enclosed=enclosed,
        inside=tuple(inside),
    )


def gather_membrane(mesh: Any, comm: MPI.Comm) -> tuple[FloatArray, IntArray] | None:
    """The membrane mesh's owned cells, as vertex coordinates and cells over global node indices, gathered to
    rank 0 (``None`` on the other ranks). A P1 geometry: each cell's first ``d`` nodes are its vertices."""

    gdim = mesh.geometry.dim
    tdim = mesh.topology.dim
    owned = mesh.topology.index_map(tdim).size_local
    dofmap = np.asarray(mesh.geometry.dofmap)[:owned, : tdim + 1]
    local_nodes = np.unique(dofmap)
    global_nodes = np.asarray(mesh.geometry.index_map().local_to_global(local_nodes.astype(np.int32)), dtype=np.int64)
    to_global = np.empty(int(local_nodes.max()) + 1 if local_nodes.size else 0, dtype=np.int64)
    to_global[local_nodes] = global_nodes
    payload = (
        to_global[dofmap] if dofmap.size else np.zeros((0, tdim + 1), dtype=np.int64),
        global_nodes,
        np.asarray(mesh.geometry.x[local_nodes, :gdim], dtype=np.float64),
    )
    gathered = comm.gather(payload, root=0)
    if comm.rank != 0:
        return None
    assert gathered is not None
    cells = np.concatenate([g[0] for g in gathered], axis=0)
    ids = np.concatenate([g[1] for g in gathered])
    xs = np.concatenate([g[2] for g in gathered], axis=0)
    unique, first = np.unique(ids, return_index=True)
    compact = np.searchsorted(unique, cells)
    return xs[first], compact.astype(np.int64)


def check_moving_membrane(
    mesh: Any,
    name: str,
    inside: str,
    outside: str,
    comm: MPI.Comm | None = None,
    *,
    box: tuple[tuple[float, ...], tuple[float, ...]] | None = None,
) -> None:
    """Refuse, by name, a moving membrane that is not one closed curve (2D) or surface (3D) (the module
    docstring). ``box`` (its lower and upper corners) tells an end on the box from one at a third subvolume.
    Collective: every rank calls it, rank 0 decides, every rank raises alike."""

    comm = mesh.comm if comm is None else comm
    data = gather_membrane(mesh, comm)
    reason: str | None = None
    if comm.rank == 0:
        assert data is not None
        reason = _reason(classify(*data), name, inside, outside, box=box)
    reason = comm.bcast(reason, root=0)
    if reason is not None:
        raise MembraneShapeError(reason)


def _on_box(points: FloatArray, box: tuple[tuple[float, ...], tuple[float, ...]]) -> bool:
    lower, upper = (np.asarray(corner[: points.shape[1]], dtype=np.float64) for corner in box)
    tolerance = 1e-6 * float(np.max(upper - lower))
    near = (np.abs(points - lower) < tolerance) | (np.abs(points - upper) < tolerance)
    return bool(np.any(near))


def _reason(
    shape: MembraneShape,
    name: str,
    inside: str,
    outside: str,
    *,
    box: tuple[tuple[float, ...], tuple[float, ...]] | None = None,
) -> str | None:
    what = "curve" if shape.dim == 2 else "surface"
    measure = "area" if shape.dim == 2 else "volume"
    rule = f"a moving membrane must be one closed {what} bounding one region (vcell-fenics ADR 025 decision 2)"
    if shape.components == 0:
        return f"the moving membrane {name!r} has no realized facets; {rule}"
    where = " near (" + ", ".join(f"{v:.4g}" for v in shape.ridge_points[0]) + ")" if shape.ridge_points.size else ""
    if shape.open_ridges:
        if box is None or _on_box(shape.ridge_points, box):
            return (
                f"the moving membrane {name!r} ends on the box (the image edge, for an image geometry){where}: "
                f"{inside!r} reaches the domain's boundary; {rule}"
            )
        return (
            f"the moving membrane {name!r} ends{where} where {inside!r} meets another subvolume (a junction of "
            f"three regions), not only {outside!r}; {rule}"
        )
    if shape.branching_ridges or shape.pinched_vertices:
        return (
            f"the moving membrane {name!r} touches itself{where}: two parts of {inside!r} meet at a "
            f"{'point' if shape.dim == 2 else 'point or an edge'}; {rule}"
        )
    if shape.components == 1:
        return None
    if not shape.enclosed:
        return f"the moving membrane {name!r} is in {shape.components} pieces that could not be oriented; {rule}"
    if shape.holes:
        return (
            f"the moving membrane {name!r} encloses {shape.holes} hole{'s' if shape.holes > 1 else ''} "
            f"(pocket{'s' if shape.holes > 1 else ''} of {outside!r} inside {inside!r}); {rule}"
        )
    sizes = ", ".join(f"{a:.4g}" for a in sorted(shape.enclosed, reverse=True))
    return f"{inside!r} is in {shape.components} pieces ({measure}s {sizes}) on the moving membrane {name!r}; {rule}"


__all__ = [
    "MembraneShape",
    "MembraneShapeError",
    "check_moving_membrane",
    "classify",
    "gather_membrane",
]
