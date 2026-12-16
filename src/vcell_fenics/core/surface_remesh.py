"""A closed triangulated surface remeshed by local edge operations, each new vertex on the old surface
(vcell-fenics ADR 028 amendment 1, A6 (c2): increment 2's membrane remesh).

The method is the isotropic remeshing loop of Botsch & Kobbelt (2004), as ADR 028 A6 measured it in spike S5
(`spike/028/isoremesh.py`), here vectorized with numpy: every operation is applied to an **independent set** of
edges at once (no two touching the same triangle, or the same star for a collapse), so a pass is a handful of
array operations instead of a Python loop over edges. One iteration is

1. **split** every edge longer than ``4/3 L`` (repeated until none is), its midpoint placed on the old surface;
2. **collapse** edges shorter than ``4/5 L`` onto their midpoint (on the old surface), when the link condition
   holds, the opposite vertices keep a valence of 3, no new edge is longer than ``4/3 L`` and no triangle of the star
   turns by more than 60°;
3. **flip** edges toward valence 6, or to a pair of triangles 1.5× better, where the two triangles are nearly
   coplanar (normals within about 45°), so a flip never cuts across a crease;
4. **tangential smoothing:** each vertex moved half way to its neighbours' centroid within its tangent plane, then
   placed back on the old surface; a vertex whose move breaks a rule below stays where it was.

Every operation must also leave each triangle it touches **facing like the old surface** (its normal along the sum of
its vertices' reference orientations: the old vertex normals interpolated at their provenance, the bisector at a
crease) and **no poorer** than ``min(its parent's or star's quality, 0.3)`` (a valence flip: than 0.75× the
pair's); and each pass drops the operations that
leave a triangle **folded against a neighbour** past ``min(the input's sharpest fold, cos −0.9)``, the bound ADR 028
A4's pre-check refuses a skeleton at, until none does. (These rules are A7's "robust collapse and flip rules"; the
spike had only the 60° turn and the link condition.)

The target length is A6's curvature-adapted size ``L(p) = clip(√(8 ε / κ(p)), h/4, h)``, the chord whose sagitta is
``ε`` (A6: ``ε = 0.025 h``), with ``κ`` the old surface's crude per-vertex curvature (the largest angle between its
normal and a neighbour's, over their distance: the spike's measure). ``L`` is computed at the old vertices,
interpolated to each new vertex on its old triangle (its provenance), and an edge's target is the mean of its ends'
(the spike took the old vertex nearest the midpoint: a k-d tree query per edge per pass). ``chord=None`` gives the
unadapted ``L = h``.

**On the old surface.** Every vertex position the loop creates or moves is the closest point on the old triangles
(Ericson's point–triangle projection over the candidates with the nearest centroids), restricted to old triangles
whose normal agrees with the vertex's own (``n_old · n > 0``): a vertex in a narrow groove is not placed on the
groove's opposite wall. So the new triangles are chords of the old piecewise-flat surface, and each vertex's
**provenance** (its old triangle and barycentric coordinates there) is known exactly: ADR 028 A1 interpolates the
prepared membrane displacement at those points.

**The enclosed volume restored** (A6 (a)): the chords cut the old surface's convex parts, so the new surface encloses
a little less; a uniform offset ``δ`` along the (area-weighted) vertex normals, one per connected surface (so a
nested membrane's or a cavity's signed volume does not cancel another's), found by Newton's method, makes the
enclosed volume equal the old to round-off. ``δ`` is ``O(ε)`` (A6 measured 0.002–0.023 h), and it moves the vertices
off the old surface by ``|δ|``: the provenance is that of the position before the offset.

**Checks** (named errors): the input must be a closed, consistently and outward oriented 2-manifold
(`SurfaceNotClosed`); the output is checked closed and oriented, with the input's Euler characteristic, no triangle
of zero area and no fold sharper than the input's own or ``cos −0.9`` (`SurfaceRemeshFailed`). Self-intersection
between non-neighbouring triangles is **not** checked (A6 does not ask for it; every vertex lies on the old surface
before the offset ``|δ|``), nor is the clearance to a nested membrane or the box (ADR 028 A7: increment 2b's).

References: Botsch M, Kobbelt L. A remeshing approach to multiresolution modeling. SGP 2004, 185–192,
doi:10.1145/1057432.1057457 (*not read; cited from memory*, as in ADR 028 A6: the split/collapse/flip/smooth loop and
its 4/3 and 4/5 thresholds). Ericson C. *Real-Time Collision Detection* (2005) §5.1.5 (through
`backend.remesh_3d._closest_on_triangles`).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from vcell_fenics.backend.remesh_3d import _closest_on_triangles

Floats = NDArray[np.float64]
Ints = NDArray[np.int64]
Bools = NDArray[np.bool_]

SPLIT = 4.0 / 3.0  # split above SPLIT L (Botsch & Kobbelt 2004)
COLLAPSE = 4.0 / 5.0  # collapse below COLLAPSE L
COS_OPERATION = 0.5  # a triangle a collapse or the smoothing turns by more than 60° refuses it
COS_FLIP = 0.7  # a flip only between triangles within about 45° of each other (never across a crease)
QUALITY_FLOOR = 0.3  # a collapse may not make its star poorer than min(the star's own, this)
FLIP_GAIN = 1.5  # a flip that does not improve the valences must improve the pair's quality this much
MAX_FOLD_COS = -0.9  # the output's sharpest fold may not pass min(the input's, this)
LARGE_CANDIDATES = 4  # and the nearest large old triangles (reach above twice the median)
PLACE_BLOCK = 8192  # points placed at once (each alone: the result does not depend on it)
CANDIDATES = 12  # the old triangles (nearest centroids) searched for a closest point (as the spike and snap_to_surface)


class SurfaceRemeshError(RuntimeError):
    """The membrane surface could not be remeshed (ADR 028 A6)."""


class SurfaceNotClosed(SurfaceRemeshError):
    """The input is not a closed, consistently and outward oriented triangle 2-manifold."""


class SurfaceRemeshFailed(SurfaceRemeshError):
    """The remeshed surface failed a check (topology, orientation, a fold, a collapsed triangle)."""


@dataclass(frozen=True)
class SurfaceRemesh:
    """A remeshed surface and what a transfer and ADR 028's logs need.

    ``points``/``triangles``: the new surface (outward oriented). ``on_old``: each new vertex's position before the
    volume offset, a point of old triangle ``old_triangle`` with ``barycentric`` coordinates there (its closest point
    on the old surface, up to the candidates searched). ``vertex_offset``: each vertex's volume-restoring normal
    offset ``δ``, one value per connected surface."""

    points: Floats
    triangles: Ints
    on_old: Floats
    old_triangle: Ints
    barycentric: Floats
    vertex_offset: Floats
    volume_old: float
    volume_unrestored: float
    volume_new: float
    area_old: float
    area_new: float
    quality_old: float
    quality_new: float
    fold_old: float
    fold_new: float
    operations: dict[str, int] = field(default_factory=dict)
    seconds: float = 0.0

    @property
    def offset(self) -> float:
        """The volume restore's largest normal offset (one per connected surface, ``vertex_offset`` per vertex)."""
        return float(self.vertex_offset[np.argmax(np.abs(self.vertex_offset))]) if len(self.vertex_offset) else 0.0

    @property
    def area_ratio(self) -> float:
        """``A_new / A_old``: A6 stops by name when it is more than 1 % from 1."""
        return self.area_new / self.area_old


# -- geometry ---------------------------------------------------------------------------------------------------


def triangle_normals(x: Floats, t: Ints) -> Floats:
    """Each triangle's unit normal (zero for a degenerate one)."""
    n = np.cross(x[t[:, 1]] - x[t[:, 0]], x[t[:, 2]] - x[t[:, 0]])
    length = np.linalg.norm(n, axis=1, keepdims=True)
    return np.asarray(n / np.where(length > 0.0, length, 1.0), dtype=np.float64)


def triangle_areas(x: Floats, t: Ints) -> Floats:
    return np.asarray(
        0.5 * np.linalg.norm(np.cross(x[t[:, 1]] - x[t[:, 0]], x[t[:, 2]] - x[t[:, 0]]), axis=1), dtype=np.float64
    )


def vertex_normals(x: Floats, t: Ints) -> Floats:
    """Area-weighted unit vertex normals."""
    n = np.cross(x[t[:, 1]] - x[t[:, 0]], x[t[:, 2]] - x[t[:, 0]])
    out = np.zeros_like(x)
    for k in range(3):
        np.add.at(out, t[:, k], n)
    length = np.linalg.norm(out, axis=1, keepdims=True)
    return np.asarray(out / np.where(length > 0.0, length, 1.0), dtype=np.float64)


def triangle_quality(x: Floats, t: Ints) -> Floats:
    """``4√3 A / Σ l²``: 1 for an equilateral triangle, 0 for a degenerate one."""
    a, b, c = x[t[:, 0]], x[t[:, 1]], x[t[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    squares = ((b - a) ** 2).sum(1) + ((c - b) ** 2).sum(1) + ((a - c) ** 2).sum(1)
    return np.asarray(4.0 * np.sqrt(3.0) * area / np.where(squares > 0.0, squares, 1.0), dtype=np.float64)


def smallest_angle(x: Floats, t: Ints) -> float:
    """The smallest interior angle of any triangle, in degrees."""
    smallest = np.pi
    for k in range(3):
        u = x[t[:, (k + 1) % 3]] - x[t[:, k]]
        v = x[t[:, (k + 2) % 3]] - x[t[:, k]]
        cos = np.einsum("ij,ij->i", u, v) / np.maximum(np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1), 1e-300)
        smallest = min(smallest, float(np.arccos(np.clip(cos, -1.0, 1.0)).min()))
    return float(np.degrees(smallest))


def enclosed_volume(x: Floats, t: Ints, about: Floats | None = None) -> float:
    """The volume a closed outward-oriented surface encloses (divergence theorem), the triple products taken about
    ``about`` (default the lowest corner) so a surface far from the origin keeps its digits."""
    p = x - (x.min(axis=0) if about is None else about)
    return float(np.einsum("ij,ij->i", p[t[:, 0]], np.cross(p[t[:, 1]], p[t[:, 2]])).sum() / 6.0)


def sharpest_fold(x: Floats, t: Ints) -> float:
    """The smallest cosine between the normals of two triangles sharing an edge (−1: folded flat back)."""
    edges = _edges(t, len(x))
    n = triangle_normals(x, t)
    return float(np.einsum("ij,ij->i", n[edges.t0], n[edges.t1]).min()) if len(edges.a) else 1.0


def edge_lengths(x: Floats, t: Ints) -> Floats:
    edges = _edges(t, len(x))
    return np.asarray(np.linalg.norm(x[edges.a] - x[edges.b], axis=1), dtype=np.float64)


def curvature(x: Floats, t: Ints) -> Floats:
    """A crude per-vertex curvature (ADR 028 A6's, from spike S5): the largest angle between the vertex's normal
    and a neighbour's, over their distance."""
    vn = vertex_normals(x, t)
    edges = _edges(t, len(x))
    angle = np.arccos(np.clip(np.einsum("ij,ij->i", vn[edges.a], vn[edges.b]), -1.0, 1.0))
    k = angle / np.maximum(np.linalg.norm(x[edges.a] - x[edges.b], axis=1), 1e-300)
    out = np.zeros(len(x))
    np.maximum.at(out, edges.a, k)
    np.maximum.at(out, edges.b, k)
    return out


def size_field(x: Floats, t: Ints, h: float, chord: float | None) -> Floats:
    """A6's target edge length at each vertex of ``(x, t)``: ``clip(√(8 ε / κ), h/4, h)`` with ``ε = chord · h``,
    or ``h`` everywhere when ``chord`` is None."""
    if chord is None:
        return np.full(len(x), float(h))
    kappa = curvature(x, t)
    return np.asarray(np.clip(np.sqrt(8.0 * chord * h / np.maximum(kappa, 1e-12)), h / 4.0, h), dtype=np.float64)


# -- topology ---------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Edges:
    """Each undirected edge once: ``a → b`` is its half-edge in triangle ``t0`` (local position ``k0``), ``b → a`` in
    ``t1`` (``k1``); ``c`` and ``d`` are the vertices opposite it in ``t0`` and ``t1``; ``keys`` sorted."""

    a: Ints
    b: Ints
    t0: Ints
    t1: Ints
    k0: Ints
    k1: Ints
    c: Ints
    d: Ints
    keys: Ints


def _edges(t: Ints, n: int) -> _Edges:
    tail = t.ravel()
    head = np.roll(t, -1, axis=1).ravel()
    lo, hi = np.minimum(tail, head), np.maximum(tail, head)
    key = lo * n + hi
    order = np.argsort(key)
    ks = key[order]
    if len(ks) % 2 or not (np.array_equal(ks[0::2], ks[1::2]) and (len(ks) < 4 or (ks[2::2] != ks[1:-1:2]).all())):
        raise SurfaceNotClosed("the surface is not closed: some edge does not have exactly two triangles")
    h0, h1 = order[0::2], order[1::2]
    if not (np.array_equal(tail[h0], head[h1]) and np.array_equal(head[h0], tail[h1])):
        raise SurfaceNotClosed("the surface is not consistently oriented: an edge is traversed twice the same way")
    t0, k0, t1, k1 = h0 // 3, h0 % 3, h1 // 3, h1 % 3
    return _Edges(
        a=tail[h0],
        b=head[h0],
        t0=t0,
        t1=t1,
        k0=k0,
        k1=k1,
        c=t[t0, (k0 + 2) % 3],
        d=t[t1, (k1 + 2) % 3],
        keys=ks[0::2],
    )


def _csr(owner: Ints, value: Ints, n: int) -> tuple[Ints, Ints]:
    order = np.argsort(owner)
    pointer = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(np.bincount(owner, minlength=n), out=pointer[1:])
    return pointer, value[order]


def _expand(pointer: Ints, values: Ints, rows: Ints) -> tuple[Ints, Ints]:
    """For each ``rows[i]``, its CSR entries: ``(i repeated, entry)``."""
    counts = pointer[rows + 1] - pointer[rows]
    owner = np.repeat(np.arange(len(rows), dtype=np.int64), counts)
    start = np.repeat(pointer[rows], counts)
    offset = np.arange(int(counts.sum()), dtype=np.int64) - np.repeat(np.cumsum(counts) - counts, counts)
    return owner, values[start + offset]


def _euler(t: Ints) -> int:
    return int(len(np.unique(t)) - 3 * len(t) // 2 + len(t))


def _ranks(priority: Floats) -> Ints:
    """Distinct integer ranks, higher for a larger ``priority`` (ties broken by position)."""
    rank = np.empty(len(priority), dtype=np.int64)
    rank[np.argsort(priority, kind="stable")] = np.arange(len(priority), dtype=np.int64)
    return rank


# -- the old surface ---------------------------------------------------------------------------------------------


class _OldSurface:
    """The old surface, onto which every new position is placed (the module docstring)."""

    def __init__(self, x: Floats, t: Ints, candidates: int = CANDIDATES) -> None:
        self.x, self.t = x, t
        self.a, self.b, self.c = x[t[:, 0]], x[t[:, 1]], x[t[:, 2]]
        self.normal = triangle_normals(x, t)
        self.vertex_normal = vertex_normals(x, t)
        self.tree = cKDTree((self.a + self.b + self.c) / 3.0)
        self.k = min(candidates, len(t))
        # each triangle's reach, the largest distance from its centroid to a point of it. The few large triangles
        # (reach above twice the median) are searched separately, by their own k-d tree, so a point beside one whose
        # centroid is far still finds it; for the rest, a triangle whose centroid is further than d + reach_small
        # from q has no point within d of q (the certificate in `place`)
        reach = np.linalg.norm(x[t] - ((self.a + self.b + self.c) / 3.0)[:, None, :], axis=2).max(axis=1)
        limit = 2.0 * float(np.median(reach))
        self.large = np.flatnonzero(reach > limit)
        self.reach_small = float(reach[reach <= limit].max()) if (reach <= limit).any() else float(reach.max())
        self.large_tree = cKDTree(((self.a + self.b + self.c) / 3.0)[self.large]) if self.large.size else None
        self.reach_large = float(reach[self.large].max()) if self.large.size else 0.0

    def place(self, q: Floats, hint: Floats) -> tuple[Floats, Ints, Floats]:
        """The closest points to ``q`` on old triangles facing like ``hint`` (any triangle if none of the candidates
        does), the triangle and the barycentric coordinates there. By blocks of `PLACE_BLOCK` points, each placed
        alone, so the candidates' arrays stay bounded (ADR 028 increment 2b's memory profile)."""
        if len(q) <= PLACE_BLOCK:
            return self._place(q, hint)
        parts = [self._place(q[k : k + PLACE_BLOCK], hint[k : k + PLACE_BLOCK]) for k in range(0, len(q), PLACE_BLOCK)]
        return (
            np.concatenate([p[0] for p in parts]),
            np.concatenate([p[1] for p in parts]),
            np.concatenate([p[2] for p in parts]),
        )

    def _place(self, q: Floats, hint: Floats) -> tuple[Floats, Ints, Floats]:
        if len(q) == 0:
            return np.zeros((0, 3)), np.zeros(0, dtype=np.int64), np.zeros((0, 3))
        far, near = self.tree.query(q, k=self.k)
        tri = np.asarray(near, dtype=np.int64).reshape(len(q), self.k)
        k_large = min(LARGE_CANDIDATES, self.large.size)
        far_large = np.full(len(q), np.inf)
        if self.large_tree is not None:
            far_l, near_large = self.large_tree.query(q, k=k_large)
            far_large = np.asarray(far_l).reshape(len(q), k_large)[:, -1]
            tri = np.hstack([tri, self.large[np.asarray(near_large, dtype=np.int64).reshape(len(q), k_large)]])
        best, best_t, distance = self._best(q, hint, tri)
        # among the large triangles: every one whose centroid is within distance + reach_large, where the k_large
        # nearest do not certify it (exact, and rare: the large triangles are few)
        if self.large_tree is not None and k_large < self.large.size:
            again = np.flatnonzero(far_large < distance + self.reach_large)
            if again.size:
                lists = self.large_tree.query_ball_point(q[again], distance[again] + self.reach_large)
                width = max(max(len(c) for c in lists), 1)
                rows = [
                    self.large[c + [c[0]] * (width - len(c))] if c else tri[i, :1].repeat(width)
                    for i, c in zip(again, lists, strict=True)
                ]
                ball = np.hstack([np.asarray(rows, dtype=np.int64), tri[again]])
                best[again], best_t[again], distance[again] = self._best(q[again], hint[again], ball)
        # the k nearest centroids are provably enough among the ordinary triangles unless the k-th is within
        # distance + reach_small: those points are searched again among 4k
        unsure = np.flatnonzero(np.asarray(far).reshape(len(q), self.k)[:, -1] < distance + self.reach_small)
        k_wide = min(4 * self.k, len(self.t))
        if unsure.size and k_wide > self.k:
            _, near_wide = self.tree.query(q[unsure], k=k_wide)
            wide = np.hstack([np.asarray(near_wide, dtype=np.int64).reshape(len(unsure), k_wide), tri[unsure]])
            best[unsure], best_t[unsure], _ = self._best(q[unsure], hint[unsure], wide)
        return np.ascontiguousarray(best), best_t, self.barycentric(best, best_t)

    def _best(self, q: Floats, hint: Floats, tri: Ints) -> tuple[Floats, Ints, Floats]:
        """Among the candidate triangles ``tri`` (rows), the closest point on one facing like ``hint`` (on any, if
        none does), its triangle and its distance."""
        k = tri.shape[1]
        flat = tri.ravel()
        p = _closest_on_triangles(np.repeat(q, k, axis=0), self.a[flat], self.b[flat], self.c[flat])
        p = p.reshape(len(q), k, 3)
        d = ((p - q[:, None, :]) ** 2).sum(axis=2)
        facing = np.einsum("qkd,qd->qk", self.normal[tri], hint) > 0.0
        j = np.argmin(np.where(facing, d, np.inf), axis=1)
        none = ~facing.any(axis=1)
        j[none] = np.argmin(d[none], axis=1)
        rows = np.arange(len(q))
        return p[rows, j], tri[rows, j], np.sqrt(d[rows, j])

    def reference(self, tri: Ints, bary: Floats) -> Floats:
        """The old surface's vertex normals interpolated at a point of old triangle ``tri`` (``bary``): a smooth
        orientation field, the bisector at a crease."""
        return np.asarray(np.einsum("ik,ikd->id", bary, self.vertex_normal[self.t[tri]]), dtype=np.float64)

    def barycentric(self, p: Floats, tri: Ints) -> Floats:
        a, b, c = self.a[tri], self.b[tri], self.c[tri]
        e0, e1, ep = b - a, c - a, p - a
        d00, d01, d11 = (e0 * e0).sum(1), (e0 * e1).sum(1), (e1 * e1).sum(1)
        d20, d21 = (ep * e0).sum(1), (ep * e1).sum(1)
        den = d00 * d11 - d01 * d01
        den = np.where(den > 0.0, den, 1.0)
        l1 = (d11 * d20 - d01 * d21) / den
        l2 = (d00 * d21 - d01 * d20) / den
        return np.asarray(np.stack([1.0 - l1 - l2, l1, l2], axis=1), dtype=np.float64)


# -- the remesher --------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Trial:
    """A surface after a pass's operations, before its fold check; ``owner``: each triangle's operation (−1: none)."""

    x: Floats
    t: Ints
    tri: Ints
    bary: Floats
    owner: Ints


class _State:
    """The surface being remeshed: positions on the old surface with their provenance."""

    def __init__(self, x: Floats, t: Ints, old: _OldSurface, sizes: Floats) -> None:
        self.x, self.t, self.old = x.copy(), t.copy(), old
        self.sizes = sizes
        first = np.full(len(x), -1, dtype=np.int64)
        first[t[:, 0]] = np.arange(len(t))
        first[t[:, 1]] = np.arange(len(t))
        first[t[:, 2]] = np.arange(len(t))
        self.tri = first
        self.bary = np.zeros((len(x), 3))
        for k in range(3):
            at = t[first, k] == np.arange(len(x))
            self.bary[at, k] = 1.0
        self.counts = {
            "split": 0,
            "collapse": 0,
            "flip": 0,
            "smooth_reverted": 0,
            "smooth_all_reverted": 0,
            "dropped": 0,
        }
        self._edges: _Edges | None = None
        self.fold_limit = min(sharpest_fold(x, t), MAX_FOLD_COS)

    def commit(self, chosen: Ints, build: Callable[[Ints], _Trial]) -> int:
        """Apply the operations ``chosen`` (``build`` makes the trial surface, each new or changed triangle owned by
        its operation's position in ``chosen``), dropping every operation that leaves a triangle folded against a
        neighbour past ``fold_limit``, until none does; the count applied."""
        rounds = 0
        while chosen.size:
            rounds += 1
            self.counts["commit_rounds_max"] = max(self.counts.get("commit_rounds_max", 0), rounds)
            trial = build(chosen)
            edges = _edges(trial.t, len(trial.x))
            normal = triangle_normals(trial.x, trial.t)
            cos = np.einsum("ij,ij->i", normal[edges.t0], normal[edges.t1])
            bad = (cos < self.fold_limit) & ((trial.owner[edges.t0] >= 0) | (trial.owner[edges.t1] >= 0))
            if not bad.any():
                self.x, self.t, self.tri, self.bary = trial.x, trial.t, trial.tri, trial.bary
                self._edges = edges
                return int(chosen.size)
            drop = np.unique(np.concatenate([trial.owner[edges.t0[bad]], trial.owner[edges.t1[bad]]]))
            drop = drop[drop >= 0]
            self.counts["dropped"] += int(drop.size)
            chosen = np.delete(chosen, drop)  # only the offenders; the rest are tried again
        return 0

    def edges(self) -> _Edges:
        """The edge table, kept until the triangles change."""
        if self._edges is None:
            self._edges = _edges(self.t, len(self.x))
        return self._edges

    def edge_sizes(self, a: Ints, b: Ints) -> Floats:
        """The target length of edges ``a–b``: the mean of its ends' sizes, each interpolated on its old triangle."""
        at_vertex = np.einsum("ij,ij->i", self.sizes[self.old.t[self.tri]], self.bary)
        return np.asarray(0.5 * (at_vertex[a] + at_vertex[b]), dtype=np.float64)

    # 1. split ------------------------------------------------------------------------------------------------
    def references(self) -> Floats:
        """Each vertex's reference orientation: the old surface's interpolated vertex normal at its provenance."""
        return self.old.reference(self.tri, self.bary)

    @staticmethod
    def agrees(corners: Floats, reference: Floats) -> Bools:
        """Each triangle (``corners``: (k, 3, 3)) faces like the old surface where its vertices came from: its normal
        has a positive component along the sum of its vertices' reference orientations (``reference``: (k, 3, 3)). A
        triangle folded over its neighbours does not; one spanning a crease does (the old vertex normals there are
        the crease's bisector)."""
        flat = corners.reshape(-1, 3)
        normal = triangle_normals(flat, np.arange(len(flat), dtype=np.int64).reshape(-1, 3))
        return np.asarray(np.einsum("ij,ij->i", normal, reference.sum(axis=1)) > 0.0, dtype=np.bool_)

    def split(self) -> int:
        e = self.edges()
        mid = 0.5 * (self.x[e.a] + self.x[e.b])
        relative = np.linalg.norm(self.x[e.a] - self.x[e.b], axis=1) / self.edge_sizes(e.a, e.b)
        cand = np.flatnonzero(relative > SPLIT)
        if cand.size == 0:
            return 0
        normal = triangle_normals(self.x, self.t)
        quality = triangle_quality(self.x, self.t)
        p, ptri, pbary = self.old.place(mid[cand], normal[e.t0[cand]] + normal[e.t1[cand]])
        ok = np.ones(len(cand), dtype=bool)
        pieces = []
        rows_k = np.arange(len(cand))
        refs = self.references()
        ref_m = self.old.reference(ptri, pbary)
        for tt, kk in ((e.t0[cand], e.k0[cand]), (e.t1[cand], e.k1[cand])):
            rows = self.t[tt]
            p_, q_, r_ = rows[rows_k, kk], rows[rows_k, (kk + 1) % 3], rows[rows_k, (kk + 2) % 3]
            pieces.append((tt, p_, q_, r_))
            floor = np.minimum(quality[tt], QUALITY_FLOOR)
            for u, v in ((p_, None), (None, q_)):
                # (p, m, r) and (m, q, r)
                first = self.x[u] if u is not None else p
                second = p if u is not None else self.x[v]
                corners = np.stack([first, second, self.x[r_]], axis=1)
                ref = np.stack(
                    [refs[u] if u is not None else ref_m, ref_m if u is not None else refs[v], refs[r_]], axis=1
                )
                flat = corners.reshape(-1, 3)
                q = triangle_quality(flat, np.arange(len(flat), dtype=np.int64).reshape(-1, 3))
                ok &= self.agrees(corners, ref) & (q >= floor)
        valid = np.flatnonzero(ok)
        if valid.size == 0:
            return 0
        rank = np.full(len(cand), -1, dtype=np.int64)
        rank[valid] = _ranks(relative[cand][valid])
        best = np.full(len(self.t), -1, dtype=np.int64)
        np.maximum.at(best, e.t0[cand[valid]], rank[valid])
        np.maximum.at(best, e.t1[cand[valid]], rank[valid])
        chosen = valid[(best[e.t0[cand[valid]]] == rank[valid]) & (best[e.t1[cand[valid]]] == rank[valid])]

        def build(chosen: Ints) -> _Trial:
            k = len(chosen)
            m = len(self.x) + np.arange(k, dtype=np.int64)
            t = self.t.copy()
            owner = np.full(len(t) + 2 * k, -1, dtype=np.int64)
            added = []
            for tt, p_, q_, r_ in pieces:
                t[tt[chosen]] = np.stack([p_[chosen], m, r_[chosen]], axis=1)
                owner[tt[chosen]] = np.arange(k)
                added.append(np.stack([m, q_[chosen], r_[chosen]], axis=1))
            owner[len(t) :] = np.tile(np.arange(k), 2)
            return _Trial(
                x=np.concatenate([self.x, p[chosen]]),
                t=np.concatenate([t, *added]),
                tri=np.concatenate([self.tri, ptri[chosen]]),
                bary=np.concatenate([self.bary, pbary[chosen]]),
                owner=owner,
            )

        done = self.commit(chosen, build)
        self.counts["split"] += done
        return done

    # 2. collapse ---------------------------------------------------------------------------------------------
    def collapse(self) -> int:
        n = len(self.x)
        e = self.edges()
        mid = 0.5 * (self.x[e.a] + self.x[e.b])
        size = self.edge_sizes(e.a, e.b)
        relative = np.linalg.norm(self.x[e.a] - self.x[e.b], axis=1) / size
        valence = np.bincount(np.concatenate([e.a, e.b]), minlength=n)
        cand = np.flatnonzero((relative < COLLAPSE) & (valence[e.c] > 3) & (valence[e.d] > 3))
        if cand.size == 0:
            return 0
        npointer, nbrs = _csr(np.concatenate([e.a, e.b]), np.concatenate([e.b, e.a]), n)

        def rings(a: Ints, b: Ints) -> tuple[Ints, Ints, Bools]:
            """Each candidate's ring vertices (owner, vertex) and the link condition: a and b share exactly their
            two opposite vertices."""
            oa, va = _expand(npointer, nbrs, a)
            ob, vb = _expand(npointer, nbrs, b)
            owner = np.concatenate([oa, ob])
            ring = np.concatenate([va, vb])
            other = (ring != a[owner]) & (ring != b[owner])
            owner, ring = owner[other], ring[other]
            keys, counts = np.unique(owner * n + ring, return_counts=True)
            return owner, ring, np.bincount(keys[counts == 2] // n, minlength=len(a)) == 2

        # cheap tests first (the link condition; no new edge from the unplaced midpoint much past SPLIT L), so only
        # the survivors are placed on the old surface
        owner, ring, link = rings(e.a[cand], e.b[cand])
        long = np.linalg.norm(mid[cand][owner] - self.x[ring], axis=1) > 1.1 * SPLIT * size[cand][owner]
        cand = cand[link & (np.bincount(owner[long], minlength=len(cand)) == 0)]
        if cand.size == 0:
            return 0
        a, b, size_c = e.a[cand], e.b[cand], size[cand]
        nc = len(cand)
        vn = vertex_normals(self.x, self.t)
        p, ptri, pbary = self.old.place(mid[cand], vn[a] + vn[b])
        owner, ring, ok = rings(a, b)
        # no new edge longer than SPLIT L
        long = np.linalg.norm(p[owner] - self.x[ring], axis=1) > SPLIT * size_c[owner]
        ok &= np.bincount(owner[long], minlength=nc) == 0
        # the star: every triangle at a or b; the two at the edge disappear, the others must not fold or degrade
        tpointer, tris = _csr(self.t.ravel(), np.repeat(np.arange(len(self.t), dtype=np.int64), 3), n)
        sa, ta = _expand(tpointer, tris, a)
        sb, tb = _expand(tpointer, tris, b)
        star_owner = np.concatenate([sa, sb])
        star_tri = np.concatenate([ta, tb])
        old_q = triangle_quality(self.x, self.t[star_tri])
        star_min = np.full(nc, np.inf)
        np.minimum.at(star_min, star_owner, old_q)
        kept = (star_tri != e.t0[cand][star_owner]) & (star_tri != e.t1[cand][star_owner])
        so, st = star_owner[kept], star_tri[kept]
        rows = self.t[st]
        moved = (rows == a[so][:, None]) | (rows == b[so][:, None])
        corners = self.x[rows]
        corners[moved] = np.repeat(p[so], 3, axis=0).reshape(-1, 3, 3)[moved]
        before = triangle_normals(self.x, rows)
        flat = np.arange(3 * len(rows)).reshape(-1, 3)
        after_n = triangle_normals(corners.reshape(-1, 3), flat)
        after_q = triangle_quality(corners.reshape(-1, 3), flat)
        ref = self.references()[rows]
        ref[moved] = np.repeat(self.old.reference(ptri, pbary)[so], 3, axis=0).reshape(-1, 3, 3)[moved]
        bad = (
            (np.einsum("ij,ij->i", before, after_n) < COS_OPERATION)
            | (after_q < np.minimum(star_min[so], QUALITY_FLOOR))
            | ~self.agrees(corners, ref)
        )
        ok &= np.bincount(so[bad], minlength=nc) == 0
        valid = np.flatnonzero(ok)
        if valid.size == 0:
            return 0
        # an independent set: no two chosen collapses share a star triangle
        rank = np.full(nc, -1, dtype=np.int64)
        rank[valid] = _ranks(-relative[cand][valid])
        mine = ok[star_owner]
        best = np.full(len(self.t), -1, dtype=np.int64)
        np.maximum.at(best, star_tri[mine], rank[star_owner[mine]])
        clash = np.bincount(star_owner, weights=(best[star_tri] != rank[star_owner]).astype(float), minlength=nc)
        chosen = np.flatnonzero(ok & (clash == 0))
        # the opposite vertices keep a valence of at least 3 after all chosen collapses
        c_, d_ = e.c[cand][chosen], e.d[cand][chosen]
        lose = np.bincount(np.concatenate([c_, d_]), minlength=n)
        keep = (valence[c_] - lose[c_] >= 3) & (valence[d_] - lose[d_] >= 3)
        chosen = chosen[keep]
        if chosen.size == 0:
            return 0

        def build(chosen: Ints) -> _Trial:
            ac, bc = a[chosen], b[chosen]
            x, tri, bary = self.x.copy(), self.tri.copy(), self.bary.copy()
            x[ac], tri[ac], bary[ac] = p[chosen], ptri[chosen], pbary[chosen]
            vmap = np.arange(n, dtype=np.int64)
            vmap[bc] = ac
            t = vmap[self.t]
            position = np.full(nc, -1, dtype=np.int64)
            position[chosen] = np.arange(len(chosen))
            owner = np.full(len(t), -1, dtype=np.int64)
            mine = position[star_owner] >= 0
            owner[star_tri[mine]] = position[star_owner[mine]]
            alive = (t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 2] != t[:, 0])
            t, owner = t[alive], owner[alive]
            used = np.unique(t)
            renumber = np.full(n, -1, dtype=np.int64)
            renumber[used] = np.arange(len(used))
            return _Trial(x=x[used], t=renumber[t], tri=tri[used], bary=bary[used], owner=owner)

        done = self.commit(chosen, build)
        self.counts["collapse"] += done
        return done

    # 3. flip -------------------------------------------------------------------------------------------------
    def flip(self) -> int:
        n = len(self.x)
        e = self.edges()
        valence = np.bincount(np.concatenate([e.a, e.b]), minlength=n)
        a, b, c, d = e.a, e.b, e.c, e.d
        before = np.abs(valence[a] - 6) + np.abs(valence[b] - 6) + np.abs(valence[c] - 6) + np.abs(valence[d] - 6)
        after = np.abs(valence[a] - 7) + np.abs(valence[b] - 7) + np.abs(valence[c] - 5) + np.abs(valence[d] - 5)
        quality = triangle_quality(self.x, self.t)
        normal = triangle_normals(self.x, self.t)
        q_old = np.minimum(quality[e.t0], quality[e.t1])
        # only these can pass `better` below (a quality of 1/FLIP_GAIN or more cannot gain FLIP_GAIN)
        pre = np.flatnonzero(
            ((after < before) | ((after <= before + 2) & (q_old < 1.0 / FLIP_GAIN)))
            & (c != d)
            & (valence[a] > 3)
            & (valence[b] > 3)
            & (np.einsum("ij,ij->i", normal[e.t0], normal[e.t1]) >= COS_FLIP)
        )
        a, b, c, d = a[pre], b[pre], c[pre], d[pre]
        before, after, q_old = before[pre], after[pre], q_old[pre]
        n0, n1 = normal[e.t0[pre]], normal[e.t1[pre]]
        new0 = np.stack([a, d, c], axis=1)
        new1 = np.stack([d, b, c], axis=1)
        q_new = np.minimum(triangle_quality(self.x, new0), triangle_quality(self.x, new1))
        coplanar = np.ones(len(pre), dtype=bool)
        for u in (triangle_normals(self.x, new0), triangle_normals(self.x, new1)):
            coplanar &= (np.einsum("ij,ij->i", u, n0) >= COS_FLIP) & (np.einsum("ij,ij->i", u, n1) >= COS_FLIP)
        refs = self.references()
        cd = np.minimum(c, d) * n + np.maximum(c, d)
        at = np.minimum(np.searchsorted(e.keys, cd), len(e.keys) - 1)
        exists = e.keys[at] == cd
        better = ((after < before) & (q_new >= 0.75 * q_old)) | ((after <= before + 2) & (q_new >= FLIP_GAIN * q_old))
        ok = (
            better
            & coplanar
            & ~exists
            & (q_new > 0.0)
            & self.agrees(self.x[new0], refs[new0])
            & self.agrees(self.x[new1], refs[new1])
        )
        local = np.flatnonzero(ok)
        if local.size == 0:
            return 0
        rank = _ranks((before - after)[local] + q_new[local] / np.maximum(q_old[local], 1e-12) * 1e-3)
        cand = pre[local]
        new0, new1, cd = new0[local], new1[local], cd[local]
        best = np.full(len(self.t), -1, dtype=np.int64)
        np.maximum.at(best, e.t0[cand], rank)
        np.maximum.at(best, e.t1[cand], rank)
        chosen = np.flatnonzero((best[e.t0[cand]] == rank) & (best[e.t1[cand]] == rank))
        _, first = np.unique(cd[chosen], return_index=True)  # one flip per new edge
        chosen = chosen[np.sort(first)]

        def build(chosen: Ints) -> _Trial:
            t = self.t.copy()
            owner = np.full(len(t), -1, dtype=np.int64)
            for rows, new in ((e.t0[cand[chosen]], new0[chosen]), (e.t1[cand[chosen]], new1[chosen])):
                t[rows] = new
                owner[rows] = np.arange(len(chosen))
            return _Trial(x=self.x, t=t, tri=self.tri, bary=self.bary, owner=owner)

        done = self.commit(chosen, build)
        self.counts["flip"] += done
        return done

    # 4. tangential smoothing -----------------------------------------------------------------------------------
    def smooth(self, weight: float = 0.5) -> None:
        n = len(self.x)
        e = self.edges()
        ends = np.concatenate([e.a, e.b])
        others = np.concatenate([e.b, e.a])
        count = np.bincount(ends, minlength=n).astype(float)
        sums = np.stack([np.bincount(ends, weights=self.x[others, k], minlength=n) for k in range(3)], axis=1)
        centroid = np.asarray(sums, dtype=np.float64) / count[:, None]
        vn = vertex_normals(self.x, self.t)
        step = centroid - self.x
        step -= np.einsum("ij,ij->i", step, vn)[:, None] * vn
        p, tri, bary = self.old.place(self.x + weight * step, vn)
        before = triangle_normals(self.x, self.t)
        quality = triangle_quality(self.x, self.t)
        moved_ref, current_ref = self.old.reference(tri, bary), self.references()
        moved = np.ones(n, dtype=bool)
        while moved.any():
            trial = np.where(moved[:, None], p, self.x)
            after = triangle_normals(trial, self.t)
            ref = np.where(moved[:, None], moved_ref, current_ref)[self.t]
            bad = (
                (np.einsum("ij,ij->i", before, after) < COS_OPERATION)
                | (triangle_areas(trial, self.t) <= 0.0)
                | ~self.agrees(trial[self.t], ref)
                | (triangle_quality(trial, self.t) < np.minimum(quality, QUALITY_FLOOR))
            )
            folded = np.einsum("ij,ij->i", after[e.t0], after[e.t1]) < self.fold_limit
            bad[e.t0[folded]] = True
            bad[e.t1[folded]] = True
            bad &= moved[self.t].any(axis=1)  # only what this step changed: a triangle bad before blocks nothing
            if not bad.any():
                break
            revert = np.unique(self.t[bad])
            revert = revert[moved[revert]]
            self.counts["smooth_reverted"] += int(revert.size)
            moved[revert] = False
        if not moved.any():
            self.counts["smooth_all_reverted"] += 1
        self.x[moved], self.tri[moved], self.bary[moved] = p[moved], tri[moved], bary[moved]


def remesh_surface(
    points: Floats,
    triangles: Ints,
    h: float,
    *,
    chord: float | None = 0.025,
    iterations: int = 6,
    restore_volume: bool = True,
) -> SurfaceRemesh:
    """The closed surface ``(points, triangles)`` (outward oriented) remeshed by A6's (c2) (the module docstring):
    target sizes from ``h`` and ``chord`` (``ε = chord · h``; None: uniform ``h``), ``iterations`` rounds of split,
    collapse, flip and smoothing, then the enclosed volume restored by a normal offset (``restore_volume``)."""

    start = time.perf_counter()
    x = np.ascontiguousarray(points, dtype=np.float64)
    t = np.ascontiguousarray(triangles, dtype=np.int64)
    if x.ndim != 2 or x.shape[1] != 3 or t.ndim != 2 or t.shape[1] != 3 or len(t) < 4:
        raise SurfaceNotClosed("a closed surface needs (n, 3) points and at least four (m, 3) triangles")
    if len(np.unique(t)) != len(x):
        raise SurfaceNotClosed("the surface has points no triangle uses")
    _edges(t, len(x))  # closed and consistently oriented, or SurfaceNotClosed
    about = x.min(axis=0)
    volume_old = enclosed_volume(x, t, about)
    if volume_old <= 0.0:
        raise SurfaceNotClosed(f"the surface is oriented inward (it encloses {volume_old:.6g})")
    euler = _euler(t)
    fold_old = sharpest_fold(x, t)
    old = _OldSurface(x, t)
    state = _State(x, t, old, size_field(x, t, h, chord))
    for _ in range(iterations):
        for _pass in range(8):
            if not state.split():
                break
        for _pass in range(3):
            if not state.collapse():
                break
        for _pass in range(3):
            if not state.flip():
                break
        state.smooth()
    on_old = state.x.copy()
    volume_unrestored = enclosed_volume(state.x, state.t, about)
    offsets = _restore_volumes(x, t, state) if restore_volume else np.zeros(len(state.x))
    new_x = state.x + offsets[:, None] * vertex_normals(state.x, state.t)
    _check_output(new_x, state.t, euler, fold_old)
    return SurfaceRemesh(
        points=new_x,
        triangles=state.t,
        on_old=on_old,
        old_triangle=state.tri,
        barycentric=state.bary,
        vertex_offset=offsets,
        volume_old=volume_old,
        volume_unrestored=volume_unrestored,
        volume_new=enclosed_volume(new_x, state.t, about),
        area_old=float(triangle_areas(x, t).sum()),
        area_new=float(triangle_areas(new_x, state.t).sum()),
        quality_old=float(triangle_quality(x, t).min()),
        quality_new=float(triangle_quality(new_x, state.t).min()),
        fold_old=fold_old,
        fold_new=sharpest_fold(new_x, state.t),
        operations=dict(state.counts),
        seconds=time.perf_counter() - start,
    )


def _component_labels(t: Ints, n: int) -> Ints:
    rows = np.concatenate([t[:, 0], t[:, 1], t[:, 2]])
    cols = np.concatenate([t[:, 1], t[:, 2], t[:, 0]])
    _, labels = connected_components(csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n)), directed=False)
    return np.asarray(labels, dtype=np.int64)


def _restore_volumes(x: Floats, t: Ints, state: _State) -> Floats:
    """Each connected surface's volume restored separately (a nested membrane's or a cavity's signed volume would
    otherwise cancel another's): a uniform offset along its vertex normals, by Newton's method, matched to the old
    component its vertices' provenance lies on. Each vertex's offset."""
    old_label = _component_labels(t, len(x))
    new_label = _component_labels(state.t, len(state.x))
    from_old = old_label[t[state.tri, 0]]
    match = np.array([np.bincount(from_old[new_label == c]).argmax() for c in range(new_label.max() + 1)])
    if len(np.unique(match)) != len(match) or len(match) != old_label.max() + 1:
        raise SurfaceRemeshFailed(
            f"the remesh changed the membrane's connected surfaces ({old_label.max() + 1} → {new_label.max() + 1}, "
            "or two matched to one)"
        )
    normals = vertex_normals(state.x, state.t)
    offsets = np.zeros(len(state.x))
    for c, o in enumerate(match):
        tri_new = state.t[new_label[state.t[:, 0]] == c]
        tri_old = t[old_label[t[:, 0]] == o]
        about = x[old_label == o].min(axis=0)
        target = enclosed_volume(x, tri_old, about)
        delta = 0.0
        for _ in range(12):
            trial = state.x + delta * normals
            volume = enclosed_volume(trial, tri_new, about)
            if abs(volume - target) <= 1e-14 * abs(target):
                break
            delta += (target - volume) / float(triangle_areas(trial, tri_new).sum())
        offsets[new_label == c] = delta
    return offsets


def _check_output(x: Floats, t: Ints, euler: int, fold_old: float) -> None:
    try:
        _edges(t, len(x))
    except SurfaceNotClosed as exc:
        raise SurfaceRemeshFailed(f"the remeshed membrane is not a closed oriented surface: {exc}") from exc
    if _euler(t) != euler:
        raise SurfaceRemeshFailed(
            f"the remesh changed the membrane's topology (Euler characteristic {euler} → {_euler(t)})"
        )
    smallest = float(triangle_areas(x, t).min())
    if smallest <= 0.0:
        raise SurfaceRemeshFailed("the remeshed membrane has a triangle of zero area")
    fold = sharpest_fold(x, t)
    if fold < min(fold_old, MAX_FOLD_COS):
        raise SurfaceRemeshFailed(
            f"the remeshed membrane folds back on itself (neighbouring normals at cos {fold:.3f}; the old surface's "
            f"sharpest {fold_old:.3f})"
        )


__all__ = [
    "SurfaceNotClosed",
    "SurfaceRemesh",
    "SurfaceRemeshError",
    "SurfaceRemeshFailed",
    "curvature",
    "edge_lengths",
    "enclosed_volume",
    "remesh_surface",
    "sharpest_fold",
    "size_field",
    "smallest_angle",
    "triangle_areas",
    "triangle_normals",
    "triangle_quality",
    "vertex_normals",
]
