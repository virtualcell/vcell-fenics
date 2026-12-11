"""S5 (ADR 028 spike), option (c2): an isotropic surface remesher by local operations (after Botsch & Kobbelt 2004,
"A remeshing approach to multiresolution modeling", SGP'04 — cited from memory, not read here): split edges longer
than 4/3 L, collapse edges shorter than 4/5 L, flip edges toward valence 6, tangential smoothing, each vertex then
placed back on the old surface. Pure Python/numpy, sequential; a spike, not tuned.

The reference surface (`place`):
- "pl": the closest point on the old triangles (`remesh_3d.snap_to_surface`): the new vertices lie on the old
  piecewise-flat surface, so the new triangles are chords of it.
- "phong": the closest point on the old triangles, then lifted by Phong tessellation of that old triangle (Boubekeur
  & Alexa 2008, cited from memory; old vertex normals, α = 3/4): a curved, C⁰ reconstruction that puts the new vertices
  near the smooth surface the old one approximates.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from vcell_fenics.backend.remesh_3d import _closest_on_triangles

Floats = NDArray[np.float64]
Ints = NDArray[np.int64]


def vertex_normals(x: Floats, T: Ints) -> Floats:
    n = np.cross(x[T[:, 1]] - x[T[:, 0]], x[T[:, 2]] - x[T[:, 0]])  # area-weighted
    vn = np.zeros_like(x)
    for k in range(3):
        np.add.at(vn, T[:, k], n)
    return vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-300)


class Reference:
    """The old surface, to place new vertices on."""

    def __init__(self, x: Floats, T: Ints, mode: str = "pl") -> None:
        self.x, self.T, self.mode = x, T, mode
        self.a, self.b, self.c = x[T[:, 0]], x[T[:, 1]], x[T[:, 2]]
        self.tree = cKDTree((self.a + self.b + self.c) / 3)
        self.vn = vertex_normals(x, T)

    def place(self, q: Floats, k: int = 12) -> Floats:
        k = min(k, len(self.T))
        _, near = self.tree.query(q, k=k)
        near = np.asarray(near).reshape(len(q), k)
        best = np.empty_like(q)
        bt = np.zeros(len(q), dtype=np.int64)
        bd = np.full(len(q), np.inf)
        for j in range(k):
            t = near[:, j]
            p = _closest_on_triangles(q, self.a[t], self.b[t], self.c[t])
            d = np.linalg.norm(p - q, axis=1)
            better = d < bd
            best[better], bd[better], bt[better] = p[better], d[better], t[better]
        if self.mode == "pl":
            return best
        # Phong tessellation of the old triangle at the closest point
        tri = self.T[bt]
        v = self.x[tri]
        n = self.vn[tri]
        # barycentric coordinates of best in its triangle
        e0, e1, ep = v[:, 1] - v[:, 0], v[:, 2] - v[:, 0], best - v[:, 0]
        d00, d01, d11 = (e0 * e0).sum(1), (e0 * e1).sum(1), (e1 * e1).sum(1)
        d20, d21 = (ep * e0).sum(1), (ep * e1).sum(1)
        den = d00 * d11 - d01 * d01
        l1 = (d11 * d20 - d01 * d21) / den
        l2 = (d00 * d21 - d01 * d20) / den
        lam = np.stack([1 - l1 - l2, l1, l2], 1)
        proj = best[:, None, :] - np.einsum("pk,pkd->pkd", np.einsum("pkd,pkd->pk", best[:, None, :] - v, n), n)
        star = np.einsum("pk,pkd->pd", lam, proj)
        return 0.25 * best + 0.75 * star


def _edges(T: list[list[int]]) -> dict[tuple[int, int], list[int]]:
    e: dict[tuple[int, int], list[int]] = defaultdict(list)
    for f, t in enumerate(T):
        if t is None:
            continue
        for k in range(3):
            a, b = t[k], t[(k + 1) % 3]
            e[(a, b) if a < b else (b, a)].append(f)
    return e


def _normal(x: list[Floats], t: list[int]) -> Floats:
    n = np.cross(x[t[1]] - x[t[0]], x[t[2]] - x[t[0]])
    return n / max(float(np.linalg.norm(n)), 1e-300)


def curvature(x: Floats, T: Ints) -> Floats:
    """A crude per-vertex curvature: the largest angle between its normal and a neighbour's, over their distance."""
    vn = vertex_normals(x, T)
    e = np.unique(np.sort(T[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1), axis=0)
    ang = np.arccos(np.clip(np.einsum("ij,ij->i", vn[e[:, 0]], vn[e[:, 1]]), -1, 1))
    k = ang / np.maximum(np.linalg.norm(x[e[:, 0]] - x[e[:, 1]], axis=1), 1e-300)
    out = np.zeros(len(x))
    np.maximum.at(out, e[:, 0], k)
    np.maximum.at(out, e[:, 1], k)
    return out


def remesh(
    x0: Floats, T0: Ints, L: float, ref: Reference, iterations: int = 5, chord: float | None = None
) -> tuple[Floats, Ints]:
    """`chord` (a length): a curvature-adapted target, L(p) = clip(sqrt(8 chord / κ), L/4, L), κ from the old surface
    at its nearest vertex, so no new edge cuts a chord deeper than about `chord`."""
    x = [p.copy() for p in x0]
    T: list = [list(map(int, t)) for t in T0]
    if chord is None:
        size = lambda p: L  # noqa: E731
    else:
        kappa = curvature(ref.x, ref.T)
        local = np.clip(np.sqrt(8.0 * chord / np.maximum(kappa, 1e-12)), L / 4.0, L)
        vtree = cKDTree(ref.x)
        size = lambda p: float(local[vtree.query(p)[1]])  # noqa: E731
    for _ in range(iterations):
        # 1. split long edges
        for _pass in range(4):
            E = _edges(T)
            long = sorted(
                (
                    (float(np.linalg.norm(x[a] - x[b])), (a, b))
                    for (a, b) in E
                    if np.linalg.norm(x[a] - x[b]) > 4.0 / 3.0 * size(0.5 * (x[a] + x[b]))
                ),
                reverse=True,
            )
            if not long:
                break
            touched: set[int] = set()
            for _, (a, b) in long:
                fs = E[(a, b)]
                if len(fs) != 2 or any(f in touched for f in fs):
                    continue
                m = len(x)
                x.append(0.5 * (x[a] + x[b]))
                new_faces = []
                for f in fs:
                    t = T[f]
                    k = next(i for i in range(3) if {t[i], t[(i + 1) % 3]} == {a, b})
                    p, q, r = t[k], t[(k + 1) % 3], t[(k + 2) % 3]
                    T[f] = [p, m, r]
                    new_faces.append([m, q, r])
                    touched.add(f)
                for nf in new_faces:
                    T.append(nf)
                    touched.add(len(T) - 1)
        # 2. collapse short edges
        E = _edges(T)
        vf: dict[int, set[int]] = defaultdict(set)
        for f, t in enumerate(T):
            if t is not None:
                for v in t:
                    vf[v].add(f)
        short = sorted(
            (float(np.linalg.norm(x[a] - x[b])), (a, b))
            for (a, b) in E
            if np.linalg.norm(x[a] - x[b]) < 0.8 * size(0.5 * (x[a] + x[b]))
        )
        dead: set[int] = set()
        locked: set[int] = set()
        for _, (a, b) in short:
            if a in dead or b in dead or a in locked or b in locked:
                continue
            fs = [f for f in vf[a] & vf[b] if T[f] is not None]
            if len(fs) != 2:
                continue
            na = {v for f in vf[a] if T[f] is not None for v in T[f]} - {a}
            nb = {v for f in vf[b] if T[f] is not None for v in T[f]} - {b}
            if len(na & nb) != 2:  # link condition
                continue
            mid = 0.5 * (x[a] + x[b])
            if any(np.linalg.norm(mid - x[v]) > 4.0 / 3.0 * size(mid) for v in (na | nb) - {a, b}):
                continue
            ok = True
            for f in (vf[a] | vf[b]) - set(fs):
                t = T[f]
                if t is None:
                    continue
                new_t = [a if v == b else v for v in t]
                old_n = _normal(x, t)
                xm = list(x)
                xm[a] = mid
                if float(_normal(xm, new_t) @ old_n) < 0.5:
                    ok = False
                    break
            if not ok:
                continue
            x[a] = mid
            for f in fs:
                T[f] = None
            for f in list(vf[b]):
                if T[f] is not None:
                    T[f] = [a if v == b else v for v in T[f]]
                    vf[a].add(f)
            dead.add(b)
            locked |= na | nb
        # 3. flips toward valence 6
        E = _edges(T)
        val: dict[int, int] = defaultdict(int)
        for a, b in E:
            val[a] += 1
            val[b] += 1
        busy: set[int] = set()
        for (a, b), fs in list(E.items()):
            if len(fs) != 2 or fs[0] in busy or fs[1] in busy:
                continue
            t1, t2 = T[fs[0]], T[fs[1]]
            if t1 is None or t2 is None:
                continue
            c = next(v for v in t1 if v not in (a, b))
            d = next(v for v in t2 if v not in (a, b))
            if c == d or ((c, d) if c < d else (d, c)) in E:
                continue
            before = sum(abs(val[v] - 6) for v in (a, b, c, d))
            after = abs(val[a] - 7) + abs(val[b] - 7) + abs(val[c] - 5) + abs(val[d] - 5)
            if after >= before or val[a] <= 3 or val[b] <= 3:
                continue
            # orientation: t1 has a->b or b->a
            k = t1.index(c)
            p, q = t1[(k + 1) % 3], t1[(k + 2) % 3]  # t1 = (c, p, q)
            n1, n2 = [c, p, d], [d, q, c]
            if float(_normal(x, n1) @ _normal(x, t1)) < 0.7 or float(_normal(x, n2) @ _normal(x, t2)) < 0.7:
                continue
            T[fs[0]], T[fs[1]] = n1, n2
            val[a] -= 1
            val[b] -= 1
            val[c] += 1
            val[d] += 1
            busy |= set(fs)
        # compact
        T = [t for t in T if t is not None]
        used = sorted({v for t in T for v in t})
        remap = {v: i for i, v in enumerate(used)}
        x = [x[v] for v in used]
        T = [[remap[v] for v in t] for t in T]
        # 4. tangential smoothing, then back onto the old surface
        X = np.array(x)
        TA = np.array(T, dtype=np.int64)
        vn = vertex_normals(X, TA)
        acc = np.zeros_like(X)
        cnt = np.zeros(len(X))
        for i, j in ((0, 1), (1, 2), (2, 0), (1, 0), (2, 1), (0, 2)):
            np.add.at(acc, TA[:, i], X[TA[:, j]])
            np.add.at(cnt, TA[:, i], 1.0)
        centroid = acc / cnt[:, None]
        dlt = centroid - X
        dlt -= np.einsum("ij,ij->i", dlt, vn)[:, None] * vn
        X = ref.place(X + 0.5 * dlt)
        x = [p for p in X]
    return np.array(x), np.array(T, dtype=np.int64)


def quality(x: Floats, T: Ints) -> Floats:
    a, b, c = x[T[:, 0]], x[T[:, 1]], x[T[:, 2]]
    A = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    l2 = ((b - a) ** 2).sum(1) + ((c - b) ** 2).sum(1) + ((a - c) ** 2).sum(1)
    return np.asarray(4 * np.sqrt(3) * A / l2)


def edge_lengths(x: Floats, T: Ints) -> Floats:
    e = np.sort(T[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    e = np.unique(e, axis=0)
    return np.asarray(np.linalg.norm(x[e[:, 0]] - x[e[:, 1]], axis=1))


def enclosed_volume(x: Floats, T: Ints) -> float:
    return float(np.einsum("ij,ij->i", x[T[:, 0]], np.cross(x[T[:, 1]], x[T[:, 2]])).sum() / 6.0)
