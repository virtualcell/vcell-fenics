"""S5 (ADR 028 spike): a conservative P1 transfer between two triangulations of (nearly) the same closed surface in 3D.

**The surface supermesh, by planar blocks.** For each old triangle T_o, the new triangles near it (centroid within a
radius, normals agreeing, n_new·n_o > `cos_max`, and within `gap` of T_o's plane) are projected orthogonally into
T_o's plane; the old triangle and its candidates, in T_o's 2D frame, form one *block*; every block is laid out
side by side in one plane (translated so no two blocks overlap), and one call of libsupermesh's planar mixed-mass
kernel (`core.supermesh.mixed_mass_matrix`, d = 2) intersects them all and assembles
`B[j, i] = ∫_{T_o} ψ_j∘P_o⁻¹ φ_i` exactly on each piece. Rows and columns are summed back onto the real nodes.

- **Measure:** the old triangle's own (true) area. Where the projected candidates tile T_o (no fold), each old
  triangle is covered exactly, so `Σ_j B[j, i] = ∫ φ_i dA_old` and **the total is kept to round-off with no
  correction**: `1ᵀ M_new c_new = 1ᵀ B c_old = ∫ c_old dA_old`.
- **The price:** B's row sums `w_j = Σ_i B[j, i]` (node j's support measured in the old planes) differ from the new
  mass matrix's `m_j` (its true area) by O(h²κ) locally and by `A_old/A_new` globally: a constant field becomes
  `≈ (A_old/A_new)` — the remesh-induced dilution — plus O(h²κ) noise.
- **Uncovered new nodes:** `w_j / m_j` far below 1 (a new triangle that projects onto no old triangle, e.g. a folded
  neck) is reported; the lumped variant gives them the nearest covered node's value with no mass, as Transfer3D.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.linalg import cg
from scipy.spatial import cKDTree

from vcell_fenics.core.supermesh import mixed_mass_matrix

Floats = NDArray[np.float64]
Ints = NDArray[np.int64]


def tri_areas(x: Floats, T: Ints) -> Floats:
    return 0.5 * np.linalg.norm(np.cross(x[T[:, 1]] - x[T[:, 0]], x[T[:, 2]] - x[T[:, 0]]), axis=1)


def surface_mass(x: Floats, T: Ints) -> csr_matrix:
    area = tri_areas(x, T)
    local = (np.ones((3, 3)) + np.eye(3)) / 12.0
    rows = np.repeat(T, 3, axis=1).ravel()
    cols = np.tile(T, (1, 3)).ravel()
    return coo_matrix(((area[:, None, None] * local).ravel(), (rows, cols)), shape=(len(x), len(x))).tocsr()


def unit_normals(x: Floats, T: Ints) -> Floats:
    n = np.cross(x[T[:, 1]] - x[T[:, 0]], x[T[:, 2]] - x[T[:, 0]])
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-300)


def surface_mixed_mass(
    xo: Floats, To: Ints, xn: Floats, Tn: Ints, *, gap: float, cos_max: float = 0.0, normalize: bool = False
) -> tuple[csr_matrix, Floats]:
    """B (new nodes × old nodes) and each old triangle's covered area (in its own plane)."""
    no, nn = unit_normals(xo, To), unit_normals(xn, Tn)
    co, cn = xo[To].mean(axis=1), xn[Tn].mean(axis=1)
    edge_o = np.max([np.linalg.norm(xo[To[:, k]] - xo[To[:, (k + 1) % 3]], axis=1) for k in range(3)], axis=0)
    edge_n = np.max([np.linalg.norm(xn[Tn[:, k]] - xn[Tn[:, (k + 1) % 3]], axis=1) for k in range(3)])
    radius = edge_o + edge_n + gap
    tree = cKDTree(cn)
    lists = tree.query_ball_point(co, radius)
    po, pk = [], []
    for o, cand in enumerate(lists):
        cand = np.asarray(cand, dtype=np.int64)
        if cand.size == 0:
            continue
        keep = nn[cand] @ no[o] > cos_max
        cand = cand[keep]
        # within `gap` of the old triangle's plane (all three vertices)
        d = np.abs((xn[Tn[cand]] - xo[To[o, 0]]) @ no[o]).max(axis=1)
        cand = cand[d <= gap]
        po.append(np.full(cand.size, o))
        pk.append(cand)
    pair_o, pair_n = np.concatenate(po), np.concatenate(pk)
    # 2D frames per old triangle
    a = xo[To[:, 0]]
    e1 = xo[To[:, 1]] - a
    e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
    e2 = np.cross(no, e1)
    span = float(2.0 * radius.max() + 1.0)
    side = int(np.ceil(np.sqrt(len(To))))
    offset = np.stack([(np.arange(len(To)) % side) * span, (np.arange(len(To)) // side) * span], axis=1)

    def frame(points: Floats, o: Ints) -> Floats:
        rel = points - a[o][:, None, :]
        return np.stack([np.einsum("pkd,pd->pk", rel, e1[o]), np.einsum("pkd,pd->pk", rel, e2[o])], axis=2) + offset[
            o
        ][:, None, :]

    old2d = frame(xo[To], np.arange(len(To))).reshape(-1, 2)
    old_cells = np.arange(3 * len(To), dtype=np.int64).reshape(-1, 3)
    new2d = frame(xn[Tn[pair_n]], pair_o).reshape(-1, 2)
    new_cells = np.arange(3 * len(pair_n), dtype=np.int64).reshape(-1, 3)
    Bdup, _ = mixed_mass_matrix(old2d, old_cells, new2d, new_cells, rel_tol=1e-14)
    Bdup = Bdup.tocoo()
    rows = Tn[pair_n].ravel()[Bdup.row]
    cols = To.ravel()[Bdup.col]
    covered = np.bincount(Bdup.col // 3, weights=Bdup.data, minlength=len(To))
    data = Bdup.data
    if normalize:
        # each old triangle's mass distributed whole: its pieces scaled by area / covered (1 wherever the projected
        # candidates tile it); an old triangle no candidate covers gives its mass to the nearest new node
        area = 0.5 * np.linalg.norm(np.cross(xo[To[:, 1]] - xo[To[:, 0]], xo[To[:, 2]] - xo[To[:, 0]]), axis=1)
        # per old node of each old triangle (column of its block): ∫ φ_i over the triangle is exactly area / 3
        colsum = np.bincount(Bdup.col, weights=Bdup.data, minlength=3 * len(To))
        target = np.repeat(area / 3.0, 3)
        factor = np.where(colsum > 0, target / np.where(colsum > 0, colsum, 1.0), 0.0)
        data = data * factor[Bdup.col]
        bare = np.flatnonzero(covered <= 0)
        if bare.size:
            _, near = cKDTree(xn).query(co[bare])
            extra_r = np.repeat(np.asarray(near), 3)
            extra_c = To[bare].ravel()
            extra_v = np.repeat(area[bare] / 3.0, 3)
            rows = np.concatenate([rows, extra_r])
            cols = np.concatenate([cols, extra_c])
            data = np.concatenate([data, extra_v])
    B = coo_matrix((data, (rows, cols)), shape=(len(xn), len(xo))).tocsr()
    return B, covered


class SurfaceTransfer:
    def __init__(self, xo: Floats, To: Ints, xn: Floats, Tn: Ints, *, gap: float, normalize: bool = True) -> None:
        self.xo, self.To, self.xn, self.Tn = xo, To, xn, Tn
        self.B, self.covered = surface_mixed_mass(xo, To, xn, Tn, gap=gap, normalize=normalize)
        self.M = surface_mass(xn, Tn)
        self.m_new = np.asarray(self.M.sum(axis=1)).ravel()
        self.m_old = np.asarray(surface_mass(xo, To).sum(axis=1)).ravel()
        self.w = np.asarray(self.B.sum(axis=1)).ravel()
        self.area_old, self.area_new = float(tri_areas(xo, To).sum()), float(tri_areas(xn, Tn).sum())
        self.coverage_old = self.covered / tri_areas(xo, To)

    def project(self, c_old: Floats, *, lumped: bool = False, consistent: bool = False) -> Floats:
        """`lumped`: (B c)_j / w_j (convex, positive). `consistent`: B's rows scaled to the true areas first (keeps
        constants, not the total). Default: M c = B c (keeps the total)."""
        rhs = self.B @ c_old
        if consistent:
            rhs = rhs * (self.m_new / np.maximum(self.w, 1e-300))
        if lumped:
            out = np.zeros(len(self.xn))
            ok = self.w > 0
            out[ok] = rhs[ok] / self.m_new[ok]  # conservative (Σ m c = Σ B c); `consistent` scaled rhs by m/w
            if not ok.all():
                _, nearest = cKDTree(self.xn[ok]).query(self.xn[~ok])
                out[~ok] = out[ok][nearest]
            return out
        d = self.M.diagonal()
        P = csr_matrix((1.0 / d, (np.arange(len(d)), np.arange(len(d)))))
        c, info = cg(self.M, rhs, x0=rhs / self.m_new, rtol=1e-14, atol=0.0, M=P)
        assert info == 0
        return np.asarray(c)

    def totals(self, c_old: Floats, c_new: Floats) -> tuple[float, float]:
        return float(self.m_old @ c_old), float(self.m_new @ c_new)
