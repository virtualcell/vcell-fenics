"""The conservative transfer of a P1 membrane species between two triangulations of (nearly) the same closed surface
in 3D, by a planar surface supermesh (vcell-fenics ADR 028 amendment 1, A6: increment 2's membrane transfer).

**The surface supermesh, by planar blocks** (as ADR 028 A6 measured it in spike S5, `spike/028/surface_transfer.py`).
For each old triangle ``T_o``, the new triangles near it (centroid within reach, normal agreeing ``n_new · n_o > 0``,
all three vertices within ``gap`` of ``T_o``'s plane) are projected orthogonally into ``T_o``'s plane; ``T_o`` and its
candidates, in ``T_o``'s own 2D frame, form one *block*; every block is laid out side by side in one plane, and one
call of libsupermesh's planar mixed-mass kernel (`core.supermesh.mixed_mass_matrix`, d = 2) intersects them all and
assembles ``B[j, i] = ∫_{T_o} (ψ_j ∘ P_o⁻¹) φ_i`` exactly on each piece. Rows and columns are summed back onto the real
nodes.

**Each old node's integral distributed whole.** On each old triangle, each old node's column is scaled so that it sums
to ``∫_{T_o} φ_i dA = |T_o| / 3`` (1 wherever the projected candidates tile ``T_o``; where they do not, e.g. a folded
neck, the pieces found take the whole share); an old triangle nothing covers gives its share to the nearest new node.
So ``Σ_j B[j, i] = ∫ φ_i dA_old`` exactly, and ``1ᵀ M_new c_new = 1ᵀ B c_old = ∫ c_old dA_old``: **the total is kept to
round-off** with no other correction (ADR 028 A6, settling decision 3 (b)'s first two questions).

**The price, and what ADR 028 stops on** (A6 (a′)). ``B``'s row sums ``w_j`` (new node j's support measured in the old
planes) differ from the new lumped masses ``m_j`` by ``O(h² κ)`` on a smooth surface, and by the **local area change**
where a remesh changes the area (a creased groove): a conservative transfer turns it into a density change, so a
constant field becomes ``≈ w_j / m_j``. The transfer reports ``A_new / A_old`` (the global stop, ``|· − 1| > 1e-2``)
and the **local concentration** ``max_j |w_j / m_j − 1|`` and the constant's image ``max |c_const − 1|`` (the local
stop, ``> τ``; τ is set by the groove convergence study, ADR 028 A6).

Three variants: ``"conservative"`` (``M_new c = B c_old``, second order on smooth surfaces, the total kept),
``"lumped"`` (``c_j = (B c_old)_j / m_j``, non-negative where ``c_old`` is, the total kept; a new node no old triangle
reaches takes its nearest covered node's value, the mass that adds taken back from its neighbours), and
``"consistent"`` (``B``'s rows scaled to ``m_j / w_j``: keeps constants, not the total; A6's option (c), for
comparison only).

References: Farrell PE, Maddison JR. Conservative interpolation between volume meshes by local Galerkin projection.
*Comput. Methods Appl. Mech. Eng.* 200:89–100 (2011), doi:10.1016/j.cma.2010.07.015 (*not read here*; through
`ACKNOWLEDGEMENTS.md`; libsupermesh's source was read for ADR 016): the planar triangle intersection. Jiao X, Heath
MT. Common-refinement-based data transfer between non-matching meshes in multiphysics simulations. *Int. J. Numer.
Methods Eng.* 61:2402–2427 (2004), doi:10.1002/nme.1147 (*not read; cited from memory*, as ADR 028 does): the common
refinement of two surface meshes this approximates by planar blocks.
"""

from __future__ import annotations

import time
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

from vcell_fenics.core.supermesh import mixed_mass_matrix
from vcell_fenics.core.supermesh_transfer_3d import take_back
from vcell_fenics.core.surface_remesh import triangle_areas, triangle_normals

Floats = NDArray[np.float64]
Ints = NDArray[np.int64]

Variant = Literal["conservative", "lumped", "consistent"]

UNCOVERED = 0.5  # a new node whose w_j / m_j is under this is reported as uncovered
# the candidate pairs are found and cut by blocks of this many old triangles, so their arrays (every new triangle
# within reach of each old one, before the cuts) are bounded (ADR 028 increment 2b: the groove study at h = 0.0625
# peaked at 11.8 GB, these arrays most of it); every cut is per old triangle, so the result is the same
CHUNK = 16384


class SurfaceTransferError(RuntimeError):
    """The membrane transfer could not be made (ADR 028 A6)."""


def surface_mixed_mass(
    old_points: Floats, old_triangles: Ints, new_points: Floats, new_triangles: Ints, *, gap: float
) -> tuple[csr_matrix, Floats]:
    """``B`` (new nodes × old nodes, each old node's integral distributed whole; the module docstring) and each old
    triangle's covered fraction in its own plane (1 where the projected candidates tile it)."""

    xo, to = np.asarray(old_points, dtype=np.float64), np.asarray(old_triangles, dtype=np.int64)
    xn, tn = np.asarray(new_points, dtype=np.float64), np.asarray(new_triangles, dtype=np.int64)
    no, nn = triangle_normals(xo, to), triangle_normals(xn, tn)
    co, cn = xo[to].mean(axis=1), xn[tn].mean(axis=1)
    # each triangle's reach: its corners' largest distance from its centroid. A new triangle whose projection can
    # overlap an old one has its centroid within reach_o + reach_n of the old centroid in the old plane, and within
    # gap of it across: so within reach_o + max reach_n + gap in 3D (the search), then the exact in-plane test.
    reach_o = np.linalg.norm(xo[to] - co[:, None, :], axis=2).max(axis=1)
    reach_n = np.linalg.norm(xn[tn] - cn[:, None, :], axis=2).max(axis=1)
    tree = cKDTree(cn)
    comp_o, comp_n = _components(xo, to, xn, tn)
    relief = _relief(xo, to, no)
    reach_n_max = float(reach_n.max())
    chosen_o: list[Ints] = []
    chosen_n: list[Ints] = []
    for first in range(0, len(to), CHUNK):  # by blocks of old triangles: every test is per old triangle
        rows = np.arange(first, min(first + CHUNK, len(to)), dtype=np.int64)
        lists = tree.query_ball_point(co[rows], reach_o[rows] + reach_n_max + gap)
        counts = np.fromiter((len(c) for c in lists), dtype=np.int64, count=len(lists))
        pair_o = np.repeat(rows, counts)
        pair_n = np.fromiter((j for c in lists for j in c), dtype=np.int64, count=int(counts.sum()))
        del lists
        offset = cn[pair_n] - co[pair_o]
        across = np.einsum("ij,ij->i", offset, no[pair_o])
        lateral = np.linalg.norm(offset - across[:, None] * no[pair_o], axis=1)
        del offset
        keep = (
            (np.einsum("ij,ij->i", nn[pair_n], no[pair_o]) > 0.0)
            & (lateral <= reach_o[pair_o] + reach_n[pair_n])
            & (comp_o[pair_o] == comp_n[pair_n])  # never onto another membrane (a nested ball, a second cell)
        )
        pair_o, pair_n, across, lateral = pair_o[keep], pair_n[keep], across[keep], lateral[keep]
        height = np.abs(np.einsum("pkd,pd->pk", xn[tn[pair_n]] - xo[to[pair_o, 0]][:, None, :], no[pair_o])).max(axis=1)
        # the nearest layer only: a same-facing sheet of the same membrane further across than the old surface's own
        # relief around the old triangle (a fold stacked over it) takes nothing from it
        layer = np.abs(across)
        inside = lateral <= reach_o[pair_o]
        nearest = np.full(len(to), np.inf)
        np.minimum.at(nearest, pair_o[inside], layer[inside])
        unset = ~np.isfinite(nearest)
        if unset.any():
            fallback = np.full(len(to), np.inf)
            np.minimum.at(fallback, pair_o, layer)
            nearest[unset] = fallback[unset]
        near = (height <= gap) & (layer <= nearest[pair_o] + relief[pair_o])
        chosen_o.append(pair_o[near])
        chosen_n.append(pair_n[near])
    pair_o, pair_n = np.concatenate(chosen_o), np.concatenate(chosen_n)
    # each old triangle's orthonormal frame, and its block's place in the common plane
    origin = xo[to[:, 0]]
    e1 = xo[to[:, 1]] - origin
    e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
    e2 = np.cross(no, e1)
    # a block spans at most its old triangle's edge plus reach_o + 2 reach_n around the old corner `origin`
    span = 2.5 * float(3.0 * reach_o.max() + 2.0 * reach_n.max())  # relative: metre-scale coordinates keep digits
    side = int(np.ceil(np.sqrt(len(to))))
    place = np.stack([(np.arange(len(to)) % side) * span, (np.arange(len(to)) // side) * span], axis=1)

    def frame(corners: Floats, o: Ints) -> Floats:
        rel = corners - origin[o][:, None, :]
        flat = np.stack([np.einsum("pkd,pd->pk", rel, e1[o]), np.einsum("pkd,pd->pk", rel, e2[o])], axis=2)
        return np.asarray(flat + place[o][:, None, :], dtype=np.float64)

    old2d = frame(xo[to], np.arange(len(to), dtype=np.int64)).reshape(-1, 2)
    new2d = frame(xn[tn[pair_n]], pair_o).reshape(-1, 2)
    blocks, _ = mixed_mass_matrix(
        old2d,
        np.arange(3 * len(to), dtype=np.int64).reshape(-1, 3),
        new2d,
        np.arange(3 * len(pair_n), dtype=np.int64).reshape(-1, 3),
        rel_tol=1e-14,
    )
    blocks = blocks.tocoo()
    area = triangle_areas(xo, to)
    covered = np.bincount(blocks.col // 3, weights=blocks.data, minlength=len(to)) / np.where(area > 0, area, 1.0)
    # each old node's share of each old triangle distributed whole over that triangle's pieces
    column = np.bincount(blocks.col, weights=blocks.data, minlength=3 * len(to))
    target = np.repeat(area / 3.0, 3)
    factor = np.where(column > 0.0, target / np.where(column > 0.0, column, 1.0), 0.0)
    rows = tn[pair_n].ravel()[blocks.row]
    cols = to.ravel()[blocks.col]
    data = blocks.data * factor[blocks.col]
    bare = np.flatnonzero(column.reshape(-1, 3).sum(axis=1) <= 0.0)
    if bare.size:  # nothing projects onto it: its share goes to the nearest new node of its own membrane
        target_node = np.zeros(bare.size, dtype=np.int64)
        for c in np.unique(comp_o[bare]):
            mine = comp_o[bare] == c
            pool = np.unique(tn[comp_n == c]) if (comp_n == c).any() else np.arange(len(xn))
            _, nearest_node = cKDTree(xn[pool]).query(co[bare[mine]])
            target_node[mine] = pool[np.asarray(nearest_node, dtype=np.int64)]
        rows = np.concatenate([rows, np.repeat(target_node, 3)])
        cols = np.concatenate([cols, to[bare].ravel()])
        data = np.concatenate([data, np.repeat(area[bare] / 3.0, 3)])
    mixed = coo_matrix((data, (rows, cols)), shape=(len(xn), len(xo))).tocsr()
    return mixed, covered


class SurfaceTransfer:
    """The transfer from one closed triangulated surface to another, built once and applied to any number of P1
    fields (the module docstring). ``gap``: how far from an old triangle's plane a new triangle may lie and still be
    projected onto it (ADR 028 phase 2b passes ``h``)."""

    def __init__(
        self, old_points: Floats, old_triangles: Ints, new_points: Floats, new_triangles: Ints, *, gap: float
    ) -> None:
        start = time.perf_counter()
        self.old_points = np.asarray(old_points, dtype=np.float64)
        self.old_triangles = np.asarray(old_triangles, dtype=np.int64)
        self.new_points = np.asarray(new_points, dtype=np.float64)
        self.new_triangles = np.asarray(new_triangles, dtype=np.int64)
        self.mixed, self.coverage_old = surface_mixed_mass(
            self.old_points, self.old_triangles, self.new_points, self.new_triangles, gap=gap
        )
        self.mass_new = _surface_mass(self.new_points, self.new_triangles)
        self.lumped_new = np.asarray(self.mass_new.sum(axis=1)).ravel()
        self.lumped_old = np.asarray(_surface_mass(self.old_points, self.old_triangles).sum(axis=1)).ravel()
        self.w = np.asarray(self.mixed.sum(axis=1)).ravel()
        self.area_old = float(triangle_areas(self.old_points, self.old_triangles).sum())
        self.area_new = float(triangle_areas(self.new_points, self.new_triangles).sum())
        ratio = self.w / self.lumped_new
        self.uncovered = np.flatnonzero(ratio < UNCOVERED)
        self.local_concentration = float(np.abs(ratio - 1.0).max())
        self.ratio_range = (float(ratio.min()), float(ratio.max()))
        self._lu = splu(self.mass_new.tocsc())
        self._constant: Floats | None = None
        self.seconds = time.perf_counter() - start

    @property
    def area_ratio(self) -> float:
        """``A_new / A_old``."""
        return self.area_new / self.area_old

    @property
    def constant_image(self) -> Floats:
        """A constant 1's image under the conservative transfer (``c_const``)."""
        if self._constant is None:
            self._constant = self.project(np.ones(len(self.old_points)))
        return self._constant

    @property
    def constant_deviation(self) -> float:
        """``max |c_const − 1|``."""
        return float(np.abs(self.constant_image - 1.0).max())

    def project(self, c_old: Floats, *, variant: Variant = "conservative") -> Floats:
        """``c_old`` (P1 on the old surface's points) on the new surface's points (the module docstring)."""
        c = np.asarray(c_old, dtype=np.float64)
        if c.shape != (len(self.old_points),):
            raise SurfaceTransferError(f"a field of {c.shape} values for {len(self.old_points)} old points")
        rhs = self.mixed @ c
        if variant == "conservative":
            return np.asarray(self._lu.solve(rhs), dtype=np.float64)
        if variant == "consistent":
            scaled = rhs * (self.lumped_new / np.where(self.w > 0.0, self.w, 1.0))
            return np.asarray(self._lu.solve(scaled), dtype=np.float64)
        if variant != "lumped":
            raise SurfaceTransferError(f"unknown transfer variant {variant!r}")
        out = rhs / self.lumped_new
        poor = np.zeros(len(out), dtype=bool)
        poor[self.uncovered] = True  # w_j < UNCOVERED m_j: (B c)_j / m_j would be too small there
        if poor.any():
            if (c < 0.0).any():
                raise SurfaceTransferError(
                    f"{int(poor.sum())} new membrane node(s) are covered under {UNCOVERED:g} of their area, and the "
                    "lumped variant can take back the mass their values add only from a non-negative field"
                )
            if poor.all():
                raise SurfaceTransferError("no new membrane node is covered by the old surface")
            _, nearest = cKDTree(self.new_points[~poor]).query(self.new_points[poor])
            donor = np.flatnonzero(~poor)[np.asarray(nearest, dtype=np.int64)]
            raised = np.maximum(out[poor], out[donor])  # the nearest well covered value, never less than its own
            debt = np.zeros(len(out))
            np.add.at(debt, donor, self.lumped_new[poor] * (raised - out[poor]))
            held = np.where(poor, 0.0, self.lumped_new * out)
            taken = take_back(held, debt, _adjacency(self.new_triangles, len(out)))
            if taken is None:
                raise SurfaceTransferError("the lumped membrane transfer could not take back the uncovered nodes' mass")
            out = np.where(poor, 0.0, taken / self.lumped_new)
            out[poor] = raised
        return np.asarray(out, dtype=np.float64)

    def totals(self, c_old: Floats, c_new: Floats) -> tuple[float, float]:
        """``∫ c_old dA_old`` and ``∫ c_new dA_new`` (P1, exact)."""
        return float(self.lumped_old @ c_old), float(self.lumped_new @ c_new)


def _relief(x: Floats, t: Ints, normal: Floats) -> Floats:
    """Each triangle's local relief: the largest distance from its plane of any vertex of a triangle sharing a vertex
    with it (the old surface's own curvature and creases there), the band the nearest layer is taken within."""
    incidence = csr_matrix((np.ones(3 * len(t)), (np.repeat(np.arange(len(t)), 3), t.ravel())), shape=(len(t), len(x)))
    ring = ((incidence @ incidence.T) @ incidence).tocoo()  # triangle -> the vertices of its neighbours
    height = np.abs(np.einsum("ij,ij->i", x[ring.col] - x[t[ring.row, 0]], normal[ring.row]))
    out = np.zeros(len(t))
    np.maximum.at(out, ring.row, height)
    return out


def _labels(t: Ints, n: int) -> Ints:
    """Each vertex's connected component."""
    rows = np.concatenate([t[:, 0], t[:, 1], t[:, 2]])
    cols = np.concatenate([t[:, 1], t[:, 2], t[:, 0]])
    _, labels = connected_components(csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n)), directed=False)
    return np.asarray(labels, dtype=np.int64)


def _components(xo: Floats, to: Ints, xn: Floats, tn: Ints) -> tuple[Ints, Ints]:
    """Each old and each new triangle's membrane: the old surface's connected components, each new component matched
    to the old one most of its vertices are nearest to."""
    old_v, new_v = _labels(to, len(xo)), _labels(tn, len(xn))
    if old_v.max() == 0:
        return np.zeros(len(to), dtype=np.int64), np.zeros(len(tn), dtype=np.int64)
    _, nearest = cKDTree(xo).query(xn)
    vote = old_v[np.asarray(nearest, dtype=np.int64)]
    match = np.zeros(int(new_v.max()) + 1, dtype=np.int64)
    for c in range(len(match)):
        match[c] = np.bincount(vote[new_v == c]).argmax()
    return old_v[to[:, 0]], match[new_v[tn[:, 0]]]


def _surface_mass(x: Floats, t: Ints) -> csr_matrix:
    """The P1 mass matrix of a triangle surface in 3D (exact on the flat triangles)."""
    area = triangle_areas(x, t)
    local = (np.ones((3, 3)) + np.eye(3)) / 12.0
    rows = np.repeat(t, 3, axis=1).ravel()
    cols = np.tile(t, (1, 3)).ravel()
    return coo_matrix(((area[:, None, None] * local).ravel(), (rows, cols)), shape=(len(x), len(x))).tocsr()


def _adjacency(t: Ints, n: int) -> csr_matrix:
    rows = np.concatenate([t[:, 0], t[:, 1], t[:, 2], t[:, 1], t[:, 2], t[:, 0]])
    cols = np.concatenate([t[:, 1], t[:, 2], t[:, 0], t[:, 0], t[:, 1], t[:, 2]])
    return csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))


__all__ = ["SurfaceTransfer", "SurfaceTransferError", "surface_mixed_mass"]
