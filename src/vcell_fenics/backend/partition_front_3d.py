"""The 3D moving partition's front: its limits, its contact stop and its as-built baseline (vcell-fenics ADR 028
decisions 4, 5 and 7, Amendment 1 A3). Pure numpy: the caller (`moving_partition.MovingPartition`) gathers what it
needs and reduces over MPI.

1. **The membrane limits** (decision 5 as amended by A3): after every applied move, the moving membrane's longest
   edge past `LONGEST_GROWTH` times its longest as built, its shortest below `SHORTEST_SHRINK` times its shortest as
   built, or its smallest triangle quality (`4√3·A / Σℓ²`, 1 equilateral) below `QUALITY_DROP` times its smallest as
   built or below the absolute `QUALITY_FLOOR`. Every threshold but the floor is relative to the membrane as built,
   because a label-route or image membrane has edges under `h/4` and qualities near 0.25 as built (A3, spike S2),
   which an absolute threshold would stop at t = 0. Where the partition can remesh, passing a limit triggers a
   remesh that renews the moving membrane (increment 2b, `partition_membrane_3d`); otherwise it is
   `MembraneDegraded`, a named stop (increment 1's behaviour). After a membrane remesh the edge limits are relative
   to the remeshed membrane, the quality floor stays the realized membrane's (`rebased`), and the remesh's own
   stops apply: `AREA_STOP` on ``|A_new/A_old − 1|`` and `LOCAL_STOP` (τ) on ``max |c_const − 1|``.
2. **The contact stop** (decision 4 (b), ADR 016 decision 5 in 3D), on rank 0 after every move: the moving
   membrane's gap to itself across either compartment beside it (a neck pinching, a notch closing), to the box and to
   every other membrane. A partner across the gap is found as `core.region_remesh_netgen.local_thickness` finds one —
   a vertex along this vertex's normal (either way) whose own normal points back along that line, which excludes a
   crease's flanks — and the gap is measured exactly to the partner's incident triangles
   (`remesh_3d._closest_on_triangles`). To another membrane the gap is measured vertex to triangle both ways; an
   edge–edge closest pair is not searched, so the gap may be overestimated by up to the sagitta of an edge
   (*inferred*: small at the threshold below). The run stops below `δ = min(h/4, g₀/2)`, `g₀` the gap as built
   (capped at `h/2`, as in 2D), so a geometry built with a narrow gap stops only close to true contact.
3. **The baseline** (`FrontBaseline`): the as-built membrane's longest and shortest edges and smallest quality, the
   realized parent's smallest dihedral angle (the fresh-dihedral stop of A3 (b) compares each refill with it) and the
   contact threshold. It is measured once, on the realized partition, and carried across every remesh: a refill
   keeps the membrane's triangles (decision 1 (a)), so the as-built membrane is still the realized one; a membrane
   remesh rebases its edges (`rebased`).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from vcell_fenics.backend.discrete import MeshQualityError
from vcell_fenics.backend.remesh_3d import _closest_on_triangles

Floats = NDArray[np.float64]
Ints = NDArray[np.int64]

# A3 (a): the moving membrane's limits, relative to its as-built values (the quality floor absolute)
LONGEST_GROWTH = 2.0
SHORTEST_SHRINK = 0.5
QUALITY_DROP = 0.5
QUALITY_FLOOR = 0.1
# increment 2b (Jim, 2026-12-15): after a membrane remesh, the global area stop |A_new/A_old − 1| > AREA_STOP and the
# local stop max|c_const − 1| > LOCAL_STOP (τ: how far the conservative transfer distorts a uniform species)
AREA_STOP = 1.0e-2
LOCAL_STOP = 0.1
# A3 (b): a refill whose smallest dihedral angle is under this fraction of the realized mesh's stops the run
FRESH_DIHEDRAL_FRACTION = 0.25
# decision 5: the volume mesh is remeshed when its smallest dihedral falls under this fraction of the fresh mesh's
# own (no absolute floor: a refill keeps small skeleton triangles, whose small angles an absolute floor would
# re-trigger at every step)
DIHEDRAL_TRIGGER = 0.25
# a partner across a gap lies within this angle of a vertex's normal, and its own normal points back (cosines)
_ACROSS = 0.8


class MembraneDegraded(MeshQualityError):
    """The moving membrane's own triangles have degraded past a limit relative to the membrane as built (ADR 028
    decision 5, A3), where the run cannot remesh the partition: a stop by name. Where it can, the limits trigger a
    membrane remesh instead (increment 2b)."""


@dataclass(frozen=True)
class MembraneMeasures:
    """A triangulated membrane's longest and shortest edge and smallest triangle quality."""

    longest_edge: float
    shortest_edge: float
    min_quality: float


@dataclass(frozen=True)
class FrontBaseline:
    """The moving membrane and the parent as realized (the module docstring, item 3)."""

    membrane: str
    as_built: MembraneMeasures
    realized_min_dihedral: float
    contact_gap: float  # g₀, capped at h/2
    contact_threshold: float  # δ = min(h/4, g₀/2)
    h: float


def triangle_quality(x: Floats, triangles: Ints) -> Floats:
    """Each triangle's quality `4√3·A / Σℓ²` (1 for an equilateral triangle, 0 for a collapsed one)."""

    a, b, c = x[triangles[:, 0]], x[triangles[:, 1]], x[triangles[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    squares = np.sum((b - a) ** 2, axis=1) + np.sum((c - b) ** 2, axis=1) + np.sum((a - c) ** 2, axis=1)
    quality: Floats = 4.0 * np.sqrt(3.0) * area / np.where(squares > 0.0, squares, 1.0)
    return quality


def membrane_measures(x: Floats, triangles: Ints) -> MembraneMeasures:
    """The measures of the triangles ``(x, triangles)`` (local: the caller reduces them over MPI). An empty set gives
    the reduction's neutral values."""

    if not len(triangles):
        return MembraneMeasures(0.0, np.inf, np.inf)
    edges = np.concatenate(
        [np.linalg.norm(x[triangles[:, k]] - x[triangles[:, (k + 1) % 3]], axis=1) for k in range(3)]
    )
    return MembraneMeasures(float(edges.max()), float(edges.min()), float(triangle_quality(x, triangles).min()))


def membrane_reasons(now: MembraneMeasures, baseline: FrontBaseline) -> list[str]:
    """The limits (the module docstring, item 1) ``now`` has passed, each said in words; empty if none."""

    built = baseline.as_built
    reasons = []
    if now.longest_edge > LONGEST_GROWTH * built.longest_edge:
        reasons.append(
            f"its longest edge {now.longest_edge:.3g} is past {LONGEST_GROWTH:g} times its longest as built "
            f"({built.longest_edge:.3g})"
        )
    if now.shortest_edge < SHORTEST_SHRINK * built.shortest_edge:
        reasons.append(
            f"its shortest edge {now.shortest_edge:.3g} is under {SHORTEST_SHRINK:g} times its shortest as built "
            f"({built.shortest_edge:.3g})"
        )
    floor = quality_floor(baseline)
    if now.min_quality < floor:
        reasons.append(
            f"its smallest triangle quality {now.min_quality:.3g} is under {floor:.3g} ({QUALITY_DROP:g} times its "
            f"smallest as built, {built.min_quality:.3g}, or the floor {QUALITY_FLOOR:g})"
        )
    return reasons


def quality_floor(baseline: FrontBaseline) -> float:
    """The smallest triangle quality the moving membrane may have (A3): ``max(QUALITY_DROP × as built, QUALITY_FLOOR)``,
    as built meaning as realized; a membrane remesh does not lower it (vcell-fenics ADR 028 increment 2b)."""

    return max(QUALITY_DROP * baseline.as_built.min_quality, QUALITY_FLOOR)


def rebased(baseline: FrontBaseline, now: MembraneMeasures) -> FrontBaseline:
    """The baseline after a membrane remesh (increment 2b): the edge limits relative to the remeshed membrane (decision
    5: "the realized one, or the last membrane remesh"; a curvature-sized remesh has edges from h/4 to about 4/3 h,
    which the realized membrane's edges would trip at once), the quality floor still the realized membrane's
    (`quality_floor`: the conservative reading, so a remesh never lowers it), the dihedral baseline and the contact
    threshold unchanged."""

    from dataclasses import replace

    as_built = MembraneMeasures(now.longest_edge, now.shortest_edge, baseline.as_built.min_quality)
    return replace(baseline, as_built=as_built)


def check_membrane(now: MembraneMeasures, baseline: FrontBaseline, where: str) -> None:
    """Raise `MembraneDegraded` if ``now`` (the reduced measures of the moving membrane after a move) has passed a
    limit (the module docstring, item 1). Used where the partition cannot remesh (increment 2b: a remesh renews the
    membrane where it can)."""

    reasons = membrane_reasons(now, baseline)
    if reasons:
        raise MembraneDegraded(
            f"{where}: the moving membrane {baseline.membrane!r}'s surface mesh has degraded ("
            + "; ".join(reasons)
            + "), and this run cannot remesh it (vcell-fenics ADR 028 decision 5), so the run stops here."
        )


def vertex_normals(x: Floats, triangles: Ints) -> Floats:
    """Area-weighted unit vertex normals of consistently oriented ``triangles`` (zero at an unused vertex)."""

    face = np.cross(x[triangles[:, 1]] - x[triangles[:, 0]], x[triangles[:, 2]] - x[triangles[:, 0]])
    normals = np.zeros_like(x)
    for k in range(3):
        np.add.at(normals, triangles[:, k], face)
    length = np.linalg.norm(normals, axis=1, keepdims=True)
    unit: Floats = normals / np.where(length > 0.0, length, 1.0)
    return unit


def _vertex_to_triangles(
    points: Floats, x: Floats, triangles: Ints, cap: float, skip: Ints | None = None
) -> tuple[float, int]:
    """The smallest distance (at most ``cap``) from any of ``points`` to any of ``triangles`` (on ``x``) and the
    point it is at (-1 if none is nearer than ``cap``). ``skip[k]`` (a vertex index of ``x``) drops the triangles
    incident to it for ``points[k]`` (its own)."""

    if not len(points) or not len(triangles):
        return cap, -1
    corners = x[triangles]
    centroid = corners.mean(axis=1)
    reach = float(np.linalg.norm(corners - centroid[:, None, :], axis=2).max())
    near = cKDTree(centroid).query_ball_point(points, cap + reach)
    i = np.repeat(np.arange(len(points)), [len(n) for n in near])
    if not i.size:
        return cap, -1
    j = np.concatenate([np.asarray(n, dtype=np.int64) for n in near])
    if skip is not None:
        own = (triangles[j] == skip[i][:, None]).any(axis=1)
        i, j = i[~own], j[~own]
        if not i.size:
            return cap, -1
    closest = _closest_on_triangles(points[i], corners[j, 0], corners[j, 1], corners[j, 2])
    distance = np.linalg.norm(closest - points[i], axis=1)
    k = int(np.argmin(distance))
    return (float(distance[k]), int(i[k])) if distance[k] < cap else (cap, -1)


class ContactCheck3D:
    """The contact stop in 3D (the module docstring, item 2), on rank 0.

    ``triangles`` are the moving membrane's, consistently oriented, on vertex indices into the arrays each `gap`
    call is given; ``others`` maps every other membrane's name to its (static) points and triangles; ``box`` is the
    box's lower and upper corners."""

    def __init__(
        self,
        x: Floats,
        triangles: Ints,
        others: Mapping[str, tuple[Floats, Ints]],
        box: tuple[Floats, Floats],
        h: float,
        *,
        threshold: float | None = None,
        initial_gap: float | None = None,
    ) -> None:
        self._triangles = triangles
        self._others = others
        self._box = box
        self._h = h
        self._cap = 0.5 * h
        incident = np.repeat(np.arange(len(triangles)), 3)
        order = np.argsort(triangles.ravel(), kind="stable")
        self._incident = incident[order]
        self._starts = np.searchsorted(triangles.ravel()[order], np.arange(len(x) + 1))
        g0, _ = self.gap(x) if initial_gap is None else (initial_gap, "")
        self.initial_gap = g0
        self.threshold = min(0.25 * h, 0.5 * g0) if threshold is None else threshold

    def _self_gap(self, x: Floats) -> float:
        """The smallest gap across either compartment beside the membrane, between two of its parts (capped)."""

        normals = vertex_normals(x, self._triangles)
        edges = np.linalg.norm(x[self._triangles] - np.roll(x[self._triangles], 1, axis=1), axis=2)
        reach = self._cap + float(edges.max())
        pairs = cKDTree(x).query_pairs(reach, output_type="ndarray")
        if not len(pairs):
            return self._cap
        i, j = np.concatenate([pairs[:, 0], pairs[:, 1]]), np.concatenate([pairs[:, 1], pairs[:, 0]])
        offset = x[j] - x[i]
        direction = offset / np.linalg.norm(offset, axis=1, keepdims=True)
        along_i = np.einsum("ij,ij->i", direction, normals[i])
        along_j = np.einsum("ij,ij->i", direction, normals[j])
        # across the outside (normals facing each other) or across the inside (facing away): a partner along the
        # normal whose own normal points back along the line; a crease's flanks face each other sideways
        across = ((along_i > _ACROSS) & (along_j < -_ACROSS)) | ((along_i < -_ACROSS) & (along_j > _ACROSS))
        i, j = i[across], j[across]
        if not i.size:
            return self._cap
        # exactly to the partner's incident triangles, none of which may touch the vertex itself
        counts = self._starts[j + 1] - self._starts[j]
        rows = np.repeat(np.arange(len(i)), counts)
        block = np.cumsum(counts) - counts  # each pair's first row
        tris = self._incident[np.repeat(self._starts[j] - block, counts) + np.arange(int(counts.sum()))]
        own = (self._triangles[tris] == i[rows][:, None]).any(axis=1)
        rows, tris = rows[~own], tris[~own]
        if not rows.size:
            return self._cap
        corners = x[self._triangles[tris]]
        closest = _closest_on_triangles(x[i[rows]], corners[:, 0], corners[:, 1], corners[:, 2])
        return min(self._cap, float(np.linalg.norm(closest - x[i[rows]], axis=1).min()))

    def gap(self, x: Floats) -> tuple[float, str]:
        """The moving membrane's smallest gap (at most `h/2`) with ``x`` its vertices now, and what it is to."""

        cap = self._cap
        gaps = [(self._self_gap(x), "itself")]
        lo, hi = self._box
        used = np.unique(self._triangles)
        gaps.append((min(cap, float(np.min(np.minimum(x[used] - lo, hi - x[used])))), "the box"))
        for name, (ox, otri) in self._others.items():
            one, _ = _vertex_to_triangles(x[used], ox, otri, cap)
            other_used = np.unique(otri)
            two, _ = _vertex_to_triangles(ox[other_used], x, self._triangles, cap)
            gaps.append((min(one, two), f"membrane {name!r}"))
        return min(gaps, key=lambda item: item[0])

    def check(self, x: Floats, where: str, membrane: str) -> None:
        """Raise `moving_partition.FrontContact` if the gap has fallen under the threshold."""

        from vcell_fenics.backend.moving_partition import FrontContact

        gap, what = self.gap(x)
        if gap < self.threshold:
            raise FrontContact(
                f"{where}: the moving membrane {membrane!r} has come within {gap:.3g} of {what} (the contact "
                f"threshold is {self.threshold:.3g} = min(h/4, half its narrowest gap as built, "
                f"{self.initial_gap:.3g}), "
                f"at h = {self._h:g}). A remesh cannot carry a run past contact (vcell-fenics ADR 016 decision 5, "
                "ADR 028 decision 4); the prescribed motion brings the membrane into contact here."
            )


def oriented(x: Floats, triangles: Ints, normals: Floats) -> Ints:
    """``triangles`` each flipped, if need be, so that its normal agrees with the mean of ``normals`` (one per vertex,
    the inside compartment's outward normal) at its corners."""

    face = np.cross(x[triangles[:, 1]] - x[triangles[:, 0]], x[triangles[:, 2]] - x[triangles[:, 0]])
    flip = np.einsum("ij,ij->i", face, normals[triangles].sum(axis=1)) < 0.0
    out = triangles.copy()
    out[flip] = out[flip][:, ::-1]
    return out


def tetrahedra_min_dihedral(x: Floats, cells: Ints) -> float:
    """The smallest dihedral angle (degrees) of the tetrahedra ``(x, cells)``; 180 for none."""

    if not len(cells):
        return 180.0
    corners = x[cells]
    normals = []
    for face in ((1, 2, 3), (0, 2, 3), (0, 1, 3), (0, 1, 2)):
        a, b, c = (corners[:, k] for k in face)
        n = np.cross(b - a, c - a)
        normals.append(n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-300))
    cosines = [np.abs(np.einsum("ij,ij->i", normals[i], normals[j])) for i in range(4) for j in range(i + 1, 4)]
    return float(np.degrees(np.arccos(np.clip(np.max(cosines), -1.0, 1.0))))


__all__ = [
    "AREA_STOP",
    "DIHEDRAL_TRIGGER",
    "FRESH_DIHEDRAL_FRACTION",
    "LOCAL_STOP",
    "LONGEST_GROWTH",
    "QUALITY_DROP",
    "QUALITY_FLOOR",
    "SHORTEST_SHRINK",
    "ContactCheck3D",
    "FrontBaseline",
    "MembraneDegraded",
    "MembraneMeasures",
    "check_membrane",
    "membrane_measures",
    "membrane_reasons",
    "oriented",
    "quality_floor",
    "rebased",
    "tetrahedra_min_dihedral",
    "triangle_quality",
    "vertex_normals",
]
