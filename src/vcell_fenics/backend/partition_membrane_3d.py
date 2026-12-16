"""The moving membrane renewed inside a 3D partition remesh (vcell-fenics ADR 028 increment 2b: decisions 1 (c), 2 (b),
3 (b), A1 and A6 as amended, with Jim's decisions of 2026-12-15). Pure numpy, on rank 0: `partition_remesh_3d` calls it
on the gathered skeleton before the refill and broadcasts the outcome.

1. **The membrane** is the skeleton's triangles between the moving membrane's two compartments, oriented out of its
   inside compartment (a closed surface: `membrane_shape`, decision 7), remeshed by `core.surface_remesh.
   remesh_surface` at the run's ``h`` (A6 (c2), curvature-sized, the enclosed volume restored).
2. **Its transfer** is built at once (`core.surface_transfer.SurfaceTransfer`, ``gap = h``), so the stops come before
   Netgen runs:
   - the **global area stop**, ``|A_new/A_old − 1| > AREA_STOP`` (1e-2, A6), and the **local stop**,
     ``max |c_const − 1| > LOCAL_STOP`` (τ = 0.1, Jim 2026-12-15: how far the conservative transfer distorts a uniform
     species), both `MembraneRemeshTooCoarse`, naming the measured value, where it is, t, and a suggested ``h``;
   - A3's quality floor on the remeshed membrane (`MembraneRemeshTooPoor`; Jim's decision 3: a poor triangle a refused
     operation leaves is accepted by the remesher, and caught here);
   - the contact stop's threshold (decision 4) between the remeshed membrane and itself, the box and every other
     membrane (`MembraneRemeshContact`; A7: a remesh must not bring the membrane within δ of a nested membrane or
     the box); for a renewal before the run, the threshold and the gap as built are the realized membrane's, and the
     run's contact baseline keeps that gap (`MultiCompartmentGeometry.realized_contact_gap`), so a renewal that
     narrows a gap cannot lower its own threshold.
3. **The new skeleton**: every other face kept, the moving membrane's triangles replaced (`replace_membrane`).
4. **The pending half-move** (A1 (a′)): the prepared membrane displacement ``D₂,Γ`` interpolated at each new vertex's
   provenance, its closest point on the old triangles **before** the volume offset (`remap_pending`).

The suggested ``h`` scales the run's ``h`` by the measured value's ratio to its bound at the groove study's rates (ADR
028 increment 2a: ``max |c_const − 1|`` fell at about 1.4 per halving at t = 4 from h = 0.125 to 0.0625, ``A − 1``
at about 1.5–1.9; the slower is used, so the suggestion errs fine).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from vcell_fenics.backend.label_surfaces import LabelBoundary
from vcell_fenics.backend.partition_front_3d import (
    AREA_STOP,
    LOCAL_STOP,
    ContactCheck3D,
    FrontBaseline,
    MembraneMeasures,
    membrane_measures,
    membrane_reasons,
    quality_floor,
)
from vcell_fenics.backend.partition_remesh import PartitionRemeshError

Floats = NDArray[np.float64]
Ints = NDArray[np.int64]

# the groove study's slowest measured rates (ADR 028 increment 2a's table, t = 4, h = 0.125 → 0.0625)
_LOCAL_RATE = 1.4
_AREA_RATE = 1.5
# a remeshed membrane node lies on the membrane where a pending move was prepared, to this (relative to its extent)
_ON_MEMBRANE = 1.0e-9


class MembraneRemeshTooCoarse(PartitionRemeshError):
    """A membrane remesh changed the membrane's area, globally or locally, past Jim's bounds (ADR 028 A6, increment 2b):
    the conservative transfer would distort the membrane's species by more than τ. A finer ``h`` resolves it."""


class MembraneRemeshTooPoor(PartitionRemeshError):
    """The remeshed membrane's smallest triangle quality is under A3's floor (ADR 028 A3; Jim's decision 3 of
    2026-12-15)."""


class MembraneRemeshContact(PartitionRemeshError):
    """The remeshed membrane comes within the contact threshold of itself, the box or another membrane (ADR 028
    decision 4, A7)."""


class MembraneRemeshFailed(PartitionRemeshError):
    """The surface remesher or the surface transfer failed (`core.surface_remesh`, `core.surface_transfer`)."""


@dataclass
class MembraneRemeshReport:
    """What one membrane remesh measured (rank 0's, broadcast; for the log and the tests)."""

    membrane: str
    why: str
    vertices_old: int = 0
    vertices_new: int = 0
    area_ratio: float = 1.0
    constant_deviation: float = 0.0
    constant_at: tuple[float, float, float] = (0.0, 0.0, 0.0)
    local_concentration: float = 0.0
    uncovered: int = 0
    quality_old: float = 0.0
    quality_new: float = 0.0
    offset: float = 0.0  # the volume restore's largest normal offset, in units of h
    measures: MembraneMeasures | None = None
    realized_gap: float | None = None  # a renewal before the run: the realized membrane's narrowest gap (A7)
    seconds: dict[str, float] = field(default_factory=dict)

    def line(self) -> str:
        x, y, z = self.constant_at
        timing = ", ".join(f"{name} {value:.2f} s" for name, value in self.seconds.items())
        return (
            f"the moving membrane {self.membrane!r} remeshed ({self.why}): {self.vertices_old} → {self.vertices_new} "
            f"vertices, quality {self.quality_old:.3g} → {self.quality_new:.3g}, A_new/A_old − 1 = "
            f"{self.area_ratio - 1.0:+.2e}, max|c_const − 1| = {self.constant_deviation:.3g} at ({x:.3g}, {y:.3g}, "
            f"{z:.3g}), max|w/m − 1| = {self.local_concentration:.3g}, {self.uncovered} uncovered, volume offset "
            f"{self.offset:+.2e} h; {timing}"
        )


@dataclass
class MembraneRemesh:
    """A membrane remesh on rank 0: the old and new surfaces, each new vertex's provenance on the old triangles (before
    the volume offset), the transfer between them, and the report."""

    report: MembraneRemeshReport
    old_points: Floats
    old_triangles: Ints
    new_points: Floats
    new_triangles: Ints
    old_triangle: Ints
    barycentric: Floats
    transfer: Any  # core.surface_transfer.SurfaceTransfer


def membrane_of(boundary: LabelBoundary, inside: int, outside: int) -> tuple[Floats, Ints, NDArray[np.bool_]]:
    """The skeleton's triangles between ``inside`` and ``outside`` as a surface of its own: its points, its triangles
    oriented out of ``inside`` (on those points), and the mask of the skeleton's triangles it took."""

    pairs = boundary.pairs
    mask = ((pairs[:, 0] == inside) & (pairs[:, 1] == outside)) | ((pairs[:, 0] == outside) & (pairs[:, 1] == inside))
    triangles = boundary.elements[mask].copy()
    flip = pairs[mask, 0] == outside  # a skeleton triangle's normal points out of pairs[:, 0]
    triangles[flip] = triangles[flip][:, ::-1]
    used, local = np.unique(triangles, return_inverse=True)
    return np.ascontiguousarray(boundary.points[used]), local.reshape(-1, 3).astype(np.int64), mask


def replace_membrane(
    boundary: LabelBoundary, mask: NDArray[np.bool_], points: Floats, triangles: Ints, inside: int, outside: int
) -> LabelBoundary:
    """``boundary`` with its triangles ``mask`` replaced by the surface ``(points, triangles)`` (oriented out of
    ``inside``), the points compacted to those used. The other triangles keep their points bit for bit."""

    kept = boundary.elements[~mask]
    used = np.unique(kept)
    renumber = -np.ones(len(boundary.points), dtype=np.int64)
    renumber[used] = np.arange(used.size)
    pairs = np.vstack([boundary.pairs[~mask], np.tile([inside, outside], (len(triangles), 1))]).astype(np.int64)
    return LabelBoundary(
        dim=3,
        points=np.ascontiguousarray(np.vstack([boundary.points[used], points])),
        elements=np.vstack([renumber[kept], triangles + used.size]).astype(np.int64),
        pairs=pairs,
    )


def suggested_h(h: float, measured: float, bound: float, rate: float) -> float:
    """The ``h`` at which ``measured`` (at ``h``) would fall to half its bound at ``rate`` (per halving, as a power of
    h), rounded down to two significant figures."""

    target = h * (0.5 * bound / measured) ** (1.0 / rate)
    digits = -int(np.floor(np.log10(target))) + 1
    return float(np.floor(target * 10**digits) / 10**digits)


def remesh_membrane(
    boundary: LabelBoundary,
    whole: LabelBoundary,
    *,
    membrane: str,
    inside: int,
    outside: int,
    h: float,
    baseline: FrontBaseline | None,
    why: str,
    t: float | None,
    stops: bool = True,
) -> tuple[MembraneRemesh, LabelBoundary, LabelBoundary]:
    """The moving membrane between regions ``inside`` and ``outside`` of the refilled skeleton ``boundary`` (and of the
    whole skeleton ``whole``) remeshed, its transfer built and the stops applied (the module docstring, items 1–3).
    Returns the remesh and the two skeletons with the membrane replaced. ``stops=False`` (a membrane remeshed before
    any species is set, at t = 0) leaves out the area, local and quality stops, whose subject is the transfer, and the
    contact stop, whose threshold is not yet measured."""

    from vcell_fenics.core.surface_remesh import SurfaceRemeshError, remesh_surface
    from vcell_fenics.core.surface_transfer import SurfaceTransfer, SurfaceTransferError

    at = f" at t = {t:g}" if t is not None else ""
    report = MembraneRemeshReport(membrane=membrane, why=why)
    xo, to, mask = membrane_of(boundary, inside, outside)
    report.vertices_old = len(xo)
    clock = time.perf_counter()
    try:
        r = remesh_surface(xo, to, h)
    except SurfaceRemeshError as error:
        raise MembraneRemeshFailed(
            f"remeshing the moving membrane {membrane!r}{at} failed: {error} (vcell-fenics ADR 028 A6)"
        ) from error
    report.seconds["surface remesh"] = time.perf_counter() - clock
    clock = time.perf_counter()
    try:
        transfer = SurfaceTransfer(xo, to, r.points, r.triangles, gap=h)
        deviation = np.abs(transfer.constant_image - 1.0)
    except SurfaceTransferError as error:
        raise MembraneRemeshFailed(
            f"the moving membrane {membrane!r}'s transfer{at} could not be built: {error} (vcell-fenics ADR 028 A6)"
        ) from error
    report.seconds["surface transfer"] = time.perf_counter() - clock
    worst = int(np.argmax(deviation))
    report.vertices_new = len(r.points)
    report.area_ratio = transfer.area_ratio
    report.constant_deviation = float(deviation[worst])
    report.constant_at = (float(r.points[worst, 0]), float(r.points[worst, 1]), float(r.points[worst, 2]))
    report.local_concentration = transfer.local_concentration
    report.uncovered = len(transfer.uncovered)
    report.quality_old, report.quality_new = r.quality_old, r.quality_new
    report.offset = r.offset / h
    report.measures = membrane_measures(r.points, r.triangles)
    if stops:
        area = abs(report.area_ratio - 1.0)
        if area > AREA_STOP:
            raise MembraneRemeshTooCoarse(
                f"MembraneRemeshTooCoarse{at}: remeshing the moving membrane {membrane!r} at h = {h:g} changed its "
                f"area by {report.area_ratio - 1.0:+.3%} (and a uniform species locally by up to "
                f"{report.constant_deviation:.3g}), past the bound of {AREA_STOP:.0%} (vcell-fenics ADR 028 "
                f"A6), so the conservative transfer would change its species' mean density by as much. A finer mesh "
                f"resolves the membrane's folds: try h ≤ {suggested_h(h, area, AREA_STOP, _AREA_RATE):g}."
            )
        if report.constant_deviation > LOCAL_STOP:
            x, y, z = report.constant_at
            raise MembraneRemeshTooCoarse(
                f"MembraneRemeshTooCoarse{at}: remeshing the moving membrane {membrane!r} at h = {h:g} would distort a "
                f"uniform membrane species by up to {report.constant_deviation:.3g} (max |c_const − 1|, at "
                f"({x:.3g}, {y:.3g}, {z:.3g})), past the bound τ = {LOCAL_STOP:g} (vcell-fenics ADR 028 A6; Jim, "
                f"2026-12-15): the remesh changes the membrane's area locally there (a crease or a narrow groove under "
                f"h wide), and the conservative transfer turns that into a change of density. A finer mesh resolves "
                f"it: try h ≤ {suggested_h(h, report.constant_deviation, LOCAL_STOP, _LOCAL_RATE):g}."
            )
        if baseline is not None and report.quality_new < quality_floor(baseline):
            raise MembraneRemeshTooPoor(
                f"MembraneRemeshTooPoor{at}: the remeshed moving membrane {membrane!r}'s smallest triangle quality is "
                f"{report.quality_new:.3g}, under {quality_floor(baseline):.3g} (vcell-fenics ADR 028 A3: half its "
                f"smallest as realized, or 0.1): the remesher could not renew the triangles where the membrane is "
                f"folded most sharply. A finer h may resolve the fold."
            )
    if baseline is not None:
        if stops:
            _check_contact(
                whole,
                inside,
                outside,
                r.points,
                r.triangles,
                h,
                baseline.contact_threshold,
                baseline.contact_gap,
                membrane,
                at,
            )
    else:  # a renewal before the run (A7): the realized membrane's own gap and threshold, never the renewed one's
        realized = ContactCheck3D(xo, to, _others(whole, inside, outside), _box(whole), h)
        report.realized_gap = realized.initial_gap
        _check_contact(
            whole, inside, outside, r.points, r.triangles, h, realized.threshold, realized.initial_gap, membrane, at
        )
    new_boundary = replace_membrane(boundary, mask, r.points, r.triangles, inside, outside)
    _, _, whole_mask = membrane_of(whole, inside, outside)
    new_whole = replace_membrane(whole, whole_mask, r.points, r.triangles, inside, outside)
    remesh = MembraneRemesh(report, xo, to, r.points, r.triangles, r.old_triangle, r.barycentric, transfer)
    return remesh, new_boundary, new_whole


def _others(whole: LabelBoundary, inside: int, outside: int) -> dict[str, tuple[Floats, Ints]]:
    """Every membrane but the moving one, each a region pair of the whole skeleton (box faces excluded)."""

    pairs = whole.pairs
    others: dict[str, tuple[Floats, Ints]] = {}
    inner = (pairs >= 0).all(axis=1)
    moving = ((pairs[:, 0] == inside) & (pairs[:, 1] == outside)) | ((pairs[:, 0] == outside) & (pairs[:, 1] == inside))
    for pair in np.unique(np.sort(pairs[inner & ~moving], axis=1), axis=0):
        chosen = inner & (np.sort(pairs, axis=1) == pair).all(axis=1)
        others[f"between regions {pair.tolist()}"] = (whole.points, whole.elements[chosen])
    return others


def _box(whole: LabelBoundary) -> tuple[Floats, Floats]:
    return whole.points.min(axis=0), whole.points.max(axis=0)


def _check_contact(
    whole: LabelBoundary,
    inside: int,
    outside: int,
    points: Floats,
    triangles: Ints,
    h: float,
    threshold: float,
    initial_gap: float,
    membrane: str,
    at: str,
) -> None:
    """The contact stop's threshold (decision 4) on the remeshed membrane: its gap to itself, the box and every other
    membrane."""

    check = ContactCheck3D(
        points,
        triangles,
        _others(whole, inside, outside),
        _box(whole),
        h,
        threshold=threshold,
        initial_gap=initial_gap,
    )
    gap, what = check.gap(points)
    if gap < check.threshold:
        raise MembraneRemeshContact(
            f"MembraneRemeshContact{at}: the remeshed moving membrane {membrane!r} comes within {gap:.3g} of {what}, "
            f"under the contact threshold {check.threshold:.3g} (vcell-fenics ADR 028 decision 4, A7)"
        )


def membrane_needs_remesh(boundary: LabelBoundary, inside: int, outside: int, baseline: FrontBaseline) -> list[str]:
    """The limits the gathered moving membrane has passed (A3; `partition_front_3d.membrane_reasons`)."""

    xo, to, _ = membrane_of(boundary, inside, outside)
    return membrane_reasons(membrane_measures(xo, to), baseline)


def remap_pending(move: Any, remesh: MembraneRemesh) -> Any:
    """A pending half-move (`moving_partition.PendingMove`) carried onto the remeshed membrane (A1 (a′) and A7): each
    new vertex takes the prepared displacement interpolated at its provenance, its closest point on the old triangles
    before the volume offset (P1 barycentric there); its points the new membrane's vertices, its cells the new
    triangles. Rank 0."""

    from vcell_fenics.backend.moving_partition import PendingMove, PendingMoveLost

    scale = float(np.ptp(move.points, axis=0).max()) if len(move.points) else 1.0
    distance, row = cKDTree(move.points).query(remesh.old_points)
    if len(distance) and float(np.max(distance)) > _ON_MEMBRANE * max(scale, 1e-300):
        raise PendingMoveLost(
            f"a node of the moving membrane before its remesh lies {float(np.max(distance)):.3g} from every node where "
            "the pending move was prepared (vcell-fenics ADR 028 A1)"
        )
    displacement = np.asarray(move.displacement, dtype=np.float64)[np.asarray(row, dtype=np.int64)]
    corners = remesh.old_triangles[remesh.old_triangle]
    moved = np.einsum("nk,nkd->nd", remesh.barycentric, displacement[corners])
    return PendingMove(move.t_end, move.length, remesh.new_points.copy(), moved, remesh.new_triangles.copy())


__all__ = [
    "MembraneRemesh",
    "MembraneRemeshContact",
    "MembraneRemeshFailed",
    "MembraneRemeshReport",
    "MembraneRemeshTooCoarse",
    "MembraneRemeshTooPoor",
    "membrane_needs_remesh",
    "membrane_of",
    "remap_pending",
    "remesh_membrane",
    "replace_membrane",
    "suggested_h",
]
