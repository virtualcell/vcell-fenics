"""Remeshing a moving 3D partition from its own skeleton (vcell-fenics ADR 028 increment 1: decisions 1 (a), 1.1 (b),
2 (a), 3 (a) and 6 (b), as amended by Amendment 1 A2, A3 and A4): the tetrahedra renewed, every compartment and
membrane kept exactly, every species transferred with its total kept.

1. **The gather** (decision 6 (b)). Every rank sends its owned part of the parent (nodes by input index, cells, each
   cell's region) to rank 0, in a canonical order whatever the partition (as `remesh_3d.gather_mesh`), so a serial
   and a parallel run hand Netgen the same skeleton. A gathered parent over the realization's serial limit
   (`realize._MAX_IMAGE_TETS`) is refused by name (`PartitionTooLarge`).
2. **The skeleton** (decision 1 (a)), on rank 0: every parent face between two regions and every box face, as a 3D
   `LabelBoundary` on the parent's own vertices (junction curves and box edges shared), its sides the regions of the
   tetrahedra beside it (a box face's outside −1), oriented so that its normal points from ``pairs[:, 0]`` into
   ``pairs[:, 1]`` (the apex test).
3. **The pre-checks** (decision 1.1, A4), in this order, each a named stop before Netgen sees the skeleton:
   - *orientation* (`SkeletonInconsistent`): each region's oriented boundary encloses exactly its cells' volume (the
     divergence theorem). It fires on every skeleton with an inverted cell, including a twist the fold check misses
     and Netgen fills anyway (spike S3);
   - *collapsed triangles* (`SkeletonCollapsed`): area under ``1e-8 h²``, as `realize._check_not_degenerate`;
   - *folds* (`SkeletonFolded`): neighbouring triangles whose normals turn back past `remesh_3d._MAX_FOLD_COS`, each
     surface (a region pair) taken with **one orientation**, its ``(a, b)`` and ``(b, a)`` triangles together (taken as
     two groups, the kink read −0.25 instead of −1.000, A4).
4. **The refill** (decision 1.1 (b)), in a freshly spawned interpreter (`netgen_child`): ``sys.executable -I``, the
   MPI and PMI variables removed, the arrays passed through ``.npz`` files in a `tempfile` directory (under
   ``$TMPDIR``, removed after). A signal or a failure becomes `NetgenChildFailed` with Netgen's last lines; the
   solver's process survives. The child fills as the realization did (A2): the CSG route's graded fill capped at
   ``maxh = 2h``, the label route's ``maxh = h``.
5. **The checks on the fill**, on rank 0: every region filled; every skeleton triangle kept, no surface point added
   (`SkeletonChanged`: the exactness of decisions 2 (a) and 3 (a) rests on it, and that Netgen never adds one is
   empirical); the fresh mesh's smallest dihedral angle not under a quarter of the realized mesh's (`RefillTooPoor`,
   A3 (b)). Rank 0's outcome is broadcast (through `realize._mesh_on_rank0`) before the collective that distributes
   the new parent, so no rank waits in it; then `realize._tag_facets` and `multi_compartment.partition_geometry`
   rebuild the tags, submeshes and maps.
6. **The transfer.** A compartment's species: `core.supermesh_transfer_3d.Transfer3D`'s projection, gathered to rank 0
   and scattered back, *without* its sliver correction (old and new compartments are the same polyhedron, decision 2
   (a)): the consistent L2 projection, or the lumped variant for a non-negative field it would make negative (ADR 016
   decision 3), its total checked to `1e-12` of ``∫|u|`` (`RemeshLostMass`). A membrane's species: identity by
   coordinate (decision 3 (a)), gathered to rank 0; every new node must coincide with an old one (`SkeletonChanged`),
   and the total is checked. No dilution at a remesh: it is a fixed-time geometry swap.

**Increment 2b: the moving membrane renewed** (`membrane_policy`; `partition_membrane_3d`). When the moving membrane
has passed A3's limits (or the refill's smallest dihedral angle would stop the run, A3 (b)), its triangles are
replaced in the skeleton, before the pre-checks, by the membrane remesher's (`core.surface_remesh`, the enclosed volume
kept), with the remesh's own stops by name (the global area and local τ stops, A3's quality floor, the contact
threshold). The two compartments beside it then differ from the old ones by slivers, so their species take
`Transfer3D`'s sliver correction (decision 2 (b), each compartment alone: the total kept, no mass across the membrane);
its species take `core.surface_transfer.SurfaceTransfer`'s conservative projection (decision 3 (b) as A6 settled it);
a pending half-move is carried to the new vertices' provenance (A1); every other compartment and membrane is as
above. A 3D image partition's membrane is renewed so before the run (`runner._renew_an_image_membrane`).

The runner drives it in segments (`runner._run_moving_partition`); `remesh_moving_partition` is the dimension-free
entry point the runner and the tests call.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import ufl
from dolfinx import fem, la
from mpi4py import MPI
from numpy.typing import NDArray
from scipy.sparse import coo_matrix, csr_matrix
from scipy.spatial import cKDTree

from vcell_fenics.backend.label_surfaces import LabelBoundary, element_measures
from vcell_fenics.backend.multi_compartment import MultiCompartmentGeometry, partition_geometry
from vcell_fenics.backend.partition_front_3d import FRESH_DIHEDRAL_FRACTION
from vcell_fenics.backend.partition_remesh import (
    _ON_OLD,
    PartitionRemeshError,
    _check_total,
    _scale,
)
from vcell_fenics.backend.realize import _FACE_NAMES_3D, _MAX_IMAGE_TETS, _domains, _mesh_on_rank0, _tag_facets
from vcell_fenics.backend.remesh_3d import _MAX_FOLD_COS, _sharpest_fold
from vcell_fenics.formalism.geometry_schema import GeometryDescription

Floats = NDArray[np.float64]
Ints = NDArray[np.int64]

_CHILD = Path(__file__).with_name("netgen_child.py")
# the environment variables a spawned child must not inherit: it is not an MPI process (decision 1.1 (b))
_MPI_PREFIXES = ("PMI_", "PMIX_", "HYDRA_", "MPIR_", "MPICH_", "MPIEXEC_", "OMPI_", "I_MPI_", "PALS_", "SLURM_PMI")
# a triangle is collapsed below this area, in units of h² (as `realize._check_not_degenerate`)
_COLLAPSED = 1.0e-8
# the CSG route's graded fill is capped at this multiple of h (A2 (a))
_CSG_MAXH = 2.0
# Netgen's last lines kept in a failure's message
_TAIL = 6


class SkeletonInconsistent(PartitionRemeshError):
    """A region's oriented boundary does not enclose its cells' volume: an inverted cell or a folded surface (A4)."""


class SkeletonCollapsed(PartitionRemeshError):
    """The moved skeleton has a collapsed triangle, on which Netgen aborts (A4)."""


class SkeletonFolded(PartitionRemeshError):
    """A surface of the moved skeleton folds back on itself, on which Netgen aborts (A4)."""


class NetgenChildFailed(PartitionRemeshError):
    """The spawned Netgen process ended without a mesh: an abort (a signal), a failure it reported, a timeout, or a
    region it left empty (decision 1.1 (b))."""


class SkeletonChanged(PartitionRemeshError):
    """The refill did not keep the skeleton's triangles (a surface point added or a triangle changed): the regions
    would no longer be the old ones, so the exact transfers of decisions 2 (a) and 3 (a) do not hold."""


class RefillTooPoor(PartitionRemeshError):
    """The refilled mesh's smallest dihedral angle is under a quarter of the realized mesh's (A3 (b)): the kept
    skeleton, the moving membrane above all, has degraded."""


class PartitionTooLarge(PartitionRemeshError):
    """The gathered partition is larger than rank 0 may remesh alone (decision 6 (b))."""


@dataclass
class RemeshReport:
    """What one 3D remesh measured and took (rank 0's values; for the log)."""

    gathered_tets: int = 0
    skeleton_triangles: int = 0
    membrane_triangles: int = 0
    fold_cos: float = 1.0
    smallest_area: float = 0.0
    maxh: float = 0.0
    refill_tets: int = 0
    kept_tets: int = 0  # the tetrahedra of the regions no moving surface bounds, kept exactly
    fresh_min_dihedral: float = 180.0
    fresh_min_dihedral_at: tuple[float, float, float] = (0.0, 0.0, 0.0)
    seconds: dict[str, float] = field(default_factory=dict)
    membrane: Any = None  # the membrane remesh's `partition_membrane_3d.MembraneRemeshReport`, if one was made
    surface: Any = field(default=None, repr=False)  # rank 0 only: its `MembraneRemesh`, for the transfers

    def line(self) -> str:
        """One line for the run log."""
        x, y, z = self.fresh_min_dihedral_at
        timing = ", ".join(f"{name} {value:.2f} s" for name, value in self.seconds.items())
        return (
            f"{self.gathered_tets} → {self.refill_tets} tetrahedra refilled (maxh {self.maxh:g})"
            + (f", {self.kept_tets} kept" if self.kept_tets else "")
            + "; skeleton "
            f"{self.skeleton_triangles} triangles ({self.membrane_triangles} between regions), sharpest fold cos "
            f"{self.fold_cos:.3f}; fresh smallest dihedral {self.fresh_min_dihedral:.3g}° at "
            f"({x:.3g}, {y:.3g}, {z:.3g}); {timing}"
        )


# -- 1. the gather -----------------------------------------------------------------------------------------


def gather_partition(geometry: MultiCompartmentGeometry) -> tuple[Floats, Ints, Ints]:
    """The whole parent on rank 0 in a canonical order (nodes by input index, cells in the lexicographic order of
    their sorted nodes) and each cell's region (subvolume index, from 0); empty arrays on the other ranks.
    Collective."""

    parent = geometry.parent_mesh
    geometry_map = parent.geometry.index_map()
    owned = geometry_map.size_local
    n_local = owned + geometry_map.num_ghosts
    inputs = np.asarray(parent.geometry.input_global_indices, dtype=np.int64)[:n_local]
    x = np.asarray(parent.geometry.x, dtype=np.float64)
    n_cells = parent.topology.index_map(3).size_local
    cells = inputs[np.asarray(parent.geometry.dofmap)[:n_cells]]
    cell_map = parent.topology.index_map(3)
    region = np.zeros(cell_map.size_local + cell_map.num_ghosts, dtype=np.int64)
    region[geometry.cell_tags.indices] = geometry.cell_tags.values
    pieces = parent.comm.gather((inputs[:owned], x[:owned], cells, region[:n_cells] - 1), root=0)
    if parent.comm.rank != 0:
        return np.empty((0, 3)), np.empty((0, 4), dtype=np.int64), np.empty(0, dtype=np.int64)
    assert pieces is not None
    ids = np.concatenate([p[0] for p in pieces])
    unique, first = np.unique(ids, return_index=True)
    points = np.ascontiguousarray(np.concatenate([p[1] for p in pieces])[first])
    all_cells = np.searchsorted(unique, np.concatenate([p[2] for p in pieces]))
    regions = np.concatenate([p[3] for p in pieces])
    order = np.lexsort(np.sort(all_cells, axis=1).T[::-1])
    return points, all_cells[order].astype(np.int64), regions[order].astype(np.int64)


def refilled_regions(description: GeometryDescription, moving: Collection[str]) -> set[int]:
    """The regions (subvolume indices) a remesh refills (Jim, 2026-12-13, option (b)): those bounded by at least one
    moving surface, the two sides of each membrane in ``moving``; every other region is kept exactly. No moving
    surface named: every region."""

    if not moving:
        return set(range(len(description.subvolumes)))
    index = {sv.name: k for k, sv in enumerate(description.subvolumes)}
    out: set[int] = set()
    for surface in description.surfaces:
        if surface.name in moving:
            out |= {index[surface.inside], index[surface.outside]}
    return out


# -- 2. the skeleton -----------------------------------------------------------------------------------------

_FACES = np.array([[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]], dtype=np.int64)  # face k is opposite corner k


def _skeleton(x: Floats, cells: Ints, region: Ints) -> tuple[LabelBoundary, Ints]:
    """`skeleton`, and the indices into ``x`` of its points."""

    faces = cells[:, _FACES].reshape(-1, 3)
    apex = cells[:, [0, 1, 2, 3]].reshape(-1)
    owner_region = np.repeat(region, 4)
    _, inverse, counts = np.unique(np.sort(faces, axis=1), axis=0, return_inverse=True, return_counts=True)
    inverse = inverse.ravel()
    order = np.argsort(inverse, kind="stable")
    starts = np.concatenate([[0], np.cumsum(counts)])
    first = order[starts[:-1]]
    second = np.where(counts == 2, order[np.minimum(starts[:-1] + 1, len(order) - 1)], -1)
    region_first = owner_region[first]
    region_second = np.where(counts == 2, owner_region[np.maximum(second, 0)], -1)
    keep = (counts == 1) | (region_first != region_second)
    first, region_first, region_second = first[keep], region_first[keep], region_second[keep]
    triangles = faces[first].copy()
    a, b, c = x[triangles[:, 0]], x[triangles[:, 1]], x[triangles[:, 2]]
    into_first = np.einsum("ij,ij->i", np.cross(b - a, c - a), x[apex[first]] - a) > 0.0
    triangles[into_first] = triangles[into_first][:, ::-1]  # the normal out of `pairs[:, 0]`'s tetrahedron
    used = np.unique(triangles)
    renumber = -np.ones(len(x), dtype=np.int64)
    renumber[used] = np.arange(used.size)
    boundary = LabelBoundary(
        dim=3,
        points=np.ascontiguousarray(x[used]),
        elements=renumber[triangles],
        pairs=np.stack([region_first, region_second], axis=1).astype(np.int64),
    )
    return boundary, used


def skeleton(x: Floats, cells: Ints, region: Ints) -> LabelBoundary:
    """The skeleton of the tetrahedral partition ``(x, cells)`` with ``region[k]`` each cell's region: every face
    between two regions and every box face, on ``x``'s vertices (renumbered to those used), its normal from
    ``pairs[:, 0]`` into ``pairs[:, 1]`` (a box face's outside −1)."""

    return _skeleton(x, cells, region)[0]


# -- 3. the pre-checks ---------------------------------------------------------------------------------------


def check_orientation(boundary: LabelBoundary, region: Ints, cell_volume: Floats) -> None:
    """Each region's oriented boundary encloses exactly its cells' volume (the divergence theorem), or
    `SkeletonInconsistent`. The triple products are taken about the skeleton's lowest corner, not the origin: a
    closed boundary's enclosed volume does not depend on the point, and a box far from the origin would otherwise
    lose the volume to cancellation."""

    p, e = boundary.points - boundary.points.min(axis=0), boundary.elements
    term = np.einsum("ij,ij->i", p[e[:, 0]], np.cross(p[e[:, 1]], p[e[:, 2]])) / 6.0
    total = float(cell_volume.sum())
    for r in np.unique(region):
        enclosed = float(term[boundary.pairs[:, 0] == r].sum() - term[boundary.pairs[:, 1] == r].sum())
        volume = float(cell_volume[region == r].sum())
        if abs(enclosed - volume) > 1.0e-9 * max(volume, 1e-300) + 1.0e-12 * total:
            raise SkeletonInconsistent(
                f"the moved partition's skeleton is inconsistent: region {int(r)} encloses {enclosed:.12g} by its "
                f"boundary but its cells cover {volume:.12g} (an inverted cell or a folded surface), so it is not "
                "handed to Netgen (vcell-fenics ADR 028 A4)"
            )


def check_collapsed(boundary: LabelBoundary, h: float) -> float:
    """The skeleton's smallest triangle area; `SkeletonCollapsed` if any is under ``1e-8 h²``."""

    area = element_measures(boundary.points, boundary.elements)
    collapsed = int(np.count_nonzero(area < _COLLAPSED * h**2))
    if collapsed:
        raise SkeletonCollapsed(
            f"the moved partition's skeleton has {collapsed} collapsed triangle(s) (area under {_COLLAPSED:g} h²), on "
            "which Netgen aborts (vcell-fenics ADR 028 A4)"
        )
    return float(area.min()) if area.size else 0.0


def check_folds(boundary: LabelBoundary) -> float:
    """The sharpest fold of any surface (the smallest cosine between neighbouring normals), each region pair taken with
    one orientation; `SkeletonFolded` past `remesh_3d._MAX_FOLD_COS`."""

    swap = boundary.pairs[:, 0] > boundary.pairs[:, 1]
    pairs = np.where(swap[:, None], boundary.pairs[:, ::-1], boundary.pairs)
    elements = np.where(swap[:, None], boundary.elements[:, ::-1], boundary.elements)
    sharpest = 1.0
    for pair in np.unique(pairs, axis=0):
        chosen = (pairs == pair).all(axis=1)
        fold = _sharpest_fold(boundary.points, elements[chosen])
        sharpest = min(sharpest, fold)
        if fold < _MAX_FOLD_COS:
            raise SkeletonFolded(
                f"the moved partition's surface between regions {pair.tolist()} folds back on itself (neighbouring "
                f"triangles' normals at cos {fold:.3f}, past {_MAX_FOLD_COS:g}), on which Netgen aborts "
                "(vcell-fenics ADR 028 A4)"
            )
    return sharpest


def tetrahedron_volumes(x: Floats, cells: Ints) -> Floats:
    """Each tetrahedron's (unsigned) volume."""

    corners = x[cells]
    e1, e2, e3 = (corners[:, k] - corners[:, 0] for k in (1, 2, 3))
    volume: Floats = np.abs(np.einsum("ij,ij->i", e1, np.cross(e2, e3))) / 6.0
    return volume


def precheck(boundary: LabelBoundary, region: Ints, cell_volume: Floats, h: float) -> tuple[float, float]:
    """The pre-checks in A4's order (orientation, collapsed, fold); returns the smallest area and the sharpest fold."""

    check_orientation(boundary, region, cell_volume)
    area = check_collapsed(boundary, h)
    return area, check_folds(boundary)


# -- 4. the refill in a child ----------------------------------------------------------------------------------


def child_environment() -> dict[str, str]:
    """This process's environment without the MPI and PMI variables (decision 1.1 (b))."""

    return {key: value for key, value in os.environ.items() if not key.startswith(_MPI_PREFIXES)}


def refill_in_child(
    boundary: LabelBoundary, maxh: float, *, timeout: float = 3600.0, seconds: dict[str, float] | None = None
) -> tuple[Floats, Ints, NDArray[np.int32]]:
    """Netgen's fill of ``boundary`` (``maxh ≤ 0``: graded, no limit) in a spawned interpreter: the points, the
    tetrahedra and each one's region tag (region + 1). Any failure, a child running past ``timeout`` seconds included,
    is `NetgenChildFailed`. ``seconds`` receives the child's timings. Called on rank 0 only; under MPI the other ranks
    wait meanwhile in the broadcast of rank 0's outcome (`realize._mesh_on_rank0`), up to ``timeout``."""

    domains = _domains(boundary)
    number = np.zeros(max(domains) + 1, dtype=np.int32)  # region r → its Netgen domain; a box face's outside → 0
    for r, d in domains.items():
        number[r] = d
    domin = number[boundary.pairs[:, 0]].astype(np.int32)
    domout = np.where(boundary.pairs[:, 1] >= 0, number[np.maximum(boundary.pairs[:, 1], 0)], 0).astype(np.int32)
    timings = seconds if seconds is not None else {}
    start = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="vcell-fenics-netgen-") as tmp:  # under $TMPDIR
        source, target = Path(tmp) / "skeleton.npz", Path(tmp) / "mesh.npz"
        np.savez(
            source,
            points=boundary.points,
            elements=boundary.elements.astype(np.int32),
            domin=domin,
            domout=domout,
            maxh=np.float64(maxh),
        )
        launched = time.perf_counter()
        try:
            process = subprocess.run(
                [sys.executable, "-I", str(_CHILD), str(source), str(target)],
                env=child_environment(),
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as error:
            raise NetgenChildFailed(
                f"Netgen's refill of the moved partition did not finish in {timeout:g} s (vcell-fenics ADR 028 "
                "decision 1.1)"
            ) from error
        timings["child"] = time.perf_counter() - launched
        if process.returncode != 0 or not target.exists():
            tail = "\n".join((process.stdout + process.stderr).strip().splitlines()[-_TAIL:])
            how = f"signal {-process.returncode}" if process.returncode < 0 else f"exit status {process.returncode}"
            raise NetgenChildFailed(
                f"Netgen's refill of the moved partition ended with {how} and no mesh (it ran in its own process, so "
                f"the run stops by name; vcell-fenics ADR 028 decision 1.1). Netgen's last lines:\n{tail}"
            )
        with np.load(target) as data:
            points = np.asarray(data["points"], dtype=np.float64)
            cells = np.asarray(data["cells"], dtype=np.int64)
            domain = np.asarray(data["domain"], dtype=np.int64)
            timings["netgen import"] = float(data["t_import"])
            timings["netgen fill"] = float(data["t_fill"])
    timings["child total"] = time.perf_counter() - start
    region_of_domain = np.zeros(len(domains) + 1, dtype=np.int32)
    for r, d in domains.items():
        region_of_domain[d] = r + 1
    material = region_of_domain[domain]
    empty = sorted(set(region_of_domain[1:].tolist()) - set(np.unique(material).tolist()))
    if empty:
        raise NetgenChildFailed(
            f"Netgen left region(s) {[r - 1 for r in empty]} of the moved partition empty (vcell-fenics ADR 028 "
            "decision 1.1)"
        )
    return points, cells, material


# -- 5. the checks on the fill --------------------------------------------------------------------------------


def check_skeleton_kept(boundary: LabelBoundary, points: Floats, cells: Ints, material: NDArray[np.int32]) -> None:
    """The refill's region-boundary and box triangles are exactly the skeleton's, by coordinate; else
    `SkeletonChanged`. Each kept skeleton point is then given back its old coordinates bit for bit in ``points``, so
    every kept membrane and every region is the old one exactly even if Netgen rounded a point within the match's
    tolerance (the child's round trip was measured exact; this is a guard)."""

    fresh, vertices = _skeleton(points, cells, material.astype(np.int64) - 1)
    scale = float(np.ptp(boundary.points, axis=0).max()) or 1.0
    if len(fresh.points) != len(boundary.points) or len(fresh.elements) != len(boundary.elements):
        raise SkeletonChanged(
            f"Netgen changed the moved partition's skeleton ({len(boundary.points)} → {len(fresh.points)} surface "
            f"points, {len(boundary.elements)} → {len(fresh.elements)} triangles): the regions are no longer the old "
            "ones, so the exact transfers do not hold (vcell-fenics ADR 028 decisions 2 (a) and 3 (a))"
        )
    distance, twin = cKDTree(boundary.points).query(fresh.points)
    if distance.size and float(distance.max()) > _ON_OLD * scale:
        raise SkeletonChanged(
            f"Netgen moved or added a surface point of the moved partition (by {float(distance.max()):.3g}): the "
            "regions are no longer the old ones (vcell-fenics ADR 028 decisions 2 (a) and 3 (a))"
        )
    # each triangle with the two regions beside it, so a refill that swapped two domains is caught here too
    old = {
        (tuple(sorted(t)), frozenset(pair))
        for t, pair in zip(boundary.elements.tolist(), boundary.pairs.tolist(), strict=True)
    }
    new = {
        (tuple(sorted(t)), frozenset(pair))
        for t, pair in zip(np.asarray(twin)[fresh.elements].tolist(), fresh.pairs.tolist(), strict=True)
    }
    if old != new:
        raise SkeletonChanged(
            f"Netgen changed {len(old ^ new)} triangle(s) of the moved partition's skeleton, or the regions beside "
            "them (vcell-fenics ADR 028 decisions 2 (a) and 3 (a))"
        )
    points[vertices] = boundary.points[np.asarray(twin)]


# -- the remesh ----------------------------------------------------------------------------------------------------


MembranePolicy = Literal["never", "degraded", "always"]


def remesh_partition_3d(
    geometry: MultiCompartmentGeometry,
    description: GeometryDescription,
    *,
    h: float,
    compartments: Collection[str] | None = None,
    realized_min_dihedral: float | None = None,
    child_timeout: float = 3600.0,
    moving: Collection[str] = (),
    membrane_policy: MembranePolicy = "never",
    membrane_stops: bool = True,
    t: float | None = None,
    comm: MPI.Comm = MPI.COMM_WORLD,
) -> tuple[MultiCompartmentGeometry, RemeshReport]:
    """A fresh mesh of the moved 3D partition from its own skeleton (the module docstring, items 1–5): every region
    and membrane kept exactly, the tetrahedra renewed. ``realized_min_dihedral`` is the realized mesh's smallest
    dihedral angle (A3 (b)'s baseline; no check without it). ``child_timeout`` bounds Netgen's child (seconds), for
    which the other ranks wait (`refill_in_child`). Compartments as for `realize_multi_compartment` (default: those
    ``geometry`` has). Collective; a failure raises the same named error on every rank.

    ``moving`` names the moving membranes: only the regions they bound are refilled (`refilled_regions`); every other
    region keeps its tetrahedra and coordinates exactly, its surfaces fixed walls for Netgen, and the two are stitched
    on their shared nodes, which are bit for bit the same (Jim, 2026-12-13, option (b)). The whole stitched
    skeleton, region pairs included, is then checked against the old one.

    ``membrane_policy`` (increment 2b; one moving membrane, the one ``moving`` names): ``"degraded"`` renews the
    moving membrane (`partition_membrane_3d`) when it has passed A3's limits against ``geometry.front_baseline``, or
    when the refill's smallest dihedral angle would stop the run (A3 (b): "in increment 2 the same condition triggers
    a membrane remesh instead"); ``"always"`` renews it whatever its state (an image membrane before the run, with
    ``membrane_stops=False``); ``"never"`` is increment 1. The renewed membrane replaces the old in the skeleton before
    the refill; the report's ``membrane`` says what it measured, and on rank 0 its ``surface`` holds the remesh for the
    transfers. ``t`` is the time the stops' messages name."""

    from vcell_fenics.backend.partition_membrane_3d import membrane_needs_remesh, remesh_membrane

    report = RemeshReport()
    start = time.perf_counter()
    x, cells, region = gather_partition(geometry)
    report.seconds["gather"] = time.perf_counter() - start
    maxh = (_CSG_MAXH if geometry.route == "csg" else 1.0) * h
    baseline = geometry.front_baseline
    index = {sv.name: k for k, sv in enumerate(description.subvolumes)}
    sides: tuple[str, int, int] | None = None
    if membrane_policy != "never":
        if len(moving) != 1:
            raise ValueError("a membrane remesh renews one moving membrane (vcell-fenics ADR 028 decision 7)")
        name = next(iter(moving))
        surface = next(s for s in description.surfaces if s.name == name)
        sides = (name, index[surface.inside], index[surface.outside])
    surface_remesh: Any = None

    def fill(boundary: LabelBoundary, whole: LabelBoundary) -> tuple[Floats, Ints, NDArray[np.int32], float, Any]:
        """The pre-checks, the refill, the checks on it and the stitch; and the refilled tetrahedra's smallest
        dihedral angle and where it is."""
        clock = time.perf_counter()
        report.smallest_area, report.fold_cos = precheck(
            boundary, region[refill], tetrahedron_volumes(x, cells[refill]), h
        )
        report.seconds["pre-checks"] = report.seconds.get("pre-checks", 0.0) + time.perf_counter() - clock
        points, new_cells, material = refill_in_child(boundary, maxh, timeout=child_timeout, seconds=report.seconds)
        clock = time.perf_counter()
        check_skeleton_kept(boundary, points, new_cells, material)
        report.refill_tets = len(new_cells)
        dihedral, at = _smallest_dihedral(points, new_cells)  # the refilled tetrahedra only
        if report.kept_tets:
            points, new_cells, material = _stitch(x, cells[~refill], region[~refill], points, new_cells, material)
            check_skeleton_kept(whole, points, new_cells, material)
        report.seconds["fill checks"] = time.perf_counter() - clock
        return points, new_cells, material, dihedral, at

    def renew(boundary: LabelBoundary, whole: LabelBoundary, why: str) -> tuple[LabelBoundary, LabelBoundary]:
        nonlocal surface_remesh
        assert sides is not None
        name, inside, outside = sides
        surface_remesh, boundary, whole = remesh_membrane(
            boundary,
            whole,
            membrane=name,
            inside=inside,
            outside=outside,
            h=h,
            baseline=baseline,
            why=why,
            t=t,
            stops=membrane_stops,
        )
        report.membrane = surface_remesh.report
        report.skeleton_triangles = len(boundary.elements)
        report.membrane_triangles = int(np.count_nonzero((boundary.pairs >= 0).all(axis=1)))
        return boundary, whole

    def poor(dihedral: float) -> bool:
        return realized_min_dihedral is not None and dihedral < FRESH_DIHEDRAL_FRACTION * realized_min_dihedral

    def build() -> tuple[Floats, Ints, NDArray[np.int32]]:
        report.gathered_tets = len(cells)
        report.maxh = maxh
        if len(cells) > _MAX_IMAGE_TETS:
            raise PartitionTooLarge(
                f"the moving partition has {len(cells)} tetrahedra, more than the {_MAX_IMAGE_TETS:.2g} one process "
                "may remesh (vcell-fenics ADR 028 decision 6): use a coarser h"
            )
        clock = time.perf_counter()
        report.kept_tets = int(np.count_nonzero(~refill))
        whole = skeleton(x, cells, region)
        # the refilled regions' own skeleton: a face against a kept region is a wall, its far side "outside" (−1)
        boundary = skeleton(x, cells[refill], region[refill])
        report.skeleton_triangles = len(boundary.elements)
        report.membrane_triangles = int(np.count_nonzero((boundary.pairs >= 0).all(axis=1)))
        report.seconds["skeleton"] = time.perf_counter() - clock
        if sides is not None:
            if membrane_policy == "always":
                boundary, whole = renew(boundary, whole, "before the run: an image membrane's SurfaceNets triangles")
            elif baseline is not None:
                reasons = membrane_needs_remesh(boundary, sides[1], sides[2], baseline)
                if reasons:
                    boundary, whole = renew(boundary, whole, "; ".join(reasons))
        points, new_cells, material, dihedral, at = fill(boundary, whole)
        if poor(dihedral) and sides is not None and surface_remesh is None:
            assert realized_min_dihedral is not None
            boundary, whole = renew(
                boundary,
                whole,
                f"the refill's smallest dihedral angle {dihedral:.3g} degrees, under {FRESH_DIHEDRAL_FRACTION:g} times "
                f"the realized mesh's {realized_min_dihedral:.3g} (A3 (b))",
            )
            points, new_cells, material, dihedral, at = fill(boundary, whole)
        report.fresh_min_dihedral, report.fresh_min_dihedral_at = dihedral, at
        if poor(dihedral):
            assert realized_min_dihedral is not None
            raise RefillTooPoor(
                f"the refilled partition's smallest dihedral angle is {dihedral:.3g}° at ({at[0]:.3g}, {at[1]:.3g}, "
                f"{at[2]:.3g}), under {FRESH_DIHEDRAL_FRACTION:g} times the realized mesh's "
                f"{realized_min_dihedral:.3g}°: "
                + (
                    "the kept skeleton (the moving membrane) has degraded, and this run does not remesh its moving "
                    "membrane (vcell-fenics ADR 028 A3 (b))"
                    if sides is None
                    else "even with the moving membrane renewed (vcell-fenics ADR 028 A3 (b)); a finer h may resolve it"
                )
            )
        return points, new_cells, material

    refilled = refilled_regions(description, moving)
    refill = np.isin(region, sorted(refilled))
    clock = time.perf_counter()
    parent, material_tags = _mesh_on_rank0(comm, build, cell="tetrahedron", gdim=3)
    report.seconds["refill and distribute"] = time.perf_counter() - clock
    clock = time.perf_counter()
    cell_values = np.zeros(material_tags.indices.size, dtype=np.int32)
    cell_values[material_tags.indices] = material_tags.values
    origin = tuple(float(description.origin[i]) for i in range(3))
    extent = tuple(float(description.extent[i]) for i in range(3))
    tagging = _tag_facets(parent, description, cell_values, origin=origin, extent=extent)
    kept = list(geometry.compartments) if compartments is None else compartments
    new = partition_geometry(description, parent, tagging, _FACE_NAMES_3D, h=h, compartments=kept, comm=comm)
    new.route = geometry.route
    new.front_baseline = geometry.front_baseline
    tags_seconds = time.perf_counter() - clock
    shared: RemeshReport = comm.bcast(report if comm.rank == 0 else None, root=0)
    shared.seconds["tags and submeshes"] = tags_seconds
    if shared.membrane is not None and baseline is not None and shared.membrane.measures is not None:
        # decision 5: the edge limits relative to the last membrane remesh from now on (`rebased`)
        from vcell_fenics.backend.partition_front_3d import rebased

        new.front_baseline = rebased(baseline, shared.membrane.measures)
    if shared.membrane is not None and shared.membrane.realized_gap is not None:
        new.realized_contact_gap = shared.membrane.realized_gap  # A7: the contact baseline from the realized gap
    shared.surface = surface_remesh if comm.rank == 0 else None
    return new, shared


def _stitch(
    x: Floats, kept_cells: Ints, kept_region: Ints, points: Floats, cells: Ints, material: NDArray[np.int32]
) -> tuple[Floats, Ints, NDArray[np.int32]]:
    """The kept tetrahedra (on the old points ``x``) and the refill ``(points, cells, material)`` as one mesh, their
    shared nodes merged by coordinate. The refill's skeleton points were given back the old coordinates bit for bit
    (`check_skeleton_kept`), so shared nodes coincide exactly."""

    used = np.unique(kept_cells)
    combined = np.vstack([x[used], points])
    unique, inverse = np.unique(combined, axis=0, return_inverse=True)
    inverse = np.asarray(inverse).ravel()
    position = -np.ones(len(x), dtype=np.int64)
    position[used] = np.arange(len(used))
    all_cells = np.vstack([inverse[position[kept_cells]], inverse[len(used) + cells]]).astype(np.int64)
    all_material = np.concatenate([(kept_region + 1).astype(np.int32), material]).astype(np.int32)
    return np.ascontiguousarray(unique), all_cells, all_material


def _smallest_dihedral(x: Floats, cells: Ints) -> tuple[float, tuple[float, float, float]]:
    """The smallest dihedral angle (degrees) of ``(x, cells)`` and the centroid of the tetrahedron that has it."""

    if not len(cells):
        return 180.0, (0.0, 0.0, 0.0)
    corners = x[cells]
    normals = []
    for face in _FACES:
        a, b, c = (corners[:, k] for k in face)
        n = np.cross(b - a, c - a)
        normals.append(n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-300))
    cosines = np.max(
        [np.abs(np.einsum("ij,ij->i", normals[i], normals[j])) for i in range(4) for j in range(i + 1, 4)], axis=0
    )
    worst = int(np.argmax(cosines))
    centroid = corners[worst].mean(axis=0)
    angle = float(np.degrees(np.arccos(np.clip(cosines[worst], -1.0, 1.0))))
    return angle, (float(centroid[0]), float(centroid[1]), float(centroid[2]))


# -- 6. the transfer ----------------------------------------------------------------------------------------------


def _totals(u: fem.Function) -> tuple[float, float]:
    """A P1 field's total ∫ u and its scale ∫ |u| (with the nodal |u|), over every rank."""

    V = u.function_space
    weights = fem.assemble_vector(fem.form(ufl.TestFunction(V) * ufl.dx))
    weights.scatter_reverse(la.InsertMode.add)
    owned = V.dofmap.index_map.size_local
    w = np.asarray(weights.array[:owned], dtype=np.float64)
    c = np.asarray(u.x.array[:owned], dtype=np.float64)
    comm = V.mesh.comm
    return float(comm.allreduce(float(w @ c), op=MPI.SUM)), float(comm.allreduce(float(w @ np.abs(c)), op=MPI.SUM))


def transfer_compartment_3d(
    fields: Mapping[str, fem.Function], V_new: fem.FunctionSpace, *, slivers: bool = False
) -> tuple[dict[str, fem.Function], dict[str, str]]:
    """Every species of one compartment onto ``V_new`` (the module docstring, item 6): `Transfer3D`'s projection,
    or the lumped variant; each total checked (`RemeshLostMass`). Returns the new fields and, per field, which
    transfer it took (rank 0's; "projection" on the others). Collective.

    ``slivers``: the compartment's shape changed (a compartment beside a renewed moving membrane, increment 2b), so
    `Transfer3D`'s sliver correction puts the mass of the old-only slivers back on the new boundary nodes beside them,
    facing their way, and takes back the lumped variant's extrapolation (decision 2 (b), ADR 025 decision 3.2): the
    total kept, no mass across the membrane (each compartment alone). Without it the compartments are the same
    polyhedron and the raw projection keeps the total (decision 2 (a))."""

    from vcell_fenics.core.supermesh_transfer_3d import Transfer3D, take_reports

    if not fields:
        return {}, {}
    V_old = next(iter(fields.values())).function_space
    transfer = Transfer3D(V_old.mesh, V_new.mesh, correction=slivers)
    out: dict[str, fem.Function] = {}
    kinds: dict[str, str] = {}
    take_reports()
    for name, u in fields.items():
        v = transfer.apply(u, V_new, conserve=slivers)
        reports = take_reports()
        kinds[name] = "lumped" if reports and reports[0].projection == "lumped" else "projection"
        if slivers and reports:
            kinds[name] += f", {reports[0].how} sliver correction ({reports[0].uncorrected:+.2e} uncorrected)"
        before, after = _totals(u), _totals(v)
        _check_total(name, before, after)
        out[name] = v
    return out, kinds


def transfer_membrane_remeshed(
    fields: Mapping[str, fem.Function], V_new: fem.FunctionSpace, remesh: Any
) -> tuple[dict[str, fem.Function], dict[str, str]]:
    """Every species of the renewed moving membrane onto ``V_new`` (increment 2b; decision 3 (b) as A6 settled it):
    `core.surface_transfer.SurfaceTransfer`'s conservative projection, or its lumped variant for a non-negative field
    the projection would make negative (ADR 016 decision 3's rule); each total checked (`RemeshLostMass`). ``remesh``
    is rank 0's `partition_membrane_3d.MembraneRemesh` (None on the others); the old and new membrane nodes are
    matched to its surfaces by coordinate (the refill gives the skeleton's points back bit for bit). Collective."""

    from vcell_fenics.core.supermesh_transfer_3d import NEGATIVE

    if not fields:
        return {}, {}
    names = list(fields)
    V_old = fields[names[0]].function_space
    comm = V_new.mesh.comm
    old = _gather_p1(V_old, [np.asarray(fields[n].x.array, dtype=np.float64) for n in names])
    index_map = V_new.dofmap.index_map
    new_globals = np.asarray(
        index_map.local_to_global(np.arange(index_map.size_local + index_map.num_ghosts, dtype=np.int32)),
        dtype=np.int64,
    )
    new = _gather_p1(V_new, [])
    result: tuple[str, Any] | None = None
    if comm.rank == 0:
        assert old is not None and new is not None and remesh is not None
        try:
            scale = float(np.ptp(remesh.old_points, axis=0).max()) or 1.0
            gap_old, at_old = cKDTree(old[0]).query(remesh.old_points)
            gap_new, from_new = cKDTree(remesh.new_points).query(new[0])
            # a one-to-one match both ways: every old node one of the old surface's points, each once, and every new
            # node one of the remeshed surface's, each once (a lost or doubled node would lose or double its mass)
            one_to_one = (
                len(old[0]) == len(remesh.old_points)
                and len(new[0]) == len(remesh.new_points)
                and len(np.unique(at_old)) == len(at_old)
                and len(np.unique(from_new)) == len(from_new)
            )
            if not one_to_one or max(float(np.max(gap_old)), float(np.max(gap_new))) > _ON_OLD * scale:
                raise SkeletonChanged(
                    "the renewed moving membrane's nodes do not coincide one to one with the remeshed surface's "
                    f"({len(old[0])} old nodes against {len(remesh.old_points)} points, {len(new[0])} new against "
                    f"{len(remesh.new_points)}; off by up to {max(float(np.max(gap_old)), float(np.max(gap_new))):.3g};"
                    " "
                    "vcell-fenics ADR 028 increment 2b)"
                )
            transfer = remesh.transfer
            values, kinds = [], []
            for name, c_full in zip(names, old[2], strict=True):
                c_old = c_full[np.asarray(at_old)]
                c_new = transfer.project(c_old)
                kind = "conservative"
                largest = float(np.abs(c_old).max()) if c_old.size else 0.0
                if c_old.size and c_old.min() >= 0.0 and c_new.min() < -NEGATIVE * largest:
                    c_new, kind = transfer.project(c_old, variant="lumped"), "lumped"
                before, after = transfer.totals(c_old, c_new)
                _check_total(
                    name,
                    (before, float(transfer.lumped_old @ np.abs(c_old))),
                    (after, float(transfer.lumped_new @ np.abs(c_new))),
                )
                values.append(c_new[np.asarray(from_new)])
                kinds.append(f"surface {kind}")
            result = ("ok", (values, kinds))
        except PartitionRemeshError as error:
            result = (type(error).__name__, str(error))
        except Exception as error:  # shared as a message, so no rank waits
            result = ("error", f"{type(error).__name__}: {error}")
    kind, payload = comm.bcast(result, root=0)
    if kind == "SkeletonChanged":
        raise SkeletonChanged(payload)
    if kind == "RemeshLostMass":
        from vcell_fenics.backend.partition_remesh import RemeshLostMass

        raise RemeshLostMass(payload)
    if kind != "ok":
        raise PartitionRemeshError(f"the membrane transfer failed: {payload}")
    values, kinds_out = payload
    out: dict[str, fem.Function] = {}
    for k, name in enumerate(names):
        v = fem.Function(V_new, name=fields[name].name)
        v.x.array[:] = values[k][new_globals]
        out[name] = v
    return out, dict(zip(names, kinds_out, strict=True))


def _gather_p1(V: fem.FunctionSpace, values: list[Floats]) -> tuple[Floats, Ints, list[Floats], Ints] | None:
    """A scalar P1 space on a triangle mesh, on rank 0: every node's coordinates by global dof index, the triangles,
    each of ``values`` (local arrays) by global index; and this rank's local dofs' global indices (every rank).
    None on the other ranks for the first three."""

    index_map = V.dofmap.index_map
    owned = index_map.size_local
    local = owned + index_map.num_ghosts
    globals_ = np.asarray(index_map.local_to_global(np.arange(local, dtype=np.int32)), dtype=np.int64)
    n_cells = V.mesh.topology.index_map(V.mesh.topology.dim).size_local
    triangles = globals_[np.asarray(V.dofmap.list)[:n_cells]]
    x = np.asarray(V.tabulate_dof_coordinates(), dtype=np.float64)[:owned]
    pieces = V.mesh.comm.gather((globals_[:owned], x, triangles, [v[:owned] for v in values]), root=0)
    if V.mesh.comm.rank != 0:
        return None
    assert pieces is not None
    size = int(index_map.size_global)
    points = np.zeros((size, 3))
    gathered = [np.zeros(size) for _ in values]
    for ids, xs, _, vs in pieces:
        points[ids] = xs
        for k, v in enumerate(vs):
            gathered[k][ids] = v
    return points, np.concatenate([p[2] for p in pieces]).astype(np.int64), gathered, globals_


def transfer_membrane_3d(fields: Mapping[str, fem.Function], V_new: fem.FunctionSpace) -> dict[str, fem.Function]:
    """Every species of one membrane onto ``V_new`` by identity (the module docstring, item 6): each new node takes
    its coincident old node's value; a new node with none is `SkeletonChanged`; each total is checked. Collective.
    Also a kept compartment's species (Jim, 2026-12-13, option (b)): its tetrahedra are the old ones, so its values
    are copied bit for bit."""

    if not fields:
        return {}
    names = list(fields)
    V_old = fields[names[0]].function_space
    comm = V_new.mesh.comm
    old = _gather_p1(V_old, [np.asarray(fields[n].x.array, dtype=np.float64) for n in names])
    index_map = V_new.dofmap.index_map
    new_globals = np.asarray(
        index_map.local_to_global(np.arange(index_map.size_local + index_map.num_ghosts, dtype=np.int32)),
        dtype=np.int64,
    )
    new = _gather_p1(V_new, [])
    result: tuple[str, Any] | None = None
    if comm.rank == 0:
        assert old is not None and new is not None
        try:
            values = _identity(names, old[0], old[1], old[2], new[0], new[1])
            result = ("ok", values)
        except PartitionRemeshError as error:
            result = (type(error).__name__, str(error))
        except Exception as error:  # shared as a message, so no rank waits
            result = ("error", f"{type(error).__name__}: {error}")
    kind, payload = comm.bcast(result, root=0)
    if kind == "SkeletonChanged":
        raise SkeletonChanged(payload)
    if kind != "ok":
        raise PartitionRemeshError(f"the membrane transfer failed: {payload}")
    out: dict[str, fem.Function] = {}
    for k, name in enumerate(names):
        v = fem.Function(V_new, name=fields[name].name)
        v.x.array[:] = payload[k][new_globals]
        out[name] = v
    return out


def _identity(
    names: list[str], old_x: Floats, old_tris: Ints, old_values: list[Floats], new_x: Floats, new_tris: Ints
) -> list[Floats]:
    """Rank 0's identity transfer: each new node's old twin by coordinate, the totals checked."""

    scale = float(np.ptp(np.vstack([old_x, new_x]), axis=0).max()) or 1.0
    distance, twin = cKDTree(old_x).query(new_x)
    if distance.size and float(distance.max()) > _ON_OLD * scale:
        raise SkeletonChanged(
            f"a remeshed membrane node lies {float(distance.max()):.3g} from every old node: the refill added a "
            "surface point (vcell-fenics ADR 028 decision 3 (a))"
        )
    if old_tris.shape[1] == 4:  # a kept compartment's tetrahedra
        from vcell_fenics.core.supermesh import mass_matrix

        old_mass, new_mass = mass_matrix(old_x, old_tris), mass_matrix(new_x, new_tris)
    else:
        old_mass, new_mass = _triangle_mass(old_x, old_tris), _triangle_mass(new_x, new_tris)
    out = []
    for name, c_old in zip(names, old_values, strict=True):
        c_new = c_old[np.asarray(twin)]
        _check_total(name, _scale(old_mass, c_old), _scale(new_mass, c_new))
        out.append(c_new)
    return out


def _triangle_mass(x: Floats, triangles: Ints) -> csr_matrix:
    """The P1 mass matrix of a triangulated surface in 3D."""

    area = 0.5 * np.linalg.norm(
        np.cross(x[triangles[:, 1]] - x[triangles[:, 0]], x[triangles[:, 2]] - x[triangles[:, 0]]), axis=1
    )
    local = (np.ones((3, 3)) + np.eye(3)) / 12.0
    rows = np.repeat(triangles, 3, axis=1).ravel()
    cols = np.tile(triangles, (1, 3)).ravel()
    return coo_matrix(((area[:, None, None] * local).ravel(), (rows, cols)), shape=(len(x), len(x))).tocsr()


# -- the dimension-free entry point ----------------------------------------------------------------------------


@dataclass
class PartitionRemesh:
    """A remeshed partition and every species on it: the new geometry, the transferred fields by name, which bulk
    transfer each took, and (3D) the remesh's report."""

    geometry: MultiCompartmentGeometry
    fields: dict[str, fem.Function]
    kinds: dict[str, str]
    report: RemeshReport | None
    transfer_seconds: float
    peak_after_refill: float = 0.0  # this process's peak memory (GB) after the refill, before the transfer
    pending: Any = None  # the pending half-move carried onto the renewed membrane (A1), as given if none was renewed
    totals: dict[str, tuple[float, float]] = field(default_factory=dict)  # each species' total before and after


def remesh_moving_partition(
    geometry: MultiCompartmentGeometry,
    description: GeometryDescription,
    fields: Mapping[str, Mapping[str, fem.Function]],
    *,
    h: float,
    compartments: Collection[str] | None = None,
    moving: Collection[str] = (),
    membrane_policy: MembranePolicy = "never",
    t: float | None = None,
    pending: Any = None,
    comm: MPI.Comm = MPI.COMM_WORLD,
) -> PartitionRemesh:
    """Remesh the moved partition and transfer every species (``fields``: per subdomain, its species by name): ADR
    016's 2D remesh (serial) or this module's 3D one. In 3D ``moving`` names the moving membranes: a compartment no
    moving surface bounds is kept exactly and its species copied (`refilled_regions`). Collective.

    ``membrane_policy`` (3D, increment 2b; `remesh_partition_3d`): ``"degraded"`` renews the moving membrane when it
    has passed its limits; then the two compartments beside it take `Transfer3D`'s sliver correction, its species
    the conservative surface transfer, and ``pending`` (a `moving_partition.PendingMove`) is carried onto the new
    membrane at its vertices' provenance (A1); every total is checked and returned in ``totals``. ``t`` is the time
    the stops name."""

    from vcell_fenics.backend.partition_remesh import remesh_partition, transfer_compartment, transfer_membrane

    report: RemeshReport | None = None
    if description.dim == 3:
        baseline = geometry.front_baseline
        new, report = remesh_partition_3d(
            geometry,
            description,
            h=h,
            compartments=compartments,
            realized_min_dihedral=baseline.realized_min_dihedral if baseline is not None else None,
            moving=moving,
            membrane_policy=membrane_policy,
            t=t,
            comm=comm,
        )
    else:
        new = remesh_partition(geometry, description, h=h, compartments=compartments, comm=comm)
        new.route = geometry.route
    peak_after_refill = peak_memory_gb()
    kept_compartments: set[str] = set()
    if description.dim == 3:
        refilled = refilled_regions(description, moving)
        kept_compartments = {sv.name for k, sv in enumerate(description.subvolumes) if k not in refilled}
    renewed = report is not None and report.membrane is not None
    remesh = report.surface if report is not None else None
    start = time.perf_counter()
    moved: dict[str, fem.Function] = {}
    kinds: dict[str, str] = {}
    for subdomain, species in fields.items():
        if not species:
            continue
        if subdomain in new.compartments and subdomain in kept_compartments:  # kept exactly: copied
            V = fem.functionspace(new.compartments[subdomain].mesh, ("Lagrange", 1))
            moved |= transfer_membrane_3d(species, V)
            kinds |= dict.fromkeys(species, "kept")
        elif subdomain in new.compartments:
            V = fem.functionspace(new.compartments[subdomain].mesh, ("Lagrange", 1))
            out, kind = (
                transfer_compartment_3d(species, V, slivers=renewed)
                if description.dim == 3
                else transfer_compartment(species, V)
            )
            moved |= out
            kinds |= kind
        elif renewed and subdomain in moving:  # the renewed moving membrane: the surface transfer
            V = fem.functionspace(new.membranes[subdomain].mesh, ("Lagrange", 1))
            out, kind = transfer_membrane_remeshed(species, V, remesh)
            moved |= out
            kinds |= kind
        else:
            V = fem.functionspace(new.membranes[subdomain].mesh, ("Lagrange", 1))
            moved |= transfer_membrane_3d(species, V) if description.dim == 3 else transfer_membrane(species, V)
    by_name = {name: f for species in fields.values() for name, f in species.items()}
    totals: dict[str, tuple[float, float]] = {}
    for name in moved:  # collective, in order: the assembled finite-element totals, asserted (decision 8)
        before, after = _totals(by_name[name]), _totals(moved[name])
        _check_total(name, before, after)
        totals[name] = (before[0], after[0])
    carried = pending
    if renewed and pending is not None and not isinstance(pending, tuple):
        carried = _carry_pending(pending, remesh, comm)
    return PartitionRemesh(
        new, moved, kinds, report, time.perf_counter() - start, peak_after_refill, pending=carried, totals=totals
    )


def _carry_pending(pending: Any, remesh: Any, comm: MPI.Comm) -> Any:
    """A pending half-move carried onto the renewed membrane (`partition_membrane_3d.remap_pending`), on rank 0, the
    same on every rank. Collective."""

    from vcell_fenics.backend.moving_partition import PendingMoveLost
    from vcell_fenics.backend.partition_membrane_3d import remap_pending

    result: tuple[str, Any] | None = None
    if comm.rank == 0:
        try:
            result = ("ok", remap_pending(pending, remesh))
        except PendingMoveLost as error:
            result = ("lost", str(error))
        except Exception as error:  # shared as a message, so no rank waits
            result = ("error", f"{type(error).__name__}: {error}")
    kind, payload = comm.bcast(result, root=0)
    if kind == "lost":
        raise PendingMoveLost(payload)
    if kind != "ok":
        raise PartitionRemeshError(f"carrying the pending half-move onto the renewed membrane failed: {payload}")
    return payload


def peak_memory_gb() -> float:
    """This process's peak resident memory so far, in GB (``ru_maxrss``: bytes on macOS, kilobytes on Linux)."""

    import resource

    peak = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return peak / 1e9 if sys.platform == "darwin" else peak / 1e6


__all__ = [
    "NetgenChildFailed",
    "PartitionRemesh",
    "PartitionTooLarge",
    "RefillTooPoor",
    "RemeshReport",
    "SkeletonChanged",
    "SkeletonCollapsed",
    "SkeletonFolded",
    "SkeletonInconsistent",
    "check_collapsed",
    "check_folds",
    "check_orientation",
    "check_skeleton_kept",
    "child_environment",
    "gather_partition",
    "peak_memory_gb",
    "precheck",
    "refill_in_child",
    "refilled_regions",
    "remesh_moving_partition",
    "remesh_partition_3d",
    "skeleton",
    "transfer_compartment_3d",
    "transfer_membrane_3d",
    "transfer_membrane_remeshed",
]
