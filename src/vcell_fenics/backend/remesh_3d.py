"""Remeshing a moving 3D region: re-tetrahedralize the deformed configuration of a tetrahedral mesh.

The 2D remesher meshes the deformed boundary polygon directly (``core.region_remesh_netgen``). In 3D the
boundary is a triangle surface the motion has degraded — thin triangles at a pinching neck — and Netgen's
STL surface mesher, fed that surface, hangs or segfaults. So the region is rebuilt **implicitly**, with
the machinery the image-geometry realization already relies on (ADR 012):

1. **A lattice** over the region's bounding box at half the mesh size ``s = min(h, thinnest / 3)`` (the
   mesh size itself down to ``h / 2``): thin places — a closing neck — are resolved by the lattice. The
   refinement is global (the whole region is rebuilt at that size), so it is bounded: a region thinner
   than ``h`` (twice the floor) stops the run with :class:`PinchOffError` — a clear message, since
   Netgen would otherwise segfault — and a finer ``h`` runs further.
2. **Inside/outside** at each node by exact point location in the current tetrahedral mesh, and the
   **signed distance** to its boundary surface (densely sampled).
3. **The boundary** by SurfaceNets on that label grid, projected onto the zero level set of the signed
   distance (``label_surfaces.extract_boundary`` with the distance as the indicator) — so the new surface
   lies on the old one to O(s²).
4. **Netgen** fills it directly (one ``FaceDescriptor``, ``GenerateVolumeMesh`` at the mesh size), the
   route that is robust for surfaces at lattice resolution.
5. **The new boundary is snapped onto the old one**: each vertex moves to its closest point on the old
   surface triangles. The lattice's signed distance rounds off features narrower than a couple of lattice
   cells — the furrow's sharp groove lost depth at every remesh — and snapping keeps them better (the 3D
   furrow's waist error at t = 2, h = 1: 0.18 with, 0.36–0.41 without).
6. **The volume is restored**: rebuilding a curved surface still cuts its corners slightly; the new
   boundary is offset along its normals to the old volume exactly.

**Fallbacks.** Steps 3 and 5 fit the new surface tightly to the old one, and near a narrowing neck that
can fold a few triangles over each other; Netgen then refuses the surface ("boundary mesh is
overlapping"), gives up part-way and returns a *partial* volume mesh ("too many attempts"), which step 6
would then inflate to the old volume, or — worst — segfaults. So where snapping folds the surface
(neighbouring triangles turned back on each other), those triangles' vertices are left unsnapped, and a
surface still folded is refused before Netgen sees it. Whether a fold happens depends on floating-point details,
so the same run can pass on one platform and fail on another (the 3D furrow at h = 0.645 ran on macOS/arm64
and failed on the cluster's linux/amd64). So each remesh tries surfaces of decreasing fidelity
(:data:`_SURFACE_LEVELS`), the way an image geometry is meshed (``realize._SURFACE_LEVELS``), and accepts a
fill only if it is **complete** — the tetrahedra's volume equals the volume the surface encloses — and
stays valid after the volume restore (no inverted tetrahedra). The last level, SurfaceNets' own boundary,
cannot intersect itself. A fallback is reported as a :class:`RemeshWarning`.

The field transfer (``core.bulk_remap_mesh.remap_bulk_function_3d``, ``core.supermesh_transfer_3d``) is the
libsupermesh projection over the old and new regions' overlap, the slivers' mass between them put back at the
nearest boundary nodes where it was lost (ADR 025 decision 3.2), so the remesh is locally conservative.

**Under MPI** (ADR 025 decision 3.1 (b)) the region is gathered to rank 0 and remeshed there.
"""

from __future__ import annotations

import warnings

import numpy as np
from dolfinx import geometry as dgeometry
from dolfinx.mesh import Mesh, create_mesh, entities_to_geometry, exterior_facet_indices
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from vcell_fenics.backend.label_surfaces import extract_boundary
from vcell_fenics.backend.labels import LabelGrid, repair_pinches
from vcell_fenics.core.region_remesh_netgen import PinchOffError, local_thickness

Floats = NDArray[np.float64]
Ints = NDArray[np.int64]

# The rebuilt surface handed to Netgen, most faithful first: (Taubin passes, project onto the signed
# distance's zero level, snap onto the old surface's triangles, what to call it).
_SURFACE_LEVELS: tuple[tuple[int, bool, bool, str], ...] = (
    (10, True, True, "projected and snapped"),
    (10, True, False, "projected"),
    (10, False, False, "smoothed (unprojected)"),
    (0, False, False, "unsmoothed (lattice-scale)"),
)
# A complete fill bounds exactly the surface it was given (Netgen keeps the surface triangles), so its
# volume matches the enclosed volume to round-off; a partial fill ("Stop meshing since too many attempts")
# is short by whole regions.
_COMPLETE_RTOL = 1e-6
# A rebuilt surface whose neighbouring triangles turn back on each other (normals at more than ~154°) is not
# handed to Netgen: it may refuse it, fill part of it, or segfault, which no fallback can catch. The surfaces
# Netgen filled in the 3D furrow run had folds of at most cos −0.60; those it refused or crashed on, −0.99.
_MAX_FOLD_COS = -0.9


class RemeshWarning(UserWarning):
    """A remesh needed a less faithful rebuilt surface than the first choice (see the module docstring)."""


class RemeshError(RuntimeError):
    """No rebuilt surface could be tetrahedralized: every level was refused, left incomplete, or tangled."""


def remesh_region_3d(mesh: Mesh, h: float, *, min_h: float | None = None, lattice: float = 0.5) -> Mesh:
    """A fresh tetrahedral mesh of the region ``mesh`` covers now (see the module docstring).

    Under MPI (ADR 025 decision 3.1 (b)) the region is gathered to rank 0, which remeshes it alone, as the image
    realization meshes on rank 0; the new mesh is created from rank 0's arrays and distributed. A failure on rank 0
    is raised on every rank. A gathered mesh larger than the image realization's serial limit is refused by name."""

    import basix.ufl
    import ufl
    from mpi4py import MPI

    comm = mesh.comm
    domain = ufl.Mesh(basix.ufl.element("Lagrange", "tetrahedron", 1, shape=(3,)))
    from dolfinx.mesh import GhostMode, create_cell_partitioner

    from vcell_fenics.backend.realize import _MAX_IMAGE_TETS

    # serial and parallel alike: the region in its canonical order, remeshed alone (so both get the same mesh)
    x, cells_old = gather_mesh(mesh)
    if comm.size == 1:
        serial = create_mesh(MPI.COMM_SELF, cells_old, domain, x)
        new_points, cells = _remesh_serial(serial, h, min_h=min_h, lattice=lattice)
        return create_mesh(comm, cells, domain, new_points)
    result: tuple[Floats, Ints] | None = None
    failure: tuple[str, str] | None = None
    if comm.rank == 0:
        try:
            if len(cells_old) > _MAX_IMAGE_TETS:
                raise RemeshError(
                    f"the region gathered to rank 0 for its remesh has {len(cells_old)} tetrahedra, over the serial "
                    f"limit of {_MAX_IMAGE_TETS:.2g} (vcell-fenics ADR 025 decision 3.1): use a coarser h"
                )
            serial = create_mesh(MPI.COMM_SELF, cells_old, domain, x)
            result = _remesh_serial(serial, h, min_h=min_h, lattice=lattice)
        except Exception as exc:  # shared as (type, message), which always pickles; raised on every rank below
            failure = (type(exc).__name__, str(exc))
    shared = comm.bcast(failure, root=0)
    if shared is not None:
        name, message = shared
        if name == "PinchOffError":
            raise PinchOffError(message)
        raise RemeshError(message if name == "RemeshError" else f"{name} on rank 0: {message}")
    if comm.rank == 0:
        assert isinstance(result, tuple)
        new_points, cells = result
    else:
        new_points, cells = np.empty((0, 3)), np.empty((0, 4), dtype=np.int64)
    partitioner = create_cell_partitioner(GhostMode.shared_facet)
    return create_mesh(comm, cells, domain, new_points, partitioner=partitioner)


def gather_mesh(mesh: Mesh) -> tuple[Floats, Ints]:
    """Rank 0's whole tetrahedral mesh in a canonical order, whatever the partition: the nodes in the order of their
    input indices (``geometry.input_global_indices``, the order the mesh's creator gave them) and the cells in the
    lexicographic order of their sorted node indices (``topology.original_cell_index`` is not available on a
    submesh). So a serial run and a parallel one hand the remesher the same
    arrays and get the same mesh (empties on the ranks other than 0). Every rank must call it."""

    geometry_map = mesh.geometry.index_map()
    owned = geometry_map.size_local
    n_local = owned + geometry_map.num_ghosts
    inputs = np.asarray(mesh.geometry.input_global_indices, dtype=np.int64)[:n_local]
    x = np.asarray(mesh.geometry.x, dtype=np.float64)
    n_cells = mesh.topology.index_map(mesh.topology.dim).size_local
    cells = inputs[np.asarray(mesh.geometry.dofmap)[:n_cells]]
    pieces = mesh.comm.gather((inputs[:owned], x[:owned], cells), root=0)
    if mesh.comm.rank != 0:
        return np.empty((0, 3)), np.empty((0, 4), dtype=np.int64)
    assert pieces is not None
    ids = np.concatenate([p[0] for p in pieces])
    xs = np.concatenate([p[1] for p in pieces])
    unique, first = np.unique(ids, return_index=True)  # sorted input indices: the canonical node order
    points = xs[first]
    all_cells = np.concatenate([p[2] for p in pieces])
    key = np.sort(all_cells, axis=1)
    canonical = np.searchsorted(unique, all_cells[np.lexsort(key.T[::-1])])
    return points, canonical.astype(np.int64)


def _remesh_serial(mesh: Mesh, h: float, *, min_h: float | None, lattice: float) -> tuple[Floats, Ints]:
    """`remesh_region_3d` on one process: the new mesh's points and cells."""

    points, triangles = outward_boundary(mesh)
    floor = h / 2.0 if min_h is None else min_h
    thinnest = float(local_thickness(points, triangles, radius=3.0 * h).min())
    if thinnest < 2.0 * floor:
        raise PinchOffError(
            f"the region is {thinnest:.3g} thick somewhere, under twice the finest mesh size {floor:.3g} at h = "
            f"{h:g} — a neck closing toward a split, narrower than this mesh can follow (a finer h runs further)"
        )
    spacing = float(np.clip(thinnest / 3.0, floor, h))  # the volume mesh size (Netgen maxh)
    grid = _signed_distance_grid(mesh, points, triangles, lattice * spacing)  # the surface: finer
    extent = tuple(float(grid.spacing[0] * (n - 1)) for n in grid.labels.shape)
    target = _volume(np.asarray(mesh.geometry.x), np.asarray(mesh.geometry.dofmap))
    failures: list[str] = []
    for passes, project, snap, label in _SURFACE_LEVELS:
        boundary = extract_boundary(grid, extent=extent, passes=passes, project=project)
        inside = (boundary.pairs == (0, 1)).all(axis=1)  # outside (0) | region (1); no box faces (padded)
        triangles_new = boundary.elements[inside][:, ::-1]  # the normal pointed into the region: outward
        surface_points = boundary.points
        if snap:
            surface_points = _unfold(
                snap_to_surface(boundary.points, points, triangles), boundary.points, triangles_new
            )
        filled = _fill_checked(surface_points, triangles_new, spacing, target)
        if isinstance(filled, str):
            failures.append(f"{label}: {filled}")
            continue
        if failures:
            warnings.warn(
                f"remesh at mesh size {spacing:.3g}: the {label} surface was needed ({'; '.join(failures)})",
                RemeshWarning,
                stacklevel=2,
            )
        return filled
    raise RemeshError(
        f"no rebuilt surface could be tetrahedralized at mesh size {spacing:.3g} (lattice "
        f"{lattice * spacing:.3g}, region thinnest {thinnest:.3g}): " + "; ".join(failures)
    )


def _fill_checked(points: Floats, triangles: Ints, spacing: float, target: float) -> tuple[Floats, Ints] | str:
    """Tetrahedralize the surface and restore the volume, or say why the result cannot be used: Netgen
    refused the surface, filled only part of it, or the volume restore turned a tetrahedron inside out."""

    from vcell_fenics.backend.realize import RealizationError

    fold = _sharpest_fold(points, triangles)
    if fold < _MAX_FOLD_COS:
        # Netgen may refuse such a surface, fill part of it, or segfault (the 3D furrow at h = 1, #249) —
        # so it is not handed over
        return f"folded (neighbouring triangles turn back on each other, cos {fold:.3f})"
    try:
        new_points, cells = _netgen_fill(points, triangles, spacing)
    except RealizationError as error:
        return f"refused ({error})"
    enclosed = _enclosed_volume(points, triangles)
    filled = _volume(new_points, cells)
    if abs(filled - enclosed) > _COMPLETE_RTOL * abs(enclosed):
        return f"incomplete (tetrahedra fill {filled:.6g} of the {enclosed:.6g} it encloses)"
    _restore_volume(new_points, cells, target)
    signed = _signed_volumes(new_points, cells)
    if not (np.all(signed > 0.0) or np.all(signed < 0.0)):
        return "the volume restore inverted a tetrahedron"
    return new_points, cells


def _unfold(snapped: Floats, unsnapped: Floats, triangles: Ints, rounds: int = 4) -> Floats:
    """``snapped`` with the vertices of every folded pair of triangles put back where they were before
    snapping, a few rounds (putting some back can fold a neighbour)."""

    out = snapped.copy()
    for _ in range(rounds):
        folded = _folded_vertices(out, triangles)
        if folded.size == 0:
            break
        out[folded] = unsnapped[folded]
    return out


def _folded_vertices(points: Floats, triangles: Ints) -> Ints:
    """The vertices of the triangle pairs that share an edge and fold back on each other (``_MAX_FOLD_COS``)."""

    cosines, first, second = _edge_neighbours(points, triangles)
    folded = cosines < _MAX_FOLD_COS
    return np.unique(np.concatenate([triangles[first[folded]].ravel(), triangles[second[folded]].ravel()]))


def _sharpest_fold(points: Floats, triangles: Ints) -> float:
    """The smallest cosine between the normals of two triangles sharing an edge: −1 is a surface folded flat
    back onto itself."""

    cosines, _, _ = _edge_neighbours(points, triangles)
    return float(cosines.min()) if cosines.size else 1.0


def _edge_neighbours(points: Floats, triangles: Ints) -> tuple[Floats, Ints, Ints]:
    """For each pair of triangles sharing an edge: the cosine between their unit normals, and the two."""

    a, b, c = points[triangles[:, 0]], points[triangles[:, 1]], points[triangles[:, 2]]
    normals = np.cross(b - a, c - a)
    lengths = np.linalg.norm(normals, axis=1)
    normals = normals / np.where(lengths > 0.0, lengths, 1.0)[:, None]
    edges = np.sort(triangles[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    owner = np.repeat(np.arange(len(triangles)), 3)
    order = np.lexsort((edges[:, 1], edges[:, 0]))
    edges, owner = edges[order], owner[order]
    shared = np.flatnonzero((edges[1:] == edges[:-1]).all(axis=1))
    first, second = owner[shared], owner[shared + 1]
    cosines: Floats = np.einsum("ij,ij->i", normals[first], normals[second])
    return cosines, first, second


def _enclosed_volume(points: Floats, triangles: Ints) -> float:
    """The volume a closed, outward-oriented triangle surface encloses (divergence theorem)."""

    a, b, c = points[triangles[:, 0]], points[triangles[:, 1]], points[triangles[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def _signed_volumes(x: Floats, cells: NDArray[np.integer]) -> Floats:
    a, b, c, d = (x[cells[:, k]] for k in range(4))
    return np.asarray(np.einsum("ij,ij->i", b - a, np.cross(c - a, d - a)) / 6.0, dtype=np.float64)


def _volume(x: Floats, cells: NDArray[np.integer]) -> float:
    a, b, c, d = (x[cells[:, k]] for k in range(4))
    return float(np.abs(np.einsum("ij,ij->i", b - a, np.cross(c - a, d - a))).sum() / 6.0)


def _restore_volume(points: Floats, cells: Ints, target: float) -> None:
    """Move the boundary nodes of the new mesh along their outward normals, in place, so its volume equals
    ``target`` (the old mesh's). Rebuilding a curved surface cuts its corners — a systematic inward bias of
    O(s²) per remesh that would otherwise accumulate over many remeshes; the offset
    ``δ = (V_target − V) / A`` is a small fraction of a cell, iterated until the volume is exact (a few passes)."""

    faces = np.concatenate([cells[:, [1, 2, 3]], cells[:, [0, 3, 2]], cells[:, [0, 1, 3]], cells[:, [0, 2, 1]]])
    keys = np.sort(faces, axis=1)
    _, first, counts = np.unique(keys, axis=0, return_index=True, return_counts=True)
    boundary = faces[first[counts == 1]]
    # orient each boundary face outward (away from its tetrahedron's centroid)
    owner = np.concatenate([np.arange(len(cells))] * 4)[first[counts == 1]]
    for _ in range(8):
        if abs(target - _volume(points, cells)) <= 1e-13 * target:
            return
        a, b, c = points[boundary[:, 0]], points[boundary[:, 1]], points[boundary[:, 2]]
        normal = np.cross(b - a, c - a)
        centroid = points[cells[owner]].mean(axis=1)
        flip = np.einsum("ij,ij->i", normal, (a + b + c) / 3.0 - centroid) < 0.0
        normal[flip] *= -1.0
        area = 0.5 * float(np.linalg.norm(normal, axis=1).sum())
        vertex_normal = np.zeros_like(points)
        for k in range(3):
            np.add.at(vertex_normal, boundary[:, k], normal)
        on_boundary = np.unique(boundary)
        vertex_normal[on_boundary] /= np.linalg.norm(vertex_normal[on_boundary], axis=1, keepdims=True)
        delta = (target - _volume(points, cells)) / area
        points[on_boundary] += delta * vertex_normal[on_boundary]


def outward_boundary(mesh: Mesh) -> tuple[Floats, Ints]:
    """The boundary of a tetrahedral mesh as ``(points, triangles)``, each triangle's normal pointing out
    of the mesh (away from its tetrahedron's fourth vertex)."""

    mesh.topology.create_connectivity(2, 3)
    facets = exterior_facet_indices(mesh.topology)
    triangles = np.asarray(entities_to_geometry(mesh, 2, facets), dtype=np.int64)
    facet_to_cell = mesh.topology.connectivity(2, 3)
    cells = np.asarray([facet_to_cell.links(f)[0] for f in facets.tolist()], dtype=np.int64)
    corners = np.asarray(mesh.geometry.dofmap)[cells]
    x = np.asarray(mesh.geometry.x, dtype=np.float64)
    opposite = np.array(
        [next(v for v in c if v not in t) for c, t in zip(corners.tolist(), triangles.tolist(), strict=True)]
    )
    a, b, c = x[triangles[:, 0]], x[triangles[:, 1]], x[triangles[:, 2]]
    inward = np.einsum("ij,ij->i", np.cross(b - a, c - a), x[opposite] - a) > 0.0
    triangles[inward] = triangles[inward][:, ::-1]
    used, local = np.unique(triangles, return_inverse=True)
    return x[used], local.reshape(-1, 3).astype(np.int64)


def snap_to_surface(query: Floats, points: Floats, triangles: Ints, candidates: int = 12) -> Floats:
    """Each ``query`` point moved to its closest point on the triangle surface ``(points, triangles)`` —
    exact point-triangle projection over the ``candidates`` triangles with the nearest centroids."""

    a, b, c = points[triangles[:, 0]], points[triangles[:, 1]], points[triangles[:, 2]]
    k = min(candidates, len(triangles))
    _, near = cKDTree((a + b + c) / 3.0).query(query, k=k)
    near = np.asarray(near).reshape(len(query), k)
    best = np.empty_like(query)
    best_distance = np.full(len(query), np.inf)
    for j in range(k):
        t = near[:, j]
        closest = _closest_on_triangles(query, a[t], b[t], c[t])
        distance = np.linalg.norm(closest - query, axis=1)
        better = distance < best_distance
        best[better], best_distance[better] = closest[better], distance[better]
    return best


def _closest_on_triangles(p: Floats, a: Floats, b: Floats, c: Floats) -> Floats:
    """The closest point on triangle (a, b, c) to p, row by row (Ericson, *Real-Time Collision Detection*
    §5.1.5, vectorized)."""

    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = np.einsum("ij,ij->i", ab, ap), np.einsum("ij,ij->i", ac, ap)
    bp = p - b
    d3, d4 = np.einsum("ij,ij->i", ab, bp), np.einsum("ij,ij->i", ac, bp)
    cp = p - c
    d5, d6 = np.einsum("ij,ij->i", ab, cp), np.einsum("ij,ij->i", ac, cp)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    with np.errstate(divide="ignore", invalid="ignore"):
        denom = 1.0 / (va + vb + vc)
        out = a + ab * (vb * denom)[:, None] + ac * (vc * denom)[:, None]  # the face interior
        t_ab = d1 / (d1 - d3)
        on_ab = (vc <= 0) & (d1 >= 0) & (d3 <= 0)
        out[on_ab] = (a + ab * t_ab[:, None])[on_ab]
        t_ac = d2 / (d2 - d6)
        on_ac = (vb <= 0) & (d2 >= 0) & (d6 <= 0)
        out[on_ac] = (a + ac * t_ac[:, None])[on_ac]
        t_bc = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        on_bc = (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0)
        out[on_bc] = (b + (c - b) * t_bc[:, None])[on_bc]
    at_a = (d1 <= 0) & (d2 <= 0)  # the vertices last: they override the edge tests at the corners
    at_b = (d3 >= 0) & (d4 <= d3)
    at_c = (d6 >= 0) & (d5 <= d6)
    out[at_a], out[at_b], out[at_c] = a[at_a], b[at_b], c[at_c]
    return np.asarray(out, dtype=np.float64)


def _signed_distance_grid(mesh: Mesh, points: Floats, triangles: Ints, spacing: float) -> LabelGrid:
    """The region as a label grid (1 inside, 0 outside) on a lattice padded around its bounding box, with
    the signed distance to its boundary as the indicators (``I_1 = −φ``, ``I_0 = φ``: their equality is the
    surface)."""

    lo = points.min(axis=0) - 3.0 * spacing
    counts = np.ceil((points.max(axis=0) + 3.0 * spacing - lo) / spacing).astype(np.int64) + 1
    axes = [lo[k] + spacing * np.arange(counts[k]) for k in range(3)]
    nodes = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)

    tree = dgeometry.bb_tree(mesh, mesh.topology.dim)
    colliding = dgeometry.compute_colliding_cells(mesh, dgeometry.compute_collisions_points(tree, nodes), nodes)
    inside = np.diff(np.asarray(colliding.offsets)) > 0

    # the distance to the surface, from a dense sampling of its triangles (spacing / 4 apart)
    samples = _sample_surface(points, triangles, spacing / 4.0)
    distance, _ = cKDTree(samples).query(nodes)
    phi = np.where(inside, -distance, distance).reshape(tuple(counts))
    labels = repair_pinches(inside.astype(np.int32).reshape(tuple(counts)))
    return LabelGrid(
        labels=labels,
        origin=(float(lo[0]), float(lo[1]), float(lo[2])),
        spacing=(spacing, spacing, spacing),
        indicators=(phi.astype(np.float32), (-phi).astype(np.float32)),
    )


def _sample_surface(points: Floats, triangles: Ints, gap: float) -> Floats:
    """Points covering the triangle surface at most ``gap`` apart (a barycentric lattice per triangle)."""

    a, b, c = points[triangles[:, 0]], points[triangles[:, 1]], points[triangles[:, 2]]
    edges = [np.linalg.norm(b - a, axis=1), np.linalg.norm(c - b, axis=1), np.linalg.norm(a - c, axis=1)]
    longest = np.max(np.stack(edges), axis=0)
    samples = [points]
    for n in np.unique(np.maximum(1, np.ceil(longest / gap)).astype(np.int64)):
        chosen = np.ceil(longest / gap).clip(min=1).astype(np.int64) == n
        i, j = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
        keep = i + j <= n
        u, v = (i[keep] / n)[:, None, None], (j[keep] / n)[:, None, None]
        samples.append((a[chosen] + u * (b[chosen] - a[chosen]) + v * (c[chosen] - a[chosen])).reshape(-1, 3))
    return np.concatenate(samples)


def _netgen_fill(points: Floats, triangles: Ints, h: float) -> tuple[Floats, Ints]:
    """Tetrahedralize the closed outward surface ``(points, triangles)`` directly with Netgen."""

    from vcell_fenics.backend.realize import netgen_fill_surface

    return netgen_fill_surface(points, triangles, h)
