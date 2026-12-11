"""SPIKE (ADR 028 increment 1, not for merge): the 3D partition's skeleton, its pre-checks, Netgen's refill in a
spawned child (decision 1.1 (b)), and the 3D membrane identity (decision 3 (a)). Timings of the last remesh are
kept in `LAST` for the spike's log."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
from collections.abc import Collection, Mapping
from pathlib import Path

import numpy as np
from dolfinx import fem
from dolfinx.mesh import entities_to_geometry
from mpi4py import MPI
from numpy.typing import NDArray
from scipy.sparse import coo_matrix, csr_matrix
from scipy.spatial import cKDTree

from vcell_fenics.backend.label_surfaces import LabelBoundary, element_measures
from vcell_fenics.backend.multi_compartment import MultiCompartmentGeometry, partition_geometry
from vcell_fenics.backend.partition_remesh import _ON_OLD, PartitionRemeshError, _check_total, _scale
from vcell_fenics.backend.realize import _FACE_NAMES_3D, _domains, _mesh_on_rank0, _tag_facets
from vcell_fenics.formalism.geometry_schema import GeometryDescription

Floats = NDArray[np.float64]
Ints = NDArray[np.int64]

LAST: dict[str, float] = {}
_MAX_FOLD_COS = -0.9  # remesh_3d's
_CHILD = Path(__file__).with_name("netgen_child.py")


class NetgenChildFailed(PartitionRemeshError):
    """The spawned Netgen process ended without a mesh (an abort, a signal, a failure)."""


def skeleton_3d(geometry: MultiCompartmentGeometry) -> LabelBoundary:
    """The parent's region-boundary and box triangles as a labelled 3D boundary from its own vertex array, each
    oriented so its normal points from `pairs[:, 0]` into `pairs[:, 1]` (apex test); box faces' outside is -1."""

    parent = geometry.parent_mesh
    tdim = parent.topology.dim
    assert tdim == 3
    parent.topology.create_connectivity(tdim - 1, tdim)
    facet_to_cell = parent.topology.connectivity(tdim - 1, tdim)
    cell_map = parent.topology.index_map(tdim)
    region = np.zeros(cell_map.size_local + cell_map.num_ghosts, dtype=np.int64)
    region[geometry.cell_tags.indices] = geometry.cell_tags.values
    x = np.asarray(parent.geometry.x, dtype=np.float64)
    n_facets = parent.topology.index_map(tdim - 1).size_local
    facets = np.arange(n_facets, dtype=np.int32)
    nodes = np.asarray(entities_to_geometry(parent, tdim - 1, facets), dtype=np.int64)
    cell_nodes = np.asarray(parent.geometry.dofmap, dtype=np.int64)
    offsets, links = np.asarray(facet_to_cell.offsets), np.asarray(facet_to_cell.array)
    count = offsets[1:] - offsets[:-1]
    first = links[offsets[:-1]]
    second = np.where(count == 2, links[np.minimum(offsets[:-1] + 1, len(links) - 1)], -1)
    region_first = region[first] - 1
    region_second = np.where(count == 2, region[np.maximum(second, 0)] - 1, -1)
    keep = (count == 1) | (region_first != region_second)
    nodes, first = nodes[keep].copy(), first[keep]
    region_first, region_second = region_first[keep], region_second[keep]
    a, b, c = x[nodes[:, 0]], x[nodes[:, 1]], x[nodes[:, 2]]
    normal = np.cross(b - a, c - a)
    centroid = x[cell_nodes[first]].mean(axis=1)
    into_first = np.einsum("ij,ij->i", normal, centroid - a) > 0.0
    nodes[into_first] = nodes[into_first][:, ::-1]
    used = np.unique(nodes)
    renumber = -np.ones(x.shape[0], dtype=np.int64)
    renumber[used] = np.arange(used.size)
    boundary = LabelBoundary(
        dim=3,
        points=np.ascontiguousarray(x[used]),
        elements=renumber[nodes],
        pairs=np.stack([region_first, region_second], axis=1).astype(np.int64),
    )
    corners = x[cell_nodes]
    e1, e2, e3 = (corners[:, k] - corners[:, 0] for k in (1, 2, 3))
    vol = np.abs(np.einsum("ij,ij->i", e1, np.cross(e2, e3))) / 6.0
    _check_orientation_3d(boundary, region[: len(vol)] - 1, vol)
    return boundary


def _check_orientation_3d(boundary: LabelBoundary, region_of_cell: Ints, cell_volume: Floats) -> None:
    """Each region's oriented boundary encloses exactly its cells' volume (divergence theorem)."""
    p, e = boundary.points, boundary.elements
    term = np.einsum("ij,ij->i", p[e[:, 0]], np.cross(p[e[:, 1]], p[e[:, 2]])) / 6.0
    for r in np.unique(region_of_cell):
        enclosed = float(term[boundary.pairs[:, 0] == r].sum() - term[boundary.pairs[:, 1] == r].sum())
        vol = float(cell_volume[region_of_cell == r].sum())
        if abs(enclosed - vol) > 1e-9 * max(vol, 1e-300) + 1e-12 * float(cell_volume.sum()):
            raise PartitionRemeshError(
                f"pre-check: the partition's 3D skeleton is inconsistent: region {int(r)} encloses {enclosed:.12g} "
                f"by its boundary but its cells cover {vol:.12g} (an inverted cell or a folded surface)"
            )


def precheck_3d(boundary: LabelBoundary, h: float) -> dict[str, float]:
    """The pre-checks before Netgen (decision 1.1): collapsed triangles, then folds per region pair. Raises
    PartitionRemeshError naming the first that fails; returns the measured values."""
    from vcell_fenics.backend.remesh_3d import _sharpest_fold

    area = element_measures(boundary.points, boundary.elements)
    out = {"min_area": float(area.min()), "fold_cos": 1.0}
    collapsed = int(np.count_nonzero(area < 1e-8 * h**2))
    if collapsed:
        raise PartitionRemeshError(f"pre-check: the moved skeleton has {collapsed} collapsed triangle(s)")
    # one orientation per surface: (a, b) and (b, a) triangles are the same surface, the latter flipped
    swap = boundary.pairs[:, 0] > boundary.pairs[:, 1]
    pairs = np.where(swap[:, None], boundary.pairs[:, ::-1], boundary.pairs)
    elements = np.where(swap[:, None], boundary.elements[:, ::-1], boundary.elements)
    for pair in np.unique(pairs, axis=0):
        chosen = (pairs == pair).all(axis=1)
        fold = _sharpest_fold(boundary.points, elements[chosen])
        out["fold_cos"] = min(out["fold_cos"], fold)
        if fold < _MAX_FOLD_COS:
            raise PartitionRemeshError(
                f"pre-check: the skeleton's surface between regions {pair.tolist()} folds back on itself "
                f"(neighbouring triangles' normals at cos {fold:.3f})"
            )
    return out


def refill_in_child(
    boundary: LabelBoundary, h: float, *, timeout: float = 3600.0
) -> tuple[Floats, Ints, NDArray[np.int32]]:
    """Netgen's fill of `boundary` in a spawned interpreter (decision 1.1 (b)): points, tetrahedra, region tag
    (region + 1) per tetrahedron. A failure (abort, signal, empty mesh) raises NetgenChildFailed with Netgen's
    last lines."""
    domains = _domains(boundary)
    domin = np.array([domains[s] if s >= 0 else 0 for s in boundary.pairs[:, 0].tolist()], dtype=np.int32)
    domout = np.array([domains[s] if s >= 0 else 0 for s in boundary.pairs[:, 1].tolist()], dtype=np.int32)
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("PMI_", "PMIX_", "HYDRA_", "MPIR_", "MPICH_", "OMPI_", "I_MPI_"))
    }
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="vcell-fenics-netgen-", dir=os.environ.get("TMPDIR")) as tmp:
        src, dst = Path(tmp) / "skeleton.npz", Path(tmp) / "mesh.npz"
        np.savez(
            src,
            points=boundary.points,
            elements=boundary.elements.astype(np.int32),
            domin=domin,
            domout=domout,
            h=np.float64(h),
        )
        t_write = time.perf_counter() - t0
        t1 = time.perf_counter()
        proc = subprocess.run(
            [sys.executable, str(_CHILD), str(src), str(dst)],
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        t_child = time.perf_counter() - t1
        LAST["child_rc"] = float(proc.returncode)
        if proc.returncode != 0 or not dst.exists():
            tail = "\n".join((proc.stdout + proc.stderr).strip().splitlines()[-4:])
            how = f"signal {-proc.returncode}" if proc.returncode < 0 else f"exit status {proc.returncode}"
            raise NetgenChildFailed(f"Netgen's fill ended with {how} and no mesh; its last lines:\n{tail}")
        t2 = time.perf_counter()
        data = np.load(dst)
        points, cells, domain = data["points"], data["cells"], data["domain"]
        t_import, t_fill = float(data["t_import"]), float(data["t_fill"])
        t_read = time.perf_counter() - t2
    region_of_domain = np.zeros(len(domains) + 1, dtype=np.int32)
    for r, d in domains.items():
        region_of_domain[d] = r + 1
    material = region_of_domain[domain]
    empty = sorted(set(region_of_domain[1:].tolist()) - set(np.unique(material).tolist()))
    if empty:
        raise NetgenChildFailed(f"Netgen left region(s) {[r - 1 for r in empty]} empty")
    LAST.update(
        child_total=t_child,
        child_import=t_import,
        netgen_fill=t_fill,
        child_other=t_child - t_fill - t_import,
        io_write=t_write,
        io_read=t_read,
        refill_tets=float(len(cells)),
    )
    return points, cells, material


def triangle_quality(x: Floats, tris: Ints) -> Floats:
    """`4√3·A / Σℓ²`, 1 for an equilateral triangle."""
    a, b, c = x[tris[:, 0]], x[tris[:, 1]], x[tris[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    l2 = np.sum((b - a) ** 2, 1) + np.sum((c - b) ** 2, 1) + np.sum((a - c) ** 2, 1)
    return np.asarray(4.0 * np.sqrt(3.0) * area / l2, dtype=np.float64)


def min_dihedral_degrees(x: Floats, cells: Ints) -> float:
    corners = x[cells]
    normals = []
    for face in ((1, 2, 3), (0, 2, 3), (0, 1, 3), (0, 1, 2)):
        a, b, c = (corners[:, k] for k in face)
        n = np.cross(b - a, c - a)
        normals.append(n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-300))
    cos = np.max(
        [np.abs(np.einsum("ij,ij->i", normals[i], normals[j])) for i in range(4) for j in range(i + 1, 4)], axis=0
    )
    return float(np.degrees(np.arccos(np.clip(cos.max(), -1.0, 1.0))))


def remesh_partition_3d(
    geometry: MultiCompartmentGeometry,
    description: GeometryDescription,
    *,
    h: float,
    compartments: Collection[str] | None = None,
    comm: MPI.Comm = MPI.COMM_WORLD,
) -> MultiCompartmentGeometry:
    """SPIKE: the 3D refill (decision 1 (a)); serial (the rank-0 gather of the skeleton is not done here)."""
    LAST.clear()
    t0 = time.perf_counter()
    boundary = skeleton_3d(geometry)
    LAST["skeleton"] = time.perf_counter() - t0
    LAST["skeleton_triangles"] = float(len(boundary.elements))
    inner = (boundary.pairs >= 0).all(axis=1)
    if inner.any():
        q = triangle_quality(boundary.points, boundary.elements[inner])
        LAST["membrane_quality_min"] = float(q.min())
        mt = boundary.elements[inner]
        el = np.concatenate([np.linalg.norm(boundary.points[mt[:, k]] - boundary.points[mt[:, (k + 1) % 3]], axis=1) for k in range(3)])
        LAST["membrane_edge_max"], LAST["membrane_edge_min"] = float(el.max()), float(el.min())
        used = np.unique(boundary.elements[inner])
        r = np.linalg.norm(boundary.points[used, :2], axis=1)
        LAST["membrane_rxy_max"] = float(r.max())
    t0 = time.perf_counter()
    checks = precheck_3d(boundary, h)
    LAST["precheck"] = time.perf_counter() - t0
    LAST["fold_cos"] = checks["fold_cos"]
    arrays: dict[str, np.ndarray] = {}

    def build() -> tuple[Floats, Ints, NDArray[np.int32]]:
        p, c, m = refill_in_child(boundary, h)
        arrays["p"], arrays["c"] = p, c
        return p, c, m

    t0 = time.perf_counter()
    parent, material = _mesh_on_rank0(comm, build, cell="tetrahedron", gdim=3)
    LAST["refill_and_create_mesh"] = time.perf_counter() - t0
    if comm.rank == 0:
        LAST["fresh_min_dihedral"] = min_dihedral_degrees(arrays["p"], arrays["c"])
    t0 = time.perf_counter()
    cell_values = np.zeros(material.indices.size, dtype=np.int32)
    cell_values[material.indices] = material.values
    origin = tuple(float(description.origin[i]) for i in range(3))
    extent = tuple(float(description.extent[i]) for i in range(3))
    tagging = _tag_facets(parent, description, cell_values, origin=origin, extent=extent)
    kept = list(geometry.compartments) if compartments is None else compartments
    new = partition_geometry(description, parent, tagging, _FACE_NAMES_3D, h=h, compartments=kept, comm=comm)
    LAST["tag_and_submeshes"] = time.perf_counter() - t0
    if comm.size == 1:
        new_skel = skeleton_3d(new)
        LAST["added_surface_points"] = float(len(new_skel.points) - len(boundary.points))
        LAST["new_skeleton_triangles"] = float(len(new_skel.elements))
    return new


def _tri_mass(x: Floats, tris: Ints) -> csr_matrix:
    area = 0.5 * np.linalg.norm(np.cross(x[tris[:, 1]] - x[tris[:, 0]], x[tris[:, 2]] - x[tris[:, 0]]), axis=1)
    local = (np.ones((3, 3)) + np.eye(3)) / 12.0
    rows = np.repeat(tris, 3, axis=1).ravel()
    cols = np.tile(tris, (1, 3)).ravel()
    return coo_matrix(((area[:, None, None] * local).ravel(), (rows, cols)), shape=(len(x), len(x))).tocsr()


def transfer_membrane_3d(fields: Mapping[str, fem.Function], V_new: fem.FunctionSpace) -> dict[str, fem.Function]:
    """SPIKE (decision 3 (a)): identity by coordinate; every new node must match an old one (else a named stop)."""
    if not fields:
        return {}
    V_old = next(iter(fields.values())).function_space
    old_x = np.asarray(V_old.tabulate_dof_coordinates(), dtype=np.float64)
    new_x = np.asarray(V_new.tabulate_dof_coordinates(), dtype=np.float64)
    scale = float(np.ptp(np.vstack([old_x, new_x]), axis=0).max()) or 1.0
    distance, twin = cKDTree(old_x).query(new_x)
    LAST["membrane_match_max"] = float(distance.max()) if distance.size else 0.0
    if distance.size and distance.max() > _ON_OLD * scale:
        raise PartitionRemeshError(
            f"a remeshed membrane node lies {distance.max():.3g} from every old node: the refill added a surface "
            "point (ADR 028 decision 3 (a)'s named stop)"
        )
    old_mass = _tri_mass(old_x, np.asarray(V_old.dofmap.list, dtype=np.int64))
    new_mass = _tri_mass(new_x, np.asarray(V_new.dofmap.list, dtype=np.int64))
    out: dict[str, fem.Function] = {}
    for name, u in fields.items():
        c_old = np.asarray(u.x.array, dtype=np.float64)
        c_new = c_old[twin]
        before, after = _scale(old_mass, c_old), _scale(new_mass, c_new)
        _check_total(name, before, after)
        LAST[f"total_rel:{name}"] = abs(after[0] - before[0]) / max(before[1], 1e-300)
        v = fem.Function(V_new, name=u.name)
        v.x.array[:] = c_new
        out[name] = v
    return out
