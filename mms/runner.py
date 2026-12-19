"""Method-of-Manufactured-Solutions runner for vcell-fenics (dev env).

Runs a persistent MMS *case* (`mms/cases/*.yaml`) — a math description whose `source` is the manufactured
forcing that makes a chosen exact solution `u*(x,t)` the true solution — through the vcell-fenics solvers,
and reports the **true L2/L∞ error vs `u*`** and the **h-convergence order**. A case that fails to hit its
theoretical order (or whose error does not shrink under refinement) exposes a *correctness* defect that
conservation checks are blind to.

The same case files are consumed by the fvsolver / mbsolver runners (`runner_fv.py`, `runner_mb.py`, in
`../pyvcell/.venv`) — one manufactured model, three solvers, each checked against the same known `u*`.

    .pixi/envs/dev/bin/python mms/runner.py mms/cases/<case>.yaml
    .pixi/envs/dev/bin/python mms/runner.py --all
"""

from __future__ import annotations

import math
import re
import sys
import time
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import ufl
import yaml
from dolfinx import fem
from dolfinx.mesh import (
    Mesh,
    compute_midpoints,
    create_submesh,
    create_unit_square,
    entities_to_geometry,
    exterior_facet_indices,
    meshtags,
    refine,
)
from mpi4py import MPI
from numpy.typing import NDArray

from vcell_fenics.backend import (
    assemble,
    assemble_interface_coupled,
    assemble_unknown_motion,
    integrate_interface_coupled,
    make_disk_geometry,
    make_disk_membrane_geometry,
    make_nested_disk_geometry,
    make_structured_box_geometry,
)
from vcell_fenics.backend.geometry import BoundaryGeometry, Geometry, InterfaceCoupledGeometry, SubdomainGeometry
from vcell_fenics.backend.multi_compartment import (
    MultiCompartmentGeometry,
    integrate_multi_compartment,
    partition_geometry,
    realize_multi_compartment,
)
from vcell_fenics.backend.reaction_diffusion import (
    integrate_discrete_problem,
    integrate_discrete_problem_moving,
)
from vcell_fenics.backend.realize import _FACE_NAMES_2D, _FACE_NAMES_3D, _FACE_TAG_BASE, _Tagging, realize
from vcell_fenics.formalism import load_yaml
from vcell_fenics.formalism.geometry_schema import GeometryDescription, SubVolume, SurfaceClass

_CASES = Path(__file__).parent / "cases"
# The namespace an exact-solution expression is evaluated in (numpy, coords x/y/z, time t).
_EXACT_NS = {"np": np, "sin": np.sin, "cos": np.cos, "exp": np.exp, "pi": np.pi, "sqrt": np.sqrt, "tanh": np.tanh}


def _eval_exact(expr: str, coords: np.ndarray, t: float) -> np.ndarray:
    x, y = coords[:, 0], coords[:, 1]
    z = coords[:, 2] if coords.shape[1] > 2 else np.zeros_like(x)
    return np.asarray(eval(expr, {"__builtins__": {}}, {**_EXACT_NS, "x": x, "y": y, "z": z, "t": t}), dtype=float)


def _geometry(case: dict[str, Any], h: float):  # type: ignore[no-untyped-def]
    g = case["geometry"]
    name = yaml.safe_load(case["math"])["math_description"]["geometry"]  # must match the math's `geometry:`
    if g["kind"] == "disk":
        return make_disk_geometry(
            name, volume_subdomain=g["volume_subdomain"], boundary=g.get("boundary"), radius=g["radius"], h=h
        )
    if g["kind"] == "disk_membrane":
        return make_disk_membrane_geometry(name, surface_subdomain=g["surface_subdomain"], radius=g["radius"], h=h)
    if g["kind"] == "nested_disk":
        # A NESTABLE, curvature-preserving disk (uniformly refine one coarse mesh, snap the boundary to the
        # circle) — for a clean spatial order on a CURVED domain, where the independently re-meshed `disk`
        # floors the P1 order on mesh-topology noise (the time-error-free MOL path reads that floor). `h` must
        # be `base_h / 2^k`, so the case's resolutions_h are [base_h, base_h/2, base_h/4].
        return make_nested_disk_geometry(
            name,
            volume_subdomain=g["volume_subdomain"],
            boundary=g.get("boundary"),
            radius=g.get("radius", 1.0),
            h=h,
            base_h=g.get("base_h", max(case["resolutions_h"])),
        )
    if g["kind"] == "structured_box":
        # A NESTABLE, straight-boundary rectangle (halving h bisects every cell) — the rigorous O(h²)
        # spatial-order domain, with no curved-boundary approximation error (paired with `nested_disk`, which
        # is curved but P1-capped at ~O(h^1.5); the two separate a real order regression from that cap).
        return make_structured_box_geometry(
            name,
            volume_subdomain=g["volume_subdomain"],
            boundary=g.get("boundary"),
            extent=tuple(g.get("extent", [1.0, 1.0])),
            origin=tuple(g.get("origin", [0.0, 0.0])),
            h=h,
        )
    if g["kind"] == "box":
        # a plain box mesh (one analytic "1.0" subvolume = the whole bounding box); the same box fvsolver
        # meshes, so one case runs through both. z is a unit slab for 2D (matches the FV author).
        ext, org = g["extent"], g.get("origin", [0.0, 0.0])
        desc = GeometryDescription(
            name=name,
            dim=2,
            extent=(ext[0], ext[1], 1.0),
            origin=(org[0], org[1], 0.0),
            subvolumes=(SubVolume(name=g["volume_subdomain"], type="analytic", expression="1.0"),),
        )
        return realize(desc, h=h)
    if g["kind"] == "box3d":
        return _box3d(g, name, h)
    if g["kind"] == "ball":
        # A ball through the runner's own realization (`realize`, the 3D analytic route): the sphere marched,
        # re-meshed by Netgen inside the box, its membrane vertices projected onto the exact sphere. Netgen meshes
        # each h independently, so the levels are NOT nested: the sweep refines genuinely (the membrane's node
        # count grows as h⁻², no node floor) but carries mesh-to-mesh noise, so a ball case sweeps four levels.
        # The single-mesh assembler holds a Dirichlet only on a domain's exterior, so the geometry is the ball's
        # own cells of that partition, its exterior (the projected sphere) named by the case's `boundary`.
        # With `base_h` the levels are NESTED (`_refine_levels`): the ball realized once at base_h, then uniformly
        # refined, its new sphere nodes snapped onto the sphere. Netgen's 3D volume fill is graded (no maxh): the
        # interior cells are 2–4× h and do not shrink with it (median edge 0.41 / 0.35 / 0.29 / 0.17 at h = 0.2 /
        # 0.14 / 0.1 / 0.07, measured), the bulk-disk trap in 3D, so a re-meshed sweep does not measure the order.
        inside = g["volume_subdomain"]
        desc = _ball_in_box(g, name, inside=inside, outside=g["outside"], membrane=g["boundary"])
        if "base_h" in g:
            ball = realize(desc, h=float(g["base_h"])).subdomains[inside].mesh
            for _ in range(_refine_levels(g, h)):
                ball = _refine(ball)[0]
                _snap_to_sphere(ball, float(g["radius"]), _facet_vertices(ball, _exterior_facets(ball)))
        else:
            ball = realize(desc, h=h).subdomains[inside].mesh
        ball.topology.create_connectivity(ball.topology.dim - 1, ball.topology.dim)
        sphere = BoundaryGeometry(subdomains=(inside,), facets=exterior_facet_indices(ball.topology), exterior=True)
        return Geometry(
            name=name,
            subdomains={inside: SubdomainGeometry(mesh=ball, kind="volume")},
            boundaries={g["boundary"]: sphere},
        )
    raise NotImplementedError(f"geometry kind {g['kind']!r} not supported by the dev runner yet")


def _refine_levels(g: dict[str, Any], h: float) -> int:
    """The number of uniform refinements from `base_h` to `h` (h must be base_h / 2^k)."""
    k = round(math.log2(float(g["base_h"]) / h))
    if not math.isclose(float(g["base_h"]) / 2**k, h, rel_tol=1e-9):
        raise ValueError(f"nested geometry: h = {h} is not base_h / 2^k (base_h = {g['base_h']})")
    return k


def _refine(mesh: Mesh) -> tuple[Mesh, NDArray[np.int32], NDArray[np.int8]]:
    """One uniform (red) refinement: every edge bisected, so the coarse nodes are a subset of the fine ones."""
    if MPI.COMM_WORLD.size > 1:
        raise RuntimeError("the nested 3D geometries snap rank by rank: run them on one process")
    mesh.topology.create_entities(1)
    return refine(mesh)


def _exterior_facets(mesh: Mesh) -> NDArray[np.int32]:
    mesh.topology.create_connectivity(mesh.topology.dim - 1, mesh.topology.dim)
    facets: NDArray[np.int32] = exterior_facet_indices(mesh.topology)
    return facets


def _facet_vertices(mesh: Mesh, facets: NDArray[np.int32]) -> NDArray[np.int32]:
    """The geometry nodes of `facets`."""
    nodes: NDArray[np.int32] = np.unique(entities_to_geometry(mesh, mesh.topology.dim - 1, facets).ravel())
    return nodes


def _snap_to_sphere(mesh: Mesh, radius: float, nodes: NDArray[np.int32]) -> None:
    """Move the geometry `nodes` radially onto the sphere of `radius` (in place). After a red refinement the new
    nodes of the sphere's triangulation sit on its flat faces, inside the sphere by O(h²); snapping them keeps the
    triangulation inscribed in the sphere at every level (the 3D `nested_disk`)."""
    x = mesh.geometry.x
    x[nodes] *= radius / np.linalg.norm(x[nodes], axis=1)[:, None]


def _box3d(g: dict[str, Any], name: str, h: float) -> Geometry:
    """A 3D box through the runner's own realization: a one-subvolume 3D geometry is realized as a STRUCTURED
    tetrahedral box (`create_box`, round(extent/h) cells per side), so halving h doubles every count: a uniform
    sweep with no curved-boundary error (the 3D `structured_box`). The six named faces are also registered
    together under the case's `boundary`, so one boundary condition can hold u* on all of them."""
    ext, org = g["extent"], g.get("origin", [0.0, 0.0, 0.0])
    desc = GeometryDescription(
        name=name,
        dim=3,
        extent=(ext[0], ext[1], ext[2]),
        origin=(org[0], org[1], org[2]),
        subvolumes=(SubVolume(name=g["volume_subdomain"], type="analytic", expression="1.0"),),
    )
    geometry = realize(desc, h=h)
    if "boundary" in g:
        faces = np.unique(np.concatenate([b.facets for b in geometry.boundaries.values()])).astype(np.int32)
        boundary = BoundaryGeometry(subdomains=(g["volume_subdomain"],), facets=faces, exterior=True)
        geometry = replace(geometry, boundaries={**geometry.boundaries, g["boundary"]: boundary})
    return geometry


def _ball_in_box(g: dict[str, Any], name: str, *, inside: str, outside: str, membrane: str) -> GeometryDescription:
    """A ball of `radius` centred at the origin, in a box (`extent`, by default a margin of 0.2 around the ball)
    with the ball's surface a membrane between the two subvolumes."""
    radius = float(g["radius"])
    ext = g.get("extent", [2 * radius + 0.4] * 3)
    org = g.get("origin", [-e / 2 for e in ext])
    return GeometryDescription(
        name=name,
        dim=3,
        extent=(ext[0], ext[1], ext[2]),
        origin=(org[0], org[1], org[2]),
        subvolumes=(
            SubVolume(
                name=inside, type="analytic", expression=f"geom.x[0]**2 + geom.x[1]**2 + geom.x[2]**2 < {radius**2}"
            ),
            SubVolume(name=outside, type="analytic", expression="1.0"),
        ),
        surfaces=(SurfaceClass(name=membrane, inside=inside, outside=outside),),
    )


def _error(dp, exact_expr: str, t: float) -> tuple[float, float]:  # type: ignore[no-untyped-def]
    coords = dp.V.tabulate_dof_coordinates()
    u_star = _eval_exact(exact_expr, coords, t)
    e = np.abs(dp.unknown.x.array - u_star)
    # mass-weighted L2 over the (possibly moved) domain, plus nodal L∞
    l2 = math.sqrt(float(fem.assemble_scalar(fem.form((dp.unknown - _as_fn(dp, u_star)) ** 2 * ufl.dx)).real))
    return float(e.max()), l2


def _as_fn(dp, values: np.ndarray):  # type: ignore[no-untyped-def]
    f = fem.Function(dp.V)
    f.x.array[:] = values
    return f


def _has_motion(case: dict[str, Any]) -> bool:
    subs = yaml.safe_load(case["math"])["math_description"].get("subdomains", [])
    return any("motion" in s for s in subs)


def _dt_for(case: dict[str, Any], h: float) -> float:
    """The time step at resolution `h`. A moving (ALE) or time-dependent case is FIRST-order in dt (backward
    Euler + strided motion), so measuring the O(h²) spatial order requires refining dt WITH h — otherwise the
    O(dt) temporal floor dominates and the h-order collapses to ~0 (a measurement artifact, not a defect).
    `dt_rule` ("0.5*h**2") overrides; else moving cases default to dt ∝ h², static cases to a fixed `dt`."""
    if "dt_rule" in case:
        return float(eval(case["dt_rule"], {"__builtins__": {}}, {"h": h}))
    time_dependent = any(re.search(r"\bt\b", expr) for expr in case["exact"].values())
    if _has_motion(case) or time_dependent:
        return 0.5 * h * h  # first-order in dt ⇒ refine dt with h to expose the O(h²) spatial order
    return float(case.get("dt", 0.01))


def _run_fenics(case: dict[str, Any], solver: str, h: float) -> tuple[float, float]:
    harness = case.get("harness", "bulk")
    if harness == "coupled":
        return _run_coupled(case, solver, h)
    if harness == "unknown_motion":
        return _run_unknown_motion(case, solver, h)
    if harness == "member_transport":
        return _run_member_transport(case, solver, h)
    if harness == "multi_compartment":
        return _run_multi_compartment(case, solver, h)
    if harness == "force_balance":
        return _run_force_balance(case, solver, h)
    geom = _geometry(case, h)
    var = next(iter(case["exact"]))
    dt = _dt_for(case, h)
    t_final = case["t_final"]
    dp = assemble(load_yaml(case["math"]), geom, dt=dt)
    if solver == "fenics-mol":
        # MOL: strided ALE on a moving subdomain, fixed-domain TS otherwise (static-mesh cases). The strided
        # motion is O(interval), so refine the stride with h too (interval = dt) to see the spatial order.
        # An MMS case measures the SPATIAL order, so both of the adaptive-BDF integrator's temporal error
        # sources must be pushed below the spatial error at fine h. Two per-case knobs do that (defaults =
        # the integrator's own; tighten per-case, not globally, so the slower run stays confined):
        #   `mol_rtol` — the adaptive relative tolerance, which bounds the CONTROLLED time error. Its default
        #     1e-6 is too loose at fine h (the `static_reaction_box` case floors at ~1.2 under 1e-6, recovers
        #     to ~1.9 under 1e-9).
        #   `mol_dt_initial` — the startup step. BDF cold-starts at order 1 (backward Euler) and the adaptive
        #     controller CANNOT see that first step's truncation error (no history), so it is an rtol-INDEPENDENT
        #     bias ≈ the startup step. The integrator's default t_final/1e4 is small enough on the box but not on
        #     the finer curved disk, where `static_reaction_disk` floors at 0.65 until the startup is dropped to
        #     ~t_final/1e6 (then order ~1.7). The disk needs BOTH knobs; the box needs only rtol.
        mol_rtol = float(case.get("mol_rtol", 1.0e-6))
        mol_dt_initial = float(case["mol_dt_initial"]) if "mol_dt_initial" in case else None
        if dp.motion_velocity is not None:
            integrate_discrete_problem_moving(
                dp,
                t_final=t_final,
                motion_steps=max(20, round(t_final / dt)),
                rtol=mol_rtol,
                dt_initial=mol_dt_initial,
            )
        else:
            integrate_discrete_problem(dp, t_final=t_final, rtol=mol_rtol, dt_initial=mol_dt_initial)
        return _error(dp, case["exact"][var], t_final)
    # fenics-be: the step's end time first, as every driver sets it (`DiscreteProblem.step`'s precondition): on a
    # moving mesh the step reads the front at tⁿ and t^{n+½} from it, its forms at t^{n+½}, and refreshes the
    # Dirichlet g(x, tⁿ⁺¹) on the moved boundary itself (ADR 027 decisions 1 and 3)
    for n in range(round(t_final / dt)):
        dp.set_time((n + 1) * dt)
        dp.step()
    return _error(dp, case["exact"][var], t_final)


def _split_box_two_bulk(case: dict[str, Any], h: float) -> InterfaceCoupledGeometry:
    """A nested, structured two-bulk geometry for the `coupled` harness: the unit square split at x = 0.5
    into `inner` (left) / `outer` (right) compartments meeting at a straight `membrane`, with n = round(1/h)
    cells per side. Structured-and-nested (doubling n bisects every cell) so the interface-coupled spatial
    order is not swamped by mesh-topology noise — the disk-in-annulus re-meshes independently at each h and
    flattens the coupled order to ~0.65 (the reason the pytest coupled convergence tests use this fixture)."""
    g = case["geometry"]
    inner, outer, membrane, outer_wall = g["inner"], g["outer"], g["membrane"], g["wall"]
    parent, cell_tags, membrane_facets = _split_unit_square(h)
    inner_tag, outer_tag = 1, 2
    tdim = parent.topology.dim
    cell_values = np.zeros(parent.topology.index_map(tdim).size_local, dtype=np.int32)
    cell_values[cell_tags.indices] = cell_tags.values
    f2c = parent.topology.connectivity(tdim - 1, tdim)
    # the reservoir wall is the outer compartment's exterior (a Dirichlet may hold u* there)
    wall_facets = np.array(
        [f for f in exterior_facet_indices(parent.topology) if cell_values[f2c.links(f)[0]] == outer_tag],
        dtype=np.int32,
    )
    interface_tag, wall_tag = 100, 300
    idx = np.concatenate([membrane_facets, wall_facets]).astype(np.int32)
    val = np.concatenate(
        [np.full(membrane_facets.size, interface_tag, np.int32), np.full(wall_facets.size, wall_tag, np.int32)]
    )
    order = np.argsort(idx)
    facet_tags = meshtags(parent, tdim - 1, idx[order], val[order])

    inner_mesh, inner_emap, *_ = create_submesh(parent, tdim, cell_tags.find(inner_tag))
    outer_mesh, outer_emap, *_ = create_submesh(parent, tdim, cell_tags.find(outer_tag))
    membrane_mesh, membrane_emap, *_ = create_submesh(parent, tdim - 1, membrane_facets)
    return InterfaceCoupledGeometry(
        name=yaml.safe_load(case["math"])["math_description"]["geometry"],
        inner_subdomain=inner,
        outer_subdomain=outer,
        membrane_subdomain=membrane,
        inner_mesh=inner_mesh,
        outer_mesh=outer_mesh,
        membrane_mesh=membrane_mesh,
        inner_entity_map=inner_emap,
        outer_entity_map=outer_emap,
        membrane_entity_map=membrane_emap,
        parent_mesh=parent,
        cell_tags=cell_tags,
        facet_tags=facet_tags,
        inner_region_tag=inner_tag,
        outer_region_tag=outer_tag,
        interface=membrane,
        interface_tag=interface_tag,
        outer=outer_wall,
        outer_tag=wall_tag,
    )


def _split_unit_square(h: float):  # type: ignore[no-untyped-def]
    """The unit square, n = round(1/h) cells per side (structured, nested under halving h), its cells tagged 1
    (x < 0.5) and 2 (x > 0.5), and the facets between the two halves (the membrane). Shared by the older
    two-compartment geometry and the multi-compartment one."""
    n = max(2, round(1.0 / h))
    parent = create_unit_square(MPI.COMM_WORLD, n, n)
    tdim = parent.topology.dim
    ncells = parent.topology.index_map(tdim).size_local
    midpoints = compute_midpoints(parent, tdim, np.arange(ncells, dtype=np.int32))
    cell_values = np.where(midpoints[:, 0] < 0.5, 1, 2).astype(np.int32)
    cell_tags = meshtags(parent, tdim, np.arange(ncells, dtype=np.int32), cell_values)
    parent.topology.create_connectivity(tdim - 1, tdim)
    f2c = parent.topology.connectivity(tdim - 1, tdim)
    membrane_facets = np.array(
        [
            f
            for f in range(parent.topology.index_map(tdim - 1).size_local)
            if len(cells := f2c.links(f)) == 2 and cell_values[cells[0]] != cell_values[cells[1]]
        ],
        dtype=np.int32,
    )
    return parent, cell_tags, membrane_facets


def _split_box_multi_compartment(case: dict[str, Any], h: float) -> MultiCompartmentGeometry:
    """The same nested split unit square as `_split_box_two_bulk`, as the multi-compartment solver's geometry: its
    region and membrane tags, and each box face's facets under the realization's face tags, handed to
    `partition_geometry` (the realization's own tail, which splits each face by compartment and makes the
    submeshes). Only the mesh differs from what `realize_multi_compartment` would make: structured and nested,
    so the order is not swamped by re-meshing noise."""
    g = case["geometry"]
    name = yaml.safe_load(case["math"])["math_description"]["geometry"]
    if MPI.COMM_WORLD.size > 1:
        raise RuntimeError("the split-box multi-compartment geometry is tagged rank by rank: run it on one process")
    parent, cell_tags, membrane_facets = _split_unit_square(h)
    membrane_tag = 100
    tagging = _Tagging(
        cell_tags=cell_tags,
        facet_tags=_partition_facet_tags(parent, membrane_facets, membrane_tag, (0.0, 0.0), (1.0, 1.0)),
        region_tags={g["inner"]: 1, g["outer"]: 2},
        surface_tags={g["membrane"]: membrane_tag},
        face_regions={},
    )
    desc = GeometryDescription(
        name=name,
        dim=2,
        extent=(1.0, 1.0, 1.0),
        origin=(0.0, 0.0, 0.0),
        subvolumes=(
            SubVolume(name=g["inner"], type="analytic", expression="geom.x[0] < 0.5"),
            SubVolume(name=g["outer"], type="analytic", expression="1.0"),
        ),
        surfaces=(SurfaceClass(name=g["membrane"], inside=g["inner"], outside=g["outer"]),),
    )
    return partition_geometry(desc, parent, tagging, _FACE_NAMES_2D, h=h)


def _partition_facet_tags(parent, membrane_facets, membrane_tag: int, origin, extent):  # type: ignore[no-untyped-def]
    """The facet tags the realization hands `partition_geometry`: the membrane's facets under its tag and each box
    face's exterior facets under the realization's face tag (x_minus, x_plus, y_minus, … = _FACE_TAG_BASE + i)."""
    tdim = parent.topology.dim
    parent.topology.create_connectivity(tdim - 1, tdim)
    exterior = exterior_facet_indices(parent.topology)
    midpoints = compute_midpoints(parent, tdim - 1, exterior)
    indices, values = [membrane_facets], [np.full(membrane_facets.size, membrane_tag, np.int32)]
    for axis in range(tdim):
        for side in range(2):
            plane = origin[axis] + side * extent[axis]
            on_face = exterior[np.isclose(midpoints[:, axis], plane)]
            indices.append(on_face)
            values.append(np.full(on_face.size, _FACE_TAG_BASE + 2 * axis + side, np.int32))
    idx, val = np.concatenate(indices).astype(np.int32), np.concatenate(values)
    order = np.argsort(idx)
    return meshtags(parent, tdim - 1, idx[order], val[order])


def _interface_facets(mesh, region_of_cell: np.ndarray) -> np.ndarray:  # type: ignore[no-untyped-def]
    """The facets between two cells of different regions."""
    tdim = mesh.topology.dim
    mesh.topology.create_connectivity(tdim - 1, tdim)
    f2c = mesh.topology.connectivity(tdim - 1, tdim)
    offsets, links = np.asarray(f2c.offsets), np.asarray(f2c.array)
    nfacets = mesh.topology.index_map(tdim - 1).size_local
    two = np.flatnonzero(np.diff(offsets)[:nfacets] == 2)
    first, second = region_of_cell[links[offsets[two]]], region_of_cell[links[offsets[two] + 1]]
    facets: NDArray[np.int32] = two[first != second].astype(np.int32)
    return facets


def _nested_ball_in_box(g: dict[str, Any], desc: GeometryDescription, h: float) -> MultiCompartmentGeometry:
    """A ball in a box with NESTED levels: `realize_multi_compartment` at `base_h` (the runner's realization), then
    the whole partition uniformly refined `k` times (h = base_h / 2^k), each child cell keeping its parent's region,
    the membrane's new nodes snapped onto the sphere, and the result handed back to the realization's own tail
    (`partition_geometry`). Netgen's graded volume fill does not refine with h (see the `ball` geometry), so a
    re-meshed sweep would not measure the spatial order."""
    base = realize_multi_compartment(desc, h=float(g["base_h"]))
    membrane = g["membrane"]
    parent = base.parent_mesh
    tdim = parent.topology.dim
    region = np.zeros(parent.topology.index_map(tdim).size_local, dtype=np.int32)
    region[base.cell_tags.indices] = base.cell_tags.values
    for _ in range(_refine_levels(g, h)):
        parent, parent_cell, _ = _refine(parent)
        # `parent_cell` is indexed by the child mesh's cells in their order BEFORE the mesh constructor reordered
        # them (DOLFINx 0.10): read it through the child's original cell index (checked: each child's region
        # volume equals its parent's before the snap)
        region = region[parent_cell[np.asarray(parent.topology.original_cell_index)]]
        _snap_to_sphere(parent, float(g["radius"]), _facet_vertices(parent, _interface_facets(parent, region)))
    cells = np.arange(region.size, dtype=np.int32)
    membrane_tag = base.membranes[membrane].facet_tag
    tagging = _Tagging(
        cell_tags=meshtags(parent, tdim, cells, region),
        facet_tags=_partition_facet_tags(
            parent, _interface_facets(parent, region), membrane_tag, desc.origin, desc.extent
        ),
        region_tags=dict(base.region_tags),
        surface_tags={membrane: membrane_tag},
        face_regions={},
        route=base.route or "csg",
    )
    return partition_geometry(desc, parent, tagging, _FACE_NAMES_3D, h=h)


def _run_multi_compartment(case: dict[str, Any], solver: str, h: float) -> tuple[float, float]:
    """The runner's fixed-domain path for anything spanning two or more subdomains: `integrate_multi_compartment`
    (method of lines, adaptive BDF), the solver the CLI routes multi-compartment models to. Every variable named in
    the case's `exact` (bulk or membrane species) is checked; the combined error is the largest L∞ and the root of
    the summed squared L2s. Geometry: `split_box_two_bulk` (2D, nested structured) or `ball_in_box` (3D, realized
    by `realize_multi_compartment`: the sphere re-meshed by Netgen at each h, its membrane on the exact sphere)."""
    if solver != "fenics-mol":
        raise ValueError(f"the multi_compartment harness runs by the method of lines, not {solver!r}")
    g = case["geometry"]
    name = yaml.safe_load(case["math"])["math_description"]["geometry"]
    if g["kind"] == "split_box_two_bulk":
        geometry = _split_box_multi_compartment(case, h)
    elif g["kind"] == "ball_in_box":
        desc = _ball_in_box(g, name, inside=g["inner"], outside=g["outer"], membrane=g["membrane"])
        geometry = _nested_ball_in_box(g, desc, h) if "base_h" in g else realize_multi_compartment(desc, h=h)
    else:
        raise NotImplementedError(f"geometry kind {g['kind']!r} not supported by the multi_compartment harness")
    t_final = float(case["t_final"])
    rtol = float(case.get("mol_rtol", 1.0e-9))
    result = integrate_multi_compartment(
        load_yaml(case["math"]),
        geometry,
        t_final=t_final,
        rtol=rtol,
        atol=rtol * 1e-2,
        dt_initial=float(case["mol_dt_initial"]) if "mol_dt_initial" in case else None,
    )
    linf, l2_sq, parts = 0.0, 0.0, []
    for var, expr in case["exact"].items():
        li, l2s = _field_error(result.fields[var], expr, t_final)
        linf, l2_sq = max(linf, li), l2_sq + l2s
        parts.append(f"{var}: L∞ {li:.2e} L2 {math.sqrt(l2s):.2e}")
    print(f"    h={h}: " + "; ".join(parts), flush=True)
    return linf, math.sqrt(l2_sq)


def _field_error(fn, exact_expr: str, t: float) -> tuple[float, float]:  # type: ignore[no-untyped-def]
    """(L∞, L2²) of a solution Function vs its exact expression at time `t`, on the field's own mesh (used per
    compartment by the coupled harness). The L2 is returned squared so callers can sum across fields."""
    coords = fn.function_space.tabulate_dof_coordinates()
    u_star = _eval_exact(exact_expr, coords, t)
    exact = fem.Function(fn.function_space)
    exact.x.array[: u_star.shape[0]] = u_star
    linf = float(np.abs(fn.x.array[: u_star.shape[0]] - u_star).max())
    mesh = fn.function_space.mesh
    l2_sq = float(fem.assemble_scalar(fem.form((fn - exact) ** 2 * ufl.dx(domain=mesh))).real)
    return linf, l2_sq


def _run_coupled(case: dict[str, Any], solver: str, h: float) -> tuple[float, float]:
    """The two-bulk interface-coupled harness: solve the manufactured coupled model (per-compartment source,
    single-sided interface flux, optional outer-wall Dirichlet) and report the combined per-compartment error
    vs `u*`. The manufactured solution is steady, so BE steps to `t_final` and MOL integrates there; the
    over-count bug this suite guards against showed here as inner concentration driven *above* outer."""
    geom = _split_box_two_bulk(case, h)
    md = load_yaml(case["math"])
    t_final = case["t_final"]
    if solver == "fenics-mol":
        result = integrate_interface_coupled(md, geom, t_final=t_final, rtol=1.0e-9, atol=1.0e-11)
        inner_fn, outer_fn = result.inner, result.outer
    else:
        dt = _dt_for(case, h)
        problem = assemble_interface_coupled(md, geom, dt=dt)
        for _ in range(round(t_final / dt)):
            problem.step()
        inner_fn, outer_fn = problem.inner, problem.outer
    # Map each compartment's manufactured u* to its field: the variable on the inner/outer subdomain →
    # `.inner`/`.outer` (both the BE problem and the MOL result expose the two Functions this way).
    inner_var = next(v.name for v in md.variables if v.subdomain == geom.inner_subdomain)
    outer_var = next(v.name for v in md.variables if v.subdomain == geom.outer_subdomain)
    linf, l2_sq = 0.0, 0.0
    for var, fn in ((inner_var, inner_fn), (outer_var, outer_fn)):
        li, l2s = _field_error(fn, case["exact"][var], t_final)
        linf = max(linf, li)
        l2_sq += l2s
    return linf, math.sqrt(l2_sq)


def _run_unknown_motion(case: dict[str, Any], solver: str, h: float) -> tuple[float, float]:
    """The unknown-(solved-)motion harness: a receptor on a membrane whose velocity is SOLVED from a force
    balance, then moved, then diluted. The manufactured force `η v = η k x` yields the radial expansion
    `v = k x` (so the membrane matches the prescribed-motion dilution case), and the receptor `ρ*` is checked
    against its closed form at the moved nodes — verifying the solved velocity drives the correct dilution."""
    g = case["geometry"]
    name = yaml.safe_load(case["math"])["math_description"]["geometry"]
    geom = make_disk_membrane_geometry(name, surface_subdomain=g["surface_subdomain"], radius=g["radius"], h=h)
    dt = _dt_for(case, h)
    problem = assemble_unknown_motion(load_yaml(case["math"]), geom, dt=dt)
    if problem.receptor is None:
        raise ValueError("unknown_motion MMS case has no receptor to measure")
    t = 0.0
    for _ in range(round(case["t_final"] / dt)):
        problem.step()  # solve force balance → move membrane → dilute receptor
        t += dt
        problem.receptor.set_time(t)  # refresh a time-dependent receptor source at the new time
    linf, l2_sq = _field_error(problem.receptor.unknown, case["exact"][problem.receptor_var], case["t_final"])
    return linf, math.sqrt(l2_sq)


def _run_member_transport(case: dict[str, Any], solver: str, h: float) -> tuple[float, float]:
    """A species on the member of a cell force balance, carried by the velocity (ADR 020 decisions 2 and 6), with
    a PRESCRIBED velocity in place of the solved one so the transport has a closed form. The case's math is a T9
    model whose species has the manufactured source. It runs through the multi-compartment solver, which carries a
    cell's species (ADR 021 decision 8), with `velocity_override` filling the velocity from the case's `velocity`
    in place of the force balance's solve: the solver's own form `−∫ m (v + w)·∇q`, integrated by the method of
    lines, one stride over the run (the velocity does not change). The geometry is a disk in a box
    (`realize_multi_compartment`) with its membrane snapped onto the circle, on the parent mesh and on the cell's
    own submesh, since an analytic boundary realized by marching is first order (issue #249)."""
    from dolfinx.mesh import entities_to_geometry
    from scipy.spatial import cKDTree

    if solver != "fenics-mol":
        raise ValueError(f"the member_transport harness runs by the method of lines, not {solver!r}")
    if MPI.COMM_WORLD.size > 1:
        raise RuntimeError("the member_transport harness snaps the membrane rank by rank: run it on one process")
    g = case["geometry"]
    radius = float(g["radius"])
    desc = GeometryDescription(
        name=yaml.safe_load(case["math"])["math_description"]["geometry"],
        dim=2,
        extent=(2 * radius + 1.0, 2 * radius + 1.0, 1.0),
        origin=(-radius - 0.5, -radius - 0.5, 0.0),
        subvolumes=(
            SubVolume(name=g["cell"], type="analytic", expression=f"geom.x[0]**2 + geom.x[1]**2 < {radius**2}"),
            SubVolume(name=g["outside"], type="analytic", expression="1.0"),
        ),
        surfaces=(SurfaceClass(name=g["membrane"], inside=g["cell"], outside=g["outside"]),),
    )
    geometry = realize_multi_compartment(desc, h=h, compartments={g["cell"]})
    parent = geometry.parent_mesh
    facets = geometry.facet_tags.find(geometry.membranes[g["membrane"]].facet_tag)
    nodes = np.unique(entities_to_geometry(parent, 1, facets))
    x = parent.geometry.x
    on_membrane = x[nodes, :2].copy()
    sub = geometry.compartments[g["cell"]].mesh.geometry.x  # a copy of the parent's nodes: snapped too
    distance, twin = cKDTree(sub[:, :2]).query(on_membrane)
    assert distance.max() < 1e-12 * radius
    for points, index in ((x, nodes), (sub, twin)):
        r = np.hypot(points[index, 0], points[index, 1])
        points[index, 0] *= radius / r
        points[index, 1] *= radius / r

    velocity = case["velocity"]

    def prescribed(t: float, v: fem.Function) -> None:  # time-independent, in place of the solve
        v.interpolate(lambda p: np.vstack([_eval_exact(component, p.T, 0.0) for component in velocity]))

    t_final = float(case["t_final"])
    rtol = float(case.get("mol_rtol", 1.0e-6))
    result = integrate_multi_compartment(
        load_yaml(case["math"]),
        geometry,
        t_final=t_final,
        stride_ends=[t_final],
        velocity_override=prescribed,
        rtol=rtol,
        atol=rtol * 1e-2,
        dt_initial=float(case["mol_dt_initial"]) if "mol_dt_initial" in case else None,
    )
    var = next(iter(case["exact"]))
    linf, l2_sq = _field_error(result.fields[var], case["exact"][var], t_final)
    return linf, math.sqrt(l2_sq)


def _run_force_balance(case: dict[str, Any], solver: str, h: float) -> tuple[float, float]:
    """The cell force balance (T9) alone, quasi-static: the case's T9 model assembled on its geometry by
    `assemble_cell_force_balance` (the runner's assembler, the formalism's coefficients) and solved once, its
    velocity compared with the case's `exact` (one expression per component, under the velocity's name) at the
    P1 nodes (L∞, the largest component) and in L2 (`‖v − I_h v*‖`). The manufactured velocity is a gradient
    `v* = ∇ψ` (ADR 031 decision 2 (ii)): the case's `active_stress` cancels the viscous and drag terms in the
    bulk and its `traction`, written with `geom.normal` (the facet normal), is the exact stress on the members' own
    polyhedral boundary, so `v*` is the exact solution on the discrete domain and the error is the element's
    alone. Geometry:
    `ball_in_box` (3D, nested from `base_h` as the `multi_compartment` harness does) or `disk_in_box` (2D,
    `realize_multi_compartment` at each h; not snapped, since no geometry error enters)."""
    from vcell_fenics.backend.cell_force_balance import assemble_cell_force_balance
    from vcell_fenics.formalism.validator import validate_or_raise

    if solver != "fenics-qs":
        raise ValueError(f"the force_balance harness solves the quasi-static force balance, not {solver!r}")
    g = case["geometry"]
    name = yaml.safe_load(case["math"])["math_description"]["geometry"]
    if g["kind"] == "ball_in_box":
        desc = _ball_in_box(g, name, inside=g["cell"], outside=g["outside"], membrane=g["membrane"])
        geometry = _nested_ball_in_box(g, desc, h) if "base_h" in g else realize_multi_compartment(desc, h=h)
    elif g["kind"] == "disk_in_box":
        radius = float(g["radius"])
        desc = GeometryDescription(
            name=name,
            dim=2,
            extent=(2 * radius + 0.4, 2 * radius + 0.4, 1.0),
            origin=(-radius - 0.2, -radius - 0.2, 0.0),
            subvolumes=(
                SubVolume(name=g["cell"], type="analytic", expression=f"geom.x[0]**2 + geom.x[1]**2 < {radius**2}"),
                SubVolume(name=g["outside"], type="analytic", expression="1.0"),
            ),
            surfaces=(SurfaceClass(name=g["membrane"], inside=g["cell"], outside=g["outside"]),),
        )
        geometry = realize_multi_compartment(desc, h=h, compartments={g["cell"]})
    else:
        raise NotImplementedError(f"geometry kind {g['kind']!r} not supported by the force_balance harness")
    md = load_yaml(case["math"])
    validate_or_raise(md)
    v = assemble_cell_force_balance(md, geometry).solve(0.0)
    var = next(iter(case["exact"]))
    space = v.function_space
    exact = fem.Function(space)
    exact.interpolate(lambda p: np.vstack([_eval_exact(c, p.T, 0.0) for c in case["exact"][var]]))
    n_owned = space.dofmap.index_map.size_local * space.dofmap.index_map_bs
    linf = float(np.abs(v.x.array[:n_owned] - exact.x.array[:n_owned]).max())
    error = v - exact
    l2 = math.sqrt(float(fem.assemble_scalar(fem.form(ufl.inner(error, error) * ufl.dx(domain=space.mesh))).real))
    cells = space.mesh.topology.index_map(space.mesh.topology.dim).size_local
    print(f"    h={h}: {cells} cells, L∞ {linf:.3e}, L2 {l2:.3e}", flush=True)
    return linf, l2


def _order(errs: list[float], hs: list[float]) -> float | None:
    fine = [(e, h) for e, h in zip(errs, hs, strict=True) if e > 1e-13]
    if len(fine) < 2:
        return None
    return math.log(fine[0][0] / fine[-1][0]) / math.log(fine[0][1] / fine[-1][1])


def run_case(path: Path, solvers: Sequence[str] | None = None) -> dict[str, Any]:
    """Run a case's h-sweep for its applicable vcell-fenics solvers and judge each one's order.

    `solvers` restricts the run to the named solvers (each must be one of the case's applicable fenics
    solvers); None, the default, runs them all, as the command line does. The order-regression gate
    (`tests/test_mms_suite.py`) passes the one solver a test checks, so a `-be` test does not also pay for the
    method-of-lines sweep, or the reverse. Each solver's sweep and verdict are independent of the others, so
    the filter changes which solvers run, not what is checked.
    """
    case = yaml.safe_load(path.read_text())
    print(f"\n=== {case['name']} ===\n{case['description'].strip()}\n")
    applicable = [s for s in case["applicable_solvers"] if s.startswith("fenics")]
    if solvers is None:
        solvers = applicable
    else:
        unknown = [s for s in solvers if s not in applicable]
        if unknown:
            raise ValueError(f"{case['name']}: {unknown} not among its applicable fenics solvers {applicable}")
        solvers = [s for s in applicable if s in solvers]
    if not solvers:  # e.g. an fv/mb-only case (no `resolutions_h`) — checked by its own runner, skip here
        print("  (no vcell-fenics solver applies — checked by runner_fv.py / runner_mb.py)")
        return {"name": case["name"], "results": {}}
    hs = case["resolutions_h"]
    expected = case["expected_order_h"]
    results = {}
    for solver in solvers:
        linfs, l2s, seconds = [], [], []
        for h in hs:
            start = time.perf_counter()
            linf, l2 = _run_fenics(case, solver, h)
            seconds.append(time.perf_counter() - start)
            linfs.append(linf)
            l2s.append(l2)
        order = _order(linfs, hs)
        ok = order is not None and order >= expected - 0.5
        results[solver] = {"linf": linfs, "l2": l2s, "order": order, "ok": ok, "seconds": seconds}
        print(f"  {solver:<11} h={hs}")
        print(f"    L∞ = {[f'{e:.2e}' for e in linfs]}   L2 = {[f'{e:.2e}' for e in l2s]}")
        steps = [_order(linfs[i : i + 2], hs[i : i + 2]) for i in range(len(hs) - 1)]
        order_l2 = _order(l2s, hs)
        print(f"    per-level order(L∞) = {[None if o is None else round(o, 2) for o in steps]}", end="")
        print(f"   order(L2) = {None if order_l2 is None else round(order_l2, 2)}")
        print(f"    wall time per level = {[f'{s:.0f}s' for s in seconds]}")
        verdict = "OK" if ok else "PROBLEM"
        print(f"    order(L∞) = {order if order is None else round(order, 2)}  (expected ≥ {expected})  → {verdict}")
    return {"name": case["name"], "results": results}


def main() -> None:
    args = sys.argv[1:]
    paths = sorted(_CASES.glob("*.yaml")) if (not args or args == ["--all"]) else [Path(a) for a in args]
    summary = [run_case(p) for p in paths]
    print("\n=== summary ===")
    for s in summary:
        for solver, r in s["results"].items():
            flag = "OK " if r["ok"] else "!! PROBLEM"
            print(f"  {flag}  {s['name']:<40} {solver:<11} order={r['order'] and round(r['order'], 2)}")


if __name__ == "__main__":
    main()
