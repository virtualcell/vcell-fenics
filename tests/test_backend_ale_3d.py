"""3D moving meshes (the ALE path on tetrahedra): prescribed boundary motion, the harmonic interior
extension, the conservative time term and lab-frame transport — the same machinery as 2D, which had
only ever run on triangles."""

from __future__ import annotations

import numpy as np
import pytest
import ufl
from dolfinx import fem

from vcell_fenics.backend import assemble
from vcell_fenics.backend.discrete import DiscreteProblem
from vcell_fenics.backend.realize import realize
from vcell_fenics.formalism import load_yaml
from vcell_fenics.formalism.geometry_schema import GeometryDescription, SubVolume, SurfaceClass

_DT = 0.05


def _sphere_problem(velocity: str, terms: str, initial: str) -> DiscreteProblem:
    geometry = GeometryDescription(
        name="ball",
        dim=3,
        extent=(4.0, 4.0, 4.0),
        origin=(-2.0, -2.0, -2.0),
        subvolumes=(
            SubVolume(name="cyto", type="analytic", expression="geom.x[0]**2 + geom.x[1]**2 + geom.x[2]**2 < 1.0"),
            SubVolume(name="ext", type="analytic", expression="1.0"),
        ),
        surfaces=(SurfaceClass(name="pm", inside="cyto", outside="ext"),),
    )
    model = f"""
math_description:
  geometry: ball
  subdomains:
    - {{ name: cyto, kind: volume, motion: {{ kind: prescribed, velocity: "{velocity}" }} }}
    - {{ name: ext, kind: volume }}
  variables:
    - {{ name: u, subdomain: cyto }}
  equations:
    - template: bulk_radv_diff
      variable: u
      subdomain: cyto
      temporality: time_dependent
      terms: {{ {terms} }}
      initial_condition: "{initial}"
"""
    problem = assemble(load_yaml(model), realize(geometry, h=0.25), dt=_DT)
    assert isinstance(problem, DiscreteProblem)
    return problem


def _integral(problem: DiscreteProblem, integrand: object) -> float:
    return float(fem.assemble_scalar(fem.form(integrand * ufl.dx(domain=problem.V.mesh))).real)


def _advance(problem: DiscreteProblem, t_final: float) -> None:
    for k in range(1, round(t_final / _DT) + 1):
        problem.set_time(k * _DT)
        problem.step()


def test_a_translating_sphere_keeps_its_volume_and_moves_exactly() -> None:
    problem = _sphere_problem("[0.4, -0.2, 0.3]", 'diffusion: "0.1", advection: "[0.0, 0.0, 0.0]"', "1.0 + geom.x[0]")
    x = ufl.SpatialCoordinate(problem.V.mesh)
    volume0, mass0 = _integral(problem, 1.0), _integral(problem, problem.unknown)
    centroid0 = np.array([_integral(problem, x[i]) for i in range(3)]) / volume0
    _advance(problem, 1.0)
    volume1, mass1 = _integral(problem, 1.0), _integral(problem, problem.unknown)
    centroid1 = np.array([_integral(problem, x[i]) for i in range(3)]) / volume1
    assert volume1 == pytest.approx(volume0, rel=1e-12)  # a rigid motion: the tetrahedra are only moved
    assert np.allclose(centroid1 - centroid0, [0.4, -0.2, 0.3], atol=1e-12)
    assert mass1 == pytest.approx(mass0, rel=1e-12)  # lab-frame species swept by the front: the total is kept


def test_a_deforming_sphere_keeps_its_mass() -> None:
    # an axisymmetric squeeze at the equator (the 3D furrow's shape of motion)
    ring = "-0.5 * exp(-geom.x[1]**2 / 0.1)"
    velocity = f"[{ring} * geom.x[0], 0.0, {ring} * geom.x[2]]"
    problem = _sphere_problem(velocity, 'diffusion: "0.1", advection: "[0.0, 0.0, 0.0]"', "1.0 + geom.x[1]")
    volume0, mass0 = _integral(problem, 1.0), _integral(problem, problem.unknown)
    _advance(problem, 0.5)
    assert _integral(problem, problem.unknown) == pytest.approx(mass0, rel=1e-12)
    assert _integral(problem, 1.0) < volume0  # the equator moved inward


# -- 3D remeshing (backend/remesh_3d.py) and the 3D transfer (core/bulk_remap_mesh.py) ---------------------


def _ball_mesh(
    expression: str = "geom.x[0]**2 + geom.x[1]**2 + geom.x[2]**2 < 1.0", h: float = 0.25, extent: float = 4.0
) -> object:
    geometry = GeometryDescription(
        name="ball",
        dim=3,
        extent=(extent, extent, extent),
        origin=(-extent / 2, -extent / 2, -extent / 2),
        subvolumes=(
            SubVolume(name="cyto", type="analytic", expression=expression),
            SubVolume(name="ext", type="analytic", expression="1.0"),
        ),
        surfaces=(SurfaceClass(name="pm", inside="cyto", outside="ext"),),
    )
    return realize(geometry, h=h).mesh_of("cyto")


def _volume_of(mesh: object) -> float:
    return float(fem.assemble_scalar(fem.form(1.0 * ufl.dx(domain=mesh))).real)


def test_the_3d_remesh_keeps_the_region() -> None:
    from vcell_fenics.backend.remesh_3d import outward_boundary, remesh_region_3d

    old = _ball_mesh()
    points, triangles = outward_boundary(old)  # type: ignore[arg-type]
    a, b, c = points[triangles[:, 0]], points[triangles[:, 1]], points[triangles[:, 2]]
    enclosed = float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)
    assert enclosed == pytest.approx(_volume_of(old), rel=1e-12)  # outward: the divergence theorem closes
    new = remesh_region_3d(old, 0.25)  # type: ignore[arg-type]
    assert _volume_of(new) == pytest.approx(_volume_of(old), rel=1e-12)  # the volume is restored exactly
    corners = np.asarray(new.geometry.x, dtype=np.float64)[np.asarray(new.geometry.dofmap)]
    signed = np.einsum(
        "ij,ij->i",
        corners[:, 1] - corners[:, 0],
        np.cross(corners[:, 2] - corners[:, 0], corners[:, 3] - corners[:, 0]),
    )
    assert np.all(np.abs(signed) > 0.0)  # no degenerate tetrahedra
    # the new boundary lies on the old one (the unit sphere, meshed at h = 0.25)
    radius = np.linalg.norm(outward_boundary(new)[0], axis=1)
    assert radius.min() > 0.95 and radius.max() < 1.03


def _box_space(n: int) -> fem.FunctionSpace:
    from dolfinx.mesh import CellType, create_box
    from mpi4py import MPI

    box = create_box(
        MPI.COMM_WORLD, [np.array([0.0, 0.0, 0.0]), np.array([1.0, 1.0, 1.0])], [n, n, n], CellType.tetrahedron
    )
    return fem.functionspace(box, ("Lagrange", 1))


def _mass(f: fem.Function) -> float:
    return float(fem.assemble_scalar(fem.form(f * ufl.dx)).real)


def test_the_3d_transfer_is_exact_on_coinciding_domains() -> None:
    """#181's acceptance on two meshes of one cube: the default transfer (the consistent projection, ADR 016 decision
    3's rule) reproduces a linear field exactly, and it and the lumped variant keep the total to round-off with no
    correction (``conserve=False``)."""

    from vcell_fenics.core.bulk_remap_mesh import remap_bulk_function_3d
    from vcell_fenics.core.supermesh_transfer_3d import take_reports

    V_old, V_new = _box_space(4), _box_space(7)
    u = fem.Function(V_old)
    u.interpolate(lambda x: 2.0 + x[0] - 0.5 * x[2])
    default = remap_bulk_function_3d(u, V_new, conserve=False)
    x = V_new.tabulate_dof_coordinates()
    assert np.allclose(default.x.array, 2.0 + x[:, 0] - 0.5 * x[:, 2], atol=1e-12)
    lumped = remap_bulk_function_3d(u, V_new, conserve=False, lumped=True)
    for moved in (default, lumped):
        assert _mass(moved) == pytest.approx(_mass(u), rel=1e-13)
    reports = take_reports()
    assert [(r.projection, r.how) for r in reports] == [("consistent", "none"), ("lumped", "none")]


def _remeshed_ball() -> tuple[fem.FunctionSpace, fem.FunctionSpace]:
    from vcell_fenics.backend.remesh_3d import remesh_region_3d

    old = _ball_mesh(h=0.15)
    new = remesh_region_3d(old, 0.15)  # type: ignore[arg-type]
    return fem.functionspace(old, ("Lagrange", 1)), fem.functionspace(new, ("Lagrange", 1))  # type: ignore[arg-type]


def test_the_3d_transfer_corrects_only_the_boundary_layer() -> None:
    """A 3D remesh keeps the old volume, not the old boundary, so old and new regions differ by slivers: the
    transfer's total is restored exactly by the local correction (each sliver's mass put back at the nearest boundary
    nodes), the interior nodes take the raw projection's values unchanged, and a non-negative field stays non-negative
    to ADR 016's ``1e-12``."""

    from vcell_fenics.core.bulk_remap_mesh import remap_bulk_function_3d
    from vcell_fenics.core.supermesh_transfer_3d import take_reports

    V_old, V_new = _remeshed_ball()
    u = fem.Function(V_old)
    u.interpolate(lambda x: np.exp(-4.0 * ((x[0] - 0.3) ** 2 + x[1] ** 2)))
    raw = remap_bulk_function_3d(u, V_new, conserve=False)
    corrected = remap_bulk_function_3d(u, V_new)
    raw_report, report = take_reports()
    assert raw_report.how == "none" and report.how == "local"
    assert report.projection == raw_report.projection
    assert _mass(corrected) == pytest.approx(_mass(u), rel=1e-13)
    assert _mass(raw) == pytest.approx(_mass(u) * (1.0 + raw_report.uncorrected), rel=1e-12)
    assert corrected.x.array.min() >= -1e-12 * float(np.abs(u.x.array).max())
    # the layer's nodes reach r ≈ 0.84 (those whose support is not wholly covered) and 0.98 (the boundary's)
    interior = np.linalg.norm(V_new.tabulate_dof_coordinates(), axis=1) < 0.8
    assert interior.sum() > 100
    assert np.array_equal(corrected.x.array[interior], raw.x.array[interior])
    assert not np.array_equal(corrected.x.array, raw.x.array)


def _capped_ball(push: float = 0.01) -> tuple[fem.FunctionSpace, fem.FunctionSpace]:
    """A ball and the same mesh with its boundary pushed in by ``push`` (a fraction of the radius) on the cap y > 0.6
    only: the two regions differ by an old-only sliver there and coincide everywhere else."""

    import basix.ufl
    from dolfinx.mesh import Mesh, create_mesh, entities_to_geometry, exterior_facet_indices
    from mpi4py import MPI

    old = _ball_mesh(h=0.15)
    assert isinstance(old, Mesh)
    old.topology.create_connectivity(2, 3)
    boundary = np.unique(entities_to_geometry(old, 2, exterior_facet_indices(old.topology)).ravel())
    x = np.array(old.geometry.x, dtype=np.float64)
    cap = boundary[x[boundary, 1] > 0.6]
    x[cap] *= 1.0 - push
    domain = ufl.Mesh(basix.ufl.element("Lagrange", "tetrahedron", 1, shape=(3,)))
    new = create_mesh(MPI.COMM_SELF, np.asarray(old.geometry.dofmap, dtype=np.int64), domain, x)
    return fem.functionspace(old, ("Lagrange", 1)), fem.functionspace(new, ("Lagrange", 1))


def test_the_correction_is_local_where_the_layer_factor_is_not() -> None:
    """Jim's decision (2026-12-10): the slivers' mass goes back where it was lost. With the boundary moved in on one
    cap only, the local correction changes no node away from it (to round-off), while the layer factor it replaces
    rescales every boundary node; both restore the total exactly. The largest node change is reported."""

    from vcell_fenics.core.supermesh_transfer_3d import Transfer3D, take_reports

    V_old, V_new = _capped_ball()
    u = fem.Function(V_old)
    u.interpolate(lambda x: 1.0 + 0.5 * x[0])
    transfer = Transfer3D(V_old.mesh, V_new.mesh)
    raw = transfer.apply(u, V_new, conserve=False)
    local = transfer.apply(u, V_new)
    factor = transfer.apply(u, V_new, local=False)
    _, local_report, factor_report = take_reports()
    assert local_report.how == "local" and factor_report.how == "layer scaled"
    # away from the slivers: the old nodes losing mass reach y ≈ 0.35 (their cells touch the moved cap) and their
    # nearest boundary nodes y ≈ 0.22
    far = V_new.tabulate_dof_coordinates()[:, 1] < 0.1
    for moved in (local, factor):
        assert _mass(moved) == pytest.approx(_mass(u), rel=1e-13)
    assert np.abs(local.x.array - raw.x.array)[far].max() < 1e-13  # nothing away from the slivers
    assert np.abs(factor.x.array - raw.x.array)[far].max() > 1e-6  # the layer factor reaches every boundary node
    assert local_report.largest_change > 0.0 and local_report.largest_at[1] > 0.4  # at the cap


def test_a_step_field_takes_the_lumped_projection_and_stays_non_negative_under_the_local_correction() -> None:
    """A bleach-like step (zero on one side) makes the consistent projection undershoot, so it takes the lumped
    variant (ADR 016 decision 3's rule); the local correction then puts the slivers' mass back and takes the
    normalization's extrapolation from each node's own neighbourhood, so the field stays non-negative, the total is
    exact, and no fallback to the layer factor is needed."""

    from vcell_fenics.core.supermesh_transfer_3d import Transfer3D, take_reports

    V_old, V_new = _remeshed_ball()
    u = fem.Function(V_old)
    u.interpolate(lambda x: np.where(x[0] > 0.2, 10.0, 0.0))
    transfer = Transfer3D(V_old.mesh, V_new.mesh)
    raw = transfer.apply(u, V_new, conserve=False)
    moved = transfer.apply(u, V_new)
    _, report = take_reports()
    assert report.projection == "lumped" and report.how == "local"
    assert moved.x.array.min() >= 0.0
    assert _mass(moved) == pytest.approx(_mass(u), rel=1e-13)
    # local: only the boundary layer (the nodes not wholly covered or on the boundary) and the take-back's rings around
    # it change: a debt takes from its node's ring, and from the next out only where earlier debts emptied a shared
    # neighbour, at most 3 rings
    from vcell_fenics.core.supermesh_transfer_3d import _dof_nodes

    to_node = transfer._new_position[transfer._new_l2g[_dof_nodes(V_new)]]  # each dof's node, as rank 0 orders them
    near = transfer.layer.astype(float)
    for _ in range(3):
        near = transfer.neighbours @ near
    near = near > 0.0
    changed = np.abs(moved.x.array - raw.x.array) > 1e-14 * float(np.abs(raw.x.array).max())  # beyond round-off
    assert changed.any() and near[to_node[changed]].all()
    assert (~near).sum() > 50


def test_a_light_node_bordering_several_debts_never_gives_more_than_it_holds() -> None:
    """The lumped take-back (`take_back`): a light node shared by three new-only nodes' neighbourhoods would give
    3 x its share in a one-pass proportional take; here each debt takes from what is still held, empties a ring
    before reaching the next, and the total taken equals the total owed, no node going negative."""

    from scipy.sparse import csr_matrix

    from vcell_fenics.core.supermesh_transfer_3d import take_back

    # a star: node 0 (light) joined to nodes 1, 2, 3 (each owing); nodes 4, 5, 6 the next ring out (heavy)
    edges = [(0, 1), (0, 2), (0, 3), (1, 4), (2, 5), (3, 6)]
    rows = [a for a, b in edges] + [b for a, b in edges] + list(range(7))
    cols = [b for a, b in edges] + [a for a, b in edges] + list(range(7))
    neighbours = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(7, 7))
    held = np.array([0.1, 0.2, 0.2, 0.2, 5.0, 5.0, 5.0])
    debt = np.array([0.0, 0.25, 0.25, 0.25, 0.0, 0.0, 0.0])
    left = take_back(held, debt, neighbours)
    assert left is not None
    assert left.min() >= 0.0
    assert float(left.sum()) == pytest.approx(float(held.sum() - debt.sum()), rel=1e-14)
    assert take_back(held, np.array([0.0, 100.0, 0, 0, 0, 0, 0]), neighbours, rings=1) is None  # cannot be met


def test_a_signed_field_is_kept_exactly_by_the_local_correction() -> None:
    """A field of both signs with a small net integral: the total is checked against the round-off of Σ m |c|, not
    of the small net, so the local correction takes it (no fallback) and keeps the total."""

    from vcell_fenics.core.bulk_remap_mesh import remap_bulk_function_3d
    from vcell_fenics.core.supermesh_transfer_3d import take_reports

    V_old, V_new = _remeshed_ball()
    u = fem.Function(V_old)
    u.interpolate(lambda x: np.sin(3.0 * x[0]) + 1e-3)
    moved = remap_bulk_function_3d(u, V_new)
    (report,) = take_reports()
    assert report.how == "local"
    scale = float(fem.assemble_scalar(fem.form(ufl.algebra.Abs(u) * ufl.dx)).real)
    assert abs(_mass(moved) - _mass(u)) < 1e-12 * scale


def test_a_spike_falls_back_to_the_layer_factor_by_name() -> None:
    """A cap pushed in by 3 % (a sliver far thicker than a remesh makes) would raise its boundary nodes by more than
    a quarter of the field around them even over 32 receivers: the local correction declines and the layer factor
    takes it, named in the report."""

    from vcell_fenics.core.supermesh_transfer_3d import Transfer3D, take_reports

    V_old, V_new = _capped_ball(push=0.03)
    u = fem.Function(V_old)
    u.interpolate(lambda x: 1.0 + 0.5 * x[0])
    moved = Transfer3D(V_old.mesh, V_new.mesh).apply(u, V_new)
    (report,) = take_reports()
    assert report.how == "layer scaled"
    assert _mass(moved) == pytest.approx(_mass(u), rel=1e-13)


def test_a_failure_building_the_transfer_is_raised_as_a_transfer_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """Rank 0's build failing (here the supermesh) is shared as a message and raised on every rank, before any rank
    goes on to `apply` (where the others would block)."""

    import vcell_fenics.core.supermesh as supermesh
    from vcell_fenics.core.supermesh_transfer_3d import Transfer3D, TransferError

    V_old, V_new = _box_space(2), _box_space(3)

    def broken(*args: object, **kwargs: object) -> None:
        raise MemoryError("the supermesh kernel ran out of memory")

    monkeypatch.setattr(supermesh, "mixed_mass_matrix", broken)
    with pytest.raises(TransferError, match="building the 3D remesh transfer failed on rank 0: MemoryError"):
        Transfer3D(V_old.mesh, V_new.mesh)


def test_the_consistent_projection_is_more_accurate_than_the_lumped_one() -> None:
    """The reason the consistent projection is the default (ADR 016 decision 3's rule): on a smooth field across a
    remesh its error is the smaller (measured: 3.6e-2 against 5.4e-2 relative L2 at h = 0.15)."""

    from vcell_fenics.core.bulk_remap_mesh import remap_bulk_function_3d

    V_old, V_new = _remeshed_ball()

    def gaussian(x: np.ndarray) -> np.ndarray:
        return np.asarray(np.exp(-4.0 * ((x[0] - 0.3) ** 2 + x[1] ** 2)))

    u = fem.Function(V_old)
    u.interpolate(gaussian)
    exact = fem.Function(V_new)
    exact.interpolate(gaussian)

    def error(f: fem.Function) -> float:
        return float(np.linalg.norm(f.x.array - exact.x.array) / np.linalg.norm(exact.x.array))

    consistent = error(remap_bulk_function_3d(u, V_new, lumped=False))
    lumped = error(remap_bulk_function_3d(u, V_new, lumped=True))
    assert consistent < 0.8 * lumped, (consistent, lumped)


def test_the_correction_takes_each_way_by_name() -> None:
    """The boundary layer's correction (`supermesh_transfer_3d.correct`): one factor within [0.5, 2] on the layer;
    past the cap a positive deficit adds the rest uniformly over the layer; a negative one the layer cannot carry
    scales the whole field; a zero field with a negative deficit is added to everywhere. Never silent, every total
    restored."""

    from vcell_fenics.core.supermesh_transfer_3d import correct

    masses = np.ones(6)
    layer = np.array([True, True, False, False, False, False])
    field = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0])  # total 6

    def check(c: np.ndarray, total: float, expected: str) -> np.ndarray:
        out, how = correct(c, masses, layer, total)
        assert how == expected, (how, expected)
        assert float(masses @ out) == pytest.approx(total, rel=1e-14)
        return out

    out = check(field, 7.0, "layer scaled")  # the layer's 2 becomes 3: a factor of 1.5
    assert np.array_equal(out[2:], field[2:])
    tiny = np.array([1e-6, 1e-6, 1.0, 1.0, 1.0, 1.0])
    out = check(tiny, 5.0, "layer added")  # factor capped at 2, the rest added by mass over the layer
    assert np.array_equal(out[2:], tiny[2:]) and np.all(out[:2] > 0.0)
    out = check(np.array([0.0, 0.0, 1.0, 1.0, 1.0, 1.0]), 5.0, "layer added")  # nothing held on the layer
    assert np.allclose(out[:2], 0.5)
    check(field, 3.0, "global scaled")  # −3 is more than the layer's 2 can give up
    check(np.zeros(6), -1.0, "global added")
    _, how = correct(field, masses, layer, 6.0)
    assert how == "none"


def test_a_neck_too_thin_to_mesh_is_a_pinch_off_not_a_crash() -> None:
    from vcell_fenics.backend.remesh_3d import remesh_region_3d
    from vcell_fenics.core.region_remesh_netgen import PinchOffError

    # a slab 0.2 thick: remeshed at h = 0.8 the finest allowed size is 0.2, and the region is thinner than
    # twice that — refused before Netgen (which segfaults on such surfaces)
    slab = "geom.x[0]**2 < 0.01 && geom.x[1]**2 < 0.36 && geom.x[2]**2 < 0.36"
    with pytest.raises(PinchOffError, match="neck closing"):
        remesh_region_3d(_ball_mesh(slab, h=0.1, extent=2.0), 0.8)  # type: ignore[arg-type]


def test_snapping_moves_points_onto_the_surface() -> None:
    from vcell_fenics.backend.remesh_3d import snap_to_surface

    # the unit right triangle in z = 0: points above it drop onto it, points off its edges onto the edges
    points = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    triangles = np.array([[0, 1, 2]])
    query = np.array([[0.2, 0.2, 0.7], [2.0, -1.0, 0.0], [0.8, 0.8, -0.3], [-1.0, -1.0, 1.0]])
    expected = np.array([[0.2, 0.2, 0.0], [1.0, 0.0, 0.0], [0.5, 0.5, 0.0], [0.0, 0.0, 0.0]])
    assert np.allclose(snap_to_surface(query, points, triangles), expected)


# -- the remesh's surface fallback: Netgen refusing a surface, or filling only part of it -------------------


def test_a_refused_surface_falls_back_and_keeps_the_volume(monkeypatch: pytest.MonkeyPatch) -> None:
    import vcell_fenics.backend.remesh_3d as remesh_3d
    from vcell_fenics.backend.realize import RealizationError

    old = _ball_mesh()
    real_fill, calls = remesh_3d._netgen_fill, []

    def refuse_first(points: np.ndarray, triangles: np.ndarray, h: float) -> tuple[np.ndarray, np.ndarray]:
        calls.append(h)
        if len(calls) == 1:  # Netgen's "boundary mesh is overlapping", as on the cluster
            raise RealizationError(f"Netgen could not tetrahedralize the surface at h = {h:g}")
        return real_fill(points, triangles, h)

    monkeypatch.setattr(remesh_3d, "_netgen_fill", refuse_first)
    with pytest.warns(remesh_3d.RemeshWarning, match="the projected surface was needed"):
        new = remesh_3d.remesh_region_3d(old, 0.25)  # type: ignore[arg-type]
    assert len(calls) == 2
    assert _volume_of(new) == pytest.approx(_volume_of(old), rel=1e-12)


def test_a_partial_fill_is_rejected_not_inflated(monkeypatch: pytest.MonkeyPatch) -> None:
    import vcell_fenics.backend.remesh_3d as remesh_3d

    old = _ball_mesh()
    real_fill, calls = remesh_3d._netgen_fill, []

    def partial_first(points: np.ndarray, triangles: np.ndarray, h: float) -> tuple[np.ndarray, np.ndarray]:
        calls.append(h)
        new_points, cells = real_fill(points, triangles, h)
        if len(calls) == 1:  # Netgen's "Stop meshing since too many attempts": part of the volume missing
            return new_points, cells[: len(cells) // 2]
        return new_points, cells

    monkeypatch.setattr(remesh_3d, "_netgen_fill", partial_first)
    with pytest.warns(remesh_3d.RemeshWarning, match="incomplete"):
        new = remesh_3d.remesh_region_3d(old, 0.25)  # type: ignore[arg-type]
    assert len(calls) == 2
    corners = np.asarray(new.geometry.x, dtype=np.float64)[np.asarray(new.geometry.dofmap)]
    signed = np.einsum(
        "ij,ij->i",
        corners[:, 1] - corners[:, 0],
        np.cross(corners[:, 2] - corners[:, 0], corners[:, 3] - corners[:, 0]),
    )
    assert np.all(signed > 0.0) or np.all(signed < 0.0)  # a whole, untangled mesh
    assert _volume_of(new) == pytest.approx(_volume_of(old), rel=1e-12)


def test_when_every_surface_fails_the_remesh_says_so(monkeypatch: pytest.MonkeyPatch) -> None:
    import vcell_fenics.backend.remesh_3d as remesh_3d
    from vcell_fenics.backend.realize import RealizationError

    def refuse(points: np.ndarray, triangles: np.ndarray, h: float) -> tuple[np.ndarray, np.ndarray]:
        raise RealizationError(f"Netgen could not tetrahedralize the surface at h = {h:g}")

    monkeypatch.setattr(remesh_3d, "_netgen_fill", refuse)
    with pytest.raises(remesh_3d.RemeshError, match=r"no rebuilt surface could be tetrahedralized.*unsmoothed"):
        remesh_3d.remesh_region_3d(_ball_mesh(), 0.25)  # type: ignore[arg-type]


def test_a_snapped_surface_that_folds_is_unsnapped_there_and_never_handed_to_netgen(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Netgen can segfault on a surface folded back on itself (the 3D furrow at h = 1, #249). Snapping's folds are
    undone vertex by vertex; a surface still folded is refused before Netgen sees it."""

    import vcell_fenics.backend.remesh_3d as remesh_3d

    # two triangles on the edge (0, 1): flat before snapping, folded flat back onto each other after
    unsnapped = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 1.0, 0.0], [0.5, -1.0, 0.0]])
    triangles = np.array([[0, 1, 2], [1, 0, 3]], dtype=np.int64)
    snapped = unsnapped.copy()
    snapped[3] = [0.5, 1.0, 0.01]  # vertex 3 swung over the edge onto vertex 2's side
    assert remesh_3d._sharpest_fold(unsnapped, triangles) == pytest.approx(1.0)
    assert remesh_3d._sharpest_fold(snapped, triangles) < -0.99

    np.testing.assert_array_equal(remesh_3d._unfold(snapped, unsnapped, triangles), unsnapped)

    def never(*args: object) -> None:
        raise AssertionError("a folded surface reached Netgen")

    monkeypatch.setattr(remesh_3d, "_netgen_fill", never)
    assert remesh_3d._fill_checked(snapped, triangles, 0.5, 1.0) == (
        "folded (neighbouring triangles turn back on each other, cos -1.000)"
    )
