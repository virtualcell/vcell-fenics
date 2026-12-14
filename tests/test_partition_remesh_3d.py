"""The 3D partition's refill from its own skeleton, piece by piece (vcell-fenics ADR 028 increment 1; Amendment 1 A2,
A3, A4): the skeleton and its pre-checks, Netgen in a spawned child whose abort is a named stop, an unmoved remesh
that reproduces every field, the refill's size, and the moving membrane's limits and contact stop.

The kinked skeleton is the spike's (`spike/028/skel3d.py 0.1 1.0 0 1.6`): a ball of radius 0.5 in [-1, 1]³ meshed by
Netgen's CSG at h = 0.1, its x stretched 1.6× on the upper half near the membrane, which inverts cells and folds the
membrane flat back on itself; Netgen aborts the process on it ("more elements on face", then a signal)."""

from __future__ import annotations

import math
import os
from typing import Any

import numpy as np
import pytest
from dolfinx import fem
from scipy.spatial import cKDTree

from vcell_fenics.backend import partition_front_3d as front
from vcell_fenics.backend import partition_remesh_3d as p3
from vcell_fenics.backend.moving_partition import MovingPartition
from vcell_fenics.backend.multi_compartment import MultiCompartmentGeometry, realize_multi_compartment
from vcell_fenics.formalism.geometry_schema import (
    GeometryDescription,
    GeometryImage,
    PixelClass,
    SubVolume,
    SurfaceClass,
)
from vcell_fenics.formalism.schema import (
    MathDescription,
    MotionPrescribedVelocity,
    Subdomain,
    TemplateEquation,
    Variable,
)

_BALL = "geom.x[0]**2 + geom.x[1]**2 + geom.x[2]**2 < 0.25"


def _ball_in_box() -> GeometryDescription:
    return GeometryDescription(
        name="cell",
        dim=3,
        extent=(2.0, 2.0, 2.0),
        origin=(-1.0, -1.0, -1.0),
        subvolumes=(
            SubVolume(name="cyto", type="analytic", expression=_BALL),
            SubVolume(name="ext", type="analytic", expression="1.0"),
        ),
        surfaces=(SurfaceClass(name="pm", inside="cyto", outside="ext"),),
    )


def _image_ball(n: int = 41) -> GeometryDescription:
    """The same ball as a segmented image, ``n``³ voxels over the box (realized by the label route)."""

    c = np.linspace(-1.0, 1.0, n)
    xx, yy, zz = np.meshgrid(c, c, c, indexing="ij")
    labels = np.where(xx**2 + yy**2 + zz**2 < 0.25, 1, 2).astype(np.uint8)
    names = ("cyto", "ext")
    return GeometryDescription(
        name="cell",
        dim=3,
        extent=(2.0, 2.0, 2.0),
        origin=(-1.0, -1.0, -1.0),
        subvolumes=tuple(SubVolume(name, "image", pixel_value=k + 1) for k, name in enumerate(names)),
        surfaces=(SurfaceClass(name="pm", inside="cyto", outside="ext"),),
        image=GeometryImage.from_voxels("seg", labels.T, tuple(PixelClass(nm, k + 1) for k, nm in enumerate(names))),
    )


def _rotating(omega: float = 3.0) -> MathDescription:
    return MathDescription(
        geometry="cell",
        subdomains=[
            Subdomain(name="cyto", kind="volume"),
            Subdomain(name="ext", kind="volume"),
            Subdomain(
                name="pm",
                kind="surface",
                motion=MotionPrescribedVelocity(velocity=f"{omega} * [-geom.x[1], geom.x[0], 0.0]"),
            ),
        ],
        variables=[Variable(name="u", subdomain="cyto"), Variable(name="rho", subdomain="pm")],
        equations=[
            TemplateEquation(
                template="bulk_radv_diff",
                variable="u",
                subdomain="cyto",
                temporality="time_dependent",
                terms={"diffusion": "0.1"},
                initial_condition="1.0",
            ),
            TemplateEquation(
                template="surface_pde_with_dilution",
                variable="rho",
                subdomain="pm",
                temporality="time_dependent",
                terms={"diffusion": "0.1"},
                initial_condition="1.0",
            ),
        ],
    )


def _kinked(h: float = 0.1, kink: float = 1.6) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The spike's kinked partition (the module docstring): points, tetrahedra, regions."""

    from netgen.csg import CSGeometry, OrthoBrick, Pnt, Sphere

    geo = CSGeometry()
    ball = Sphere(Pnt(0, 0, 0), 0.5)
    geo.Add(ball)
    geo.Add(OrthoBrick(Pnt(-1, -1, -1), Pnt(1, 1, 1)) - ball)
    mesh = geo.GenerateMesh(maxh=h)
    x = np.array(mesh.Coordinates(), dtype=np.float64)  # type: ignore[attr-defined]  # stubs lag
    elements = mesh.Elements3D().NumPy()  # type: ignore[attr-defined]
    cells = np.array(elements["nodes"][:, :4], dtype=np.int64) - 1
    region = np.array(elements["index"], dtype=np.int64) - 1
    weight = np.clip(1.0 - np.abs(np.linalg.norm(x, axis=1) - 0.5) / 0.4, 0.0, 1.0)
    x[:, 0] += (kink - 1.0) * x[:, 0] * weight * (x[:, 2] > 0.0)
    return x, cells, region


@pytest.fixture(scope="module")
def kinked() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return _kinked()


def test_the_kinked_skeleton_is_refused_by_the_orientation_check_first(
    kinked: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> None:
    x, cells, region = kinked
    boundary = p3.skeleton(x, cells, region)
    with pytest.raises(p3.SkeletonInconsistent, match="encloses"):
        p3.precheck(boundary, region, p3.tetrahedron_volumes(x, cells), 0.1)


def test_the_fold_check_takes_one_orientation_per_surface(kinked: tuple[np.ndarray, np.ndarray, np.ndarray]) -> None:
    # the kink folds the membrane flat back (cos −1.000): seen only when its (0, 1) and (1, 0) triangles are taken as
    # one surface with one orientation (A4; as two groups the spike's first version read −0.25)
    x, cells, region = kinked
    with pytest.raises(p3.SkeletonFolded, match=r"cos -1\.00"):
        p3.check_folds(p3.skeleton(x, cells, region))


def test_a_collapsed_triangle_is_refused() -> None:
    x, cells, region = _kinked(0.3)
    boundary = p3.skeleton(x, cells, region)
    a, b, _ = boundary.elements[0]
    boundary.points[b] = boundary.points[a]  # one triangle collapsed onto an edge
    with pytest.raises(p3.SkeletonCollapsed, match="collapsed triangle"):
        p3.check_collapsed(boundary, 0.3)


def test_netgen_aborting_in_the_child_is_a_named_stop_and_the_parent_lives_on(
    kinked: tuple[np.ndarray, np.ndarray, np.ndarray], tmp_path: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    # forced past the pre-checks, Netgen aborts on the kink ("more elements on face", a signal): in its own process
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setenv("PMI_RANK", "0")  # an MPI launcher's variable: not passed to the child
    assert "PMI_RANK" not in p3.child_environment()
    x, cells, region = kinked
    with pytest.raises(p3.NetgenChildFailed, match=r"(signal \d+|exit status)[\s\S]*more elements on face"):
        p3.refill_in_child(p3.skeleton(x, cells, region), 0.1)
    assert not os.listdir(str(tmp_path))  # its temporary directory, under $TMPDIR, removed


def _linear(x: np.ndarray) -> np.ndarray:
    return np.asarray(1.0 + 0.3 * x[0] - 0.2 * x[1] + 0.5 * x[2])


def _fields(geometry: MultiCompartmentGeometry) -> dict[str, dict[str, fem.Function]]:
    out: dict[str, dict[str, fem.Function]] = {}
    for name in ("cyto", "ext", "pm"):
        f = fem.Function(fem.functionspace(geometry.mesh_of(name), ("Lagrange", 1)), name=f"c_{name}")
        f.interpolate(_linear)
        out[name] = {f"c_{name}": f}
    return out


@pytest.mark.parametrize("h", [0.3, 0.2])
def test_an_unmoved_remesh_keeps_every_field_and_the_csg_refill_is_sized_as_realized(h: float) -> None:
    # A2: the CSG route's refill graded as realized, capped at maxh = 2h; its tetrahedra within 1.2× of the realized
    # mesh's. Every region and the membrane kept exactly: a linear field reproduced, each total to round-off, the
    # membrane's values copied bit for bit.
    geometry = realize_multi_compartment(_ball_in_box(), h=h)
    assert geometry.route == "csg"
    fields = _fields(geometry)
    remeshed = p3.remesh_moving_partition(geometry, _ball_in_box(), fields, h=h)
    report = remeshed.report
    assert report is not None and report.maxh == pytest.approx(2.0 * h)
    built = int(geometry.parent_mesh.topology.index_map(3).size_global)
    print(f"h = {h}: realized {built} tetrahedra, refill {report.refill_tets} ({report.refill_tets / built:.3f}x)")
    assert report.refill_tets <= 1.2 * built
    for name in ("cyto", "ext", "pm"):
        new = remeshed.fields[f"c_{name}"]
        exact = fem.Function(new.function_space)
        exact.interpolate(_linear)
        assert np.abs(new.x.array - exact.x.array).max() < 1e-10, name
        before, after = p3._totals(fields[name][f"c_{name}"]), p3._totals(new)
        assert after[0] == pytest.approx(before[0], rel=1e-12), name
    # the membrane's nodes, bit for bit (its mesh's own coordinates: `tabulate_dof_coordinates` evaluates the
    # coordinate map and may differ by an ulp), and its species' values copied bit for bit
    old_x = geometry.mesh_of("pm").geometry.x
    new_x = remeshed.geometry.mesh_of("pm").geometry.x
    assert np.array_equal(old_x[np.lexsort(old_x.T)], new_x[np.lexsort(new_x.T)])
    old_pm, new_pm = fields["pm"]["c_pm"], remeshed.fields["c_pm"]
    _, twin = cKDTree(old_pm.function_space.tabulate_dof_coordinates()).query(
        new_pm.function_space.tabulate_dof_coordinates()
    )
    assert np.array_equal(new_pm.x.array, old_pm.x.array[twin])


def test_the_membrane_limits_are_relative_to_the_membrane_as_built() -> None:
    built = front.MembraneMeasures(longest_edge=0.3, shortest_edge=0.05, min_quality=0.25)
    baseline = front.FrontBaseline("pm", built, 20.0, 0.1, 0.05, 0.2)
    front.check_membrane(built, baseline, "at t = 0")  # an image-like membrane does not stop as built
    front.check_membrane(front.MembraneMeasures(0.59, 0.026, 0.126), baseline, "at t = 1")
    for now, what in (
        (front.MembraneMeasures(0.61, 0.05, 0.25), "longest edge"),
        (front.MembraneMeasures(0.3, 0.024, 0.25), "shortest edge"),
        (front.MembraneMeasures(0.3, 0.05, 0.12), "quality"),
    ):
        with pytest.raises(front.MembraneDegraded, match=f"{what}[\\s\\S]*does not yet remesh its moving membrane"):
            front.check_membrane(now, baseline, "at t = 2")
    # the absolute floor: a membrane as built at quality 0.9 stops at 0.45; one at 0.15 stops at 0.1, not 0.075
    with pytest.raises(front.MembraneDegraded, match="quality"):
        front.check_membrane(front.MembraneMeasures(0.3, 0.05, 0.095), replace_quality(baseline, 0.15), "at t = 3")


def replace_quality(baseline: front.FrontBaseline, quality: float) -> front.FrontBaseline:
    from dataclasses import replace

    return replace(baseline, as_built=replace(baseline.as_built, min_quality=quality))


def test_an_image_membrane_does_not_stop_as_built() -> None:
    # A3, on a 3D image partition (realized here, refused by the runner until increment 2): its SurfaceNets membrane
    # has edges under h/4 as built, so an absolute h/4 test would stop it at t = 0; the relative limits do not
    h = 0.2
    geometry = realize_multi_compartment(_image_ball(21), h=h)  # voxels of h/2, as spike S2
    assert geometry.route == "label"
    traces = {"u": fem.Function(fem.functionspace(geometry.mesh_of("cyto"), ("Lagrange", 1)))}
    motion = MovingPartition(_rotating(), geometry, "pm", traces=traces)
    baseline = motion.baseline
    assert isinstance(baseline, front.FrontBaseline) and geometry.front_baseline is baseline
    built = baseline.as_built
    print(
        f"image membrane as built: edges {built.shortest_edge:.3g}–{built.longest_edge:.3g} (h = {h}), quality "
        f"{built.min_quality:.3g}; realized smallest dihedral {baseline.realized_min_dihedral:.3g}°"
    )
    assert built.shortest_edge < 0.25 * h  # the absolute test would have fired at t = 0
    front.check_membrane(motion.membrane_measures(), baseline, "at t = 0")
    motion.advance(0.02, 0.02)  # a small rigid rotation: no limit fires
    assert geometry.front_baseline is baseline


def test_the_contact_check_measures_the_gap_to_another_membrane_the_box_and_itself() -> None:
    # two unit-sphere-like octahedra 0.3 apart, in a box: the gap is exact to the triangles
    def octahedron(centre: np.ndarray, r: float) -> tuple[np.ndarray, np.ndarray]:
        x = centre + r * np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype=float)
        tris = np.array(
            [[0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4], [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5]], dtype=np.int64
        )
        return x, tris

    x, tris = octahedron(np.zeros(3), 0.5)
    ox, otri = octahedron(np.array([1.1, 0.0, 0.0]), 0.3)
    box = (np.full(3, -2.0), np.full(3, 2.0))
    check = front.ContactCheck3D(x, tris, {"nm": (ox, otri)}, box, h=1.0)
    assert check.initial_gap == pytest.approx(0.3)
    assert check.threshold == pytest.approx(0.15)
    gap, what = check.gap(x + np.array([0.2, 0.0, 0.0]))
    assert what == "membrane 'nm'" and gap == pytest.approx(0.1)
    with pytest.raises(Exception, match=r"has come within 0\.1 of membrane 'nm'"):
        check.check(x + np.array([0.2, 0.0, 0.0]), "at t = 1", "pm")
    assert check.gap(x + np.array([0.0, 0.0, 1.45]))[1] == "the box"
    # a neck: the octahedron squeezed flat in z, its two apexes facing across the inside
    flat = x.copy()
    flat[4, 2], flat[5, 2] = 0.05, -0.05
    gap, what = check.gap(flat)
    # exactly to the opposite apex's faces: the plane through (0.5, 0, 0), (0, 0.5, 0), (0, 0, -0.05), at
    # 0.025 / |(-0.025, -0.025, 0.25)| from (0, 0, 0.05)
    assert what == "itself" and gap == pytest.approx(0.025 / math.sqrt(2 * 0.025**2 + 0.25**2), rel=1e-12)


def test_a_partition_too_large_for_rank_0_is_refused_by_name(monkeypatch: pytest.MonkeyPatch) -> None:
    # decision 6 (b): the gathered parent past the realization's serial limit is not remeshed
    geometry = realize_multi_compartment(_ball_in_box(), h=0.4)
    monkeypatch.setattr(p3, "_MAX_IMAGE_TETS", 100)
    with pytest.raises(p3.PartitionTooLarge, match="more than the 1e\\+02 one process may remesh"):
        p3.remesh_partition_3d(geometry, _ball_in_box(), h=0.4)


def test_a_refill_that_swaps_two_regions_is_a_changed_skeleton() -> None:
    # the same triangles with the regions beside them exchanged: caught by the skeleton check, not by a later total
    x, cells, region = _kinked(0.3, kink=1.0)  # unmoved
    boundary = p3.skeleton(x, cells, region)
    material = (region + 1).astype(np.int32)
    p3.check_skeleton_kept(boundary, x.copy(), cells, material)
    with pytest.raises(p3.SkeletonChanged, match="regions beside them"):
        p3.check_skeleton_kept(boundary, x.copy(), cells, (3 - material).astype(np.int32))


def test_the_orientation_check_holds_far_from_the_origin() -> None:
    # the triple products are taken about the skeleton's corner: a partition shifted by 1e6 is still consistent
    x, cells, region = _kinked(0.3, kink=1.0)
    x = x + 1.0e6
    p3.check_orientation(p3.skeleton(x, cells, region), region, p3.tetrahedron_volumes(x, cells))


def _two_nuclei() -> GeometryDescription:
    ball = "(geom.x[0] {} 0.25)**2 + geom.x[1]**2 + geom.x[2]**2 < 0.0225"
    return GeometryDescription(
        name="cell",
        dim=3,
        extent=(2.0, 2.0, 2.0),
        origin=(-1.0, -1.0, -1.0),
        subvolumes=(
            SubVolume(name="n1", type="analytic", expression=ball.format("-")),
            SubVolume(name="n2", type="analytic", expression=ball.format("+")),
            SubVolume(name="cyto", type="analytic", expression="geom.x[0]**2 + geom.x[1]**2 + geom.x[2]**2 < 0.36"),
            SubVolume(name="ext", type="analytic", expression="1.0"),
        ),
        surfaces=(
            SurfaceClass(name="m1", inside="n1", outside="cyto"),
            SurfaceClass(name="m2", inside="n2", outside="cyto"),
            SurfaceClass(name="pm", inside="cyto", outside="ext"),
        ),
    )


def _cells_by_coordinates(mesh: Any) -> np.ndarray:
    """A tetrahedral mesh's cells as sorted corner coordinates, sorted: equal arrays are the same tetrahedra."""
    n = mesh.topology.index_map(3).size_local
    corners = np.asarray(mesh.geometry.x)[np.asarray(mesh.geometry.dofmap)[:n]]
    keyed = np.array([c[np.lexsort(c.T[::-1])].ravel() for c in corners])
    return keyed[np.lexsort(keyed.T[::-1])]


def test_compartments_no_moving_surface_bounds_are_kept_exactly() -> None:
    # Jim, 2026-12-13, option (b): with pm moving, cyto and ext are refilled; the two nuclei keep their tetrahedra,
    # coordinates and species values bit for bit; the stitched skeleton is the old one, region pairs included
    description = _two_nuclei()
    geometry = realize_multi_compartment(description, h=0.15)
    fields: dict[str, dict[str, fem.Function]] = {}
    for name in ("n1", "n2", "cyto"):
        f = fem.Function(fem.functionspace(geometry.mesh_of(name), ("Lagrange", 1)), name=f"c_{name}")
        f.interpolate(_linear)
        fields[name] = {f"c_{name}": f}
    assert p3.refilled_regions(description, ["pm"]) == {2, 3}
    remeshed = p3.remesh_moving_partition(geometry, description, fields, h=0.15, moving=["pm"])
    report = remeshed.report
    assert report is not None
    kept = sum(int(geometry.mesh_of(n).topology.index_map(3).size_global) for n in ("n1", "n2"))
    assert report.kept_tets == kept
    print(f"two nuclei: {report.kept_tets} tetrahedra kept, {report.refill_tets} refilled")
    for name in ("n1", "n2"):
        assert np.array_equal(
            _cells_by_coordinates(remeshed.geometry.mesh_of(name)), _cells_by_coordinates(geometry.mesh_of(name))
        )
        old, new = fields[name][f"c_{name}"], remeshed.fields[f"c_{name}"]
        _, twin = cKDTree(old.function_space.tabulate_dof_coordinates()).query(
            new.function_space.tabulate_dof_coordinates()
        )
        assert np.array_equal(new.x.array, old.x.array[twin])
        assert remeshed.kinds[f"c_{name}"] == "kept"
    assert remeshed.kinds["c_cyto"] in ("projection", "lumped")


def _dilution_rate_errors(h: float, velocity: str) -> tuple[float, float]:
    """Each membrane node's dilution rate under one tiny move by ``velocity`` (as `MovingPartition` prepares it) and
    the moment carry (ρ = 1 before, M_new ρ_new = M_old 1 after), against the exact 2a/R on the realized ball: the
    largest and the L2 (by node mass) relative error. No time-stepping."""

    from dataclasses import replace

    from scipy.sparse.linalg import spsolve

    from vcell_fenics.formalism.schema import MotionPrescribedVelocity

    a, dt = 0.2, 1.0e-6
    geometry = realize_multi_compartment(_ball_in_box(), h=h)
    md = _rotating()
    md = replace(
        md,
        subdomains=[
            replace(s, motion=MotionPrescribedVelocity(velocity=velocity)) if s.name == "pm" else s
            for s in md.subdomains
        ],
    )
    motion = MovingPartition(md, geometry, "pm", traces={})
    motion.prepare(dt, dt)
    space = motion.membrane_mesh_velocity.function_space
    shift = dt * motion.membrane_mesh_velocity.x.array.reshape((-1, 3))
    mesh = geometry.mesh_of("pm")
    n = mesh.topology.index_map(2).size_local
    x = np.asarray(mesh.geometry.x, dtype=np.float64)
    triangles = np.asarray(mesh.geometry.dofmap, dtype=np.int64)[:n]
    _, dof_of_node = cKDTree(space.tabulate_dof_coordinates()).query(x)
    moved = x + shift[dof_of_node]
    m_old, m_new = p3._triangle_mass(x, triangles), p3._triangle_mass(moved, triangles)
    rho = spsolve(m_new.tocsc(), m_old @ np.ones(len(x)))
    exact = 2.0 * a / 0.5
    error = ((1.0 - rho) / dt - exact) / exact
    weights = np.asarray(m_old.sum(axis=1)).ravel()
    return float(np.abs(error).max()), float(np.sqrt(np.sum(weights * error**2) / weights.sum()))


def test_a_known_limitation_the_discrete_normal_makes_the_3d_dilution_locally_inconsistent() -> None:
    # Recorded, not a fix (Jim, 2026-12-13, E (b)): moving the membrane's nodes by a·(discrete vertex normal) gives
    # each node a dilution rate wrong by O(1) relative, its largest error not falling with h (measured 0.44, 0.09,
    # 0.34 at h = 0.2, 0.1, 0.05; Dziuk–Elliott: the normal is only first order at the nodes, its surface divergence
    # zeroth). The same move by the smooth field a·x/|x| evaluated at the nodes is exact here (6e-7: the Δt only).
    # So a 3D front reading geom.normal with species on its membrane is refused by the runner, native or VCell (ADR 029
    # decision 7) until ADR 029's fitted normal lands.
    r = "sqrt(geom.x[0]**2 + geom.x[1]**2 + geom.x[2]**2)"
    radial = f"[0.2 * geom.x[0] / {r}, 0.2 * geom.x[1] / {r}, 0.2 * geom.x[2] / {r}]"
    largest = {h: _dilution_rate_errors(h, "0.2 * geom.normal")[0] for h in (0.2, 0.1, 0.05)}
    print("the discrete normal's largest dilution-rate error:", {h: f"{e:.3f}" for h, e in largest.items()})
    assert min(largest.values()) > 0.05  # an O(1) relative error at every h
    assert largest[0.05] > 0.5 * largest[0.2]  # not converging
    smooth, _ = _dilution_rate_errors(0.1, radial)
    print(f"the smooth radial field's: {smooth:.1e}")
    assert smooth < 1e-5
