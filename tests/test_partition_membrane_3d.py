"""The moving membrane renewed inside a 3D partition remesh, piece by piece (vcell-fenics ADR 028 increment 2b):
the membrane taken out of the skeleton and put back, the remesh's stops by name (the global area stop, the local stop
τ on max |c_const − 1|, A3's quality floor, the contact threshold), a whole remesh with the membrane renewed (every
total kept, the compartments beside it by the sliver correction, its species by the surface transfer), the pending
half-move carried to the new vertices' provenance (A1), and the trigger that asks for it
(`MovingPartition.degraded`)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from dolfinx import fem
from scipy.spatial import cKDTree

from tests.test_partition_remesh_3d import _ball_in_box, _rotating
from vcell_fenics.backend import partition_front_3d as front
from vcell_fenics.backend import partition_membrane_3d as pm3
from vcell_fenics.backend import partition_remesh_3d as p3
from vcell_fenics.backend.label_surfaces import LabelBoundary
from vcell_fenics.backend.moving_partition import MovingPartition, PendingMove
from vcell_fenics.backend.multi_compartment import MultiCompartmentGeometry, realize_multi_compartment
from vcell_fenics.core.surface_remesh import enclosed_volume


def _whole(h: float) -> tuple[LabelBoundary, np.ndarray, np.ndarray, np.ndarray]:
    geometry = realize_multi_compartment(_ball_in_box(), h=h)
    x, cells, region = p3.gather_partition(geometry)
    return p3.skeleton(x, cells, region), x, cells, region


def _baseline(**changes: float) -> front.FrontBaseline:
    built = front.MembraneMeasures(longest_edge=0.3, shortest_edge=0.05, min_quality=0.8)
    baseline = front.FrontBaseline("pm", built, 20.0, 0.1, 0.05, 0.2)
    return replace(baseline, **changes)  # type: ignore[arg-type]


def test_the_membrane_is_taken_out_of_the_skeleton_and_put_back() -> None:
    whole, x, cells, region = _whole(0.2)
    xo, to, mask = pm3.membrane_of(whole, 0, 1)  # cyto (0) inside, ext (1) outside
    volume = p3.tetrahedron_volumes(x, cells)
    # a closed surface oriented out of the inside compartment: it encloses exactly that compartment's cells
    assert enclosed_volume(xo, to) == pytest.approx(float(volume[region == 0].sum()), rel=1e-12)
    put_back = pm3.replace_membrane(whole, mask, xo, to, 0, 1)
    p3.check_orientation(put_back, region, volume)
    # every other face kept, bit for bit, with its region pair
    old = {
        (tuple(map(tuple, whole.points[e])), tuple(p))
        for e, p in zip(whole.elements[~mask], whole.pairs[~mask], strict=True)
    }
    keep = ~pm3.membrane_of(put_back, 0, 1)[2]
    new = {
        (tuple(map(tuple, put_back.points[e])), tuple(p))
        for e, p in zip(put_back.elements[keep], put_back.pairs[keep], strict=True)
    }
    assert old == new


def test_the_suggested_h_errs_fine() -> None:
    # at the groove study's rate, the h at which the measured value falls to half its bound, rounded down
    assert pm3.suggested_h(0.2, 0.116, 0.1, 1.4) == pytest.approx(0.1)  # 0.2 (0.05 / 0.116)^(1/1.4) = 0.1096
    assert pm3.suggested_h(1.0, 1.0, 0.1, 1.4) == pytest.approx(0.11)  # 0.05^(1/1.4) = 0.118


@pytest.mark.parametrize(
    ("patch", "baseline", "error", "words"),
    [
        ({"LOCAL_STOP": 1e-9}, None, pm3.MembraneRemeshTooCoarse, r"at t = 1\.5: .*max \|c_const − 1\|.*try h ≤"),
        ({"AREA_STOP": 1e-12}, None, pm3.MembraneRemeshTooCoarse, r"at t = 1\.5: .*changed its area.*try h ≤"),
        ({"LOCAL_STOP": 10.0}, {"as_built": front.MembraneMeasures(0.3, 0.05, 1.9)}, pm3.MembraneRemeshTooPoor, "0.95"),
        ({"LOCAL_STOP": 10.0}, {"contact_threshold": 0.6}, pm3.MembraneRemeshContact, "comes within"),
    ],
)
def test_the_membrane_remesh_stops_by_name(
    monkeypatch: pytest.MonkeyPatch,
    patch: dict[str, float],
    baseline: dict[str, object] | None,
    error: type[Exception],
    words: str,
) -> None:
    whole, *_ = _whole(0.2)
    for name, value in patch.items():
        monkeypatch.setattr(pm3, name, value)
    given = _baseline(**baseline) if baseline is not None else None  # type: ignore[arg-type]
    with pytest.raises(error, match=words):
        pm3.remesh_membrane(
            whole, whole, membrane="pm", inside=0, outside=1, h=0.2, baseline=given, why="a test", t=1.5
        )


def _fields(geometry: MultiCompartmentGeometry) -> dict[str, dict[str, fem.Function]]:
    out: dict[str, dict[str, fem.Function]] = {}
    for name, value in (("cyto", lambda x: 1.0 + x[0]), ("ext", lambda x: 1.0 + x[1]), ("pm", lambda x: 2.0 + x[2])):
        f = fem.Function(fem.functionspace(geometry.mesh_of(name), ("Lagrange", 1)), name=f"c_{name}")
        f.interpolate(value)
        out[name] = {f"c_{name}": f}
    return out


def _pending(geometry: MultiCompartmentGeometry) -> PendingMove:
    """A pending move on the membrane with an affine displacement, so its interpolation is exact anywhere."""

    V = fem.functionspace(geometry.mesh_of("pm"), ("Lagrange", 1))
    points = V.tabulate_dof_coordinates()[:, :3].copy()
    tdim = V.mesh.topology.dim
    cells = np.asarray(V.dofmap.list)[: V.mesh.topology.index_map(tdim).size_local].astype(np.int64)
    return PendingMove(0.5, 0.025, points, _affine(points), cells)


def _affine(x: np.ndarray) -> np.ndarray:
    a = np.array([[0.01, 0.02, 0.0], [-0.02, 0.01, 0.005], [0.0, 0.003, 0.02]])
    return np.asarray(x @ a.T + np.array([0.001, -0.002, 0.0005]))


def test_a_remesh_that_renews_the_membrane_keeps_every_total_and_carries_the_pending_move() -> None:
    h = 0.1
    description = _ball_in_box()
    geometry = realize_multi_compartment(description, h=h)
    fields = _fields(geometry)
    pending = _pending(geometry)
    remeshed = p3.remesh_moving_partition(
        geometry, description, fields, h=h, moving=["pm"], membrane_policy="always", t=0.5, pending=pending
    )
    report = remeshed.report
    assert report is not None and report.membrane is not None and report.surface is not None
    print(report.membrane.line())
    print(remeshed.kinds)
    surface = report.surface
    # every total kept to round-off: the compartments beside the membrane by the sliver correction, the membrane's
    # species by the conservative surface transfer
    for name, (before, after) in remeshed.totals.items():
        assert after == pytest.approx(before, rel=1e-12), name
    assert "sliver correction" in remeshed.kinds["c_cyto"] and "sliver correction" in remeshed.kinds["c_ext"]
    assert remeshed.kinds["c_pm"].startswith("surface")
    # the new membrane is the remeshed surface, node for node
    new_x = remeshed.geometry.mesh_of("pm").geometry.x
    distance, _ = cKDTree(surface.new_points).query(new_x)
    assert distance.max() == 0.0 and len(new_x) == len(surface.new_points)
    # the pending move at each new vertex: the prepared displacement at its provenance, before the volume offset
    carried = remeshed.pending
    assert isinstance(carried, PendingMove)
    on_old = np.einsum(
        "nk,nkd->nd", surface.barycentric, surface.old_points[surface.old_triangles[surface.old_triangle]]
    )
    assert np.abs(carried.displacement - _affine(on_old)).max() < 1e-14
    assert np.array_equal(carried.points, surface.new_points)
    # the baseline's edges are the renewed membrane's from now on; its quality floor stays the realized one
    assert remeshed.geometry.front_baseline is None  # none measured yet (no MovingPartition ran on it)


def test_a_membrane_past_its_limits_asks_for_a_remesh_where_the_run_can_remesh() -> None:
    geometry = realize_multi_compartment(_ball_in_box(), h=0.2)
    traces = {"u": fem.Function(fem.functionspace(geometry.mesh_of("cyto"), ("Lagrange", 1)))}
    motion = MovingPartition(_rotating(), geometry, "pm", traces=traces)
    assert not motion.degraded()
    tight = front.MembraneMeasures(0.01, 0.0, 0.0)  # every edge now past twice its "as built" longest
    motion.baseline = replace(motion.baseline, as_built=tight)
    motion.remesh_membrane = True
    assert motion.degraded()
    assert motion.last_trigger.startswith("the moving membrane has degraded: its longest edge")
    # where the run cannot remesh, the same limits stop it after the move, by name (increment 1)
    motion.remesh_membrane = False
    assert not motion.degraded()
    with pytest.raises(front.MembraneDegraded, match="cannot remesh it"):
        motion.advance(0.01, 0.01)


def test_the_rebased_baseline_keeps_the_realized_quality_floor() -> None:
    baseline = _baseline()
    now = front.MembraneMeasures(0.4, 0.02, 0.35)
    rebased = front.rebased(baseline, now)
    assert rebased.as_built.longest_edge == 0.4 and rebased.as_built.shortest_edge == 0.02
    assert front.quality_floor(rebased) == front.quality_floor(baseline) == pytest.approx(0.4)
    assert rebased.realized_min_dihedral == baseline.realized_min_dihedral
    assert rebased.contact_threshold == baseline.contact_threshold


# --- the code review's findings (2026-12-15) -----------------------------------------------------------------------


def test_the_renewal_loop_guard_counts_strides_across_segments() -> None:
    from vcell_fenics.runner import RenewalGuard, RunError

    guard = RenewalGuard()
    guard.segment(0)
    guard.renewed(1.0, "pm")  # the first renewal
    guard.segment(12)  # strides on the renewed membrane, then a volume-only remesh with a pending half
    guard.segment(0)  # the next segment stops at its first half-move: the strides before it still count
    guard.renewed(1.6, "pm")
    guard.segment(0)
    with pytest.raises(RunError, match=r"MembraneRemeshLoop at t = 1\.65: .*last renewed at t = 1\.6"):
        guard.renewed(1.65, "pm")


def _tight(geometry: MultiCompartmentGeometry) -> None:
    """A baseline the membrane has already passed: every edge longer than twice the "as built" longest."""
    geometry.front_baseline = front.FrontBaseline("pm", front.MembraneMeasures(0.01, 0.0, 0.0), 10.0, 0.1, 0.05, 0.2)


def test_a_driver_that_does_not_renew_the_membrane_still_stops_by_name() -> None:
    # the review: the remesh trigger must follow the remesh's policy, so a driver whose remesh never renews the
    # membrane (the default) stops by name, as in increment 1, rather than remeshing without end
    from vcell_fenics.backend.multi_compartment import integrate_multi_compartment

    geometry = realize_multi_compartment(_ball_in_box(), h=0.2)
    _tight(geometry)
    with pytest.raises(front.MembraneDegraded, match="cannot remesh it"):
        integrate_multi_compartment(
            _rotating(), geometry, t_final=0.05, motion_membrane="pm", stride_ends=[0.025, 0.05], stop_for_remesh=True
        )
    geometry = realize_multi_compartment(_ball_in_box(), h=0.2)
    _tight(geometry)
    result = integrate_multi_compartment(
        _rotating(),
        geometry,
        t_final=0.05,
        motion_membrane="pm",
        stride_ends=[0.025, 0.05],
        stop_for_remesh=True,
        renew_membrane=True,
    )
    assert result.needs_remesh


def test_the_membrane_transfer_needs_a_one_to_one_node_match() -> None:
    from types import SimpleNamespace

    geometry = realize_multi_compartment(_ball_in_box(), h=0.2)
    V = fem.functionspace(geometry.mesh_of("pm"), ("Lagrange", 1))
    f = fem.Function(V, name="c")
    points = V.tabulate_dof_coordinates()[:, :3].copy()
    extra = np.vstack([points, [[0.0, 0.0, 0.5]]])  # one point too many on the old surface
    remesh = SimpleNamespace(old_points=extra, new_points=points, transfer=None)
    with pytest.raises(p3.SkeletonChanged, match="one to one"):
        p3.transfer_membrane_remeshed({"c": f}, V, remesh)


def test_a_renewal_before_the_run_keeps_the_realized_contact_gap() -> None:
    # A7: the renewed membrane is checked against the realized membrane's gap and threshold, and the run's contact
    # baseline is taken from the realized gap (a renewal that narrowed it cannot lower its own threshold)
    description = _ball_in_box()
    geometry = realize_multi_compartment(description, h=0.2)
    renewed, report = p3.remesh_partition_3d(
        geometry, description, h=0.2, moving=["pm"], membrane_policy="always", membrane_stops=False
    )
    assert report.membrane is not None and report.membrane.realized_gap is not None
    assert renewed.realized_contact_gap == report.membrane.realized_gap
    traces = {"u": fem.Function(fem.functionspace(renewed.mesh_of("cyto"), ("Lagrange", 1)))}
    motion = MovingPartition(_rotating(), renewed, "pm", traces=traces)
    assert motion.baseline.contact_gap == pytest.approx(report.membrane.realized_gap)
