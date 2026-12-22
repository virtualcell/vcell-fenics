"""The moving cell's time-step guard (vcell-fenics ADR 030): the stability estimate `ẑ` (decision 2), the rule and
its memory (decisions 2 and 3), the restore of a rejected stride, the named stop (decision 6), the helpful stop on
the other moving routes (decision 5), and the records (decision 6).

The fast tests use the self-contained models of `tests/test_moving_cell_species.py` (E3's growing front carrying a
species `m`) and `tests/test_moving_cell.py` (the material disk with a tension). At `Δt = 0.05` E3's front reads
`ẑ ≈ −1.85` on its first stride (measured 2026-12-14, `λ ≈ −37`), past `z_target`, so the guard caps it there."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import ufl
from dolfinx import fem

from vcell_fenics.backend import front_step, step_guard
from vcell_fenics.backend.discrete import MeshTangled
from vcell_fenics.backend.moving_cell import integrate_moving_cell
from vcell_fenics.backend.moving_partition import FrontCannotAdvance, MovingPartition
from vcell_fenics.backend.multi_compartment import integrate_multi_compartment, realize_multi_compartment
from vcell_fenics.backend.step_guard import Estimate, StepGuard, StepGuardExhausted, estimate
from vcell_fenics.formalism import load_dict

from .test_moving_cell import _disk_rate
from .test_moving_cell_species import _disk, _front, _material, _strides

# -- the estimate (decision 2) ---------------------------------------------------------------------------------------


def _circle(n: int = 40) -> tuple[np.ndarray, np.ndarray]:
    theta = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    points = np.column_stack((np.cos(theta), np.sin(theta)))
    edges = np.column_stack((np.arange(n), (np.arange(n) + 1) % n))
    return points, edges


def test_a_linear_mode_reads_its_own_z() -> None:
    """`D₂ − D₁ = z·D₁` for a linear mode, so `ẑ = z` exactly, with its sign; no complex flag."""
    points, edges = _circle()
    d1 = 0.01 * points * (1.0 + 0.3 * points[:, :1])  # a dilation with an odd mode
    for z in (-2.5, -0.57, 0.4):
        found = estimate(points, d1, (1.0 + z) * d1, edges)
        assert found.z == pytest.approx(z, rel=1e-12)
        assert found.complex_flag == pytest.approx(0.0, abs=1e-12)


def test_the_fronts_rigid_motion_is_not_read_as_instability() -> None:
    """A translation and a rotation of the whole front are removed from `D₁` and from `D₂ − D₁`; a cell at rest
    (only rigid motion left) meets the floor and reads `ẑ ≈ 0`."""
    points, edges = _circle()
    dilation = 0.01 * points
    rigid = np.array([0.3, -0.2]) + 0.5 * np.column_stack((-points[:, 1], points[:, 0]))
    found = estimate(points, dilation + rigid, 0.2 * dilation + 3.0 * rigid, edges)
    assert found.z == pytest.approx(-0.8, rel=1e-12)
    at_rest = estimate(points, rigid, -rigid, edges)
    assert abs(at_rest.z) < 1e-10 and at_rest.complex_flag < 1e-10


def test_a_change_orthogonal_to_the_first_half_flags_a_complex_lambda() -> None:
    points, edges = _circle()
    d1 = 0.01 * points * np.cos(2.0 * np.arctan2(points[:, 1], points[:, 0]))[:, None]
    turned = 0.01 * points * np.sin(2.0 * np.arctan2(points[:, 1], points[:, 0]))[:, None]
    found = estimate(points, d1, d1 + turned, edges)
    assert abs(found.z) < 1e-12 and found.complex_flag == pytest.approx(1.0, rel=1e-9)


def _sphere(n: int = 800) -> tuple[np.ndarray, np.ndarray]:
    """A unit sphere's Fibonacci points and the edges of their convex hull."""
    from scipy.spatial import ConvexHull

    k = np.arange(n) + 0.5
    z = 1.0 - 2.0 * k / n
    phi = math.pi * (1.0 + math.sqrt(5.0)) * k
    points = np.column_stack((np.sqrt(1.0 - z * z) * np.cos(phi), np.sqrt(1.0 - z * z) * np.sin(phi), z))
    triangles = ConvexHull(points).simplices
    edges = np.unique(
        np.sort(np.vstack([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]), axis=1), axis=0
    )
    return points, edges


def test_the_rigid_fit_recovers_a_3d_rigid_motion_exactly() -> None:
    """ADR 031 decision 5: the least-squares translation and rotation (`I ω = Σ r × d′`, `r` centred) of a rigid
    displacement are that motion, off-centre as well; the 2D fit is the scalar one."""
    points, _ = _sphere(200)
    points = points + np.array([0.3, -1.0, 2.0])
    translation, omega = np.array([0.1, -0.2, 0.05]), np.array([0.3, -0.7, 0.2])
    rigid = translation + np.cross(omega, points - points.mean(axis=0))
    fit = step_guard.rigid_fit(points, rigid)
    assert np.allclose(fit.translation, translation, atol=1e-14) and np.allclose(fit.rotation, omega, atol=1e-13)
    assert np.allclose(fit.at(points), rigid, atol=1e-14)
    circle, _ = _circle()
    turn = 0.4 * np.column_stack((-circle[:, 1], circle[:, 0]))
    assert np.allclose(step_guard.rigid_fit(circle, turn).rotation, [0.0, 0.0, 0.4], atol=1e-14)


@pytest.mark.parametrize("axis", [(0.0, 0.0, 1.0), (0.0, 1.0, 0.0)])
@pytest.mark.parametrize("omega", [0.0, 0.1, 0.3])
def test_a_turning_3d_cell_is_not_misread_as_neutral(axis: tuple[float, float, float], omega: float) -> None:
    """ADR 031 X2: a translating, turning sphere with a stiff P2 shape mode (`λ = −11`, `Δt = 0.15`, so `z = −1.65`);
    with the six rigid modes removed `ẑ` stays within 2 % of `z` at `ω ≤ 0.3` (measured −1.637 to −1.672; X2: −1.64 to
    −1.67), where removing the translation alone reads −0.82 to −0.84 at `ω = 0.3` (measured with this mode; X2's
    script −0.51): the turning cell's stiff mode would read as nearly neutral."""
    sphere, edges = _sphere()
    lam, dt, amplitude = -11.0, 0.15, 0.05
    speed, w = np.array([0.9, 0.0, 0.0]), omega * np.asarray(axis)
    points = sphere * (1.0 + amplitude * 0.5 * (3.0 * sphere[:, 2:3] ** 2 - 1.0))  # the P2 mode's shape

    def front(x: np.ndarray, t: float) -> np.ndarray:
        """The cell's translation and turn about its moving centre, and the shape relaxing on the unit sphere."""
        r = x - speed * t
        radius = np.linalg.norm(r, axis=1, keepdims=True)
        out: np.ndarray = speed + np.cross(w, r) + lam * (radius - 1.0) * r / radius
        return out

    d1 = 0.5 * dt * front(points, 0.0)
    d2 = 0.5 * dt * (2.0 * front(points + d1, 0.5 * dt) - front(points, 0.0))
    found = estimate(points, d1, d2, edges)
    assert found.z == pytest.approx(lam * dt, rel=0.02), found.z


# -- the rule and the memory (decisions 2 and 3) ---------------------------------------------------------------------


def test_the_rule_accepts_shrinks_and_rejects_and_remembers() -> None:
    guard = StepGuard(t_final=6.0)
    assert guard.judge(0.0, 0.1, Estimate(-0.5, 0.0, ()), "C") == "accept"
    assert guard.lambda_hat == pytest.approx(5.0) and guard.shrunk == 0
    assert guard.judge(0.1, 0.1, Estimate(-1.5, 0.0, ()), "C") == "accept"  # accepted, the next shrunk
    assert guard.shrunk == 1 and guard.cap() == pytest.approx(1.0 / 15.0)
    assert guard.judge(0.2, 0.1, Estimate(0.6, 0.0, ()), "C") == "accept"  # growth is not a stability failure
    assert guard.judge(0.3, 1.0 / 15.0, Estimate(-2.0, 0.0, ()), "C") == "reject"
    assert guard.rejected == 1 and guard.lambda_hat == pytest.approx(30.0)
    guard.judge(0.3, 1.0 / 30.0, Estimate(-0.1, 0.0, ()), "C")
    assert guard.lambda_hat == pytest.approx(30.0)  # never decays
    summary = guard.summary()
    assert summary["strides_rejected"] == 1 and summary["strides_shrunk"] == 1 and summary["z_min"] == -2.0
    assert summary["z_min_t"] == pytest.approx(0.3) and summary["dt_smallest"] == pytest.approx(1.0 / 30.0)


def test_sub_strides_are_equal_and_land_on_the_requested_end() -> None:
    guard = StepGuard(t_final=6.0, lambda_hat=12.0)  # cap 1/12
    t, ends = 0.0, []
    while t < 0.25:
        t = guard.next_end(t, 0.25)
        ends.append(t)
    assert len(ends) == 3 and ends[-1] == 0.25
    assert np.allclose(np.diff([0.0, *ends]), 0.25 / 3, rtol=1e-12, atol=0.0)
    assert StepGuard(t_final=6.0).next_end(0.5, 0.75) == 0.75  # nothing learned: the requested stride


def test_the_floor_stops_by_name() -> None:
    """A chain of rejections whose step falls to a quarter of what its first rejection learned stops the run
    (decision 2's floor), as does a step below `1e-6·t_final`."""
    guard = StepGuard(t_final=6.0)
    with pytest.raises(StepGuardExhausted, match=r"cannot take a stable step at t = 0\.5.*Δt = "):
        length = 0.25
        for _ in range(20):
            assert guard.judge(0.5, length, Estimate(-2.0, 0.0, (0.1, 0.2)), "the moving cell 'cell'") == "reject"
            length = guard.cap()
    assert 2 <= guard.rejected <= 5
    tiny = StepGuard(t_final=1.0)
    with pytest.raises(StepGuardExhausted):
        tiny.judge(0.0, 1.0e-7, Estimate(-5.0, 0.0, ()), "C")


# -- the stride's restore (decision 2's list; decision 7) -------------------------------------------------------------


def _totals(geometry: Any, rows: list[float]) -> Any:
    def record(_t: float, fields: dict[str, fem.Function]) -> None:
        m = fields["m"]
        rows.append(float(np.real(fem.assemble_scalar(fem.form(m * ufl.dx(domain=m.function_space.mesh))))))

    return record


def _species_run(
    dt: float, guard: StepGuard, *, h: float = 0.3, t_final: float = 0.15
) -> tuple[np.ndarray, list[np.ndarray], list[float], Any]:
    geometry = realize_multi_compartment(_disk(), h=h)
    rows: list[float] = []
    ends = _strides(t_final, dt)
    front_step.reset()
    result = integrate_multi_compartment(
        load_dict(_front()),
        geometry,
        t_final=t_final,
        stride_ends=ends,
        output_times=[0.0, *ends],
        on_output=_totals(geometry, rows),
        motion_membrane="pm",
        step_guard=guard,
    )
    meshes = [geometry.parent_mesh, *(c.mesh for c in geometry.compartments.values())]
    meshes += [m.mesh for m in geometry.membranes.values()]
    return result.fields["m"].x.array.copy(), [m.geometry.x.copy() for m in meshes], rows, result


def test_a_redone_stride_reproduces_the_state_bit_for_bit() -> None:
    """A stride rejected (the test hook) and redone at the same step leaves the species, every mesh's coordinates,
    the velocity, the integrator's step count and the step record exactly as with no rejection: the restore list is
    complete (decision 7)."""
    plain_guard = StepGuard(t_final=0.15, z_target=math.inf, z_max=math.inf)
    m, coordinates, _, result = _species_run(0.05, plain_guard)
    record = front_step.run_maximum()
    asked = [0]

    def once_at(t: float) -> bool:
        asked[0] += 1
        return asked[0] == 2  # the second stride's first attempt

    hooked = StepGuard(t_final=0.15, z_target=math.inf, z_max=math.inf, force_redo=once_at)
    m2, coordinates2, _, result2 = _species_run(0.05, hooked)
    assert asked[0] == 4  # three strides and the redo
    assert np.array_equal(m, m2)
    assert all(np.array_equal(a, b) for a, b in zip(coordinates, coordinates2, strict=True))
    assert np.array_equal(result.velocity.x.array, result2.velocity.x.array)
    assert result.steps == result2.steps and result.strides == result2.strides == 3
    assert front_step.run_maximum() == record


def test_the_species_total_is_kept_through_rejected_and_shrunk_strides() -> None:
    """Conservation to round-off through rejections forced by a lowered `z_max` (decision 7)."""
    guard = StepGuard(t_final=0.15, z_target=0.3, z_max=0.5)
    _, _, rows, result = _species_run(0.05, guard)
    assert guard.rejected >= 1 and guard.accepted == result.strides > 3
    assert max(abs(total / rows[0] - 1.0) for total in rows) < 1e-11
    assert guard.lambda_hat * guard.smallest <= guard.z_target * (1.0 + 1e-12)


def test_below_the_limit_the_guard_changes_nothing() -> None:
    """With `|ẑ| ≤ z_target` on every stride the guard caps nothing: the run is the unguarded one, bit for bit. The
    unguarded run (`StepGuard.off`) is main's stride: E4-ZV at Δt = 0.05 to t = 1 through the CLI gave fields and
    coordinates identical to main `08268b6` (largest difference 0; ADR 030's implementation notes)."""
    m, coordinates, _, _ = _species_run(0.02, StepGuard(t_final=0.06), t_final=0.06)
    m2, coordinates2, _, _ = _species_run(
        0.02, StepGuard(t_final=0.06, z_target=math.inf, z_max=math.inf), t_final=0.06
    )
    assert np.array_equal(m, m2)
    assert all(np.array_equal(a, b) for a, b in zip(coordinates, coordinates2, strict=True))


def test_a_tension_redo_resolves_the_velocity_and_stays_on_the_area_ode(monkeypatch: pytest.MonkeyPatch) -> None:
    """ADR 023's material disk, its tension semi-implicit over the half-move: a redo at a shorter step re-solves
    `vⁿ` (decision 2), and the area still follows the disk's ODE as the unguarded test asserts."""
    from scipy.integrate import solve_ivp

    from vcell_fenics.backend.cell_force_balance import CellForceBalance

    lengths: list[float | None] = []
    original = CellForceBalance.solve

    def counted(self: CellForceBalance, t: float = 0.0, *, semi_implicit_dt: float | None = None) -> fem.Function:
        lengths.append(semi_implicit_dt)
        return original(self, t, semi_implicit_dt=semi_implicit_dt)

    monkeypatch.setattr(CellForceBalance, "solve", counted)
    geometry = realize_multi_compartment(_disk(1.2), h=0.15)
    area0 = geometry.sizes["cell"]
    guard = StepGuard(t_final=0.5, z_target=0.005, z_max=0.01)  # the disk reads ẑ ≈ −0.02 at Δt = 0.05
    md = load_dict(_material(with_species=False))
    result = integrate_moving_cell(md, geometry, "pm", t_final=0.5, stride_ends=_strides(0.5, 0.05), step_guard=guard)
    assert guard.rejected >= 1 and result.step_guard is guard
    first_redo = 2 * guard.accepted + 1  # the solves are vⁿ and v^{n+½} per stride and attempt, and one at the end
    assert result.solves > first_redo
    halves = {round(x, 12) for x in lengths if x is not None}
    assert len(halves) > 1  # vⁿ re-solved over the shorter half-move
    exact = solve_ivp(lambda _t, a: [_disk_rate(a[0])], (0.0, 0.5), [area0], rtol=1e-12, atol=1e-14).y[0, -1]
    assert abs(geometry.sizes["cell"] - exact) < 5e-3 * exact


def test_a_fresh_meshs_redo_that_tangles_cannot_advance(monkeypatch: pytest.MonkeyPatch) -> None:
    """A rejection on the first stride of a fresh mesh restores it as fresh: the redo's first move tangling still
    stops the run (ADR 016 decision 6)."""
    apply = MovingPartition.apply
    calls = [0]

    def tangles_on_the_redo(self: MovingPartition) -> None:
        calls[0] += 1
        if calls[0] == 2:  # the redo's first half-move (the rejected attempt made only its first)
            raise MeshTangled("forced")
        apply(self)

    monkeypatch.setattr(MovingPartition, "apply", tangles_on_the_redo)
    asked = [0]
    guard = StepGuard(t_final=0.1, force_redo=lambda _t: asked.__setitem__(0, asked[0] + 1) or asked[0] == 1)
    geometry = realize_multi_compartment(_disk(), h=0.3)
    with pytest.raises(FrontCannotAdvance, match=r"cannot advance at t = 0\.075"):
        integrate_multi_compartment(
            load_dict(_front()),
            geometry,
            t_final=0.1,
            stride_ends=[0.1],
            t_start=0.05,
            motion_membrane="pm",
            stop_for_remesh=True,
            step_guard=guard,
        )
    assert asked[0] == 1


# -- through the runner (decisions 5 and 6) ---------------------------------------------------------------------------


def _cli(tmp_path: Path, *flags: str) -> tuple[int, dict[str, Any]]:
    import yaml

    from vcell_fenics.cli import main

    from .test_moving_cell_species import _GEOMETRY

    (tmp_path / "geom.yaml").write_text(_GEOMETRY)
    (tmp_path / "math.yaml").write_text(yaml.safe_dump(_front()))
    out = tmp_path / "out"
    argv = ["--math", str(tmp_path / "math.yaml"), "--geometry", str(tmp_path / "geom.yaml"), "--out", str(out)]
    code = main([*argv, "--h", "0.3", *flags])
    summary = json.loads((out / "results.fenics" / "provenance" / "summary.json").read_text())
    return code, summary


def test_the_summary_and_the_log_carry_the_guards_record(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code, summary = _cli(tmp_path, "--dt", "0.05", "--t-final", "0.1", "--output-dt", "0.05")
    assert code == 0
    run = summary["run"]
    assert run["dt_requested"] == 0.05 and run["z_target"] == 1.0 and run["z_max"] == 1.8
    for key in ("strides_rejected", "strides_shrunk", "dt_effective", "dt_smallest", "lambda_hat", "z_min"):
        assert key in run, key
    assert run["dt_effective"] < 0.05  # E3's front at Δt = 0.05 reads ẑ ≈ −1.85: the guard caps it
    err = capsys.readouterr().err
    assert "the step guard caps the stride" in err and "since the last output" in err


def test_the_exhausted_guard_stops_by_name_with_its_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """With the floor raised the first rejection stops the run by name (decision 6); the failed run's summary
    carries the requested step and the guard's record."""
    monkeypatch.setattr(step_guard, "FLOOR_FACTOR", 1.0e-9)  # the floor raised above any step
    code, summary = _cli(tmp_path, "--dt", "0.1", "--t-final", "0.1")
    assert code != 0
    assert summary["status"] == "failed"
    assert "cannot take a stable step at t = 0" in summary["error"]
    assert summary["run"]["dt_requested"] == 0.1 and summary["run"]["strides_rejected"] == 1


def test_a_prescribed_front_that_tangles_names_its_step() -> None:
    """Decision 5 on the moving partition's prescribed front: a fresh mesh's first move that tangles because it is
    large is reported as a step problem (the front turned 1 rad in one half-move)."""
    from .test_moving_partition_remesh import _setup

    md, geometry = _setup(omega=40.0)
    initial = {}
    for name, sub in (("u", "cyto"), ("w", "ext"), ("rho", "pm")):
        f = fem.Function(fem.functionspace(geometry.mesh_of(sub), ("Lagrange", 1)))
        f.x.array[:] = 1.0
        initial[name] = f
    front_step.reset()
    with pytest.raises(FrontCannotAdvance, match=r"a step too large for the front may explain it"):
        integrate_multi_compartment(
            md, geometry, t_final=0.05, motion_membrane="pm", stride_ends=[0.05], initial=initial, stop_for_remesh=True
        )
    advice = front_step.step_advice(0.05)
    assert "Δt ≤" in advice and "is suggested" in advice


# -- vcell-core's E4-ZV through the CLI (decision 7) -------------------------------------------------------------------

_E4_GEOMETRY = """geometry_description:
  name: disk_in_medium
  dim: 2
  extent: [12.0, 4.0, 1.0]
  origin: [-2.0, -2.0, 0.0]
  subvolumes:
    - { name: cell, type: analytic, expression: "geom.x[0]**2 + geom.x[1]**2 < 1.0" }
    - { name: ec, type: analytic, expression: "1.0" }
  surfaces:
    - { name: cell_ec_membrane, inside: cell, outside: ec }
"""


def _e4_zv_cli(tmp_path: Path, t_final: float) -> tuple[int, dict[str, Any], Path]:
    """E4-ZV at its default step (the output interval, 0.25) and h = 0.1, on the diagnosis's 12 × 4 box (ADR 030
    Context): the cell travels about 5 by t = 6."""
    from vcell_fenics.cli import main

    from .test_moving_cell_species import _record

    (tmp_path / "geom.yaml").write_text(_E4_GEOMETRY)
    (tmp_path / "math.json").write_text(json.dumps(_record("e4_zv")["fenics"]))
    out = tmp_path / "out"
    argv = ["--math", str(tmp_path / "math.json"), "--geometry", str(tmp_path / "geom.yaml"), "--out", str(out)]
    code = main([*argv, "--h", "0.1", "--t-final", repr(t_final), "--output-dt", "0.25"])
    summary = json.loads((out / "results.fenics" / "provenance" / "summary.json").read_text())
    return code, summary, out / "results.fenics"


def _have_e4() -> bool:
    from .test_moving_cell_species import _E4

    return _E4.exists()


@pytest.mark.skipif(not _have_e4(), reason="vcell-core's E4 document needs the sibling checkout or VCELL_CORE_DIR")
def test_e4_zv_stops_by_name_when_the_floor_is_raised(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Decision 7, the exhausted guard: with the floor raised, E4-ZV at 0.25 (its first stride reads ẑ ≈ −2.65)
    stops with decision 6's error; the failed run's summary carries the requested step."""
    monkeypatch.setattr(step_guard, "FLOOR_FACTOR", 1.0e-9)
    code, summary, _ = _e4_zv_cli(tmp_path, 0.5)
    assert code != 0 and summary["status"] == "failed"
    assert "cannot take a stable step at t = 0" in summary["error"]
    assert summary["run"]["dt_requested"] == 0.25 and summary["run"]["strides_rejected"] == 1


@pytest.mark.integration
@pytest.mark.skipif(not _have_e4(), reason="vcell-core's E4 document needs the sibling checkout or VCELL_CORE_DIR")
def test_e4_zv_at_its_default_step_completes_and_meets_d131s_speed(tmp_path: Path) -> None:
    """Decision 7: E4-ZV through the CLI at its default `Δt` = 0.25 (which failed before the guard at t = 0.625)
    completes to t = 6 with D131's speed (0.9 ± 25 % over [4, 6], variation < 5 %) and no periodic burst.
    Measured 2026-12-14: one rejection (the first stride, ẑ = −2.65), then 72 strides of 0.0833, none shrunk; speed
    0.9406, interval speeds varying 0.45 %; myosin kept to 7e-14; five remeshes; 53 s user CPU."""
    from vcell_fenics.results import Bundle

    code, summary, path = _e4_zv_cli(tmp_path, 6.0)
    assert code == 0, summary.get("error")
    run = summary["run"]
    assert run["strides_rejected"] <= 2 and run["strides_shrunk"] <= 2, run  # no burst (ADR 030's toy cycle)
    assert run["lambda_hat"] * run["dt_effective"] <= 1.0 + 1e-9
    bundle = Bundle.open(path)
    times = np.asarray(bundle.times)
    centroid = bundle.centroid("cell")
    assert centroid is not None
    window = (times >= 4.0 - 1e-9) & (times <= 6.0 + 1e-9)
    c, t = centroid[window], times[window]
    speeds = np.linalg.norm(np.diff(c, axis=0), axis=1) / np.diff(t)
    mean = float(np.linalg.norm(c[-1] - c[0]) / (t[-1] - t[0]))
    print(f"E4-ZV at 0.25: speed {mean:.4f}, variation {(speeds.max() - speeds.min()) / speeds.mean():.4f}, {run}")
    assert abs(mean / 0.9 - 1.0) <= 0.25
    assert (speeds.max() - speeds.min()) / speeds.mean() < 0.05


# -- the review's findings (2026-12-14) -------------------------------------------------------------------------------


@pytest.mark.parametrize("active", [True, False])
def test_a_non_finite_front_law_stops_at_once_by_name(active: bool) -> None:
    """A front law that turns non-finite between the halves (`sqrt` of a negative from `t = 0.01` on): `D₂` is only
    prepared when judged, so no mesh check sees it; the guard stops at once, active or off, with the place."""
    raw = _front()
    pm = raw["math_description"]["subdomains"][2]
    pm["motion"]["velocity"] = pm["motion"]["velocity"].replace(
        "trace(v) +", "trace(v) + sqrt(0.01 - sim.t) * geom.normal +"
    )
    guard = StepGuard(t_final=0.05) if active else StepGuard.off(0.05)
    with pytest.raises(
        step_guard.NonFiniteFront, match=r"SolveFailed: .*non-finite velocity read at t = 0\.025, near \("
    ):
        integrate_multi_compartment(
            load_dict(raw),
            realize_multi_compartment(_disk(), h=0.3),
            t_final=0.05,
            stride_ends=[0.05],
            motion_membrane="pm",
            step_guard=guard,
        )
    assert guard.rejected == 0 and guard.lambda_hat == 0.0


def test_an_interval_of_rejections_only_says_so() -> None:
    guard = StepGuard(t_final=6.0)
    guard.judge(0.0, 0.25, Estimate(-2.5, 0.0, ()), "C")
    line = guard.take_interval()
    assert line is not None and "inf" not in line and "0 strides of any length, 1 rejected" in line


def test_a_stop_names_only_its_own_move() -> None:
    """Decision 5's message never reports an earlier move: a failure recovered from (a move made since, or a remesh)
    is forgotten, and a stop with no failed move of its own names the last move made, per half-move or per step."""
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    front_step.reset()
    front_step.record_failed(comm, 0.5, 2.0, 0.4, "half-move")
    front_step.record(comm, 0.75, 0.05, np.zeros(2), span="step")  # a move made after it: the failure is old
    advice = front_step.step_advice(0.1)
    assert "the last move before the stop (to t = 0.75) moved the front 0.05" in advice and "one step" in advice
    assert "Δt ≤" not in advice
    front_step.record_failed(comm, 1.0, 2.0, 0.4, "half-move")
    front_step.forget_failed()  # a remesh recovered it
    assert "the failing move" not in front_step.step_advice(0.1)
    front_step.record_failed(comm, 1.0, 1.2, 0.4, "step")
    advice = front_step.step_advice(0.1)
    assert "the failing move (to t = 1) moved the front 1.2 of its node spacing in one step" in advice
    assert f"Δt ≤ {0.1 * 0.6 / 1.2:.2g}" in advice  # a whole step's ratio is held to twice the half-move advisory
    front_step.record_failed(comm, 1.0, 1.2, 0.4, "half-move")
    assert front_step.step_advice(0.1, restate=False).startswith(f"Δt ≤ {0.1 * 0.3 / 1.2:.2g}")


def test_a_redo_restores_the_tolerances_and_the_partitions_scalars(monkeypatch: pytest.MonkeyPatch) -> None:
    """The bit-for-bit redo, checked on the parts it cannot see from its result alone: the tolerances' running
    maxima the predictor raised, and the partition's `_capped`, `last_trigger` and `_growth`, are all back at the
    stride's start after a restore."""
    from vcell_fenics.backend.tolerances import ToleranceControl

    raised: list[bool] = []
    save_tolerances = ToleranceControl.save

    def watched(self: ToleranceControl) -> Any:
        before = dict(self.scales.peak)
        restore = save_tolerances(self)

        def checked() -> None:
            raised.append(any(self.scales.peak.get(k, 0.0) > v for k, v in before.items()))
            restore()
            assert self.scales.peak == before

        return checked

    save_partition = MovingPartition.save_state

    def scrambled(self: MovingPartition) -> Any:
        saved = (self._capped, self.last_trigger, self._growth)
        restore = save_partition(self)

        def checked() -> None:
            self._capped, self.last_trigger, self._growth = 7, "scrambled", 9.0
            restore()
            assert (self._capped, self.last_trigger, self._growth) == saved

        return checked

    monkeypatch.setattr(ToleranceControl, "save", watched)
    monkeypatch.setattr(MovingPartition, "save_state", scrambled)
    test_a_redone_stride_reproduces_the_state_bit_for_bit()
    assert raised and any(raised), raised  # a predictor raised a running maximum, and the restore undid it


def test_a_redone_stride_with_no_species_reproduces_the_state_bit_for_bit() -> None:
    """The no-species branch (D₂ prepared, judged, then made): a redo at the same step gives the same coordinates and
    velocity as no redo."""
    from .test_moving_cell import _front as e3_front

    def run(guard: StepGuard) -> tuple[list[np.ndarray], np.ndarray, int]:
        geometry = realize_multi_compartment(_disk(), h=0.3)
        md = load_dict(e3_front())
        result = integrate_moving_cell(
            md, geometry, "pm", t_final=0.06, stride_ends=_strides(0.06, 0.02), step_guard=guard
        )
        meshes = [geometry.parent_mesh, *(c.mesh for c in geometry.compartments.values())]
        meshes += [m.mesh for m in geometry.membranes.values()]
        return [m.geometry.x.copy() for m in meshes], result.velocity.x.array.copy(), result.strides

    plain = run(StepGuard.off(0.06))
    asked = [0]

    def second(_t: float) -> bool:
        asked[0] += 1
        return asked[0] == 2

    redone = run(StepGuard(t_final=0.06, z_target=math.inf, z_max=math.inf, force_redo=second))
    assert asked[0] == 4
    assert all(np.array_equal(a, b) for a, b in zip(plain[0], redone[0], strict=True))
    assert np.array_equal(plain[1], redone[1]) and plain[2] == redone[2] == 3


@pytest.mark.parametrize("active", [True, False])
def test_a_non_finite_estimate_stops_by_name(active: bool) -> None:
    """A non-finite `D₁` or `D₂` reaching the guard (a route without the partition's own check) gives `ẑ` = NaN with
    the place, and the guard stops at once, active or off, learning nothing."""
    points, edges = _circle()
    d1 = 0.01 * points
    d2 = d1.copy()
    d2[5, 0] = np.nan
    found = estimate(points, d1, d2, edges)
    assert math.isnan(found.z) and found.position == pytest.approx(tuple(points[5]))
    guard = StepGuard(t_final=1.0) if active else StepGuard.off(1.0)
    with pytest.raises(step_guard.NonFiniteFront, match=r"SolveFailed: C: .*non-finite displacement.*t = 0\.5"):
        guard.judge(0.5, 0.1, found, "C")
    with pytest.raises(step_guard.NonFiniteFront):
        guard.judge(0.5, 0.1, Estimate(-math.inf, 0.0, ()), "C")
    assert guard.lambda_hat == 0.0 and guard.rejected == 0
