"""One cell moving in 3D with no species on it (vcell-fenics ADR 031 increment 3b; verification matrix row 11).

The membrane moves on ADR 028's 3D partition (its refill, its renewal and the contact stop, unchanged), its nodes by
the rigid part of their displacement plus the normal part of the rest (decision 3 (b)); the stride prepares `D₂` and
the guard judges it before a remesh is asked for, and a remesh leaves the prepared move pending (ADR 028 A1 (a′),
decision 5); the guard removes all six rigid modes (decision 5; its estimate is `test_step_guard.py`'s).

- **Rigid motions** through ``velocity_override`` (decision 7), through remeshes: a translating ball (E1-3D's
  geometry; no species here, so its displacement only) moves exactly, `VX·t`, to round-off; a turning ball's radius
  grows only by the explicit midpoint rule's `√(1 + θ⁴/4)` per stride, with no step at the pending remeshes.
- **E3-3D** (decision 7): ZV and ZS on a ball, against the exact ODEs `dV/dt = S(V)·v_p(V)` and
  `dV/dt = S(V)(v_p(V) + u_r(R))` (this note's volume forms of E3's laws, ADR 031 decision 7): second order in `Δt`
  over the transient; ZV settles on its root exactly (its front reads only the volume, which the mesh measures
  exactly), at a coarse `Δt` the guard learns `λ ≈ −27.8` and caps the step.
- **A material ball** with a tension and a volume-dependent pressure (E3's `kp(V − V0)` form) settles on its discrete
  equilibrium: the flat P1 geometry's Laplace pressure is `O(h²)` above `2γ/R` (ADR 031, increment 3b notes), so the
  test asserts that error's sign and size, not `2γ/R`.
- **Decision 3 (b)**: the projection keeps a rigid motion exactly and a tangential flow's normal part only; on a
  converging tangential flow it delays the membrane's renewal against (a) (the measurement decision 3 asked for).
- **Refusals by name:** species on a 3D cell (3c), several processes (3d), images (3e,
  `test_runner_cell_force_balance.py`).

Measured 2026-12-20 (h = 0.3 unless stated, one process): E1-3D through one remesh, nodes within 1.3e-15 of `VX·t`
and the volume within 4e-16; the turning ball (h = 0.15, ω = 3, Δt = 0.05, t = 2, 8 remeshes, 3 with a pending move)
drifts 2.534e-3 in radius, the midpoint rule's own to four digits; E3-3D's Richardson orders over t ≤ 0.05 at Δt =
0.0125/0.00625/0.003125 are 2.22 (ZV) and 2.77 (ZS), its volume within 1.6e-3 (ZV) and 8.6e-4 (ZS) of the ODE at
t = 0.05 (7.5e-4 and 4.1e-4 at h = 0.2); ZV at Δt = 0.1 is rejected once, `λ̂` = 27.3, and settles to 3.4e-10 of its
root by t = 1.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from scipy.integrate import solve_ivp
from scipy.spatial import cKDTree
from scipy.special import spherical_in

from vcell_fenics.backend import moving_cell
from vcell_fenics.backend.cell_force_balance import ForceBalanceError
from vcell_fenics.backend.moving_cell import integrate_moving_cell, moving_cell_scope
from vcell_fenics.backend.moving_partition import MovingPartition, PendingMove
from vcell_fenics.backend.multi_compartment import MultiCompartmentGeometry, realize_multi_compartment
from vcell_fenics.backend.partition_membrane_3d import MembraneRemeshTooCoarse
from vcell_fenics.backend.partition_remesh_3d import remesh_moving_partition
from vcell_fenics.backend.step_guard import StepGuard
from vcell_fenics.cli import main
from vcell_fenics.formalism import load_dict
from vcell_fenics.formalism.geometry_schema import GeometryDescription, SubVolume, SurfaceClass
from vcell_fenics.results import Bundle

# E3's constants (vcell-core `moving-resolved-cell.jsonl`'s `exact` field, area units), applied to the volume with
# `V0 = 4π/3`: ADR 031 decision 7's 3D forms, this note's choice
V0, K, VOL0 = 2.5, 1.5, 4.0 * math.pi / 3.0
ALPHA, ZETA, SIGMA = 0.5, 1.0, 1.0
LAMBDA_ZV = -27.8  # ZV's stiffness at its root (ADR 031 X3)


def _ball(radius: float = 1.0, lo: float = -1.6, hi: float = 1.6, *, x_hi: float | None = None) -> GeometryDescription:
    upper = (x_hi if x_hi is not None else hi, hi, hi)
    return GeometryDescription(
        name="ball",
        dim=3,
        extent=(upper[0] - lo, hi - lo, hi - lo),
        origin=(lo, lo, lo),
        subvolumes=(
            SubVolume(
                name="cell",
                type="analytic",
                expression=f"geom.x[0]**2 + geom.x[1]**2 + geom.x[2]**2 < {radius * radius}",
            ),
            SubVolume(name="ec", type="analytic", expression="1.0"),
        ),
        surfaces=(SurfaceClass(name="pm", inside="cell", outside="ec"),),
    )


def _vp(case: str) -> str:
    """E3's front speed in the volume: ZV `v₀V₀/V − k(V − V₀)`, ZS `v₀V₀/V − k(V − V₀(V₀/V)²)`."""
    if case == "zv":
        return f"({V0} * {VOL0} / region_size(cell) - {K} * (region_size(cell) - {VOL0}))"
    return f"({V0} * {VOL0} / region_size(cell) - {K} * (region_size(cell) - {VOL0}**3 / region_size(cell)**2))"


def _e3(case: str) -> dict[str, Any]:
    """E3's ZV (held at `v = 0`) or ZS (free) front on a ball, `trace(v) + v_p(V)·n`."""
    md: dict[str, Any] = {
        "geometry": "ball",
        "subdomains": [
            {"name": "ec", "kind": "volume"},
            {"name": "cell", "kind": "volume", "motion": {"kind": "unknown", "variable": "v"}},
            {
                "name": "pm",
                "kind": "surface",
                "motion": {"kind": "prescribed", "velocity": f"trace(v) + {_vp(case)} * geom.normal"},
            },
        ],
        "variables": [{"name": "v", "subdomain": "cell", "type": "vector"}],
        "equations": [
            {
                "template": "cell_force_balance",
                "variable": "v",
                "subdomain": "cell",
                "temporality": "steady_state",
                "viscous_operator": "laplacian",
                "volumes": {"cell": {"viscosity": str(ALPHA), "drag": str(ZETA), "active_stress": str(SIGMA)}},
            }
        ],
        "boundary_conditions": [{"kind": "dirichlet", "variable": "v", "boundary": "pm", "expression": "0"}]
        if case == "zv"
        else [],
    }
    return {"math_description": md}


def _e3_rate(case: str, volume: float) -> float:
    """`dV/dt` of E3-3D on a sphere (ADR 031 decision 7): `S(V)·v_p` (ZV), `S(V)(v_p + u_r(R))` (ZS) with
    `u_r = C i₁(R/ℓ)`, `C = −σ_a ℓ/(α i₁′(R/ℓ))`, `ℓ = √(α/ζ)`."""
    area = float((36.0 * math.pi) ** (1.0 / 3.0) * volume ** (2.0 / 3.0))
    if case == "zv":
        return area * (V0 * VOL0 / volume - K * (volume - VOL0))
    radius = float((3.0 * volume / (4.0 * math.pi)) ** (1.0 / 3.0))
    speed = V0 * VOL0 / volume - K * (volume - VOL0 * (VOL0 / volume) ** 2)
    ell = math.sqrt(ALPHA / ZETA)
    c = -SIGMA * ell / (ALPHA * float(spherical_in(1, radius / ell, derivative=True)))
    return area * (speed + c * float(spherical_in(1, radius / ell)))


def _strides(t_final: float, dt: float) -> list[float]:
    n = round(t_final / dt)
    return [t_final * k / n for k in range(1, n + 1)]


def _volumes(
    raw: dict[str, Any], geometry: MultiCompartmentGeometry, t_final: float, dt: float, guard: StepGuard | None = None
) -> list[tuple[float, float]]:
    """The cell's volume at every stride end, from t = 0 (no remesh: these runs need none)."""
    volumes = [(0.0, geometry.sizes["cell"])]
    ends = _strides(t_final, dt)
    integrate_moving_cell(
        load_dict(raw),
        geometry,
        "pm",
        t_final=t_final,
        stride_ends=ends,
        output_times=ends,
        on_output=lambda t, _f: volumes.append((t, geometry.sizes["cell"])),
        step_guard=guard,
    )
    return volumes


# -- the scope (decision 8) -----------------------------------------------------------------------------------------


def test_a_3d_cell_without_species_is_in_scope_and_with_species_is_refused_by_name() -> None:
    geometry = realize_multi_compartment(_ball(), h=0.5)
    scope = moving_cell_scope(load_dict(_e3("zv")), geometry, "pm")
    assert scope.kind == "front" and scope.species == ()
    raw = _e3("zs")
    md = raw["math_description"]
    md["variables"].append({"name": "m", "subdomain": "cell"})
    md["equations"].append(
        {
            "template": "bulk_radv_diff",
            "variable": "m",
            "subdomain": "cell",
            "temporality": "time_dependent",
            "terms": {"diffusion": "1"},
            "initial_condition": "1",
        }
    )
    with pytest.raises(ForceBalanceError, match=r"species on a moving cell in 3D \('m' on 'cell'\).*increment 3c"):
        moving_cell_scope(load_dict(raw), geometry, "pm")


# -- decision 3 (b): rigid plus normal --------------------------------------------------------------------------------


def test_rigid_plus_normal_keeps_a_rigid_motion_and_drops_a_tangential_flow() -> None:
    """Decision 3 (b) on a realized ball's membrane: a rigid displacement is kept to round-off; a tangential,
    non-rigid flow on the sphere keeps its normal part along the fitted normal (2.3e-5 of a flow of 0.0125, measured),
    and its nodes slide only by the rigid fit's tangential part (the flow's mean), not by the flow."""
    geometry = realize_multi_compartment(_ball(0.5, -1.0, 1.0), h=0.2)
    motion = MovingPartition(
        load_dict(_e3("zs")), geometry, "pm", traces={}, velocity="0.1 * geom.normal", node_motion="rigid_plus_normal"
    )  # the law is not read: only its fitted normal
    motion.prepare(0.0, 0.01)  # fits the normal on the membrane as it is
    here = motion.membrane_velocity.function_space.tabulate_dof_coordinates()
    rigid = np.array([0.02, -0.01, 0.03]) + np.cross(np.array([0.1, 0.3, -0.2]), here - here.mean(axis=0))
    assert np.abs(motion.rigid_plus_normal(here, rigid) - rigid).max() < 1e-15
    # a flow converging on the north pole, tangential to the sphere (`v·x = 0`), with no rigid part about the centre
    # except its mean, which the fit keeps
    flow = 0.05 * np.column_stack(
        (-here[:, 0] * here[:, 2], -here[:, 1] * here[:, 2], here[:, 0] ** 2 + here[:, 1] ** 2)
    )
    kept = motion.rigid_plus_normal(here, flow)
    from vcell_fenics.backend.step_guard import rigid_fit

    fit = rigid_fit(here, flow)
    n = motion.normal.x.array.reshape((-1, 3))

    def along(d: np.ndarray) -> np.ndarray:
        out: np.ndarray = np.einsum("ij,ij->i", d, n)
        return out

    rest = kept - fit.at(here)
    print(
        f"tangential flow {np.abs(flow).max():.3g}: its normal part {np.abs(along(flow)).max():.3g}, the kept "
        f"displacement's tangential part {np.abs(kept - along(kept)[:, None] * n).max():.3g} (the fit's)"
    )
    assert np.abs(rest - along(rest)[:, None] * n).max() < 1e-15  # only the normal part of the rest
    assert np.abs(along(kept) - along(flow)).max() < 1e-15  # the shape moves as the flow moves it
    assert np.abs(along(flow)).max() < 0.1 * np.abs(flow).max()  # nearly nothing: the flow is tangential
    # the nodes slide only by the fit's tangential part (the flow's mean, a translation in z), not by the flow
    slide = kept - along(kept)[:, None] * n
    fit_slide = fit.at(here) - along(fit.at(here))[:, None] * n
    assert np.abs(slide - fit_slide).max() < 1e-15


# -- rigid motions through remeshes (decision 7) ----------------------------------------------------------------------

_MATERIAL: dict[str, Any] = {
    "math_description": {
        "geometry": "ball",
        "subdomains": [
            {"name": "ec", "kind": "volume"},
            {"name": "cell", "kind": "volume", "motion": {"kind": "unknown", "variable": "v"}},
            {"name": "pm", "kind": "surface", "motion": {"kind": "unknown", "variable": "v"}},
        ],
        "variables": [{"name": "v", "subdomain": "cell", "type": "vector"}],
        "equations": [
            {
                "template": "cell_force_balance",
                "variable": "v",
                "subdomain": "cell",
                "temporality": "steady_state",
                "viscous_operator": "laplacian",
                "volumes": {"cell": {"viscosity": "0.5", "drag": "1", "pressure": "1"}},
            }
        ],
        "boundary_conditions": [],
    }
}


def _drive(
    description: GeometryDescription,
    h: float,
    t_final: float,
    dt: float,
    field: Callable[[np.ndarray], np.ndarray],
) -> dict[str, Any]:
    """A material membrane moved by ``velocity_override`` (``field``, interpolated into `v`) from t = 0 to
    ``t_final``, through remeshes as the runner drives them (refill; the membrane renewed when degraded; the pending
    move carried): the membrane's nodes and the cell's volume at every stride end, the counts, and the stop if the
    run stopped by name."""
    md = load_dict(_MATERIAL)
    geometry = [realize_multi_compartment(description, h=h)]
    ends = _strides(t_final, dt)
    rows = [(0.0, geometry[0].membranes["pm"].mesh.geometry.x.copy(), geometry[0].sizes["cell"])]

    def record(t: float, _fields: Any) -> None:
        rows.append((t, geometry[0].membranes["pm"].mesh.geometry.x.copy(), geometry[0].sizes["cell"]))

    t, pending, guard = 0.0, None, StepGuard.off(t_final)
    counts = {"remeshes": 0, "renewals": 0, "pending": 0}
    stop: Exception | None = None
    while True:
        remaining = [e for e in ends if e > t + 1e-12] or [t_final]
        result = integrate_moving_cell(
            md,
            geometry[0],
            "pm",
            t_final=t_final,
            stride_ends=remaining,
            output_times=remaining,
            on_output=record,
            t_start=t,
            pending_move=pending,
            stop_for_remesh=True,
            renew_membrane=True,
            velocity_override=lambda _t, v: v.interpolate(field),
            step_guard=guard,
        )
        if not result.needs_remesh:
            break
        t, pending = result.final_time, result.pending_move
        assert pending is None or isinstance(pending, PendingMove)  # 3D: the prepared move (A1 (a′))
        counts["pending"] += pending is not None
        try:
            remeshed = remesh_moving_partition(
                geometry[0], description, {}, h=h, moving=["pm"], membrane_policy="degraded", t=t, pending=pending
            )
        except MembraneRemeshTooCoarse as error:  # a renewal it could not make, a stop by name
            counts["renewals"] += 1
            stop = error
            break
        counts["remeshes"] += 1
        counts["renewals"] += remeshed.report is not None and remeshed.report.membrane is not None
        pending = remeshed.pending
        geometry[0] = remeshed.geometry
    return {"rows": rows, "stop": stop, **counts}


def test_a_translating_ball_moves_exactly_through_a_remesh() -> None:
    """E1-3D's geometry (no species here): every membrane node at `x₀ + VX·t`, the volume kept, through a refill with
    the stride's second half pending (decision 5)."""
    speed = 1.0
    out = _drive(
        _ball(0.5, -1.0, 1.0, x_hi=2.0),
        0.2,
        0.6,
        0.05,
        lambda x: np.vstack([np.full(x.shape[1], speed), np.zeros(x.shape[1]), np.zeros(x.shape[1])]),
    )
    assert out["remeshes"] >= 1 and out["pending"] >= 1 and out["renewals"] == 0, out
    x0, v0 = out["rows"][0][1], out["rows"][0][2]
    for t, x, volume in out["rows"]:
        distance, _ = cKDTree(x0 + np.array([speed * t, 0.0, 0.0])).query(x)
        assert distance.max() < 1e-12, (t, distance.max())
        assert abs(volume / v0 - 1.0) < 1e-12, (t, volume)


@pytest.mark.integration
def test_a_turning_ball_keeps_its_radius_through_pending_remeshes() -> None:
    """ADR 028's rotating sphere on the moving-cell path (ω = 3 about z, Δt = 0.05, t = 2, h = 0.15): the radius grows
    only by the explicit midpoint rule's `√(1 + θ⁴/4)` per stride; A1 (a′) leaves no step at the pending remeshes,
    where forward Euler added `θ²/4` per remesh (ADR 028 A1, 2.5–4.8 % by t = 2). Measured 2.534e-3, the
    midpoint rule's own to four digits, 8 remeshes, 3 with a pending move, no renewal."""
    omega, dt = 3.0, 0.05
    out = _drive(
        _ball(0.5, -1.0, 1.0), 0.15, 2.0, dt, lambda x: np.vstack([-omega * x[1], omega * x[0], np.zeros(x.shape[1])])
    )
    radii = [float(np.linalg.norm(x[:, :2], axis=1).max()) for _, x, _ in out["rows"]]
    drift = radii[-1] / radii[0] - 1.0
    midpoint = (1.0 + math.sqrt(1.0 + (omega * dt) ** 4 / 4.0) - 1.0) ** (len(radii) - 1) - 1.0
    print(f"radius drift {drift:.3e}, the midpoint rule's own {midpoint:.3e}; {out}")
    assert out["remeshes"] >= 4 and out["pending"] >= 1 and out["renewals"] == 0
    assert abs(drift) < 2.0 * midpoint + 2e-4  # no step at the pending remeshes (A1 (a′))


@pytest.mark.integration
def test_rigid_plus_normal_delays_the_renewal_a_converging_flow_forces() -> None:
    """Decision 3's measurement (no species, so only its renewal half): a material sphere (radius 0.5, h = 0.15) in a
    tangential flow converging on its north pole, `(−xz, −yz, x² + y²)`. (a), the flow's own displacement, crowds and
    stretches the membrane until it must be renewed (measured: at t = 1.8, which then stops by name as too coarse);
    (b) keeps only its rigid part (the flow's mean, a translation in z, which slides the nodes along the sphere) and
    its normal part, and runs to t = 2 with no renewal. Volume −3.2 % under (b), −6.5 % under (a) by t = 1.8: the
    stretched triangles' chords."""
    field = lambda x: np.vstack([-x[0] * x[2], -x[1] * x[2], x[0] ** 2 + x[1] ** 2])  # noqa: E731
    runs = {}
    for motion in ("rigid_plus_normal", "law"):
        original = moving_cell.NODE_MOTION_3D
        moving_cell.NODE_MOTION_3D = motion
        try:
            runs[motion] = _drive(_ball(0.5, -1.0, 1.0), 0.15, 2.0, 0.05, field)
        finally:
            moving_cell.NODE_MOTION_3D = original
        rows = runs[motion]["rows"]
        print(
            f"{motion}: to t = {rows[-1][0]:.3g}, {runs[motion]['renewals']} renewal(s), "
            f"stop {runs[motion]['stop']!r:.80}, volume {rows[-1][2] / rows[0][2] - 1.0:.3e}"
        )
    assert runs["rigid_plus_normal"]["renewals"] == 0 and runs["rigid_plus_normal"]["stop"] is None
    assert runs["law"]["renewals"] >= 1


_STRAIN = np.array([0.6, 0.1, -0.4])  # v = diag(_STRAIN)·x: a pure strain, normal and non-rigid tangential parts


def _second_moments(mesh: Any) -> np.ndarray:
    """`∫ x_i² dV` over a tetrahedral mesh, exactly (a tetrahedron's `vol/20·(Σ xₖ² + (Σ xₖ)²)`)."""
    n = mesh.topology.index_map(3).size_local
    p = mesh.geometry.x[np.asarray(mesh.geometry.dofmap)[:n]]
    volume = np.abs(np.einsum("ij,ij->i", p[:, 1] - p[:, 0], np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 0]))) / 6.0
    out: np.ndarray = (volume[:, None] * ((p**2).sum(axis=1) + p.sum(axis=1) ** 2)).sum(axis=0) / 20.0
    return out


@pytest.mark.integration
def test_a_sliding_strain_flow_is_second_order_in_dt() -> None:
    """The 3b review's finding: a flow with a non-rigid tangential part, `v = diag(0.6, 0.1, −0.4)·x` on a ball
    (h = 0.3, t = 0.5), turns it into an ellipsoid while its nodes slide. The shape functional `∫x²/∫z²` at Δt = 0.1,
    0.05, 0.025: Richardson order 1.97 with the midpoint rule combined in projected displacements, `D₂ = Δt·P₂(F₂) −
    D₁` (measured; 0.73 and 0.88 when the raw velocities were combined and projected after, `P₂(2hF₂ − hF₁)`, a
    first-order stride). The nodes stay on the exact image of the sphere within 1e-2 (measured 7.2e-3 with the fitted
    normal, 1.25e-2 with the unfitted area-weighted one; the projection is even in the normal, so its sign cannot
    matter)."""
    ratios, levels = [], []
    for dt in (0.1, 0.05, 0.025):
        geometry = realize_multi_compartment(_ball(1.0, -2.0, 2.0), h=0.3)
        ends = _strides(0.5, dt)
        integrate_moving_cell(
            load_dict(_MATERIAL),
            geometry,
            "pm",
            t_final=0.5,
            stride_ends=ends,
            velocity_override=lambda _t, v: v.interpolate(lambda x: _STRAIN[:, None] * x),
        )
        moments = _second_moments(geometry.compartments["cell"].mesh)
        ratios.append(moments[0] / moments[2])
        nodes = geometry.membranes["pm"].mesh.geometry.x
        levels.append(float(np.abs(np.linalg.norm(nodes * np.exp(-_STRAIN * 0.5), axis=1) - 1.0).max()))
    order = math.log2((ratios[1] - ratios[0]) / (ratios[2] - ratios[1]))
    print(f"∫x²/∫z² {ratios}: order {order:.3f}; the nodes off the exact ellipsoid {levels}")
    assert order >= 1.8
    assert levels[-1] < 1e-2


# -- E3-3D (decision 7) -----------------------------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.parametrize(("case", "ode_tolerance"), [("zv", 2.5e-3), ("zs", 1.5e-3)])
def test_e3_3d_is_second_order_in_dt_and_follows_its_exact_ode(case: str, ode_tolerance: float) -> None:
    """The volume at t = 0.05 (the transient) at h = 0.3, `Δt` halving twice: Richardson's ratio of successive
    differences, 4 for second order (measured orders 2.22 ZV, 2.77 ZS); the finest run's volume history against the
    exact ODE from the same discrete `V(0)` (measured within 1.6e-3 ZV and 8.6e-4 ZS: the fitted normal's and the
    polyhedral area's space error, 7.5e-4 and 4.1e-4 at h = 0.2)."""
    histories = [
        _volumes(_e3(case), realize_multi_compartment(_ball(), h=0.3), 0.05, dt) for dt in (0.0125, 0.00625, 0.003125)
    ]
    finals = [h[-1][1] for h in histories]
    order = math.log2((finals[1] - finals[0]) / (finals[2] - finals[1]))
    exact = solve_ivp(
        lambda _t, y: [_e3_rate(case, y[0])],
        (0.0, 0.05),
        [histories[2][0][1]],
        rtol=1e-12,
        atol=1e-14,
        dense_output=True,
    )
    error = max(abs(v / float(exact.sol(t)[0]) - 1.0) for t, v in histories[2])
    print(f"{case}: order {order:.3f}, largest relative error against the ODE {error:.3e}")
    assert order >= 1.8, finals
    assert error < ode_tolerance


@pytest.mark.integration
def test_e3_3d_zv_at_a_coarse_step_is_guarded_and_settles_on_its_root() -> None:
    """Decision 5's stiffness: at Δt = 0.1 ZV's first stride reads `ẑ ≈ −2.7` and is rejected; the guard learns
    `λ̂ ≈ 27` (X3: 27.8 at the root, 26.4 at the start) and caps the step; ZV's front reads only the volume, so it
    settles on its root to round-off at any h (measured 3.4e-10 by t = 1, the transient's tail)."""
    guard = StepGuard(t_final=1.0)
    volumes = _volumes(_e3("zv"), realize_multi_compartment(_ball(), h=0.3), 1.0, 0.1, guard)
    root = (VOL0 + math.sqrt(VOL0**2 + 4.0 * V0 * VOL0 / K)) / 2.0
    print(guard.summary(), volumes[-1][1] / root - 1.0)
    assert guard.rejected >= 1 and guard.z_min is not None and guard.z_min < -1.8
    assert guard.lambda_hat == pytest.approx(-LAMBDA_ZV, rel=0.1)
    assert abs(volumes[-1][1] / root - 1.0) < 1e-8


# -- a material ball at rest (the known flat-geometry errors) ---------------------------------------------------------

_KP, _GAMMA = 0.5, 0.5
_P0 = 2.0 * _GAMMA  # the continuous equilibrium at R = 1, V = 4π/3


def _material_ball() -> dict[str, Any]:
    raw = json.loads(json.dumps(_MATERIAL))
    eq = raw["math_description"]["equations"][0]
    eq["volumes"]["cell"]["pressure"] = f"{_P0} + {_KP} * ({VOL0} - region_size(cell))"
    eq["surfaces"] = {"pm": {"tension": str(_GAMMA)}}
    return dict(raw)


@pytest.mark.integration
def test_a_material_ball_settles_on_its_discrete_equilibrium() -> None:
    """A material ball (radius 1.1, h = 0.3, Δt = 0.05) with a tension `γ` and E3's volume-dependent pressure form,
    `P = 2γ + kp(V₀ − V)`, relaxes to rest. On the flat P1 geometry the discrete Laplace pressure is `O(h²)` above
    `2γ/R` (ADR 031, increment 3b notes), so the ball settles where `P(V)` meets it, a little below `V₀`: the test
    asserts that error's sign and size (measured +0.39 %), that the volume has settled, and that the ball does not
    propel itself (its node centroid within 5e-4 over the last half; measured 1.8e-4)."""
    geometry = realize_multi_compartment(_ball(1.1, -1.8, 1.8), h=0.3)
    rows: list[tuple[float, float, np.ndarray]] = []

    def record(t: float, _fields: Any) -> None:
        rows.append((t, geometry.sizes["cell"], geometry.membranes["pm"].mesh.geometry.x.mean(axis=0)))

    ends = _strides(3.0, 0.05)
    integrate_moving_cell(
        load_dict(_material_ball()), geometry, "pm", t_final=3.0, stride_ends=ends, output_times=ends, on_output=record
    )
    volume = rows[-1][1]
    radius = (3.0 * volume / (4.0 * math.pi)) ** (1.0 / 3.0)
    excess = (_P0 + _KP * (VOL0 - volume)) / (2.0 * _GAMMA / radius) - 1.0  # the discrete Laplace pressure's
    drift = float(np.abs(rows[-1][2] - rows[len(rows) // 2][2]).max())
    print(
        f"settled at V = {volume:.8f} ({volume / VOL0 - 1.0:.3e}); Laplace pressure excess {excess:.3e}; "
        f"drift {drift:.2e}"
    )
    assert abs(rows[-1][1] - rows[-7][1]) < 1e-6 * volume  # settled
    assert 0.0 < excess < 0.02  # O(h²) above 2γ/R, as measured at rest
    assert drift < 5e-4  # measured 1.8e-4: the shape current's slow slide of the nodes, not a propulsion


# -- through the runner -----------------------------------------------------------------------------------------------

_GEOMETRY = """geometry_description:
  name: ball
  dim: 3
  extent: [3.2, 3.2, 3.2]
  origin: [-1.6, -1.6, -1.6]
  subvolumes:
    - { name: cell, type: analytic, expression: "geom.x[0]**2 + geom.x[1]**2 + geom.x[2]**2 < 1.0" }
    - { name: ec, type: analytic, expression: "1.0" }
  surfaces:
    - { name: pm, inside: cell, outside: ec }
"""


def _cli_files(tmp_path: Path) -> list[str]:
    (tmp_path / "math.yaml").write_text(yaml.safe_dump(_e3("zv")))
    (tmp_path / "geom.yaml").write_text(_GEOMETRY)
    return ["--math", str(tmp_path / "math.yaml"), "--geometry", str(tmp_path / "geom.yaml"), "--h", "0.4"]


def test_the_cli_moves_a_3d_cell_guarded_and_writes_its_velocity_by_component(tmp_path: Path) -> None:
    """The runner's route for a 3D moving cell (ADR 023's, unchanged): the velocity by component, the guard's record
    (ZV at Δt = 0.1 is rejected once and capped, decision 5) and the fitted normal's."""
    out = tmp_path / "out"
    argv = [*_cli_files(tmp_path), "--dt", "0.1", "--t-final", "0.1", "--output-dt", "0.1", "--out", str(out)]
    assert main(argv) == 0
    bundle = Bundle.open(out / "results.fenics")
    assert [v.name for v in bundle.manifest.variables] == ["v_x", "v_y", "v_z"]
    assert bundle.times == (0.0, 0.1)
    run = json.loads((out / "results.fenics" / "provenance" / "summary.json").read_text())["run"]
    assert run["moving_membrane"] == "pm" and run["strides_rejected"] == 1 and run["strides"] == 3
    assert run["lambda_hat"] == pytest.approx(-LAMBDA_ZV, rel=0.1)
    assert run["normal_3d"].startswith("quadratic fit")


@pytest.mark.integration
def test_a_3d_moving_cell_on_two_processes_is_refused_by_name(tmp_path: Path) -> None:
    """Decision 8: several processes wait for increment 3d, refused before a bundle starts."""
    mpiexec = Path(sys.executable).parent / "mpiexec"
    argv = [*_cli_files(tmp_path), "--dt", "0.1", "--t-final", "0.1", "--out", str(tmp_path / "out")]
    parallel = subprocess.run(
        [str(mpiexec), "-n", "2", sys.executable, "-m", "vcell_fenics.cli", *argv],
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert parallel.returncode != 0
    assert "a moving cell in 3D runs on one process until ADR 031 increment 3d" in parallel.stderr, parallel.stderr[
        -2000:
    ]
    assert not (tmp_path / "out" / "results.fenics").exists()
