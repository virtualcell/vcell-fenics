"""A prescribed moving front, second order in time (ADR 027).

Every route moves a prescribed front by the explicit midpoint rule: the front read at `tⁿ` on `xⁿ`, a half-move, the
front read at `t^{n+½}` on the midpoint mesh, and a second half-move by `(Δt/2)(2F₂ − F₁)` (decision 1). The species
are integrated with the stride's whole displacement as their mesh velocity (decision 2), and backward Euler on the
single domain reads its forms at `t^{n+½}` (decision 3 (a)). These tests measure what the ADR claims:

- **the FRAP translation** (`movingboundary_cleavage_furrow.vcml`'s FRAP application as a native pair): a disk
  `x² + y² < 30` translating with `(4, 5 sin 10t)`, Dex carried by the same velocity, so in the cell's frame it only
  diffuses. The centroid's error was 0.27 at Δt = 0.1 and first order; it is now 0.042 and second order, and the
  bleached spot stays with the cell;
- **a uniform dilation** `α(t)(x − c)` and **a rotation** about the origin, fronts that read `x` (and `t`): the
  midpoint time alone (the ADR's option (b), one evaluation at `t^{n+½}` on `xⁿ`) would be first order on both;
- on the **moving partition**: the dilation, a normal speed `s(t)` that reads `sim.t`, the stride's mesh velocity
  (a species drifting with the dilation stays uniform), a front reading a species (the predictor), and a half-move
  left pending for a remesh.
"""

from __future__ import annotations

import math
import time
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest
import ufl
from dolfinx import fem

from vcell_fenics.backend import moving_partition
from vcell_fenics.backend.multi_compartment import (
    MultiCompartmentResult,
    integrate_multi_compartment,
    realize_multi_compartment,
    species_mass,
)
from vcell_fenics.formalism import load_yaml
from vcell_fenics.formalism.geometry_schema import GeometryDescription, SubVolume, SurfaceClass
from vcell_fenics.results import Bundle
from vcell_fenics.runner import ModelInput, RunOptions, run_model, uniform_output_times

_DTS = (0.1, 0.05, 0.025, 0.0125)


def _orders(errors: list[float]) -> list[float]:
    return [math.log2(a / b) for a, b in pairwise(errors)]


def _geometry(name: str, origin: tuple[float, float], extent: float, inside: str) -> GeometryDescription:
    return GeometryDescription(
        name=name,
        dim=2,
        extent=(extent, extent, 1.0),
        origin=(origin[0], origin[1], 0.0),
        subvolumes=(
            SubVolume(name="Cyt", type="analytic", expression=inside),
            SubVolume(name="EC", type="analytic", expression="1.0"),
        ),
        surfaces=(SurfaceClass(name="PM", inside="Cyt", outside="EC"),),
    )


def _single_domain_math(geometry: str, velocity: str, terms: str, initial: str) -> str:
    """A species `u` in `Cyt`, whose front `PM` moves by `velocity`: the single-domain moving path (ADR 013)."""
    return f"""
math_description:
  geometry: {geometry}
  subdomains:
    - {{ name: Cyt, kind: volume }}
    - {{ name: EC, kind: volume }}
    - {{ name: PM, kind: surface, motion: {{ kind: prescribed, velocity: "{velocity}" }} }}
  variables:
    - {{ name: u, subdomain: Cyt }}
  equations:
    - {{ template: bulk_radv_diff, variable: u, subdomain: Cyt, temporality: time_dependent,
         terms: {{ {terms} }}, initial_condition: "{initial}" }}
"""


def _run_single_domain(
    geometry: GeometryDescription,
    math_text: str,
    out: Path,
    *,
    dt: float,
    h: float,
    t_final: float = 1.0,
    **options: str,
) -> tuple[Bundle, dict[str, object]]:
    model = ModelInput(geometry=geometry, math=load_yaml(math_text), source="native")
    run_options = RunOptions(
        h=h,
        dt=dt,
        t_final=t_final,
        output_times=uniform_output_times(t_final, 0.1),
        fe_degree=1,
        time_integration=options.get("time_integration", "backward_euler"),
    )
    summary = run_model(model, run_options, out)
    return Bundle.open(out / "results.fenics"), summary


def _areas(bundle: Bundle, domain: str = "Cyt") -> np.ndarray:
    areas = []
    for row in range(len(bundle.times)):
        p = bundle.coords(domain, row)[:, :2][bundle.mesh(domain, row).cells]
        a = (p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1]) - (p[:, 2, 0] - p[:, 0, 0]) * (
            p[:, 1, 1] - p[:, 0, 1]
        )
        areas.append(0.5 * float(np.abs(a).sum()))
    return np.asarray(areas)


# --- the FRAP translation on the single domain (decision 5) -------------------------------------------------------

_FRAP_VELOCITY = "[4.0, 5.0 * sin(10.0 * sim.t)]"
_FRAP = _geometry("frap", (-6.0, -10.0), 20.0, "geom.x[0]**2 + geom.x[1]**2 < 30.0")
_FRAP_MATH = _single_domain_math(
    "frap",
    _FRAP_VELOCITY,
    f'diffusion: "10.0", advection: "{_FRAP_VELOCITY}"',
    "10.0 - 10.0 * if(abs(geom.x[0]) < 2.5, 1.0, 0.0) * if(abs(geom.x[1]) < 2.5, 1.0, 0.0)",
)


def _frap(tmp_path: Path, dt: float, scheme: str = "backward_euler") -> tuple[float, float, float, dict[str, object]]:
    """The centroid's largest error against `(4t, 0.5 − 0.5 cos 10t)` (from its start, so the mesh's own centroid
    offset drops out), the bleached spot's largest drift from its offset at t = 0 (the centroid of `max(10 − u, 0)`
    relative to the cell's), u's largest relative change of total, and the run summary."""
    bundle, summary = _run_single_domain(
        _FRAP, _FRAP_MATH, tmp_path / f"{scheme}-{dt}", dt=dt, h=0.5, time_integration=scheme
    )
    centroid = bundle.centroid("Cyt")
    assert centroid is not None
    error, spot, spot0 = 0.0, 0.0, None
    for row, t in enumerate(bundle.times):
        exact = np.array([4.0 * t, 0.5 - 0.5 * math.cos(10.0 * t)])
        error = max(error, float(np.abs(centroid[row] - centroid[0] - exact).max()))
        p = bundle.coords("Cyt", row)[:, :2][bundle.mesh("Cyt", row).cells]
        area = 0.5 * np.abs(
            (p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1])
            - (p[:, 2, 0] - p[:, 0, 0]) * (p[:, 1, 1] - p[:, 0, 1])
        )
        u = bundle.field("Cyt", "u", row)[bundle.mesh("Cyt", row).cells].mean(axis=1)
        weight = np.clip(10.0 - u, 0.0, None) * area
        offset = (weight[:, None] * p.mean(axis=1)).sum(axis=0) / weight.sum() - centroid[row]
        spot0 = offset if spot0 is None else spot0
        spot = max(spot, float(np.linalg.norm(offset - spot0)))
    totals = bundle.stats("Cyt", "u")[:, 1]
    return error, spot, float(np.abs(totals / totals[0] - 1.0).max()), summary


def test_the_frap_cell_follows_its_path_to_second_order_under_backward_euler(tmp_path: Path) -> None:
    # measured (h = 0.5): 0.0427 / 0.0104 / 0.0026 / 0.00065, orders 2.03 / 2.01 / 2.00, the rule's quadrature to every
    # digit (Context); before ADR 027 0.2705 / 0.1278 / 0.0622 / 0.0309 (the right endpoint, first order).
    runs = [_frap(tmp_path, dt) for dt in _DTS]
    errors = [run[0] for run in runs]
    assert errors[0] < 0.05, errors
    assert all(order >= 1.8 for order in _orders(errors)), (errors, _orders(errors))
    # Dex rides the front (decision 3 (a)): the spot keeps its place in the cell. 0.0189–0.0195 before and after
    # (the bleach's diffusion sampled on the h = 0.5 mesh, not a drift: it does not change with Δt)
    assert max(run[1] for run in runs) < 0.025, [run[1] for run in runs]
    assert max(run[2] for run in runs) < 1e-12  # the conservative time term keeps Dex's total
    run = runs[0][3]["run"]
    assert isinstance(run, dict)
    assert run["scheme"] == "front: explicit midpoint (tⁿ, t^{n+½}); species: backward Euler, sim.t at t^{n+½}"


@pytest.mark.integration
def test_the_frap_cell_and_its_spot_under_the_method_of_lines(tmp_path: Path) -> None:
    # The cell's path is the same quadrature as under backward Euler. The spot: the stride's carrier changes at the
    # integrator's stage times while the mesh velocity is held, so it drifts by O(Δt²) per stride (decision 3, "What
    # is claimed"). Measured (h = 0.5): centroid 0.0427 / 0.0104 / 0.0026 / 0.00065 as under backward Euler; the
    # spot's drift 0.084 / 0.023 / 0.017 / 0.019, down to the 0.019 floor backward Euler has too (before ADR 027:
    # 0.66 / 0.32 / 0.16 / 0.084, first order: the mesh moved by F(tⁿ⁺¹) while the carrier read the stage times).
    runs = [_frap(tmp_path, dt, "method_of_lines") for dt in _DTS]
    errors = [run[0] for run in runs]
    assert errors[0] < 0.05 and all(order >= 1.8 for order in _orders(errors)), errors
    assert runs[0][1] < 0.1 and max(run[1] for run in runs[1:]) < 0.03, [run[1] for run in runs]
    assert max(run[2] for run in runs) < 1e-10
    run = runs[0][3]["run"]
    assert isinstance(run, dict)
    assert run["scheme"] == "front: explicit midpoint (tⁿ, t^{n+½}); species: method of lines on the moved mesh"


# --- fronts that read x: a uniform dilation and a rotation (decision 5) ------------------------------------------

_DISK = _geometry("disk", (-2.0, -2.0), 4.0, "geom.x[0]**2 + geom.x[1]**2 < 1.0")
_A, _OMEGA = 1.5, 3.0  # α(t) = a cos ωt
_DILATION = f"{_A} * cos({_OMEGA} * sim.t) * geom.x"


def _dilation_area_ratio(t: float, a: float = _A) -> float:
    return math.exp(2.0 * (a / _OMEGA) * math.sin(_OMEGA * t))  # (r(t)/r₀)², r = r₀ exp(∫α)


def test_a_uniform_dilation_on_the_single_domain_is_second_order(tmp_path: Path) -> None:
    # α(t) = 1.5 cos 3t: the mesh stays similar to itself (the harmonic extension of a linear field is linear, the
    # slide keeps its fractions), so its area is A₀ (r/r₀)² exactly but for the motion's time error. The midpoint time
    # alone (option (b)) would be first order here: it reads x at xⁿ. Measured: 0.0164 / 0.0043 / 0.0011 / 2.8e-4,
    # orders 1.92 / 1.95 / 1.98, the rule's own recursion to every digit (before ADR 027: 0.585 / 0.315 / 0.164 /
    # 0.084, first order)
    errors = []
    for dt in _DTS:
        bundle, _ = _run_single_domain(
            _DISK, _single_domain_math("disk", _DILATION, 'diffusion: "1.0"', "1.0"), tmp_path / f"d{dt}", dt=dt, h=0.15
        )
        ratio = _areas(bundle) / _areas(bundle)[0]
        errors.append(float(np.max(np.abs(ratio - [_dilation_area_ratio(t) for t in bundle.times]))))
    assert all(order >= 1.8 for order in _orders(errors)), (errors, _orders(errors))


def test_a_rotation_on_the_single_domain_is_second_order(tmp_path: Path) -> None:
    # an off-centre disk rotating about the origin, v = ω(−y, x), ω = 2: its centroid on the circle it starts on,
    # at angle ωt. The midpoint time alone (option (b)) is forward Euler here, first order (its radius grows by
    # (ωΔt)²/2 a step); the midpoint rule's by (ωΔt)⁴/8. Measured: 0.0133 / 0.0033 / 8.3e-4 / 2.1e-4, orders 2.00
    # (before ADR 027, forward Euler: 0.219 / 0.105 / 0.051 / 0.025, first order)
    off_centre = _geometry("rotor", (-2.0, -2.0), 4.0, "(geom.x[0] - 1.0)**2 + geom.x[1]**2 < 0.25")
    errors = []
    for dt in _DTS:
        bundle, _ = _run_single_domain(
            off_centre,
            _single_domain_math("rotor", "2.0 * [-geom.x[1], geom.x[0]]", 'diffusion: "1.0"', "1.0"),
            tmp_path / f"r{dt}",
            dt=dt,
            h=0.1,
        )
        centroid = bundle.centroid("Cyt")
        assert centroid is not None
        c0 = centroid[0]
        error = 0.0
        for row, t in enumerate(bundle.times):
            c, s = math.cos(2.0 * t), math.sin(2.0 * t)
            exact = np.array([c * c0[0] - s * c0[1], s * c0[0] + c * c0[1]])
            error = max(error, float(np.linalg.norm(centroid[row] - exact)))
        errors.append(error)
    assert all(order >= 1.8 for order in _orders(errors)), (errors, _orders(errors))


# --- the moving partition (decisions 1, 2 and 4) --------------------------------------------------------------------

_R0 = 0.5


def _cell() -> GeometryDescription:
    return GeometryDescription(
        name="cell",
        dim=2,
        extent=(2.0, 2.0, 1.0),
        origin=(-1.0, -1.0, 0.0),
        subvolumes=(
            SubVolume(name="cyto", type="analytic", expression=f"geom.x[0]**2 + geom.x[1]**2 < {_R0**2}"),
            SubVolume(name="ext", type="analytic", expression="1.0"),
        ),
        surfaces=(SurfaceClass(name="pm", inside="cyto", outside="ext"),),
    )


def _partition_math(velocity: str, species: dict[str, tuple[str, str, str]]) -> str:
    """``species``: name → (subdomain, its terms, initial condition)."""
    variables = "\n".join(f"    - {{ name: {n}, subdomain: {sub} }}" for n, (sub, _, _) in species.items())
    equations = "\n".join(
        f"    - {{ template: {'surface_pde_with_dilution' if sub == 'pm' else 'bulk_radv_diff'}, variable: {n}, "
        f'subdomain: {sub}, temporality: time_dependent, terms: {{ {terms} }}, initial_condition: "{ic}" }}'
        for n, (sub, terms, ic) in species.items()
    )
    return f"""
math_description:
  geometry: cell
  subdomains:
    - {{ name: cyto, kind: volume }}
    - {{ name: ext, kind: volume }}
    - {{ name: pm, kind: surface, motion: {{ kind: prescribed, velocity: "{velocity}" }} }}
  variables:
{variables}
  equations:
{equations}
"""


def _measure(mesh: object) -> float:
    return float(np.real(fem.assemble_scalar(fem.form(fem.Constant(mesh, 1.0) * ufl.dx(domain=mesh)))))


def _partition(
    velocity: str,
    species: dict[str, tuple[str, str, str]],
    strides: int,
    *,
    h: float = 0.08,
    t_final: float = 1.0,
    areas: list[float] | None = None,
) -> tuple[float, MultiCompartmentResult, float]:
    """The inside compartment's area at ``t_final`` after ``strides`` strides, the result, and the area at t = 0;
    ``areas`` collects the area at every tenth of ``t_final``."""
    geometry = realize_multi_compartment(_cell(), h=h, compartments={"cyto", "ext"})
    area0 = _measure(geometry.compartments["cyto"].mesh)
    outputs = [t_final * k / 10 for k in range(1, 11)]

    def record(t: float, fields: dict[str, fem.Function]) -> None:
        if areas is not None:
            areas.append(_measure(geometry.compartments["cyto"].mesh))

    result = integrate_multi_compartment(
        load_yaml(_partition_math(velocity, species)),
        geometry,
        t_final=t_final,
        motion_membrane="pm",
        stride_ends=[t_final * k / strides for k in range(1, strides + 1)],
        output_times=outputs if areas is not None else (),
        on_output=record if areas is not None else None,
    )
    return _measure(geometry.compartments["cyto"].mesh), result, area0


def _midpoint_dilation(a: float, strides: int) -> list[float]:
    """The explicit midpoint rule's area ratio (r/r₀)² for r' = α(t) r, α = a cos ωt, at every tenth of t = 1: what
    the scheme computes exactly, the cell being similar to itself."""
    dt, r, ratios = 1.0 / strides, 1.0, []
    for k in range(strides):
        t = k * dt
        alpha = a * math.cos(_OMEGA * t)
        r *= 1.0 + dt * a * math.cos(_OMEGA * (t + 0.5 * dt)) * (1.0 + 0.5 * dt * alpha)
        if (k + 1) % (strides // 10) == 0:
            ratios.append(r * r)
    return ratios


_OUTSIDE = {"s": ("ext", 'diffusion: "1.0"', "1.0")}  # a species outside the cell: the partition's route


@pytest.mark.integration
def test_a_uniform_dilation_on_the_partition_is_second_order() -> None:
    # As on the single domain: the front's nodes keep their fractions, so the cell stays similar to itself and its
    # area is the explicit midpoint rule's for r' = α(t) r, to round-off. The largest error at the outputs, measured:
    # 3.2e-3 / 8.1e-4 / 2.1e-4, orders 1.97 / 1.97 (the midpoint time alone, option (b): 0.018 / 0.0090 / 0.0045,
    # first order). Taken at t = 1 alone the rule's error cancels in part (1.3e-3, 5.9e-5, 1.8e-5 for 5, 10, 20)
    errors = []
    for strides in (10, 20, 40):
        areas: list[float] = []
        _, result, area0 = _partition(f"0.6 * cos({_OMEGA} * sim.t) * geom.x", _OUTSIDE, strides, h=0.15, areas=areas)
        ratios = np.asarray(areas) / area0
        assert np.allclose(ratios, _midpoint_dilation(0.6, strides), rtol=1e-9, atol=0.0)  # the rule, exactly
        exact = [_dilation_area_ratio(k / 10, 0.6) for k in range(1, 11)]
        errors.append(float(np.max(np.abs(ratios - exact))))
        assert species_mass(result, "s") == pytest.approx(_measure_box() - area0, rel=1e-11)  # kept to round-off
    assert all(order >= 1.8 for order in _orders(errors)), (errors, _orders(errors))


def _measure_box() -> float:
    return 4.0  # the 2 × 2 box


@pytest.mark.integration
def test_a_normal_speed_that_reads_the_time_on_the_partition_is_second_order() -> None:
    # s(t) = 0.2 (1 + sin 6t) along the normal (a normal law, ADR 026): the radius R₀ + ∫s. Against a fine-stride
    # reference on the same mesh, so the front's spatial error drops out. Measured (h = 0.15): 4.2e-3 / 1.0e-3 /
    # 2.4e-4, orders 2.03 / 2.07; the reference's area within 0.16 % of π (R₀ + ∫s)²
    velocity = "0.2 * (1.0 + sin(6.0 * sim.t)) * geom.normal"
    areas = [_partition(velocity, _OUTSIDE, strides, h=0.15, t_final=0.5)[0] for strides in (5, 10, 20, 80)]
    errors = [abs(a - areas[-1]) for a in areas[:-1]]
    assert all(order >= 1.8 for order in _orders(errors)), (errors, _orders(errors))
    radius = _R0 + 0.2 * (0.5 + (1.0 - math.cos(3.0)) / 6.0)
    assert areas[-1] == pytest.approx(math.pi * radius**2, rel=3e-3)


def test_the_stride_mesh_velocity_keeps_a_species_drifting_with_the_dilation_uniform() -> None:
    # α constant, the cell's species drifting with the dilation velocity α x (ADR 027 decision 2, review finding 2):
    # the transport relative to the mesh, −u (c − w)·∇q, vanishes on the front when w is the stride's whole
    # displacement over Δt (the drift held on the midpoint mesh), so u stays uniform, u₀ |Ω₀| / |Ω(t)|. The first
    # half's displacement over Δt/2 instead leaves it non-uniform. A membrane species riding the same dilation checks
    # the membrane's v and w_Γ alike. Measured (h = 0.15): the relative spread of u 2.2e-10, of ρ 6.4e-11
    alpha = 0.3
    species = {
        "u": ("cyto", f'diffusion: "1e-3", relative_advection: "{alpha} * geom.x"', "1.0"),
        "rho": ("pm", 'diffusion: "1e-3"', "1.0"),
    }
    area, result, area0 = _partition(f"{alpha} * geom.x", species, 10, h=0.15)
    u = result.fields["u"].x.array
    assert np.ptp(u) / np.mean(u) < 1e-6, np.ptp(u)
    assert np.mean(u) == pytest.approx(area0 / area, rel=1e-6)
    rho = result.fields["rho"].x.array
    assert np.ptp(rho) / np.mean(rho) < 1e-6, np.ptp(rho)


@pytest.mark.integration
def test_a_front_that_reads_a_species_is_predicted_at_its_midpoint(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    # s = 0.1 trace(X) along the normal, X decaying (X' = −X) and diluted as the cell grows (its material at rest,
    # zero total flux relative to the membrane). With the predictor the second evaluation reads X at t^{n+½}; without
    # it, Xⁿ. Against a fine-stride reference. ADR 027 decision 5 asks for the order measured, not a bound: measured
    # (h = 0.15) 2.5e-4 / 7.8e-5 / 2.4e-5, orders 1.68 / 1.72, accepted by Jim 2026-12-11 (ADR 027, decision 5's
    # implementation amendment) — the species' own time error (ADR 015: the bulk's order 1.15–1.45, open) reaches the
    # front through trace(X); the threshold is 1.5, with the negative control below. The cost of a stride with the
    # predictor against the same mesh's strides for a front that reads no species is recorded (printed): 20 strides
    # took 64 s with it and 68 s without, then 54 s and 54 s, on a loaded machine (2026-12-11): within the noise.
    species = {"X": ("cyto", 'diffusion: "1.0", source: "-X"', "1.0")}
    areas = [
        _partition("0.1 * trace(X) * geom.normal", species, strides, h=0.15, t_final=0.5)[0]
        for strides in (5, 10, 20, 80)
    ]
    errors = [abs(a - areas[-1]) for a in areas[:-1]]
    assert all(order >= 1.5 for order in _orders(errors)), (errors, _orders(errors))
    # the negative control: the predictor switched off, the second evaluation reading Xⁿ (carried to the midpoint
    # mesh), against the same reference. Measured: 5.9e-3 / 2.9e-3 / 1.5e-3, orders 1.01 / 1.01: first order, 24–62x
    # the predicted errors
    with monkeypatch.context() as patch:
        patch.setattr(moving_partition, "front_reads_species", lambda velocity, species: False)
        lagged = [
            abs(_partition("0.1 * trace(X) * geom.normal", species, strides, h=0.15, t_final=0.5)[0] - areas[-1])
            for strides in (5, 10, 20)
        ]
    with capsys.disabled():
        print(f"\npredicted {errors} orders {_orders(errors)}; lagged {lagged} orders {_orders(lagged)}")
    assert all(b > 2.0 * a for a, b in zip(errors, lagged, strict=True)), (errors, lagged)
    seconds = {}
    for velocity in ("0.1 * trace(X) * geom.normal", "0.1 * exp(-sim.t) * geom.normal"):
        started = time.perf_counter()
        _partition(velocity, species, 20, h=0.15, t_final=0.5)
        seconds[velocity] = time.perf_counter() - started
    with capsys.disabled():
        print(f"\npredicted strides {seconds}")


def test_a_half_move_left_pending_for_a_remesh_is_made_as_the_stride_prepared_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The remesh trigger fires before the third stride's second half-move: the stride stops with D₂ pending, and the
    # next segment (here on the same mesh) makes the membrane move the stride prepared, by node identity, before going
    # on (ADR 028 A1 (a′), amending ADR 027 decision 4's forward-Euler half). The totals are kept, and the area is an
    # uninterrupted run's: forward Euler's half had differed by (Δt/2)(F₂ − F₁) = 0.025 (s(0.125) − s(0.1)) on the
    # radius, 2πR times that on the area (2.45e-3, measured before A1).
    velocity = "0.2 * (1.0 + sin(6.0 * sim.t)) * geom.normal"
    species = {"s": ("ext", 'diffusion: "1.0"', "1.0"), "rho": ("pm", 'diffusion: "0.1"', "1.0")}
    md = load_yaml(_partition_math(velocity, species))
    ends = [0.05 * k for k in range(1, 11)]
    calls = [0]

    def degraded(self: moving_partition.MovingPartition) -> bool:
        calls[0] += 1
        return calls[0] == 6  # each stride asks twice: before each half-move

    geometry = realize_multi_compartment(_cell(), h=0.08, compartments={"cyto", "ext"})
    rho0, s0 = _measure(geometry.membranes["pm"].mesh), _measure_box() - _measure(geometry.compartments["cyto"].mesh)
    with monkeypatch.context() as patch:
        patch.setattr(moving_partition.MovingPartition, "degraded", degraded)
        first = integrate_multi_compartment(
            md, geometry, t_final=0.5, motion_membrane="pm", stride_ends=ends, stop_for_remesh=True
        )
    pending = first.pending_move
    assert first.needs_remesh and isinstance(pending, moving_partition.PendingMove)
    assert (pending.t_end, pending.length) == pytest.approx((0.15, 0.025))
    assert first.final_time == pytest.approx(0.15)
    second = integrate_multi_compartment(
        md,
        geometry,
        t_final=0.5,
        motion_membrane="pm",
        stride_ends=[e for e in ends if e > 0.15 + 1e-12],
        t_start=first.final_time,
        initial=first.fields,
        pending_move=first.pending_move,
    )
    assert not second.needs_remesh and second.final_time == pytest.approx(0.5)
    assert species_mass(second, "rho") == pytest.approx(rho0, rel=1e-11)
    assert species_mass(second, "s") == pytest.approx(s0, rel=1e-11)
    area = _measure(geometry.compartments["cyto"].mesh)
    uninterrupted, _, _ = _partition(velocity, species, 10, t_final=0.5)
    offset = 0.025 * 0.2 * (math.sin(6.0 * 0.125) - math.sin(6.0 * 0.1))
    radius = math.sqrt(uninterrupted / math.pi)
    print(
        f"area against the uninterrupted run: {uninterrupted - area:.2e} (forward Euler's half: "
        f"{2.0 * math.pi * radius * offset:.2e})"
    )
    assert abs(uninterrupted - area) < 1e-3 * abs(2.0 * math.pi * radius * offset), (area, uninterrupted)
