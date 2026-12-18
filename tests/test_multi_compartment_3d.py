"""The multi-compartment solver (the runner's fixed-domain path) in 3D: a surface PDE on a fixed sphere, and
region variables (verification matrix rows 2 and 5).

- **Surface diffusion on a sphere** of radius R. A spherical harmonic Y_l^m is an eigenfunction of the
  Laplace–Beltrami operator, −Δ_Γ Y = l(l+1)/R² Y, so ``∂u/∂t = D Δ_Γ u`` with ``u(0) = c₀ + Y`` has the exact
  solution ``c₀ + Y e^{−D l(l+1) t / R²}``. The test reads the decay rate off the projection on the initial
  field and the error against the exact field, for l = 1 (z/r) and l = 2 (xy/r²), under refinement: P1 on the
  polyhedral sphere converges at second order in both. The total is kept to round-off (a constant plus Y_1).
  The model also carries an inert cytosolic species, so its equations span two subdomains and the runner sends
  it here (`runner._is_multi_compartment`), as it would a VCell model with a membrane species.
- **Region variables (T5 ``region_ode``)** on a ball in a box: a membrane potential ``C dV/dt = −g (V − E)``,
  exact ``V = E + (V₀ − E) e^{−g t / C}``, whose error is the time integrator's alone (it shrinks with the
  tolerance), as in 2D (`test_backend_region_variables.py`, on the older integrator); and a well-mixed cytosol
  ``N`` exchanging with a diffusing outside ``e`` by ``P (e − N)``: as ``e``'s diffusion grows the means follow
  the two-pool exchange ODE from the realized volumes and area (the fast-diffusion limit), and ``|cyt| N + ∫e``
  is kept.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest
import scipy.linalg as sla
import ufl
from dolfinx import fem

from vcell_fenics.backend.multi_compartment import (
    MultiCompartmentGeometry,
    integrate_multi_compartment,
    realize_multi_compartment,
    species_mass,
)
from vcell_fenics.formalism.geometry_schema import GeometryDescription, SubVolume, SurfaceClass
from vcell_fenics.formalism.schema import (
    BCInterfaceFlux,
    MathDescription,
    ParameterConstant,
    Subdomain,
    TemplateEquation,
    Variable,
)


def sphere_in_a_box(radius: float = 0.5, half: float = 1.0) -> GeometryDescription:
    """A ball ``cyt`` of ``radius`` at the centre of the box [−half, half]³ of ``ec``, membrane ``pm``."""

    return GeometryDescription(
        name="cell",
        dim=3,
        extent=(2 * half, 2 * half, 2 * half),
        origin=(-half, -half, -half),
        subvolumes=(
            SubVolume(
                name="cyt", type="analytic", expression=f"geom.x[0]**2 + geom.x[1]**2 + geom.x[2]**2 < {radius**2}"
            ),
            SubVolume(name="ec", type="analytic", expression="1"),
        ),
        surfaces=(SurfaceClass(name="pm", inside="cyt", outside="ec"),),
    )


def _time_dependent(template: str, variable: str, subdomain: str, ic: str, **terms: str) -> TemplateEquation:
    return TemplateEquation(
        template=template,
        variable=variable,
        subdomain=subdomain,
        temporality="time_dependent",
        terms=terms,
        initial_condition=ic,
    )


# --- row 2: surface diffusion on a fixed sphere ----------------------------------------------------------------

RADIUS, SURFACE_D, T_FINAL = 1.0, 0.1, 1.0
_R = "sqrt(geom.x[0]**2 + geom.x[1]**2 + geom.x[2]**2)"
HARMONICS = {1: f"geom.x[2] / {_R}", 2: f"geom.x[0] * geom.x[1] / ({_R} ** 2)"}  # Y_1^0 and Y_2^{-2}, unnormalized


def _surface_model(ic: str) -> MathDescription:
    return MathDescription(
        geometry="cell",
        subdomains=[Subdomain(name="cyt", kind="volume"), Subdomain(name="pm", kind="surface")],
        variables=[Variable(name="c", subdomain="cyt"), Variable(name="u", subdomain="pm")],
        parameters=[ParameterConstant(name="D", value=SURFACE_D)],
        equations=[
            _time_dependent("bulk_radv_diff", "c", "cyt", "1.0", diffusion="1.0"),
            _time_dependent("surface_pde_with_dilution", "u", "pm", ic, diffusion="D"),
        ],
    )


def _sphere(h: float) -> MultiCompartmentGeometry:
    return realize_multi_compartment(sphere_in_a_box(RADIUS, 1.5), h=h, compartments={"cyt"})


def _decay(geometry: MultiCompartmentGeometry, degree: int) -> tuple[float, float]:
    """The relative error of the decay rate (read off the projection on the initial field) and the relative L2
    error against the exact field (the initial field scaled by its exact decay), at ``T_FINAL``."""

    md = _surface_model(HARMONICS[degree])
    initial = integrate_multi_compartment(md, geometry, t_final=1e-9).fields["u"]
    final = integrate_multi_compartment(md, geometry, t_final=T_FINAL, rtol=1e-9, atol=1e-12).fields["u"]
    mesh = final.function_space.mesh
    exact_rate = SURFACE_D * degree * (degree + 1) / RADIUS**2

    def integral(form: ufl.core.expr.Expr) -> float:
        return float(mesh.comm.allreduce(fem.assemble_scalar(fem.form(form * ufl.dx(domain=mesh))).real))

    rate = -math.log(integral(final * initial) / integral(initial * initial)) / T_FINAL
    exact = fem.Function(final.function_space)
    exact.x.array[:] = initial.x.array * math.exp(-exact_rate * T_FINAL)
    error = math.sqrt(integral((final - exact) ** 2) / integral(exact**2))
    return rate / exact_rate - 1.0, error


def test_surface_diffusion_on_a_fixed_sphere_decays_at_the_harmonics_rate_and_keeps_its_total() -> None:
    geometry = _sphere(0.3)
    rate_error, l2 = _decay(geometry, 1)
    print(f"h = 0.3, l = 1: decay rate error {rate_error:.2e}, L2 error {l2:.2e}")
    assert 0.0 < rate_error < 0.05 and l2 < 1e-2  # measured: see the convergence test
    md = _surface_model(f"2.0 + {HARMONICS[1]}")
    start = integrate_multi_compartment(md, geometry, t_final=1e-9)
    end = integrate_multi_compartment(md, geometry, t_final=T_FINAL, rtol=1e-9, atol=1e-12)
    assert species_mass(end, "u") == pytest.approx(species_mass(start, "u"), rel=1e-12)  # measured ≈ 5e-15
    assert species_mass(end, "c") == pytest.approx(species_mass(start, "c"), rel=1e-12)


@pytest.mark.integration
def test_surface_diffusion_on_a_fixed_sphere_converges_at_second_order() -> None:
    errors: dict[int, list[tuple[float, float]]] = {degree: [] for degree in HARMONICS}
    widths = (0.4, 0.2, 0.1)
    for h in widths:
        geometry = _sphere(h)
        for degree in HARMONICS:
            errors[degree].append(_decay(geometry, degree))
    for degree, rows in errors.items():
        rates = [math.log2(a[0] / b[0]) for a, b in itertools.pairwise(rows)]
        l2 = [math.log2(a[1] / b[1]) for a, b in itertools.pairwise(rows)]
        print(f"l = {degree}: (rate error, L2) {rows}; orders: rate {rates}, L2 {l2}")
        assert all(r[0] > 0 for r in rows)  # the polyhedral sphere decays a little fast
        assert min(rates) > 1.8 and min(l2) > 1.8, (degree, rates, l2)  # measured 1.98–2.05


# --- row 5: region variables -----------------------------------------------------------------------------------

TIMES = (0.0, 0.25, 0.5, 1.0)
_P, _G, _C, _E, _V0, _N0 = 0.5, 2.0, 0.5, -60.0, -20.0, 4.0


def region_model(diffusion: float) -> MathDescription:
    """A well-mixed cytosol ``N`` (a region variable) exchanging with ``e`` outside by ``P (e − N)``, and a
    membrane potential ``V`` on ``pm`` (a region variable) relaxing as ``C dV/dt = −g (V − E)``."""

    return MathDescription(
        geometry="cell",
        subdomains=[
            Subdomain(name="cyt", kind="volume"),
            Subdomain(name="ec", kind="volume"),
            Subdomain(name="pm", kind="surface"),
        ],
        variables=[
            Variable(name="N", subdomain="cyt", space="region"),
            Variable(name="e", subdomain="ec"),
            Variable(name="V", subdomain="pm", space="region"),
        ],
        parameters=[
            ParameterConstant(name="P", value=_P),
            ParameterConstant(name="g", value=_G),
            ParameterConstant(name="C", value=_C),
            ParameterConstant(name="E", value=_E),
        ],
        equations=[
            _time_dependent("region_ode", "N", "cyt", str(_N0)),
            _time_dependent("bulk_radv_diff", "e", "ec", "0.0", diffusion=str(diffusion)),
            _time_dependent("region_ode", "V", "pm", str(_V0), region_rate="-g * (V - E) / C"),
        ],
        boundary_conditions=[
            BCInterfaceFlux(variable="N", boundary="pm", expression="P * (e - N)"),
            BCInterfaceFlux(variable="e", boundary="pm", expression="P * (N - e)"),
        ],
    )


@pytest.fixture(scope="module")
def ball() -> MultiCompartmentGeometry:
    return realize_multi_compartment(sphere_in_a_box(), h=0.15)


def _region_run(
    geometry: MultiCompartmentGeometry, diffusion: float, rtol: float
) -> dict[float, tuple[float, float, float]]:
    """(N, the mean of e, V) at each of ``TIMES``."""

    rows: dict[float, tuple[float, float, float]] = {}
    volume = geometry.sizes["ec"]

    def record(t: float, fields: dict[str, fem.Function]) -> None:
        e = fields["e"]
        mean = float(fem.assemble_scalar(fem.form(e * ufl.dx(domain=e.function_space.mesh))).real) / volume
        rows[t] = (float(fields["N"].x.array[0]), mean, float(fields["V"].x.array[0]))

    integrate_multi_compartment(
        region_model(diffusion),
        geometry,
        t_final=TIMES[-1],
        output_times=TIMES,
        on_output=record,
        rtol=rtol,
        atol=1e-12,
    )
    assert set(rows) == set(TIMES)
    return rows


def test_a_3d_membrane_potential_matches_its_exact_relaxation(ball: MultiCompartmentGeometry) -> None:
    def error(rtol: float) -> float:
        rows = _region_run(ball, 100.0, rtol)
        return max(abs(rows[t][2] - (_E + (_V0 - _E) * math.exp(-_G * t / _C))) for t in TIMES)

    loose, tight = error(1e-6), error(1e-9)
    print(f"V's error against its exact relaxation: rtol 1e-6 {loose:.2e}, 1e-9 {tight:.2e}")
    assert loose < 1e-2  # on a 40 mV relaxation; measured 9.0e-4
    assert tight < loose / 50.0  # measured 9.1e-6


@pytest.mark.integration
def test_a_3d_well_mixed_cytosol_approaches_the_two_pool_exchange_and_conserves(
    ball: MultiCompartmentGeometry,
) -> None:
    sizes = ball.sizes
    k_in, k_out = _P * sizes["pm"] / sizes["cyt"], _P * sizes["pm"] / sizes["ec"]
    rates = np.array([[-k_in, k_in], [k_out, -k_out]])
    gaps = []
    for diffusion in (10.0, 100.0):
        rows = _region_run(ball, diffusion, 1e-9)
        exact = {t: sla.expm(rates * t) @ np.array([_N0, 0.0]) for t in TIMES}
        gaps.append(max(float(np.max(np.abs(np.array(rows[t][:2]) - exact[t]))) for t in TIMES) / _N0)
        totals = [rows[t][0] * sizes["cyt"] + rows[t][1] * sizes["ec"] for t in TIMES]
        assert totals == pytest.approx([_N0 * sizes["cyt"]] * len(TIMES), rel=1e-12)  # measured 1.3e-14
        assert rows[TIMES[-1]][0] < 0.8 * _N0  # it did exchange
    print(f"gap to the two-pool exchange (relative to N0): D = 10 {gaps[0]:.2e}, D = 100 {gaps[1]:.2e}")
    # measured 3.10e-3 and 3.12e-4 (relative to N0 = 4)
    assert gaps[1] < 1e-3
    assert gaps[1] < 0.2 * gaps[0]  # the well-mixed limit: the gap closes like 1/D
