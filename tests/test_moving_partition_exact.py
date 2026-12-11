"""A constructed exact solution on a moving partition (ADR 015): the moments carried through each half-stride move.

The membrane, a circle, expands along its normal: `v = a n`, so its radius is `R(t) = 0.5 + a t`. Inside it a bulk
species at rest, `u = e^{-t} (2 + cos(π r²))`, driven by `F = ∂_t u − D Δu`; on it a species riding the
membrane and diluting as it stretches, `ρ = 1 + t²` (on a circle `∇_Γ·v = a / R`). They exchange mass through a
Robin flux on the bulk side, `D ∂_n u + a u = c(t) trace(u)` — the total flux relative to the moving membrane,
as the solver states it — with `c(t) = D u_r / u + a` at `r = R(t)`, and the membrane gives up what the bulk
receives (`−c(t) trace(u)` in its source, plus the known remainder that keeps `ρ` exact).

The geometry is traced at eight times the mesh's density, so the error measured is the solver's, not the
traced circle's (the realizer's default contour grid would cap the convergence below h ≈ extent / 50).
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import ufl
from dolfinx import fem

from tests.test_moving_partition import _cell
from vcell_fenics.backend.multi_compartment import (
    MultiCompartmentResult,
    integrate_multi_compartment,
    realize_multi_compartment,
)
from vcell_fenics.formalism.schema import (
    BCInterfaceFlux,
    MathDescription,
    MotionPrescribedVelocity,
    Subdomain,
    TemplateEquation,
    Variable,
    WeakFormEquation,
)

_A, _D, _DG, _PI = 0.2, 0.5, 0.1, math.pi
_R = f"(0.5 + {_A} * sim.t)"
_S = "(geom.x[0]**2 + geom.x[1]**2)"
_SOURCE = (
    f"exp(-sim.t) * (-(2 + cos({_PI} * {_S})) "
    f"+ {_D} * (4 * {_PI} * sin({_PI} * {_S}) + 4 * {_PI}**2 * {_S} * cos({_PI} * {_S})))"
)
# a time-dependent speed (ADR 027 decision 5): a(t) = 0.2 (1 + sin 4t), R(t) = 0.5 + 0.2 (t + (1 − cos 4t)/4)
_A_OF_T = "(0.2 * (1 + sin(4 * sim.t)))"
_R_OF_T = "(0.5 + 0.2 * (sim.t + (1 - cos(4 * sim.t)) / 4))"


def _coupling(speed: str, radius: str) -> str:
    """c(t) = D u_r / u + a at r = R(t)."""
    return f"({_D} * (-2 * {_PI} * {radius} * sin({_PI} * {radius}**2)) / (2 + cos({_PI} * {radius}**2)) + {speed})"


def _rho_source(speed: str, radius: str) -> str:
    c = _coupling(speed, radius)
    on_membrane = f"(exp(-sim.t) * (2 + cos({_PI} * {radius}**2)))"
    return f"2 * sim.t + (1 + sim.t**2) * {speed} / {radius} - {c} * trace(u) + {c} * {on_membrane}"


_C = _coupling(str(_A), _R)


def _exact_u(x: np.ndarray, t: float) -> np.ndarray:
    return np.asarray(math.exp(-t) * (2.0 + np.cos(_PI * (x[0] ** 2 + x[1] ** 2))))


def _model(speed: str = str(_A), radius: str = _R) -> MathDescription:
    """The membrane moving at the normal speed ``speed`` (its radius ``radius``, `0.5 + ∫speed`)."""
    return MathDescription(
        geometry="cell",
        subdomains=[
            Subdomain(name="cyto", kind="volume"),
            Subdomain(name="ext", kind="volume"),
            Subdomain(name="pm", kind="surface", motion=MotionPrescribedVelocity(velocity=f"{speed} * geom.normal")),
        ],
        variables=[Variable(name="u", subdomain="cyto"), Variable(name="rho", subdomain="pm")],
        equations=[
            TemplateEquation(
                template="bulk_radv_diff",
                variable="u",
                subdomain="cyto",
                temporality="time_dependent",
                terms={"diffusion": str(_D), "source": _SOURCE},
                initial_condition=f"2 + cos({_PI} * {_S})",
            ),
            TemplateEquation(
                template="surface_pde_with_dilution",
                variable="rho",
                subdomain="pm",
                temporality="time_dependent",
                terms={"diffusion": str(_DG), "source": _rho_source(speed, radius)},
                initial_condition="1.0",
            ),
        ],
        boundary_conditions=[
            BCInterfaceFlux(variable="u", boundary="pm", expression=f"{_coupling(speed, radius)} * trace(u)")
        ],
    )


def _solve(
    h: float, strides: int, t_final: float = 1.0, model: MathDescription | None = None
) -> MultiCompartmentResult:
    geometry = realize_multi_compartment(_cell(), h=h, compartments={"cyto"}, resolution=round(2.0 / h * 8) + 1)
    return integrate_multi_compartment(
        model if model is not None else _model(),
        geometry,
        t_final=t_final,
        motion_membrane="pm",
        stride_ends=[t_final * k / strides for k in range(1, strides + 1)],
    )


def _errors(result: MultiCompartmentResult, t: float = 1.0) -> tuple[float, float]:
    """The relative L2 error of u (against the exact solution interpolated at degree 3) and the largest error of ρ."""
    u = result.fields["u"]
    exact = fem.Function(fem.functionspace(u.function_space.mesh, ("Lagrange", 3)))
    exact.interpolate(lambda x: _exact_u(x, t))
    error = math.sqrt(float(np.real(fem.assemble_scalar(fem.form((u - exact) ** 2 * ufl.dx)))))
    norm = math.sqrt(float(np.real(fem.assemble_scalar(fem.form(exact**2 * ufl.dx)))))
    return error / norm, float(np.abs(result.fields["rho"].x.array - (1.0 + t**2)).max())


def test_the_solution_converges_to_the_exact_one_under_refinement() -> None:
    # h halved with the strides quadrupled (the study: u 1.14e-2 → 4.8e-3, ρ 7.8e-3 → 2.4e-3, toward second order)
    coarse = _errors(_solve(0.2, 5))
    fine = _errors(_solve(0.1, 20))
    assert fine[0] < 6e-3 and fine[1] < 3e-3
    assert coarse[0] / fine[0] > 2.0  # u
    assert coarse[1] / fine[1] > 2.8  # ρ


def test_the_membrane_species_is_second_order_in_the_stride() -> None:
    # on one mesh, against a fine-stride reference: the symmetric split's time error (the study: rate 2.0)
    reference = _solve(0.2, 40).fields["rho"].x.array
    coarse = np.abs(_solve(0.2, 5).fields["rho"].x.array - reference).max()
    fine = np.abs(_solve(0.2, 10).fields["rho"].x.array - reference).max()
    assert math.log2(coarse / fine) > 1.7


def test_a_time_dependent_speed_keeps_the_membrane_species_second_order_in_the_stride() -> None:
    # The speed a(t) = 0.2 (1 + sin 4t) reads sim.t, so the two half-moves differ (the constant speed's are equal and
    # cannot see the front's timing, ADR 027 Context): the explicit midpoint rule's front and the stride's whole
    # displacement as the species' mesh velocity (decisions 1 and 2). ρ against a fine-stride reference, as above.
    # Measured: ρ's order 2.27 (5.8e-3 → 1.2e-3), u's 1.87 (1.1e-2 → 3.0e-3; ADR 015 found 1.15–1.45 for u, open);
    # against the exact solution at 40 strides u 7.3e-3 (relative L2), ρ 5.0e-3.
    model = _model(_A_OF_T, _R_OF_T)
    reference = _solve(0.2, 40, model=model)
    coarse, fine = _solve(0.2, 5, model=model), _solve(0.2, 10, model=model)
    rho = [np.abs(r.fields["rho"].x.array - reference.fields["rho"].x.array).max() for r in (coarse, fine)]
    assert math.log2(rho[0] / rho[1]) > 1.7, rho
    u = [np.abs(r.fields["u"].x.array - reference.fields["u"].x.array).max() for r in (coarse, fine)]
    assert math.log2(u[0] / u[1]) > 1.0, u
    # and the exact solution, as the constant speed's at h = 0.2 (u 1.14e-2, ρ 7.8e-3 there)
    u_error, rho_error = _errors(reference)
    assert u_error < 2e-2 and rho_error < 1e-2, (u_error, rho_error)


@pytest.mark.parametrize("strides", [3, 7])
def test_mass_is_exchanged_exactly(strides: int) -> None:
    # without the manufactured sources only the exchange moves mass: the total is kept to round-off at any stride
    from dataclasses import replace

    md = _model()
    equations: list[WeakFormEquation | TemplateEquation] = []
    for eq in md.equations:
        assert isinstance(eq, TemplateEquation)
        terms = {k: v for k, v in eq.terms.items() if k != "source"}
        if eq.variable == "rho":
            terms["source"] = f"-{_C} * trace(u)"
        equations.append(replace(eq, terms=terms))
    totals: dict[float, float] = {}

    def record(t: float, fields: dict[str, fem.Function]) -> None:
        totals[t] = sum(float(np.real(fem.assemble_scalar(fem.form(fields[name] * ufl.dx)))) for name in ("u", "rho"))

    geometry = realize_multi_compartment(_cell(), h=0.2, compartments={"cyto"}, resolution=81)
    integrate_multi_compartment(
        replace(md, equations=equations),
        geometry,
        t_final=1.0,
        output_times=[0.0, 1.0],
        on_output=record,
        motion_membrane="pm",
        stride_ends=[k / strides for k in range(1, strides + 1)],
    )
    assert totals[1.0] == pytest.approx(totals[0.0], rel=1e-12)
