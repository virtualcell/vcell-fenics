"""A rejected step must not move the method of lines' starting point.

`reaction_diffusion._run_time_stepper` evaluates its residual and Jacobian on `state`, and `_set_state` copies
each stage iterate into `state`'s vector. When TS was also handed that vector as its solution, a rejected step
overwrote the step's starting value, and the retry started from the rejected attempt's iterate. The error was
≈ |u̇|·dt₀, independent of h, which cut three method-of-lines MMS cases with time-dependent data to order 0.52
once ADR 022's tighter per-species tolerances made the first step's rejection routine (found by the 0.3.0
release qualification, 2026-12-11). TS now steps its own copy.

The check: a field without transport, ``u̇ = cos(ω t)``, ``u(0) = 0``, so ``u = sin(ω t)/ω`` at every node, with
a first step far too large for the tolerances, which the controller must reject and retry.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from vcell_fenics.backend import assemble
from vcell_fenics.backend.geometry import make_disk_geometry
from vcell_fenics.backend.reaction_diffusion import integrate_discrete_problem
from vcell_fenics.backend.tolerances import ToleranceScaling
from vcell_fenics.formalism.schema import (
    MathDescription,
    ParameterConstant,
    Subdomain,
    TemplateEquation,
    Variable,
)


@pytest.mark.parametrize("scaling", ["species", "scalar"])
def test_a_rejected_first_step_restarts_from_the_steps_start(scaling: ToleranceScaling) -> None:
    omega = 10.0
    md = MathDescription(
        geometry="disk",
        subdomains=[Subdomain(name="cell", kind="volume")],
        variables=[Variable(name="u", subdomain="cell")],
        parameters=[ParameterConstant(name="w", value=omega)],
        equations=[
            TemplateEquation(
                template="lumped_ode",
                variable="u",
                subdomain="cell",
                temporality="time_dependent",
                terms={"rate": "cos(w * sim.t)"},
                initial_condition="0.0",
            )
        ],
    )
    problem = assemble(md, make_disk_geometry("disk", volume_subdomain="cell", h=0.3), dt=0.05)
    t_final = 0.5
    result = integrate_discrete_problem(
        problem, t_final=t_final, dt_initial=0.1, rtol=1e-9, atol=1e-12, tolerance_scaling=scaling
    )
    exact = math.sin(omega * t_final) / omega
    error = float(np.max(np.abs(result.solution.x.array - exact)))
    # with the old aliasing the retry started up to dt₀ = 0.1 late: an error of order |u̇|·dt₀ ≈ 0.1
    assert error < 1e-6, f"max error {error:.3e} against sin(ωt)/ω = {exact:.6f}"
