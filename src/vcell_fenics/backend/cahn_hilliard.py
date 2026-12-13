"""Cahn–Hilliard phase separation — a prototype diffuse-interface template.

A first test of the "new physics enters as a template" maturation pipeline
(`docs/modeling/validation-and-diagnostics.md` §1.1): an expert-authored weak-form expansion,
which a later increment can *solidify* into a first-class formal template (a registry entry,
reserved names, mixed-space assembly through the formalism).

**The phases are partially coincident, not disjoint.** Unlike the sharp-interface ALE membrane
(two spatially *disjoint* regions across a zero-width boundary, `backend/fsi.py`) or the
two-phase cytoplasm mixture (two velocity fields *coincident everywhere* as volume fractions,
`backend/multiphase.py`), Cahn–Hilliard is **one conserved order parameter** `φ` whose two
phases — the wells of a double-well free energy, here `φ = 0` and `φ = 1` — meet at a **diffuse
interface** of width ~`ε`, where they mix. The relevant biology is liquid–liquid phase
separation (biomolecular condensates / membraneless organelles).

**This is a *resolved* diffuse-interface model, not a *regularizing* phase-field.** The same
Cahn–Hilliard machinery serves two epistemically opposite roles (see `docs/modeling/approaches.md`
§C). *Regularizing* use (Approach C, the phase-field cell *membrane*): the boundary is physically
sharp and `ε` is an artificial numerical thickness taken `ε → 0` toward a matched-asymptotic
sharp-interface limit, with results meant to be `ε`-independent. This module is the *other* use:
the interface is **physically diffuse** (the interfacial layer of a demixing liquid), so `ε` is a
**physical material length** kept **finite** — the equilibrium profile is `φ = ½[1 + tanh((x−c)/2δ)]`
with a real width `δ = ε/√(2W)` (verified against the analytic tanh in the tests), there is **no
sharp-interface limit** to target, and the mesh must **resolve** `δ` (an under-resolved interface is
what drove the interfacial overshoot the convex splitting later tamed). One-word tell: **resolved**
(a diffuse layer that is physical and must be meshed), not **regularized** (a diffuse layer that
approximates a sharp one and would be removed as `ε → 0`).

The PDE is 4th order,

    ∂φ/∂t = ∇·(M ∇μ),   μ = f'(φ) − ε² ∇²φ,   f(φ) = W φ²(1 − φ)²,

handled as a **mixed `(φ, μ)` system** — two coupled 2nd-order weak forms on a `[P1, P1]` space
(`φ`/`μ` same order; this mixed structure is *not* inf-sup-constrained, unlike Stokes), solved
with Newton each step (`f'` is nonlinear). A `θ`-scheme on the chemical potential gives the time
discretisation. Two properties make it verifiable: the order parameter is **exactly conserved**
(`∮` no-flux ⇒ `d/dt ∫φ = 0`), and the **free energy** `F = ∫[f(φ) + ε²/2 |∇φ|²] dx` is a
Lyapunov functional of the continuous dynamics (Cahn–Hilliard is its gradient flow) that the
discretisation **decreases unconditionally** via **convex splitting** (Eyre): `f = f_c − f_e`
with both parts convex (`f_c = f + (A/2)φ²`, `f_e = (A/2)φ²`, `A ≥ W = well_height`), treating
`f_e'` explicitly. This adds a stabilisation `A·(φⁿ⁺¹ − φⁿ)` to the chemical potential that
vanishes at steady state (so the equilibrium is unchanged) and makes the energy decrease for
*any* step — verified in the tests, and it also tames the interfacial overshoot the plain
fully-implicit scheme showed. Set `stabilization = 0` to recover that plain (non-stable) scheme.

Verified (`tests/test_backend_cahn_hilliard.py`): from a near-uniform spinodal initial state the
field separates toward the two wells across diffuse interfaces, `∫φ` is conserved to round-off,
and the free energy decreases monotonically.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import NamedTuple

import basix.ufl
import ufl
from dolfinx import fem
from dolfinx.fem.petsc import NonlinearProblem
from dolfinx.mesh import Mesh
from mpi4py import MPI

from vcell_fenics.backend._typing import UflExpr
from vcell_fenics.backend.assemble import _compile_context
from vcell_fenics.backend.compiler import CompileContext, compile_expression
from vcell_fenics.backend.geometry import Geometry, cross_validate
from vcell_fenics.backend.linear_solvers import direct_lu
from vcell_fenics.backend.solver_checks import solve_checked
from vcell_fenics.formalism.parser import parse
from vcell_fenics.formalism.schema import MathDescription, TemplateEquation
from vcell_fenics.formalism.validator import FormalismValidationError, validate_or_raise

# Default height of the double-well `W φ²(1−φ)²`; its wells (the two phases) are at φ = 0 and
# φ = 1, and the spinodal (unstable) band where it phase-separates is φ ∈ ((3−√3)/6, (3+√3)/6)
# ≈ (0.21, 0.79). Independent of W.
_DEFAULT_WELL_HEIGHT = 100.0


def _double_well_derivative(phi: UflExpr, well_height: float) -> UflExpr:
    """`f'(φ)` for `f(φ) = W φ²(1−φ)²` — i.e. `2W φ(1−φ)(1−2φ)`."""
    return 2.0 * well_height * phi * (1.0 - phi) * (1.0 - 2.0 * phi)


def cahn_hilliard_free_energy(phi: fem.Function, *, epsilon: float, well_height: float = _DEFAULT_WELL_HEIGHT) -> float:
    """The Cahn–Hilliard free energy `F = ∫[W φ²(1−φ)² + ε²/2 |∇φ|²] dx` — the bulk double-well
    plus the gradient (interface) penalty. The Lyapunov functional the dynamics decrease."""

    mesh = phi.function_space.mesh
    bulk = well_height * phi**2 * (1.0 - phi) ** 2
    gradient = 0.5 * epsilon**2 * ufl.dot(ufl.grad(phi), ufl.grad(phi))
    local = fem.assemble_scalar(fem.form((bulk + gradient) * ufl.dx(domain=mesh)))
    return float(mesh.comm.allreduce(local, op=MPI.SUM))


def solve_cahn_hilliard(
    mesh: Mesh,
    *,
    initial: fem.Function,
    dt: float,
    n_steps: int,
    mobility: float = 1.0,
    epsilon: float = 0.1,
    well_height: float = _DEFAULT_WELL_HEIGHT,
    theta: float = 1.0,
    stabilization: float | None = None,
) -> tuple[fem.Function, list[float]]:
    """Integrate Cahn–Hilliard for `n_steps` steps of `dt`, returning the final order parameter
    `φ` and the free-energy history (one value per step, plus the initial).

    `initial` is a scalar P1 `Function` holding the initial `φ` (e.g. `0.5 + small noise`, in the
    spinodal band, for spinodal decomposition). `mobility` is `M`, `epsilon` is the interface
    width scale `ε` (so the gradient-energy coefficient is `ε²`), and `theta` weights the chemical
    potential in time (`1` = backward Euler, the default — most dissipative; `0.5` = Crank–Nicolson
    is 2nd-order). `stabilization` is the convex-splitting strength `A`: `None` (default) uses the
    unconditionally energy-stable `A = well_height` (Eyre — the free energy decreases for *any* dt);
    `0.0` recovers the plain fully-implicit scheme (energy-stable only for a small enough step). The
    stabilisation vanishes at steady state, so the equilibrium `φ` is unchanged. No-flux (natural)
    boundary, so `φ` is conserved. Each step is a Newton solve of the coupled `(φ, μ)` residual.

    A whole-history convenience over `_step_cahn_hilliard`: it consumes the per-step generator and
    records the free energy at each yielded state. For a time-lapse of the *template* (snapshots at
    chosen times, from a declarative model), use `iter_cahn_hilliard`.
    """

    # Convex-splitting stabilisation strength. `None` ⇒ the energy-stable default `A = well_height` (the
    # max concavity of `f`), which makes the scheme unconditionally gradient-stable; `0.0` recovers the
    # plain fully-implicit scheme. See `_step_cahn_hilliard`.
    if stabilization is None:
        stabilization = well_height

    energies: list[float] = []
    phi_final = initial
    for phi_final in _step_cahn_hilliard(
        mesh,
        initial=initial,
        dt=dt,
        n_steps=n_steps,
        mobility=mobility,
        epsilon=epsilon,
        well_height=well_height,
        theta=theta,
        stabilization=stabilization,
    ):
        energies.append(cahn_hilliard_free_energy(phi_final, epsilon=epsilon, well_height=well_height))
    return phi_final, energies


def _step_cahn_hilliard(
    mesh: Mesh,
    *,
    initial: fem.Function,
    dt: float,
    n_steps: int,
    mobility: float,
    epsilon: float,
    well_height: float,
    theta: float,
    stabilization: float,
) -> Iterator[fem.Function]:
    """The Cahn–Hilliard time loop as a generator: assemble the mixed `(φ, μ)` Newton problem once,
    then yield the order parameter `φ` (a fresh collapsed `Function`) at the initial state and after
    each of `n_steps` solves — `n_steps + 1` yields in all. Yielding per step lets the caller stream
    snapshots, track energy, or stop early without the solver knowing about any of it."""

    p1 = basix.ufl.element("Lagrange", mesh.basix_cell(), 1)
    mixed = fem.functionspace(mesh, basix.ufl.mixed_element([p1, p1]))
    solution = fem.Function(mixed)  # (φ, μ) at the new step
    previous = fem.Function(mixed)  # (φ, μ) at the old step
    phi, mu = ufl.split(solution)
    phi_old, mu_old = ufl.split(previous)
    test_phi, test_mu = ufl.TestFunctions(mixed)
    dx = ufl.Measure("dx", domain=mesh)

    solution.sub(0).interpolate(initial)  # φ from the IC; μ starts at 0
    solution.x.scatter_forward()
    previous.x.array[:] = solution.x.array

    mu_mid = (1.0 - theta) * mu_old + theta * mu
    # φ equation: ∂φ/∂t = ∇·(M∇μ)  ⇒  ∫(φ − φ⁰)q + dt·M ∫∇μ·∇q = 0
    residual = (phi - phi_old) * test_phi * dx + dt * mobility * ufl.dot(ufl.grad(mu_mid), ufl.grad(test_phi)) * dx
    # μ definition: μ = f'(φ) − ε²∇²φ  ⇒  ∫μ·v − ∫f'(φ)·v − ε² ∫∇φ·∇v = 0
    residual += mu * test_mu * dx - _double_well_derivative(phi, well_height) * test_mu * dx
    # Convex-splitting stabilisation (Eyre): with `f(φ)=Wφ²(1−φ)²`, `f''` dips to `−W` at φ=0.5, so the
    # fully-implicit `f'` is not unconditionally energy-stable. Split `f = f_c − f_e` with
    # `f_c = f + (A/2)φ²`, `f_e = (A/2)φ²` (both convex for A ≥ W = well_height); treating `f_e'` explicitly
    # adds the term `A·(φⁿ⁺¹ − φⁿ)` to μ. It vanishes at steady state (equilibrium unchanged) and makes the
    # free energy decrease for *any* dt. `stabilization = 0` recovers the plain (non-stable) scheme.
    residual -= stabilization * (phi - phi_old) * test_mu * dx
    residual -= epsilon**2 * ufl.dot(ufl.grad(phi), ufl.grad(test_mu)) * dx

    problem = NonlinearProblem(
        residual,
        solution,
        petsc_options_prefix=f"vcellfenics_cahnhilliard_{id(solution):x}_",
        petsc_options={"snes_type": "newtonls", "snes_rtol": 1.0e-9, **direct_lu(solution.function_space.mesh.comm)},
    )

    yield solution.sub(0).collapse()  # the initial state
    for _ in range(n_steps):
        solve_checked(problem, "the Cahn-Hilliard step")
        previous.x.array[:] = solution.x.array
        yield solution.sub(0).collapse()


def _constant_slot(terms: dict[str, str], name: str, default: float, ctx: CompileContext) -> float:
    """A Cahn–Hilliard scalar slot (`mobility` / `interface_width` / `well_height`) as a float.
    Absent ⇒ the default; present ⇒ compiled and required to be a constant (a spatially-varying
    coefficient is a later increment)."""

    if name not in terms:
        return default
    compiled = compile_expression(parse(terms[name]), ctx)
    if not isinstance(compiled, fem.Constant):
        raise NotImplementedError(f"Cahn–Hilliard slot {name!r} must be a constant in v1, got {terms[name]!r}")
    return float(compiled.value)


class _CahnHilliardSetup(NamedTuple):
    """The realized inputs of a `cahn_hilliard` template equation: the mesh, the interpolated initial
    `φ`, and the three physical scales (M, ε, W). Shared by `run_cahn_hilliard` and `iter_cahn_hilliard`."""

    mesh: Mesh
    initial: fem.Function
    mobility: float
    epsilon: float
    well_height: float


def _prepare_cahn_hilliard(md: MathDescription, geometry: Geometry, *, seed: int = 0) -> _CahnHilliardSetup:
    """Validate a Cahn–Hilliard model + geometry and realize the template inputs. The model declares
    one `cahn_hilliard` equation governing a scalar `φ` on a volume subdomain, with the physical
    scales as slots (`mobility`, `interface_width` = ε, `well_height` = W, each a constant; defaults
    `1`, `0.1`, `100`) and `φ`'s `initial_condition`. The auxiliary chemical potential `μ` is
    internal to the expansion, so it needs no variable and no reserved name. `seed` seeds any random
    primitives (`normal`/`uniform`) in the IC — e.g. spinodal noise `0.5 + normal(0, 0.02)`."""

    validate_or_raise(md)
    geometry_errors = cross_validate(md, geometry)
    if geometry_errors:
        raise FormalismValidationError(geometry_errors)

    equation = next(
        (e for e in md.equations if isinstance(e, TemplateEquation) and e.template == "cahn_hilliard"), None
    )
    if equation is None or equation.initial_condition is None:
        raise ValueError("run_cahn_hilliard needs a model with a cahn_hilliard equation and an initial condition")

    mesh = geometry.mesh_of(equation.subdomain)
    ctx = _compile_context(md, mesh, seed=seed)
    space = fem.functionspace(mesh, ("Lagrange", 1))
    initial = fem.Function(space)
    ic = compile_expression(parse(equation.initial_condition), ctx)
    initial.interpolate(fem.Expression(ic, space.element.interpolation_points))

    return _CahnHilliardSetup(
        mesh=mesh,
        initial=initial,
        mobility=_constant_slot(equation.terms, "mobility", 1.0, ctx),
        epsilon=_constant_slot(equation.terms, "interface_width", 0.1, ctx),
        well_height=_constant_slot(equation.terms, "well_height", _DEFAULT_WELL_HEIGHT, ctx),
    )


def run_cahn_hilliard(
    md: MathDescription, geometry: Geometry, *, dt: float, t_final: float, theta: float = 1.0, seed: int = 0
) -> fem.Function:
    """Drive the Cahn–Hilliard *template* from a validated MathDescription — the solidified formal
    template (`formalism/templates.py`) on top of the `solve_cahn_hilliard` expansion. Integrates
    from the IC to `t_final` in steps of `dt`, returning the final `φ`. `seed` seeds any random IC
    primitives. For a time-lapse (snapshots at chosen times), use `iter_cahn_hilliard`."""

    setup = _prepare_cahn_hilliard(md, geometry, seed=seed)
    phi, _ = solve_cahn_hilliard(
        setup.mesh,
        initial=setup.initial,
        dt=dt,
        n_steps=round(t_final / dt),
        mobility=setup.mobility,
        epsilon=setup.epsilon,
        well_height=setup.well_height,
        theta=theta,
    )
    return phi


def iter_cahn_hilliard(
    md: MathDescription,
    geometry: Geometry,
    *,
    dt: float,
    t_final: float,
    every: int = 1,
    theta: float = 1.0,
    seed: int = 0,
) -> Iterator[tuple[float, fem.Function]]:
    """Drive the Cahn–Hilliard template as a **time-lapse**: yield `(t, φ)` snapshots from the
    declarative model, at the initial state and then every `every` steps (and always the final
    step), through to `t_final`. This is the realization's first-class stepping interface — a
    time-resolved demo (e.g. a tiled phase-separation sequence) is a thin consumer of it, with no
    solver internals leaking into the caller. Each yielded `φ` is a fresh collapsed `Function`, so
    snapshots can be retained. `seed` seeds any random IC primitives. Conservation and energy decay
    hold across the stream exactly as for `run_cahn_hilliard` (same expansion); compute the free
    energy of any snapshot with `cahn_hilliard_free_energy`."""

    setup = _prepare_cahn_hilliard(md, geometry, seed=seed)
    n_steps = round(t_final / dt)
    for step, phi in enumerate(
        _step_cahn_hilliard(
            setup.mesh,
            initial=setup.initial,
            dt=dt,
            n_steps=n_steps,
            mobility=setup.mobility,
            epsilon=setup.epsilon,
            well_height=setup.well_height,
            theta=theta,
            stabilization=setup.well_height,  # energy-stable convex-splitting default (A = W)
        )
    ):
        if step % every == 0 or step == n_steps:
            yield step * dt, phi
