"""The moving partition in 3D through remeshes (vcell-fenics ADR 028 increments 1 and 2b, decision 8 as amended by
Amendment 1 A1 and A7).

- **The rotating sphere** (a ball of radius 0.5 in [-1, 1]³ rotating about z at ω = 3, a species inside, outside and
  on the membrane): on `main` before increment 1 it tangled at t = 0.3 (h = 0.15); now it runs to t = 2 through
  remeshes, every total kept to round-off, and its radius, read at stride ends, grows only by the explicit midpoint
  rule's `√(1 + θ⁴/4)` per stride (θ = ωΔt), about 2.5e-3 by t = 2: the pending half-move after a remesh carries the
  stride's prepared membrane move (A1 (a′)), where forward Euler had added θ²/4 per pending remesh (+2.5 % at
  h = 0.1, about +4.8 % at h = 0.15 in spike S1).
- **One forced pending stride:** the totals across the pending move itself, the membrane exactly where the stride
  with no remesh puts it, and the bulk residual of the new mesh's own interior extension.
- **A nested static compartment** (a nucleus inside a translating cell): its membrane and its membrane species copied
  bit for bit across every remesh; the run stops by name when the cell's membrane reaches it (decision 4).
- **A manufactured solution on both sides** of an expanding sphere (decision 8 as amended in the second review): it
  converges through forced remeshes.
- **The membrane renewed (increment 2b):** the furrow front renews its membrane where increment 1 stopped (t = 3.45
  at h = 1) and stops by name when the renewal is too coarse for its groove (`MembraneRemeshTooCoarse`), or, with
  those stops lifted, runs on through the renewal with every total kept until the groove closes (contact); an
  expanding sphere runs past twice its radius, its density converging; the rotating sphere never renews it.
- **MPI:** the rotating sphere on two ranks through a remesh, and the expanding sphere through a membrane renewal, as
  on one; the Netgen child's abort under `mpiexec -n 2` is a named stop on both ranks.
"""

from __future__ import annotations

import math
import re
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import ufl
from dolfinx import fem
from scipy.spatial import cKDTree

from vcell_fenics.backend.moving_partition import FrontContact, MovingPartition, PendingMove
from vcell_fenics.backend.multi_compartment import (
    MultiCompartmentGeometry,
    MultiCompartmentResult,
    integrate_multi_compartment,
    realize_multi_compartment,
)
from vcell_fenics.backend.partition_remesh_3d import remesh_moving_partition, transfer_compartment_3d
from vcell_fenics.cli import main
from vcell_fenics.formalism import load_yaml
from vcell_fenics.formalism.geometry_schema import GeometryDescription, SubVolume, SurfaceClass
from vcell_fenics.formalism.schema import (
    BCInterfaceFlux,
    MathDescription,
    MotionPrescribedVelocity,
    Subdomain,
    TemplateEquation,
    Variable,
)
from vcell_fenics.results import Bundle

_GEOMETRY = """
geometry_description:
  name: cell
  dim: 3
  extent: [2.0, 2.0, 2.0]
  origin: [-1.0, -1.0, -1.0]
  subvolumes:
    - { name: cyto, type: analytic, expression: "geom.x[0]**2 + geom.x[1]**2 + geom.x[2]**2 < 0.25" }
    - { name: ext, type: analytic, expression: "1.0" }
  surfaces:
    - { name: pm, inside: cyto, outside: ext }
"""

_ROTATING = """
math_description:
  geometry: cell
  subdomains:
    - { name: cyto, kind: volume }
    - { name: ext, kind: volume }
    - { name: pm, kind: surface, motion: { kind: prescribed, velocity: "3.0 * [-geom.x[1], geom.x[0], 0.0]" } }
  variables:
    - { name: u, subdomain: cyto }
    - { name: w, subdomain: ext }
    - { name: rho, subdomain: pm }
  equations:
    - { template: bulk_radv_diff, variable: u, subdomain: cyto, temporality: time_dependent,
        terms: { diffusion: "0.1" }, initial_condition: "1.0 + geom.x[0]" }
    - { template: bulk_radv_diff, variable: w, subdomain: ext, temporality: time_dependent,
        terms: { diffusion: "0.1" }, initial_condition: "1.0 + geom.x[1]" }
    - { template: surface_pde_with_dilution, variable: rho, subdomain: pm, temporality: time_dependent,
        terms: { diffusion: "0.1" }, initial_condition: "1.0 + geom.x[0]" }
"""

_DT = 0.05
_THETA = 3.0 * _DT
_MIDPOINT_DRIFT_PER_STRIDE = math.sqrt(1.0 + _THETA**4 / 4.0) - 1.0  # the explicit midpoint rule's, for a rotation


def _cell() -> GeometryDescription:
    return GeometryDescription(
        name="cell",
        dim=3,
        extent=(2.0, 2.0, 2.0),
        origin=(-1.0, -1.0, -1.0),
        subvolumes=(
            SubVolume(name="cyto", type="analytic", expression="geom.x[0]**2 + geom.x[1]**2 + geom.x[2]**2 < 0.25"),
            SubVolume(name="ext", type="analytic", expression="1.0"),
        ),
        surfaces=(SurfaceClass(name="pm", inside="cyto", outside="ext"),),
    )


def _argv(tmp_path: Path, math_text: str, geometry_text: str, *extra: str) -> list[str]:
    (tmp_path / "math.yaml").write_text(math_text)
    (tmp_path / "geom.yaml").write_text(geometry_text)
    return ["--math", str(tmp_path / "math.yaml"), "--geometry", str(tmp_path / "geom.yaml"), *extra]


def _radius_drift(bundle: Bundle) -> list[float]:
    """The membrane's largest x–y radius at every output (stride ends), relative to its value at t = 0."""
    radii = [float(np.linalg.norm(bundle.coords("pm", row)[:, :2], axis=1).max()) for row in range(len(bundle.times))]
    return [r / radii[0] - 1.0 for r in radii]


@pytest.mark.integration
@pytest.mark.parametrize("h", [0.15, 0.1])
def test_a_rotating_sphere_runs_through_remeshes_with_its_radius_and_totals_kept(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], h: float
) -> None:
    argv = _argv(
        tmp_path, _ROTATING, _GEOMETRY, "--h", str(h), "--dt", str(_DT), "--t-final", "2", "--output-dt", "0.25"
    )
    assert main([*argv, "--out", str(tmp_path / "out")]) == 0
    log = capsys.readouterr().err
    remeshes = log.count("remeshed the moving partition")
    pending = log.count("second half-move follows on the new mesh")
    assert remeshes >= 4 and pending >= 1, log[-3000:]
    # a rigid rotation keeps the membrane's triangles: increment 2b never renews it (ADR 028 decision 8)
    assert "the moving membrane 'pm' remeshed (" not in log
    bundle = Bundle.open(tmp_path / "out" / "results.fenics")
    drift = _radius_drift(bundle)
    no_remesh = (1.0 + _MIDPOINT_DRIFT_PER_STRIDE) ** 40 - 1.0
    print(f"h = {h}: {remeshes} remeshes ({pending} pending); radius drift at the outputs", [f"{d:.2e}" for d in drift])
    print(f"  the midpoint rule's own drift by t = 2: {no_remesh:.2e}")
    assert abs(drift[-1]) < 1e-2  # decision 8
    assert abs(drift[-1]) < 2.0 * no_remesh + 2e-4  # no step at the pending remeshes (A1)
    for domain, variable in (("cyto", "u"), ("ext", "w"), ("pm", "rho")):
        totals = bundle.stats(domain, variable)[:, 1]
        assert np.allclose(totals, totals[0], rtol=1e-12, atol=0.0), (variable, totals)


def _first_stride(
    geometry: MultiCompartmentGeometry, md: MathDescription, force_pending: bool
) -> MultiCompartmentResult:
    """The stride [0, 0.05] with ``stop_for_remesh``; ``force_pending`` makes the remesh trigger fire after the
    integration, so the stride's second half-move is left pending."""
    original = MovingPartition.degraded
    calls = [0]

    def degraded(self: MovingPartition) -> bool:
        calls[0] += 1
        return calls[0] == 2  # before D₁: no; after the integration: yes

    if force_pending:
        MovingPartition.degraded = degraded  # type: ignore[method-assign]
    try:
        return integrate_multi_compartment(
            md, geometry, t_final=_DT, motion_membrane="pm", stride_ends=[_DT], stop_for_remesh=force_pending
        )
    finally:
        MovingPartition.degraded = original  # type: ignore[method-assign]


def _total(f: Any) -> float:
    return float(np.real(fem.assemble_scalar(fem.form(f * ufl.dx))))


def test_a_forced_pending_stride_completes_the_midpoint_rule_on_the_new_mesh() -> None:
    # A1's test (A7, first): one stride with an unmoved-skeleton remesh forced at its midpoint, against the same stride
    # with no remesh. The membrane ends exactly where the stride with no remesh puts it (its prepared move carried by
    # node identity); each total is kept across the pending move itself; the bulk differs by the new mesh's own
    # interior extension (the residual, reported).
    md = load_yaml(_ROTATING)
    reference = _first_stride(realize_multi_compartment(_cell(), h=0.2), md, force_pending=False)
    geometry = realize_multi_compartment(_cell(), h=0.2)
    stopped = _first_stride(geometry, md, force_pending=True)
    assert stopped.needs_remesh and isinstance(stopped.pending_move, PendingMove)
    fields = {sub: {name: stopped.fields[name]} for name, sub in (("u", "cyto"), ("w", "ext"), ("rho", "pm"))}
    remeshed = remesh_moving_partition(geometry, _cell(), fields, h=0.2)
    before = {name: _total(f) for name, f in remeshed.fields.items()}
    done = integrate_multi_compartment(
        md,
        remeshed.geometry,
        t_final=_DT,
        motion_membrane="pm",
        stride_ends=[_DT],
        t_start=_DT,
        initial=remeshed.fields,
        pending_move=stopped.pending_move,
        stop_for_remesh=True,
    )
    after = {name: _total(done.fields[name]) for name in before}
    for name in before:
        assert after[name] == pytest.approx(before[name], rel=1e-12), name  # across the pending move itself
    # the membrane: where the stride with no remesh put it, node by node
    ref_pm = reference.fields["rho"].function_space.tabulate_dof_coordinates()
    new_pm = done.fields["rho"].function_space.tabulate_dof_coordinates()
    distance, twin = cKDTree(ref_pm).query(new_pm)
    print(f"membrane nodes against the stride with no remesh: largest distance {distance.max():.2e}")
    assert distance.max() < 1e-12
    rho_gap = np.abs(done.fields["rho"].x.array - reference.fields["rho"].x.array[twin]).max()
    print(f"rho against the stride with no remesh: {rho_gap:.2e}")
    assert rho_gap < 1e-10  # the membrane species' stride is exactly the one integrated (measured 1.1e-12)
    # the bulk residual: the remeshed stride's fields against the unremeshed ones projected onto its mesh (the regions
    # coincide, the membrane being where the reference put it)
    for name, sub in (("u", "cyto"), ("w", "ext")):
        new = done.fields[name]
        projected, _ = transfer_compartment_3d({name: reference.fields[name]}, new.function_space)
        ref = projected[name]
        l2 = math.sqrt(_total((new - ref) ** 2) / _total(ref**2))
        largest = float(np.abs(new.x.array - ref.x.array).max() / np.abs(ref.x.array).max())
        print(f"bulk residual of {name} ({sub}): relative L2 {l2:.2e}, largest {largest:.2e} of its largest value")
        assert l2 < 1e-2  # a local O(|D₂,new − D₂,old|) term, not a lost total


_NESTED_GEOMETRY = GeometryDescription(
    name="nested",
    dim=3,
    extent=(2.0, 2.0, 2.0),
    origin=(-1.0, -1.0, -1.0),
    subvolumes=(
        SubVolume(name="nuc", type="analytic", expression="(geom.x[0] - 0.15)**2 + geom.x[1]**2 + geom.x[2]**2 < 0.04"),
        SubVolume(name="cyto", type="analytic", expression="geom.x[0]**2 + geom.x[1]**2 + geom.x[2]**2 < 0.36"),
        SubVolume(name="ext", type="analytic", expression="1.0"),
    ),
    surfaces=(
        SurfaceClass(name="nm", inside="nuc", outside="cyto"),
        SurfaceClass(name="pm", inside="cyto", outside="ext"),
    ),
)


def _nested_math(speed: float) -> MathDescription:
    """The cell translating in −x at ``speed`` around a static nucleus; a species in each compartment and on each
    membrane."""

    def bulk(variable: str, subdomain: str, ic: str) -> TemplateEquation:
        return TemplateEquation(
            template="bulk_radv_diff",
            variable=variable,
            subdomain=subdomain,
            temporality="time_dependent",
            terms={"diffusion": "0.1"},
            initial_condition=ic,
        )

    def surface(variable: str, subdomain: str, ic: str) -> TemplateEquation:
        return TemplateEquation(
            template="surface_pde_with_dilution",
            variable=variable,
            subdomain=subdomain,
            temporality="time_dependent",
            terms={"diffusion": "0.05"},
            initial_condition=ic,
        )

    return MathDescription(
        geometry="nested",
        subdomains=[
            Subdomain(name="nuc", kind="volume"),
            Subdomain(name="cyto", kind="volume"),
            Subdomain(name="ext", kind="volume"),
            Subdomain(name="nm", kind="surface"),
            Subdomain(name="pm", kind="surface", motion=MotionPrescribedVelocity(velocity=f"[-{speed}, 0.0, 0.0]")),
        ],
        variables=[
            Variable(name="n", subdomain="nuc"),
            Variable(name="u", subdomain="cyto"),
            Variable(name="w", subdomain="ext"),
            Variable(name="m", subdomain="nm"),
            Variable(name="rho", subdomain="pm"),
        ],
        equations=[
            bulk("n", "nuc", "1.0 + geom.x[0]"),
            bulk("u", "cyto", "1.0 + geom.x[1]"),
            bulk("w", "ext", "1.0 + geom.x[2]"),
            surface("m", "nm", "1.0 + geom.x[1]"),
            surface("rho", "pm", "1.0 + geom.x[0]"),
        ],
    )


def _sorted(points: np.ndarray, *values: np.ndarray) -> tuple[np.ndarray, ...]:
    order = np.lexsort(points.T)
    return (points[order], *(v[order] for v in values))


def _tets(mesh: Any) -> np.ndarray:
    """A tetrahedral mesh's cells as their corner coordinates, each cell's corners sorted and the cells sorted: equal
    arrays are the same tetrahedra at the same coordinates, bit for bit, whatever the numbering."""
    n = mesh.topology.index_map(3).size_local
    corners = np.asarray(mesh.geometry.x)[np.asarray(mesh.geometry.dofmap)[:n]]
    keyed = np.array([c[np.lexsort(c.T[::-1])].ravel() for c in corners])
    return keyed[np.lexsort(keyed.T[::-1])]


@pytest.mark.integration
def test_a_nested_static_compartment_is_kept_bit_for_bit_until_the_cell_reaches_it() -> None:
    # Jim, 2026-12-13, option (b): a compartment no moving surface bounds (the nucleus) is held by the mesh motion and
    # kept by every remesh: its tetrahedra and coordinates bit for bit across moves and remeshes, its species and its
    # membrane's copied bit for bit at each remesh. The run stops by name on contact with it (decision 4).
    md, h = _nested_math(0.5), 0.15
    geometry = realize_multi_compartment(_NESTED_GEOMETRY, h=h)
    variables = {"nuc": ["n"], "cyto": ["u"], "ext": ["w"], "nm": ["m"], "pm": ["rho"]}
    t, initial, pending, remeshes = 0.0, None, None, 0
    ends = [_DT * k for k in range(1, 41)]
    nucleus = _tets(geometry.mesh_of("nuc"))
    with pytest.raises(FrontContact, match="membrane 'nm'"):
        while True:
            try:
                result = integrate_multi_compartment(
                    md,
                    geometry,
                    t_final=ends[-1],
                    motion_membrane="pm",
                    stride_ends=[e for e in ends if e > t + 1e-12] or [ends[-1]],
                    t_start=t,
                    initial=initial,
                    pending_move=pending,
                    stop_for_remesh=True,
                )
            finally:  # across the moves, the stopping one included
                assert np.array_equal(_tets(geometry.mesh_of("nuc")), nucleus)
            assert result.needs_remesh, "the cell never reached the nucleus"
            t, pending = result.final_time, result.pending_move
            fields = {sub: {name: result.fields[name] for name in names} for sub, names in variables.items()}
            remeshed = remesh_moving_partition(geometry, _NESTED_GEOMETRY, fields, h=h, moving=["pm"])
            remeshes += 1
            report = remeshed.report
            assert report is not None and report.kept_tets == len(nucleus)
            # the nucleus: its tetrahedra, its membrane, and both species, bit for bit
            assert np.array_equal(_tets(remeshed.geometry.mesh_of("nuc")), nucleus)
            old_x, new_x = geometry.mesh_of("nm").geometry.x, remeshed.geometry.mesh_of("nm").geometry.x
            assert np.array_equal(_sorted(old_x)[0], _sorted(new_x)[0])
            for name in ("m", "n"):
                old, new = result.fields[name], remeshed.fields[name]
                _, twin = cKDTree(old.function_space.tabulate_dof_coordinates()).query(
                    new.function_space.tabulate_dof_coordinates()
                )
                assert np.array_equal(new.x.array, old.x.array[twin]), name
            assert remeshed.kinds["n"] == "kept"
            print(f"remesh {remeshes} at t = {t:g}: {report.refill_tets} tetrahedra refilled, {report.kept_tets} kept")
            geometry, initial = remeshed.geometry, remeshed.fields
    assert remeshes >= 1
    print(f"stopped by contact with the nucleus at t ≈ {t:g} after {remeshes} remesh(es)")


# --- the manufactured solution on both sides (decision 8, second review; Jim, 2026-12-13, D (a)) ---------------
#
# The membrane moves by a smooth, non-uniform radial field given as an expression of x, v = s(θ) x/|x| with
# s = a (1 + ε cos θ), cos θ = z/|x|: each point keeps its ray, r(θ, t) = R₀ + s(θ) t, so the nodes stay on the exact
# surface. (Not `a * geom.normal`: the area-weighted vertex normal's O(h) error made each node's dilution rate O(1)
# wrong, so ρ's max error stalled near 5e-3 at h = 0.1 and 0.05. With ADR 029's fitted normal, the normal-law twin of
# this test is `test_fitted_normal_3d`'s expanding sphere.)
# On that surface, with N = √(r² + (aεt)² sin²θ), the outward normal is n = α e_r + β e_θ, α = r/N, β = aεt sinθ/N, and
# the surface divergence of v (any extension: ∇·v − n·(∇v)n, ∇·v = 2s/r) is
#   ∇_Γ·v = [2s + (aε)² t r sin²θ/N² − (aεt)² s sin²θ/N²] / r,
# which the membrane's source carries, ρ = 1 + t² being uniform.

_A, _EPS, _D, _D_OUT, _DG, _PI = 0.2, 0.5, 0.5, 0.3, 0.1, math.pi
_S = "(geom.x[0]**2 + geom.x[1]**2 + geom.x[2]**2)"
_RR = f"sqrt({_S})"  # r = |x|
_SIN2 = f"((geom.x[0]**2 + geom.x[1]**2) / {_S})"  # sin²θ
_SPEED = f"({_A} * (1 + {_EPS} * geom.x[2] / {_RR}))"  # s(θ)
_VELOCITY = f"[{_SPEED} * geom.x[0] / {_RR}, {_SPEED} * geom.x[1] / {_RR}, {_SPEED} * geom.x[2] / {_RR}]"
_N2 = f"({_S} + ({_A} * {_EPS} * sim.t)**2 * {_SIN2})"  # N²
_ALPHA = f"({_RR} / sqrt({_N2}))"
_DIV_GAMMA = (
    f"((2 * {_SPEED} + ({_A} * {_EPS})**2 * sim.t * {_RR} * {_SIN2} / {_N2}"
    f" - ({_A} * {_EPS} * sim.t)**2 * {_SPEED} * {_SIN2} / {_N2}) / {_RR})"
)
_CCC = "(cos(3.141592653589793 * geom.x[0]) * cos(3.141592653589793 * geom.x[1]) * cos(3.141592653589793 * geom.x[2]))"
_PIS = "3.141592653589793"
# u = e^{-t} (2 + cos(π r²)) inside: F = ∂_t u − D Δu, Δ cos(π s) = −4π² s cos(π s) − 6π sin(π s) in 3D
_SOURCE_IN = (
    f"exp(-sim.t) * (-(2 + cos({_PIS} * {_S})) + {_D} * (4 * {_PIS}**2 * {_S} * cos({_PIS} * {_S})"
    f" + 6 * {_PIS} * sin({_PIS} * {_S})))"
)
# w = e^{-t} (2 + cos πx cos πy cos πz) outside: Δ(ccc) = −3π² ccc; ∂ₙw = 0 on every box face
_SOURCE_OUT = f"exp(-sim.t) * (-(2 + {_CCC}) + 3 * {_D_OUT} * {_PIS}**2 * {_CCC})"
# the inside's Robin coefficient (D ∂ₙu + (v·n) u)/u, u radial: ∂ₙu = α u_r, v·n = α s
_C_IN = (
    f"({_ALPHA} * ({_D} * (-2 * {_PIS} * {_RR} * sin({_PIS} * {_S})) + {_SPEED} * (2 + cos({_PIS} * {_S})))"
    f" / (2 + cos({_PIS} * {_S})))"
)
# the outside's, n_out = −n: (−D ∇w·n − α s w)/w with ∇w·n = α ∇w·e_r + β ∇w·e_θ and
# β e_θ = (aεt/N)(z x/r², z y/r², −(x² + y²)/r²); ∇w = −π e^{-t}(sin πx cos πy cos πz, …)
_GRAD = [
    f"(-{_PIS} * sin({_PIS} * geom.x[0]) * cos({_PIS} * geom.x[1]) * cos({_PIS} * geom.x[2]))",
    f"(-{_PIS} * cos({_PIS} * geom.x[0]) * sin({_PIS} * geom.x[1]) * cos({_PIS} * geom.x[2]))",
    f"(-{_PIS} * cos({_PIS} * geom.x[0]) * cos({_PIS} * geom.x[1]) * sin({_PIS} * geom.x[2]))",
]
_GRAD_N = (
    f"({_ALPHA} * (geom.x[0] * {_GRAD[0]} + geom.x[1] * {_GRAD[1]} + geom.x[2] * {_GRAD[2]}) / {_RR}"
    f" + {_A} * {_EPS} * sim.t / sqrt({_N2}) * (geom.x[2] * geom.x[0] * {_GRAD[0]} + geom.x[2] * geom.x[1] * {_GRAD[1]}"
    f" - (geom.x[0]**2 + geom.x[1]**2) * {_GRAD[2]}) / {_S})"
)  # ∇w·n / e^{-t}
_C_OUT = f"((-{_D_OUT} * {_GRAD_N} - {_ALPHA} * {_SPEED} * (2 + {_CCC})) / (2 + {_CCC}))"
_RHO_SOURCE = (
    f"2 * sim.t + (1 + sim.t**2) * {_DIV_GAMMA}"
    f" - {_C_IN} * trace(u) + {_C_IN} * exp(-sim.t) * (2 + cos({_PIS} * {_S}))"
    f" - {_C_OUT} * trace(w) + {_C_OUT} * exp(-sim.t) * (2 + {_CCC})"
)


def _manufactured() -> MathDescription:
    return MathDescription(
        geometry="cell",
        subdomains=[
            Subdomain(name="cyto", kind="volume"),
            Subdomain(name="ext", kind="volume"),
            Subdomain(name="pm", kind="surface", motion=MotionPrescribedVelocity(velocity=_VELOCITY)),
        ],
        variables=[
            Variable(name="u", subdomain="cyto"),
            Variable(name="w", subdomain="ext"),
            Variable(name="rho", subdomain="pm"),
        ],
        equations=[
            TemplateEquation(
                template="bulk_radv_diff",
                variable="u",
                subdomain="cyto",
                temporality="time_dependent",
                terms={"diffusion": str(_D), "source": _SOURCE_IN},
                initial_condition=f"2 + cos({_PIS} * {_S})",
            ),
            TemplateEquation(
                template="bulk_radv_diff",
                variable="w",
                subdomain="ext",
                temporality="time_dependent",
                terms={"diffusion": str(_D_OUT), "source": _SOURCE_OUT},
                initial_condition=f"2 + {_CCC}",
            ),
            TemplateEquation(
                template="surface_pde_with_dilution",
                variable="rho",
                subdomain="pm",
                temporality="time_dependent",
                terms={"diffusion": str(_DG), "source": _RHO_SOURCE},
                initial_condition="1.0",
            ),
        ],
        boundary_conditions=[
            BCInterfaceFlux(variable="u", boundary="pm", expression=f"{_C_IN} * trace(u)"),
            BCInterfaceFlux(variable="w", boundary="pm", expression=f"{_C_OUT} * trace(w)"),
        ],
    )


def _exact(name: str, t: float) -> Callable[[np.ndarray], np.ndarray]:
    if name == "u":
        return lambda x: np.asarray(math.exp(-t) * (2.0 + np.cos(_PI * (x[0] ** 2 + x[1] ** 2 + x[2] ** 2))))
    return lambda x: np.asarray(math.exp(-t) * (2.0 + np.cos(_PI * x[0]) * np.cos(_PI * x[1]) * np.cos(_PI * x[2])))


def _relative_l2(f: fem.Function, exact: Callable[[np.ndarray], np.ndarray]) -> float:
    reference = fem.Function(fem.functionspace(f.function_space.mesh, ("Lagrange", 3)))
    reference.interpolate(exact)
    error = math.sqrt(float(np.real(fem.assemble_scalar(fem.form((f - reference) ** 2 * ufl.dx)))))
    return error / math.sqrt(float(np.real(fem.assemble_scalar(fem.form(reference**2 * ufl.dx)))))


def _manufactured_run(
    h: float, strides: int, t_final: float = 0.5, remesh_at: tuple[float, ...] = (0.25,)
) -> dict[str, float]:
    """The manufactured model to ``t_final`` in ``strides`` strides, the partition remeshed (unmoved skeleton, so
    the same number at every refinement) at each of ``remesh_at``; the errors at the end."""

    md = _manufactured()
    geometry = realize_multi_compartment(_cell(), h=h)
    ends = [t_final * k / strides for k in range(1, strides + 1)]
    t, initial = 0.0, None
    for stop in [*remesh_at, t_final]:
        result = integrate_multi_compartment(
            md,
            geometry,
            t_final=stop,
            motion_membrane="pm",
            stride_ends=[e for e in ends if t + 1e-12 < e <= stop + 1e-12],
            t_start=t,
            initial=initial,
        )
        t = stop
        if stop < t_final:
            fields = {sub: {name: result.fields[name]} for name, sub in (("u", "cyto"), ("w", "ext"), ("rho", "pm"))}
            remeshed = remesh_moving_partition(geometry, _cell(), fields, h=h, moving=["pm"])
            geometry, initial = remeshed.geometry, remeshed.fields
    rho = result.fields["rho"]
    exact_rho = 1.0 + t_final**2
    rho_l2 = math.sqrt(float(np.real(fem.assemble_scalar(fem.form((rho - exact_rho) ** 2 * ufl.dx))))) / (
        exact_rho
        * math.sqrt(float(np.real(fem.assemble_scalar(fem.form(fem.Constant(rho.function_space.mesh, 1.0) * ufl.dx)))))
    )
    return {
        "u": _relative_l2(result.fields["u"], _exact("u", t_final)),
        "w": _relative_l2(result.fields["w"], _exact("w", t_final)),
        "rho max": float(np.abs(rho.x.array - exact_rho).max()),
        "rho L2": rho_l2,
    }


@pytest.mark.integration
def test_a_manufactured_solution_on_both_sides_converges_through_remeshes() -> None:
    # h halved with the strides quadrupled (the 2D twin's study), one forced remesh at t = 0.25 at each h; t ≤ 0.5
    # keeps the membrane inside increment 1's size limit (r/R₀ ≤ 1.3 at the pole)
    coarse, fine = _manufactured_run(0.2, 4), _manufactured_run(0.1, 16)
    rates = {name: math.log2(coarse[name] / fine[name]) for name in coarse}
    print("manufactured, h = 0.2 / 0.1:", {k: f"{coarse[k]:.2e} → {fine[k]:.2e} (rate {rates[k]:.2f})" for k in coarse})
    assert rates["u"] > 1.8 and rates["rho max"] > 1.8 and rates["rho L2"] > 1.8, rates
    # The outside's rate is the meshes', not the solver's: the realized CSG meshes are graded with no maxh (the
    # outside's longest edge 0.54 → 0.41 → 0.21 at h = 0.2, 0.1, 0.05), so w's P1 interpolant itself converges at only
    # 1.39 then 1.56 on them (1.64 then 1.93 on uniformly refined meshes), and the solver tracks it at a steady 1.3–1.45
    # times (2026-12-13 study; the remesh adds 2–5 %). Bounded away from first order here.
    assert rates["w"] > 1.0, rates


# --- the membrane limits -----------------------------------------------------------------------------------------

_FURROW_BALL = "(geom.x[0] - 0.173)**2 + (geom.x[1] + 0.091)**2 + (geom.x[2] - 0.057)**2 < 30.0"
_FURROW_RING = (
    "-exp(-geom.x[1]**2 / 0.25) * tanh(sqrt(geom.x[0]**2 + geom.x[2]**2) / 5.0)"
    " / (sqrt(geom.x[0]**2 + geom.x[2]**2) + 1.0e-12) * [geom.x[0], 0.0, geom.x[2]]"
)
_FURROW_GEOMETRY = f"""
geometry_description:
  name: furrow
  dim: 3
  extent: [20.0, 20.0, 20.0]
  origin: [-10.0, -10.0, -10.0]
  subvolumes:
    - {{ name: cyt, type: analytic, expression: "{_FURROW_BALL}" }}
    - {{ name: ec, type: analytic, expression: "1.0" }}
  surfaces:
    - {{ name: pm, inside: cyt, outside: ec }}
"""

_FURROW = f"""
math_description:
  geometry: furrow
  subdomains:
    - {{ name: cyt, kind: volume }}
    - {{ name: ec, kind: volume }}
    - {{ name: pm, kind: surface, motion: {{ kind: prescribed, velocity: "{_FURROW_RING}" }} }}
  variables:
    - {{ name: w, subdomain: ec }}
    - {{ name: rho, subdomain: pm }}
  equations:
    - {{ template: bulk_radv_diff, variable: w, subdomain: ec, temporality: time_dependent,
        terms: {{ diffusion: "1.0" }}, initial_condition: "1.0 + 0.05 * geom.x[1]" }}
    - {{ template: surface_pde_with_dilution, variable: rho, subdomain: pm, temporality: time_dependent,
        terms: {{ diffusion: "0.5" }}, initial_condition: "1.0 + 0.1 * geom.x[0]" }}
"""


def _assert_totals_kept(bundle: Bundle, pairs: tuple[tuple[str, str], ...]) -> None:
    for domain, variable in pairs:
        totals = bundle.stats(domain, variable)[:, 1]
        assert np.allclose(totals, totals[0], rtol=1e-12, atol=0.0), (variable, totals)


@pytest.mark.integration
def test_the_furrow_renews_its_membrane_and_stops_by_name_when_the_renewal_is_too_coarse(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # increment 1 stopped here at t = 3.45 (h = 1) by the membrane's quality limit; increment 2b renews the membrane
    # there, but at h = 1 the groove (0.5 wide) is under h: the renewal changes the area by -2.6 % (and a uniform
    # species locally by 0.56), past Jim's bounds, so the run stops by name with a finer h to try
    argv = _argv(
        tmp_path, _FURROW, _FURROW_GEOMETRY, "--h", "1.0", "--dt", "0.05", "--t-final", "12", "--output-dt", "1"
    )
    assert main([*argv, "--out", str(tmp_path / "out")]) != 0
    log = capsys.readouterr().err
    stop = re.search(r"MembraneRemeshTooCoarse at t = ([0-9.]+): .*?try h ≤ ([0-9]*\.?[0-9]+)", log)
    assert stop is not None, log[-3000:]
    print(f"the furrow stopped at t = {stop.group(1)}, suggesting h ≤ {stop.group(2)}")
    assert 3.0 < float(stop.group(1)) < 4.0 and float(stop.group(2)) < 0.5
    _assert_totals_kept(Bundle.open(tmp_path / "out" / "results.fenics"), (("ec", "w"), ("pm", "rho")))


@pytest.mark.integration
def test_the_furrow_runs_past_increment_1s_stop_through_a_renewal_with_every_total_kept(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    # the machinery, with the renewal's area and local stops lifted: past t = 3.45 through a membrane renewal, every
    # total to round-off, until the groove (0.5 wide) closes within the contact threshold h/4 (t = 4.6 at h = 1)
    from vcell_fenics.backend import partition_membrane_3d

    monkeypatch.setattr(partition_membrane_3d, "LOCAL_STOP", math.inf)
    monkeypatch.setattr(partition_membrane_3d, "AREA_STOP", math.inf)
    argv = _argv(
        tmp_path, _FURROW, _FURROW_GEOMETRY, "--h", "1.0", "--dt", "0.05", "--t-final", "12", "--output-dt", "0.5"
    )
    assert main([*argv, "--out", str(tmp_path / "out")]) != 0
    log = capsys.readouterr().err
    assert log.count("the moving membrane 'pm' remeshed (") >= 1, log[-3000:]
    stop = re.search(r"the moving partition at t = ([0-9.]+): the moving membrane 'pm' has come within", log)
    assert stop is not None, log[-3000:]
    assert float(stop.group(1)) > 4.0
    bundle = Bundle.open(tmp_path / "out" / "results.fenics")
    assert bundle.times[-1] > 3.45
    _assert_totals_kept(bundle, (("ec", "w"), ("pm", "rho")))


_EXPANDING = """
math_description:
  geometry: cell
  subdomains:
    - { name: cyto, kind: volume }
    - { name: ext, kind: volume }
    - { name: pm, kind: surface, motion: { kind: prescribed, velocity: "RADIAL" } }
  variables:
    - { name: w, subdomain: ext }
    - { name: rho, subdomain: pm }
  equations:
    - { template: bulk_radv_diff, variable: w, subdomain: ext, temporality: time_dependent,
        terms: { diffusion: "0.1" }, initial_condition: "1.0" }
    - { template: surface_pde_with_dilution, variable: rho, subdomain: pm, temporality: time_dependent,
        terms: { diffusion: "0.1" }, initial_condition: "1.0" }
"""


def _expanding_argv(tmp_path: Path, h: float, t_final: float) -> list[str]:
    geometry = _GEOMETRY.replace("< 0.25", "< 0.09")  # R₀ = 0.3
    r = "sqrt(geom.x[0]**2 + geom.x[1]**2 + geom.x[2]**2)"
    # radially at 0.5, as an expression of position
    expanding = _EXPANDING.replace("RADIAL", f"[0.5 * geom.x[0] / {r}, 0.5 * geom.x[1] / {r}, 0.5 * geom.x[2] / {r}]")
    return _argv(
        tmp_path, expanding, geometry, "--h", str(h), "--dt", "0.05", "--t-final", str(t_final), "--output-dt", "0.1"
    )


@pytest.mark.integration
def test_an_expanding_sphere_runs_past_twice_its_radius_and_its_density_converges(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # increment 1 stopped it by the size criterion near R/R₀ = 2 (t ≈ 0.6); increment 2b renews its membrane there and
    # it runs to R/R₀ = 2.67 (t = 1). Its uniform density is exactly (R₀/R)² while the membrane is a scaled copy of
    # the realized one (radial nodes), so the error at t = 1 is the renewal's: the conservative transfer's O(h²)
    # change of density where the remesh changes the area (measured 4.5e-3 at h = 0.1, 2.4e-3 at h = 0.07: order 1.8;
    # max |c_const − 1| at the renewal 0.044 and 0.021)
    errors = []
    for h in (0.1, 0.07):
        out = tmp_path / f"h{h}"
        out.mkdir()
        assert main([*_expanding_argv(out, h, 1.0), "--out", str(out / "out")]) == 0
        log = capsys.readouterr().err
        renewals = log.count("the moving membrane 'pm' remeshed (")
        assert renewals >= 1, log[-3000:]
        bundle = Bundle.open(out / "out" / "results.fenics")
        for domain, variable in (("ext", "w"), ("pm", "rho")):
            totals = bundle.stats(domain, variable)[:, 1]
            assert np.allclose(totals, totals[0], rtol=1e-12, atol=0.0), (variable, totals)
        last = len(bundle.times) - 1
        assert bundle.times[last] == pytest.approx(1.0)
        exact = (0.3 / (0.3 + 0.5 * bundle.times[last])) ** 2
        errors.append(float(np.abs(bundle.field("pm", "rho", last) / exact - 1.0).max()))
        print(f"h = {h}: {renewals} membrane renewal(s), max |rho / exact - 1| at t = 1: {errors[-1]:.3e}")
    rate = math.log(errors[0] / errors[1]) / math.log(0.1 / 0.07)
    print(f"order {rate:.2f}")
    assert errors[0] < 1e-2 and rate > 1.4


def _image_expanding_geometry(h: float) -> str:
    """The expanding sphere's ball (R₀ = 0.3) as a segmented image at voxels of h/2, as geometry YAML."""

    from vcell_fenics.formalism import dump_geometry_yaml
    from vcell_fenics.formalism.geometry_schema import GeometryImage, PixelClass

    n = round(2.0 / (0.5 * h)) + 1
    c = np.linspace(-1.0, 1.0, n)
    xx, yy, zz = np.meshgrid(c, c, c, indexing="ij")
    labels = np.where(xx**2 + yy**2 + zz**2 < 0.09, 1, 2).astype(np.uint8)
    names = ("cyto", "ext")
    return dump_geometry_yaml(
        GeometryDescription(
            name="cell",
            dim=3,
            extent=(2.0, 2.0, 2.0),
            origin=(-1.0, -1.0, -1.0),
            subvolumes=tuple(SubVolume(name, "image", pixel_value=k + 1) for k, name in enumerate(names)),
            surfaces=(SurfaceClass(name="pm", inside="cyto", outside="ext"),),
            image=GeometryImage.from_voxels(
                "seg", labels.T, tuple(PixelClass(nm, k + 1) for k, nm in enumerate(names))
            ),
        )
    )


@pytest.mark.integration
def test_an_expanding_sphere_on_an_image_skeleton_runs_through_a_renewal_and_converges(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # the image path end to end (decision 8 as the review recommended): the ball segmented at voxels of h/2, its
    # SurfaceNets membrane renewed before the run, renewed again in the run as it doubles its radius, every total to
    # round-off, and the density's error at t = 1 falling with h
    r = "sqrt(geom.x[0]**2 + geom.x[1]**2 + geom.x[2]**2)"
    expanding = _EXPANDING.replace("RADIAL", f"[0.5 * geom.x[0] / {r}, 0.5 * geom.x[1] / {r}, 0.5 * geom.x[2] / {r}]")
    errors = []
    for h in (0.1, 0.07):
        out = tmp_path / f"h{h}"
        out.mkdir()
        argv = _argv(
            out,
            expanding,
            _image_expanding_geometry(h),
            "--h",
            str(h),
            "--dt",
            "0.05",
            "--t-final",
            "1",
            "--output-dt",
            "0.1",
        )
        assert main([*argv, "--out", str(out / "out")]) == 0
        log = capsys.readouterr().err
        assert "before the run, the moving membrane 'pm' remeshed" in log, log[-3000:]
        renewals = log.count("  the moving membrane 'pm' remeshed (")
        assert renewals >= 1, log[-3000:]
        bundle = Bundle.open(out / "out" / "results.fenics")
        _assert_totals_kept(bundle, (("ext", "w"), ("pm", "rho")))
        last = len(bundle.times) - 1
        exact = (0.3 / (0.3 + 0.5 * bundle.times[last])) ** 2
        errors.append(float(np.abs(bundle.field("pm", "rho", last) / exact - 1.0).max()))
        print(f"image, h = {h}: {renewals} renewal(s) in the run, max |rho / exact - 1| at t = 1: {errors[-1]:.3e}")
    rate = math.log(errors[0] / errors[1]) / math.log(0.1 / 0.07)
    print(f"order {rate:.2f}")
    # measured 8.5e-2 and 4.1e-2 (order 2.06): larger than the analytic run's, since the segmented ball's membrane is
    # not a sphere of radius R₀ (its nodes' radii differ by about a voxel's share), which (R₀/R)² does not see
    assert errors[0] < 0.15 and rate > 1.4


# --- MPI --------------------------------------------------------------------------------------------------------


def _mpiexec(*argv: str, timeout: float = 1800.0) -> subprocess.CompletedProcess[str]:
    mpiexec = Path(sys.executable).parent / "mpiexec"
    return subprocess.run(
        [str(mpiexec), "-n", "2", sys.executable, *argv], capture_output=True, text=True, timeout=timeout
    )


@pytest.mark.integration
def test_the_rotating_sphere_through_a_remesh_on_two_ranks_as_on_one(tmp_path: Path) -> None:
    # decision 6 (b) and A7 item 4: the solver loop under MPI, the partition gathered to rank 0, refilled and
    # distributed, the transfers gathered and scattered; node by node against the serial run
    extra = ["--h", "0.2", "--dt", "0.05", "--t-final", "0.6", "--output-dt", "0.3"]
    argv = _argv(tmp_path, _ROTATING, _GEOMETRY, *extra)
    serial = subprocess.run(
        [sys.executable, "-m", "vcell_fenics.cli", *argv, "--out", str(tmp_path / "one")],
        capture_output=True,
        text=True,
        timeout=1800,
    )
    assert serial.returncode == 0, serial.stderr[-3000:]
    parallel = _mpiexec("-m", "vcell_fenics.cli", *argv, "--out", str(tmp_path / "two"))
    assert parallel.returncode == 0, parallel.stderr[-3000:]
    shares = re.findall(r"on 2 processes: (\d+), (\d+)", parallel.stderr)
    print("each remesh's cells on the two ranks:", shares)
    assert shares and all(int(a) > 0 and int(b) > 0 for a, b in shares), parallel.stderr[-3000:]  # split across ranks
    assert (
        serial.stderr.count("remeshed the moving partition")
        == parallel.stderr.count("remeshed the moving partition")
        >= 1
    )
    one = Bundle.open(tmp_path / "one" / "results.fenics")
    two = Bundle.open(tmp_path / "two" / "results.fenics")
    assert list(one.times) == list(two.times)
    last = len(one.times) - 1
    for domain, variable in (("cyto", "u"), ("ext", "w"), ("pm", "rho")):
        x1, x2 = one.coords(domain, last), two.coords(domain, last)
        distance, twin = cKDTree(x1).query(x2)
        assert distance.max() < 1e-9, (domain, distance.max())
        gap = np.abs(two.field(domain, variable, last) - one.field(domain, variable, last)[twin]).max()
        print(f"{variable}: two ranks against one, node by node: {gap:.2e}")
        assert gap < 1e-9, (variable, gap)  # measured ≤ 1.2e-11
        totals = two.stats(domain, variable)[:, 1]
        assert np.allclose(totals, totals[0], rtol=1e-12, atol=0.0), variable


@pytest.mark.integration
def test_the_expanding_sphere_through_a_membrane_renewal_on_two_ranks_as_on_one(tmp_path: Path) -> None:
    # increment 2b under MPI: the membrane remesh, its transfer and the pending move's carry on rank 0, the outcome
    # broadcast; node by node against the serial run
    argv = _expanding_argv(tmp_path, 0.1, 0.8)
    serial = subprocess.run(
        [sys.executable, "-m", "vcell_fenics.cli", *argv, "--out", str(tmp_path / "one")],
        capture_output=True,
        text=True,
        timeout=1800,
    )
    assert serial.returncode == 0, serial.stderr[-3000:]
    parallel = _mpiexec("-m", "vcell_fenics.cli", *argv, "--out", str(tmp_path / "two"))
    assert parallel.returncode == 0, parallel.stderr[-3000:]
    renewal = "the moving membrane 'pm' remeshed ("
    assert serial.stderr.count(renewal) == parallel.stderr.count(renewal) >= 1, parallel.stderr[-3000:]
    one = Bundle.open(tmp_path / "one" / "results.fenics")
    two = Bundle.open(tmp_path / "two" / "results.fenics")
    assert list(one.times) == list(two.times)
    last = len(one.times) - 1
    for domain, variable in (("ext", "w"), ("pm", "rho")):
        x1, x2 = one.coords(domain, last), two.coords(domain, last)
        distance, twin = cKDTree(x1).query(x2)
        assert distance.max() < 1e-9, (domain, distance.max())
        gap = np.abs(two.field(domain, variable, last) - one.field(domain, variable, last)[twin]).max()
        print(f"{variable}: two ranks against one, node by node: {gap:.2e}")
        assert gap < 1e-9, (variable, gap)
        totals = two.stats(domain, variable)[:, 1]
        assert np.allclose(totals, totals[0], rtol=1e-12, atol=0.0), variable


_CHILD_UNDER_MPI = """
import numpy as np
from mpi4py import MPI
from vcell_fenics.backend import partition_remesh_3d as p3
from vcell_fenics.backend.multi_compartment import realize_multi_compartment
from vcell_fenics.formalism.geometry_schema import GeometryDescription, SubVolume, SurfaceClass

cell = GeometryDescription(
    name="cell",
    dim=3,
    extent=(2.0, 2.0, 2.0),
    origin=(-1.0, -1.0, -1.0),
    subvolumes=(
        SubVolume(name="cyto", type="analytic", expression="geom.x[0]**2 + geom.x[1]**2 + geom.x[2]**2 < 0.25"),
        SubVolume(name="ext", type="analytic", expression="1.0"),
    ),
    surfaces=(SurfaceClass(name="pm", inside="cyto", outside="ext"),),
)
geometry = realize_multi_compartment(cell, h=0.1)
x = geometry.parent_mesh.geometry.x
weight = np.clip(1.0 - np.abs(np.linalg.norm(x, axis=1) - 0.5) / 0.4, 0.0, 1.0)
x[:, 0] += 0.6 * x[:, 0] * weight * (x[:, 2] > 0.0)  # the spike's kink
p3.precheck = lambda *args, **kwargs: (0.0, 1.0)  # forced past the pre-checks, as spike S3
try:
    p3.remesh_partition_3d(geometry, cell, h=0.1)
    print(f"rank {MPI.COMM_WORLD.rank}: filled", flush=True)
except p3.NetgenChildFailed as error:
    print(f"rank {MPI.COMM_WORLD.rank}: NetgenChildFailed: {str(error).splitlines()[0]}", flush=True)
"""


@pytest.mark.integration
def test_the_netgen_child_aborting_under_mpi_stops_both_ranks_by_name(tmp_path: Path) -> None:
    script = tmp_path / "child.py"
    script.write_text(_CHILD_UNDER_MPI)
    result = _mpiexec(str(script), timeout=900)
    print(result.stdout)
    assert result.returncode == 0, (result.stdout + result.stderr)[-3000:]
    for rank in (0, 1):
        assert f"rank {rank}: NetgenChildFailed: Netgen's refill of the moved partition ended with" in result.stdout


def test_a_native_3d_front_reading_the_normal_with_membrane_species_now_runs(tmp_path: Path) -> None:
    # Inverted by vcell-fenics ADR 029 decision 8: this model was refused (Jim, 2026-12-13, E (b); and VCell's
    # normalX()...normalZ() with it, decision 7) while the 3D discrete normal made the dilution O(1) wrong at some
    # nodes.
    # The front now moves by the 1-ring quadratic fit's normal, and the run keeps the membrane species' total.
    math_text = _ROTATING.replace('"3.0 * [-geom.x[1], geom.x[0], 0.0]"', '"0.2 * geom.normal"')
    argv = _argv(tmp_path, math_text, _GEOMETRY, "--h", "0.3", "--dt", "0.05", "--t-final", "0.1")
    assert main([*argv, "--out", str(tmp_path / "out")]) == 0
    totals = Bundle.open(tmp_path / "out" / "results.fenics").stats("pm", "rho")[:, 1]
    assert np.allclose(totals, totals[0], rtol=1e-12, atol=0.0)


def test_a_3d_front_given_as_an_expression_of_position_still_runs(tmp_path: Path) -> None:
    # the same membrane species on a front that does not read geom.normal (as VCell's are written) runs
    argv = _argv(tmp_path, _ROTATING, _GEOMETRY, "--h", "0.3", "--dt", "0.05", "--t-final", "0.1")
    assert main([*argv, "--out", str(tmp_path / "out")]) == 0
