"""Species on a moving cell (ADR 024; stage 5b): the member's species ride the force balance's velocity while the
cell's membrane moves, one stride loop for both (decision 1), the explicit midpoint rule with a predicted midpoint
(decision 2), the species' mesh velocity the stride's own displacement (decision 3).

The fast tests use a self-contained model: E3's growing front (as in `tests/test_moving_cell.py`) carrying a species
`m` whose active stress drives the flow. The integration tests read vcell-core's own E4 documents from the sibling
checkout (`conformance/math/myosin-on-moving-cell.jsonl`), as `tests/test_e4a.py` does.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import ufl
import yaml
from dolfinx import fem

from vcell_fenics.backend import moving_cell
from vcell_fenics.backend.cell_force_balance import ForceBalanceError
from vcell_fenics.backend.moving_cell import CellSpecies, integrate_moving_cell, moving_cell_scope
from vcell_fenics.backend.moving_partition import MovingPartition
from vcell_fenics.backend.multi_compartment import (
    MultiCompartmentGeometry,
    integrate_multi_compartment,
    realize_multi_compartment,
)
from vcell_fenics.formalism import load_dict
from vcell_fenics.formalism.geometry_schema import GeometryDescription, SubVolume, SurfaceClass

_E4 = (
    Path(os.environ.get("VCELL_CORE_DIR", Path(__file__).resolve().parents[2] / "vcell-core"))
    / "conformance"
    / "math"
    / "myosin-on-moving-cell.jsonl"
)

# E3's front law (vcell-core `moving-resolved-cell.jsonl`), in area units: v0 = 2.5, a0 = π, k = 1.5
VP = f"(2.5 * {math.pi} / region_size(cell) - 1.5 * (region_size(cell) - {math.pi}**3 / region_size(cell)**2))"


def _disk(radius: float = 1.0, name: str = "pm") -> GeometryDescription:
    return GeometryDescription(
        name="disk_in_medium",
        dim=2,
        extent=(5.0, 4.0, 1.0),
        origin=(-2.0, -2.0, 0.0),
        subvolumes=(
            SubVolume(name="cell", type="analytic", expression=f"geom.x[0]**2 + geom.x[1]**2 < {radius * radius}"),
            SubVolume(name="ec", type="analytic", expression="1.0"),
        ),
        surfaces=(SurfaceClass(name=name, inside="cell", outside="ec"),),
    )


def _species(
    name: str = "m", subdomain: str = "cell", diffusion: str | None = "1", initial: str = "1 + 0.3 * geom.x[0]"
) -> dict[str, Any]:
    return {
        "template": "bulk_radv_diff",
        "variable": name,
        "subdomain": subdomain,
        "temporality": "time_dependent",
        "terms": {"diffusion": diffusion} if diffusion is not None else {},
        "initial_condition": initial,
    }


def _front() -> dict[str, Any]:
    """E3's free front (ZS), its cell carrying a species `m` whose active stress drives the flow."""
    md: dict[str, Any] = {
        "geometry": "disk_in_medium",
        "subdomains": [
            {"name": "ec", "kind": "volume"},
            {"name": "cell", "kind": "volume", "motion": {"kind": "unknown", "variable": "v"}},
            {
                "name": "pm",
                "kind": "surface",
                "motion": {"kind": "prescribed", "velocity": f"trace(v) + {VP} * geom.normal"},
            },
        ],
        "variables": [{"name": "m", "subdomain": "cell"}, {"name": "v", "subdomain": "cell", "type": "vector"}],
        "equations": [
            _species(),
            {
                "template": "cell_force_balance",
                "variable": "v",
                "subdomain": "cell",
                "temporality": "steady_state",
                "viscous_operator": "laplacian",
                "volumes": {"cell": {"viscosity": "0.5", "drag": "1", "active_stress": "2 * m"}},
            },
        ],
        "boundary_conditions": [],
    }
    return {"math_description": md}


# the material disk of tests/test_moving_cell.py: η = 0.5, ζ = 1, γ = 0.5, P = c/a with c = π/2 (stable radius 1)
def _material(with_species: bool = True) -> dict[str, Any]:
    raw = _front()
    md = raw["math_description"]
    md["subdomains"][2]["motion"] = {"kind": "unknown", "variable": "v"}
    md["equations"][1]["volumes"] = {
        "cell": {"viscosity": "0.5", "drag": "1", "pressure": f"{0.5 * math.pi} / region_size(cell)"}
    }
    md["equations"][1]["surfaces"] = {"pm": {"tension": "0.5"}}
    if not with_species:
        md["equations"] = md["equations"][1:]
        md["variables"] = md["variables"][1:]
    return raw


def _strides(t_final: float, dt: float) -> list[float]:
    n = round(t_final / dt)
    return [t_final * k / n for k in range(1, n + 1)]


def _total(f: fem.Function) -> float:
    return float(np.real(fem.assemble_scalar(fem.form(f * ufl.dx(domain=f.function_space.mesh)))))


def _run(
    raw: dict[str, Any],
    geometry: MultiCompartmentGeometry,
    t_final: float,
    dt: float,
    *,
    velocity_override: Callable[[float, fem.Function], None] | None = None,
) -> tuple[list[tuple[float, float, float]], Any]:
    """Every stride end's (t, ∫m, area), and the result."""
    rows: list[tuple[float, float, float]] = []
    ends = _strides(t_final, dt)

    def record(t: float, fields: dict[str, fem.Function]) -> None:
        rows.append((t, _total(fields["m"]), geometry.sizes["cell"]))

    result = integrate_multi_compartment(
        load_dict(raw),
        geometry,
        t_final=t_final,
        stride_ends=ends,
        output_times=[0.0, *ends],
        on_output=record,
        motion_membrane="pm",
        velocity_override=velocity_override,
    )
    return rows, result


# -- the stride (decisions 1–3) -----------------------------------------------------------------------------------


def test_a_moving_cell_keeps_its_species_total_exactly() -> None:
    """Every move carries the nodal moments, and the transport is conservative (ADR 015; ADR 024 decision 3): the
    total is kept to round-off at every stride while the cell grows and its species drives the flow."""
    geometry = realize_multi_compartment(_disk(), h=0.2)
    rows, result = _run(_front(), geometry, 0.3, 0.05)
    assert [round(t, 12) for t, _, _ in rows] == [round(0.05 * k, 12) for k in range(7)]
    total0 = rows[0][1]
    assert max(abs(total / total0 - 1.0) for _, total, _ in rows) < 1e-11
    assert abs(rows[-1][2] - rows[0][2]) > 0.01  # the cell has moved
    assert result.strides == 6 and result.solves == 2 * 6 + 1  # two per stride, and the final velocity
    assert result.steps > 0 and result.velocity is not None


def _expansion(alpha: float) -> Callable[[float, fem.Function], None]:
    """`v = α x` on the member's mesh as it is now: a uniform expansion about the origin."""

    def fill(_t: float, v: fem.Function) -> None:
        x = v.function_space.tabulate_dof_coordinates()[:, :2]
        v.x.array[:] = (alpha * x).ravel()

    return fill


def _uniform_expansion(geometry: MultiCompartmentGeometry) -> float:
    """A uniform `m` on a material disk expanding uniformly (decision 3's test): the spread of `m` at the end,
    relative to its mean."""
    raw = _material()
    md = raw["math_description"]
    md["equations"][0]["initial_condition"] = "1"
    del md["equations"][1]["surfaces"]  # no tension: the override fills v
    _, result = _run(raw, geometry, 0.2, 0.05, velocity_override=_expansion(0.5))
    m = result.fields["m"].x.array
    return float((m.max() - m.min()) / m.mean())


def test_the_species_mesh_velocity_is_the_strides_own_displacement() -> None:
    """Decision 3: with `v = α x` and a uniform `m`, the moves dilute `m` uniformly and `w = (D₁ + D₂)/Δt` equals
    the held `v` on the midpoint mesh, so the transport relative to the mesh vanishes and `m` stays uniform."""
    geometry = realize_multi_compartment(_disk(), h=0.2)
    area0 = geometry.sizes["cell"]
    spread = _uniform_expansion(geometry)
    assert geometry.sizes["cell"] > 1.1 * area0  # it has expanded
    assert spread < 1e-10, spread


def test_the_first_half_moves_velocity_would_not_do(monkeypatch: pytest.MonkeyPatch) -> None:
    """The negative control of decision 3's test: the corrector given the first half-move's velocity, `D₁/(Δt/2)`,
    in place of `(D₁ + D₂)/Δt` (today's prescribed-front route), leaves `m` visibly non-uniform."""
    original = moving_cell.stride_moving_cell

    def first_half_only(**kwargs: Any) -> Any:
        species: CellSpecies = kwargs["species"]
        calls: list[np.ndarray] = []

        def integrate(t0: float, t1: float, w: np.ndarray) -> None:
            if len(calls) % 2 == 1:  # the corrector: the predictor's (first half-move's) velocity instead
                w = calls[-1]
            calls.append(w.copy())
            species.integrate(t0, t1, w)

        kwargs["species"] = CellSpecies(species.sync, species.carry, integrate, species.save, species.fields)
        return original(**kwargs)

    monkeypatch.setattr(moving_cell, "stride_moving_cell", first_half_only)
    spread = _uniform_expansion(realize_multi_compartment(_disk(), h=0.2))
    assert spread > 1e-3, spread


def _myosin_run(monkeypatch: pytest.MonkeyPatch | None = None) -> tuple[np.ndarray, list[tuple[float, float, float]]]:
    """E3's front with `m` driving the flow (active stress 2m) on a coarse disk, three strides: the final `m` and
    the rows. With ``monkeypatch``, step 5 does not restore `mⁿ`: the corrector starts from the predictor's `m*`."""
    if monkeypatch is not None:
        original = moving_cell.stride_moving_cell

        def never_restored(**kwargs: Any) -> Any:
            species: CellSpecies = kwargs["species"]

            def save() -> Callable[[], None]:
                return lambda: None

            kwargs["species"] = CellSpecies(species.sync, species.carry, species.integrate, save, species.fields)
            return original(**kwargs)

        monkeypatch.setattr(moving_cell, "stride_moving_cell", never_restored)
    rows, result = _run(_front(), realize_multi_compartment(_disk(), h=0.3), 0.15, 0.05)
    return result.fields["m"].x.array.copy(), rows


def test_the_corrector_starts_from_the_strides_start(monkeypatch: pytest.MonkeyPatch) -> None:
    """Decision 2, step 5: the corrector integrates the whole stride from `mⁿ`, restored after the predictor. Not
    restoring it (the negative control) integrates the first half twice, which shows in `m`."""
    m, rows = _myosin_run()
    total0 = rows[0][1]
    assert max(abs(total / total0 - 1.0) for _, total, _ in rows) < 1e-11
    unrestored, _ = _myosin_run(monkeypatch)
    difference = float(np.abs(unrestored - m).max() / np.abs(m - m.mean()).max())
    assert difference > 1e-2, difference


def test_a_material_membrane_carries_its_tension_and_its_species() -> None:
    """Decision 1's carried-over 4a: a material membrane moves with `trace(v)`, its tension semi-implicit over each
    half-move. A species that does not enter the force balance leaves the motion exactly as with no species."""
    raw = _material()
    raw["math_description"]["equations"][1]["volumes"]["cell"]["active_stress"] = "0 * m"
    with_species = realize_multi_compartment(_disk(1.2), h=0.2)
    rows, _ = _run(raw, with_species, 0.2, 0.05)
    alone = realize_multi_compartment(_disk(1.2), h=0.2)
    md = load_dict(_material(with_species=False))
    integrate_moving_cell(md, alone, "pm", t_final=0.2, stride_ends=_strides(0.2, 0.05))
    assert rows[-1][2] < rows[0][2] - 0.05  # shrinking towards the stable radius 1
    assert abs(rows[-1][2] - alone.sizes["cell"]) < 1e-10 * alone.sizes["cell"]
    total0 = rows[0][1]
    assert max(abs(total / total0 - 1.0) for _, total, _ in rows) < 1e-11


# -- the scope (decision 6) -----------------------------------------------------------------------------------------


def _scope_error(raw: dict[str, Any]) -> str:
    md = load_dict(raw)
    with pytest.raises(ForceBalanceError, match="MovingCellScope") as refused:
        moving_cell_scope(md, realize_multi_compartment(_disk(), h=0.3), "pm")
    return str(refused.value)


def _with(raw: dict[str, Any], variable: dict[str, Any], equation: dict[str, Any]) -> dict[str, Any]:
    raw["math_description"]["variables"].append(variable)
    raw["math_description"]["equations"].append(equation)
    return raw


def test_a_species_in_the_medium_is_refused() -> None:
    raw = _with(_front(), {"name": "c", "subdomain": "ec"}, _species("c", "ec"))
    assert "the species 'c' in 'ec', beside the moving cell" in _scope_error(raw)


def test_a_membrane_species_on_the_moving_membrane_is_refused() -> None:
    equation = _species("r", "pm")
    equation["template"] = "surface_pde_with_dilution"
    raw = _with(_front(), {"name": "r", "subdomain": "pm"}, equation)
    assert "the membrane species 'r' on 'pm'" in _scope_error(raw)


def test_a_region_variable_is_refused() -> None:
    equation = {
        "template": "region_ode",
        "variable": "q",
        "subdomain": "cell",
        "temporality": "time_dependent",
        "terms": {"uniform_rate": "0"},
        "initial_condition": "1",
    }
    raw = _with(_front(), {"name": "q", "subdomain": "cell", "space": "region"}, equation)
    assert "the region variable 'q' on a moving cell" in _scope_error(raw)


def test_a_non_diffusing_species_on_the_member_is_refused() -> None:
    raw = _with(_front(), {"name": "a", "subdomain": "cell"}, _species("a", diffusion=None))
    assert "the non-diffusing species 'a'" in _scope_error(raw)
    raw = _front()
    raw["math_description"]["equations"][0]["terms"]["diffusion"] = "0"
    assert "the non-diffusing species 'm'" in _scope_error(raw)
    equation = _species("b")
    equation["template"] = "lumped_ode"
    del equation["terms"]
    raw = _with(_front(), {"name": "b", "subdomain": "cell"}, equation)
    assert "'b' on the member 'cell' is governed by 'lumped_ode'" in _scope_error(raw)


def test_a_species_condition_at_the_moving_membrane_is_refused() -> None:
    """ADR 021 decision 3's rule at a stationary front, kept on a moving one, for both membrane kinds."""
    for raw in (_front(), _material()):
        raw["math_description"]["boundary_conditions"] = [
            {"kind": "neumann", "variable": "m", "boundary": "pm", "expression": "0.1"}
        ]
        assert "a neumann BC on 'm' at the moving membrane 'pm'" in _scope_error(raw)


def test_the_solver_refuses_by_the_scope() -> None:
    raw = _with(_front(), {"name": "c", "subdomain": "ec"}, _species("c", "ec"))
    with pytest.raises(ForceBalanceError, match="MovingCellScope: the species 'c' in 'ec'"):
        _run(raw, realize_multi_compartment(_disk(), h=0.3), 0.1, 0.05)


# -- through the runner (decision 5) --------------------------------------------------------------------------------

_GEOMETRY = """geometry_description:
  name: disk_in_medium
  dim: 2
  extent: [5.0, 4.0, 1.0]
  origin: [-2.0, -2.0, 0.0]
  subvolumes:
    - { name: cell, type: analytic, expression: "geom.x[0]**2 + geom.x[1]**2 < 1.0" }
    - { name: ec, type: analytic, expression: "1.0" }
  surfaces:
    - { name: pm, inside: cell, outside: ec }
"""


def _cli(tmp_path: Path, raw: dict[str, Any], *flags: str) -> tuple[Any, dict[str, Any]]:
    from vcell_fenics.cli import main
    from vcell_fenics.results import Bundle

    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "math.yaml").write_text(yaml.safe_dump(raw))
    (tmp_path / "geom.yaml").write_text(_GEOMETRY)
    out = tmp_path / "out"
    argv = ["--math", str(tmp_path / "math.yaml"), "--geometry", str(tmp_path / "geom.yaml"), "--out", str(out)]
    assert main([*argv, *flags]) == 0
    summary = json.loads((out / "results.fenics" / "provenance" / "summary.json").read_text())["run"]
    return Bundle.open(out / "results.fenics"), summary


def _totals(bundle: Any) -> np.ndarray:
    column = list(bundle.manifest.stats_columns).index("total")
    totals: np.ndarray = bundle.stats("cell", "m")[:, column]
    return totals


def test_the_cli_moves_a_cell_with_its_species(tmp_path: Path) -> None:
    bundle, run = _cli(tmp_path, _front(), "--h", "0.2", "--dt", "0.05", "--t-final", "0.1", "--output-dt", "0.05")
    assert [v.name for v in bundle.manifest.variables if v.domain == "cell"] == ["m", "v_x", "v_y"]
    assert bundle.manifest.segments[0].motion == "ale"
    assert not np.allclose(bundle.coords("cell", 2), bundle.coords("cell", 0))  # the cell's mesh has moved
    centroid = bundle.centroid("cell")
    assert centroid is not None and centroid.shape == (3, 2)
    totals = _totals(bundle)
    assert np.abs(totals / totals[0] - 1.0).max() < 1e-11
    # The step guard (ADR 030) splits the two requested strides: E3's front at Δt = 0.05 reads ẑ ≈ −1.85 (λ ≈ −37),
    # past z_max = 1.8, so the first stride is rejected and redone at 1/λ̂, and one accepted stride (ẑ < −1) shrinks
    # the next. Measured 2026-12-14: 5 strides (the smallest 0.0167), 12 solves (two per attempt,
    # one per output; the redo reuses vⁿ, which reads no step without a tension).
    assert run["moving_membrane"] == "pm" and run["strides"] == 5 and run["solves"] == 12 and run["remeshes"] == 0
    assert run["strides_rejected"] == 1 and run["strides_shrunk"] == 1
    assert run["dt_requested"] == 0.05 and run["dt_effective"] == pytest.approx(0.02)
    assert run["scheme"] == moving_cell.SCHEME and run["steps"] > 0
    assert run["time_integration"] == "method_of_lines" and "rtol" in run


def test_the_persistent_integrator_is_not_used_on_a_moving_cell(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Decision 5: each move remaps the species, so every stride restarts its integrator; the option is noted and
    ignored, as on the prescribed-front route."""
    _, run = _cli(tmp_path, _front(), "--h", "0.3", "--dt", "0.05", "--t-final", "0.05", "--persistent-integrator")
    assert "on a moving cell each mesh move remaps the species" in capsys.readouterr().err
    # The step guard (ADR 030) splits the one requested stride: E3's front at Δt = 0.05 reads ẑ ≈ −1.85 (λ ≈ −37),
    # past z_max = 1.8, so it is rejected and redone as two of 0.025 (measured 2026-12-14)
    assert run["strides"] == 2 and run["strides_rejected"] == 1 and run["dt_effective"] == pytest.approx(0.025)


def test_a_stride_interrupted_by_a_remesh_finishes_on_the_new_mesh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Decision 5: a remesh needed between the corrector and the second half-move (forced here in the last stride,
    so the run stops at `t_final` with the half pending) leaves that half for the new mesh, which makes it by
    forward Euler. The totals are kept through the transfer, and the cell's area is within `0.5·Δt²` of an
    unremeshed run's at Δt = 0.025: a bound at one Δt, not a rate.

    Measured 2026-12-09 at h = 0.2, the area's difference at t = 0.1 for Δt = 0.1, 0.05, 0.025, 0.0125: 1.0e-1,
    1.3e-2, 1.7e-4, 5.7e-5. At the large steps the unremeshed run's own error dominates (E3's transient is stiff:
    its area moves by 0.11 between Δt = 0.1 and 0.05); at the smallest, the remeshed mesh's own discretization."""
    dt = 0.025
    flags = ("--h", "0.2", "--dt", str(dt), "--t-final", "0.1", "--output-dt", "0.05")
    plain, _ = _cli(tmp_path / "plain", _front(), *flags)
    degraded = MovingPartition.degraded
    calls = [0]

    def in_the_last_stride(self: MovingPartition) -> bool:
        calls[0] += 1  # each stride asks twice: before its first half-move, and before its second
        return True if calls[0] == 2 * 4 else degraded(self)

    monkeypatch.setattr(MovingPartition, "degraded", in_the_last_stride)
    bundle, run = _cli(tmp_path / "remeshed", _front(), *flags)
    assert run["remeshes"] == 1 and len(bundle.manifest.segments) == 2
    assert [round(t, 12) for t in bundle.times] == [0.0, 0.05, 0.1]
    totals = _totals(bundle)
    assert np.abs(totals / totals[0] - 1.0).max() < 1e-10
    difference = abs(_area(bundle, 2) - _area(plain, 2))
    # a bound at this one Δt, not a measured rate (the docstring's numbers show why no rate is asserted)
    assert difference < 0.5 * dt**2, f"area difference {difference:.3g} at Δt = {dt}: a bound at one Δt, not a rate"


def _area(bundle: Any, row: int) -> float:
    points = bundle.coords("cell", row)[:, :2]
    cells = np.asarray(bundle.mesh("cell", row).cells).reshape(-1, 3)
    a, b, c = points[cells[:, 0]], points[cells[:, 1]], points[cells[:, 2]]
    return float((0.5 * np.abs((b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0])).sum())


# -- vcell-core's E4 (decision 7) -------------------------------------------------------------------------------------


def _record(case: str) -> dict[str, Any]:
    records = [json.loads(line) for line in _E4.read_text().splitlines() if line.strip()]
    found: dict[str, Any] = next(r for r in records if r.get("case") == case)
    return found


def _e4_geometry(h: float) -> MultiCompartmentGeometry:
    return realize_multi_compartment(_disk(name="cell_ec_membrane"), h=h)


@pytest.mark.integration
@pytest.mark.skipif(not _E4.exists(), reason="vcell-core's E4 document needs the sibling checkout")
def test_vcell_cores_e4_zs0_meets_its_criteria(tmp_path: Path) -> None:
    """E4-ZS0 against vcell-core's criteria, read live (to `t_end` at h = 0.1 and Δt = 0.05 under decision 2's scheme):
    myosin conserved, `m` bounded, the centroid's total travel within `centroid_travel_max`, the cell AT REST over
    `rest_window` (its mean centroid speed there below `rest_speed_max`), and the largest centroid-to-edge distance
    within `roundness_tolerance` of the smallest. vcell-core D132 (#202, 2026-12-17) replaced the old travel < 0.05,
    set when the initial gradient g was 0.1, by travel ≤ 0.4 and at rest, after D130 set the paper's g = 1: the paper's
    own stationary cell travels about 0.2 and "after a finite displacement, comes to a stop" (its p. 8). History: at
    g = 0.1 (2026-12-09) travel 0.021, roundness 0.19%; at g = 1 travel 0.192, which failed the old bound."""
    from vcell_fenics.cli import main
    from vcell_fenics.results import Bundle

    record = _record("e4_zs0")
    criteria = record["criteria"]
    every = criteria["all"]
    (tmp_path / "geom.yaml").write_text(_GEOMETRY.replace("name: pm", "name: cell_ec_membrane"))
    (tmp_path / "math.json").write_text(json.dumps(record["fenics"]))
    argv = ["--math", str(tmp_path / "math.json"), "--geometry", str(tmp_path / "geom.yaml")]
    t_end = criteria["t_end"]
    out = tmp_path / "out"
    flags = ["--h", "0.1", "--dt", "0.05", "--t-final", repr(t_end), "--output-dt", "0.25", "--out", str(out)]
    assert main([*argv, *flags]) == 0
    bundle = Bundle.open(out / "results.fenics")
    assert bundle.times[-1] == pytest.approx(t_end)
    stats = bundle.stats("cell", "m")
    column = {name: k for k, name in enumerate(bundle.manifest.stats_columns)}
    total0 = stats[0, column["total"]]
    for row in range(len(bundle.times)):
        mean, total = stats[row, column["mean"]], stats[row, column["total"]]
        assert abs(total / total0 - 1.0) <= every["myosin_conserved_relative"], (row, total)
        assert stats[row, column["max"]] <= every["m_max"], row
        assert stats[row, column["min"]] / mean >= every["m_min_over_mean"], row
    centroid = bundle.centroid("cell")
    assert centroid is not None
    steps = np.linalg.norm(np.diff(centroid, axis=0), axis=1)
    travel = float(steps.sum())
    assert travel <= criteria["centroid_travel_max"], travel
    times = np.asarray(bundle.times)
    rest_speed = float("nan")
    if "rest_window" in criteria:  # D132: the cell comes to rest after a finite displacement
        start, end = criteria["rest_window"]
        inside = (times[:-1] >= start - 1e-9) & (times[1:] <= end + 1e-9)
        assert inside.any(), (start, end, times)
        rest_speed = float(steps[inside].sum() / (times[1:][inside][-1] - times[:-1][inside][0]))
        assert rest_speed < criteria["rest_speed_max"], rest_speed
    last = len(bundle.times) - 1
    edge = bundle.coords("cell_ec_membrane", last)[:, :2]
    radii = np.linalg.norm(edge - centroid[last], axis=1)
    assert radii.max() / radii.min() - 1.0 <= criteria["roundness_tolerance"], (radii.min(), radii.max())
    roundness = radii.max() / radii.min() - 1.0
    print(
        f"E4-ZS0: travel {travel:.4f}, rest speed {rest_speed:.5f}, roundness {roundness:.4f}, "
        f"peak {stats[:, column['max']].max():.4f}"
    )


@pytest.mark.integration
@pytest.mark.skipif(not _E4.exists(), reason="vcell-core's E4 document needs the sibling checkout")
def test_vcell_cores_e4_zv_transient_is_second_order_in_dt() -> None:
    """Decision 2's order on E4-ZV's transient (to t = 0.5 at h = 0.15, Δt from 0.05 halving to 0.00625): the area's
    rate is asserted ≥ 1.8; the centroid's and `max m`'s are measured and printed. Measured 2026-12-09: area 3.15,
    2.19; centroid 1.66, 1.72; `max m` 0.51, 1.52 (its slow convergence is open, ADR 024 "Not decided here")."""
    md = _record("e4_zv")["fenics"]
    values = []
    for dt in (0.05, 0.025, 0.0125, 0.00625):
        geometry = _e4_geometry(0.15)
        result = integrate_multi_compartment(
            load_dict(md), geometry, t_final=0.5, stride_ends=_strides(0.5, dt), motion_membrane="cell_ec_membrane"
        )
        mesh = geometry.compartments["cell"].mesh
        x = ufl.SpatialCoordinate(mesh)
        area = geometry.sizes["cell"]
        cx = float(np.real(fem.assemble_scalar(fem.form(x[0] * ufl.dx(domain=mesh))))) / area
        values.append((area, cx, float(result.fields["m"].x.array.max())))
    rates = []
    for k in range(3):
        d = [abs(values[i + 1][k] - values[i][k]) for i in range(3)]
        rates.append([math.log2(d[i] / d[i + 1]) for i in range(2)])
    print(f"E4-ZV rates: area {rates[0]}, centroid {rates[1]}, max m {rates[2]}")
    assert min(rates[0]) >= 1.8, rates
