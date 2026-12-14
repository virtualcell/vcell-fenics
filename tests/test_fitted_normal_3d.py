"""A membrane species on a 3D normal-law front, through the solver (vcell-fenics ADR 029 decision 6).

- **The primary test** (integration): an ellipsoid (semi-axes 0.6, 0.5, 0.4, Netgen-meshed) translating rigidly at
  ``c``, given as a normal law, ``v = (c·n) · geom.normal``: the exact surface is the ellipsoid centred at ``c t``, its
  normal speed ``c·n`` varies over it and its dilution is ``(c·n) H`` (H the sum of the principal curvatures), so no
  normal exact on a sphere passes by accident. A manufactured membrane species ``ρ = 1 + t²`` (uniform), its source
  ``2t + (1 + t²)(c·n)H`` with ``n`` and ``H`` the exact ellipsoid's at ``x − c t``, written as expressions of position.
  ``ρ``'s max and L2 errors must converge at about second order over two refinements, through a forced remesh.
- **The expanding sphere** (integration): ``a · geom.normal``, ``ρ = 1 + t²``, the dilution ``2a/R(t)``.
- **Conservation** (fast): with no source, the membrane's and the bulk's totals are kept to round-off, through a
  remesh.
- **MPI** (integration): the ellipsoid's runner model on two ranks as on one.
- **VCell** (fast): a 3D SimulationTask whose front calls ``normalX()``…``normalZ()`` with a membrane species runs
  (formerly refused, decision 7), and its summary names the normal (decision 8).
- **The runner** (fast): a native 3D normal law with membrane species, formerly refused, runs (decision 8)."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import ufl
from dolfinx import fem
from scipy.spatial import cKDTree

from vcell_fenics.backend.multi_compartment import integrate_multi_compartment, realize_multi_compartment
from vcell_fenics.backend.partition_remesh_3d import remesh_moving_partition
from vcell_fenics.cli import main
from vcell_fenics.formalism.geometry_schema import GeometryDescription, SubVolume, SurfaceClass
from vcell_fenics.formalism.schema import (
    MathDescription,
    MotionPrescribedVelocity,
    Subdomain,
    TemplateEquation,
    Variable,
)
from vcell_fenics.results import Bundle

_AXES = (0.6, 0.5, 0.4)
_C = (0.2, 0.1, 0.15)  # the translation velocity
_D_GAMMA = 0.1


def _geometry(inside: str) -> GeometryDescription:
    return GeometryDescription(
        name="cell",
        dim=3,
        extent=(2.0, 2.0, 2.0),
        origin=(-1.0, -1.0, -1.0),
        subvolumes=(
            SubVolume(name="cyto", type="analytic", expression=inside),
            SubVolume(name="ext", type="analytic", expression="1.0"),
        ),
        surfaces=(SurfaceClass(name="pm", inside="cyto", outside="ext"),),
    )


_ELLIPSOID = " + ".join(f"geom.x[{i}]**2 / {a**2!r}" for i, a in enumerate(_AXES)) + " < 1.0"
_SPHERE = "geom.x[0]**2 + geom.x[1]**2 + geom.x[2]**2 < 0.25"


def _translating_ellipsoid() -> tuple[str, str]:
    """The front law and the manufactured source of ``ρ = 1 + t²`` (the module docstring)."""

    y = [f"(geom.x[{i}] - {c!r} * sim.t)" for i, c in enumerate(_C)]
    g = [f"({y[i]} / {a**2!r})" for i, a in enumerate(_AXES)]
    d = [1.0 / a**2 for a in _AXES]
    gg = f"({' + '.join(f'{gi}**2' for gi in g)})"
    speed = f"(({' + '.join(f'{c!r} * {gi}' for c, gi in zip(_C, g, strict=True))}) / sqrt({gg}))"  # c·n
    curvature = (
        f"(({gg} * {sum(d)!r} - ({' + '.join(f'{gi}**2 * {di!r}' for gi, di in zip(g, d, strict=True))})) / {gg}**1.5)"
    )
    law = " + ".join(f"{c!r} * geom.normal[{i}]" for i, c in enumerate(_C))
    return f"({law}) * geom.normal", f"2 * sim.t + (1 + sim.t**2) * {speed} * {curvature}"


def _model(velocity: str, source: str, initial: str = "1.0") -> MathDescription:
    return MathDescription(
        geometry="cell",
        subdomains=[
            Subdomain(name="cyto", kind="volume"),
            Subdomain(name="ext", kind="volume"),
            Subdomain(name="pm", kind="surface", motion=MotionPrescribedVelocity(velocity=velocity)),
        ],
        variables=[Variable(name="w", subdomain="ext"), Variable(name="rho", subdomain="pm")],
        equations=[
            TemplateEquation(
                template="bulk_radv_diff",
                variable="w",
                subdomain="ext",
                temporality="time_dependent",
                terms={"diffusion": "0.1"},
                initial_condition="1.0 + 0.5 * geom.x[0]",
            ),
            TemplateEquation(
                template="surface_pde_with_dilution",
                variable="rho",
                subdomain="pm",
                temporality="time_dependent",
                terms={"diffusion": str(_D_GAMMA), "source": source},
                initial_condition=initial,
            ),
        ],
    )


def _total(f: fem.Function) -> float:
    return float(np.real(fem.assemble_scalar(fem.form(f * ufl.dx))))


def _run(
    md: MathDescription,
    description: GeometryDescription,
    h: float,
    strides: int,
    t_final: float,
    remesh_at: tuple[float, ...] = (),
) -> tuple[dict[str, fem.Function], list[tuple[float, float]]]:
    """The model to ``t_final`` in ``strides`` strides, the partition remeshed at each of ``remesh_at``: the final
    fields and the (ρ, w) totals at each segment's start and end."""

    geometry = realize_multi_compartment(description, h=h)
    ends = [t_final * k / strides for k in range(1, strides + 1)]
    t, initial = 0.0, None
    totals: list[tuple[float, float]] = []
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
        totals.append((_total(result.fields["rho"]), _total(result.fields["w"])))
        if stop < t_final:
            fields = {sub: {name: result.fields[name]} for name, sub in (("w", "ext"), ("rho", "pm"))}
            remeshed = remesh_moving_partition(geometry, description, fields, h=h, moving=["pm"])
            geometry, initial = remeshed.geometry, remeshed.fields
            totals.append((_total(initial["rho"]), _total(initial["w"])))
    return result.fields, totals


def _rho_errors(rho: fem.Function, exact: float) -> tuple[float, float]:
    mesh = rho.function_space.mesh
    area = float(np.real(fem.assemble_scalar(fem.form(fem.Constant(mesh, 1.0) * ufl.dx(domain=mesh)))))
    l2 = math.sqrt(float(np.real(fem.assemble_scalar(fem.form((rho - exact) ** 2 * ufl.dx)))) / area) / exact
    return float(np.abs(rho.x.array - exact).max()) / exact, l2


def _study(md: MathDescription, description: GeometryDescription, t_final: float, label: str) -> dict[str, float]:
    runs = {}
    for h, strides in ((0.2, 2), (0.1, 4), (0.05, 8)):
        fields, _ = _run(md, description, h, strides, t_final, remesh_at=(t_final / 2,))
        runs[h] = _rho_errors(fields["rho"], 1.0 + t_final**2)
    rates = {
        "max": math.log2(runs[0.1][0] / runs[0.05][0]),
        "L2": math.log2(runs[0.1][1] / runs[0.05][1]),
        "max (0.2→0.1)": math.log2(runs[0.2][0] / runs[0.1][0]),
        "L2 (0.2→0.1)": math.log2(runs[0.2][1] / runs[0.1][1]),
    }
    print(f"{label}: ρ max / L2 errors", {h: f"{e[0]:.2e} / {e[1]:.2e}" for h, e in runs.items()}, "rates", rates)
    return rates


@pytest.mark.integration
def test_a_translating_ellipsoid_given_as_a_normal_law_carries_its_membrane_species_at_second_order() -> None:
    velocity, source = _translating_ellipsoid()
    rates = _study(_model(velocity, source), _geometry(_ELLIPSOID), 0.4, "translating ellipsoid")
    assert rates["max"] >= 1.8 and rates["L2"] >= 1.8, rates  # measured 2.18 and 2.03


@pytest.mark.integration
def test_an_expanding_sphere_given_as_a_normal_law_carries_its_membrane_species_at_second_order() -> None:
    a = 0.2
    source = f"2 * sim.t + (1 + sim.t**2) * 2 * {a} / (0.5 + {a} * sim.t)"
    rates = _study(_model(f"{a} * geom.normal", source), _geometry(_SPHERE), 0.4, "expanding sphere")
    assert rates["max"] >= 1.8 and rates["L2"] >= 1.8, rates


def test_a_normal_law_front_keeps_its_totals_to_round_off_through_a_remesh() -> None:
    velocity, _ = _translating_ellipsoid()
    md = _model(velocity, "0.0", initial="1.0 + geom.x[0] * geom.x[1]")
    _, totals = _run(md, _geometry(_ELLIPSOID), 0.25, 2, 0.2, remesh_at=(0.1,))
    print("ρ, w totals at each segment's ends:", totals)
    rho, w = np.array([t[0] for t in totals]), np.array([t[1] for t in totals])
    assert np.allclose(rho, rho[0], rtol=1e-12, atol=0.0)
    assert np.allclose(w, w[0], rtol=1e-12, atol=0.0)


# --- the runner: native and VCell ------------------------------------------------------------------------------

_GEOMETRY_YAML = f"""
geometry_description:
  name: cell
  dim: 3
  extent: [2.0, 2.0, 2.0]
  origin: [-1.0, -1.0, -1.0]
  subvolumes:
    - {{ name: cyto, type: analytic, expression: "{_ELLIPSOID}" }}
    - {{ name: ext, type: analytic, expression: "1.0" }}
  surfaces:
    - {{ name: pm, inside: cyto, outside: ext }}
"""


def _math_yaml() -> str:
    velocity, _ = _translating_ellipsoid()
    return f"""
math_description:
  geometry: cell
  subdomains:
    - {{ name: cyto, kind: volume }}
    - {{ name: ext, kind: volume }}
    - {{ name: pm, kind: surface, motion: {{ kind: prescribed, velocity: "{velocity}" }} }}
  variables:
    - {{ name: w, subdomain: ext }}
    - {{ name: rho, subdomain: pm }}
  equations:
    - {{ template: bulk_radv_diff, variable: w, subdomain: ext, temporality: time_dependent,
        terms: {{ diffusion: "0.1" }}, initial_condition: "1.0 + 0.5 * geom.x[0]" }}
    - {{ template: surface_pde_with_dilution, variable: rho, subdomain: pm, temporality: time_dependent,
        terms: {{ diffusion: "0.1" }}, initial_condition: "1.0 + geom.x[0] * geom.x[1]" }}
"""


def _argv(tmp_path: Path, *extra: str) -> list[str]:
    (tmp_path / "math.yaml").write_text(_math_yaml())
    (tmp_path / "geom.yaml").write_text(_GEOMETRY_YAML)
    return ["--math", str(tmp_path / "math.yaml"), "--geometry", str(tmp_path / "geom.yaml"), *extra]


def test_a_native_3d_normal_law_with_membrane_species_runs_and_names_its_normal(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # formerly refused (ADR 028 increment 1, Jim 2026-12-13 E (b)); ADR 029 decision 8 removes the refusal. At
    # h = 0.3 the ellipsoid's tightest curvature radius (0.4²/0.6 ≈ 0.27) is not resolved: the diagnostic says so
    # (measured h·κ ≈ 1.5) and the run warns (decision 5), but runs
    argv = _argv(tmp_path, "--h", "0.3", "--dt", "0.05", "--t-final", "0.1")
    assert main([*argv, "--out", str(tmp_path / "out")]) == 0
    bundle = tmp_path / "out" / "results.fenics"
    run = json.loads((bundle / "provenance" / "summary.json").read_text())["run"]
    assert run["normal_3d"] == "quadratic fit over the 1-ring (vcell-fenics ADR 029)"
    assert run["normal_fit_h_kappa_max"] > 1.0 and run["normal_fit_fallback_nodes_max"] == 0
    assert "does not resolve the membrane's curvature" in run["normal_fit_note"]
    assert "warning: the moving membrane's largest h·κ" in capsys.readouterr().err
    stats = Bundle.open(bundle).stats("pm", "rho")[:, 1]
    assert np.allclose(stats, stats[0], rtol=1e-12, atol=0.0)


_FURROW_3D = Path(__file__).resolve().parent / "fixtures" / "simtask" / "furrow3d_SimID_516481304_0__0.simtask.xml"


def _vcell_normal_law(text: str) -> str:
    """The 3D furrow's SimulationTask with its front a VCell normal law, ``0.3·(normalX(), normalY(), normalZ())``,
    and a diffusing membrane species on it (VCell's ``Dilution``)."""

    edits = (
        (
            '<Function Name="sobj_Cyt1_EC0_velX" Domain="Cyt_EC_membrane">sproc_0.velocityX</Function>',
            '<Function Name="sobj_Cyt1_EC0_velX" Domain="Cyt_EC_membrane">(0.3 * normalX())</Function>',
        ),
        (
            '<Function Name="sobj_Cyt1_EC0_velY" Domain="Cyt_EC_membrane">sproc_0.velocityY</Function>',
            '<Function Name="sobj_Cyt1_EC0_velY" Domain="Cyt_EC_membrane">(0.3 * normalY())</Function>',
        ),
        (
            '<Function Name="sobj_Cyt1_EC0_velZ" Domain="Cyt_EC_membrane">sproc_0.velocityZ</Function>',
            '<Function Name="sobj_Cyt1_EC0_velZ" Domain="Cyt_EC_membrane">(0.3 * normalZ())</Function>',
        ),
        (
            '<VolumeVariable Name="Dex" Domain="Cyt" />',
            '<VolumeVariable Name="Dex" Domain="Cyt" />\n    <MembraneVariable Name="B_pm" Domain="Cyt_EC_membrane" />',
        ),
        (
            '<MembraneSubDomain Name="Cyt_EC_membrane" InsideCompartment="Cyt" OutsideCompartment="EC">',
            '<MembraneSubDomain Name="Cyt_EC_membrane" InsideCompartment="Cyt" OutsideCompartment="EC" '
            'Dilution="true">',
        ),
        (
            '      <JumpCondition Name="Dex">',
            '      <PdeEquation Name="B_pm" SolutionType="Unknown"><Rate>0.0</Rate><Diffusion>0.1</Diffusion>'
            '<Initial>1.0</Initial></PdeEquation>\n      <JumpCondition Name="Dex">',
        ),
    )
    for old, new in edits:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    return text


def test_a_vcell_3d_front_calling_normalx_with_a_membrane_species_runs(tmp_path: Path) -> None:
    # formerly refused (ADR 029 decision 7); VCell's normalX()…normalZ() import as geom.normal[i], now the fit's
    task = tmp_path / "normal.simtask.xml"
    task.write_text(_vcell_normal_law(_FURROW_3D.read_text()))
    argv = ["--simtask", str(task), "--out", str(tmp_path), "--h", "1.5", "--t-final", "0.4", "--output-dt", "0.2"]
    assert main(argv) == 0
    bundle = Bundle.open(tmp_path / "SimID_516481304_0_.fenics")
    assert bundle.manifest.status == "completed"
    run = json.loads((tmp_path / "SimID_516481304_0_.fenics" / "provenance" / "summary.json").read_text())["run"]
    assert run["normal_3d"].startswith("quadratic fit over the 1-ring")
    totals = bundle.stats("Cyt_EC_membrane", "B_pm")[:, 1]
    assert np.allclose(totals, totals[0], rtol=1e-12, atol=0.0)
    # the sphere (R = √30) expands at 0.3: its membrane species' mean falls as (R₀/R)²
    first, last = bundle.coords("Cyt_EC_membrane", 0), bundle.coords("Cyt_EC_membrane", len(bundle.times) - 1)
    r0, r1 = np.linalg.norm(first, axis=1).mean(), np.linalg.norm(last, axis=1).mean()
    assert r1 - r0 == pytest.approx(0.3 * 0.4, rel=0.05)


# --- MPI --------------------------------------------------------------------------------------------------------


@pytest.mark.integration
def test_a_normal_law_ellipsoid_on_two_ranks_as_on_one(tmp_path: Path) -> None:
    argv = _argv(tmp_path, "--h", "0.15", "--dt", "0.05", "--t-final", "0.3", "--output-dt", "0.15")
    serial = subprocess.run(
        [sys.executable, "-m", "vcell_fenics.cli", *argv, "--out", str(tmp_path / "one")],
        capture_output=True,
        text=True,
        timeout=1800,
    )
    assert serial.returncode == 0, serial.stderr[-3000:]
    mpiexec = Path(sys.executable).parent / "mpiexec"
    parallel = subprocess.run(
        [str(mpiexec), "-n", "2", sys.executable, "-m", "vcell_fenics.cli", *argv, "--out", str(tmp_path / "two")],
        capture_output=True,
        text=True,
        timeout=1800,
    )
    assert parallel.returncode == 0, parallel.stderr[-3000:]
    one = Bundle.open(tmp_path / "one" / "results.fenics")
    two = Bundle.open(tmp_path / "two" / "results.fenics")
    assert list(one.times) == list(two.times)
    last = len(one.times) - 1
    for domain, variable in (("ext", "w"), ("pm", "rho")):
        x1, x2 = one.coords(domain, last), two.coords(domain, last)
        distance, twin = cKDTree(x1).query(x2)
        assert distance.max() < 1e-10, (domain, distance.max())
        gap = np.abs(two.field(domain, variable, last) - one.field(domain, variable, last)[twin]).max()
        print(f"{variable}: two ranks against one, node by node: {gap:.2e} (positions {distance.max():.1e})")
        assert gap < 1e-10, (variable, gap)


@pytest.mark.parametrize("dim", [2, 3])
def test_a_membrane_alone_moving_by_the_normal_is_refused_by_name(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], dim: int
) -> None:
    # ADR 029 review finding 5: the membrane's only species goes to the single-domain moving path, where geom.normal
    # is unbound; a named refusal before anything is realized, not the compiler's message about mechanics solves
    geometry = (
        _GEOMETRY_YAML
        if dim == 3
        else _GEOMETRY_YAML.replace("dim: 3", "dim: 2")
        .replace("[2.0, 2.0, 2.0]", "[2.0, 2.0, 1.0]")
        .replace("[-1.0, -1.0, -1.0]", "[-1.0, -1.0, 0.0]")
        .replace(" + geom.x[2]**2 / 0.16000000000000003", "")
    )
    math_text = """
math_description:
  geometry: cell
  subdomains:
    - { name: cyto, kind: volume }
    - { name: ext, kind: volume }
    - { name: pm, kind: surface, motion: { kind: prescribed, velocity: "0.2 * geom.normal" } }
  variables:
    - { name: rho, subdomain: pm }
  equations:
    - { template: surface_pde_with_dilution, variable: rho, subdomain: pm, temporality: time_dependent,
        terms: { diffusion: "0.1" }, initial_condition: "1.0" }
"""
    (tmp_path / "math.yaml").write_text(math_text)
    (tmp_path / "geom.yaml").write_text(geometry)
    argv = ["--math", str(tmp_path / "math.yaml"), "--geometry", str(tmp_path / "geom.yaml"), "--t-final", "0.1"]
    assert main([*argv, "--out", str(tmp_path / "out")]) != 0
    err = capsys.readouterr().err
    assert "carries the model's only species and its velocity reads geom.normal" in err, err[-2000:]
    assert not (tmp_path / "out" / "results.fenics").exists()
