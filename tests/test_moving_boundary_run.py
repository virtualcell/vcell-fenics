"""VCell moving-boundary simulations through the solver path (tracker "Moving boundaries", M3).

The real moving-boundary SimulationTask ``SimID_274641196``: a disk ``cell`` (radius 3, centre (5, 5))
inside an empty ``ec``, three diffusing species in the cell, and a front velocity
``(sin t, cos t)`` read from the membrane's ``<Velocity>``. The mesh translates rigidly with the front;
the species have no velocity of their own, so — VCell's semantics — they stay in the lab frame and the
front sweeps them: in the cell's frame they drift backwards and pile against the trailing membrane,
while the zero-total-flux front keeps every species' mass exactly.
Variants of the same document (small text edits) exercise a constant front component, remeshing
under a strongly deforming front, and a species-dependent front.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from vcell_fenics.cli import main
from vcell_fenics.results import Bundle

_FIXTURES = Path(__file__).resolve().parent / "fixtures" / "simtask"
_MB = _FIXTURES / "SimID_274641196_0__0.simtask.xml"
# a real VCell moving-boundary BioModel (from the FRAP tutorial): a cleavage furrow pinches a 2D cell at
# y = 0 (front velocity −exp(−y²/0.25)·tanh(x/5) in x); its species' velocity is routed through functions
# to a dotted constant (vobj_Cyt1_velX → vproc_1.velocityX = 0), as VCell writes every moving-boundary model
_FURROW = _FIXTURES / "furrow_SimID_1486629996_0__0.simtask.xml"
# the same furrow in 3D (hand-built from the 2D task): a sphere x² + y² + z² < 30 pinched by an axisymmetric
# contractile ring about the y axis, v = −exp(−y²/0.25)·tanh(ρ/5)·(x, 0, z)/ρ with ρ = √(x² + z²) — its xy
# cross-section is the 2D furrow's front
_FURROW_3D = _FIXTURES / "furrow3d_SimID_516481304_0__0.simtask.xml"
_BUNDLE = "SimID_274641196_0_.fenics"
_SPECIES = ("C_cyt", "Ran_cyt", "RanC_cyt")
_VX = '<Function Name="sproc_0.velocityX" Domain="cell_ec_membrane">sin(t)</Function>'
_VY = '<Function Name="sproc_0.velocityY" Domain="cell_ec_membrane">cos(t)</Function>'


def _run(tmp_path: Path, *args: str, vx: str | None = None, vy: str | None = None) -> Bundle:
    text = _MB.read_text()
    if vx is not None:
        text = text.replace(_VX, _VX.replace(">sin(t)<", f">{vx}<"))
    if vy is not None:
        text = text.replace(_VY, _VY.replace(">cos(t)<", f">{vy}<"))
    task = tmp_path / _MB.name
    task.write_text(text)
    assert main(["--simtask", str(task), "--out", str(tmp_path), *args]) == 0
    return Bundle.open(tmp_path / _BUNDLE)


def _shift(bundle: Bundle) -> np.ndarray:
    first, last = bundle.coords("cell", 0), bundle.coords("cell", len(bundle.times) - 1)
    return np.asarray(last[:, :2].mean(axis=0) - first[:, :2].mean(axis=0))


def _midpoint_shift(dt: float) -> np.ndarray:
    """The front (sin t, cos t)'s displacement over ten steps of ``dt`` by the explicit midpoint rule: a rigid
    translation does not read the geometry, so each step moves by dt·F(t^{n+½}) (ADR 027 decision 1)."""
    return dt * np.array(
        [sum(math.sin(dt * (k - 0.5)) for k in range(1, 11)), sum(math.cos(dt * (k - 0.5)) for k in range(1, 11))]
    )


def _right_endpoint_shift(dt: float) -> np.ndarray:
    """The same by the right-endpoint rule, the first-order timing before ADR 027."""
    return dt * np.array([sum(math.sin(dt * k) for k in range(1, 11)), sum(math.cos(dt * k) for k in range(1, 11))])


def _assert_mass_conserved(bundle: Bundle) -> None:
    for species in _SPECIES:
        totals = bundle.stats("cell", species)[:, 1]
        assert np.allclose(totals, totals[0], rtol=1e-12), (species, totals)


def test_the_cell_translates_with_its_front_and_keeps_its_mass(
    tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    bundle = _run(tmp_path, "--vc-print-status")
    manifest = bundle.manifest
    assert manifest.status == "completed"
    assert manifest.profile == "segmented"
    (segment,) = manifest.segments
    assert (segment.motion, segment.count) == ("ale", 11)
    assert manifest.solver.options["time_integration"] == "backward_euler"

    # a rigid translation: every point moves by the same vector … (the boundary exactly; the interior to the harmonic
    # extension's CG tolerance, ksp_rtol 1e-10: 2.9e-10 measured, ADR 027's implementation amendment)
    first, last = bundle.coords("cell", 0), bundle.coords("cell", 10)
    shift = _shift(bundle)
    assert np.abs((last[:, :2] - first[:, :2]) - shift).max() < 1e-8
    # … which is the explicit midpoint rule's quadrature of the front velocity, read at each step's midpoint time
    # (ADR 027 decision 1: the right endpoint, k in place of k − ½, was the first-order scheme before it; a
    # time-frozen velocity would give (0, 1)); it converges to (1 − cos 1, sin 1) as dt → 0
    assert np.allclose(shift, _midpoint_shift(0.1), atol=1e-8)
    assert not np.allclose(shift, _right_endpoint_shift(0.1), atol=1e-6)
    _assert_mass_conserved(bundle)
    # the bundle carries the cell's centroid at every row (ADR 021 decision 6): a rigid translation moves it
    # by the same vector
    centroid = bundle.centroid("cell")
    assert centroid is not None and centroid.shape == (11, 2)
    assert np.allclose(centroid[-1] - centroid[0], shift, atol=1e-8)

    # stdout carries status markers only (VCell's scanner), one data marker per row; the CLI writes them
    # to a duplicate of file descriptor 1, so capture at that level
    out = capfd.readouterr().out.splitlines()
    assert out
    assert all(line.startswith("[[[") and line.endswith("]]]") for line in out)
    assert sum(line.startswith("[[[data:") for line in out) == 11

    # swept, not carried: Ran_cyt (initially = y) piles against the trailing membrane — the front moves
    # up and to the right, so by t = 1 the field decreases along the motion (a carried field would still
    # rise with y, flattened only by diffusion)
    coords, ran = bundle.coords("cell", 10), bundle.field("cell", "Ran_cyt", 10)
    motion = np.array([math.sin(1.0), math.cos(1.0)])
    gradient = np.linalg.lstsq(
        np.column_stack([coords[:, :2] - coords[:, :2].mean(axis=0), np.ones(len(ran))]), ran, rcond=None
    )[0][:2]
    assert gradient @ motion < 0.0, gradient

    summary = json.loads((tmp_path / _BUNDLE / "provenance" / "summary.json").read_text())
    assert summary["run"]["backend"] == "ale"
    assert summary["source"]["moving_boundary"]["velocity_dependence"] == "prescribed"


@pytest.mark.integration
def test_the_translation_converges_to_the_exact_displacement(tmp_path: Path) -> None:
    shift = _shift(_run(tmp_path, "--dt", "0.005"))
    assert np.allclose(shift, [1.0 - math.cos(1.0), math.sin(1.0)], atol=5e-3)


def test_a_constant_front_component(tmp_path: Path) -> None:
    # regression: a constant component (velocityY = 0) reached through two functions used to name a
    # parameter the imported model never defined
    bundle = _run(tmp_path, vx="0.5", vy="0.0")
    assert np.allclose(_shift(bundle), [0.5, 0.0], atol=1e-8)  # the interior to the extension's CG tolerance
    _assert_mass_conserved(bundle)


def test_a_deforming_front_remeshes_and_keeps_its_mass(tmp_path: Path) -> None:
    # v = (4 (y − 5), 0), a shear: bounded and well posed, it skews the cell until the moving mesh degrades and is
    # replaced (a new bundle segment per remesh; one, at t = 0.8), the species carried over conservatively. It was
    # (0.5 (x − 5)², 0), whose right edge u = x − 5 obeys u' = 0.5 u² and blows up at t = 2/3: the mesh degraded only
    # past the blow-up, which the first-order front lagged behind and the midpoint rule (ADR 027) follows into a
    # tangle at t = 0.8; no coefficient below the blow-up within t = 1 (0.3–0.33), nor a t_final short of it (0.4 to
    # 0.8, 0.45 to 0.7), remeshed at all
    bundle = _run(tmp_path, vx="(4.0 * (y - 5.0))", vy="0.0")
    segments = bundle.manifest.segments
    assert len(segments) >= 2
    assert [s.prefix for s in segments[1:]] == [f"seg{k:04d}/" for k in range(1, len(segments))]
    assert sum(s.count for s in segments) == len(bundle.times) == 11
    _assert_mass_conserved(bundle)
    for row in range(len(bundle.times)):
        assert bundle.coords("cell", row).shape[0] == bundle.field("cell", "C_cyt", row).shape[0]


def test_a_species_dependent_front(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # the front's speed follows a species (evaluated one step behind): the run completes and conserves
    bundle = _run(tmp_path, vx="(0.01 * C_cyt)", vy="0.0")
    assert "previous step" in capsys.readouterr().err
    assert _shift(bundle)[0] > 0.0  # C_cyt = x > 0 everywhere in the cell, so the front moves right
    _assert_mass_conserved(bundle)


def test_the_cleavage_furrow_pinches_the_cell_and_keeps_its_mass(tmp_path: Path) -> None:
    # coarse and short, but past the first remesh (t = 2 at h = 0.3), so the conservative remap runs: the
    # full model (h ≈ 0.1, 30 s) takes ~10 minutes and remeshes 8 times
    assert main(["--simtask", str(_FURROW), "--out", str(tmp_path), "--h", "0.3", "--t-final", "3.0"]) == 0
    bundle = Bundle.open(tmp_path / "SimID_1486629996_0_.fenics")
    assert bundle.manifest.status == "completed"
    segments = bundle.manifest.segments
    assert len(segments) >= 2 and all(s.motion == "ale" for s in segments)
    stats = bundle.stats("Cyt", "Dex")
    totals, area = stats[:, 1], stats[:, 1] / stats[:, 0]
    assert np.allclose(totals, totals[0], rtol=1e-12)
    assert area[-1] < area[0]  # the furrow ingresses


def test_the_3d_furrow_pinches_the_sphere_and_keeps_its_mass(tmp_path: Path) -> None:
    # coarse and short (no remesh yet): the ring moves the equator inward and the swept species is conserved
    assert main(["--simtask", str(_FURROW_3D), "--out", str(tmp_path), "--h", "1.0", "--t-final", "1.0"]) == 0
    bundle = Bundle.open(tmp_path / "SimID_516481304_0_.fenics")
    assert bundle.manifest.status == "completed"
    (segment,) = bundle.manifest.segments
    assert segment.motion == "ale"
    first, last = bundle.coords("Cyt", 0), bundle.coords("Cyt", len(bundle.times) - 1)
    assert first.shape[1] == 3 and first.shape == last.shape
    stats = bundle.stats("Cyt", "Dex")
    totals, volume = stats[:, 1], stats[:, 1] / stats[:, 0]
    assert np.allclose(totals, totals[0], rtol=1e-12)
    assert volume[-1] < volume[0]
    # the equator (|y| small) moves toward the axis; the poles (|y| large) do not
    waist = np.abs(first[:, 1]) < 0.3
    radius = np.hypot(first[:, 0], first[:, 2]), np.hypot(last[:, 0], last[:, 2])
    assert radius[1][waist].max() < radius[0][waist].max() - 0.3
    poles = np.abs(first[:, 1]) > 4.5
    assert np.allclose(last[poles], first[poles], atol=1e-6)


def test_the_3d_furrow_remeshes_and_keeps_its_mass(tmp_path: Path) -> None:
    # past the first 3D remesh (t ≈ 1 at h = 1): new tetrahedral segments, the mass carried over exactly
    argv = [
        "--simtask",
        str(_FURROW_3D),
        "--out",
        str(tmp_path),
        "--h",
        "1.0",
        "--t-final",
        "3.0",
        "--output-dt",
        "0.5",
    ]
    assert main(argv) == 0
    bundle = Bundle.open(tmp_path / "SimID_516481304_0_.fenics")
    segments = bundle.manifest.segments
    assert len(segments) >= 2 and all(s.motion == "ale" for s in segments)
    stats = bundle.stats("Cyt", "Dex")
    totals, volume = stats[:, 1], stats[:, 1] / stats[:, 0]
    assert np.allclose(totals, totals[0], rtol=1e-12)
    assert np.all(np.diff(volume) < 0.0)  # the ring keeps squeezing; remeshing does not jump the volume
    for row in range(len(bundle.times)):
        assert bundle.coords("Cyt", row).shape[0] == bundle.field("Cyt", "Dex", row).shape[0]


def _furrow_waist_errors(tmp_path: Path, h: float) -> list[tuple[float, float]]:
    # at z = 0 the ring's velocity is the 2D furrow's, so the waist obeys dx/dt = −tanh(x/5) exactly:
    # sinh(x(t)/5) = sinh(√30/5)·e^{−t/5}
    argv = ["--simtask", str(_FURROW_3D), "--out", str(tmp_path), "--h", str(h), "--t-final", "3.0", "--output-dt", "1"]
    assert main(argv) == 0
    bundle = Bundle.open(tmp_path / "SimID_516481304_0_.fenics")
    errors = []
    for row, t in enumerate(bundle.times):
        exact = 5.0 * math.asinh(math.sinh(math.sqrt(30.0) / 5.0) * math.exp(-t / 5.0))
        errors.append((t, abs(_waist_3d(bundle, row) - exact)))
    return errors


def test_the_3d_furrow_mid_plane_follows_the_exact_waist(tmp_path: Path) -> None:
    # At h = 1 the 3D surface resolves the 0.5 µm groove only coarsely, so the waist lags (it converges with h —
    # cross_validation/furrow3d_midplane.py), and how far depends on when the remeshes fall: the starting membrane
    # projected onto the shape (#249) starts closer (0.03 off, 0.05 unprojected) but ends 0.52 off at t = 3 (0.57 under
    # ADR 027's midpoint rule), against 0.27 unprojected. Pin the current accuracy; the finer run below holds the
    # tighter bound.
    for t, error in _furrow_waist_errors(tmp_path, 1.0):
        assert error < 0.6, (t, error)


@pytest.mark.integration
def test_the_3d_furrow_mid_plane_follows_the_exact_waist_at_the_models_mesh_size(tmp_path: Path) -> None:
    # the model's own h = 0.645: 0.012 / 0.041 / 0.169 / 0.304 off at t = 0 … 3 under the explicit midpoint rule (ADR
    # 027), against 0.012 / 0.038 / 0.167 / 0.246 before (unprojected 0.034 / 0.037 / 0.173 / 0.173), a few minutes.
    # Remesh-driven, not the motion's time error: each node follows ρ' = −e^{−y²/0.25} tanh(ρ/5) on its own (error
    # 2e-5 at Δt = 0.1 by the rule, 0.009 by the forward Euler before), and at Δt = 0.05 the waist is 0.052 / 0.055 /
    # 0.187 off — not a smooth function of Δt, but of when the four remeshes fall (t = 0.8, 1.5, 2.6, 2.7 at Δt = 0.1;
    # the one at 2.7 because the fresh mesh's own smallest dihedral angle, 0.81°, is under `ale`'s 1° sliver floor).
    # The bound was 0.3 (ADR 027 decision 5 asked for it re-checked)
    for t, error in _furrow_waist_errors(tmp_path, 0.645):
        assert error < 0.35, (t, error)


def _waist_3d(bundle: Bundle, row: int) -> float:
    """The 3D domain's half-width on the line y = z = 0: its boundary triangles' edges crossing z = 0 give the
    z = 0 section's segments; the smallest |x| where one crosses y = 0."""

    x, cells = bundle.coords("Cyt", row), bundle.mesh("Cyt", row).cells
    faces = np.sort(
        np.concatenate([cells[:, [0, 1, 2]], cells[:, [0, 1, 3]], cells[:, [0, 2, 3]], cells[:, [1, 2, 3]]]), axis=1
    )
    unique, counts = np.unique(faces, axis=0, return_counts=True)
    crossings = []
    for tri in unique[counts == 1]:
        p = x[tri]
        side = p[:, 2] > 0.0
        if side.all() or not side.any():
            continue
        cut = [
            p[i, :2] + p[i, 2] / (p[i, 2] - p[j, 2]) * (p[j, :2] - p[i, :2])
            for i, j in ((0, 1), (1, 2), (2, 0))
            if side[i] != side[j]
        ]
        (a, b) = cut
        if a[1] * b[1] <= 0.0 and a[1] != b[1]:
            crossings.append(float(abs(a[0] + a[1] / (a[1] - b[1]) * (b[0] - a[0]))))
    return min(crossings)


def _nonlinear(tmp_path: Path) -> Path:
    """The moving fixture with a binding nonlinear in the species, RanC' = k Ran C, Ran' = −k Ran C (so
    Ran + RanC is conserved), which backward Euler cannot assemble."""

    text = _MB.read_text()
    for species, rate in (("RanC_cyt", "(0.5 * Ran_cyt * C_cyt)"), ("Ran_cyt", "( - 0.5 * Ran_cyt * C_cyt)")):
        old = f'<PdeEquation Name="{species}" SolutionType="Unknown">\n        <Rate>0.0</Rate>'
        assert text.count(old) == 1, species
        text = text.replace(old, old.replace("<Rate>0.0</Rate>", f"<Rate>{rate}</Rate>"))
    task = tmp_path / _MB.name
    task.write_text(text)
    return task


def test_nonlinear_kinetics_on_a_moving_mesh_switch_to_the_method_of_lines(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # asked for nothing (backward Euler by default), the run sees the nonlinear binding and strides by the method
    # of lines (ADR 021 decision 2)
    assert main(["--simtask", str(_nonlinear(tmp_path)), "--out", str(tmp_path)]) == 0
    assert "runs by the method of lines" in capsys.readouterr().err
    assert Bundle.open(tmp_path / _BUNDLE).manifest.solver.options["time_integration"] == "method_of_lines"


def test_nonlinear_kinetics_run_on_a_moving_mesh_with_the_method_of_lines(tmp_path: Path) -> None:
    # the mesh moves in strides and the species are integrated over each with adaptive BDF; the strides end on
    # the output times, the front translates as under backward Euler, and Ran + RanC keeps its total
    task = _nonlinear(tmp_path)
    assert main(["--simtask", str(task), "--out", str(tmp_path), "--time-integration", "method_of_lines"]) == 0
    bundle = Bundle.open(tmp_path / _BUNDLE)
    assert bundle.manifest.solver.options["time_integration"] == "method_of_lines"
    assert len(bundle.times) == 11
    assert np.allclose(_shift(bundle), _midpoint_shift(0.1), atol=1e-8)  # the midpoint rule, as backward Euler's
    bound = bundle.stats("cell", "RanC_cyt")[:, 1]
    total = bundle.stats("cell", "Ran_cyt")[:, 1] + bound
    assert bound[-1] > bound[0] + 0.1 * abs(total[0])  # the binding proceeded
    assert np.allclose(total, total[0], rtol=1e-6)


def _membrane_species(tmp_path: Path, *, dilution: bool = True, ode: bool = False) -> Path:
    """The moving fixture with a membrane species B_pm binding C_cyt (B' = 0.5 C on the membrane, C's matching
    consumption its jump flux, so ∫C + ∫B is conserved) — with VCell's `Dilution` flag, or as math from a VCell
    that predates it (ADR 014)."""

    text = _MB.read_text()
    equation = (
        '<OdeEquation Name="B_pm" SolutionType="Unknown"><Rate>(0.5 * C_cyt)</Rate><Initial>0.0</Initial></OdeEquation>'
        if ode
        else '<PdeEquation Name="B_pm" SolutionType="Unknown"><Rate>(0.5 * C_cyt)</Rate><Diffusion>0.1</Diffusion>'
        "<Initial>0.0</Initial></PdeEquation>"
    )
    edits = (
        (
            '<VolumeVariable Name="RanC_cyt" Domain="cell" />',
            '<VolumeVariable Name="RanC_cyt" Domain="cell" />\n'
            '    <MembraneVariable Name="B_pm" Domain="cell_ec_membrane" />',
        ),
        (
            '<MembraneSubDomain Name="cell_ec_membrane" InsideCompartment="cell" OutsideCompartment="ec">',
            '<MembraneSubDomain Name="cell_ec_membrane" InsideCompartment="cell" OutsideCompartment="ec"'
            + (' Dilution="true"' if dilution else "")
            + ">",
        ),
        ('      <JumpCondition Name="RanC_cyt">', f'      {equation}\n      <JumpCondition Name="RanC_cyt">'),
        (
            '<JumpCondition Name="C_cyt">\n        <InFlux>0.0</InFlux>',
            '<JumpCondition Name="C_cyt">\n        <InFlux>( - (0.5 * C_cyt))</InFlux>',
        ),
    )
    for old, new in edits:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    task = tmp_path / _MB.name
    task.write_text(text)
    return task


def test_species_on_a_moving_membrane_run_with_both_meshes_moving(tmp_path: Path) -> None:
    # ADR 014: the membrane species rides the front, C_cyt stays at rest inside, the two exchange through the
    # binding; the multi-compartment solver moves the partition, and the bound total is conserved
    task = _membrane_species(tmp_path)
    assert main(["--simtask", str(task), "--out", str(tmp_path), "--t-final", "0.5", "--output-dt", "0.25"]) == 0
    bundle = Bundle.open(tmp_path / _BUNDLE)
    assert set(bundle.manifest.domains) >= {"cell", "cell_ec_membrane"}
    first, last = bundle.coords("cell_ec_membrane", 0), bundle.coords("cell_ec_membrane", len(bundle.times) - 1)
    assert np.abs(last - first).max() > 0.1  # the membrane moved
    free = bundle.stats("cell", "C_cyt")[:, 1]
    bound = bundle.stats("cell_ec_membrane", "B_pm")[:, 1]
    assert bound[-1] > 0.01 * free[0]  # the binding proceeded
    assert np.allclose(free + bound, free[0] + bound[0], rtol=1e-4)


def test_species_on_a_moving_membrane_need_the_dilution_flag(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["--simtask", str(_membrane_species(tmp_path, dilution=False)), "--out", str(tmp_path)]) == 2
    assert "regenerate it with a current VCell" in capsys.readouterr().err


def test_non_diffusing_species_on_a_moving_membrane_are_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["--simtask", str(_membrane_species(tmp_path, ode=True)), "--out", str(tmp_path)]) == 2
    assert "non-diffusing species on the moving membrane" in capsys.readouterr().err
