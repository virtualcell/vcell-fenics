"""ADR 026 on whole runs: E4-ZV's rear without its odd–even mode, and a toothed front against its exact entropy
solution.

The decision 5 tests that need the solver. E4-ZV is vcell-core's own document (its sibling checkout, as
`tests/test_e4a.py`, or the directory named by `VCELL_CORE_DIR`). Main's numbers to compare with are the rear-edge
spike's runs of the same configuration before ADR 026 (branch `spike/rear-edge`, `spike/rear_edge/results/
zv_h10_dt010.json`, `zv_h075_dt010.json`, `zv_h05_dt010.json`: the area and the polygon's centroid at t = 1.6).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest
from dolfinx import fem

from vcell_fenics.backend.multi_compartment import integrate_multi_compartment, realize_multi_compartment
from vcell_fenics.core.surface_remap_mesh import ordered_membrane_loop
from vcell_fenics.formalism import load_dict
from vcell_fenics.formalism.geometry_schema import GeometryDescription, SubVolume, SurfaceClass

_CORE = Path(os.environ.get("VCELL_CORE_DIR", Path(__file__).resolve().parents[2] / "vcell-core"))
_E4 = _CORE / "conformance" / "math" / "myosin-on-moving-cell.jsonl"
_MEMBRANE = "cell_ec_membrane"

# main before ADR 026 at t = 1.6 (the spike's runs, the module docstring): the area and the polygon's centroid x
_MAIN_AT_1_6 = {0.1: (3.93008, 1.02199), 0.075: (3.92931, 1.02246), 0.05: (3.92890, 1.02239)}


def polygon_centroid_x(p: np.ndarray) -> float:
    c = p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]
    return float(((p[:, 0] + np.roll(p[:, 0], -1)) * c).sum() / (3.0 * c.sum()))


def sawtooth_amplitude(p: np.ndarray) -> float:
    """The rear's odd–even amplitude (the spike's `sawtooth.py`): each rear node's normal offset from the chord of
    its neighbours, alternately signed and averaged (a smooth curve's offsets cancel), over the nodes behind the
    centroid with |y| < 0.6."""

    prev, nxt = np.roll(p, 1, axis=0), np.roll(p, -1, axis=0)
    chord = nxt - prev
    n = np.column_stack([chord[:, 1], -chord[:, 0]])
    n /= np.linalg.norm(n, axis=1)[:, None]
    if (p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]).sum() < 0:
        n = -n
    a = ((p - 0.5 * (prev + nxt)) * n).sum(axis=1)
    cx = p[:, 0].mean()
    idx = np.flatnonzero((p[:, 0] < cx) & (np.abs(p[:, 1]) < 0.6))
    idx = idx[np.argsort(np.arctan2(p[idx, 1], p[idx, 0] - cx) % (2.0 * np.pi))]
    return float(abs(((-1.0) ** np.arange(len(idx)) * a[idx]).sum()) / (2 * len(idx))) if len(idx) else 0.0


def sign_flips(p: np.ndarray) -> int:
    """The most sign changes of the turning angle in any 13-node window around the sharpest node (the spike's)."""

    e1, e2 = p - np.roll(p, 1, axis=0), np.roll(p, -1, axis=0) - p
    turn = np.arctan2(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0], (e1 * e2).sum(axis=1))
    k = int(np.argmax(np.abs(turn)))
    window = turn[[(k + j) % len(turn) for j in range(-6, 7)]]
    signs = np.sign(np.where(np.abs(window) < 1.0e-6, 0.0, window))
    return int(np.sum(signs[1:] * signs[:-1] < 0))


def _disk() -> GeometryDescription:
    return GeometryDescription(
        name="disk_in_medium",
        dim=2,
        extent=(5.0, 4.0, 1.0),
        origin=(-2.0, -2.0, 0.0),
        subvolumes=(
            SubVolume(name="cell", type="analytic", expression="geom.x[0]**2 + geom.x[1]**2 < 1.0"),
            SubVolume(name="ec", type="analytic", expression="1.0"),
        ),
        surfaces=(SurfaceClass(name=_MEMBRANE, inside="cell", outside="ec"),),
    )


def run_zv(h: float, dt: float, t_final: float) -> tuple[str, list[dict[str, float]]]:
    """E4-ZV on the unit disk, no remesh: its outcome and, at each output, the area, centroid, amplitude, flips."""

    record = next(
        r for r in (json.loads(line) for line in _E4.read_text().splitlines() if line.strip()) if r["case"] == "e4_zv"
    )
    geometry = realize_multi_compartment(_disk(), h=h)
    space = fem.functionspace(geometry.membranes[_MEMBRANE].mesh, ("Lagrange", 1))
    n = round(t_final / dt)
    ends = [t_final * k / n for k in range(1, n + 1)]
    rows: list[dict[str, float]] = []

    def on_output(t: float, fields: dict[str, fem.Function]) -> None:
        p, _ = ordered_membrane_loop(space)
        rows.append(
            {
                "t": t,
                "area": geometry.sizes["cell"],
                "cx": polygon_centroid_x(p),
                "amplitude": sawtooth_amplitude(p),
                "flips": float(sign_flips(p)),
            }
        )

    outcome = "completed"
    try:
        integrate_multi_compartment(
            load_dict(record["fenics"]),
            geometry,
            t_final=t_final,
            stride_ends=ends,
            output_times=[e for e in [0.0, *ends] if abs(e * 10 - round(e * 10)) < 1e-9],
            on_output=on_output,
            motion_membrane=_MEMBRANE,
        )
    except Exception as error:  # the stop is part of the measurement
        outcome = type(error).__name__
    return outcome, rows


@pytest.mark.integration
@pytest.mark.skipif(not _E4.exists(), reason="vcell-core's E4 document needs the sibling checkout or VCELL_CORE_DIR")
@pytest.mark.parametrize("h", [0.1, 0.075, 0.05])
def test_e4_zv_rear_has_no_odd_even_mode(h: float) -> None:
    """ADR 026 decision 5: E4-ZV without a tension, h = 0.1, 0.075, 0.05, Δt = 0.01 to t = 2.5, no remesh: the rear's
    sawtooth amplitude stays below 0.001 and no 13-node window has four sign flips; at t = 1.6, before main's onset,
    the area is within 1.5e-3 and the centroid within 1e-3 of main's (main's own spread across these h is 1.2e-3 and
    5e-4)."""

    outcome, rows = run_zv(h, 0.01, 2.5)
    assert outcome == "completed", outcome
    print(f"h = {h}: " + ", ".join(f"t {r['t']:.1f} A {r['amplitude']:.5f} flips {r['flips']:.0f}" for r in rows))
    assert max(r["amplitude"] for r in rows) < 1.0e-3
    assert max(r["flips"] for r in rows) < 4
    at = min(rows, key=lambda r: abs(r["t"] - 1.6))
    area, cx = _MAIN_AT_1_6[h]
    print(f"h = {h}, t = 1.6: area {at['area']:.5f} (main {area}), centroid {at['cx']:.5f} (main {cx})")
    assert abs(at["area"] - area) < 1.5e-3
    assert abs(at["cx"] - cx) < 1.0e-3


_STAR_AREA = {0.1: 2.3924, 0.3: 3.1279, 0.5: 3.9048, 1.0: 6.0428, 1.2: 6.9907}
"""The exact entropy solution's area for the toothed cell r < 0.8 + 0.15 cos 7θ growing at normal speed 0.5: the
area of {x : dist(x, Ω₀) ≤ 0.5 t} (the spike's `checks.py`, a 2001² grid; the second review reproduced it)."""


def run_star(h: float, dt: float, t_final: float) -> tuple[str, dict[float, float]]:
    geometry_d = GeometryDescription(
        name="star",
        dim=2,
        extent=(4.0, 4.0, 1.0),
        origin=(-2.0, -2.0, 0.0),
        subvolumes=(
            SubVolume(
                name="cell",
                type="analytic",
                expression="(geom.x[0]**2 + geom.x[1]**2)**0.5 < 0.8 + 0.15 * cos(7 * atan2(geom.x[1], geom.x[0]))",
            ),
            SubVolume(name="ec", type="analytic", expression="1.0"),
        ),
        surfaces=(SurfaceClass(name="pm", inside="cell", outside="ec"),),
    )
    equation = {"template": "bulk_radv_diff", "temporality": "time_dependent", "terms": {"diffusion": "1"}}
    raw = {
        "math_description": {
            "geometry": "star",
            "subdomains": [
                {"name": "ec", "kind": "volume"},
                {"name": "cell", "kind": "volume"},
                {"name": "pm", "kind": "surface", "motion": {"kind": "prescribed", "velocity": "0.5 * geom.normal"}},
            ],
            "variables": [{"name": "a", "subdomain": "cell"}, {"name": "b", "subdomain": "ec"}],
            "equations": [
                equation | {"variable": "a", "subdomain": "cell", "initial_condition": "1"},
                equation | {"variable": "b", "subdomain": "ec", "initial_condition": "1"},
            ],
            "boundary_conditions": [],
        }
    }
    geometry = realize_multi_compartment(geometry_d, h=h)
    n = round(t_final / dt)
    ends = [t_final * k / n for k in range(1, n + 1)]
    areas: dict[float, float] = {}

    def on_output(t: float, fields: dict[str, fem.Function]) -> None:
        areas[round(t, 6)] = geometry.sizes["cell"]

    outcome = "completed"
    try:
        integrate_multi_compartment(
            load_dict(raw),
            geometry,
            t_final=t_final,
            stride_ends=ends,
            output_times=[e for e in ends if any(abs(e - t) < 1e-9 for t in _STAR_AREA)],
            on_output=on_output,
            motion_membrane="pm",
        )
    except Exception as error:
        outcome = type(error).__name__
    return outcome, areas


@pytest.mark.integration
def test_a_toothed_front_follows_its_exact_entropy_solution() -> None:
    """ADR 026 decision 5: a seven-toothed cell under an outward normal front (the fold that stops moving_bleb), h =
    0.05, Δt = 0.005, to t = 1.2: its area within 0.3 % of the exact entropy solution's at every output, where main
    folds and tangles at t = 0.295."""

    outcome, areas = run_star(0.05, 0.005, 1.2)
    assert outcome == "completed", outcome
    errors = {t: abs(areas[t] - exact) / exact for t, exact in _STAR_AREA.items()}
    print("toothed front, relative area error: " + ", ".join(f"t {t}: {e:.2e}" for t, e in errors.items()))
    assert max(errors.values()) < 3.0e-3


_LONG_BOX = """geometry_description:
  name: disk_in_medium
  dim: 2
  extent: [12.0, 4.0, 1.0]
  origin: [-2.0, -2.0, 0.0]
  subvolumes:
    - { name: cell, type: analytic, expression: "geom.x[0]**2 + geom.x[1]**2 < 1.0" }
    - { name: ec, type: analytic, expression: "1.0" }
  surfaces:
    - { name: cell_ec_membrane, inside: cell, outside: ec }
"""


@pytest.mark.integration
@pytest.mark.skipif(not _E4.exists(), reason="vcell-core's E4 document needs the sibling checkout or VCELL_CORE_DIR")
def test_e4_zv_runs_through_the_cli_past_mains_contact(tmp_path: Path) -> None:
    """ADR 026 decision 5: E4-ZV through the CLI with the runner's remeshing, h = 0.1, Δt = 0.005, in a box long
    enough to travel in, to t = 6: past t = 4.42, where main's rear zigzag brings the front into contact. Its speed
    and rear peak are reported, not compared with vcell-core's (a separate question)."""

    from vcell_fenics.cli import main
    from vcell_fenics.results.reader import Bundle

    record = next(
        r for r in (json.loads(line) for line in _E4.read_text().splitlines() if line.strip()) if r["case"] == "e4_zv"
    )
    (tmp_path / "math.json").write_text(json.dumps(record["fenics"]))
    (tmp_path / "geom.yaml").write_text(_LONG_BOX)
    argv = ["--math", str(tmp_path / "math.json"), "--geometry", str(tmp_path / "geom.yaml"), "--h", "0.1"]
    argv += ["--dt", "0.005", "--t-final", "6", "--output-dt", "0.25", "--out", str(tmp_path / "out")]
    assert main(argv) == 0
    bundle = Bundle.open(tmp_path / "out" / "results.fenics")
    times = np.asarray(bundle.times)
    centroid = bundle.centroid("cell")
    assert centroid is not None and times[-1] == pytest.approx(6.0)
    late = times >= 1.0
    speed = float(np.polyfit(times[late], centroid[late, 0], 1)[0])
    peak = bundle.stats("cell", "m")[:, 3]
    summary = json.loads((tmp_path / "out" / "results.fenics" / "provenance" / "summary.json").read_text())
    print(
        f"E4-ZV through the CLI to t = {times[-1]:g}: speed over t ≥ 1 {speed:.4f}, peak m at t = 6 {peak[-1]:.3g}, "
        f"remeshes {summary['run'].get('remeshes')}, capped {summary['run'].get('front_corners_capped', 0)}"
    )
