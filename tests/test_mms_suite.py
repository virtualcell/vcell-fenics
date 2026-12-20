"""Order-regression gate for the persistent MMS suite (`mms/cases/*.yaml`).

Runs each manufactured-solution case through the dev runner (`mms/runner.py`) and asserts every applicable
vcell-fenics solver still hits its `expected_order_h` — the runner's own `ok` verdict, but as a *failing*
assertion instead of a printed line. This turns the standalone MMS suite into an automatic guard: a solver
change that silently drops a convergence order — as the interface-flux over-count did (coupled order 2 →
0.28) — fails the build instead of only surfacing when someone reads the runner output.

The moving cases refine dt ∝ h² (hundreds–thousands of steps), so most of the suite is `integration`-marked
(run by `pixi run test-integration` / CI); a fast static subset stays in the default `pixi run check` gate as
a quick tripwire. (The coupled / unknown-motion / membrane-coupled paths also have dedicated, faster MMS
tests in the default gate — this suite adds the persistent bulk motion×physics matrix on top.)
"""

from __future__ import annotations

import functools
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from dolfinx.mesh import entities_to_geometry, exterior_facet_indices

from vcell_fenics.backend.multi_compartment import realize_multi_compartment

_MMS = Path(__file__).resolve().parent.parent / "mms"
sys.path.insert(0, str(_MMS))
import runner  # noqa: E402  # the dev MMS runner (mms/runner.py), reached via the sys.path insert above

# Fast, static cases stay in the default gate as a tripwire; everything else refines dt ∝ h² (slow) and is
# integration-only. (Coupled / unknown-motion also have their own faster gate tests in tests/.)
_FAST = {
    "box_static_diffusion",
    "static_bulk_diffusion",
    "membrane_static_diffusion",
    "force_balance_laplacian_disk",  # one quasi-static solve per level: about 16 s for the sweep
    "force_balance3d_symmetric_ball",  # the same in 3D, two nested levels: about 25 s
}

# There are NO remaining fenics-MOL xfails. The former holdout — the time-dependent `static_reaction` case
# (u* = e^{-t}·…, static mesh) — was DIAGNOSED down to two independent, well-understood adaptive-BDF *temporal*
# error floors (not a spatial/solver defect: backward-Euler holds order 2 on both geometries): (1) the
# CONTROLLED time error, set by the adaptive relative tolerance (default rtol=1e-6 too loose at fine h), and
# (2) the BDF COLD-START — the first, order-1 step whose truncation error the adaptive controller can't see, an
# rtol-INDEPENDENT bias ≈ the startup step. Measuring the SPATIAL order needs both pushed below it: the `_box`
# variant needs only tighter rtol (`mol_rtol: 1e-9` → order ~1.9); the finer curved `_disk` variant needs BOTH
# (`mol_rtol: 1e-9` + `mol_dt_initial: 1e-6` → order ~1.7, the P1 curved-domain rate). Both knobs live on the
# case files and are applied by the runner's fenics-mol path. Every bulk case now passes on both geometries at
# its own honest rate — the structured box at O(h²), the nested (curvature-preserving) disk at ~O(h^1.5).


@functools.cache
def _run_case(path_str: str, solver: str) -> dict[str, Any]:
    """Run one solver's h-sweep for a case, cached per (case, solver).

    Only the solver the test checks runs: a `-be` test does not also pay for the method-of-lines sweep
    (~88 % of a moving case's time), and a case whose `-be` and `-mol` tests land on different xdist
    workers no longer runs every sweep twice. The verdict is the runner's, unchanged.
    """
    return runner.run_case(Path(path_str), solvers=[solver])


def _params() -> list[Any]:
    params = []
    for path in sorted((_MMS / "cases").glob("*.yaml")):
        case = yaml.safe_load(path.read_text())
        for solver in (s for s in case.get("applicable_solvers", []) if str(s).startswith("fenics")):
            marks = []
            if path.stem not in _FAST:
                marks.append(pytest.mark.integration)
            params.append(pytest.param(str(path), solver, marks=marks, id=f"{path.stem}-{solver}"))
    return params


@pytest.mark.parametrize(("path_str", "solver"), _params())
def test_mms_case_holds_its_order(path_str: str, solver: str) -> None:
    result = _run_case(path_str, solver)["results"][solver]
    assert result["ok"], f"{Path(path_str).stem} [{solver}]: order {result['order']} below its expected_order_h"


def _case(geometry: dict[str, Any], name: str) -> dict[str, Any]:
    return {"geometry": geometry, "math": f"math_description:\n  geometry: {name}\n"}


def test_the_3d_and_multi_compartment_geometries_are_plumbed() -> None:
    """A fast tripwire for the harness's 3D and multi-compartment geometries (their order sweeps are integration):
    the structured box registers all six faces under the case's boundary; the ball is the realized ball's own cells,
    its exterior on the exact sphere; the split box and the ball in a box reach the multi-compartment solver's
    geometry with both compartments, the membrane and each compartment's share of the box faces."""

    box_geometry = {"kind": "box3d", "extent": [2.0, 2.0, 2.0], "origin": [-1.0, -1.0, -1.0]}
    box = runner._geometry(_case({**box_geometry, "volume_subdomain": "cyto", "boundary": "edge"}, "box"), 0.5)
    mesh = box.subdomains["cyto"].mesh
    mesh.topology.create_connectivity(2, 3)
    assert mesh.topology.index_map(3).size_local == 6 * 4**3  # round(2 / 0.5) = 4 cells per side, 6 tetrahedra each
    assert np.array_equal(np.sort(box.boundaries["edge"].facets), np.sort(exterior_facet_indices(mesh.topology)))

    ball_geometry = {"kind": "ball", "radius": 1.0, "volume_subdomain": "cyto", "outside": "ec", "boundary": "pm"}
    ball = runner._geometry(_case(ball_geometry, "ball"), 0.4)
    mesh = ball.subdomains["cyto"].mesh
    nodes = np.unique(entities_to_geometry(mesh, 2, ball.boundaries["pm"].facets).ravel())
    assert set(ball.subdomains) == {"cyto"}
    assert np.allclose(np.linalg.norm(mesh.geometry.x[nodes], axis=1), 1.0, atol=1e-12)

    split_geometry = {"kind": "split_box_two_bulk", "inner": "cyto", "outer": "ext", "membrane": "pm"}
    split = runner._split_box_multi_compartment(_case(split_geometry, "cell"), 0.25)
    assert set(split.compartments) == {"cyto", "ext"} and set(split.membranes) == {"pm"}
    assert set(split.compartments["cyto"].faces) == {"x_minus", "y_minus", "y_plus"}
    assert set(split.compartments["ext"].faces) == {"x_plus", "y_minus", "y_plus"}
    assert split.sizes["pm"] == pytest.approx(1.0)

    box_of_ball = {"radius": 0.5, "extent": [2.0, 2.0, 2.0], "origin": [-1.0, -1.0, -1.0]}
    description = runner._ball_in_box(box_of_ball, "g", inside="c", outside="e", membrane="m")
    two = realize_multi_compartment(description, h=0.2)
    assert set(two.compartments) == {"c", "e"} and set(two.membranes) == {"m"}
    assert set(two.compartments["e"].faces) == {"x_minus", "x_plus", "y_minus", "y_plus", "z_minus", "z_plus"}
    assert two.sizes["m"] == pytest.approx(np.pi, rel=0.1)  # the sphere's area 4π·0.5², 4 % under at h = 0.2

    # the nested levels: each child cell keeps its parent's region (a wrong parent map scatters the ball over the
    # box), and the snapped sphere is closer to the exact one than the coarse level (measured 3.011 → 3.111; π)
    nested = runner._nested_ball_in_box({**box_of_ball, "base_h": 0.2, "membrane": "m"}, description, 0.1)
    assert nested.sizes["c"] + nested.sizes["e"] == pytest.approx(8.0, rel=1e-12)
    assert two.sizes["c"] < nested.sizes["c"] < np.pi / 6
    assert two.sizes["m"] < nested.sizes["m"] < np.pi
