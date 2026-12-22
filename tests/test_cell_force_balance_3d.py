"""The cell force balance (T9) on a fixed 3D skeleton with species, through the CLI, on one and two ranks (ADR 031
increment 3a; verification matrix row 10).

A myosin-like species `m` on a ball rides the velocity its own active stress drives (ADR 020; the 2D model is
`test_runner_cell_force_balance.py`'s), on a fixed skeleton: the membrane is held, `v = 0` (ADR 021 decision 3). The
runner routes it to the multi-compartment solver, which strides (ADR 021 decisions 1 and 8). Checked here:

- the bundle carries `m` and the velocity by component, `v_x`, `v_y`, `v_z` (ADR 010 §3, "Vector fields");
- `∫m` is kept to round-off at every output (the transport's conservative form, ADR 020 decision 2);
- two ranks against one, node by node (ADR 031 decision 6: a fixed skeleton has no refill, so the runs stay on the
  same mesh): the force balance is MUMPS at both rank counts (decision 2 (iv) (b));
- a moving cell in 3D with species is still refused by name, before a bundle starts (decision 8: increment 3b lifted
  the refusal for a cell with no species, `test_moving_cell_3d.py`; 3c lifts it with species).

The force balance's manufactured case, its order in `h` on a 3D ball, is an `mms/` case
(`force_balance3d_symmetric_ball`, run by `test_mms_suite.py`).
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from scipy.spatial import cKDTree

from vcell_fenics.backend.cell_force_balance import ForceBalanceError
from vcell_fenics.backend.moving_cell import moving_cell_scope
from vcell_fenics.backend.multi_compartment import realize_multi_compartment
from vcell_fenics.cli import main
from vcell_fenics.formalism import load_dict
from vcell_fenics.formalism.geometry_io import load_geometry_yaml
from vcell_fenics.results import Bundle
from vcell_fenics.runner import ModelInput, RunError, RunOptions, run_model, uniform_output_times

_GEOMETRY = """geometry_description:
  name: ball_in_medium
  dim: 3
  extent: [2.6, 2.6, 2.6]
  origin: [-1.3, -1.3, -1.3]
  subvolumes:
    - { name: cell, type: analytic, expression: "geom.x[0]**2 + geom.x[1]**2 + geom.x[2]**2 < 1.0" }
    - { name: ec, type: analytic, expression: "1.0" }
  surfaces:
    - { name: pm, inside: cell, outside: ec }
"""

# the 2D myosin model of test_runner_cell_force_balance.py on a ball: a gradient in m along x and z drives a flow
_MYOSIN = """
math_description:
  geometry: ball_in_medium
  subdomains:
    - { name: ec, kind: volume }
    - { name: cell, kind: volume, motion: { kind: unknown, variable: v } }
    - { name: pm, kind: surface, motion: { kind: unknown, variable: v } }
  variables:
    - { name: m, subdomain: cell }
    - { name: v, subdomain: cell, type: vector }
  equations:
    - template: bulk_radv_diff
      variable: m
      subdomain: cell
      temporality: time_dependent
      terms: { diffusion: "0.5" }
      initial_condition: "1.5 + 0.5 * geom.x[0] + 0.25 * geom.x[2]"
    - template: cell_force_balance
      variable: v
      subdomain: cell
      temporality: steady_state
      viscous_operator: laplacian
      volumes:
        cell: { viscosity: alpha, drag: "1", active_stress: "beta * m" }
  boundary_conditions:
    - { kind: dirichlet, variable: v, boundary: pm, expression: "0" }
  parameters:
    - { name: alpha, value: 0.5 }
    - { name: beta, value: 5.0 }
"""

_ARGV = ["--h", "0.3", "--dt", "0.05", "--t-final", "0.2", "--output-dt", "0.1"]


def _files(tmp_path: Path, math: str = _MYOSIN) -> list[str]:
    (tmp_path / "math.yaml").write_text(math)
    (tmp_path / "geom.yaml").write_text(_GEOMETRY)
    return ["--math", str(tmp_path / "math.yaml"), "--geometry", str(tmp_path / "geom.yaml")]


def _moving() -> dict[str, Any]:
    """The myosin model with its membrane free: one cell moving with its material (ADR 023), here in 3D."""

    raw: dict[str, Any] = yaml.safe_load(_MYOSIN)
    md = raw["math_description"]
    md["boundary_conditions"] = []
    md["equations"][1]["surfaces"] = {"pm": {"tension": "0.5"}}
    return raw


def test_a_3d_fixed_skeleton_with_a_species_runs_through_the_cli(tmp_path: Path) -> None:
    out = tmp_path / "out"
    assert main([*_files(tmp_path), *_ARGV, "--out", str(out)]) == 0
    bundle = Bundle.open(out / "results.fenics")
    assert bundle.manifest.status == "completed"
    assert bundle.times == (0.0, 0.1, 0.2)
    assert [v.name for v in bundle.manifest.variables] == ["m", "v_x", "v_y", "v_z"]
    components = bundle.manifest.vectors("cell")["v"]
    assert [(c.name, c.vector.component if c.vector else None) for c in components] == [
        ("v_x", 0),
        ("v_y", 1),
        ("v_z", 2),
    ]
    totals = bundle.stats("cell", "m")[:, 1]
    drift = float(np.abs(totals - totals[0]).max() / totals[0])
    print(f"∫m drift relative to its initial total: {drift:.2e}")
    assert drift < 1e-12, drift  # the transport keeps ∫m (ADR 020 decision 2)
    vx, vz = bundle.field("cell", "v_x", 1), bundle.field("cell", "v_z", 1)
    assert np.abs(vx).max() > 1e-3 and np.abs(vz).max() > 1e-3  # the gradient in m drives a flow in x and z
    assert np.abs(bundle.field("cell", "m", 2) - bundle.field("cell", "m", 0)).max() > 1e-3  # m has moved


def test_a_moving_cell_in_3d_with_species_is_refused_by_name(tmp_path: Path) -> None:
    """ADR 031 decision 8: 3D moving cells with species stay refused until increment 3c, by name, before a bundle
    starts."""

    geometry = load_geometry_yaml(_GEOMETRY)
    realized = realize_multi_compartment(geometry, h=0.5)
    with pytest.raises(ForceBalanceError, match=r"MovingCellScope: species on a moving cell in 3D .*increment 3c"):
        moving_cell_scope(load_dict(_moving()), realized, "pm")
    options = RunOptions(
        h=0.5,
        dt=0.05,
        t_final=0.1,
        output_times=uniform_output_times(0.1, 0.05),
        fe_degree=1,
        time_integration="method_of_lines",
    )
    model = ModelInput(geometry=geometry, math=load_dict(_moving()), source="native")
    with pytest.raises(RunError, match=r"the moving cell cannot run: MovingCellScope: .*increment 3c"):
        run_model(model, options, tmp_path)
    assert not (tmp_path / "results.fenics").exists()


@pytest.mark.integration
def test_a_3d_fixed_skeleton_runs_on_two_ranks_as_on_one(tmp_path: Path) -> None:
    """ADR 031 decisions 2 (iii) and 6: node by node against one rank. With no refill the two runs share the mesh;
    they differ by the factorizations' and the species integrator's round-off (block Jacobi in parallel,
    `linear_solvers.set_preconditioner`)."""

    argv = [*_files(tmp_path), *_ARGV]
    assert main([*argv, "--out", str(tmp_path / "one")]) == 0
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
    assert list(two.times) == list(one.times)
    gaps: dict[str, float] = {}
    for row in range(len(one.times)):
        x1, x2 = one.coords("cell", row), two.coords("cell", row)
        assert len(x1) == len(x2)
        distance, twin = cKDTree(x1).query(x2)
        assert float(distance.max()) < 1e-12  # the same mesh, distributed
        # each field against its own scale; the velocity's components against the velocity's (`v_y` is only the
        # mesh's asymmetry: m has no gradient in y)
        speed = max(float(np.abs(one.field("cell", c, row)).max()) for c in ("v_x", "v_y", "v_z"))
        for name in ("m", "v_x", "v_y", "v_z"):
            f1, f2 = one.field("cell", name, row), two.field("cell", name, row)
            scale = speed if name.startswith("v_") else float(np.abs(f1).max())
            gap = float(np.abs(f2 - f1[twin]).max() / scale) if scale > 0 else float(np.abs(f2 - f1[twin]).max())
            gaps[name] = max(gaps.get(name, 0.0), gap)
    print("two ranks against one, node by node (relative to the field's or the velocity's max):", gaps)
    assert max(gaps.values()) < 1e-12, gaps
    for bundle in (one, two):
        totals = bundle.stats("cell", "m")[:, 1]
        assert np.abs(totals - totals[0]).max() < 1e-12 * totals[0]
    assert np.allclose(two.stats("cell", "m")[:, 1], one.stats("cell", "m")[:, 1], rtol=1e-12, atol=0.0)
