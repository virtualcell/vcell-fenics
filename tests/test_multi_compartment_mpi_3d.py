"""The multi-compartment solver in 3D on two ranks against one, through the CLI (verification matrix rows 3–5).

Three fixed 3D models, each run serially and under ``mpiexec -n 2``, compared node by node on every domain and
total by total:

- **row 3, two compartments:** VCell's lowered ``coupled_3d`` (a ball of cytosol in a box of extracellular
  space, a permeability flux across the membrane; ``cross_validation/coupled_3d_*.yaml``);
- **row 4, a membrane species coupled to both sides:** VCell's lowered ``receptor_3d`` (receptors on the
  membrane binding ligand from the cytosol and from outside; ``cross_validation/receptor_3d_*.yaml``), so the
  membrane block reads both compartments' traces and feeds both their fluxes;
- **row 5, region variables (T5):** a well-mixed cytosol ``N`` exchanging with a diffusing outside ``e``, and a
  membrane potential ``V`` relaxing as ``C dV/dt = −g (V − E)``: two Real unknowns, each owned by one rank.

The two runs are the same solve distributed; they differ by the parallel preconditioner's round-off (block
Jacobi, `backend/linear_solvers.set_preconditioner`), inside the integrator's tolerance."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from tests.test_multi_compartment_3d import region_model, sphere_in_a_box
from vcell_fenics.cli import main
from vcell_fenics.formalism.dumper import dump_yaml
from vcell_fenics.formalism.geometry_io import dump_geometry_yaml
from vcell_fenics.results import Bundle

_CV = Path(__file__).resolve().parent.parent / "cross_validation"
_KMOLE = 0.001660538783162726  # receptor_3d's unit factor: ∫s_cyto + ∫s_ext + KMOLE ∫R is conserved
_ARGV = ["--h", "0.2", "--t-final", "0.5", "--output-dt", "0.25"]


def _pair(tmp_path: Path, model: str) -> list[str]:
    if model == "region":
        (tmp_path / "math.yaml").write_text(dump_yaml(region_model(10.0)))
        (tmp_path / "geom.yaml").write_text(dump_geometry_yaml(sphere_in_a_box()))
        return ["--math", str(tmp_path / "math.yaml"), "--geometry", str(tmp_path / "geom.yaml")]
    return ["--math", str(_CV / f"{model}_math.yaml"), "--geometry", str(_CV / f"{model}_geom.yaml")]


# (domain, variable) per model; a region variable is written as its constant value on its domain's mesh
_FIELDS = {
    "coupled_3d": (("cyto_dom", "s_cyto"), ("ext_dom", "s_ext")),
    "receptor_3d": (("cyto_dom", "s_cyto"), ("ext_dom", "s_ext"), ("mem_dom", "R")),
    "region": (("cyt", "N"), ("ec", "e"), ("pm", "V")),
}


def _conserved(bundle: Bundle, model: str) -> NDArray[np.float64]:
    """The model's conserved total at every output time."""

    def total(domain: str, variable: str) -> NDArray[np.float64]:
        return np.asarray(bundle.stats(domain, variable)[:, 1], dtype=np.float64)

    if model == "coupled_3d":
        return total("cyto_dom", "s_cyto") + total("ext_dom", "s_ext")
    if model == "receptor_3d":
        return total("cyto_dom", "s_cyto") + total("ext_dom", "s_ext") + _KMOLE * total("mem_dom", "R")
    return total("cyt", "N") + total("ec", "e")  # N's total is its value times the cytosol's volume


_SPLIT_PROBE = """
import sys
from pathlib import Path
from mpi4py import MPI
from vcell_fenics.backend.multi_compartment import realize_multi_compartment
from vcell_fenics.cli import load_pair
model = load_pair(Path(sys.argv[1]), Path(sys.argv[2]))
geometry = realize_multi_compartment(model.geometry, h=float(sys.argv[3]))
owned = geometry.parent_mesh.topology.index_map(3).size_local
shares = MPI.COMM_WORLD.gather(owned)
if MPI.COMM_WORLD.rank == 0:
    print("SPLIT", *shares)
"""


@pytest.mark.integration
@pytest.mark.parametrize("model", ["coupled_3d", "receptor_3d", "region"])
def test_a_3d_multi_compartment_model_runs_on_two_ranks_as_on_one(tmp_path: Path, model: str) -> None:
    argv = [*_pair(tmp_path, model), *_ARGV]
    assert main([*argv, "--out", str(tmp_path / "one")]) == 0
    mpiexec = Path(sys.executable).parent / "mpiexec"
    parallel = subprocess.run(
        [str(mpiexec), "-n", "2", sys.executable, "-m", "vcell_fenics.cli", *argv, "--out", str(tmp_path / "two")],
        capture_output=True,
        text=True,
        timeout=1800,
    )
    assert parallel.returncode == 0, parallel.stderr[-3000:]
    split = subprocess.run(
        [str(mpiexec), "-n", "2", sys.executable, "-c", _SPLIT_PROBE, argv[1], argv[3], _ARGV[1]],
        capture_output=True,
        text=True,
        timeout=600,
    )
    shares = [int(n) for n in split.stdout.split("SPLIT")[-1].split()]
    assert len(shares) == 2 and min(shares) > 0, (split.stdout, split.stderr[-3000:])  # both ranks hold cells
    one = Bundle.open(tmp_path / "one" / "results.fenics")
    two = Bundle.open(tmp_path / "two" / "results.fenics")
    assert list(two.times) == list(one.times)
    last = len(one.times) - 1
    gaps: dict[str, float] = {}
    for domain, variable in _FIELDS[model]:
        x1, x2 = one.coords(domain, last), two.coords(domain, last)
        assert len(x1) == len(x2), domain
        distance, twin = cKDTree(x1).query(x2)
        assert float(distance.max()) < 1e-12, (domain, float(distance.max()))  # the same mesh, distributed
        f1, f2 = one.field(domain, variable, last), two.field(domain, variable, last)
        gaps[variable] = float(np.abs(f2 - f1[twin]).max() / np.abs(f1).max())
        totals_one, totals_two = one.stats(domain, variable)[:, 1], two.stats(domain, variable)[:, 1]
        assert np.allclose(totals_two, totals_one, rtol=1e-10, atol=0.0), variable
    print(f"{model}: two ranks against one, node by node (relative to the field's max):", gaps)
    assert max(gaps.values()) < 1e-10, gaps  # measured ≤ 2.2e-14 (2026-12-18)
    for bundle in (one, two):
        kept = _conserved(bundle, model)
        assert np.allclose(kept, kept[0], rtol=1e-10, atol=0.0), (model, kept)
    moved = one.stats(*_FIELDS[model][1])[:, 1]
    assert moved[-1] != pytest.approx(moved[0], rel=1e-3)  # something crossed the membrane
