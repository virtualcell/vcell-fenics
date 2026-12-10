"""A prescribed front on the single-domain moving path under MPI (`mpiexec -n 2`), against the serial run.

The moving fixture ``SimID_274641196`` (a disk translating at (sin t, cos t), three species inside it), on its
analytic geometry and on a 40 × 40 image of it. Before the fix this exercises, every move under MPI stopped with
"non-positive cell volume (min=0)": the per-cell volumes were assembled on the owning rank only, and the ghost
cells' zero entries were read as volumes (`discrete.MovingMesh._cell_volumes`)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from tests.image_moving_helpers import disk, labelled, rasterize
from vcell_fenics.cli import main
from vcell_fenics.results import Bundle

_MB = Path(__file__).resolve().parent / "fixtures" / "simtask" / "SimID_274641196_0__0.simtask.xml"
_BUNDLE = "SimID_274641196_0_.fenics"
_ARGV = ["--h", "0.5", "--t-final", "0.3", "--output-dt", "0.1"]  # three outputs, a move every 0.1


def _task(tmp_path: Path, kind: str) -> Path:
    text = _MB.read_text()
    if kind == "image":
        text = rasterize(text, labelled(disk(5.0, 5.0, 3.0), 2, 1), 40, {"ec": 1, "cell": 2})
    task = tmp_path / "task.simtask.xml"
    task.write_text(text)
    return task


@pytest.mark.integration
@pytest.mark.parametrize("kind", ["analytic", "image"])
def test_a_moving_front_runs_on_two_ranks_as_on_one(tmp_path: Path, kind: str) -> None:
    task = _task(tmp_path, kind)
    serial, parallel = tmp_path / "serial", tmp_path / "parallel"
    assert main(["--simtask", str(task), "--out", str(serial), *_ARGV]) == 0
    mpiexec = Path(sys.executable).parent / "mpiexec"
    result = subprocess.run(
        [
            str(mpiexec),
            "-n",
            "2",
            sys.executable,
            "-m",
            "vcell_fenics.cli",
            "--simtask",
            str(task),
            "--out",
            str(parallel),
            *_ARGV,
        ],
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert result.returncode == 0, result.stderr[-3000:]
    one, two = Bundle.open(serial / _BUNDLE), Bundle.open(parallel / _BUNDLE)
    assert list(two.times) == list(one.times)
    for species in ("C_cyt", "Ran_cyt", "RanC_cyt"):
        totals_one, totals_two = one.stats("cell", species)[:, 1], two.stats("cell", species)[:, 1]
        assert np.allclose(totals_two, totals_two[0], rtol=1e-12), species  # kept on two ranks
        assert np.allclose(totals_two, totals_one, rtol=1e-6), species  # and as on one
    centroid_one, centroid_two = one.centroid("cell"), two.centroid("cell")
    assert centroid_one is not None and centroid_two is not None
    assert np.allclose(centroid_two, centroid_one, atol=1e-10)  # the same rigid translation


def _mpi_cli(argv: list[str]) -> None:
    mpiexec = Path(sys.executable).parent / "mpiexec"
    result = subprocess.run(
        [str(mpiexec), "-n", "2", sys.executable, "-m", "vcell_fenics.cli", *argv],
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert result.returncode == 0, result.stderr[-3000:]


@pytest.mark.integration
@pytest.mark.parametrize("kind", ["analytic", "image"])
def test_a_moving_partition_runs_on_two_ranks(tmp_path: Path, kind: str) -> None:
    """test_moving_partition_remesh's disk rotating at ω = 1 (a species in each compartment and one on the
    membrane), on two ranks: every total kept, and the shape as on one rank. Before the fix this exercises, the
    partition's front matched every parent front node, ghosts included, to a membrane node on the same rank; a
    ghost's twin can live on the other rank only, so one rank raised and the other waited in a collective (a
    hang). On more than one process the partition neither slides its membrane nodes nor remeshes (ADR 016
    decision 8), so the comparison with the serial run (which slides) is to the slide's effect."""

    from tests.image_moving_helpers import image_description
    from tests.test_moving_partition_remesh import _GEOMETRY, _math
    from vcell_fenics.formalism.geometry_io import dump_geometry_yaml
    from vcell_fenics.formalism.geometry_schema import SurfaceClass

    if kind == "analytic":
        (tmp_path / "geom.yaml").write_text(_GEOMETRY)
    else:
        geometry = image_description(
            "cell", (2.0, 2.0), (-1.0, -1.0), labelled(disk(0.0, 0.0, 0.5), 1, 2), 41, ("cyto", "ext"),
            (SurfaceClass("pm", "cyto", "ext"),),
        )  # fmt: skip
        (tmp_path / "geom.yaml").write_text(dump_geometry_yaml(geometry))
    (tmp_path / "math.yaml").write_text(_math(1.0))
    argv = ["--math", str(tmp_path / "math.yaml"), "--geometry", str(tmp_path / "geom.yaml"), "--t-final", "0.3"]
    argv += ["--dt", "0.05", "--output-dt", "0.1", "--h", "0.12"]
    assert main([*argv, "--out", str(tmp_path / "serial")]) == 0
    _mpi_cli([*argv, "--out", str(tmp_path / "parallel")])
    one = Bundle.open(tmp_path / "serial" / "results.fenics")
    two = Bundle.open(tmp_path / "parallel" / "results.fenics")
    assert list(two.times) == list(one.times)
    for domain, variable in (("cyto", "u"), ("ext", "w"), ("pm", "rho")):
        totals_one, totals_two = one.stats(domain, variable)[:, 1], two.stats(domain, variable)[:, 1]
        assert np.allclose(totals_two, totals_two[0], rtol=1e-12), (domain, variable)
        assert np.allclose(totals_two[0], totals_one[0], rtol=1e-12), (domain, variable)
    area_one, area_two = (b.stats("cyto", "u")[:, 1] / b.stats("cyto", "u")[:, 0] for b in (one, two))
    print("area, serial and two ranks:", area_one, area_two)
    assert np.allclose(area_two, area_one, rtol=1e-3)  # a rotation keeps the area; the slide changes it a little
