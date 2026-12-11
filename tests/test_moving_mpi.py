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
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import cKDTree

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
    errors = {s: _field_l2(one, two, "cell", s, len(one.times) - 1) for s in ("C_cyt", "Ran_cyt", "RanC_cyt")}
    print(f"{kind}, two ranks against one, field L2:", {k: f"{v:.2e}" for k, v in errors.items()})
    assert max(errors.values()) < 1e-6  # the same solve, distributed


def _mpi(argv: list[str]) -> subprocess.CompletedProcess[str]:
    mpiexec = Path(sys.executable).parent / "mpiexec"
    result = subprocess.run(
        [str(mpiexec), "-n", "2", sys.executable, *argv], capture_output=True, text=True, timeout=900
    )
    assert result.returncode == 0, result.stderr[-3000:]
    return result


def _field_l2(reference: Bundle, other: Bundle, domain: str, species: str, row: int) -> float:
    """The relative L2 difference of ``other``'s field from ``reference``'s at ``row``, at the reference's nodes
    (interpolated in a volume, the nearest node on a membrane)."""

    xa, fa = reference.coords(domain, row), reference.field(domain, species, row)
    xb, fb = other.coords(domain, row), other.field(domain, species, row)
    if domain == "pm":
        diff = fb[cKDTree(xb[:, :2]).query(xa[:, :2])[1]] - fa
    else:
        values = LinearNDInterpolator(xb[:, :2], fb)(xa[:, :2])
        inside = np.isfinite(values)
        diff, fa = values[inside] - fa[inside], fa[inside]
    return float(np.sqrt(np.mean(diff**2)) / np.sqrt(np.mean(fa**2)))


_SPLIT_PROBE = """
import sys
from mpi4py import MPI
sys.path.insert(0, ROOT)
from vcell_fenics.backend.multi_compartment import realize_multi_compartment
from vcell_fenics.formalism.geometry_io import load_geometry_dict
import yaml
geometry = realize_multi_compartment(load_geometry_dict(yaml.safe_load(open(GEOM).read())), h=0.12,
                                     compartments={"cyto", "ext"})
facets = geometry.facet_tags.find(geometry.membranes["pm"].facet_tag)
owned = int((facets < geometry.parent_mesh.topology.index_map(1).size_local).sum())
ranks = MPI.COMM_WORLD.allreduce(int(owned > 0))
if MPI.COMM_WORLD.rank == 0:
    print(f"SPLIT {ranks}")
"""

# the front laws on the rotating test's disk: a rotation (the original), a uniform outward normal speed, and a
# normal speed that reads the inside species' trace (the partition's normal and trace copies under MPI)
_FRONTS = {
    "rotation": "1.0 * [-geom.x[1], geom.x[0]]",
    "normal": "0.3 * geom.normal",
    "trace": "0.3 * trace(u) * geom.normal",
}


@pytest.mark.integration
@pytest.mark.parametrize(("kind", "front"), [("analytic", "rotation"), ("image", "rotation"),
                                             ("analytic", "normal"), ("image", "trace")])  # fmt: skip
def test_a_moving_partition_runs_on_two_ranks(tmp_path: Path, kind: str, front: str) -> None:
    """test_moving_partition_remesh's disk (a species in each compartment and one on the membrane), moved by
    ``front``, on two ranks against one: every total kept, and the fields as on one rank. The membrane is
    split across both ranks (checked), so its front, normal and traces cross the ranks' boundary.

    Before the fixes this exercises, the partition matched every parent front node, ghosts included, to a
    membrane node on the same rank, so one rank raised and the other waited in a collective (a hang); the
    traces and the normal had the same rank-local matching, and the normal left out the membrane facets a rank
    holds as ghosts. Since ADR 026 decision 6 the front's loop is gathered on rank 0 under MPI, so the parallel run
    slides its membrane nodes (with the entropy corner rule and the Akima slide for the normal-law fronts, the
    spline slide for the rotation) and checks contact as the serial run does; it still does not remesh (ADR 016
    decision 8). The two runs then differ only by the parallel solves' round-off."""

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
    math = _math(1.0)
    assert math.count(_FRONTS["rotation"]) == 1
    (tmp_path / "math.yaml").write_text(math.replace(_FRONTS["rotation"], _FRONTS[front]))

    root = str(Path(__file__).resolve().parent.parent)
    probe = _SPLIT_PROBE.replace("ROOT", repr(root)).replace("GEOM", repr(str(tmp_path / "geom.yaml")))
    split = _mpi(["-c", probe])
    assert "SPLIT 2" in split.stdout, split.stdout  # both ranks own part of the moving membrane

    argv = ["--math", str(tmp_path / "math.yaml"), "--geometry", str(tmp_path / "geom.yaml"), "--t-final", "0.3"]
    argv += ["--dt", "0.05", "--output-dt", "0.1", "--h", "0.12"]
    assert main([*argv, "--out", str(tmp_path / "serial")]) == 0
    _mpi(["-m", "vcell_fenics.cli", *argv, "--out", str(tmp_path / "parallel")])
    one = Bundle.open(tmp_path / "serial" / "results.fenics")
    two = Bundle.open(tmp_path / "parallel" / "results.fenics")
    assert list(two.times) == list(one.times)
    last = len(one.times) - 1
    report: dict[str, float] = {}
    for domain, variable in (("cyto", "u"), ("ext", "w"), ("pm", "rho")):
        totals_one, totals_two = one.stats(domain, variable)[:, 1], two.stats(domain, variable)[:, 1]
        assert np.allclose(totals_two, totals_two[0], rtol=1e-12), (domain, variable)
        assert np.allclose(totals_two[0], totals_one[0], rtol=1e-12), (domain, variable)
        report[variable] = _field_l2(one, two, domain, variable, last)
    area_one, area_two = (b.stats("cyto", "u")[:, 1] / b.stats("cyto", "u")[:, 0] for b in (one, two))
    report["area"] = float(np.max(np.abs(area_two - area_one) / area_one))
    print(f"{kind} {front}, two ranks against one:", {k: f"{v:.2e}" for k, v in report.items()})
    assert area_one[-1] != pytest.approx(area_one[0], rel=1e-3) or front == "rotation"  # the normal fronts grow
    assert report["area"] < 1e-10  # the same front update on rank 0 (ADR 026 decision 6); measured ≤ 3.1e-12
    # the meshes now move alike, so every field is compared node by node (the interpolation `_field_l2` uses in a
    # volume reaches across the cell's hole in the outer compartment and measures itself, not the run)
    for domain, variable in (("cyto", "u"), ("ext", "w"), ("pm", "rho")):
        xa, xb = one.coords(domain, last)[:, :2], two.coords(domain, last)[:, :2]
        distance, index = cKDTree(xb).query(xa)
        assert float(distance.max()) < 1e-10, (domain, float(distance.max()))
        fa, fb = one.field(domain, variable, last), two.field(domain, variable, last)[index]
        nodewise = float(np.sqrt(np.mean((fb - fa) ** 2)) / np.sqrt(np.mean(fa**2)))
        print(f"  {variable}: node by node {nodewise:.2e}")
        assert nodewise < 1e-10, (variable, nodewise)  # measured 3.7e-13 to 6.1e-12
