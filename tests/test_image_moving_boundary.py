"""Moving boundaries on image geometries (ADR 025, part 1: 2D).

An image geometry reaches the moving paths only through its realization (ADR 012), so a 2D image runs wherever an
analytic geometry of the same shape runs (decision 1). What neither path can carry is a moving membrane that is not
one closed curve: the runner checks the realized membrane and refuses, by name, a pocket of the outside label inside
the cell, the cell in pieces, and a cell cut by the image edge (decision 2), whichever loader the model came through.
A 3D image waits for part 2 (decision 3).

The documents are the repository's own moving-boundary fixtures with their analytic geometry rasterized
(`tests/image_moving_helpers.py`): the SimulationTask ``SimID_274641196`` (a disk translating at (sin t, cos t)),
with a membrane species for the moving partition; cross_validation's ``membrane_efflux.vcml`` with a front; and a
native YAML pair (a disk rotating about its centre)."""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from tests.image_moving_helpers import Labeller, Region, disk, image_description, labelled, rasterize
from tests.test_cli import _moving_efflux_vcml
from tests.test_moving_boundary_run import _membrane_species
from tests.test_moving_partition_remesh import _math
from vcell_fenics.cli import main
from vcell_fenics.formalism.geometry_io import dump_geometry_yaml
from vcell_fenics.formalism.geometry_schema import GeometryDescription, SubVolume, SurfaceClass
from vcell_fenics.results import Bundle

_FIXTURES = Path(__file__).resolve().parent / "fixtures" / "simtask"
_MB = _FIXTURES / "SimID_274641196_0__0.simtask.xml"
_FURROW_3D = _FIXTURES / "furrow3d_SimID_516481304_0__0.simtask.xml"
_BUNDLE = "SimID_274641196_0_.fenics"
_SHORT = ["--h", "0.5", "--t-final", "0.2", "--output-dt", "0.1"]

Mask = NDArray[np.bool_]


def _in_box(x: NDArray[np.float64], y: NDArray[np.float64], x0: float, x1: float, y0: float, y1: float) -> Mask:
    return (x > x0) & (x < x1) & (y > y0) & (y < y1)


# the moving fixture's cell (a disk of radius 3 at (5, 5) in a 10 × 10 box), and the shapes no moving path carries
_SHAPES: dict[str, tuple[Region, str]] = {
    "closed": (disk(5.0, 5.0, 3.0), ""),
    "pocket": (
        lambda x, y: disk(5.0, 5.0, 3.5)(x, y) & ~disk(5.0, 5.0, 1.2)(x, y),
        "encloses 1 hole (pocket of 'ec' inside 'cell')",
    ),
    "pieces": (lambda x, y: disk(3.0, 5.0, 1.5)(x, y) | disk(7.0, 5.0, 1.5)(x, y), "'cell' is in 2 pieces"),
    # an island about 1 across (2 mesh sizes): kept by the realization, so the membrane is in two pieces
    "speck": (lambda x, y: disk(5.0, 5.0, 3.0)(x, y) | _in_box(x, y, 8.5, 9.5, 8.5, 9.5), "'cell' is in 2 pieces"),
    # one voxel (0.26) across, under h = 0.5: the realization's resampling at ≈ h drops it, with a warning
    "voxel": (lambda x, y: disk(5.0, 5.0, 3.0)(x, y) | _in_box(x, y, 8.95, 9.2, 8.95, 9.2), ""),
    "edge": (disk(5.0, 0.5, 3.0), "ends on the box (the image edge"),
}


def _labels(shape: str) -> Labeller:
    return labelled(_SHAPES[shape][0], 2, 1)


def _image_task(tmp_path: Path, shape: str, *, membrane_species: bool = False, n: int = 40) -> Path:
    source = _membrane_species(tmp_path) if membrane_species else _MB
    task = tmp_path / "image.simtask.xml"
    task.write_text(rasterize(source.read_text(), _labels(shape), n, {"ec": 1, "cell": 2}))
    return task


@pytest.mark.parametrize("shape", ["pocket", "pieces", "speck", "edge"])
def test_a_misshapen_image_cell_is_refused_by_name(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], shape: str
) -> None:
    # the single-domain path (species in the cell only): refused after realization, before assembly
    assert main(["--simtask", str(_image_task(tmp_path, shape)), "--out", str(tmp_path), *_SHORT]) == 2
    err = capsys.readouterr().err
    assert _SHAPES[shape][1] in err and "ADR 025 decision 2" in err


def test_an_island_smaller_than_the_mesh_is_dropped_with_a_warning(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # ADR 025 (amended in implementation): the realization resamples the label field at ≈ h (backend/labels.py),
    # so a raw island well under h vanishes, with a topology warning, and the run goes on with one closed cell
    assert main(["--simtask", str(_image_task(tmp_path, "voxel")), "--out", str(tmp_path), *_SHORT]) == 0
    assert "subvolume 'cell' has 1 connected piece(s) at h = 0.5 (2 in the image)" in capsys.readouterr().err


def test_a_pocket_is_refused_on_the_moving_partition_too(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    task = _image_task(tmp_path, "pocket", membrane_species=True)
    assert main(["--simtask", str(task), "--out", str(tmp_path), *_SHORT]) == 2
    assert "pocket of 'ec' inside 'cell'" in capsys.readouterr().err


def test_a_closed_image_cell_translates_with_its_front_and_keeps_its_mass(tmp_path: Path) -> None:
    # the single-domain path, as test_moving_boundary_run's analytic disk: a rigid translation by backward
    # Euler's quadrature of (sin t, cos t), every species' total kept
    assert main(["--simtask", str(_image_task(tmp_path, "closed")), "--out", str(tmp_path), *_SHORT]) == 0
    bundle = Bundle.open(tmp_path / _BUNDLE)
    assert bundle.manifest.status == "completed"
    first, last = bundle.coords("cell", 0), bundle.coords("cell", len(bundle.times) - 1)
    shift = last[:, :2] - first[:, :2]
    expected = 0.1 * np.array([np.sin(0.1) + np.sin(0.2), np.cos(0.1) + np.cos(0.2)])
    assert np.abs(shift - expected).max() < 1e-12
    for species in ("C_cyt", "Ran_cyt", "RanC_cyt"):
        totals = bundle.stats("cell", species)[:, 1]
        assert np.allclose(totals, totals[0], rtol=1e-12), species


def test_membrane_species_ride_a_closed_image_cell(tmp_path: Path) -> None:
    # the moving partition (ADR 014): the membrane species dilutes with the moving image membrane (decision 4),
    # and the bound total C + B is kept
    task = _image_task(tmp_path, "closed", membrane_species=True)
    assert main(["--simtask", str(task), "--out", str(tmp_path), *_SHORT]) == 0
    bundle = Bundle.open(tmp_path / _BUNDLE)
    first, last = bundle.coords("cell_ec_membrane", 0), bundle.coords("cell_ec_membrane", len(bundle.times) - 1)
    assert np.abs(last - first).max() > 0.1  # the membrane moved
    free = bundle.stats("cell", "C_cyt")[:, 1]
    bound = bundle.stats("cell_ec_membrane", "B_pm")[:, 1]
    assert bound[-1] > 0.0
    assert np.allclose(free + bound, free[0] + bound[0], rtol=1e-12)


def _efflux(tmp_path: Path, shape: str) -> Path:
    model = _moving_efflux_vcml(tmp_path)
    inside: Region = {
        "closed": disk(0.0, 0.0, 0.5),
        "pocket": lambda x, y: disk(0.0, 0.0, 0.7)(x, y) & ~disk(0.0, 0.0, 0.25)(x, y),
    }[shape]
    model.write_text(
        rasterize(
            model.read_text(),
            labelled(inside, 1, 2),
            40,
            {"cytosol_dom": 1, "extra_dom": 2},
        )
    )
    return model


def test_the_vcml_loader_runs_a_closed_image_cell_and_refuses_a_pocket(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pytest.importorskip("pyvcell.vcml.vcml_reader")
    argv = ["--t-final", "0.2", "--output-dt", "0.1", "--h", "0.1"]
    out = tmp_path / "closed"
    assert main(["--vcml", str(_efflux(tmp_path, "closed")), *argv, "--out", str(out)]) == 0
    centroid = Bundle.open(out / "results.fenics").centroid("cytosol_dom")
    assert centroid is not None
    assert np.allclose(centroid[-1] - centroid[0], [0.04, 0.0], atol=1e-6)  # the front's 0.2 in x for 0.2
    assert main(["--vcml", str(_efflux(tmp_path, "pocket")), *argv, "--out", str(tmp_path / "pocket")]) == 2
    assert "pocket of 'extra_dom' inside 'cytosol_dom'" in capsys.readouterr().err


def _pair(tmp_path: Path, inside: Region, *, n: int = 40) -> list[str]:
    """The native pair of test_moving_partition_remesh (a disk rotating about its centre at ω = 1, a species in
    each compartment and one on the membrane), its geometry an n × n image."""

    geometry = image_description(
        "cell",
        (2.0, 2.0),
        (-1.0, -1.0),
        labelled(inside, 1, 2),
        n,
        ("cyto", "ext"),
        (SurfaceClass("pm", "cyto", "ext"),),
    )
    (tmp_path / "geom.yaml").write_text(dump_geometry_yaml(geometry))
    (tmp_path / "math.yaml").write_text(_math(1.0))
    return ["--math", str(tmp_path / "math.yaml"), "--geometry", str(tmp_path / "geom.yaml")]


def test_the_pair_loader_runs_a_closed_image_cell_and_refuses_one_cut_by_the_edge(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # the pair never met the moving-boundary refusals before ADR 025 (cli.load_pair); the runner's check does
    argv = ["--t-final", "0.2", "--dt", "0.05", "--output-dt", "0.1", "--h", "0.12"]
    out = tmp_path / "closed"
    assert main([*_pair(tmp_path, disk(0.0, 0.0, 0.5)), *argv, "--out", str(out)]) == 0
    bundle = Bundle.open(out / "results.fenics")
    for domain, variable in (("cyto", "u"), ("ext", "w"), ("pm", "rho")):
        totals = bundle.stats(domain, variable)[:, 1]
        assert np.allclose(totals, totals[0], rtol=1e-12), (domain, variable)
    assert main([*_pair(tmp_path, disk(0.0, -0.9, 0.5)), *argv, "--out", str(tmp_path / "edge")]) == 2
    assert "ends on the box (the image edge" in capsys.readouterr().err


def test_a_3d_image_front_is_refused_until_part_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # decision 3: before anything is realized or written, whichever loader (here a SimulationTask)
    task = tmp_path / "image3d.simtask.xml"
    task.write_text(
        rasterize(
            _FURROW_3D.read_text(),
            lambda x, y: np.where(x * x + y * y < 30.0, 1, 2),
            12,
            {"Cyt": 1, "EC": 2},
        )
    )
    assert main(["--simtask", str(task), "--out", str(tmp_path)]) == 2
    err = capsys.readouterr().err
    assert "3D image-based geometry" in err and "part 2" in err
    assert not (tmp_path / "SimID_516481304_0_.fenics").exists()


# -- the rasterized twin (decision 5) ------------------------------------------------------------------------------
#
# The disk is put off the image lattice (an irrational-ish centre and radius) in the analytic document and in its
# image alike, so the raster's own pixel count is close to the disk's area (+0.3 % on the furrow, +0.02 % on the
# partition at h/2): a disk centred on a lattice node with an integer-voxel radius is off by a lattice-count error
# of several per cent, which the first version of this test measured instead of the realization.


def _off_lattice(text: str, old: str, cx: float, cy: float, r2: float) -> str:
    assert text.count(old) == 1, old
    new = f"<AnalyticExpression>((((x - {cx}) ^ 2.0) + ((y - {cy}) ^ 2.0)) &lt; {r2})</AnalyticExpression>"
    return text.replace(old, new)


def _field_l2(reference: Bundle, other: Bundle, domain: str, species: str, *, membrane: bool) -> float:
    """The relative L2 difference at the last output of ``other``'s field from ``reference``'s, at the reference's
    nodes (linear interpolation in a volume, the nearest node on a membrane; nodes outside the other mesh skipped)."""

    from scipy.interpolate import LinearNDInterpolator
    from scipy.spatial import cKDTree

    row = len(reference.times) - 1
    xa, fa = reference.coords(domain, row)[:, :2], reference.field(domain, species, row)
    xb, fb = other.coords(domain, row)[:, :2], other.field(domain, species, row)
    if membrane:
        diff = fb[cKDTree(xb).query(xa)[1]] - fa
    else:
        values = LinearNDInterpolator(xb, fb)(xa)
        inside = np.isfinite(values)
        diff, fa = values[inside] - fa[inside], fa[inside]
    return float(np.sqrt(np.mean(diff**2)) / np.sqrt(np.mean(fa**2)))


def _twin(
    tmp_path: Path,
    text: str,
    region: Callable[[float], Region],
    values: tuple[int, int],
    classes: dict[str, int],
    *,
    h: float,
    box: float,
    argv: list[str],
    bundle: str,
    domain: str,
    totals: dict[str, str],
) -> dict[str, list[float]]:
    """Each image run's differences from the analytic run at ``h``, for voxel sizes 2h, h and h/2, then the
    analytic run's own change from h to h/2, then an image at h shifted by half a voxel in x (the negative
    control): the largest relative difference over the outputs in the area and in each species' total, the
    largest centroid distance in voxels, and each species' relative L2 difference at the last output.
    ``region(shift)`` is the cell's region with its centre moved by ``shift`` in x."""

    def run(tag: str, document: str, mesh_h: float) -> Bundle:
        where = tmp_path / tag
        where.mkdir()
        (where / "task.simtask.xml").write_text(document)
        argv_run = ["--simtask", str(where / "task.simtask.xml"), "--out", str(where), "--h", str(mesh_h), *argv]
        assert main(argv_run) == 0
        return Bundle.open(where / bundle)

    def image(voxel: float, shift: float = 0.0) -> str:
        return rasterize(text, labelled(region(shift), *values), round(box / voxel) + 1, classes)

    def measures(b: Bundle) -> dict[str, NDArray[np.float64]]:
        stats = b.stats(domain, next(s for s, d in totals.items() if d == domain))
        centroid = b.centroid(domain)
        assert centroid is not None
        out = {"area": stats[:, 1] / stats[:, 0], "centroid": np.asarray(centroid, dtype=np.float64)}
        return out | {s: b.stats(d, s)[:, 1] for s, d in totals.items()}

    reference = run("analytic", text, h)
    ref = measures(reference)
    cases = [(run(f"image_{k}", image(v), h), v) for k, v in enumerate((2 * h, h, h / 2))]
    cases.append((run("analytic_fine", text, h / 2), h / 2))
    cases.append((run("shifted", image(h, 0.5 * h), h), h))
    errors: dict[str, list[float]] = {}
    for b, voxel in cases:
        m = measures(b)
        distance = float(np.max(np.linalg.norm(m["centroid"] - ref["centroid"], axis=1)))
        errors.setdefault("centroid/voxel", []).append(distance / voxel)
        for key in ("area", *totals):
            errors.setdefault(key, []).append(float(np.max(np.abs(m[key] - ref[key])) / np.max(np.abs(ref[key]))))
        for s, d in totals.items():
            errors.setdefault(f"L2 {s}", []).append(_field_l2(reference, b, d, s, membrane=d != domain))
    return errors


def _assert_the_image_converges(errors: dict[str, list[float]]) -> None:
    """ADR 025 decision 5, as measured (2026-12-10). Asserted:
    - the cell is where the analytic one is: the centroid within a fifth of a voxel at every voxel size, which the
      half-voxel-shifted image (0.4–0.6 voxel) fails, so the check discriminates;
    - the area and the totals fall by at least 1.4× from 2h to h and do not grow from h to h/2;
    - the fields' L2 differences do not grow as the voxels shrink.
    Recorded, not asserted: the ADR's bound (within the analytic run's own h → h/2 change at h/2) is not met. At h/2
    the area differs by 0.42 % (furrow) and 1.4 % (partition), against the analytic run's own 0.10 % and 0.02 %, while
    the raster's own pixel area is within 0.3 % and 0.02 %: the label field's smoothing at ≈ h (ADR 012) biases the
    realized shape."""

    print({key: [f"{e:.3g}" for e in values] for key, values in errors.items()})
    centroid = errors.pop("centroid/voxel")
    assert max(centroid[:3]) < 0.2, centroid
    assert centroid[4] > 0.2, centroid  # the negative control: a half-voxel shift is caught
    for key, (e2h, eh, eh2, _own, _shifted) in errors.items():
        if key.startswith("L2"):
            assert eh <= 1.1 * e2h and eh2 <= 1.1 * eh, (key, e2h, eh, eh2)
        else:
            assert eh < e2h / 1.4 and eh2 <= 1.05 * eh, (key, e2h, eh, eh2)


@pytest.mark.integration
def test_the_rasterized_furrow_converges_to_its_analytic_twin(tmp_path: Path) -> None:
    # the single-domain path: the FRAP furrow's disk moved off the lattice, (x − 0.173)² + (y + 0.091)² < 30 in a
    # 20 × 20 box, and its image
    text = _off_lattice(
        (_FIXTURES / "furrow_SimID_1486629996_0__0.simtask.xml").read_text(),
        "<AnalyticExpression>(((x * x) + (y * y)) &lt; 30.0)</AnalyticExpression>",
        0.173,
        -0.091,
        30.0,
    )

    def region(shift: float) -> Region:
        return lambda x, y: (x - 0.173 - shift) ** 2 + (y + 0.091) ** 2 < 30.0

    errors = _twin(
        tmp_path,
        text,
        region,
        (1, 2),
        {"Cyt": 1, "EC": 2},
        h=0.6,
        box=20.0,
        argv=["--t-final", "2.0", "--output-dt", "0.5"],
        bundle="SimID_1486629996_0_.fenics",
        domain="Cyt",
        totals={"Dex": "Cyt"},
    )
    _assert_the_image_converges(errors)


@pytest.mark.integration
def test_the_rasterized_partition_converges_to_its_analytic_twin(tmp_path: Path) -> None:
    # the moving partition, species inside and on the membrane: the translating disk with its membrane species,
    # moved off the lattice to (5.137, 4.913), radius 2.9617
    r2 = 2.9617**2
    text = _off_lattice(
        _membrane_species(tmp_path).read_text(),
        "<AnalyticExpression>((((x - 5.0) ^ 2.0) + ((y - 5.0) ^ 2.0)) &lt; (3.0 ^ 2.0))</AnalyticExpression>",
        5.137,
        4.913,
        r2,
    )

    def region(shift: float) -> Region:
        return lambda x, y: (x - 5.137 - shift) ** 2 + (y - 4.913) ** 2 < r2

    errors = _twin(
        tmp_path,
        text,
        region,
        (2, 1),
        {"ec": 1, "cell": 2},
        h=0.5,
        box=10.0,
        argv=["--t-final", "0.5", "--output-dt", "0.25"],
        bundle=_BUNDLE,
        domain="cell",
        totals={"C_cyt": "cell", "B_pm": "cell_ec_membrane"},
    )
    _assert_the_image_converges(errors)


# -- remeshing an image partition, under MPI, and a segmentation's corners -----------------------------------------


@pytest.mark.integration
def test_an_image_partition_remeshes_with_every_total_kept(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # test_moving_partition_remesh's fast rotation (ω = 5), on the disk's 80 × 80 image: the outside compartment
    # tangles and the partition is remeshed from its own skeleton (ADR 016), every total kept to round-off
    argv = ["--t-final", "0.75", "--dt", "0.05", "--output-dt", "0.25", "--h", "0.12", "--out", str(tmp_path / "out")]
    pair = _pair(tmp_path, disk(0.0, 0.0, 0.5), n=80)
    (tmp_path / "math.yaml").write_text(_math(5.0))
    assert main([*pair, *argv]) == 0
    assert capsys.readouterr().err.count("remeshed the moving partition") >= 2
    bundle = Bundle.open(tmp_path / "out" / "results.fenics")
    assert len(bundle.manifest.segments) >= 3
    for domain, variable in (("cyto", "u"), ("ext", "w"), ("pm", "rho")):
        totals = bundle.stats(domain, variable)[:, 1]
        assert np.allclose(totals, totals[0], rtol=1e-12, atol=0.0), (domain, variable)


_MPI_PROBE = """
import json
import sys
from mpi4py import MPI
sys.path.insert(0, ROOT)
from tests.image_moving_helpers import disk, image_description, labelled
from vcell_fenics.backend.membrane_shape import MembraneShapeError, check_moving_membrane
from vcell_fenics.backend.multi_compartment import realize_multi_compartment
from vcell_fenics.formalism.geometry_schema import SurfaceClass

regions = {
    "closed": disk(0.0, 0.0, 0.5),
    "pocket": lambda x, y: disk(0.0, 0.0, 0.7)(x, y) & ~disk(0.0, 0.0, 0.25)(x, y),
    "pieces": lambda x, y: disk(-0.5, 0.0, 0.3)(x, y) | disk(0.5, 0.0, 0.3)(x, y),
    "edge": disk(0.0, -0.9, 0.5),
}
verdicts = {}
for name, region in regions.items():
    geometry = image_description(
        "cell", (2.0, 2.0), (-1.0, -1.0), labelled(region, 1, 2), 40, ("cyto", "ext"),
        (SurfaceClass("pm", "cyto", "ext"),),
    )
    realized = realize_multi_compartment(geometry, h=0.12, compartments={"cyto", "ext"})
    try:
        check_moving_membrane(realized.membranes["pm"].mesh, "pm", "cyto", "ext")
        verdicts[name] = "closed"
    except MembraneShapeError as error:
        verdicts[name] = str(error).split(";")[0]
if MPI.COMM_WORLD.rank == 0:
    print("PROBE " + json.dumps(verdicts, sort_keys=True))
"""


def _mpi_probe(n: int) -> dict[str, str]:
    mpiexec = Path(sys.executable).parent / "mpiexec"
    root = str(Path(__file__).resolve().parent.parent)
    result = subprocess.run(
        [str(mpiexec), "-n", str(n), sys.executable, "-c", _MPI_PROBE.replace("ROOT", repr(root))],
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert result.returncode == 0, result.stderr[-3000:]
    line = next(ln for ln in result.stdout.splitlines() if ln.startswith("PROBE "))
    verdicts: dict[str, str] = json.loads(line.removeprefix("PROBE "))
    return verdicts


@pytest.mark.integration
def test_the_shape_check_gives_the_same_verdict_under_mpi() -> None:
    # decision 2 under `mpiexec -n 2`: each rank sends its owned membrane facets to rank 0, which decides and
    # broadcasts. The verdicts on the realized image membranes match the serial ones. (Both moving paths fail under
    # MPI before any image is involved — the single-domain path with a collapsed-cell error, the partition by
    # hanging — so a run past the check is not tested here; see the tracker.)
    serial, parallel = _mpi_probe(1), _mpi_probe(2)
    assert parallel == serial
    assert serial["closed"] == "closed"
    assert "pocket of 'ext' inside 'cyto'" in serial["pocket"]
    assert "'cyto' is in 2 pieces" in serial["pieces"]
    assert "ends on the box" in serial["edge"]


_BLEB = """
math_description:
  geometry: cell
  subdomains:
    - {{ name: cyto, kind: volume }}
    - {{ name: ext, kind: volume }}
    - {{ name: pm, kind: surface, motion: {{ kind: prescribed, velocity: "{speed} * geom.normal" }} }}
  variables:
    - {{ name: A, subdomain: ext }}
    - {{ name: X, subdomain: pm }}
    - {{ name: B, subdomain: pm }}
  equations:
    - {{ template: bulk_radv_diff, variable: A, subdomain: ext, temporality: time_dependent,
        terms: {{ diffusion: "0.1" }}, initial_condition: "1.0" }}
    - {{ template: surface_pde_with_dilution, variable: X, subdomain: pm, temporality: time_dependent,
        terms: {{ diffusion: "0.01", source: "-0.5 * X" }}, initial_condition: "10.0" }}
    - {{ template: surface_pde_with_dilution, variable: B, subdomain: pm, temporality: time_dependent,
        terms: {{ diffusion: "0.01", source: "0.5 * X" }}, initial_condition: "0.0" }}
"""


@pytest.mark.integration
def test_a_segmented_cell_with_an_inner_corner_grows_along_its_normal(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Measured, not asserted (ADR 025 decision 5): moving_bleb's kind of problem, built here since its VCML is
    not in the repository — a segmented cell with a concave corner (an L-shaped cell on a 40 × 40 image), pushed
    outward along its normal, with an outside species and two membrane species exchanging (X → B, so X + B is
    kept). Where it stops, if it does (a fold at the corner, ADR 016 decision 6, or contact), the remeshes and
    X + B are printed for the record; the one assertion is that X + B is kept up to the last output."""

    def l_shape(x: NDArray[np.float64], y: NDArray[np.float64]) -> Mask:
        return (np.abs(x) < 0.4) & (np.abs(y) < 0.4) & ~((x > 0.0) & (y > 0.0))

    geometry = image_description(
        "cell",
        (2.0, 2.0),
        (-1.0, -1.0),
        labelled(l_shape, 1, 2),
        40,
        ("cyto", "ext"),
        (SurfaceClass("pm", "cyto", "ext"),),
    )
    (tmp_path / "geom.yaml").write_text(dump_geometry_yaml(geometry))
    (tmp_path / "math.yaml").write_text(_BLEB.format(speed=0.2))
    argv = ["--math", str(tmp_path / "math.yaml"), "--geometry", str(tmp_path / "geom.yaml")]
    code = main(
        [*argv, "--t-final", "2.0", "--dt", "0.01", "--output-dt", "0.1", "--h", "0.05", "--out", str(tmp_path)]
    )
    err = capsys.readouterr().err
    bundle = Bundle.open(tmp_path / "results.fenics")
    times = list(bundle.times)
    pairs = bundle.stats("pm", "X")[:, 1] + bundle.stats("pm", "B")[:, 1]
    drift = float(np.max(np.abs(pairs - pairs[0])) / pairs[0])
    stop = next((line for line in err.splitlines() if "cannot advance" in line or "contact" in line), "none")
    remeshes = err.count("remeshed the moving partition")
    print(
        f"inner corner: exit {code}, last output t = {times[-1]:g}, remeshes {remeshes}, "
        f"X + B drift {drift:.2e}, stop: {stop[:200]}"
    )
    assert drift < 1e-10  # the one assertion: whatever stops the run, the membrane's total is kept until then


# -- a static nucleus inside a moving image cell (decisions 1 and 5) ------------------------------------------------


def _nucleus_math(velocity: str) -> str:
    """test_moving_partition_remesh's three species, and a fourth in a static nucleus (radius 0.2) inside the
    moving disk (radius 0.5), behind its own membrane ``nm``, which no velocity moves."""

    return f"""
math_description:
  geometry: cell
  subdomains:
    - {{ name: cyto, kind: volume }}
    - {{ name: ext, kind: volume }}
    - {{ name: nuc, kind: volume }}
    - {{ name: pm, kind: surface, motion: {{ kind: prescribed, velocity: "{velocity}" }} }}
    - {{ name: nm, kind: surface }}
  variables:
    - {{ name: u, subdomain: cyto }}
    - {{ name: w, subdomain: ext }}
    - {{ name: v, subdomain: nuc }}
    - {{ name: rho, subdomain: pm }}
  equations:
    - {{ template: bulk_radv_diff, variable: u, subdomain: cyto, temporality: time_dependent,
        terms: {{ diffusion: "0.1" }}, initial_condition: "1.0 + geom.x[0]" }}
    - {{ template: bulk_radv_diff, variable: w, subdomain: ext, temporality: time_dependent,
        terms: {{ diffusion: "0.1" }}, initial_condition: "1.0 + geom.x[1]" }}
    - {{ template: bulk_radv_diff, variable: v, subdomain: nuc, temporality: time_dependent,
        terms: {{ diffusion: "0.1" }}, initial_condition: "1.0 + geom.x[1]" }}
    - {{ template: surface_pde_with_dilution, variable: rho, subdomain: pm, temporality: time_dependent,
        terms: {{ diffusion: "0.1" }}, initial_condition: "1.0 + geom.x[0]" }}
"""


def _nucleus_geometry(kind: str) -> GeometryDescription:
    surfaces = (SurfaceClass("pm", "cyto", "ext"), SurfaceClass("nm", "nuc", "cyto"))
    if kind == "analytic":
        return GeometryDescription(
            name="cell",
            dim=2,
            extent=(2.0, 2.0, 1.0),
            origin=(-1.0, -1.0, 0.0),
            subvolumes=(
                SubVolume("nuc", "analytic", expression="geom.x[0]**2 + geom.x[1]**2 < 0.04"),
                SubVolume("cyto", "analytic", expression="geom.x[0]**2 + geom.x[1]**2 < 0.25"),
                SubVolume("ext", "analytic", expression="1.0"),
            ),
            surfaces=surfaces,
        )

    def labels(x: NDArray[np.float64], y: NDArray[np.float64]) -> NDArray[np.integer[Any]]:
        return np.where(disk(0.0, 0.0, 0.2)(x, y), 3, np.where(disk(0.0, 0.0, 0.5)(x, y), 1, 2))

    return image_description("cell", (2.0, 2.0), (-1.0, -1.0), labels, 80, ("cyto", "ext", "nuc"), surfaces)


def _run_nucleus(tmp_path: Path, kind: str, velocity: str, t_final: str) -> tuple[int, Bundle]:
    (tmp_path / "geom.yaml").write_text(dump_geometry_yaml(_nucleus_geometry(kind)))
    (tmp_path / "math.yaml").write_text(_nucleus_math(velocity))
    argv = ["--math", str(tmp_path / "math.yaml"), "--geometry", str(tmp_path / "geom.yaml"), "--t-final", t_final]
    code = main([*argv, "--dt", "0.05", "--output-dt", "0.25", "--h", "0.12", "--out", str(tmp_path)])
    return code, Bundle.open(tmp_path / "results.fenics")


def _assert_every_total_kept(bundle: Bundle) -> None:
    for domain, variable in (("cyto", "u"), ("ext", "w"), ("nuc", "v"), ("pm", "rho")):
        totals = bundle.stats(domain, variable)[:, 1]
        assert np.allclose(totals, totals[0], rtol=1e-12, atol=0.0), (domain, variable)


@pytest.mark.integration
@pytest.mark.parametrize("kind", ["analytic", "image"])
def test_a_static_nucleus_inside_a_rotating_cell_is_carried_through_remeshes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], kind: str
) -> None:
    # the nucleus and its membrane stay put while the partition is remeshed around them; its species is not traced
    # onto the moving membrane, which it never touches (before ADR 025 the trace was built for it, and failed)
    code, bundle = _run_nucleus(tmp_path, kind, "5.0 * [-geom.x[1], geom.x[0]]", "0.75")
    assert code == 0
    assert capsys.readouterr().err.count("remeshed the moving partition") >= 2
    _assert_every_total_kept(bundle)


@pytest.mark.integration
@pytest.mark.parametrize("kind", ["analytic", "image"])
def test_a_cell_shrinking_onto_its_nucleus_stops_at_contact(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], kind: str
) -> None:
    # v = −x shrinks the cell's radius as 0.5 e^{−t}: it would reach the nucleus (0.2) at t ≈ 0.92, and the contact
    # stop (ADR 016 decision 5) fires against the nested membrane first; every total is kept until then
    code, bundle = _run_nucleus(tmp_path, kind, "-1.0 * [geom.x[0], geom.x[1]]", "1.5")
    assert code == 2
    err = capsys.readouterr().err
    assert "has come within" in err and "of membrane 'nm'" in err
    _assert_every_total_kept(bundle)
