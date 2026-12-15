"""Moving boundaries on 3D image geometries (ADR 025, part 2).

A 3D image with its species inside a prescribed front runs on the single-domain ALE path, remeshed by
`remesh_3d.remesh_region_3d` (decision 3 (b)); a 3D image on the moving partition runs since ADR 028 increment 2b,
its SurfaceNets membrane renewed before the run (the refusal of ADR 028 decision 7 lifted). The remesh's transfer is
libsupermesh's projection over the old and new regions' overlap, with the slivers between them corrected on the
boundary layer only (decision 3.2), and under MPI the region is gathered to rank 0 and remeshed there (decision
3.1 (b)). A region thinner than the remesh can carry is refused at t = 0 (decision 2 in 3D).

The document is the repository's 3D furrow (``furrow3d_SimID_516481304``: a ball pinched by an axisymmetric ring,
the species Dex bleached in a central square), its ball moved off the image lattice and rasterized at a chosen voxel
size (`tests/image_moving_helpers.rasterize`)."""

from __future__ import annotations

import re
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from tests.image_moving_helpers import rasterize
from vcell_fenics.cli import main
from vcell_fenics.results import Bundle

_FURROW_3D = Path(__file__).resolve().parent / "fixtures" / "simtask" / "furrow3d_SimID_516481304_0__0.simtask.xml"
_BUNDLE = "SimID_516481304_0_.fenics"
_BALL = "<AnalyticExpression>(((x ^ 2.0) + (y ^ 2.0) + (z ^ 2.0)) &lt; 30.0)</AnalyticExpression>"
_BOX = 20.0  # the furrow's box, (-10, 10)³
# the ball moved off the image lattice in the analytic document and its images alike, so the raster's own voxel
# count is close to the ball's volume (as part 1's twins do in 2D)
_CENTRE = (0.173, -0.091, 0.057)

Labels3D = Callable[[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]], NDArray[np.integer[Any]]]


def _ball(shift: float = 0.0) -> Labels3D:
    cx, cy, cz = _CENTRE

    def labels(x: NDArray[np.float64], y: NDArray[np.float64], z: NDArray[np.float64]) -> NDArray[np.integer[Any]]:
        inside = (x - cx - shift) ** 2 + (y - cy) ** 2 + (z - cz) ** 2 < 30.0
        return np.where(inside, 1, 2)

    return labels


def _analytic_text() -> str:
    text = _FURROW_3D.read_text()
    cx, cy, cz = _CENTRE
    ball = (
        f"<AnalyticExpression>((((x - {cx}) ^ 2.0) + ((y - {cy}) ^ 2.0) + ((z - {cz}) ^ 2.0)) &lt; 30.0)"
        "</AnalyticExpression>"
    )
    assert text.count(_BALL) == 1
    return text.replace(_BALL, ball)


def _image_text(voxel: float, labels: Labels3D | None = None, text: str | None = None) -> str:
    n = round(_BOX / voxel) + 1
    return rasterize(
        text if text is not None else _analytic_text(),
        lambda x, y: np.zeros(x.shape, dtype=np.int64),
        n,
        {"Cyt": 1, "EC": 2},
        labels_3d=labels or _ball(),
    )


def _run(where: Path, text: str, *argv: str) -> int:
    where.mkdir(parents=True, exist_ok=True)
    (where / "task.simtask.xml").write_text(text)
    return main(["--simtask", str(where / "task.simtask.xml"), "--out", str(where), *argv])


def _assert_kept(bundle: Bundle, rtol: float = 1e-12) -> None:
    totals = bundle.stats("Cyt", "Dex")[:, 1]
    assert np.allclose(totals, totals[0], rtol=rtol), totals


# -- the scope (decision 3 (b)) ------------------------------------------------------------------------------------


def test_a_3d_image_front_runs_on_the_single_domain_path(tmp_path: Path) -> None:
    # the furrow's ball as a 21³ image (voxel 1), coarse and short: realized, checked and moved, its species kept
    assert _run(tmp_path, _image_text(1.0), "--h", "2.0", "--t-final", "0.2", "--output-dt", "0.1") == 0
    bundle = Bundle.open(tmp_path / _BUNDLE)
    assert bundle.manifest.status == "completed"
    assert bundle.coords("Cyt", 0).shape[1] == 3
    _assert_kept(bundle)


def _with_membrane_species(text: str) -> str:
    """The furrow with a diffusing membrane species on its moving membrane (VCell's ``Dilution``): the moving
    partition's model."""

    edits = (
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


def test_a_3d_image_on_the_moving_partition_runs_with_its_membrane_renewed_first(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # ADR 028 increment 2b lifts decision 7's refusal: the image's SurfaceNets membrane is remeshed before the run
    # (no species set yet, so no transfer), and the partition then moves with every total kept
    text = _image_text(2.0, text=_with_membrane_species(_analytic_text()))
    assert _run(tmp_path, text, "--h", "2.0", "--t-final", "0.2", "--output-dt", "0.1") == 0
    err = capsys.readouterr().err
    assert "before the run, the moving membrane 'Cyt_EC_membrane' remeshed (before the run" in err, err[-3000:]
    bundle = Bundle.open(tmp_path / _BUNDLE)
    assert bundle.manifest.status == "completed"
    assert {v.name for v in bundle.manifest.variables} >= {"Dex", "B_pm"}
    for variable in bundle.manifest.variables:
        totals = bundle.stats(variable.domain, variable.name)[:, 1]
        assert np.allclose(totals, totals[0], rtol=1e-12), (variable.name, totals)


@pytest.mark.integration
def test_the_image_furrow_on_the_partition_renews_its_membrane_and_stops_by_name(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # ADR 028 decision 8 (increment 2), on an IMAGE skeleton (voxel 1, h = 1): the SurfaceNets membrane renewed before
    # the run (quality 0.31 → 0.76), volume remeshes, then at its first renewal in the run (t ≈ 3.25) the groove is
    # under h and the renewal is refused by name, with a finer h to try; every total kept until then
    text = _image_text(1.0, text=_with_membrane_species(_analytic_text()))
    assert _run(tmp_path, text, "--h", "1.0", "--dt", "0.05", "--t-final", "12", "--output-dt", "1") != 0
    err = capsys.readouterr().err
    assert "before the run, the moving membrane 'Cyt_EC_membrane' remeshed" in err
    stop = re.search(r"MembraneRemeshTooCoarse at t = ([0-9.]+): .*?try h ≤ ([0-9]*\.?[0-9]+)", err)
    assert stop is not None, err[-3000:]
    print(f"the image furrow stopped at t = {stop.group(1)}, suggesting h ≤ {stop.group(2)}")
    assert 2.5 < float(stop.group(1)) < 4.5
    bundle = Bundle.open(tmp_path / _BUNDLE)
    assert bundle.times[-1] >= 3.0
    membrane = bundle.stats("Cyt_EC_membrane", "B_pm")[:, 1]
    assert np.allclose(membrane, membrane[0], rtol=1e-12), membrane
    # Dex drifts by about 1e-11 over three time units between remeshes (each remesh keeps it to round-off, logged):
    # the integration's, not the transfers'; recorded in ADR 028's increment-2b notes
    _assert_kept(bundle, rtol=1e-10)


def test_the_loaders_shared_check_lets_a_3d_image_front_through(tmp_path: Path) -> None:
    # `.vcml` and the SimulationTask share `check_moving_boundary` (#274), which the SimulationTask loader runs: the
    # image refusal left it in part 1, and the runner decides by path, so a 3D image's front passes the loaders
    from vcell_fenics.cli import load_simtask

    task = tmp_path / "image.simtask.xml"
    task.write_text(_image_text(2.0))
    model = load_simtask(task)
    assert model.geometry.dim == 3 and any(sv.type == "image" for sv in model.geometry.subvolumes)


# -- thin features (decision 2 in 3D) ------------------------------------------------------------------------------


def _plate(half: float) -> Labels3D:
    """The ball with a thin plate, 2·``half`` thick, through its equator out to radius 8."""

    cx, cy, cz = _CENTRE

    def labels(x: NDArray[np.float64], y: NDArray[np.float64], z: NDArray[np.float64]) -> NDArray[np.integer[Any]]:
        ball = (x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2 < 30.0
        plate = (np.abs(y - cy) < half) & ((x - cx) ** 2 + (z - cz) ** 2 < 64.0)
        return np.where(ball | plate, 1, 2)

    return labels


def test_a_thin_segmented_process_is_refused_at_the_start(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # a plate 0.6 thick in a voxel-0.25 image survives the realization at h = 1 about 0.41 thick: under the h the 3D
    # remesh needs, so refused before the front moves, naming the image's feature and the h that would carry it
    # (the remesh's own PinchOffError would stop it at the first remesh, as "a neck closing")
    assert _run(tmp_path, _image_text(0.25, _plate(0.3)), "--h", "1.0", "--t-final", "0.2", "--output-dt", "0.1") == 2
    err = capsys.readouterr().err
    assert "an image's thin feature" in err and "A mesh size h ≤" in err
    assert re.search(r"is 0\.\d+ thick near", err)


def test_a_thin_analytic_region_is_refused_at_the_start(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    plate = (
        "<AnalyticExpression>((((x ^ 2.0) + (y ^ 2.0) + (z ^ 2.0)) &lt; 30.0) || ((abs(y) &lt; 0.3) &amp;&amp; "
        "(((x ^ 2.0) + (z ^ 2.0)) &lt; 64.0)))</AnalyticExpression>"
    )
    text = _FURROW_3D.read_text().replace(_BALL, plate)
    assert _run(tmp_path, text, "--h", "1.0", "--t-final", "0.2", "--output-dt", "0.1") == 2
    err = capsys.readouterr().err
    assert "the region is 0.6 thick" in err and "image" not in err.split("RunError:")[-1]


# -- the transfer through a run (decision 3.2) --------------------------------------------------------------------


def _transfer_lines(err: str) -> list[tuple[float, str, float, float]]:
    """Each remesh's logged transfer: (the slivers' share of the total, how it was put back, the largest node change
    relative to the field's maximum, the largest increment relative to the field around its node)."""

    found = re.findall(
        r"the slivers held up to ([0-9.e+-]+) of the total, put back ([a-z ,]+) \(largest node change ([0-9.e+-]+)"
        r".*?largest increment ([0-9.e+-]+) of the field around it",
        err,
    )
    return [(float(a), b, float(c), float(d)) for a, b, c, d in found]


@pytest.mark.integration
def test_forced_remeshes_keep_every_total_and_correct_only_slivers(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Remeshes forced every third step (the driver's sliver check made to fire, since an image mesh's size-ratio
    trigger is set by cells far from the furrow): each transfer's slivers hold the old-only mass (the consistent
    projection's raw total is the overlap's mass exactly), which the local correction puts back at the nearest
    boundary nodes (no factor), and every total is kept to round-off through all of them, analytic and image.
    Measured (h = 1, to t = 1): slivers 1.55e-3, 4.7e-4, 1.06e-3 (analytic) and 2.31e-3, 1.07e-3, 1.06e-3
    (voxel-0.5 image); the bound, 1.5 times the largest, fails if the slivers' mass doubles. The largest node change
    is recorded."""

    import vcell_fenics.backend.ale as ale

    for tag, text in (("analytic", _analytic_text()), ("image", _image_text(0.5))):
        calls = iter(range(10_000))
        monkeypatch.setattr(ale, "_slivered", lambda state, calls=calls: next(calls) % 3 == 2)
        assert _run(tmp_path / tag, text, "--h", "1.0", "--t-final", "1.0", "--output-dt", "0.5") == 0
        lines = _transfer_lines(capsys.readouterr().err)
        with capsys.disabled():
            print(tag, "remeshes", len(lines), [(f"{u:.2e}", how, f"{c:.2e}", f"{i:.2e}") for u, how, c, i in lines])
        assert len(lines) >= 3, lines
        assert all(u <= 3.5e-3 for u, _, _, _ in lines), lines
        assert all(how == "local" for _, how, _, _ in lines), lines  # the layer factor is only a fallback
        assert all(i <= 0.25 for _, _, _, i in lines), lines  # no receiving node raised by over a quarter
        _assert_kept(Bundle.open(tmp_path / tag / _BUNDLE))


# -- the rasterized twin (decision 5) -----------------------------------------------------------------------------


def _field_l2(reference: Bundle, other: Bundle, row: int) -> float:
    from scipy.interpolate import LinearNDInterpolator

    xa, fa = reference.coords("Cyt", row), reference.field("Cyt", "Dex", row)
    values = LinearNDInterpolator(other.coords("Cyt", row), other.field("Cyt", "Dex", row))(xa)
    inside = np.isfinite(values)
    diff, fa = values[inside] - fa[inside], fa[inside]
    return float(np.sqrt(np.mean(diff**2)) / np.sqrt(np.mean(fa**2)))


def _waist(bundle: Bundle, row: int) -> float:
    from tests.test_moving_boundary_run import _waist_3d

    return float(_waist_3d(bundle, row))


@pytest.mark.integration
def test_the_rasterized_3d_furrow_converges_to_its_analytic_twin(tmp_path: Path) -> None:
    """The 3D twin (ADR 025 decision 5, 3D): the furrow's ball and its images at voxel sizes 2h, h and h/2, at
    h = 1 to t = 2 (past the first remesh, t ≈ 1), against the analytic run; then the analytic run at h/2, and an
    image shifted by half a voxel in x (the negative control). Asserted: the centroid within a fifth of a voxel at
    every voxel size (the shifted image fails it), the volume's difference falling from 2h to h and not growing to
    h/2, and every total kept. Recorded, not asserted (as in 2D): the bound by the analytic run's own h → h/2 change;
    the waist and the field's L2 difference at the last output."""

    h, argv = 1.0, ["--t-final", "2.0", "--output-dt", "0.5"]

    def run(tag: str, text: str, mesh_h: float) -> Bundle:
        assert _run(tmp_path / tag, text, "--h", str(mesh_h), *argv) == 0
        bundle = Bundle.open(tmp_path / tag / _BUNDLE)
        _assert_kept(bundle)
        return bundle

    reference = run("analytic", _analytic_text(), h)
    cases = [(run(f"image_{v}", _image_text(v), h), v) for v in (2 * h, h, h / 2)]
    cases.append((run("analytic_fine", _analytic_text(), h / 2), h / 2))
    cases.append((run("shifted", _image_text(h, _ball(0.5 * h)), h), h))

    def measures(b: Bundle) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        stats = b.stats("Cyt", "Dex")
        centroid = b.centroid("Cyt")
        assert centroid is not None
        return stats[:, 1] / stats[:, 0], np.asarray(centroid, dtype=np.float64)

    volume_ref, centroid_ref = measures(reference)
    last = len(reference.times) - 1
    volume, centroid, l2, waist = [], [], [], []
    for b, voxel in cases:
        v, c = measures(b)
        volume.append(float(np.max(np.abs(v - volume_ref)) / np.max(volume_ref)))
        centroid.append(float(np.max(np.linalg.norm(c - centroid_ref, axis=1))) / voxel)
        l2.append(_field_l2(reference, b, last))
        waist.append(abs(_waist(b, last) - _waist(reference, last)))
    print(
        "3D twin (2h, h, h/2, analytic h/2, shifted):",
        {
            "volume": [f"{e:.3g}" for e in volume],
            "centroid/voxel": [f"{e:.3g}" for e in centroid],
            "L2 Dex": [f"{e:.3g}" for e in l2],
            "waist": [f"{e:.3g}" for e in waist],
        },
    )
    assert max(centroid[:3]) < 0.2, centroid
    assert centroid[4] > 0.2, centroid  # the negative control: a half-voxel shift is caught
    assert volume[1] < volume[0] / 1.4 and volume[2] <= 1.05 * volume[1], volume


# -- MPI (decision 3.1 (b)) ----------------------------------------------------------------------------------------


def _split_probe(task: Path, h: float) -> str:
    """Under ``mpiexec -n 2``: whether the realized region is split across both ranks (each owns cells)."""

    code = (
        "from mpi4py import MPI\n"
        "from vcell_fenics.cli import load_simtask\n"
        "from vcell_fenics.backend.realize import realize\n"
        f"model = load_simtask(__import__('pathlib').Path({str(task)!r}))\n"
        f"mesh = realize(model.geometry, h={h}, comm=MPI.COMM_WORLD).mesh_of('Cyt')\n"
        "owned = mesh.topology.index_map(3).size_local\n"
        "both = MPI.COMM_WORLD.allreduce(1 if owned > 0 else 0, op=MPI.SUM)\n"
        "if MPI.COMM_WORLD.rank == 0: print('SPLIT', both)\n"
    )
    mpiexec = Path(sys.executable).parent / "mpiexec"
    result = subprocess.run(
        [str(mpiexec), "-n", "2", sys.executable, "-c", code], capture_output=True, text=True, timeout=900
    )
    assert result.returncode == 0, result.stderr[-3000:]
    return result.stdout


@pytest.mark.integration
@pytest.mark.parametrize("kind", ["analytic", "image"])
def test_the_3d_furrow_remeshes_on_rank_0_under_mpi(tmp_path: Path, kind: str) -> None:
    """The 3D furrow on two ranks through its first remesh, gathered to rank 0 (decision 3.1 (b)), against the serial
    run: the region is split across both ranks, every total is kept, and the fields agree node by node at the output
    before the first remesh and after it: the region is gathered in a canonical order (its nodes' input indices), so
    the rank-0 remesh builds the same mesh as the serial run's, and the gathered transfer gives the same field."""

    text = _analytic_text() if kind == "analytic" else _image_text(1.0)
    task = tmp_path / "task.simtask.xml"
    task.write_text(text)
    assert "SPLIT 2" in _split_probe(task, 1.0)
    argv = ["--h", "1.0", "--t-final", "1.5", "--output-dt", "0.5"]
    serial, parallel = tmp_path / "serial", tmp_path / "parallel"
    assert main(["--simtask", str(task), "--out", str(serial), *argv]) == 0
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
            *argv,
        ],
        capture_output=True,
        text=True,
        timeout=1800,
    )
    assert result.returncode == 0, result.stderr[-3000:]
    assert "transfer (libsupermesh" in result.stderr  # the remesh happened, on rank 0
    one, two = Bundle.open(serial / _BUNDLE), Bundle.open(parallel / _BUNDLE)
    assert list(two.times) == list(one.times)
    _assert_kept(two)
    assert np.allclose(two.stats("Cyt", "Dex")[:, 1], one.stats("Cyt", "Dex")[:, 1], rtol=1e-10)
    errors = [_field_l2(one, two, row) for row in range(len(one.times))]
    print(kind, "two ranks against one, field L2 by output:", [f"{e:.2e}" for e in errors])
    assert max(errors) < 1e-10  # the same solve, distributed, through the same remesh (measured ≈ 2e-15)
