"""A fixed 2D image geometry solved end to end through the CLI (verification matrix row 6; the 3D one is
`test_image_run.py`, the 2D realization alone `test_realize_image.py`).

The model is `test_multi_compartment.py`'s three-pool exchange: ``n`` in a nucleus (r = 0.3) ⇌ ``c`` in a
cytosol (r = 0.7) ⇌ ``e`` outside, by permeability fluxes across both membranes, closed at the box. Its
geometry is a segmented image of the nested disks (VCell's vertex-centred lattice, `image_moving_helpers`),
realized as a smoothed label field, SurfaceNets boundaries and Netgen (ADR 012), and solved by the
multi-compartment method of lines. The **rasterized twin** compares it with the same model on the analytic
disks at the same h: the per-species totals at t = 1 approach the analytic run's as the voxels shrink."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from tests.image_moving_helpers import image_description
from tests.test_multi_compartment import _exchange, _nested
from vcell_fenics.cli import main
from vcell_fenics.formalism.dumper import dump_yaml
from vcell_fenics.formalism.geometry_io import dump_geometry_yaml
from vcell_fenics.formalism.geometry_schema import GeometryDescription
from vcell_fenics.results import Bundle

_SPECIES = (("nuc", "n"), ("cyt", "c"), ("ec", "e"))


def _labels(x: NDArray[np.float64], y: NDArray[np.float64]) -> NDArray[np.int_]:
    r2 = x * x + y * y
    return np.where(r2 < 0.09, 1, np.where(r2 < 0.49, 2, 3))


def _image(n: int) -> GeometryDescription:
    """The nested disks as an ``n × n`` image over the 2 × 2 box (voxel size 2 / (n − 1))."""

    return image_description("cell", (2.0, 2.0), (-1.0, -1.0), _labels, n, ("nuc", "cyt", "ec"), _nested().surfaces)


def _run(tmp_path: Path, name: str, geometry: GeometryDescription, h: float) -> Bundle:
    (tmp_path / "math.yaml").write_text(dump_yaml(_exchange(1.0)))
    (tmp_path / f"{name}.yaml").write_text(dump_geometry_yaml(geometry))
    argv = ["--math", str(tmp_path / "math.yaml"), "--geometry", str(tmp_path / f"{name}.yaml")]
    argv += ["--t-final", "1.0", "--output-dt", "0.5", "--h", str(h), "--out", str(tmp_path / name)]
    assert main(argv) == 0
    summary = json.loads((tmp_path / name / "results.fenics" / "provenance" / "summary.json").read_text())
    assert summary["run"]["backend"] == "multi_compartment"
    return Bundle.open(tmp_path / name / "results.fenics")


def _totals(bundle: Bundle) -> dict[str, NDArray[np.float64]]:
    return {v: bundle.stats(domain, v)[:, 1] for domain, v in _SPECIES}


def test_a_2d_image_geometry_model_runs_end_to_end(tmp_path: Path) -> None:
    bundle = _run(tmp_path, "image", _image(81), 0.06)
    assert bundle.manifest.status == "completed"
    stats = {v: bundle.stats(domain, v) for domain, v in _SPECIES}
    # the realized compartments, from the image (voxel 0.025): within 5 % of the disks' areas (measured 3.7 %,
    # 0.15 %, 0.35 %; the smoothing shrinks the small nucleus most)
    areas = {v: float(s[0, 1] / s[0, 0]) for v, s in stats.items() if s[0, 0] != 0.0}
    assert areas["n"] == pytest.approx(np.pi * 0.09, rel=0.05)
    assert areas["c"] == pytest.approx(np.pi * (0.49 - 0.09), rel=0.05)
    totals = _totals(bundle)
    kept = np.sum(list(totals.values()), axis=0)
    assert np.allclose(kept, kept[0], rtol=1e-12, atol=0.0)  # measured 1.9e-15
    assert totals["e"][0] == 0.0 and totals["e"][-1] > 0.25 * kept[0]  # it crossed both membranes


@pytest.mark.integration
def test_a_2d_image_model_approaches_its_analytic_twin_as_the_voxels_shrink(tmp_path: Path) -> None:
    h = 0.04
    analytic = _totals(_run(tmp_path, "analytic", _nested(), h))
    gaps = []
    for n in (41, 81, 161):  # voxels 0.05, 0.025, 0.0125
        image = _totals(_run(tmp_path, f"image{n}", _image(n), h))
        kept = np.sum(list(image.values()), axis=0)
        assert np.allclose(kept, kept[0], rtol=1e-12, atol=0.0), n
        gaps.append(max(abs(float(image[v][-1] / analytic[v][-1]) - 1.0) for v in analytic))
    print("largest per-species total's gap to the analytic run at t = 1, voxels 0.05, 0.025, 0.0125:", gaps)
    # measured 7.9 %, 5.2 %, 1.4 % (the nucleus each time: its realized area is 5.6 %, 3.7 %, 0.8 % short)
    assert gaps[0] > gaps[1] > gaps[2]
    assert gaps[2] < 0.03
