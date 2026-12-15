"""ADR 028 A6's groove convergence study, the input to τ (increment 2a; an `integration` test, about two minutes).

One front state, the 3D furrow's sphere moved by its ring velocity to t = 1.4 and to t = 4 (the groove 0.5 wide,
creased), realized at h and remeshed by adapted (c2) at the same h (as A6 sets the study: each level moves a
*different* discretisation of the sphere, so the old surface's resolution of the groove and the remesh's h both
change with h; the measures converge in both together), for h = 0.5, 0.25, 0.125 (A6's levels) and 0.0625
(added: the asymptotic rate shows only there). Per level: ``max |c_const − 1|`` (a constant's image under the
conservative transfer), ``max |w_j/m_j − 1|``, ``A_new/A_old − 1`` and the relative L2 error of A6's smooth field for
the conservative and consistent variants. A6 expected O(h²) (about 4× per halving) once h resolves the groove.

**Measured (2026-12-15, this code; the numbers are asserted loosely below and recorded in ADR 028's implementation
notes):**

- t = 1.4: max|w/m − 1| 0.227, 0.181, 0.079, 0.022 (rates 0.33, 1.20, 1.84); max|c_const − 1| 0.351, 0.265, 0.128, 0.036
  (0.41, 1.05, 1.83); A − 1 −5.3e-3, −2.3e-3, −6.1e-4, −2.2e-4; L2 conservative 2.2e-2, 1.3e-2, 3.7e-3, 1.2e-3.
- t = 4: max|w/m − 1| 0.703, 0.503, 0.278, 0.110 (0.48, 0.85, 1.34); max|c_const − 1| 1.257, 0.922, 0.479, 0.181
  (0.45, 0.95, 1.41); A − 1 −1.3e-2, −4.6e-3, −1.5e-3, −4.0e-4; L2 conservative 5.4e-2, 2.6e-2, 1.0e-2, 2.8e-3.
- So the local concentration **does converge**, but is pre-asymptotic at A6's levels: about first order from
  h = 0.25 to 0.125, second order only from 0.125 to 0.0625 at t = 1.4, and not yet second order at t = 4 (the groove
  narrows and its bottom sharpens as the furrow pinches). Outside the groove (|y| ≥ 1) it is O(h²) throughout
  (0.052, 0.012, 0.003 at t = 1.4).

The reproduction of A6's own membrane (the CSG realization of the furrow task at h = 0.5, as spike S5 built it) is the
second test.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest
from mpi4py import MPI

from tests.surface_membranes import FURROW_CENTRE, furrow_membrane, l2_error, moved
from vcell_fenics.backend.multi_compartment import realize_multi_compartment
from vcell_fenics.backend.partition_remesh_3d import gather_partition, skeleton
from vcell_fenics.cli import load_simtask
from vcell_fenics.core.surface_remesh import enclosed_volume, remesh_surface
from vcell_fenics.core.surface_transfer import SurfaceTransfer

pytestmark = pytest.mark.integration

FIXTURE = Path(__file__).parent / "fixtures" / "simtask" / "furrow3d_SimID_516481304_0__0.simtask.xml"


def field(x: np.ndarray) -> np.ndarray:
    return np.asarray(2.0 + 0.2 * x[:, 0] + np.sin(0.5 * x[:, 1]) * np.cos(0.4 * x[:, 2]))


def _level(h: float, t_end: float) -> dict[str, float]:
    xo, to = furrow_membrane(h, t_end)
    r = remesh_surface(xo, to, h)
    st = SurfaceTransfer(xo, to, r.points, r.triangles, gap=h)
    c_old = field(xo)
    conservative = st.project(c_old)
    consistent = st.project(c_old, variant="consistent")
    before, after = st.totals(c_old, conservative)
    area = float(st.lumped_new.sum())
    scale = 2.0 * np.sqrt(area)  # relative to the field's mean, 2
    return {
        "const": st.constant_deviation,
        "local": st.local_concentration,
        "area": st.area_ratio - 1.0,
        "l2_conservative": l2_error(r.points, r.triangles, conservative, field) / scale,
        "l2_consistent": l2_error(r.points, r.triangles, consistent, field) / scale,
        "l2_interpolant": l2_error(r.points, r.triangles, field(r.points), field) / scale,
        "total": abs(after - before) / abs(before),
    }


@pytest.mark.parametrize("t_end", [1.4, 4.0])
def test_groove_convergence(t_end: float) -> None:
    levels = (0.5, 0.25, 0.125, 0.0625)
    rows = [_level(h, t_end) for h in levels]
    for h, row in zip(levels, rows, strict=True):
        print(f"t = {t_end} h = {h}: " + ", ".join(f"{k} {v:.3e}" for k, v in row.items()))
        assert row["total"] < 2e-15
    for key in ("const", "local", "l2_conservative"):
        values = np.asarray([row[key] for row in rows])
        rates = np.log2(values[:-1] / values[1:])
        print(f"t = {t_end} {key} rates {np.round(rates, 2).tolist()}")
        assert (np.diff(values) < 0.0).all()  # falls at every halving
        assert rates[-1] > 1.0  # and faster than first order at the finest pair
    if t_end == 1.4:
        assert np.log2(rows[2]["local"] / rows[3]["local"]) > 1.6  # second order once h = 0.125 resolves the groove
    assert all(abs(row["area"]) < 1e-2 for row in rows[1:])  # A6's global bound holds from h = 0.25


def test_a6_membrane_reproduced() -> None:
    """Spike S5's membrane exactly: the furrow task's CSG realization at h = 0.5, moved to t = 1.4. The spike's
    adapted (c2) measured A_new/A_old − 1 = −0.59 % (−0.51 % after the volume restore), max w/m 1.232, a constant's
    image [0.92, 1.38] before the restore (`spike/028/out/s5_furrow_early.log`)."""
    ball = "<AnalyticExpression>(((x ^ 2.0) + (y ^ 2.0) + (z ^ 2.0)) &lt; 30.0)</AnalyticExpression>"
    cx, cy, cz = FURROW_CENTRE
    shifted = (
        f"<AnalyticExpression>((((x - {cx}) ^ 2.0) + ((y - {cy}) ^ 2.0) + ((z - {cz}) ^ 2.0)) &lt; 30.0)"
        "</AnalyticExpression>"
    )
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "furrow.simtask.xml"
        path.write_text(FIXTURE.read_text().replace(ball, shifted))
        geometry = realize_multi_compartment(load_simtask(path).geometry, h=0.5, comm=MPI.COMM_SELF)
    x, cells, region = gather_partition(geometry)
    boundary = skeleton(x, cells, region)
    inner = (boundary.pairs >= 0).all(axis=1)
    tri = boundary.elements[inner].copy()
    swap = boundary.pairs[inner, 0] > boundary.pairs[inner, 1]
    tri[swap] = tri[swap][:, ::-1]
    used, local = np.unique(tri, return_inverse=True)
    xo, to = boundary.points[used].copy(), local.reshape(-1, 3).astype(np.int64)
    if enclosed_volume(xo, to) < 0.0:
        to = to[:, ::-1].copy()
    assert len(xo) == 1431  # the spike's membrane
    xo = moved(xo, 1.4)
    r = remesh_surface(xo, to, 0.5)
    st = SurfaceTransfer(xo, to, r.points, r.triangles, gap=0.5)
    unrestored = SurfaceTransfer(xo, to, r.on_old, r.triangles, gap=0.5)
    print(f"A6 membrane: {len(r.points)} vertices (spike 3217)")
    print(
        f"  quality {r.quality_old:.3f} -> {r.quality_new:.3f} (spike 0.423); offset {r.offset / 0.5:.2e} h (4.16e-3)"
    )
    print(
        f"  A - 1 before the restore {unrestored.area_ratio - 1:+.2e} (spike -5.90e-3), after {r.area_ratio - 1:+.2e}"
    )
    print(f"  before the restore: w/m {unrestored.ratio_range} (spike [0.989, 1.232])")
    image = unrestored.constant_image
    print(f"  before the restore: constant [{image.min():.4f}, {image.max():.4f}] (spike [0.9216, 1.3775])")
    print(f"  after the restore: local {st.local_concentration:.3f}, constant deviation {st.constant_deviation:.3f}")
    assert -1e-2 < r.area_ratio - 1.0 < 0.0
    assert unrestored.local_concentration < 0.35 and st.local_concentration < 0.35
    assert r.quality_new > 0.4
