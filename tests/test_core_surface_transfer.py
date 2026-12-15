"""The conservative membrane transfer (`core/surface_transfer.py`, ADR 028 A6, increment 2a): the total kept to
round-off on smooth, creased and folded surfaces; second order on smooth ones; the area ratio and the local
concentration it reports for ADR 028's stops; the groove of A6 reproduced."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from tests.surface_membranes import fibonacci_at, furrow_membrane, l2_error
from vcell_fenics.core.surface_remesh import remesh_surface
from vcell_fenics.core.surface_transfer import SurfaceTransfer, SurfaceTransferError

ROTATION = Rotation.from_euler("xyz", [0.3, 0.7, 1.1])


def smooth(x: np.ndarray) -> np.ndarray:
    return np.asarray(1.0 + 0.5 * x[:, 0] + np.sin(2.0 * x[:, 1]) * np.cos(1.5 * x[:, 2]))


def furrow_field(x: np.ndarray) -> np.ndarray:
    """A6's smooth field for the furrow."""
    return np.asarray(2.0 + 0.2 * x[:, 0] + np.sin(0.5 * x[:, 1]) * np.cos(0.4 * x[:, 2]))


def _pair(h: float, axes: tuple[float, float, float]) -> tuple[np.ndarray, ...]:
    """Two unrelated triangulations of the same smooth surface (spike S5's: Fibonacci hulls, the new one rotated with
    13 % more points)."""
    xo, to = fibonacci_at(h, axes)
    xn, tn = fibonacci_at(h, axes, factor=1.13, rotation=ROTATION)
    return xo, to, xn, tn


def _relative_total_change(st: SurfaceTransfer, c_old: np.ndarray, c_new: np.ndarray) -> float:
    before, after = st.totals(c_old, c_new)
    return abs(after - before) / abs(before)


@pytest.mark.parametrize("axes", [(1.0, 1.0, 1.0), (1.0, 0.7, 0.5)], ids=["sphere", "ellipsoid"])
def test_smooth_surfaces_conserve_and_converge_at_second_order(axes: tuple[float, float, float]) -> None:
    """Spike S5 measured the conservative error 1.15–1.21× the interpolant's on the sphere, 1.6–1.7× on the
    ellipsoid, falling as h², with A_new/A_old − 1 and a constant's spread O(h²)."""
    errors, interpolant, local, area = [], [], [], []
    for h in (0.2, 0.1, 0.05):
        xo, to, xn, tn = _pair(h, axes)
        st = SurfaceTransfer(xo, to, xn, tn, gap=2 * h)
        c_old = smooth(xo)
        for variant in ("conservative", "lumped"):
            c_new = st.project(c_old, variant=variant)
            assert _relative_total_change(st, c_old, c_new) < 2e-15
        c = st.project(c_old)
        errors.append(l2_error(xn, tn, c, smooth))
        interpolant.append(l2_error(xn, tn, smooth(xn), smooth))
        local.append(st.local_concentration)
        area.append(abs(st.area_ratio - 1.0))
        assert len(st.uncovered) == 0
        assert st.coverage_old.min() > 1.0 - 1e-9 and st.coverage_old.max() < 1.0 + 1e-9
    ratio = np.asarray(errors) / np.asarray(interpolant)
    assert ratio.max() < (1.3 if axes == (1.0, 1.0, 1.0) else 1.9)
    rates = np.log2(np.asarray(errors[:-1]) / np.asarray(errors[1:]))
    assert rates.min() > 1.8
    assert local[0] / local[1] > 2.5 and local[1] / local[2] > 2.5  # O(h²): about 4 per halving
    assert area[0] / area[1] > 3.5 and area[1] / area[2] > 3.5


def test_through_the_remesher_second_order_and_conservative() -> None:
    """The sphere remeshed by `remesh_surface` (its vertices on the old chords, offset to keep the volume), the field
    carried across: conservative to round-off, the error O(h²)."""
    errors = []
    for h in (0.2, 0.1, 0.05):
        xo, to = fibonacci_at(h, rotation=ROTATION)
        r = remesh_surface(xo, to, h)
        st = SurfaceTransfer(xo, to, r.points, r.triangles, gap=h)
        c_old = smooth(xo)
        c = st.project(c_old)
        assert _relative_total_change(st, c_old, c) < 2e-15
        errors.append(l2_error(r.points, r.triangles, c, smooth))
    rates = np.log2(np.asarray(errors[:-1]) / np.asarray(errors[1:]))
    assert rates.min() > 1.8


@pytest.mark.parametrize(("h", "t_end"), [(0.5, 1.4), (0.5, 4.0), (0.5, 6.0), (1.0, 3.0)])
def test_creased_and_folded_furrow_conserves(h: float, t_end: float) -> None:
    """The furrow's membrane, creased (t = 1.4: cos −0.20 between neighbours), folded and necked (t = 4, 6:
    cos −0.78, −0.87), remeshed by (c2) and transferred: every variant but the consistent one keeps the total."""
    xo, to = furrow_membrane(h, t_end)
    r = remesh_surface(xo, to, h)
    st = SurfaceTransfer(xo, to, r.points, r.triangles, gap=h)
    c_old = furrow_field(xo)
    for variant in ("conservative", "lumped"):
        assert _relative_total_change(st, c_old, st.project(c_old, variant=variant)) < 2e-15
    lumped = st.project(c_old, variant="lumped")
    assert lumped.min() >= 0.0
    consistent = st.project(np.ones(len(xo)), variant="consistent")
    assert np.abs(consistent - 1.0).max() < 1e-12  # keeps constants, not the total
    assert st.area_ratio == pytest.approx(r.area_ratio, rel=1e-14)


def test_groove_reproduces_a6() -> None:
    """A6's groove (CSG, h = 0.5, t = 1.4, adapted (c2)): the spike measured max w/m 1.232 and a constant's image in
    [0.92, 1.38] (both before the volume restore), A_new/A_old − 1 = −0.51 % after it."""
    h = 0.5
    xo, to = furrow_membrane(h, 1.4)
    r = remesh_surface(xo, to, h)
    st = SurfaceTransfer(xo, to, r.points, r.triangles, gap=h)
    assert 0.15 < st.local_concentration < 0.35  # measured 0.227
    assert 0.2 < st.constant_deviation < 0.5  # measured 0.351 (image range [0.910, 1.351])
    assert st.ratio_range[1] - 1.0 == pytest.approx(st.local_concentration)
    assert -1e-2 < st.area_ratio - 1.0 < 0.0  # measured −0.53 %: inside A6's global bound
    assert len(st.uncovered) == 0
    one = st.constant_image
    assert _relative_total_change(st, np.ones(len(xo)), one) < 2e-15


def test_uncovered_nodes_take_no_mass() -> None:
    """With ``gap`` far too small most new triangles are not projected onto their old ones: old triangles nothing
    covers send their share to the nearest new node, new nodes nothing reaches are reported, and every conservative
    variant still keeps the total."""
    xo, to, xn, tn = _pair(0.1, (1.0, 1.0, 1.0))
    st = SurfaceTransfer(xo, to, xn, tn, gap=1e-4)
    c_old = smooth(xo) + 1.0
    assert st.coverage_old.min() < 0.5 and len(st.uncovered) > 0
    for variant in ("conservative", "lumped"):
        assert _relative_total_change(st, c_old, st.project(c_old, variant=variant)) < 2e-15
    assert st.project(c_old, variant="lumped").min() >= 0.0


def test_bad_input_is_named() -> None:
    xo, to, xn, tn = _pair(0.3, (1.0, 1.0, 1.0))
    st = SurfaceTransfer(xo, to, xn, tn, gap=0.3)
    with pytest.raises(SurfaceTransferError, match="old points"):
        st.project(np.ones(len(xo) + 1))
    with pytest.raises(SurfaceTransferError, match="unknown"):
        st.project(np.ones(len(xo)), variant="nearest")  # type: ignore[arg-type]


def _spheres(h: float, factor: float, rotation: Rotation | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Three sheets 0.08 and 0.07 apart: a sphere r = 1 (outward), a cavity r = 0.92 (inward) and a nested ball
    r = 0.85 (outward, the same facing as the outer sheet); each vertex's sheet."""
    xs: list[np.ndarray] = []
    ts: list[np.ndarray] = []
    sheet: list[np.ndarray] = []
    for k, (radius, inward) in enumerate(((1.0, False), (0.92, True), (0.85, False))):
        x, t = fibonacci_at(h, factor=factor, rotation=rotation)
        t = t[:, ::-1] if inward else t
        ts.append(t + int(sum(len(v) for v in xs)))
        xs.append(radius * x)
        sheet.append(np.full(len(x), k))
    return np.vstack(xs), np.vstack(ts), np.concatenate(sheet)


def test_no_mass_onto_another_membrane() -> None:
    """The review's case (2026-12-15): with gap = h = 0.2, a field on the outer sheet only sent half its mass to the
    nested ball 0.15 away (same facing, all corners within gap of the old plane). Now nothing leaves the outer sheet."""
    xo, to, sheet_o = _spheres(0.2, 1.0, None)
    xn, tn, sheet_n = _spheres(0.2, 1.13, ROTATION)
    st = SurfaceTransfer(xo, to, xn, tn, gap=0.2)
    c_old = (sheet_o == 0).astype(float)
    for variant in ("conservative", "lumped"):
        c = st.project(c_old, variant=variant)
        mass = st.lumped_new * c
        assert _relative_total_change(st, c_old, c) < 2e-15
        assert abs(mass[sheet_n != 0].sum()) < 1e-12 * mass.sum()


def test_thin_lamella_keeps_its_sides() -> None:
    """A flattened ellipsoid 0.08 thick (a lamellipodium; thinner than gap = h = 0.2): a field on the upper face
    stays on the upper face (the lower face faces the other way)."""
    axes = (1.0, 1.0, 0.04)
    xo, to = fibonacci_at(0.1, axes)
    xn, tn = fibonacci_at(0.1, axes, factor=1.13, rotation=Rotation.from_euler("z", 0.7))
    st = SurfaceTransfer(xo, to, xn, tn, gap=0.2)
    c_old = (xo[:, 2] > 0.01).astype(float)
    c = st.project(c_old, variant="lumped")
    mass = st.lumped_new * c
    assert _relative_total_change(st, c_old, c) < 2e-15
    assert mass[xn[:, 2] < -0.01].sum() < 1e-12 * mass.sum()


def test_nearest_layer_alone_keeps_a_stacked_sheet_out(monkeypatch: pytest.MonkeyPatch) -> None:
    """A same-facing sheet of the *same* membrane stacked 0.15 across (a fold over itself): the component rule cannot
    tell it apart, so it is switched off here, and the nearest-layer rule alone keeps the mass on its sheet."""
    import vcell_fenics.core.surface_transfer as module

    monkeypatch.setattr(
        module, "_components", lambda xo, to, xn, tn: (np.zeros(len(to), np.int64), np.zeros(len(tn), np.int64))
    )
    xo, to, sheet_o = _spheres(0.2, 1.0, None)
    xn, tn, sheet_n = _spheres(0.2, 1.13, ROTATION)
    st = SurfaceTransfer(xo, to, xn, tn, gap=0.2)
    c_old = (sheet_o == 0).astype(float)
    mass = st.lumped_new * st.project(c_old)
    assert abs(mass[sheet_n != 0].sum()) < 1e-12 * mass.sum()
