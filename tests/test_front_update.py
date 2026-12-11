"""ADR 026: the front law's kind, the entropy corner rule and the non-overshooting slide, on polygons (no FEM)."""

from __future__ import annotations

import numpy as np
import pytest

from vcell_fenics.backend.discrete import _arc_fractions, _slid_to_fractions
from vcell_fenics.backend.front_update import (
    FrontLaw,
    entropy_corner,
    front_law,
    ordered_loop,
    slide_akima,
    slide_pchip,
)

V = frozenset({"v"})


def circle(n: int, r: float = 1.0) -> np.ndarray:
    th = 2.0 * np.pi * np.arange(n) / n
    return np.column_stack([r * np.cos(th), r * np.sin(th)])


@pytest.mark.parametrize(
    ("velocity", "held", "expected"),
    [
        ("0.3 * geom.normal", frozenset(), FrontLaw("normal")),
        ("geom.normal * (0.3 * trace(u) + sim.t)", frozenset(), FrontLaw("normal")),
        ("trace(v) + (k * region_size(cell) / (1 + trace(m))) * geom.normal", V, FrontLaw("held", "v")),
        ("(2 - trace(m)) * geom.normal + trace(v)", V, FrontLaw("held", "v")),
        # E4-ZS: a free front, v not held
        ("trace(v) + 0.5 * geom.normal", frozenset(), None),
        # a material membrane, a rigid motion, a rotation
        ("trace(v)", V, None),
        ("[1.0, 0.0]", frozenset(), None),
        ("[-geom.x[1], geom.x[0]]", frozenset(), None),
        # a normal projection of the material velocity, and a speed that depends on the normal
        ("dot(trace(v), geom.normal) * geom.normal", V, None),
        ("(1 + geom.normal[0]) * geom.normal", frozenset(), None),
        # a held front whose speed reads the solved velocity
        ("trace(v) + trace(v)[0] * geom.normal", V, None),
        # the other spellings of a speed times the normal (factors either side, a quotient, a sign, a subtraction)
        ("geom.normal * k * 2", frozenset(), FrontLaw("normal")),
        ("-k * geom.normal / 2", frozenset(), FrontLaw("normal")),
        ("trace(v) - k * geom.normal", V, FrontLaw("held", "v")),
        ("k * geom.normal + trace(v)", V, FrontLaw("held", "v")),
        # the normal twice, in a denominator, or under a function: not a plain factor
        ("k * geom.normal * geom.normal", frozenset(), None),
        ("k / geom.normal", frozenset(), None),
        ("exp(geom.normal) * k", frozenset(), None),
    ],
)
def test_the_front_law_is_classified(velocity: str, held: frozenset[str], expected: FrontLaw | None) -> None:
    assert front_law(velocity, solved=V, held=held) == expected


@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_the_corner_rule_is_second_order_consistent_on_a_circle(sign: float) -> None:
    """A circle under a uniform normal speed: shrinking, every node is a shock node and the rule departs from the
    exact radius by O(1/N²) per step; growing, it is the identity."""

    errors = []
    for n in (40, 80, 160):
        p = circle(n)
        u = sign * p / np.linalg.norm(p, axis=1)[:, None]
        corrected, shock, _ = entropy_corner(p, u)
        q = p + 0.01 * corrected
        errors.append(float(np.abs(np.linalg.norm(q, axis=1) - (1.0 + sign * 0.01)).max()))
        assert shock == (n if sign < 0 else 0)
    if sign > 0:
        assert max(errors) < 1.0e-14
    else:
        assert errors[0] / errors[1] == pytest.approx(4.0, rel=0.05)
        assert errors[1] / errors[2] == pytest.approx(4.0, rel=0.05)


def _sawtooth(amp: float) -> np.ndarray:
    x = np.arange(0.0, 4.0, 0.1)
    p = np.vstack([np.column_stack([x, amp * (-1.0) ** np.arange(len(x))]), [[3.9, -3.0], [0.0, -3.0]]])
    if np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]) < 0:
        p = p[::-1]
    return p


def test_the_corner_rule_damps_a_sawtooth_at_second_order() -> None:
    """A sawtooth of amplitude A on a flat front retracting at unit speed: the rule moves its convex peaks (the shock
    side of a retracting front) faster by O(A²), leaves its valleys, and the amplitude falls over steps."""

    extras = []
    for amp in (0.001, 0.002, 0.004):
        p = _sawtooth(amp)
        u = np.tile([0.0, -1.0], (len(p), 1))
        extra = entropy_corner(p, u)[0][:, 1] - u[:, 1]
        mid = np.flatnonzero((p[:, 1] > -1.0) & (p[:, 0] > 0.5) & (p[:, 0] < 3.4))
        peaks, valleys = mid[p[mid, 1] > 0], mid[p[mid, 1] < 0]
        assert np.abs(extra[valleys]).max() < 1.0e-14
        extras.append(float(np.abs(extra[peaks]).max()))
    assert extras[1] / extras[0] == pytest.approx(4.0, rel=0.02)
    assert extras[2] / extras[1] == pytest.approx(4.0, rel=0.02)

    p = _sawtooth(0.004)
    top = np.flatnonzero((p[:, 1] > -1.0) & (p[:, 0] > 0.5) & (p[:, 0] < 3.4))

    def amplitude(q: np.ndarray) -> float:
        y = q[top, 1]
        return float(0.5 * (y.max() - y.min()))

    amplitudes = [amplitude(p)]
    for _ in range(50):
        p = p + 0.01 * entropy_corner(p, np.tile([0.0, -1.0], (len(p), 1)))[0]
        amplitudes.append(amplitude(p))
    assert np.all(np.diff(amplitudes) < 0.0)
    assert amplitudes[-1] < 0.85 * amplitudes[0]


def test_the_akima_slide_keeps_rigid_and_dilating_motion_exact() -> None:
    p = circle(60) * np.array([1.0, 0.6])
    f = _arc_fractions(p)
    for q in (p + np.array([0.3, -0.2]), 1.7 * p):
        assert np.abs(slide_akima(q, f) - q).max() < 1.0e-12
        assert np.abs(slide_pchip(q, f) - q).max() < 1.0e-12
        assert np.abs(_slid_to_fractions(q, f) - q).max() < 1.0e-12


def test_the_akima_slide_is_local_where_the_spline_rings() -> None:
    """A square's nodes slid back and forth by 0.4 of their spacing: the periodic cubic spline's corners ring along
    the straight sides (nodes three or more from a corner leave their side), the Akima and PCHIP curves do not.
    Neither the spline nor Akima is shape-preserving at the corner itself (ADR 026 decision 3: PCHIP is)."""

    side = np.linspace(0.0, 1.0, 9)[:-1]
    p = np.vstack(
        [
            np.column_stack([side, 0 * side]),
            np.column_stack([1 + 0 * side, side]),
            np.column_stack([1 - side, 1 + 0 * side]),
            np.column_stack([0 * side, 1 - side]),
        ]
    )
    n = len(p)
    shifted = _arc_fractions(p) + (0.4 / n) * (-1.0) ** np.arange(n)
    which, k = np.arange(n) // 8, np.arange(n) % 8
    far = (k >= 3) & (k <= 5)

    def off_side(q: np.ndarray) -> np.ndarray:
        result: np.ndarray = np.choose(
            which, [np.abs(q[:, 1]), np.abs(q[:, 0] - 1), np.abs(q[:, 1] - 1), np.abs(q[:, 0])]
        )
        return result

    assert off_side(_slid_to_fractions(p, shifted))[far].max() > 1.0e-4
    assert off_side(slide_akima(p, shifted))[far].max() < 1.0e-14
    assert off_side(slide_pchip(p, shifted)).max() < 1.0e-14


def test_a_closed_loop_is_ordered_and_anything_else_refused() -> None:
    edges = np.array([[10, 12], [13, 10], [12, 11], [11, 13]], dtype=np.int64)
    order = ordered_loop(edges)
    assert sorted(order.tolist()) == [10, 11, 12, 13]
    pairs = {frozenset(e) for e in edges.tolist()}
    assert all(frozenset((int(a), int(b))) in pairs for a, b in zip(order, np.roll(order, -1), strict=True))
    with pytest.raises(ValueError, match="one closed curve"):
        ordered_loop(np.array([[0, 1], [1, 2]], dtype=np.int64))
    with pytest.raises(ValueError, match="several loops"):
        ordered_loop(np.array([[0, 1], [1, 2], [2, 0], [3, 4], [4, 5], [5, 3]], dtype=np.int64))


def test_an_exact_cusp_is_capped_not_undefined() -> None:
    """Opposite edge normals at a node (a spike folded back on itself): the corner's speed is unbounded, so it is
    capped along the vertex normal rather than 0/0."""

    p = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 0.0 + 1.0e-14], [-1.0, 1.0], [-1.0, -1.0]])
    u = np.tile([-1.0, 0.0], (len(p), 1))  # the spike's tip retracting: the shock side
    corrected, _, capped = entropy_corner(p, u)
    assert np.all(np.isfinite(corrected))
    assert capped >= 1


def test_the_akima_slide_does_not_depend_on_where_the_loop_starts() -> None:
    """The slide on a smooth front with uneven target fractions gives the same nodes whichever node the loop starts
    at: the interpolant is periodic (the wrapped nodes); a non-periodic one would bend near the loop's ends."""

    import vcell_fenics.backend.front_update as fu

    th = 2.0 * np.pi * np.arange(48) / 48 + 0.3 * np.sin(np.arange(48))
    th = np.sort(th % (2.0 * np.pi))
    p = np.column_stack([1.3 * np.cos(th), 0.7 * np.sin(th) + 0.1 * np.cos(3 * th)])
    fractions = (_arc_fractions(p) + 0.004 * np.cos(5.0 * np.arange(48))) % 1.0

    def rolled_difference() -> float:
        reference = slide_akima(p, fractions)
        worst = 0.0
        for k in (5, 17, 31):
            rebased = (np.roll(fractions, k) - fractions[-k]) % 1.0  # the fractions from the new first node
            q = np.roll(slide_akima(np.roll(p, k, axis=0), rebased), -k, axis=0)
            worst = max(worst, float(np.abs(q - reference).max()))
        return worst

    assert rolled_difference() < 1.0e-12
    saved = fu._WRAP
    try:
        fu._WRAP = 0  # the check discriminates: without the wrapped nodes the start matters
        assert rolled_difference() > 1.0e-6
    finally:
        fu._WRAP = saved
