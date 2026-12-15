"""The membrane remesher (`core/surface_remesh.py`, ADR 028 A6 (c2), increment 2a): new vertices on the old surface,
the enclosed volume restored, topology and orientation kept, no fold, better triangles on image and degraded CSG
membranes, and named errors for an input that is not a closed oriented surface."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from tests.surface_membranes import fibonacci_at, fibonacci_surface_from, furrow_membrane, image_ball_membrane
from vcell_fenics.backend.remesh_3d import snap_to_surface
from vcell_fenics.core.surface_remesh import (
    SurfaceNotClosed,
    SurfaceRemesh,
    edge_lengths,
    enclosed_volume,
    remesh_surface,
    sharpest_fold,
    smallest_angle,
    triangle_areas,
    triangle_normals,
    triangle_quality,
    vertex_normals,
)


def _closed_and_oriented(t: np.ndarray) -> None:
    """Each directed edge once, and its reverse once."""
    directed = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
    keys = {(int(a), int(b)) for a, b in directed}
    assert len(keys) == len(directed)
    assert all((b, a) in keys for a, b in keys)


def _euler(t: np.ndarray) -> int:
    """V − E + F, with E = 3F/2 on a closed surface."""
    return int(len(np.unique(t)) - len(t) // 2)


def _check(old_x: np.ndarray, old_t: np.ndarray, r: SurfaceRemesh, h: float) -> None:
    """The invariants every remesh keeps."""
    _closed_and_oriented(r.triangles)
    tol = 1e-12 * h + 1e-14 * float(np.abs(old_x).max())  # round-off, at the coordinates' magnitude
    assert _euler(r.triangles) == _euler(old_t)
    # every vertex (before the volume offset) on an old triangle: its provenance reproduces it ...
    corners = old_x[old_t[r.old_triangle]]
    assert np.abs(np.einsum("ik,ikd->id", r.barycentric, corners) - r.on_old).max() <= tol
    assert (r.barycentric >= -1e-9).all()
    # ... and its distance to the old surface is round-off
    on = snap_to_surface(r.on_old, old_x, old_t, candidates=32)
    assert np.linalg.norm(on - r.on_old, axis=1).max() <= tol
    # the volume offset is uniform, along the vertex normals of the remeshed surface
    normals = vertex_normals(r.on_old, r.triangles)
    assert np.abs(r.points - (r.on_old + r.vertex_offset[:, None] * normals)).max() <= tol
    # placed facing the right way (never on the groove's other wall): the old surface's orientation where the vertex
    # came from, or its old triangle's normal, agrees with the vertex's own normal
    old_normal = vertex_normals(old_x, old_t)[old_t[r.old_triangle]]  # the old surface's orientation there
    reference = np.einsum("ik,ikd->id", r.barycentric, old_normal)
    facing = np.einsum("ij,ij->i", triangle_normals(old_x, old_t)[r.old_triangle], normals) > 0.0
    assert ((np.einsum("ij,ij->i", reference, normals) > 0.0) | facing).all()
    # the enclosed volume restored
    assert abs(r.volume_new / r.volume_old - 1.0) <= 1e-12
    assert abs(enclosed_volume(r.points, r.triangles) / enclosed_volume(old_x, old_t) - 1.0) <= 1e-12
    assert triangle_areas(r.points, r.triangles).min() > 0.0
    assert r.fold_new >= min(r.fold_old, -0.9)


def test_sphere_remeshed_on_the_old_surface_volume_restored() -> None:
    rot = Rotation.from_euler("xyz", [0.3, 0.7, 1.1])
    x, t = fibonacci_at(0.1, rotation=rot)
    r = remesh_surface(x, t, 0.1)
    _check(x, t, r, 0.1)
    assert r.quality_new > r.quality_old  # the hull of a Fibonacci set has thin triangles near the poles
    assert abs(r.offset) < 0.01 * 0.1  # A6: 0.002–0.023 h
    assert abs(r.area_ratio - 1.0) < 2e-3
    e = edge_lengths(r.points, r.triangles)
    assert e.max() < 1.5 * 0.1  # split above 4/3 h; the last smoothing stretches a little


def test_unadapted_and_no_restore() -> None:
    x, t = fibonacci_at(0.15)
    r = remesh_surface(x, t, 0.15, chord=None, restore_volume=False)
    assert r.offset == 0.0 and np.array_equal(r.points, r.on_old)
    assert r.volume_unrestored < r.volume_old  # chords of a convex surface cut its corners
    e = edge_lengths(r.points, r.triangles)
    assert e.min() > 0.5 * 0.15 and e.max() < 1.5 * 0.15


def test_image_membrane_triangles_improved() -> None:
    """A SurfaceNets ball membrane (quality 0.23, edges 0.017–0.067 as built) remeshed at h = 0.05."""
    x, t = image_ball_membrane(24, 0.35)
    assert triangle_quality(x, t).min() < 0.3
    r = remesh_surface(x, t, 0.05)
    _check(x, t, r, 0.05)
    assert r.quality_old < 0.25 and r.quality_new > 0.6  # measured 0.233 -> 0.688
    assert smallest_angle(r.points, r.triangles) > 2.0 * smallest_angle(x, t)  # 11.5° -> 31.3°
    assert abs(r.area_ratio - 1.0) < 5e-3


def test_degraded_csg_membrane_triangles_improved() -> None:
    """The furrow's CSG membrane at h = 0.5 moved to t = 4 (quality 0.25, edges to 4.6 h, creased to cos −0.78)."""
    h = 0.5
    x, t = furrow_membrane(h, 4.0)
    r = remesh_surface(x, t, h)
    _check(x, t, r, h)
    q_old, q_new = triangle_quality(x, t), triangle_quality(r.points, r.triangles)
    assert q_new.min() > q_old.min()  # measured 0.246 -> 0.320
    assert np.percentile(q_new, 1) > 1.5 * np.percentile(q_old, 1)
    assert edge_lengths(r.points, r.triangles).max() < 0.5 * edge_lengths(x, t).max()
    assert r.fold_new >= min(r.fold_old, -0.9)  # no fold past A4's bound that the old surface did not have
    assert sharpest_fold(r.points, r.triangles) == pytest.approx(r.fold_new)


def test_groove_reproduces_a6() -> None:
    """ADR 028 A6's groove (the furrow's CSG membrane, h = 0.5, t = 1.4, adapted (c2) at ε = 0.025 h): the spike
    measured A_new/A_old − 1 = −0.59 % before and −0.51 % after the volume restore, offset 4.2e-3 h, max w/m 1.232."""
    h = 0.5
    x, t = furrow_membrane(h, 1.4)
    r = remesh_surface(x, t, h)
    _check(x, t, r, h)
    assert -1e-2 < r.area_ratio - 1.0 < -2e-3  # measured −0.53 %
    assert 1e-3 * h < r.offset < 1e-2 * h  # measured 3.7e-3 h
    assert r.volume_unrestored / r.volume_old - 1.0 == pytest.approx(-1.1e-3, rel=0.3)  # spike −1.23e-3


def test_not_closed_or_not_oriented_is_named() -> None:
    x, t = fibonacci_at(0.3)
    with pytest.raises(SurfaceNotClosed, match="not closed"):
        remesh_surface(x, t[1:], 0.3)
    flipped = t.copy()
    flipped[0] = flipped[0, ::-1]
    with pytest.raises(SurfaceNotClosed, match="consistently oriented"):
        remesh_surface(x, flipped, 0.3)
    with pytest.raises(SurfaceNotClosed, match="inward"):
        remesh_surface(x, t[:, ::-1], 0.3)
    with pytest.raises(SurfaceNotClosed, match="no triangle uses"):
        remesh_surface(np.vstack([x, [[5.0, 5.0, 5.0]]]), t, 0.3)


def test_two_components_and_far_from_the_origin() -> None:
    """Two spheres at once (Euler characteristic 4), shifted by 1e4: the volume taken about the lowest corner."""
    x, t = fibonacci_at(0.2)
    shift = np.array([1e4, -2e4, 3e4])
    both_x = np.vstack([x + shift, x + shift + [3.0, 0.0, 0.0]])
    both_t = np.vstack([t, t + len(x)])
    r = remesh_surface(both_x, both_t, 0.2)
    _check(both_x, both_t, r, 0.2)


def test_nested_surfaces_each_keep_their_volume() -> None:
    """A sphere, a cavity in it (inward) and a ball inside: each connected surface's volume restored separately."""
    parts, offset = [], 0
    for radius, inward in ((1.0, False), (0.8, True), (0.6, False)):
        x, t = fibonacci_at(0.15 / radius)
        parts.append((radius * x, (t[:, ::-1] if inward else t) + offset))
        offset += len(x)
    x = np.vstack([p[0] for p in parts])
    t = np.vstack([p[1] for p in parts])
    r = remesh_surface(x, t, 0.15)
    _check(x, t, r, 0.15)
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    n = len(r.points)
    e = np.concatenate([r.triangles[:, [0, 1]], r.triangles[:, [1, 2]]])
    _, label = connected_components(csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)), directed=False)
    assert label.max() == 2
    for c in range(3):
        mine = r.triangles[label[r.triangles[:, 0]] == c]
        radius = float(np.linalg.norm(r.points[np.unique(mine)], axis=1).mean())
        k = int(np.argmin([abs(radius - q) for q in (1.0, 0.8, 0.6)]))
        assert enclosed_volume(r.points, mine) == pytest.approx(enclosed_volume(x, parts[k][1]), rel=1e-12)
        assert np.ptp(r.vertex_offset[label == c]) == 0.0


def test_placement_beside_a_large_old_triangle() -> None:
    """A Fibonacci sphere with a polar cap of points removed: the hull closes it with a few large triangles whose
    centroids are far from points near their edges. `place` must still find the closest point (checked against every
    old triangle)."""
    from vcell_fenics.backend.remesh_3d import _closest_on_triangles
    from vcell_fenics.core.surface_remesh import _OldSurface

    x, t = fibonacci_at(0.08)
    keep = x[:, 2] < 0.9
    x, t = fibonacci_surface_from(x[keep])
    old = _OldSurface(x, t)
    rng = np.random.default_rng(1)
    big = np.argsort(triangle_areas(x, t))[-3:]
    w = rng.dirichlet((0.3, 0.3, 0.3), size=300)
    tri = rng.choice(big, size=300)
    q = np.einsum("ik,ikd->id", w, x[t[tri]]) + 1e-3 * triangle_normals(x, t)[tri]
    p, _, _ = old.place(q, triangle_normals(x, t)[tri])
    a, b, c = x[t[:, 0]], x[t[:, 1]], x[t[:, 2]]
    best = np.full(len(q), np.inf)
    for j in range(len(t)):
        if triangle_normals(x, t)[j] @ np.array([0.0, 0.0, 1.0]) < -0.5:
            continue  # the far side faces away
        d = np.linalg.norm(
            _closest_on_triangles(
                q,
                np.repeat(a[j : j + 1], len(q), 0),
                np.repeat(b[j : j + 1], len(q), 0),
                np.repeat(c[j : j + 1], len(q), 0),
            )
            - q,
            axis=1,
        )
        best = np.minimum(best, d)
    assert np.abs(np.linalg.norm(p - q, axis=1) - best).max() < 1e-12
