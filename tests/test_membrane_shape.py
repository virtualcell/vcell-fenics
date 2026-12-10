"""The moving membrane's shape check (`backend/membrane_shape.py`, ADR 025 decision 2), on curves and surfaces.

One closed curve (2D) or surface (3D) passes. Each other shape is named: a hole (a component inside another), pieces
(components side by side, with the area or volume each encloses), a membrane that ends (a ridge on one simplex: on
the box), and one that touches itself (a ridge on more than two). The 3D cases are triangulated spheres, whose
triangles come in arbitrary orientation, so the check's own orientation is exercised too."""

from __future__ import annotations

import math

import numpy as np
import pytest
from dolfinx import mesh as dmesh
from mpi4py import MPI
from numpy.typing import NDArray
from scipy.spatial import ConvexHull

from vcell_fenics.backend.membrane_shape import (
    MembraneShapeError,
    check_moving_membrane,
    classify,
    gather_membrane,
)

Part = tuple[NDArray[np.float64], NDArray[np.int64]]


def _circle(cx: float, cy: float, r: float, n: int = 64, *, reverse: bool = False) -> Part:
    t = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    points = np.column_stack([cx + r * np.cos(t), cy + r * np.sin(t)])
    cells = np.column_stack([np.arange(n), (np.arange(n) + 1) % n]).astype(np.int64)
    return points, cells[:, ::-1] if reverse else cells


def _sphere(c: tuple[float, float, float], r: float, n: int = 300, seed: int = 0) -> Part:
    rng = np.random.default_rng(seed)
    v = rng.normal(size=(n, 3))
    v /= np.linalg.norm(v, axis=1)[:, None]
    hull = ConvexHull(v)  # its facets' orientations are arbitrary: the check orients them itself
    cells = hull.simplices.astype(np.int64).copy()
    flip = rng.random(len(cells)) < 0.5
    cells[flip, 0], cells[flip, 1] = hull.simplices[flip, 1], hull.simplices[flip, 0]
    return np.asarray(c) + r * v, cells


def _polygon_area(r: float, n: int) -> float:
    return 0.5 * n * r * r * math.sin(2.0 * math.pi / n)


def _join(*parts: Part) -> Part:
    points, cells, offset = [], [], 0
    for p, c in parts:
        points.append(p)
        cells.append(c + offset)
        offset += len(p)
    return np.vstack(points), np.vstack(cells)


def test_one_closed_curve_and_one_closed_surface_pass() -> None:
    curve = classify(*_circle(0.0, 0.0, 1.0))
    assert curve.closed and curve.enclosed[0] == pytest.approx(_polygon_area(1.0, 64), rel=1e-12)
    points, cells = _sphere((0.0, 0.0, 0.0), 1.0)
    surface = classify(points, cells)
    assert surface.closed and surface.enclosed[0] == pytest.approx(ConvexHull(points).volume, rel=1e-12)


@pytest.mark.parametrize("dim", [2, 3])
def test_a_pocket_is_a_hole_and_two_cells_are_pieces(dim: int) -> None:
    if dim == 2:
        pocket = _join(_circle(0.0, 0.0, 1.0), _circle(0.2, 0.0, 0.3, 24, reverse=True))
        pieces = _join(_circle(0.0, 0.0, 1.0), _circle(3.0, 0.0, 0.5, 24))
    else:
        pocket = _join(_sphere((0.0, 0.0, 0.0), 1.0), _sphere((0.2, 0.0, 0.0), 0.3, 80, seed=1))
        pieces = _join(_sphere((0.0, 0.0, 0.0), 1.0), _sphere((3.0, 0.0, 0.0), 0.5, 80, seed=1))
    hole = classify(*pocket)
    assert (hole.components, hole.holes, hole.inside) == (2, 1, (None, 0))
    apart = classify(*pieces)
    assert (apart.components, apart.holes) == (2, 0)
    small = _polygon_area(0.5, 24) if dim == 2 else ConvexHull(_sphere((3.0, 0.0, 0.0), 0.5, 80, seed=1)[0]).volume
    assert apart.enclosed[1] == pytest.approx(small, rel=1e-12)


@pytest.mark.parametrize("dim", [2, 3])
def test_a_membrane_that_ends_or_touches_itself_is_named(dim: int) -> None:
    if dim == 2:
        points, cells = _circle(0.0, 0.0, 1.0)
        opened = classify(points, cells[:-1])  # one segment short: two ends
        assert opened.open_ridges == 2
        p2, c2 = _circle(2.0, 0.0, 1.0)
        touching_points, touching = _join((points, cells), (p2, c2))
        touching[touching == len(points) + 32] = 0  # (1, 0) is both circles' point: a vertex on four segments
    else:
        points, cells = _sphere((0.0, 0.0, 0.0), 1.0)
        opened = classify(points, cells[1:])  # one triangle missing: three edges on one triangle
        assert opened.open_ridges == 3
        # two tetrahedra's surfaces sharing an edge: that edge is on four triangles
        touching_points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, -1, 0], [0, 0, -1]], dtype=float)
        first = [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)]
        touching = np.array([*first, (0, 1, 4), (0, 1, 5), (0, 4, 5), (1, 4, 5)], dtype=np.int64)
    assert not opened.closed
    branching = classify(touching_points, touching)
    assert branching.branching_ridges >= 1 and not branching.closed


def test_the_messages_name_each_shape() -> None:
    from vcell_fenics.backend.membrane_shape import _reason

    def reason(part: Part) -> str:
        message = _reason(classify(*part), "pm", "cell", "ec")
        assert message is not None
        return message

    assert "pocket of 'ec' inside 'cell'" in reason(_join(_circle(0, 0, 1), _circle(0.2, 0, 0.3, 24)))
    assert "'cell' is in 2 pieces (areas 3.137, 0.7765)" in reason(_join(_circle(0, 0, 1), _circle(3, 0, 0.5, 24)))
    points, cells = _circle(0, 0, 1)
    assert "ends on the box" in reason((points, cells[:-1]))
    assert _reason(classify(points, cells), "pm", "cell", "ec") is None


def test_the_check_reads_a_realized_membrane_mesh() -> None:
    # a unit square's boundary as a membrane submesh: one closed curve, gathered (here on one process) with its
    # global node numbers; its exterior facets minus one side is an open curve, refused by name
    square = dmesh.create_unit_square(MPI.COMM_WORLD, 4, 4)
    square.topology.create_connectivity(1, 2)
    boundary = dmesh.exterior_facet_indices(square.topology)
    loop, *_ = dmesh.create_submesh(square, 1, boundary)
    data = gather_membrane(loop, MPI.COMM_WORLD)
    if MPI.COMM_WORLD.rank == 0:
        assert data is not None
        shape = classify(*data)
        assert shape.closed and shape.enclosed[0] == pytest.approx(1.0)
    check_moving_membrane(loop, "pm", "cell", "ec")
    midpoints = dmesh.compute_midpoints(square, 1, boundary)
    three_sides = boundary[midpoints[:, 1] > 1e-12]
    open_curve, *_ = dmesh.create_submesh(square, 1, three_sides)
    with pytest.raises(MembraneShapeError, match="ends on the box"):
        check_moving_membrane(open_curve, "pm", "cell", "ec")
    # with the box given, an end on it is still named so; inside the box it is a junction with a third subvolume
    with pytest.raises(MembraneShapeError, match="ends on the box"):
        check_moving_membrane(open_curve, "pm", "cell", "ec", box=((0.0, 0.0), (1.0, 1.0)))
    with pytest.raises(MembraneShapeError, match="where 'cell' meets another subvolume"):
        check_moving_membrane(open_curve, "pm", "cell", "ec", box=((-1.0, -1.0), (2.0, 2.0)))


def test_a_surface_pinched_at_one_vertex_touches_itself() -> None:
    # A sphere with two of its distant vertices made one: every edge is still on two triangles and the surface one
    # edge-connected piece, but the merged vertex's triangles form two fans: two parts meet at a single point.
    points, cells = _sphere((0.0, 0.0, 0.0), 1.0)
    a, b = int(np.argmax(points[:, 2])), int(np.argmin(points[:, 2]))  # the north and south poles' nearest
    pinched = cells.copy()
    pinched[pinched == b] = a
    shape = classify(points, pinched)
    assert (shape.open_ridges, shape.branching_ridges, shape.components) == (0, 0, 1)
    assert shape.pinched_vertices == 1 and not shape.closed
    from vcell_fenics.backend.membrane_shape import _reason

    message = _reason(shape, "pm", "cell", "ec")
    assert message is not None and "touches itself" in message
    # two closed surfaces sharing one vertex only: the same, rather than two pieces
    tet = np.array([(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)], dtype=np.int64)
    corners = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [-1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=float)
    other = np.where(tet == 0, 0, tet + 3)
    assert classify(corners, np.vstack([tet, other])).pinched_vertices == 1
    assert classify(*_sphere((0.0, 0.0, 0.0), 1.0)).pinched_vertices == 0
