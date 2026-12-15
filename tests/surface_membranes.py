"""Closed membrane surfaces for the surface remesh and transfer tests (ADR 028 increment 2a): smooth spheres and
ellipsoids, the 3D furrow's CSG membrane moved by its ring velocity (the groove of ADR 028 A6), and a SurfaceNets image
membrane as the image realization builds it."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from vcell_fenics.core.surface_remesh import enclosed_volume, triangle_areas

Floats = NDArray[np.float64]
Ints = NDArray[np.int64]

FURROW_CENTRE = (0.173, -0.091, 0.057)  # off the lattice, as spike S5 placed it
FURROW_RADIUS = 30.0**0.5  # the 3D furrow's sphere (tests/fixtures/simtask/furrow3d_*.simtask.xml)


def outward(x: Floats, t: Ints) -> tuple[Floats, Ints]:
    t = np.asarray(t, dtype=np.int64)
    if enclosed_volume(x, t) < 0.0:
        t = t[:, ::-1].copy()
    return np.ascontiguousarray(x, dtype=np.float64), np.ascontiguousarray(t)


def fibonacci_surface(
    n: int, axes: tuple[float, float, float] = (1.0, 1.0, 1.0), rotation: Rotation | None = None
) -> tuple[Floats, Ints]:
    """The convex hull of ``n`` Fibonacci points on the unit sphere, scaled to ``axes``: every vertex on the smooth
    ellipsoid (spike S5's `s5_sphere.py`)."""
    i = np.arange(n) + 0.5
    phi = np.arccos(1.0 - 2.0 * i / n)
    theta = np.pi * (1.0 + 5.0**0.5) * i
    u = np.stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)], axis=1)
    if rotation is not None:
        u = rotation.apply(u)
    x, t = fibonacci_surface_from(u)
    return outward(x * np.asarray(axes), t)


def fibonacci_surface_from(u: Floats) -> tuple[Floats, Ints]:
    """The convex hull of the points ``u`` (around the origin), each facet oriented outward."""
    t = np.asarray(ConvexHull(u).simplices, dtype=np.int64)
    normal = np.cross(u[t[:, 1]] - u[t[:, 0]], u[t[:, 2]] - u[t[:, 0]])
    inward = np.einsum("ij,ij->i", normal, u[t].mean(axis=1)) < 0.0  # a hull's facets each oriented outward
    t[inward] = t[inward][:, ::-1]
    return np.ascontiguousarray(u, dtype=np.float64), t


def fibonacci_at(
    h: float,
    axes: tuple[float, float, float] = (1.0, 1.0, 1.0),
    *,
    factor: float = 1.0,
    rotation: Rotation | None = None,
) -> tuple[Floats, Ints]:
    """A Fibonacci surface with triangles of size about ``h`` (on the unit sphere)."""
    n = int(factor * 4.0 * np.pi / (h * h * np.sqrt(3.0) / 4.0) / 2.0)
    return fibonacci_surface(n, axes, rotation)


def furrow_sphere(h: float) -> tuple[Floats, Ints]:
    """The 3D furrow's membrane as Netgen's CSG meshes a sphere's surface at ``maxh = h`` (the CSG route's sphere,
    without the box: the realized membrane at h = 0.5 has 1431 vertices, this 1591)."""
    from netgen.csg import CSGeometry, Pnt, Sphere
    from netgen.meshing import MeshingStep  # type: ignore[attr-defined]

    geometry = CSGeometry()
    geometry.Add(Sphere(Pnt(*FURROW_CENTRE), FURROW_RADIUS))
    mesh = geometry.GenerateMesh(maxh=h, perfstepsend=MeshingStep.MESHSURFACE)  # type: ignore[call-arg]
    x = np.array([list(p.p) for p in mesh.Points()], dtype=np.float64)
    t = np.array([[v.nr - 1 for v in e.vertices] for e in mesh.Elements2D()], dtype=np.int64)
    return outward(x, t)


def ring_velocity(x: Floats) -> Floats:
    """The 3D furrow's ring velocity (`spike/028/s5_furrow.py`): inward in x–z, concentrated in |y| < 0.5."""
    rr = np.sqrt(x[:, 0] ** 2 + x[:, 2] ** 2)
    s = -np.exp(-(x[:, 1] ** 2) / 0.25) * np.tanh(rr / 5.0) / (rr + 1e-12)
    return np.asarray(np.stack([s * x[:, 0], 0.0 * s, s * x[:, 2]], axis=1), dtype=np.float64)


def moved(x: Floats, t_end: float, dt: float = 0.05) -> Floats:
    """``x`` moved by the ring velocity to ``t_end`` by the explicit midpoint rule (spike S2/S5's motion)."""
    t = 0.0
    while t < t_end - 1e-9:
        x = x + dt * ring_velocity(x + 0.5 * dt * ring_velocity(x))
        t += dt
    return x


def furrow_membrane(h: float, t_end: float) -> tuple[Floats, Ints]:
    """The furrow's CSG membrane at ``h`` moved to ``t_end`` (its triangles kept: stretched in the groove)."""
    x, t = furrow_sphere(h)
    return moved(x, t_end), t


def image_ball_membrane(n: int = 24, radius: float = 0.35) -> tuple[Floats, Ints]:
    """A ball's membrane from a binary ``n³`` image of the unit box, as the image realization extracts it
    (`label_surfaces.extract_boundary`: SurfaceNets, Taubin smoothing, projection onto the smoothed label field)."""
    from vcell_fenics.backend.label_surfaces import extract_boundary
    from vcell_fenics.backend.labels import image_label_grid, smoothed_label_grid
    from vcell_fenics.formalism.geometry_schema import GeometryDescription, GeometryImage, PixelClass, SubVolume

    c = (np.arange(n) + 0.5) / n
    gx, gy, gz = np.meshgrid(c, c, c, indexing="ij")
    labels = np.where((gx - 0.5) ** 2 + (gy - 0.47) ** 2 + (gz - 0.52) ** 2 < radius**2, 2, 1).astype(np.uint8)
    geometry = GeometryDescription(
        name="g",
        dim=3,
        extent=(1.0, 1.0, 1.0),
        subvolumes=(SubVolume("r1", "image", pixel_value=1), SubVolume("r2", "image", pixel_value=2)),
        image=GeometryImage.from_voxels("s", labels.T, (PixelClass("r1", 1), PixelClass("r2", 2))),
    )
    raw = image_label_grid(geometry)
    boundary = extract_boundary(
        smoothed_label_grid(raw, extent=(1.0, 1.0, 1.0), h=min(raw.spacing)), extent=(1.0, 1.0, 1.0)
    )
    ball = (boundary.pairs >= 0).all(axis=1)
    used, local = np.unique(boundary.elements[ball], return_inverse=True)
    return outward(boundary.points[used], local.reshape(-1, 3))


def l2_error(x: Floats, t: Ints, c: Floats, exact: Callable[[Floats], Floats]) -> float:
    """The L2 error of the P1 field ``c`` against ``exact`` on the flat triangles (edge-midpoint rule, exact for P2)."""
    area = triangle_areas(x, t)
    err = 0.0
    for i, j in ((0, 1), (1, 2), (2, 0)):
        mid = 0.5 * (x[t[:, i]] + x[t[:, j]])
        err += float((area / 3.0 * (0.5 * (c[t[:, i]] + c[t[:, j]]) - exact(mid)) ** 2).sum())
    return float(np.sqrt(err))
