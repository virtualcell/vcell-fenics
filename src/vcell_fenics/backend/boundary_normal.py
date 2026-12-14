"""The outward unit normal of a moving membrane, as a nodal field on a bulk mesh (ADR 013 decision 2).

A front velocity that reads `geom.normal` is evaluated where the mesh moves: at the nodes of the
bulk mesh's boundary that *is* the membrane. The normal there is the area-weighted facet normal
`∫_Γ n·φ_i ds`, normalized at each boundary node. Interior nodes get 0 (no NaN), which is harmless:
a bulk mesh's motion reads only its boundary values (`_HarmonicExtension`).

The orientation is §1.8.4's: on a closed membrane, pointing away from the region it encloses. On an
enclosed volume (the single-mesh case) that is the volume's own outward facet normal. On a bulk
*outside* the membrane (the coupled case, an annulus around a cell) it is the opposite. The side is
not assumed: for the normal pointing out of the enclosed region E, the divergence theorem gives
`∫_Γ x·n ds = d·|E| > 0` on a closed membrane, whatever its shape, so the sign of that integral
orients the field.

The field is refreshed by `refresh()` on the current configuration (after each mesh move, before the
velocity is interpolated), so the normal is the current one (§1.8.4, §1.10.6).

**`fitted=True`** (3D only; vcell-fenics ADR 029 decisions 1 (b) and 3): the area-weighted normal is replaced at
each boundary node by the normal of a local quadratic height-function fit over the node's 1-ring (Jiao & Zha 2008;
`fitted_normal`), computed on rank 0 and scattered back by global index. The single-domain moving front uses it;
the other callers keep the area-weighted normal (ADR 029 decision 3). In 2D the flag does nothing.
"""

from __future__ import annotations

import numpy as np
import ufl
from dolfinx import fem, la
from dolfinx import mesh as dmesh
from mpi4py import MPI
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from vcell_fenics.backend.fitted_normal import SurfaceFit


class BoundaryNormal:
    """A P1 vector field on `mesh` holding the membrane's outward unit normal at the nodes of the
    `facets` (all exterior facets when omitted), 0 elsewhere: the area-weighted normal, or in 3D with `fitted` the
    1-ring quadratic fit's (ADR 029)."""

    def __init__(self, mesh: dmesh.Mesh, facets: NDArray[np.int32] | None = None, *, fitted: bool = False) -> None:
        gdim = mesh.geometry.dim
        fdim = mesh.topology.dim - 1
        mesh.topology.create_connectivity(fdim, mesh.topology.dim)
        if facets is None:
            facets = dmesh.exterior_facet_indices(mesh.topology)
        facets = np.unique(np.asarray(facets, dtype=np.int32))
        tags = dmesh.meshtags(mesh, fdim, facets, np.ones(facets.size, dtype=np.int32))
        ds = ufl.Measure("ds", domain=mesh, subdomain_data=tags)(1)
        self._space = fem.functionspace(mesh, ("Lagrange", 1, (gdim,)))
        self.function = fem.Function(self._space, name="normal")
        n = ufl.FacetNormal(mesh)
        self._weighted = fem.form(ufl.inner(n, ufl.TestFunction(self._space)) * ds)
        self._x_dot_n = fem.form(ufl.inner(ufl.SpatialCoordinate(mesh), n) * ds)
        self._gdim = gdim
        self._comm = mesh.comm
        self._fit: SurfaceFit | None = None
        self.refresh()
        if fitted and gdim == 3:
            self._fit, self._fit_rows = self._surface_fit(mesh, facets)
            self.refresh()

    def _surface_fit(self, mesh: dmesh.Mesh, facets: NDArray[np.int32]) -> tuple[SurfaceFit, NDArray[np.int64]]:
        """The rank-0 fit over the boundary's triangles (collective): its rows are this rank's nodes with an
        area-weighted normal (owned and ghost), its triangles the `facets`' nodes as global indices."""

        index_map = self._space.dofmap.index_map
        n_local = index_map.size_local + index_map.num_ghosts
        globals_ = np.asarray(index_map.local_to_global(np.arange(n_local, dtype=np.int32)), dtype=np.int64)
        values = self.function.x.array.reshape((-1, self._gdim))[:n_local]
        rows = np.flatnonzero(np.linalg.norm(values, axis=1) > 0.0).astype(np.int64)
        geometry_nodes = np.asarray(dmesh.entities_to_geometry(mesh, mesh.topology.dim - 1, facets), dtype=np.int64)
        dof_xyz = self._space.tabulate_dof_coordinates()[:n_local]
        distance, dof_of_node = cKDTree(dof_xyz).query(mesh.geometry.x[geometry_nodes.ravel()])
        if distance.size and float(distance.max()) > 1e-10 * max(1.0, float(np.abs(dof_xyz).max())):
            raise RuntimeError("BoundaryNormal: a boundary facet's node has no coincident P1 node")
        triangles = globals_[np.asarray(dof_of_node, dtype=np.int64).reshape(geometry_nodes.shape)]
        fit = SurfaceFit(self._comm, globals_[rows], rows < index_map.size_local, triangles)
        return fit, rows

    def refresh(self) -> None:
        """Recompute the normal on the mesh's current configuration."""

        vector = fem.assemble_vector(self._weighted)
        vector.scatter_reverse(la.InsertMode.add)
        values = vector.array.reshape((-1, self._gdim)).copy()
        norms = np.linalg.norm(values, axis=1)
        on_boundary = norms > 0.0
        values[on_boundary] /= norms[on_boundary, None]
        values[~on_boundary] = 0.0
        self.function.x.array[: values.size] = values.ravel() * self._orientation()
        self.function.x.scatter_forward()
        if self._fit is not None:  # ADR 029: the fit, in the frame and orientation of the area-weighted normal
            nodal = self.function.x.array.reshape((-1, self._gdim))
            xyz = self._space.tabulate_dof_coordinates()
            fitted, _ = self._fit(xyz[self._fit_rows], nodal[self._fit_rows])
            nodal[self._fit_rows] = fitted

    def _orientation(self) -> float:
        moment = self._comm.allreduce(float(np.real(fem.assemble_scalar(self._x_dot_n))), op=MPI.SUM)
        return 1.0 if moment > 0.0 else -1.0
