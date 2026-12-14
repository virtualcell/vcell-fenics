"""Netgen's volume fill of a labelled 3D skeleton, run in a freshly spawned interpreter (vcell-fenics ADR 028
decision 1.1 (b)).

Netgen aborts the whole process on some skeletons it cannot fill ("more elements on face", then a signal; under MPI
PETSc's handler turns it into `MPI_Abort`, which ends every rank). So the 3D partition's refill runs here, in a
process started by `partition_remesh_3d.refill_in_child` with ``sys.executable -I``, the MPI and PMI variables removed:
an abort ends this process, and the parent turns it into a named stop. This file is run by path and never imported by
the solver; it imports only numpy and ``netgen.meshing``.

``python -I netgen_child.py in.npz out.npz``

- ``in.npz``: ``points`` (n, 3) float64; ``elements`` (m, 3) int32, 0-based; ``domin`` and ``domout`` (m,) int32,
  the Netgen domain numbers on each triangle's two sides (its normal points from ``domin`` into ``domout``; 0 is
  outside the box); ``maxh`` (float64, ≤ 0 for no limit).
- ``out.npz``: ``points`` (Netgen's, the input points first), ``cells`` (k, 4) int64, 0-based, ``domain`` (k,) int32,
  and the seconds spent importing Netgen (``t_import``) and filling (``t_fill``).

On a failure that Netgen reports (an empty mesh, an exception) the reason goes to stderr and the exit status is 2,
with no output file; an abort is a signal, also with no output file.
"""

import sys
import time

import numpy as np

_start = time.perf_counter()
from netgen.meshing import FaceDescriptor  # noqa: E402
from netgen.meshing import Mesh as NetgenMesh  # noqa: E402

_IMPORT_SECONDS = time.perf_counter() - _start


def main(source: str, target: str) -> int:
    """Fill the skeleton in ``source`` and write the mesh to ``target`` (the module docstring)."""

    data = np.load(source)
    points, elements = data["points"], data["elements"]
    domin, domout, maxh = data["domin"], data["domout"], float(data["maxh"])
    mesh = NetgenMesh(dim=3)
    mesh.AddPoints(np.ascontiguousarray(points, dtype=np.float64))  # type: ignore[attr-defined]  # stubs lag
    pair = np.stack([domin, domout], axis=1)
    for k, (a, b) in enumerate(np.unique(pair, axis=0).tolist()):
        chosen = (domin == a) & (domout == b)
        descriptor = mesh.Add(FaceDescriptor(surfnr=k + 1, domin=int(a), domout=int(b), bc=k + 1))
        mesh.AddElements(dim=2, index=descriptor, data=np.ascontiguousarray(elements[chosen], dtype=np.int32), base=0)  # type: ignore[attr-defined]
    start = time.perf_counter()
    if maxh > 0.0:
        mesh.GenerateVolumeMesh(maxh=maxh)  # type: ignore[call-arg]
    else:  # graded from the surface's own sizes, as the CSG realization fills
        mesh.GenerateVolumeMesh()
    fill_seconds = time.perf_counter() - start
    if not len(mesh.Elements3D()):
        print("Netgen returned no tetrahedra (a domain it could not fill)", file=sys.stderr)
        return 2
    # copies: Netgen's buffers are freed with `mesh`
    coordinates = np.array(mesh.Coordinates(), dtype=np.float64, copy=True)  # type: ignore[attr-defined]
    elements3d = mesh.Elements3D().NumPy()  # type: ignore[attr-defined]
    cells = np.array(elements3d["nodes"][:, :4], dtype=np.int64, copy=True) - 1
    domain = np.array(elements3d["index"], dtype=np.int32, copy=True)
    np.savez(target, points=coordinates, cells=cells, domain=domain, t_import=_IMPORT_SECONDS, t_fill=fill_seconds)
    return 0


if __name__ == "__main__":
    try:
        status = main(sys.argv[1], sys.argv[2])
    except Exception as error:  # a failure Netgen raises (not an abort): named on stderr
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        status = 2
    sys.exit(status)
