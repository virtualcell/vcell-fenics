"""SPIKE (ADR 028 decision 1.1 (b)): Netgen's volume fill of a labelled 3D skeleton, in a freshly spawned
interpreter. Run as a script by path (``sys.executable netgen_child.py in.npz out.npz``), never imported by the
solver: it imports only numpy and netgen.meshing, so an abort inside Netgen ends this process, not the solver's.

in.npz: points (n, 3) float64, elements (m, 3) int32 (0-based), domin (m,), domout (m,) int32 (Netgen domain
numbers, 0 outside the box), h. out.npz: points, cells (0-based), domain per tetrahedron; or no file on failure
(the reason on stderr, exit status 2).
"""

import sys
import time

import numpy as np

t0 = time.perf_counter()
from netgen.meshing import FaceDescriptor  # noqa: E402
from netgen.meshing import Mesh as NetgenMesh  # noqa: E402

t_import = time.perf_counter() - t0


def main(src: str, dst: str) -> int:
    data = np.load(src)
    points, elements = data["points"], data["elements"]
    domin, domout, h = data["domin"], data["domout"], float(data["h"])
    mesh = NetgenMesh(dim=3)
    mesh.AddPoints(np.ascontiguousarray(points, dtype=np.float64))
    pair = np.stack([domin, domout], axis=1)
    for k, (a, b) in enumerate(np.unique(pair, axis=0).tolist()):
        chosen = (domin == a) & (domout == b)
        fd = mesh.Add(FaceDescriptor(surfnr=k + 1, domin=int(a), domout=int(b), bc=k + 1))
        mesh.AddElements(dim=2, index=fd, data=np.ascontiguousarray(elements[chosen], dtype=np.int32), base=0)
    t1 = time.perf_counter()
    mesh.GenerateVolumeMesh(maxh=h)
    t_fill = time.perf_counter() - t1
    if not len(mesh.Elements3D()):
        print("Netgen returned no tetrahedra", file=sys.stderr)
        return 2
    coords = np.array(mesh.Coordinates(), dtype=np.float64, copy=True)
    el = mesh.Elements3D().NumPy()
    cells = np.array(el["nodes"][:, :4], dtype=np.int64, copy=True) - 1
    domain = np.array(el["index"], dtype=np.int32, copy=True)
    np.savez(dst, points=coords, cells=cells, domain=domain, t_import=t_import, t_fill=t_fill)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
