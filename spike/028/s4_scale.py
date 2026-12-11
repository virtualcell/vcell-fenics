"""S4 (ADR 028 spike): one 3D partition remesh end to end at scale, serial: realize the furrow partition (CSG) at h,
one solver build and a stride on it, then the increment-1 remesh (skeleton, pre-checks, the Netgen child, the mesh
distribution, tagging and submeshes), every species transferred (per compartment and the membrane identity), and
the solver rebuilt on the new mesh. Times and peak RSS (this process; the child separately).

Usage: s4_scale.py h
"""

import resource
import sys
import time
from pathlib import Path

from dolfinx import fem
from mpi4py import MPI

HERE = Path(__file__).resolve().parent
from vcell_fenics.backend import partition_remesh_3d as p3  # noqa: E402
from vcell_fenics.backend.multi_compartment import (  # noqa: E402
    SPIKE_TIMES,
    integrate_multi_compartment,
    realize_multi_compartment,
)
from vcell_fenics.backend.partition_remesh import transfer_compartment  # noqa: E402
from vcell_fenics.cli import load_pair  # noqa: E402


def rss() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30  # bytes on macOS


h = float(sys.argv[1])
model = load_pair(HERE / "furrow_math.yaml", HERE / "furrow_geom.yaml")
t0 = time.perf_counter()
g = realize_multi_compartment(model.geometry, h=h, comm=MPI.COMM_WORLD)
n = g.parent_mesh.topology.index_map(3).size_local
print(f"h={h}: realized {n} tets in {time.perf_counter() - t0:.1f}s; peak RSS {rss():.2f} GB", flush=True)
t0 = time.perf_counter()
res = integrate_multi_compartment(
    model.math, g, t_final=0.05, motion_membrane="pm", stride_ends=[0.05], dt_initial=0.05
)
print(
    f"  solver build {SPIKE_TIMES['build']:.1f}s, one stride {time.perf_counter() - t0 - SPIKE_TIMES['build']:.1f}s; "
    f"peak RSS {rss():.2f} GB",
    flush=True,
)
t0 = time.perf_counter()
new = p3.remesh_partition_3d(g, model.geometry, h=h, comm=MPI.COMM_WORLD)
t_remesh = time.perf_counter() - t0
print(
    f"  remesh {t_remesh:.1f}s: " + ", ".join(f"{k} {v:.4g}" for k, v in p3.LAST.items()) + f"; peak RSS {rss():.2f} GB",
    flush=True,
)
t0 = time.perf_counter()
initial = {}
for sub, names in (("ec", ["w"]), ("pm", ["rho"])):
    old = {nm: res.fields[nm] for nm in names}
    if sub in new.compartments:
        V = fem.functionspace(new.compartments[sub].mesh, ("Lagrange", 1))
        moved, kinds = transfer_compartment(old, V)
    else:
        V = fem.functionspace(new.membranes[sub].mesh, ("Lagrange", 1))
        moved = p3.transfer_membrane_3d(old, V)
    initial |= moved
t_transfer = time.perf_counter() - t0
print(f"  transfer {t_transfer:.1f}s; peak RSS {rss():.2f} GB", flush=True)
t0 = time.perf_counter()
res2 = integrate_multi_compartment(
    model.math, new, t_final=0.1, motion_membrane="pm", stride_ends=[0.1], dt_initial=0.05, t_start=0.05, initial=initial
)
print(
    f"  solver rebuild {SPIKE_TIMES['build']:.1f}s, one stride {time.perf_counter() - t0 - SPIKE_TIMES['build']:.1f}s; "
    f"peak RSS {rss():.2f} GB; child peak RSS "
    f"{resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 2**30:.2f} GB",
    flush=True,
)
