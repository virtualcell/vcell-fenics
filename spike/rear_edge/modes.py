"""SPIKE: the linear growth rate of a boundary mode under E4's force balance, with m frozen.

python modes.py CASE H [m-profile]   (m-profile: "init" or "rear")

Perturb the cell's boundary nodes normally by eps*cos(k*theta), solve v, and project the change of the normal
velocity v.n onto the mode: lambda_k = d(v_n)_k / d(eps). lambda > 0 grows (the shape is unstable at that
wavelength, whatever the time step); lambda < 0 decays at that rate, and an explicit step is stable only while
|lambda| dt stays inside its stability interval (2 for the midpoint rule on a real negative lambda).
The front's uniform normal term g(A) n adds nothing at first order for k >= 1 (area is kept to first order).
"""

from __future__ import annotations

import json
import sys

import numpy as np
from dolfinx import fem, mesh as dmesh

from vcell_fenics.backend.cell_force_balance import assemble_cell_force_balance, build_members_mesh
from vcell_fenics.backend.multi_compartment import realize_multi_compartment
from vcell_fenics.formalism import load_dict

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from run import E4, disk  # noqa: E402


def main() -> None:
    case, h = sys.argv[1], float(sys.argv[2])
    profile = sys.argv[3] if len(sys.argv) > 3 else "init"
    records = [json.loads(line) for line in E4.read_text().splitlines() if line.strip()]
    md = load_dict(next(r for r in records if r["case"] == case)["fenics"])
    params = {p.name: p.value for p in md.parameters if getattr(p, "value", None) is not None}
    geometry = realize_multi_compartment(disk(), h=h)
    members, tags = build_members_mesh(md, geometry)
    msh = members.mesh
    Q = fem.functionspace(msh, ("Lagrange", 1))
    m = fem.Function(Q)
    grad = float(params.get("grad", -0.075))
    base = {"e4_zs": 0.75, "e4_zv": 2.0, "e4_zs0": 0.125}[case]
    if profile == "init":
        m.interpolate(lambda x: base + grad * x[0])
    elif profile.startswith("uniform"):  # uniformP: m = P everywhere
        level = float(profile[7:])
        m.interpolate(lambda x: level + 0.0 * x[0])
    else:  # rearP: a rear band like E4's transient, peak P at the rear, width 0.3, background 0.1
        peak = float(profile[4:])
        m.interpolate(lambda x: 0.1 + (peak - 0.1) * np.exp(-((x[0] + 1.0) ** 2 + x[1] ** 2) / 0.09))
    balance = assemble_cell_force_balance(md, geometry, prebuilt=(members, tags), fields={"m": m})
    msh.topology.create_connectivity(msh.topology.dim - 1, msh.topology.dim)
    msh.topology.create_connectivity(0, msh.topology.dim)
    bfacets = dmesh.exterior_facet_indices(msh.topology)
    bverts = np.unique(dmesh.compute_incident_entities(msh.topology, bfacets, msh.topology.dim - 1, 0))
    # vertex -> geometry node
    node = dmesh.entities_to_geometry(msh, 0, bverts.astype(np.int32)).ravel()
    x0 = msh.geometry.x.copy()
    pts = x0[node, :2]
    theta = np.arctan2(pts[:, 1], pts[:, 0])
    order = np.argsort(theta)
    node, pts, theta = node[order], pts[order], theta[order]
    normal = pts / np.linalg.norm(pts, axis=1)[:, None]
    nb = len(node)
    V = balance.velocity.function_space
    dofx = V.tabulate_dof_coordinates()[:, :2]
    from scipy.spatial import cKDTree

    _, dof = cKDTree(dofx).query(pts)
    bs = V.dofmap.index_map_bs

    def vn() -> np.ndarray:
        v = balance.solve(0.0).x.array.reshape(-1, bs)
        return (v[dof, :2] * normal).sum(axis=1)

    base = vn()
    eps = 1.0e-5
    print(f"{case} h={h} profile={profile} boundary nodes {nb}; base v_n range [{base.min():.3g}, {base.max():.3g}]")
    print(f"{'k':>4} {'wavelength':>10} {'lambda':>10} {'lambda*h':>10}")
    ks = sorted(set([1, 2, 3, 4, 6, 8, 12, 16, nb // 4, nb // 3, nb // 2]))
    out = []
    for k in ks:
        # k = N/2: the node-to-node zigzag (for odd N the alternating sequence wraps with two equal neighbours, so
        # the angular mode is used instead)
        if k < nb // 2 or nb % 2:
            mode = np.cos(k * theta)
        else:
            mode = np.cos(np.pi * np.arange(nb))
        msh.geometry.x[:] = x0
        msh.geometry.x[node, :2] += eps * mode[:, None] * normal
        dv = vn() - base
        lam = float(dv @ mode / (eps * mode @ mode))
        wl = 2 * np.pi / k if k < nb // 2 else 2 * np.mean(np.linalg.norm(np.diff(pts, axis=0), axis=1))
        out.append((k, wl, lam))
        print(f"{k:4d} {wl:10.4f} {lam:10.4g} {lam * h:10.4g}")
    msh.geometry.x[:] = x0
    # also: the zigzag localized at the rear (a few alternating nodes around theta = pi)
    rear = np.argmin(np.abs(np.abs(theta) - np.pi))
    loc = np.zeros(nb)
    for j in range(-3, 4):
        loc[(rear + j) % nb] = (-1.0) ** j
    msh.geometry.x[node, :2] += eps * loc[:, None] * normal
    dv = vn() - base
    lam = float(dv @ loc / (eps * loc @ loc))
    print(f"rear-localized zigzag (7 nodes): lambda {lam:.4g}, lambda*h {lam * h:.4g}")
    msh.geometry.x[:] = x0


if __name__ == "__main__":
    main()
