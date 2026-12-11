"""Usage: skel3d.py h stretch twist kink (the abort: `skel3d.py 0.1 1.0 0 1.6`). Feasibility probe for ADR 028 decision 1 (a): re-fill a 3D partition from its own skeleton triangles."""
import sys, time
import numpy as np
from netgen.csg import CSGeometry, OrthoBrick, Sphere, Pnt
from vcell_fenics.backend.label_surfaces import LabelBoundary
from vcell_fenics.backend.realize import _netgen_from_surfaces

h = float(sys.argv[1]) if len(sys.argv) > 1 else 0.1
stretch = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
geo = CSGeometry()
box = OrthoBrick(Pnt(-1, -1, -1), Pnt(1, 1, 1))
ball = Sphere(Pnt(0, 0, 0), 0.5)
geo.Add(ball)
geo.Add(box - ball)
t0 = time.perf_counter()
ng = geo.GenerateMesh(maxh=h)
x = np.array(ng.Coordinates(), dtype=float)
E = ng.Elements3D().NumPy()
cells = np.array(E["nodes"][:, :4], dtype=np.int64) - 1
mat = np.array(E["index"], dtype=np.int64) - 1  # region 0 ball, 1 outside
print(f"realized: {len(x)} points, {len(cells)} tets in {time.perf_counter()-t0:.2f}s")

def vol(x, c):
    a, b, cc, d = (x[c[:, k]] for k in range(4))
    return np.einsum("ij,ij->i", np.cross(b - a, cc - a), d - a) / 6.0

# deform: move the membrane's nodes (and blend into the interior) by a non-uniform map, a crude "front move"
r = np.linalg.norm(x, axis=1)
if stretch != 1.0:
    r = np.linalg.norm(x, axis=1)
    w = np.clip(1.0 - np.abs(r - 0.5) / 0.4, 0.0, 1.0)  # 1 on the membrane, 0 beyond 0.4 from it
    # a non-uniform normal move: the upper pole bulges out by (stretch - 1) * 0.5, the lower pole stays
    cos = x[:, 2] / np.maximum(r, 1e-12)
    disp = ((stretch - 1.0) * 0.5 * w * (1.0 + cos) / 2.0 * 0.5)[:, None] * x / np.maximum(r, 1e-12)[:, None]
    x = x + disp
    print("membrane max displacement", np.abs(disp).max())
kink = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0
if kink:  # the first probe's case: x stretched by `kink` on the upper half only, a kink across z = 0 (it aborted)
    r = np.linalg.norm(x, axis=1)
    w = np.clip(1.0 - np.abs(r - 0.5) / 0.4, 0.0, 1.0)
    x = x.copy(); x[:, 0] += (kink - 1.0) * x[:, 0] * w * (x[:, 2] > 0)
    print("kink", kink, flush=True)
twist = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
if twist:
    r = np.linalg.norm(x, axis=1)
    w = np.clip(1.0 - np.abs(r - np.median(r[np.abs(r-0.5)<0.2])) / 0.4, 0.0, 1.0)
    ang = twist * w * np.clip(x[:, 2] / 0.5, -1, 1)  # a twist about z, opposite on the two hemispheres
    c, s_ = np.cos(ang), np.sin(ang)
    x = np.stack([c * x[:, 0] - s_ * x[:, 1], s_ * x[:, 0] + c * x[:, 1], x[:, 2]], axis=1)
    print("twist", twist, flush=True)
v = vol(x, cells)
print(f"min |vol| {np.abs(v).min():.3e}, inverted {(np.sign(v) != np.sign(v[0])).sum()}", flush=True)
local = np.array([[1, 2, 3, 0], [0, 2, 3, 1], [0, 1, 3, 2], [0, 1, 2, 3]])
faces = cells[:, local[:, :3]].reshape(-1, 3)
apex = cells[:, local[:, 3]].ravel()
region = np.repeat(mat, 4)
key = np.sort(faces, axis=1)
_, inv, counts = np.unique(key, axis=0, return_inverse=True, return_counts=True)
inv = inv.ravel()
els, pairs = [], []
lo, hi = x.min(0), x.max(0)
order = np.argsort(inv, kind="stable")
starts = np.concatenate([[0], np.cumsum(counts)])
for f in range(len(counts)):
    idx = order[starts[f]:starts[f + 1]]
    if counts[f] == 1:
        i = idx[0]
        tri = faces[i]
        c = x[tri].mean(0)
        k = None
        for ax in range(3):
            if abs(c[ax] - lo[ax]) < 1e-9: k = 2 * ax
            if abs(c[ax] - hi[ax]) < 1e-9: k = 2 * ax + 1
        a, b = region[i], -(k + 1)
    else:
        i, j = idx
        if region[i] == region[j]:
            continue
        tri = faces[i]
        a, b = region[i], region[j]
    n = np.cross(x[tri[1]] - x[tri[0]], x[tri[2]] - x[tri[0]])
    if np.dot(n, x[apex[i]] - x[tri[0]]) > 0:  # normal points into a's tet: flip so it points from a out
        tri = tri[::-1]
    els.append(tri); pairs.append((a, b))
els = np.array(els); pairs = np.array(pairs)
used, li = np.unique(els, return_inverse=True)
bd = LabelBoundary(dim=3, points=x[used].copy(), elements=li.reshape(-1, 3).astype(np.int64), pairs=pairs.astype(np.int64))
mt = els[pairs[:,1]>=0]
A = 0.5*np.linalg.norm(np.cross(x[mt[:,1]]-x[mt[:,0]], x[mt[:,2]]-x[mt[:,0]]),axis=1)
L2 = sum(np.sum((x[mt[:,i]]-x[mt[:,j]])**2,axis=1) for i,j in ((0,1),(1,2),(2,0)))
q = 4*np.sqrt(3)*A/L2
print(f"membrane triangle quality min {q.min():.3f} median {np.median(q):.3f}", flush=True)
from vcell_fenics.backend.remesh_3d import _sharpest_fold
from vcell_fenics.backend.label_surfaces import element_measures
mo = mt.copy(); mo[pairs[pairs[:,1]>=0][:,0]==1] = mo[pairs[pairs[:,1]>=0][:,0]==1][:, ::-1]
print(f"sharpest fold cos (membrane) {_sharpest_fold(x, mo):.3f}; smallest skeleton triangle area {element_measures(x, els).min():.2e}", flush=True)
print(f"skeleton: {len(els)} triangles ({(pairs[:,1]>=0).sum()} membrane)")
t0 = time.perf_counter()
pts, c2, m2 = _netgen_from_surfaces(bd, h)
t1 = time.perf_counter() - t0
v2 = vol(pts, c2)
for r in (0, 1):
    print(f"region {r}: old vol {np.abs(v[mat==r]).sum():.15f} new {np.abs(v2[m2==r+1]).sum():.15f}")
print(f"refilled: {len(pts)} points, {len(c2)} tets in {t1:.2f}s; min |vol| {np.abs(v2).min():.3e}; "
      f"skeleton vertices kept: {np.isin(np.round(x[used],12).view([('',float)]*3), np.round(pts,12).view([('',float)]*3)).all()}")
# are the skeleton's triangles exactly the new mesh's region-boundary and box faces?
f2 = c2[:, local[:, :3]].reshape(-1, 3)
r2 = np.repeat(m2, 4)
k2 = np.sort(f2, axis=1)
u2, inv2, cnt2 = np.unique(k2, axis=0, return_inverse=True, return_counts=True)
inv2 = inv2.ravel()
o2 = np.argsort(inv2, kind="stable"); s2 = np.concatenate([[0], np.cumsum(cnt2)])
bfaces = []
for f in range(len(cnt2)):
    idx = o2[s2[f]:s2[f+1]]
    if cnt2[f] == 1 or r2[idx[0]] != r2[idx[1]]:
        bfaces.append(np.sort(np.round(pts[u2[f]], 12), axis=0).ravel())
old_faces = np.sort(np.round(bd.points[bd.elements], 12), axis=1).reshape(len(bd.elements), -1)
newset = {tuple(r) for r in np.array(bfaces)}
oldset = {tuple(r) for r in old_faces}
print(f"skeleton faces {len(oldset)}, new boundary faces {len(newset)}, identical: {newset == oldset}")
from vcell_fenics.core.supermesh import mass_matrix, mixed_mass_matrix, project
for r in (0, 1):
    oc = cells[mat == r]; nc = c2[m2 == r + 1]
    ou, oi = np.unique(oc, return_inverse=True); nu, ni = np.unique(nc, return_inverse=True)
    ox, ocl = x[ou], oi.reshape(-1, 4).astype(np.int64); nx_, ncl = pts[nu], ni.reshape(-1, 4).astype(np.int64)
    t0 = time.perf_counter()
    B, _ = mixed_mass_matrix(ox, ocl, nx_, ncl); Mn = mass_matrix(nx_, ncl); Mo = mass_matrix(ox, ocl)
    tb = time.perf_counter() - t0
    for name, f in (("linear", lambda p: 1 + p[:, 0] - 2 * p[:, 1] + 0.5 * p[:, 2]), ("gauss", lambda p: np.exp(-20 * ((p[:, 0]-0.3)**2 + p[:, 1]**2 + p[:, 2]**2)))):
        co = f(ox); cn = project(ox, ocl, co, nx_, ncl, mixed=B, mass=Mn)
        to, tn = Mo.sum(axis=0).A1 @ co, Mn.sum(axis=0).A1 @ cn
        print(f"region {r} {name}: {len(ocl)}->{len(ncl)} tets, B in {tb:.2f}s, total rel change {abs(tn-to)/abs(to):.1e}, "
              f"linear err {np.abs(cn - f(nx_)).max() if name=='linear' else float('nan'):.1e}")
