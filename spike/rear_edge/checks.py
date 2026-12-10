"""SPIKE: polygon checks for ADR 026's review (no FEM).

1. The star's exact entropy solution: the area of {x : dist(x, Ω0) <= 0.5 t}, Ω0 = {r < 0.8 + 0.15 cos 7θ}, on a fine
   grid, at the times the runs record.
2. The corner rule on a shrinking and a growing circle (uniform normal speed): its departure from the continuum
   (the circle's exact radius) per step, against the number of nodes N: O(θ²) = O(1/N²)?
3. The corner rule under a rigid translation u = (1, 0) (a material motion, not a normal law): the shape's deformation.
4. The Akima slide (and the spline) on a translated and a dilated polygon: nodes left in place to round-off?
5. A sawtooth of amplitude A on a flat front retracting at speed F: the rule's extra speed at the shock nodes,
   O(A²) (neutral at linear order).
"""

import sys

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from run import _akima_slide  # noqa: E402

sys.path.insert(0, "/Users/jimschaff/Documents/workspace/vcell-fenics/.claude/worktrees/agent-a42b94ebba17cdc10/src")
from vcell_fenics.backend.discrete import _arc_fractions, _slid_to_fractions  # noqa: E402


def rule(p: np.ndarray, u: np.ndarray, cap: float = 4.0) -> np.ndarray:
    """The prototype's corner rule (run.py), on a CCW polygon p with node velocities u."""
    e1 = p - np.roll(p, 1, axis=0)
    e2 = np.roll(p, -1, axis=0) - p
    turn = np.arctan2(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0], (e1 * e2).sum(1))
    n_after = np.column_stack([e2[:, 1], -e2[:, 0]]) / np.linalg.norm(e2, axis=1)[:, None]
    n_before = np.roll(n_after, 1, axis=0)
    chord = np.roll(p, -1, axis=0) - np.roll(p, 1, axis=0)
    n = np.column_stack([chord[:, 1], -chord[:, 0]])
    n /= np.linalg.norm(n, axis=1)[:, None]
    f = (u * n).sum(1)
    tangential = u - f[:, None] * n
    shock = turn * f < 0
    bis = n_before + n_after
    scale = 1 + (n_before * n_after).sum(1)
    factor = np.linalg.norm(bis, axis=1) / scale
    out = u.copy()
    ok = shock & (factor <= cap)
    out[ok] = tangential[ok] + f[ok, None] * bis[ok] / scale[ok, None]
    return out


def circle(n: int, r: float = 1.0) -> np.ndarray:
    th = 2 * np.pi * np.arange(n) / n
    return np.column_stack([r * np.cos(th), r * np.sin(th)])


print("1. star, exact entropy area of {dist(x, Ω0) <= 0.5 t}")
th = np.linspace(0, 2 * np.pi, 200000, endpoint=False)
rb = 0.8 + 0.15 * np.cos(7 * th)
tree = cKDTree(np.column_stack([rb * np.cos(th), rb * np.sin(th)]))
g = np.linspace(-2.0, 2.0, 2001)
X, Y = np.meshgrid(g, g)
pts = np.column_stack([X.ravel(), Y.ravel()])
inside = np.hypot(pts[:, 0], pts[:, 1]) < 0.8 + 0.15 * np.cos(7 * np.arctan2(pts[:, 1], pts[:, 0]))
dist = np.where(inside, 0.0, tree.query(pts)[0])
cell = (g[1] - g[0]) ** 2
for t in (0.0, 0.1, 0.3, 0.5, 1.0, 1.2):
    print(f"   t = {t}: {np.count_nonzero(dist <= 0.5 * t) * cell:.4f}")

print("2. a circle under a uniform normal speed F = ±1, one step dt = 0.01: radius error per step")
for sgn, name in ((-1.0, "shrinking"), (1.0, "growing")):
    for n in (40, 80, 160):
        p = circle(n)
        u = sgn * p / np.linalg.norm(p, axis=1)[:, None]
        q = p + 0.01 * rule(p, u)
        err = np.abs(np.linalg.norm(q, axis=1) - (1 + sgn * 0.01)).max()
        print(f"   {name} N = {n}: max |r - exact| = {err:.3e}")

print("3. rigid translation u = (1, 0), one step dt = 0.01, N = 80: max departure from the translated polygon")
p = circle(80)
u = np.tile([1.0, 0.0], (80, 1))
q = p + 0.01 * rule(p, u)
print(f"   with the rule: {np.abs(q - (p + [0.01, 0.0])).max():.3e} (without: 0)")

print("4. the slides on a translated and a dilated polygon (nodes at their fractions): max node move")
p = circle(60) * np.array([1.0, 0.6])
f = _arc_fractions(p)
for name, q in (("translated", p + [0.3, -0.2]), ("dilated", 1.7 * p)):
    print(f"   {name}: spline {np.abs(_slid_to_fractions(q, f) - q).max():.1e}, Akima {np.abs(_akima_slide(q, f) - q).max():.1e}")

print("5. a sawtooth of amplitude A on a flat front retracting at F = -1 (nodes spaced 0.1): the rule's extra normal")
print("   speed at the shock nodes")
for amp in (0.001, 0.002, 0.004):
    x = np.arange(0, 4.0, 0.1)
    y = amp * (-1.0) ** np.arange(len(x))
    # close the curve far below so the polygon is CCW with the sawtooth on top, outward normal +y
    p = np.vstack([np.column_stack([x, y])[::-1], [[0.0, -3.0], [3.9, -3.0]]])[::-1]
    p = np.vstack([np.column_stack([x, y]), [[3.9, -3.0], [0.0, -3.0]]])
    if np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]) < 0:
        p = p[::-1]
    u = np.tile([0.0, -1.0], (len(p), 1))
    extra = rule(p, u)[:, 1] - u[:, 1]
    mid = np.where((p[:, 1] > -1) & (p[:, 0] > 0.5) & (p[:, 0] < 3.4))[0]
    peaks = mid[p[mid, 1] > 0]
    valleys = mid[p[mid, 1] < 0]
    print(f"   A = {amp}: extra speed at peaks {np.abs(extra[peaks]).max():.2e}, at valleys {np.abs(extra[valleys]).max():.2e}")
