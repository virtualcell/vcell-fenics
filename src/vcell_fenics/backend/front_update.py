"""The front update of a 2D moving partition's membrane: its law's kind, the entropy corner rule, the slide (ADR 026).

A moving front is a closed polygon of nodes (the membrane, in 2D). Each move gives every node a velocity from the
front's law, moves it, and slides the nodes back along the moved curve to the fractions of its length they had as
built (ADR 014 decision 4). ADR 026 changes two things, for **normal-law fronts** only (`front_law`):

- **The entropy corner rule** (decision 1). Where the front's normal motion compresses a corner (a convex corner
  retracting or a concave one advancing: ``turn · F < 0``), the node's normal part ``F n`` is replaced by
  ``F (n₁ + n₂) / (1 + n₁·n₂)``, which moves both adjacent edges at their normal speed ``F`` (the corner a shock,
  Huygens' principle: Osher and Sethian 1988; Sethian 1999, cited second hand); the factor ``1/cos(θ/2)`` is capped
  at `CORNER_CAP`, the capped nodes counted. Where the motion opens a corner the node's motion is kept. The rule is
  ``O(h²)``-consistent with the continuum law on a smooth front (not the identity: a shrinking circle's nodes are
  all on the shock side) and exact on an expanding convex one.
- **A non-overshooting slide** (`slide_akima`, Akima 1970, cited second hand): the nodes slide along a local
  interpolant of each coordinate against arc length instead of the periodic cubic spline, which overshoots at the
  corner a retracting front forms and writes an odd–even mode back into the front every move (ADR 026 Context).
  `slide_pchip` (shape-preserving) is decision 3's alternative.

Other fronts (a material membrane, a free growing front, a translation or rotation) keep the cubic-spline slide and
no rule: the rule assumes one normal speed at both edges of a node, which a rigid or material motion does not have.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from vcell_fenics.formalism.expr import BinaryOp, Expr, FunctionCall, IndexAccess, Name, UnaryOp, VectorLiteral
from vcell_fenics.formalism.parser import parse

Floats = NDArray[np.float64]

CORNER_CAP = 4.0
"""The corner rule's speed factor ``1/cos(θ/2)`` is capped here: a turning angle above about 151° (an interior angle
below about 29°) moves along its bisector at four times the normal speed (ADR 026 decision 3)."""

_NORMAL = "geom.normal"

LawKind = Literal["normal", "held"]


@dataclass(frozen=True)
class FrontLaw:
    """A normal-law front (ADR 026 decision 2): ``s * geom.normal`` (``kind == "normal"``), or
    ``trace(v) + s * geom.normal`` with ``v`` held at zero on the moving membrane (``kind == "held"``, ``held``
    naming ``v``)."""

    kind: LawKind
    held: str | None = None


def _names(expr: Expr) -> set[str]:
    """Every name `expr` reads, a `trace(X)`'s `X` included."""

    if isinstance(expr, Name):
        return {expr.name}
    if isinstance(expr, FunctionCall):
        return set().union(*(_names(a) for a in expr.args)) if expr.args else set()
    if isinstance(expr, UnaryOp):
        return _names(expr.operand)
    if isinstance(expr, BinaryOp):
        return _names(expr.left) | _names(expr.right)
    if isinstance(expr, IndexAccess):
        return _names(expr.base) | _names(expr.index)
    if isinstance(expr, VectorLiteral):
        return set().union(*(_names(c) for c in expr.components)) if expr.components else set()
    return set()


def _normal_count(expr: Expr) -> int:
    """How often `geom.normal` appears in `expr`."""

    if isinstance(expr, Name):
        return int(expr.name == _NORMAL)
    if isinstance(expr, FunctionCall):
        return sum(_normal_count(a) for a in expr.args)
    if isinstance(expr, UnaryOp):
        return _normal_count(expr.operand)
    if isinstance(expr, BinaryOp):
        return _normal_count(expr.left) + _normal_count(expr.right)
    if isinstance(expr, IndexAccess):
        return _normal_count(expr.base) + _normal_count(expr.index)
    if isinstance(expr, VectorLiteral):
        return sum(_normal_count(c) for c in expr.components)
    return 0


def _is_factor_of_normal(expr: Expr) -> bool:
    """Whether `expr` is a product with `geom.normal` as one plain factor: reached from the top through products
    (either side), a quotient's numerator and unary signs only (`s * geom.normal`, `geom.normal * k * 2`,
    `-geom.normal * s / 2`)."""

    if isinstance(expr, Name):
        return expr.name == _NORMAL
    if isinstance(expr, UnaryOp) and expr.op in ("+", "-"):
        return _is_factor_of_normal(expr.operand)
    if isinstance(expr, BinaryOp) and expr.op == "*":
        return _is_factor_of_normal(expr.left) or _is_factor_of_normal(expr.right)
    if isinstance(expr, BinaryOp) and expr.op == "/":
        return _is_factor_of_normal(expr.left)
    return False


def _speed_times_normal(expr: Expr) -> bool:
    """Whether `expr` is a scalar speed times `geom.normal`, the normal appearing once, as a plain factor."""

    return _normal_count(expr) == 1 and _is_factor_of_normal(expr)


def _trace_of(expr: Expr) -> str | None:
    if isinstance(expr, FunctionCall) and expr.callee == "trace" and len(expr.args) == 1:
        arg = expr.args[0]
        if isinstance(arg, Name):
            return arg.name
    return None


def front_law(velocity: str, *, solved: frozenset[str], held: frozenset[str]) -> FrontLaw | None:
    """The kind of the front law `velocity` (ADR 026 decision 2), or None if it is not a normal law.

    `solved` names the solved velocities the front may read (a cell force balance's `v`); `held` those of them held at
    zero on the whole moving membrane by a strong Dirichlet condition on that membrane. The scalar speed `s` may read
    species, `trace(m)`, `sim.t`, `region_size` and parameters, but neither `geom.normal` (a speed that depends on
    the normal, `F(n)`, has no single speed at both edges of a node) nor a solved velocity (a normal projection of a
    material velocity is a material motion).

    The accepted forms: a product with `geom.normal` as one plain factor and scalar factors on either side, quotients
    and signs (`s * geom.normal`, `geom.normal * k * 2`, `-k * geom.normal / 2`); and `trace(v) ± that`, or
    `that + trace(v)`. Anything else is not classified (the safe side: today's update)."""

    expr = parse(velocity)

    def speed_ok(term: Expr) -> bool:
        return _speed_times_normal(term) and not (_names(term) & solved)

    if speed_ok(expr):
        return FrontLaw("normal")
    if isinstance(expr, BinaryOp) and expr.op in ("+", "-"):
        pairs = [(expr.left, expr.right)] + ([(expr.right, expr.left)] if expr.op == "+" else [])
        for trace, rest in pairs:
            v = _trace_of(trace)
            if v is not None and v in held and speed_ok(rest):
                return FrontLaw("held", v)
    return None


def mentions_normal(velocity: str) -> bool:
    """Whether the front law `velocity` reads `geom.normal` (for a note when it is not classified a normal law)."""

    return _normal_count(parse(velocity)) > 0


def _orientation(points: Floats) -> float:
    """+1 for a counterclockwise polygon, -1 for a clockwise one."""

    x, y = points[:, 0], points[:, 1]
    return 1.0 if float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)) > 0.0 else -1.0


def edge_normals(points: Floats) -> tuple[Floats, Floats]:
    """Each node's outward unit normals of the edge before it and the edge after it."""

    ccw = _orientation(points)
    after = np.roll(points, -1, axis=0) - points
    n_after = ccw * np.column_stack([after[:, 1], -after[:, 0]]) / np.linalg.norm(after, axis=1)[:, None]
    return np.roll(n_after, 1, axis=0), n_after


def vertex_normals(points: Floats) -> Floats:
    """Each node's outward unit normal, perpendicular to the chord between its neighbours: the area-weighted mean of
    its two edges' normals, as the membrane's `geom.normal` (`BoundaryNormal`) is on a polygon."""

    ccw = _orientation(points)
    chord = np.roll(points, -1, axis=0) - np.roll(points, 1, axis=0)
    n = ccw * np.column_stack([chord[:, 1], -chord[:, 0]])
    result: Floats = n / np.linalg.norm(n, axis=1)[:, None]
    return result


def turning_angles(points: Floats) -> Floats:
    """Each node's turning angle, positive at a convex corner, negative at a concave one."""

    before = points - np.roll(points, 1, axis=0)
    after = np.roll(points, -1, axis=0) - points
    cross = before[:, 0] * after[:, 1] - before[:, 1] * after[:, 0]
    turn: Floats = _orientation(points) * np.arctan2(cross, np.einsum("ij,ij->i", before, after))
    return turn


def entropy_corner(points: Floats, velocity: Floats, cap: float = CORNER_CAP) -> tuple[Floats, int, int]:
    """The corner rule (the module docstring) on the closed polygon `points` with node velocities `velocity`: the
    corrected velocities, the number of shock nodes and the number of them capped."""

    n = vertex_normals(points)
    n_before, n_after = edge_normals(points)
    f = np.einsum("ij,ij->i", velocity, n)
    tangential = velocity - f[:, None] * n
    shock = turning_angles(points) * f < 0.0
    bisector = n_before + n_after
    scale = 1.0 + np.einsum("ij,ij->i", n_before, n_after)
    cusp = scale < 1.0e-12  # opposite edge normals: an exact cusp, its speed unbounded, so capped
    factor = np.linalg.norm(bisector, axis=1) / np.where(cusp, 1.0, scale)
    exact = shock & ~cusp & (factor <= cap)
    capped = shock & (cusp | (factor > cap))
    corrected = np.array(velocity, dtype=np.float64, copy=True)
    corrected[exact] = tangential[exact] + f[exact, None] * bisector[exact] / scale[exact, None]
    if capped.any():
        length = np.linalg.norm(bisector[capped], axis=1)
        # along the bisector, or the vertex normal at an exact cusp, where the bisector vanishes
        unit = np.where(
            (length > 1.0e-12)[:, None], bisector[capped] / np.maximum(length, 1.0e-300)[:, None], n[capped]
        )
        corrected[capped] = tangential[capped] + (cap * f[capped])[:, None] * unit
    return corrected, int(np.count_nonzero(shock)), int(np.count_nonzero(capped))


def _arc(points: Floats) -> tuple[Floats, Floats, float]:
    closed = np.vstack([points, points[:1]])
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(closed, axis=0), axis=1))])
    return closed, arc, float(arc[-1])


def _targets(arc: Floats, length: float, fractions: Floats) -> Floats:
    """Each node's arc-length target: its fraction of the length, offset by the mean of the current offsets (the
    nodes keep their place on average, as `discrete._slid_to_fractions`)."""

    target = fractions * length
    result: Floats = (target + np.mean(arc[:-1] - target)) % length
    return result


_WRAP = 4  # nodes wrapped onto each end to make a local interpolant periodic


def _slide_local(points: Floats, fractions: Floats, kind: Literal["akima", "pchip"]) -> Floats:
    from scipy.interpolate import Akima1DInterpolator, PchipInterpolator

    _, arc, length = _arc(points)
    target = _targets(arc, length, fractions)
    n = len(points)
    index = np.arange(-_WRAP, n + _WRAP + 1)
    s = arc[index % n] + length * np.floor_divide(index, n)
    s[index == n] = length
    xy = points[index % n]
    curve = Akima1DInterpolator(s, xy, axis=0) if kind == "akima" else PchipInterpolator(s, xy, axis=0)
    result: Floats = np.asarray(curve(target), dtype=np.float64)
    return result


def slide_akima(points: Floats, fractions: Floats) -> Floats:
    """The nodes of the closed curve through `points`, slid along a periodic Akima interpolant of each coordinate
    against arc length to their `fractions` of its length (periodic by wrapping `_WRAP` nodes each side). Local and
    free of a cubic spline's overshoot at a corner; a rigid motion or a uniform dilation leaves the nodes in place."""

    return _slide_local(points, fractions, "akima")


def slide_pchip(points: Floats, fractions: Floats) -> Floats:
    """As `slide_akima` with a shape-preserving PCHIP interpolant (ADR 026 decision 3's alternative)."""

    return _slide_local(points, fractions, "pchip")


def ordered_loop(edges: NDArray[np.int64]) -> NDArray[np.int64]:
    """The nodes of a closed curve given as its edges (node pairs), in order around it. Raises ValueError unless the
    edges form one closed loop (every node on exactly two edges, one component)."""

    if edges.size == 0:
        raise ValueError("the front has no edges")
    nodes, inverse = np.unique(edges, return_inverse=True)
    pairs = inverse.reshape(edges.shape)
    degree = np.bincount(pairs.ravel(), minlength=len(nodes))
    if np.any(degree != 2):
        raise ValueError("the front is not one closed curve (a node on other than two edges)")
    neighbours = np.full((len(nodes), 2), -1, dtype=np.int64)
    fill = np.zeros(len(nodes), dtype=np.int64)
    for a, b in pairs:
        neighbours[a, fill[a]] = b
        fill[a] += 1
        neighbours[b, fill[b]] = a
        fill[b] += 1
    order = [0]
    previous, current = -1, 0
    for _ in range(len(nodes) - 1):
        a, b = neighbours[current]
        nxt = b if a == previous else a
        if nxt == 0:
            break
        order.append(int(nxt))
        previous, current = current, int(nxt)
    if len(order) != len(nodes):
        raise ValueError("the front is not one closed curve (several loops)")
    return np.asarray(nodes[np.asarray(order)], dtype=np.int64)


__all__ = [
    "CORNER_CAP",
    "FrontLaw",
    "edge_normals",
    "entropy_corner",
    "front_law",
    "mentions_normal",
    "ordered_loop",
    "slide_akima",
    "slide_pchip",
    "turning_angles",
    "vertex_normals",
]
