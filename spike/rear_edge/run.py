"""SPIKE (not for merge): E4-ZS / E4-ZV rear edge, model vs scheme.

python run.py CASE H DT T_FINAL OUT.json [--every N] [--param name=value ...]

Runs vcell-core's E4 document on a unit disk at mesh size H with strides DT (ADR 024's scheme, on main), no remesh,
until T_FINAL or the first failure; records each stride's area, centroid, and the membrane's shape diagnostics
(max turning angle per node, its location, a grid-scale zigzag measure), and the boundary every N strides.
"""

from __future__ import annotations

import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
from dolfinx import fem

from vcell_fenics.backend.multi_compartment import integrate_multi_compartment, realize_multi_compartment
from vcell_fenics.core.surface_remap_mesh import ordered_membrane_loop
from vcell_fenics.formalism import load_dict
from vcell_fenics.formalism.geometry_schema import GeometryDescription, SubVolume, SurfaceClass

E4 = Path("/Users/jimschaff/Documents/workspace/vcell-core/conformance/math/myosin-on-moving-cell.jsonl")
MEMBRANE = "cell_ec_membrane"


def disk() -> GeometryDescription:
    return GeometryDescription(
        name="disk_in_medium",
        dim=2,
        extent=(5.0, 4.0, 1.0),
        origin=(-2.0, -2.0, 0.0),
        subvolumes=(
            SubVolume(name="cell", type="analytic", expression="geom.x[0]**2 + geom.x[1]**2 < 1.0"),
            SubVolume(name="ec", type="analytic", expression="1.0"),
        ),
        surfaces=(SurfaceClass(name=MEMBRANE, inside="cell", outside="ec"),),
    )


def shape(points: np.ndarray) -> dict[str, float]:
    """Turning angle per node (+ convex for the loop's orientation made CCW), its max, and a zigzag measure."""
    p = points
    e1 = p - np.roll(p, 1, axis=0)
    e2 = np.roll(p, -1, axis=0) - p
    cross = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    dot = (e1 * e2).sum(axis=1)
    turn = np.arctan2(cross, dot)
    area2 = float(np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]))
    if area2 < 0:
        turn = -turn
    seg = np.linalg.norm(e2, axis=1)
    k = int(np.argmax(np.abs(turn)))
    window = [(k + j) % len(turn) for j in range(-6, 7)]
    tw = turn[window]
    zig = float(np.abs(tw[:-2] - 2 * tw[1:-1] + tw[2:]).max())
    signs = np.sign(np.where(np.abs(tw) < 1e-6, 0.0, tw))
    flips = int(np.sum(signs[1:] * signs[:-1] < 0))
    cross2 = p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]
    a6 = 3.0 * cross2.sum()
    gx = float(((p[:, 0] + np.roll(p[:, 0], -1)) * cross2).sum() / a6)
    gy = float(((p[:, 1] + np.roll(p[:, 1], -1)) * cross2).sum() / a6)
    return {
        "gx": gx,
        "gy": gy,
        "max_turn": float(np.abs(turn).max()),
        "worst_turn": float(turn[k]),
        "worst_x": float(p[k, 0]),
        "worst_y": float(p[k, 1]),
        "min_seg": float(seg.min()),
        "zigzag": zig,
        "sign_flips_13": flips,
        "n_concave": int(np.sum(turn < -1e-3)),
    }


def _linear_slide(points: np.ndarray, fractions: np.ndarray) -> np.ndarray:
    """SPIKE: main's `_slid_to_fractions` with the closed polyline in place of the periodic cubic spline (no
    overshoot at a corner, at the cost of cutting corners on a curved front)."""
    closed = np.vstack([points, points[:1]])
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(closed, axis=0), axis=1))])
    length = arc[-1]
    target = fractions * length
    target = (target + np.mean(arc[:-1] - target)) % length
    return np.column_stack([np.interp(target, arc, closed[:, 0]), np.interp(target, arc, closed[:, 1])])


def _akima_slide(points: np.ndarray, fractions: np.ndarray) -> np.ndarray:
    """SPIKE: main's `_slid_to_fractions` with a periodic Akima interpolant (local, no overshoot at a corner) in
    place of the periodic cubic spline; the periodicity by wrapping four nodes each side."""
    from scipy.interpolate import Akima1DInterpolator

    closed = np.vstack([points, points[:1]])
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(closed, axis=0), axis=1))])
    length = arc[-1]
    target = fractions * length
    target = (target + np.mean(arc[:-1] - target)) % length
    n, w = len(points), 4
    idx = np.arange(-w, n + w + 1)
    s_ext = arc[idx % n] + length * np.floor_divide(idx, n)
    s_ext[idx == n] = length
    xy_ext = points[idx % n]
    curve = Akima1DInterpolator(s_ext, xy_ext, axis=0)
    return np.asarray(curve(target))


CFL: list[float] = []  # each prepared move's largest |front displacement| / its node's shorter adjacent segment


def install_tension(
    gamma: float,
    *,
    wide_normal: bool = False,
    slide: bool = True,
    entropy: bool = False,
    cap: float = 4.0,
    freeze_trace: float | None = None,
    one_sided: bool = False,
    linear_slide: bool = False,
    akima_slide: bool = False,
) -> None:
    """SPIKE: replace `MovingPartition.prepare` with a copy (identical to main's when gamma = 0, wide_normal False,
    slide True) that can
    - add a curvature-flow term to the front's velocity, v += -gamma * kappa * n (kappa > 0 convex, n outward), with
      gamma fixed (not scaled with h). gamma is a kinematic coefficient (length^2/time), i.e. a tension divided by a
      friction, not a line tension in the force balance. Explicit step limit about ds^2 / (2 gamma);
    - replace the front's `geom.normal` (the area-weighted facet normal, which on a polygon is the perpendicular of
      p[i+1] - p[i-1]) by a wider-stencil one, the perpendicular of p[i+2] - p[i-2] (a diagnostic);
    - skip the slide (the tangential redistribution of the front's nodes to their arc-length fractions);
    - `entropy`: the entropy-satisfying corner rule. At a node where the front's normal motion compresses the corner
      (a concave corner moving outward, or a convex one moving inward: turn * F < 0), the node keeps both adjacent
      edges at their normal speed F: its normal part becomes F (n1 + n2) / (1 + n1.n2) (along the bisector, speed
      F / cos(theta/2), capped at `cap` F), the shock condition of Huygens' principle; elsewhere (expanding corners,
      the rarefaction side) the vertex-normal motion is kept. For a smooth front n1 = n2 and it is the identity.
    It also records, for each prepared move, max |displacement| / (the node's shorter adjacent segment) in CFL."""
    from vcell_fenics.backend import moving_partition as mp

    def prepare(self, t_end, h, *, midpoint_of=None, t_front=None):  # type: ignore[no-untyped-def]
        gdim = self._gdim
        self.time.value = t_end if t_front is None else t_front
        frozen = freeze_trace is not None and self.time.value >= freeze_trace
        for source, on_membrane, index in self._traces:
            if not frozen:  # frozen: the front reads trace(m) as it was at freeze_trace, carried with its nodes
                on_membrane.x.array[:] = source.x.array[index]
        self._inside_normal.refresh()
        normal = self._inside_normal.function.x.array.reshape((-1, gdim))
        self.normal.x.array[:] = normal[self._normal_from_inside].ravel()
        here = self.membrane_velocity.function_space.tabulate_dof_coordinates()[:, :gdim]
        loop = self._loop
        p = here[loop]
        if one_sided:  # the normal of the edge after each node (p[i], p[i+1]): sees the odd-even mode
            nrm = self.normal.x.array.reshape((-1, gdim))
            edge = np.roll(p, -1, axis=0) - p
            side = np.column_stack([edge[:, 1], -edge[:, 0]])
            side /= np.linalg.norm(side, axis=1)[:, None]
            side *= np.sign((side * nrm[loop]).sum(axis=1))[:, None]
            nrm[loop] = side
        if wide_normal:
            nrm = self.normal.x.array.reshape((-1, gdim))
            chord = np.roll(p, -2, axis=0) - np.roll(p, 2, axis=0)
            wide = np.column_stack([chord[:, 1], -chord[:, 0]])
            wide /= np.linalg.norm(wide, axis=1)[:, None]
            wide *= np.sign((wide * nrm[loop]).sum(axis=1))[:, None]
            nrm[loop] = wide
        self.membrane_velocity.interpolate(self._velocity)
        e1 = p - np.roll(p, 1, axis=0)
        e2 = np.roll(p, -1, axis=0) - p
        turn = np.arctan2(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0], (e1 * e2).sum(axis=1))
        if np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]) < 0:
            turn = -turn
        kappa = turn / (0.5 * (np.linalg.norm(e1, axis=1) + np.linalg.norm(e2, axis=1)))
        n_out = self.normal.x.array.reshape((-1, gdim))[loop]
        vel = self.membrane_velocity.x.array.reshape((-1, gdim))
        vel[loop] += -gamma * kappa[:, None] * n_out
        if entropy:
            ccw = 1.0 if np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]) > 0 else -1.0
            n_after = ccw * np.column_stack([e2[:, 1], -e2[:, 0]]) / np.linalg.norm(e2, axis=1)[:, None]
            n_before = np.roll(n_after, 1, axis=0)
            u = vel[loop]
            f = (u * n_out).sum(axis=1)
            tangential = u - f[:, None] * n_out
            shock = turn * f < 0.0
            bis = n_before + n_after
            scale = 1.0 + (n_before * n_after).sum(axis=1)
            factor = np.linalg.norm(bis, axis=1) / np.maximum(scale, 1e-12)
            ok = shock & (factor <= cap)
            capped = shock & (factor > cap)
            new = u.copy()
            new[ok] = tangential[ok] + f[ok, None] * bis[ok] / scale[ok, None]
            if capped.any():
                unit = bis[capped] / np.linalg.norm(bis[capped], axis=1)[:, None]
                new[capped] = tangential[capped] + (cap * f[capped])[:, None] * unit
            vel[loop] = new
        if midpoint_of is not None:
            self.membrane_velocity.x.array[:] = 2.0 * self.membrane_velocity.x.array - midpoint_of
        displacement = h * self.membrane_velocity.x.array.reshape((-1, gdim))
        if self._loop is not None and slide:
            moved = here[self._loop] + displacement[self._loop]
            if linear_slide:
                slid = _linear_slide(moved, self._fractions)
            elif akima_slide:
                slid = _akima_slide(moved, self._fractions)
            else:
                slid = mp._slid_to_fractions(moved, self._fractions)
            displacement[self._loop] = slid - here[self._loop]
        seg = np.minimum(np.linalg.norm(e1, axis=1), np.linalg.norm(e2, axis=1))
        CFL.append(float((np.linalg.norm(displacement[loop], axis=1) / seg).max()))
        self._membrane_displacement.x.array[:] = displacement.ravel()
        self.membrane_mesh_velocity.x.array[:] = displacement.ravel() / h
        front = self._front_value.x.array.reshape((-1, gdim))
        front[:] = 0.0
        front[self._front_dofs] = displacement[self._front_from_membrane]
        self._extension.solve()
        parent_displacement = self._displacement.x.array.reshape((-1, gdim))
        self.parent_velocity.x.array[:] = parent_displacement.ravel() / h
        self._prepared = (t_end, parent_displacement.copy())
        return self._prepared[1].ravel().copy()

    mp.MovingPartition.prepare = prepare  # type: ignore[method-assign]


def main() -> None:
    case, h, dt, t_final, out = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), sys.argv[5]
    every = 10
    overrides: dict[str, float] = {}
    extra_front = ""
    args = sys.argv[6:]
    i = 0
    while i < len(args):
        if args[i] == "--every":
            every = int(args[i + 1])
            i += 2
        elif args[i] == "--param":
            name, value = args[i + 1].split("=")
            overrides[name] = float(value)
            i += 2
        elif args[i] == "--tension":
            overrides["__tension__"] = float(args[i + 1])
            i += 2
        elif args[i] == "--wide-normal":
            overrides["__wide_normal__"] = 1.0
            i += 1
        elif args[i] == "--freeze-trace":
            overrides["__freeze_trace__"] = float(args[i + 1])
            i += 2
        elif args[i] == "--akima-slide":
            overrides["__akima_slide__"] = 1.0
            i += 1
        elif args[i] == "--linear-slide":
            overrides["__linear_slide__"] = 1.0
            i += 1
        elif args[i] == "--one-sided":
            overrides["__one_sided__"] = 1.0
            i += 1
        elif args[i] == "--entropy":
            overrides["__entropy__"] = 1.0
            i += 1
        elif args[i] == "--no-slide":
            overrides["__no_slide__"] = 1.0
            i += 1
        elif args[i] == "--front-extra":
            extra_front = args[i + 1]
            i += 2
        else:
            raise SystemExit(f"unknown {args[i]}")
    install_tension(
        overrides.get("__tension__", 0.0),
        wide_normal="__wide_normal__" in overrides,
        slide="__no_slide__" not in overrides,
        entropy="__entropy__" in overrides,
        freeze_trace=overrides.get("__freeze_trace__"),
        one_sided="__one_sided__" in overrides,
        linear_slide="__linear_slide__" in overrides,
        akima_slide="__akima_slide__" in overrides,
    )
    records = [json.loads(line) for line in E4.read_text().splitlines() if line.strip()]
    record = next(r for r in records if r["case"] == case)
    raw = record["fenics"]
    md = raw["math_description"]
    for p in md["parameters"]:
        if p["name"] in overrides:
            p["value"] = overrides[p["name"]]
    if extra_front:
        sub = next(s for s in md["subdomains"] if s["name"] == MEMBRANE)
        sub["motion"]["velocity"] = sub["motion"]["velocity"] + " + " + extra_front
    geometry = realize_multi_compartment(disk(), h=h)
    n = round(t_final / dt)
    ends = [t_final * k / n for k in range(1, n + 1)]
    V = fem.functionspace(geometry.membranes[MEMBRANE].mesh, ("Lagrange", 1))
    rows: list[dict[str, float]] = []
    boundaries: list[dict[str, object]] = []
    t0 = time.time()
    count = [0]

    def on_output(t: float, fields: dict[str, fem.Function]) -> None:
        pts, _ = ordered_membrane_loop(V)
        m = fields.get("m")
        row: dict[str, float] = {
            "t": t,
            "area": geometry.sizes["cell"],
            "cx": float(pts[:, 0].mean()),
            "cy": float(pts[:, 1].mean()),
        }
        row |= shape(pts)
        if m is not None:
            row["m_max"] = float(m.x.array.max())
            row["m_min"] = float(m.x.array.min())
        row["wall"] = time.time() - t0
        row["cfl"] = max(CFL[-2:]) if CFL else 0.0  # this stride's two half-moves (and a predictor's prepare)
        rows.append(row)
        if count[0] % every == 0:
            entry: dict[str, object] = {"t": t, "xy": pts.tolist()}
            if m is not None:
                from scipy.spatial import cKDTree

                dofx = m.function_space.tabulate_dof_coordinates()[:, :2]
                dist, idx = cKDTree(dofx).query(pts)
                entry["m"] = m.x.array[idx].tolist()
                entry["m_match"] = float(dist.max())
                # m along the symmetry axis behind/ahead of the rear point (y = 0): the boundary layer's width
                near = np.abs(dofx[:, 1]) < 0.5 * h
                order = np.argsort(dofx[near, 0])
                entry["axis"] = np.column_stack([dofx[near, 0][order], m.x.array[near][order]]).tolist()
            boundaries.append(entry)
        count[0] += 1

    outcome = "completed"
    detail = ""
    try:
        integrate_multi_compartment(
            load_dict(raw),
            geometry,
            t_final=t_final,
            stride_ends=ends,
            output_times=[0.0, *ends],
            on_output=on_output,
            motion_membrane=MEMBRANE,
        )
    except Exception as error:  # the failure is the measurement
        outcome = type(error).__name__
        detail = str(error)[:400]
        traceback.print_exc()
    pts, _ = ordered_membrane_loop(V)
    boundaries.append({"t": rows[-1]["t"] if rows else 0.0, "xy": pts.tolist(), "final": True})
    result = {
        "case": case,
        "h": h,
        "dt": dt,
        "c": dt / h,
        "t_final": t_final,
        "overrides": overrides,
        "front_extra": extra_front,
        "outcome": outcome,
        "detail": detail,
        "t_last": rows[-1]["t"] if rows else 0.0,
        "wall": time.time() - t0,
        "rows": rows,
        "boundaries": boundaries,
    }
    Path(out).write_text(json.dumps(result))
    summary = {k: result[k] for k in ("case", "h", "dt", "c", "outcome", "t_last", "wall")}
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
