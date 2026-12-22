"""A time-step guard for the moving cell (vcell-fenics ADR 030).

The moving cell's stride is the explicit midpoint rule (ADR 023 decision 3), whose amplification on `a' = λa` is
`R(z) = 1 + z + z²/2`, `z = λΔt`, stable for real `z ∈ [−2, 0]` [Hairer 1993]. A front law can be stiffer than the
user's `Δt` allows (E4-ZV's area penalty, `λ ≈ −11`, ADR 030 Context), and the mesh then tangles some strides later.

**The estimate** (decision 2). For a linear mode the stride's two half-moves satisfy `D₂ − D₁ = z·D₁`, so the
signed Rayleigh quotient `ẑ = ⟨D₂ − D₁, D̃₁⟩ / ⟨D̃₁, D̃₁⟩` on the front estimates `z`. `D̃₁` is `D₁` with the front's
rigid motion (its mean translation and its rotation about the centroid; all six modes in 3D, ADR 031 decision 5)
subtracted; the denominator is floored at `(0.01·ds_min)²` per node, so a cell at rest does not read as unstable.
The sign is kept: a positive `ẑ` is growth, not a stability failure. The part of `D₂ − D₁` orthogonal to `D̃₁`,
`|ẑ_vec|² − ẑ²`, flags a complex `λ`, for which the explicit midpoint rule is never stable (decision 3); it is recorded,
not acted on. Estimating stiffness from a step's own increments, and its limit (a drift changing `F` between the halves
reads as `ẑ`), is the device of [Hairer–Wanner 1996, §IV.2].

**The memory and the rule** (decisions 2 and 3). `λ̂`, the largest `−ẑ/Δt` seen, never decays; each stride's step is
`min(Δt_req, z_target/λ̂)`, taken as equal sub-strides to the requested stride's end. A stride is accepted when
`ẑ ≥ −z_max` (shrinking the next one when `ẑ < −z_target`), else rejected: its start restored and redone at the step
`z_target/λ̂`. A rejection at a step at or below `z_target/(4λ̂₁)`, `λ̂₁` the bound the chain of rejections first
learned (the stiffness rising faster than it is learned), or below `1e-6·t_final`, stops the run by name
(`StepGuardExhausted`, decision 6).

**Where it runs** (Jim, 2026-12-14): the runner guards every moving-cell run; a direct call of the solver
(`integrate_multi_compartment`, `integrate_moving_cell`) given no guard runs `StepGuard.off`, the stride at the
requested step as before ADR 030.

References: [Hairer 1993] Hairer, Nørsett, Wanner, *Solving Ordinary Differential Equations I*, 2nd ed., Springer
(the stability function); [Hairer–Wanner 1996] Hairer, Wanner, *Solving Ordinary Differential Equations II*, 2nd
ed., Springer, §IV.2 (stiffness detection from the step's increments). Both cited second hand, as ADR 030 does.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from vcell_fenics.backend.cell_force_balance import ForceBalanceError
from vcell_fenics.backend.discrete import MeshQualityError

Z_TARGET = 1.0
"""The step the guard aims at, `|λ|Δt ≤ 1` (decision 3): the explicit midpoint rule's factor 0.5 per stride."""

Z_MAX = 1.8
"""Above this `−ẑ` a stride is rejected (decision 3): 10 % inside the bound 2, for `ẑ`'s measured under-read."""

FLOOR_FACTOR = 4.0
"""A rejection at a step at or below `z_target/(FLOOR_FACTOR·λ̂₁)` stops the run (decision 2)."""

ABSOLUTE_FLOOR = 1.0e-6
"""A rejection at a step below this fraction of `t_final` stops the run (decision 2): termination guaranteed."""

REST_FLOOR = 0.01
"""The denominator's floor per front node, `(REST_FLOOR·ds_min)²` (decision 2): a cell at rest is not unstable."""


class NonFiniteFront(ForceBalanceError):
    """The moving cell's front law returned a non-finite displacement (a `SolveFailed`, as the force balance names a
    non-finite velocity): no step can follow it, so the run stops at once whatever the guard's settings."""


class StepGuardExhausted(MeshQualityError):
    """The moving cell cannot take a stable step (ADR 030 decision 6): its strides keep being rejected while the
    step falls past the guard's floor. The front law is stiffer than an explicit step can follow, or the model is
    unstable."""


@dataclass(frozen=True)
class Estimate:
    """One stride's stability estimate: `ẑ`, the complex-`λ` flag, and where `D₂ − D₁` (rigid motion removed) is
    largest."""

    z: float
    complex_flag: float
    position: tuple[float, ...]


@dataclass(frozen=True)
class RigidFit:
    """A front's least-squares rigid motion (ADR 031 decision 5): the mean displacement `d̄`, the infinitesimal rotation
    `ω` about the node-weighted centroid `c` (a scalar's worth in 2D, the z component; three in 3D)."""

    translation: NDArray[np.floating]
    rotation: NDArray[np.floating]
    centroid: NDArray[np.floating]

    def spin(self, points: NDArray[np.floating]) -> NDArray[np.floating]:
        """The rotation's displacement at ``points`` (node-major): `ω × (x − c)`."""

        r = np.asarray(points, dtype=np.float64) - self.centroid
        if r.shape[1] == 2:
            out: NDArray[np.floating] = float(self.rotation[2]) * np.column_stack((-r[:, 1], r[:, 0]))
            return out
        return np.cross(self.rotation, r)

    def at(self, points: NDArray[np.floating]) -> NDArray[np.floating]:
        """The rigid displacement at ``points`` (node-major): `d̄ + ω × (x − c)`."""

        out: NDArray[np.floating] = self.translation + self.spin(points)
        return out


def _sum(values: NDArray[np.floating], comm: Any) -> NDArray[np.floating]:
    """``values`` summed over the ranks of ``comm`` (itself if None), elementwise."""

    local = np.ascontiguousarray(np.asarray(values, dtype=np.float64))
    if comm is None or comm.size == 1:
        return local
    from mpi4py import MPI

    total = np.empty_like(local)
    comm.Allreduce(local, total, op=MPI.SUM)
    return total


def rigid_fit(points: NDArray[np.floating], d: NDArray[np.floating], *, comm: Any = None) -> RigidFit:
    """The least-squares rigid motion of the displacement ``d`` at the nodes ``points`` (node-major; ADR 031 decision
    5): `d̄ = mean(dᵢ)`; with `rᵢ = xᵢ − c` about the node-weighted centroid `c`, the rotation `ω` from
    `I ω = Σ rᵢ × (dᵢ − d̄)`, `I = Σ (|rᵢ|² 𝟙 − rᵢ rᵢᵀ)` (in 2D the scalar `ω = Σ rᵢ × dᵢ′ / Σ |rᵢ|²`). With centred
    `rᵢ` the two fits decouple, `Σ ω × rᵢ = 0`. A singular `I` (collinear nodes, which no closed surface has) keeps the
    translation alone.

    Collective over ``comm`` when given: each rank passes its **owned** rows only, every sum is reduced, and every rank
    gets the same fit (rank 0's, broadcast: an allreduce need not be bit-identical on every rank)."""

    p = np.asarray(points, dtype=np.float64)
    dd = np.asarray(d, dtype=np.float64)
    gdim = p.shape[1] if p.ndim == 2 and p.shape[1] else dd.shape[1]
    counts = _sum(np.array([float(len(p))]), comm)
    n = float(counts[0])
    if n == 0.0:
        zero = np.zeros(gdim)
        return RigidFit(zero, np.zeros(3), zero)
    sums = _sum(np.concatenate([p.sum(axis=0), dd.sum(axis=0)]), comm) / n
    c, mean = sums[:gdim], sums[gdim:]
    r = p - c
    rest = dd - mean
    if gdim == 2:
        moments = _sum(
            np.array([float(np.einsum("ij,ij->", r, r)), float(np.sum(r[:, 0] * rest[:, 1] - r[:, 1] * rest[:, 0]))]),
            comm,
        )
        omega = np.array([0.0, 0.0, moments[1] / moments[0] if moments[0] > 0.0 else 0.0])
    else:
        inertia = np.eye(3) * float(np.einsum("ij,ij->", r, r)) - r.T @ r
        torque = np.cross(r, rest).sum(axis=0) if len(r) else np.zeros(3)
        reduced = _sum(np.concatenate([inertia.ravel(), torque]), comm)
        inertia, torque = reduced[:9].reshape(3, 3), reduced[9:]
        scale = float(np.trace(inertia))
        if scale > 0.0 and abs(float(np.linalg.det(inertia))) > 1.0e-12 * scale**3:
            omega = np.linalg.solve(inertia, torque)
        else:
            omega = np.zeros(3)
    fit = RigidFit(mean, omega, c)
    if comm is not None and comm.size > 1:
        fit = comm.bcast(fit, root=0)
    return fit


def _rigid_free(
    points: NDArray[np.floating], d: NDArray[np.floating], *, comm: Any = None, owned: int | None = None
) -> NDArray[np.floating]:
    """``d`` (node-major) with its least-squares rigid motion (`rigid_fit`: the mean translation and the rotation
    about the nodes' centroid, all six modes in 3D) removed, at every row; the fit reads the first ``owned`` rows."""

    k = len(points) if owned is None else owned
    fit = rigid_fit(points[:k], d[:k], comm=comm)
    out: NDArray[np.floating] = (d - fit.translation) - fit.spin(points)
    return out


def estimate(
    points: NDArray[np.floating],
    d1: NDArray[np.floating],
    d2: NDArray[np.floating],
    edges: NDArray[np.integer],
    *,
    comm: Any = None,
    owned: int | None = None,
) -> Estimate:
    """The signed Rayleigh quotient `ẑ` of decision 2 on a front given by its nodes ``points`` (where `D₁` was made),
    the two half-moves' displacements ``d1`` and ``d2`` (node-major, the same nodes) and its edges (node pairs).

    Collective over ``comm`` when given (ADR 031 decision 6): the first ``owned`` rows are this rank's own (the rest
    ghosts, read only by the edges); every sum is a reduction over the owned rows, `ds_min` a MIN, the place of the
    largest `|D₂ − D₁|` a MAXLOC, the non-finite check reduced; rank 0's `ẑ` and flag are broadcast, so every rank
    judges the stride alike. Without ``comm``, one process."""

    p = np.asarray(points, dtype=np.float64)
    first, second = np.asarray(d1, dtype=np.float64), np.asarray(d2, dtype=np.float64)
    k = len(p) if owned is None else int(owned)
    parallel = comm is not None and comm.size > 1
    bad = ~(np.isfinite(first[:k]).all(axis=1) & np.isfinite(second[:k]).all(axis=1))
    where = tuple(float(c) for c in p[int(np.flatnonzero(bad)[0])]) if bad.any() else None
    if parallel:
        where = next((w for w in comm.allgather(where) if w is not None), None)
    if where is not None:  # a non-finite displacement: no estimate (`StepGuard.judge` stops by name)
        return Estimate(math.nan, 0.0, where)
    a = _rigid_free(p, first, comm=comm, owned=k)
    delta = _rigid_free(p, second - first, comm=comm, owned=k)
    lengths = np.linalg.norm(p[edges[:, 0]] - p[edges[:, 1]], axis=1) if len(edges) else np.zeros(0)
    ds_min = float(lengths[lengths > 0.0].min()) if np.any(lengths > 0.0) else math.inf
    if parallel:
        from mpi4py import MPI

        ds_min = float(comm.allreduce(ds_min, op=MPI.MIN))
    ds_min = 0.0 if not math.isfinite(ds_min) else ds_min
    ao, do = a[:k], delta[:k]
    sums = _sum(
        np.array(
            [
                float(np.einsum("ij,ij->", ao, ao)),
                float(np.einsum("ij,ij->", do, ao)),
                float(np.einsum("ij,ij->", do, do)),
                float(k),
            ]
        ),
        comm,
    )
    aa, da, dd, n = (float(x) for x in sums)
    denominator = max(aa, n * (REST_FLOOR * ds_min) ** 2)
    if denominator <= 0.0:
        z, flag = 0.0, 0.0
    else:
        z = da / denominator
        flag = max(dd / denominator - z * z, 0.0)
    norms = np.linalg.norm(do, axis=1)
    node = int(np.argmax(norms)) if k else -1
    place = (float(norms[node]), tuple(float(c) for c in p[node])) if node >= 0 else (-1.0, ())
    if parallel:
        place = max(comm.allgather(place), key=lambda item: item[0])  # MAXLOC, the lowest rank on a tie
        z, flag = comm.bcast((z, flag), root=0)
    # no motion to estimate (a zero denominator): no place, as before ADR 031 (the 3b review)
    return Estimate(z, flag, place[1] if denominator > 0.0 else ())


Verdict = Literal["accept", "reject", "redo"]


@dataclass
class StepGuard:
    """The guard's state over a run (decision 2): the remembered stiffness bound `λ̂` and the counts the summary
    and the log report. One object per run, carried across remeshes (the runner holds it; `MovingCellResult`
    returns it to a direct caller), so `λ̂` survives `stride_moving_cell`'s re-entry on a new mesh.

    ``force_redo(t)``, a test hook (decision 7, the restore), makes the stride starting at ``t`` redo once at the
    same step, as a rejection would, without learning from it."""

    t_final: float
    z_target: float = Z_TARGET
    z_max: float = Z_MAX
    floor_factor: float = field(default_factory=lambda: FLOOR_FACTOR)  # read at construction (a test raises it)
    force_redo: Callable[[float], bool] | None = None
    lambda_hat: float = 0.0
    rejected: int = 0
    shrunk: int = 0
    accepted: int = 0
    taken: float = 0.0  # the accepted strides' total length
    smallest: float = math.inf
    z_min: float = math.inf
    z_min_t: float | None = None
    complex_max: float = 0.0
    _anchor: float | None = None  # λ̂ as the current chain of rejections first learned it
    _capped_noted: bool = False
    _notes: list[str] = field(default_factory=list)
    _interval: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.floor_factor = float(self.floor_factor)
        self._reset_interval()

    @classmethod
    def off(cls, t_final: float) -> StepGuard:
        """A guard that estimates and records but never caps, shrinks or rejects: the strides at the requested step,
        as before ADR 030. What a direct caller of the solver gets when it passes no guard; the runner always passes
        an active one."""

        return cls(t_final=t_final, z_target=math.inf, z_max=math.inf)

    def _reset_interval(self) -> None:
        self._interval = {"strides": 0, "rejected": 0, "shrunk": 0, "smallest": math.inf, "largest": 0.0}

    def cap(self) -> float:
        """The longest step the remembered stiffness allows, `z_target/λ̂` (infinite before any is learned)."""

        return self.z_target / self.lambda_hat if self.lambda_hat > 0.0 else math.inf

    def next_end(self, t: float, stride_end: float) -> float:
        """The end of the next sub-stride from ``t`` towards the requested ``stride_end``: equal sub-strides,
        `⌈remaining/step⌉` of them, landing on the stride's end (decision 2)."""

        remaining = stride_end - t
        cap = self.cap()
        if cap >= remaining * (1.0 - 1.0e-9):
            return stride_end
        n = max(1, math.ceil(remaining / cap - 1.0e-9))
        if not self._capped_noted:
            self._capped_noted = True
            self._notes.append(
                f"the step guard caps the stride at {cap:.4g} from t = {t:g} (λ̂ = {self.lambda_hat:.4g} learned so "
                f"far; the requested stride is split into {n} of {remaining / n:.4g}; vcell-fenics ADR 030)"
            )
        return stride_end if n == 1 else t + remaining / n

    def judge(self, t: float, length: float, found: Estimate, where: str) -> Verdict:
        """Accept, reject or (the test hook) redo the stride from ``t`` of ``length`` with the estimate ``found``
        (decision 2's rule); a rejection past the floor raises `StepGuardExhausted`."""

        z = found.z
        if not math.isfinite(z):
            place = "" if not found.position else " near (" + ", ".join(f"{c:.4g}" for c in found.position) + ")"
            raise NonFiniteFront(
                f"SolveFailed: {where}: the front law returned a non-finite displacement in the stride from t = {t:g} "
                f"(Δt = {length:.4g}){place} (vcell-fenics ADR 030)"
            )
        if z < self.z_min:
            self.z_min, self.z_min_t = z, t
        self.complex_max = max(self.complex_max, found.complex_flag)
        if self.force_redo is not None and self.force_redo(t):
            return "redo"
        stiffness = -z / length if z < 0.0 and length > 0.0 else 0.0
        if z >= -self.z_max:
            self.lambda_hat = max(self.lambda_hat, stiffness)
            self._anchor = None
            self.accepted += 1
            self.taken += length
            self.smallest = min(self.smallest, length)
            self._interval["strides"] += 1
            self._interval["smallest"] = min(self._interval["smallest"], length)
            self._interval["largest"] = max(self._interval["largest"], length)
            if z < -self.z_target:
                self.shrunk += 1
                self._interval["shrunk"] += 1
            return "accept"
        before = self.lambda_hat
        self.lambda_hat = max(self.lambda_hat, stiffness)
        self.rejected += 1
        self._interval["rejected"] += 1
        if self._anchor is None:
            self._anchor = self.lambda_hat
        floor = self.z_target / (self.floor_factor * self._anchor)
        place = "" if not found.position else " near (" + ", ".join(f"{c:.4g}" for c in found.position) + ")"
        if length <= floor * (1.0 + 1.0e-12) or length < ABSOLUTE_FLOOR * self.t_final:
            set_by = (
                f"after the stiffness learned so far (λ̂ = {before:.4g}) set it"
                if before > 0.0
                else "the requested step, before any stiffness was learned"
            )
            raise StepGuardExhausted(
                f"{where} cannot take a stable step at t = {t:g}{place}: the stride's estimated λΔt was {z:.3g} at "
                f"Δt = {length:.4g}, {set_by}; the front law is "
                f"stiffer here than an explicit step can follow, or the model is unstable. A step of "
                f"{self.cap():.3g} (z_target/λ̂, λ̂ now {self.lambda_hat:.4g}) would be the next to try "
                f"(vcell-fenics ADR 030 decision 6)."
            )
        self._notes.append(
            f"t = {t:g}: a stride of {length:.4g} rejected (estimated λΔt {z:.3g} < −{self.z_max:g}{place}); redone "
            f"at {self.cap():.4g} (λ̂ = {self.lambda_hat:.4g}; vcell-fenics ADR 030)"
        )
        return "reject"

    def take_notes(self) -> list[str]:
        """The log lines since the last call: the first cap, each rejection."""

        lines, self._notes = self._notes, []
        return lines

    def take_interval(self) -> str | None:
        """One line on the strides since the last call (an output interval), or None if none was taken."""

        counts = self._interval
        self._reset_interval()
        if not counts["strides"] and not counts["rejected"]:
            return None
        n = int(counts["strides"])
        if not n:
            size = "any length"
        elif counts["largest"] - counts["smallest"] <= 1.0e-9 * counts["largest"]:
            size = f"{counts['smallest']:.4g}"
        else:
            size = f"{counts['smallest']:.4g}–{counts['largest']:.4g}"
        rejected, shrunk = int(counts["rejected"]), int(counts["shrunk"])
        what = (
            "none rejected or shrunk"
            if not rejected and not shrunk
            else f"{rejected} rejected, {shrunk} accepted and shrunk the next"
        )
        return f"{n} stride{'s' if n != 1 else ''} of {size}, {what} (λ̂Δt ≤ {self.z_target:g}; ADR 030)"

    def summary(self) -> dict[str, object]:
        """The summary's keys after (or at the failure of) a run (decision 6)."""

        return {
            "strides_rejected": self.rejected,
            "strides_shrunk": self.shrunk,
            "dt_effective": self.taken / self.accepted if self.accepted else None,
            "dt_smallest": self.smallest if self.accepted else None,
            "lambda_hat": self.lambda_hat,
            "z_min": self.z_min if math.isfinite(self.z_min) else None,
            "z_min_t": self.z_min_t,
            "complex_flag_max": self.complex_max,
        }


__all__ = [
    "ABSOLUTE_FLOOR",
    "FLOOR_FACTOR",
    "REST_FLOOR",
    "Z_MAX",
    "Z_TARGET",
    "Estimate",
    "NonFiniteFront",
    "RigidFit",
    "StepGuard",
    "StepGuardExhausted",
    "estimate",
    "rigid_fit",
]
