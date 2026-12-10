"""How far a moving front moves in one mesh move, against its own node spacing (rear-edge remedy 2).

The ratio, for one move, is ``r = max_i |d_i| / ds_i`` over the front's nodes, ``d_i`` the node's displacement in
that move and ``ds_i`` the shortest front edge at the node, both on the mesh before the move. A front whose nodes
move by a sizeable fraction of their spacing in one move can fold or tangle near a sharp feature: the rear-edge
spike measured E4-ZS's tangles at ``r ≈ 0.39–0.44`` and a completed run at ``r ≈ 0.20`` (vcell-fenics,
``spike/rear_edge`` NOTE item 2). The ratio is reported, not acted on: the step stays the user's.

Every route that moves a front records each move here (`record`): the single-domain moving mesh
(`discrete._MeshMotion`, per step or stride) and the moving partition (`moving_partition.MovingPartition`, per
half-move, the prescribed front with species and the moving cell alike). The run's driver (`runner.run_model`)
resets the record at the start of a run (`reset`), logs the largest ratio of each output interval
(`take_interval`) and puts the run's largest in its summary (`run_maximum`). The record is process-wide: one
run at a time, as the runner makes them.

Each `record` is collective under MPI: the largest ratio is reduced over the ranks, with the time and position
of the global maximum, so every rank holds the same record."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from mpi4py import MPI
from numpy.typing import NDArray

ADVISORY = 0.3
"""Above this ratio the run's log and summary advise a smaller step (the spike's tangles came at 0.39–0.44)."""

ADVICE = f"the front moved more than {ADVISORY:g} of its local node spacing in one move; a smaller Δt is advised"


@dataclass(frozen=True)
class FrontStep:
    """The largest ratio of some moves, with the time the move ended and the node's position before it."""

    ratio: float
    t: float | None
    position: tuple[float, ...]


def edges_of(simplices: NDArray[np.integer]) -> NDArray[np.int64]:
    """The edges (node pairs) of a front given as simplices: segments (2D) or triangles (3D)."""

    cells = np.asarray(simplices, dtype=np.int64)
    if cells.shape[1] == 2:
        return cells
    pairs = [(0, 1), (1, 2), (2, 0)] if cells.shape[1] == 3 else [(a, b) for a in range(4) for b in range(a + 1, 4)]
    return np.concatenate([cells[:, [a, b]] for a, b in pairs])


def step_ratio(
    points: NDArray[np.floating],
    displacement: NDArray[np.floating],
    edges: NDArray[np.integer],
    owned: int | None = None,
) -> tuple[float, int]:
    """The largest ``|d_i| / ds_i`` over the front's nodes and the node it occurs at (-1 if the front is empty
    here). ``points`` and ``displacement`` are per node (rows), ``edges`` the front's node pairs; only nodes below
    ``owned`` count (a rank's own nodes under MPI), while every local edge contributes to the spacing."""

    if len(edges) == 0:
        return 0.0, -1
    lengths = np.linalg.norm(points[edges[:, 0]] - points[edges[:, 1]], axis=1)
    spacing = np.full(len(points), np.inf)
    np.minimum.at(spacing, edges[:, 0], lengths)
    np.minimum.at(spacing, edges[:, 1], lengths)
    nodes = np.unique(edges)
    if owned is not None:
        nodes = nodes[nodes < owned]
    nodes = nodes[np.isfinite(spacing[nodes]) & (spacing[nodes] > 0.0)]
    if nodes.size == 0:
        return 0.0, -1
    ratios = np.linalg.norm(displacement[nodes], axis=1) / spacing[nodes]
    k = int(np.argmax(ratios))
    return float(ratios[k]), int(nodes[k])


_run: FrontStep | None = None
_interval: FrontStep | None = None


def reset() -> None:
    """Forget every recorded move: the start of a run."""

    global _run, _interval
    _run = _interval = None


def record(comm: MPI.Comm, t: float | None, ratio: float, position: NDArray[np.floating] | None) -> FrontStep:
    """Record one move's largest ratio on this rank (``position`` the node's, or None if the rank has none),
    reduced over ``comm``: collective. Returns the move's global record."""

    global _run, _interval
    local = (float(ratio), comm.rank) if position is not None else (-1.0, comm.rank)
    best, owner = comm.allreduce(local, op=MPI.MAXLOC)
    where = comm.bcast(tuple(float(c) for c in position) if comm.rank == owner and position is not None else (), owner)
    step = FrontStep(max(best, 0.0), t, tuple(where))
    if _run is None or step.ratio > _run.ratio:
        _run = step
    if _interval is None or step.ratio > _interval.ratio:
        _interval = step
    return step


def take_interval() -> FrontStep | None:
    """The largest ratio since the last call (an output interval), and start a new interval."""

    global _interval
    step, _interval = _interval, None
    return step


def run_maximum() -> FrontStep | None:
    """The largest ratio since `reset`."""

    return _run


def describe(step: FrontStep) -> str:
    """One line for the run's log."""

    at = "" if step.t is None else f" in the move to t = {step.t:g}"
    where = "" if not step.position else " at (" + ", ".join(f"{c:.4g}" for c in step.position) + ")"
    return f"front step ratio {step.ratio:.3g} (node displacement / local node spacing){at}{where}"


def summary(step: FrontStep) -> dict[str, object]:
    """The summary's keys for the run's largest ratio."""

    keys: dict[str, object] = {
        "front_step_ratio_max": step.ratio,
        "front_step_ratio_max_t": step.t,
        "front_step_ratio_max_position": list(step.position),
    }
    if step.ratio > ADVISORY:
        keys["front_step_ratio_note"] = ADVICE
    return keys


__all__ = [
    "ADVICE",
    "ADVISORY",
    "FrontStep",
    "describe",
    "edges_of",
    "record",
    "reset",
    "run_maximum",
    "step_ratio",
    "summary",
    "take_interval",
]
