"""How far a moving front moves in one mesh move, against its own node spacing (rear-edge remedy 2).

The ratio, for one move, is ``r = max_i |d_i| / ds_i`` over the front's nodes, ``d_i`` the node's displacement in
that move and ``ds_i`` the shortest front edge at the node, both on the mesh before the move. A front whose nodes
move by a sizeable fraction of their spacing in one move can fold or tangle near a sharp feature: the rear-edge
spike measured E4-ZS's tangles at ``r ≈ 0.39–0.44`` and a completed run at ``r ≈ 0.20`` (vcell-fenics,
``spike/rear_edge`` NOTE item 2). The ratio is reported, not acted on: the step stays the user's.

**A move** is what each route makes at once, so the ratio is per move: a **half-move** on the moving partition
(`moving_partition.MovingPartition.prepare`: prescribed fronts with species, and the moving cell of a cell force
balance), a **whole step** (backward Euler) or **stride** (method of lines) on the single-domain moving mesh
(`discrete._MeshMotion.advance`). The spike's figures were per half-move, so the advisory threshold (0.3) is
calibrated for the partition's routes; on the single-domain route the same front at the same Δt reports about
twice the ratio, since its move is a whole step.

Every route records each move here (`record`). The run's driver (`runner.run_model`)
resets the record at the start of a run (`reset`), logs the largest ratio of each output interval
(`take_interval`) and puts the run's largest in its summary (`run_maximum`). The record is process-wide: one
run at a time, as the runner makes them.

Under MPI a node's spacing is its shortest front edge over every rank (`step_ratio` with the nodes' index map:
each rank's local minimum is sent to the node's owner), and each `record` is collective: the largest ratio is
reduced over the ranks, with the time and position of the global maximum, so every rank holds the same record."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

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
    capped: int = 0  # node moves the entropy corner rule capped over these moves (ADR 026 decision 3)


def edges_of(simplices: NDArray[np.integer]) -> NDArray[np.int64]:
    """The edges (node pairs) of a front given as simplices with P1 geometry: segments (2D) or triangles (3D)."""

    cells = np.asarray(simplices, dtype=np.int64)
    if cells.ndim != 2 or cells.shape[1] not in (2, 3, 4):
        raise ValueError(
            f"front_step.edges_of: a front's simplices have 2, 3 or 4 nodes (P1 geometry), not {cells.shape[1:]}"
        )
    if cells.shape[1] == 2:
        return cells
    pairs = [(0, 1), (1, 2), (2, 0)] if cells.shape[1] == 3 else [(a, b) for a in range(4) for b in range(a + 1, 4)]
    return np.concatenate([cells[:, [a, b]] for a, b in pairs])


def step_ratio(
    points: NDArray[np.floating],
    displacement: NDArray[np.floating],
    edges: NDArray[np.integer],
    owned: int | None = None,
    index_map: Any = None,
) -> tuple[float, int]:
    """The largest ``|d_i| / ds_i`` over the front's nodes and the node it occurs at (-1 if the front is empty
    here). ``points`` and ``displacement`` are per node (rows), ``edges`` the front's node pairs; every local edge
    contributes to the spacing, and only nodes below ``owned`` count (a rank's own nodes under MPI).

    ``index_map`` (the nodes' DOLFINx index map, owned nodes first) makes the spacing global: an edge a rank does
    not hold still sets its nodes' spacing on their owner. Collective when given."""

    lengths = np.linalg.norm(points[edges[:, 0]] - points[edges[:, 1]], axis=1) if len(edges) else np.zeros(0)
    spacing = np.full(len(points), np.inf)
    np.minimum.at(spacing, edges[:, 0], lengths)
    np.minimum.at(spacing, edges[:, 1], lengths)
    if index_map is not None:
        _reduce_to_owners(spacing, index_map)
    count = len(points) if owned is None else min(owned, len(points))
    nodes = np.flatnonzero(np.isfinite(spacing[:count]) & (spacing[:count] > 0.0))
    if nodes.size == 0:
        return 0.0, -1
    ratios = np.linalg.norm(displacement[nodes], axis=1) / spacing[nodes]
    k = int(np.argmax(ratios))
    return float(ratios[k]), int(nodes[k])


def _reduce_to_owners(values: NDArray[np.floating], index_map: Any) -> None:
    """Each ghost node's value sent to its owner, which keeps the minimum (in place on the owned entries)."""

    comm = index_map.comm
    if comm.size == 1:
        return
    size_local = int(index_map.size_local)
    ghosts, owners = np.asarray(index_map.ghosts), np.asarray(index_map.owners)
    ghost_values = values[size_local : size_local + len(ghosts)]
    outgoing: list[list[tuple[int, float]]] = [[] for _ in range(comm.size)]
    for g, owner, value in zip(ghosts.tolist(), owners.tolist(), ghost_values.tolist(), strict=True):
        if np.isfinite(value):
            outgoing[owner].append((g, value))
    start = int(index_map.local_range[0])
    for received in comm.alltoall(outgoing):
        for g, value in received:
            local = g - start
            if value < values[local]:
                values[local] = value


_run: FrontStep | None = None
_interval: FrontStep | None = None
_capped_run = 0  # nodes the entropy corner rule capped over the run (ADR 026 decision 3)
_capped_interval = 0
_notes: list[str] = []  # lines for the run's log, once each (e.g. a front's law, ADR 026 decision 2)
_noted: set[str] = set()
Span = Literal["half-move", "step"]
"""What one recorded move covers: half a stride (the moving partition; `ADVISORY` is calibrated for it) or a whole step
(the single-domain route: about twice the half-move's ratio for the same front and `Δt`)."""

Move = tuple[float | None, float, float, Span]
"""A move for a stop's message: its end time, ratio, neighbour strain (NaN if not measured) and span."""

_failed: Move | None = None  # the move that just failed, cleared by any later move made
_last: Move | None = None  # the last move made (recorded)


def reset() -> None:
    """Forget every recorded move: the start of a run."""

    global _run, _interval, _capped_run, _capped_interval, _failed, _last
    _run = _interval = None
    _capped_run = _capped_interval = 0
    _failed = _last = None
    _notes.clear()
    _noted.clear()


Mark = tuple[FrontStep | None, FrontStep | None, int, int, Move | None, Move | None]


def mark() -> Mark:
    """The record as it is now, for `rewind`: a moving cell's rejected stride is undone, its moves with it
    (vcell-fenics ADR 030 decision 2's restore list)."""

    return _run, _interval, _capped_run, _capped_interval, _failed, _last


def rewind(to: Mark) -> None:
    """Forget every move recorded since `mark` returned ``to``."""

    global _run, _interval, _capped_run, _capped_interval, _failed, _last
    _run, _interval, _capped_run, _capped_interval, _failed, _last = to


def strain(
    points: NDArray[np.floating], displacement: NDArray[np.floating], edges: NDArray[np.integer], owned: int | None
) -> float:
    """``e = max over front edges |d_i − d_j| / |x_i − x_j|``, the relative motion of neighbours in one move (ADR 030
    Context), over the edges with an owned node (this rank's; collective reductions are the caller's)."""

    if not len(edges):
        return 0.0
    count = len(points) if owned is None else owned
    keep = (edges[:, 0] < count) | (edges[:, 1] < count)
    a, b = edges[keep, 0], edges[keep, 1]
    lengths = np.linalg.norm(points[a] - points[b], axis=1)
    ok = lengths > 0.0
    if not ok.any():
        return 0.0
    return float((np.linalg.norm(displacement[a] - displacement[b], axis=1)[ok] / lengths[ok]).max())


def record_failed(comm: MPI.Comm, t: float | None, ratio: float, edge_strain: float, span: Span) -> None:
    """A move that failed (it tangled or distorted the mesh, or met contact): its ratio and strain, reduced over
    ``comm`` (collective), for the stop's message (ADR 030 decision 5). The run's record is not changed; the next move
    made, or a remesh that recovers (`forget_failed`), clears it."""

    global _failed
    _failed = (t, float(comm.allreduce(ratio, op=MPI.MAX)), float(comm.allreduce(edge_strain, op=MPI.MAX)), span)


def forget_failed() -> None:
    """The failed move was recovered from (a remesh, then a redo): it no longer explains a later stop."""

    global _failed
    _failed = None


def peek_failed() -> Move | None:
    """The move that just failed (`record_failed`), kept."""

    return _failed


def take_failed() -> Move | None:
    """The move that just failed (`record_failed`), forgotten."""

    global _failed
    failed, _failed = _failed, None
    return failed


def suggested_dt(dt: float, ratio: float, span: Span) -> float:
    """The requested ``dt`` scaled so the move's ratio meets the advisory (the ratio grows in proportion to the step):
    `ADVISORY` for a half-move, twice it for a whole step (the module docstring)."""

    return dt * (ADVISORY if span == "half-move" else 2.0 * ADVISORY) / ratio


def step_advice(dt: float | None, *, restate: bool = True) -> str:
    """What a stop on a moving route says about the step (ADR 030 decision 5): the move that failed, or else the last
    move made before the stop (a check after the move, such as the cell-volume limit), with its ratio per half-move or
    per step, and, when that exceeds the advisory, a suggested ``Δt``. ``restate`` False gives only the suggestion,
    for a message that already names the ratio (`moving_cell.cannot_advance`). Empty when nothing was recorded."""

    move = take_failed()
    which = "the failing move"
    if move is None:
        move, which = _last, "the last move before the stop"
    if move is None:
        return ""
    t, ratio, edge_strain, span = move
    at = "" if t is None else f" (to t = {t:g})"
    strain_text = "" if edge_strain != edge_strain else f", neighbour strain {edge_strain:.3g}"
    said = f"{which}{at} moved the front {ratio:.3g} of its node spacing in one {span}{strain_text}"
    limit = ADVISORY if span == "half-move" else 2.0 * ADVISORY
    if ratio <= limit or dt is None or not dt > 0.0:
        return f"{said}." if restate else ""
    suggestion = (
        f"Δt ≤ {suggested_dt(dt, ratio, span):.2g} (the requested {dt:g} scaled to a ratio of {limit:g} per {span}) is "
        f"suggested (vcell-fenics ADR 030 decision 5)."
    )
    if not restate:
        return suggestion
    return (
        f"{said}: a step that large can tangle the mesh, so the step, not the front's shape, may explain the stop; "
        f"{suggestion}"
    )


def record_capped(capped: int) -> None:
    """Count the nodes one applied move's entropy corner rule capped (ADR 026 decision 3); the same on every rank.
    A move undone (a tangle, then a remesh) is not counted; its redo is."""

    global _capped_run, _capped_interval
    _capped_run += capped
    _capped_interval += capped


def note(line: str) -> None:
    """A line for the run's log, taken once by the driver (`take_notes`)."""

    if line not in _noted:  # once per run: a moving partition is built afresh after each remesh
        _noted.add(line)
        _notes.append(line)


def take_notes() -> list[str]:
    """The lines noted since the last call."""

    lines = list(_notes)
    _notes.clear()
    return lines


def record(
    comm: MPI.Comm, t: float | None, ratio: float, position: NDArray[np.floating] | None, span: Span = "half-move"
) -> FrontStep:
    """Record one move's largest ratio on this rank (``position`` the node's, or None if the rank has none),
    reduced over ``comm``: collective. Returns the move's global record. A move made clears any earlier failed one
    (ADR 030 decision 5: a stop names only its own move)."""

    global _run, _interval, _failed, _last
    local = (float(ratio), comm.rank) if position is not None else (-1.0, comm.rank)
    best, owner = comm.allreduce(local, op=MPI.MAXLOC)
    where = comm.bcast(tuple(float(c) for c in position) if comm.rank == owner and position is not None else (), owner)
    step = FrontStep(max(best, 0.0), t, tuple(where))
    _failed, _last = None, (t, step.ratio, float("nan"), span)
    if _run is None or step.ratio > _run.ratio:
        _run = step
    if _interval is None or step.ratio > _interval.ratio:
        _interval = step
    return step


def take_interval() -> FrontStep | None:
    """The largest ratio since the last call (an output interval), and start a new interval."""

    global _interval, _capped_interval
    step, _interval = _interval, None
    if step is not None and _capped_interval:
        step = FrontStep(step.ratio, step.t, step.position, _capped_interval)
    _capped_interval = 0
    return step


def run_maximum() -> FrontStep | None:
    """The largest ratio since `reset`."""

    if _run is not None and _capped_run:
        return FrontStep(_run.ratio, _run.t, _run.position, _capped_run)
    return _run


def describe(step: FrontStep) -> str:
    """One line for the run's log."""

    at = "" if step.t is None else f" in the move to t = {step.t:g}"
    where = "" if not step.position else " at (" + ", ".join(f"{c:.4g}" for c in step.position) + ")"
    capped = f"; {step.capped} corner node moves capped (ADR 026)" if step.capped else ""
    return f"front step ratio {step.ratio:.3g} (node displacement / local node spacing){at}{where}{capped}"


def summary(step: FrontStep) -> dict[str, object]:
    """The summary's keys for the run's largest ratio."""

    keys: dict[str, object] = {
        "front_step_ratio_max": step.ratio,
        "front_step_ratio_max_t": step.t,
        "front_step_ratio_max_position": list(step.position),
    }
    if step.ratio > ADVISORY:
        keys["front_step_ratio_note"] = ADVICE
    if step.capped:
        keys["front_corners_capped"] = step.capped
    return keys


__all__ = [
    "ADVICE",
    "ADVISORY",
    "FrontStep",
    "describe",
    "edges_of",
    "forget_failed",
    "mark",
    "note",
    "peek_failed",
    "record",
    "record_capped",
    "record_failed",
    "reset",
    "rewind",
    "run_maximum",
    "step_advice",
    "step_ratio",
    "strain",
    "suggested_dt",
    "summary",
    "take_failed",
    "take_interval",
    "take_notes",
]
