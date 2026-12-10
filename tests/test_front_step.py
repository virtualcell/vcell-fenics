"""The front's step ratio: how far a moving front moves in one mesh move against its own node spacing (rear-edge
remedy 2, `backend/front_step.py`). Each route that moves a front records every move; the runner logs the largest
ratio per output and puts the run's largest in its summary, advising a smaller step above 0.3."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import ufl
from dolfinx import fem
from dolfinx.mesh import create_unit_square, entities_to_geometry
from mpi4py import MPI

from tests.test_moving_partition import _cell, _model
from vcell_fenics.backend import front_step
from vcell_fenics.backend.discrete import _MeshMotion
from vcell_fenics.backend.multi_compartment import integrate_multi_compartment, realize_multi_compartment
from vcell_fenics.formalism import load_yaml


def _polygon(n: int, radius: float) -> tuple[np.ndarray, np.ndarray]:
    angles = 2.0 * math.pi * np.arange(n) / n
    points = radius * np.column_stack([np.cos(angles), np.sin(angles)])
    return points, np.column_stack([np.arange(n), (np.arange(n) + 1) % n])


def test_the_ratio_is_the_displacement_over_the_shortest_edge_at_each_node() -> None:
    points, edges = _polygon(40, 2.0)
    spacing = 2.0 * 2.0 * math.sin(math.pi / 40)
    shift = np.tile([0.03, -0.04], (40, 1))  # |d| = 0.05 at every node
    ratio, node = front_step.step_ratio(points, shift, edges)
    assert ratio == pytest.approx(0.05 / spacing, rel=1e-12)
    # one node moving further takes the maximum
    shift[7] *= 3.0
    ratio, node = front_step.step_ratio(points, shift, edges)
    assert node == 7 and ratio == pytest.approx(0.15 / spacing, rel=1e-12)
    # a node's spacing is its shorter edge: squeeze one edge and both its nodes see it
    points[11] = points[10] + 0.25 * (points[11] - points[10])
    shift[:] = [0.03, -0.04]
    ratio, node = front_step.step_ratio(points, shift, edges)
    assert node in (10, 11) and ratio == pytest.approx(0.05 / (0.25 * spacing), rel=1e-9)
    # only a rank's own nodes count
    ratio, node = front_step.step_ratio(points, shift, edges, owned=10)
    assert node < 10 and ratio == pytest.approx(0.05 / spacing, rel=1e-12)


def test_a_triangulated_front_takes_its_triangles_edges() -> None:
    triangles = np.array([[0, 1, 2], [0, 2, 3]])
    edges = front_step.edges_of(triangles)
    assert {tuple(sorted(e)) for e in edges.tolist()} == {(0, 1), (1, 2), (0, 2), (2, 3), (0, 3)}
    points = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]])
    ratio, _ = front_step.step_ratio(points, np.full((4, 3), [0.0, 0.0, 0.2]), edges)
    assert ratio == pytest.approx(0.2, rel=1e-12)  # every node has a unit edge


def test_the_record_keeps_the_run_and_interval_maxima_and_advises_above_0_3() -> None:
    comm = MPI.COMM_WORLD
    front_step.reset()
    assert front_step.run_maximum() is None and front_step.take_interval() is None
    front_step.record(comm, 0.1, 0.12, np.array([1.0, 2.0]))
    front_step.record(comm, 0.2, 0.25, np.array([3.0, 4.0]))
    interval = front_step.take_interval()
    assert interval is not None and (interval.ratio, interval.t, interval.position) == (0.25, 0.2, (3.0, 4.0))
    front_step.record(comm, 0.3, 0.05, None if comm.rank else np.array([5.0, 6.0]))
    later = front_step.take_interval()
    assert later is not None and later.ratio == 0.05
    run = front_step.run_maximum()
    assert run is not None and run.ratio == 0.25 and run.t == 0.2
    assert "front_step_ratio_note" not in front_step.summary(run)
    assert front_step.summary(run)["front_step_ratio_max"] == 0.25
    front_step.record(comm, 0.4, 0.41, np.array([0.0, 0.0]))
    advised = front_step.summary(front_step.run_maximum())  # type: ignore[arg-type]
    assert advised["front_step_ratio_note"] == front_step.ADVICE and advised["front_step_ratio_max_t"] == 0.4
    front_step.reset()


def test_a_translated_mesh_records_its_step_over_its_boundary_spacing() -> None:
    # the single-domain route: a unit square of n × n squares translated by (v, 0) per step of dt; its boundary
    # edges are 1/n long, so the ratio is v·dt·n
    n, v, dt = 8, 0.5, 0.1
    mesh = create_unit_square(MPI.COMM_WORLD, n, n)
    motion = _MeshMotion(mesh, ufl.as_vector((fem.Constant(mesh, v), fem.Constant(mesh, 0.0))), fem.Constant(mesh, dt))
    front_step.reset()
    motion.advance(t=dt)
    step = front_step.run_maximum()
    assert step is not None and step.t == dt
    assert step.ratio == pytest.approx(v * dt * n, rel=1e-12)
    front_step.reset()


def test_a_translated_partition_records_each_half_move() -> None:
    # the moving partition: a disk translated by (v, 0) moves by v·Δt/2 per half-move, every node alike (a rigid
    # motion keeps the slide's fractions), so the ratio is v·Δt/2 over the membrane's shortest edge
    v, strides, t_final = 0.4, 4, 0.2
    geometry = realize_multi_compartment(_cell(), h=0.08, compartments={"cyto"})
    membrane = geometry.membranes["pm"].mesh
    ends = entities_to_geometry(membrane, 1, np.arange(membrane.topology.index_map(1).size_local, dtype=np.int32))
    x = membrane.geometry.x
    shortest = float(np.linalg.norm(x[ends[:, 0]] - x[ends[:, 1]], axis=1).min())
    md = load_yaml(_model(f"[{v}, 0.0]", {"u": ("cyto", "0.1", "1.0"), "rho": ("pm", "0.1", "1.0")}))
    front_step.reset()
    integrate_multi_compartment(
        md,
        geometry,
        t_final=t_final,
        motion_membrane="pm",
        stride_ends=[t_final * k / strides for k in range(1, strides + 1)],
    )
    step = front_step.run_maximum()
    assert step is not None
    assert step.ratio == pytest.approx(v * (t_final / strides / 2.0) / shortest, rel=1e-6)
    front_step.reset()


def test_the_runner_logs_the_ratio_and_puts_it_in_the_summary(
    tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    # the single-domain moving route through the CLI: a disk translated at unit speed (sin t, cos t); at the
    # task's dt = 0.1 its front moves about one node spacing (≈ 0.096) per step, so dt = 0.01 here
    from tests.test_moving_boundary_run import _BUNDLE, _MB
    from vcell_fenics.cli import main

    assert main(["--simtask", str(_MB), "--out", str(tmp_path), "--dt", "0.01"]) == 0
    run = json.loads((tmp_path / _BUNDLE / "provenance" / "summary.json").read_text())["run"]
    assert 0.0 < run["front_step_ratio_max"] < front_step.ADVISORY
    assert len(run["front_step_ratio_max_position"]) == 2 and 0.0 < run["front_step_ratio_max_t"] <= 1.0
    assert "front_step_ratio_note" not in run
    err = capfd.readouterr().err
    assert err.count("front step ratio") == 10  # one line per output after the first
    assert "a smaller Δt is advised" not in err


def test_a_large_step_is_advised_against_once(tmp_path: Path, capfd: pytest.CaptureFixture[str]) -> None:
    # the task as written, dt = 0.1 at unit speed: the front moves about its node spacing every step (a rigid
    # translation, which survives it; the advice is about fronts that fold)
    from tests.test_moving_boundary_run import _BUNDLE, _MB
    from vcell_fenics.cli import main

    assert main(["--simtask", str(_MB), "--out", str(tmp_path), "--t-final", "0.3"]) == 0
    run = json.loads((tmp_path / _BUNDLE / "provenance" / "summary.json").read_text())["run"]
    assert run["front_step_ratio_max"] == pytest.approx(1.04, abs=0.05)
    assert run["front_step_ratio_note"] == front_step.ADVICE
    assert capfd.readouterr().err.count("a smaller Δt is advised") == 1


def test_edges_of_refuses_a_cell_that_is_not_p1() -> None:
    with pytest.raises(ValueError, match="2, 3 or 4 nodes"):
        front_step.edges_of(np.zeros((3, 6), dtype=np.int64))


def test_the_spacing_is_measured_before_the_move() -> None:
    # a uniform dilation v = k·x: each step stretches every boundary edge by (1 + k·dt), so the spacing after the
    # move would give a ratio smaller by that factor; the corner (1, 1) moves furthest, k·dt·√2
    n, k, dt = 4, 5.0, 0.1
    mesh = create_unit_square(MPI.COMM_WORLD, n, n)
    x = ufl.SpatialCoordinate(mesh)
    motion = _MeshMotion(mesh, k * x, fem.Constant(mesh, dt))
    front_step.reset()
    motion.advance(t=dt)
    step = front_step.run_maximum()
    assert step is not None
    assert step.ratio == pytest.approx(k * dt * math.sqrt(2.0) * n, rel=1e-12)  # not / (1 + k·dt)
    front_step.reset()


def _square_with_a_fine_interior() -> Any:
    # the unit square's four corners and a tiny triangle at its centre: the front (the boundary) has edges of
    # length 1, while interior edges are 0.01 long
    import basix.ufl
    from dolfinx.mesh import create_mesh
    from scipy.spatial import Delaunay

    if MPI.COMM_WORLD.rank == 0:
        c = 0.5
        points = np.array(
            [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [c, c], [c + 0.01, c], [c, c + 0.01]], dtype=np.float64
        )
        cells = Delaunay(points).simplices.astype(np.int64)
    else:
        points, cells = np.zeros((0, 2)), np.zeros((0, 3), dtype=np.int64)
    element = basix.ufl.element("Lagrange", "triangle", 1, shape=(2,))
    return create_mesh(MPI.COMM_WORLD, cells, ufl.Mesh(element), points)


def test_only_the_fronts_own_edges_set_its_spacing() -> None:
    mesh = _square_with_a_fine_interior()
    v, dt = 1.0, 0.1
    motion = _MeshMotion(mesh, ufl.as_vector((fem.Constant(mesh, v), fem.Constant(mesh, 0.0))), fem.Constant(mesh, dt))
    front_step.reset()
    motion.advance(t=dt)
    step = front_step.run_maximum()
    # 0.1 over the boundary's unit edges; the interior's 0.01 edges would give 10
    assert step is not None and step.ratio == pytest.approx(v * dt, rel=1e-12)
    front_step.reset()


def test_the_partition_records_the_displacement_after_the_slide() -> None:
    # a membrane flowing along itself, v = A sin θ t̂ on the fixed circle: the slide keeps its nodes in place, so
    # the moves are tiny; recording the front's velocity before the slide would give A·(Δt/2) over the spacing
    amplitude, strides, t_final = 0.5, 4, 0.2
    geometry = realize_multi_compartment(_cell(), h=0.08, compartments={"cyto"})
    membrane = geometry.membranes["pm"].mesh
    ends = entities_to_geometry(membrane, 1, np.arange(membrane.topology.index_map(1).size_local, dtype=np.int32))
    x = membrane.geometry.x
    shortest = float(np.linalg.norm(x[ends[:, 0]] - x[ends[:, 1]], axis=1).min())
    r = "sqrt(geom.x[0]**2 + geom.x[1]**2)"
    velocity = f"{amplitude} * geom.x[1] / {r} * [-geom.x[1], geom.x[0]] / {r}"
    md = load_yaml(_model(velocity, {"u": ("cyto", "0.1", "1.0"), "rho": ("pm", "0.1", "1.0")}))
    front_step.reset()
    integrate_multi_compartment(
        md,
        geometry,
        t_final=t_final,
        motion_membrane="pm",
        stride_ends=[t_final * k / strides for k in range(1, strides + 1)],
    )
    step = front_step.run_maximum()
    unslid = amplitude * (t_final / strides / 2.0) / shortest
    assert step is not None and step.ratio < 0.1 * unslid, (step.ratio if step else None, unslid)
    front_step.reset()


def test_a_failed_run_keeps_its_largest_ratio_in_its_summary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # a run that moved its front and then failed: its summary records the ratio its failure came at
    from tests.test_moving_boundary_run import _BUNDLE, _MB
    from vcell_fenics.cli import main

    calls = [0]
    take = front_step.take_interval

    def failing() -> front_step.FrontStep | None:
        calls[0] += 1
        if calls[0] == 2:
            raise RuntimeError("stopped for the test")
        return take()

    monkeypatch.setattr(front_step, "take_interval", failing)
    assert main(["--simtask", str(_MB), "--out", str(tmp_path), "--t-final", "0.3"]) != 0
    summary = json.loads((tmp_path / _BUNDLE / "provenance" / "summary.json").read_text())
    assert summary["status"] == "failed" and "stopped for the test" in summary["error"]
    assert summary["run"]["front_step_ratio_max"] > 0.0


# Under MPI: a graded unit square's boundary as the front (`discrete._front_edges`), each node's spacing reduced to
# its owner (`front_step.step_ratio` with the geometry's index map), every owned node's spacing printed by position
_MPI_PROBE = """
import json, numpy as np
from mpi4py import MPI
from dolfinx.mesh import create_unit_square
from vcell_fenics.backend import front_step
from vcell_fenics.backend.discrete import _front_edges

comm = MPI.COMM_WORLD
n = 8
mesh = create_unit_square(comm, n, n)
x = mesh.geometry.x
x[:, 0] = x[:, 0] ** 2  # graded along x: a node's two boundary edges differ, so a missing one shows
edges, owned = _front_edges(mesh)
points = x[:, :2]
index_map = mesh.geometry.index_map()
spacing = np.full(len(points), np.inf)
lengths = np.linalg.norm(points[edges[:, 0]] - points[edges[:, 1]], axis=1)
np.minimum.at(spacing, edges[:, 0], lengths)
np.minimum.at(spacing, edges[:, 1], lengths)
front_step._reduce_to_owners(spacing, index_map)
mine = [
    (round(float(p[0]), 12), round(float(p[1]), 12), float(s))
    for p, s in zip(points[:owned], spacing[:owned])
    if np.isfinite(s)
]
front_step.reset()
shift = np.tile([0.05, 0.0], (len(points), 1))
ratio, node = front_step.step_ratio(points, shift, edges, owned, index_map=index_map)
front_step.record(comm, 0.1, ratio, points[node] if node >= 0 else None)
everyone = comm.gather(mine, root=0)
if comm.rank == 0:
    nodes = sorted(t for part in everyone for t in part)
    print("PROBE " + json.dumps({"nodes": nodes, "ratio": front_step.run_maximum().ratio}))
"""


def _probe(ranks: int) -> dict[str, Any]:
    import subprocess
    import sys

    mpiexec = Path(sys.executable).parent / "mpiexec"
    result = subprocess.run(
        [str(mpiexec), "-n", str(ranks), sys.executable, "-c", _MPI_PROBE], capture_output=True, text=True, timeout=600
    )
    assert result.returncode == 0, result.stderr[-3000:]
    line = next(ln for ln in result.stdout.splitlines() if ln.startswith("PROBE "))
    found: dict[str, Any] = json.loads(line.removeprefix("PROBE "))
    return found


@pytest.mark.integration
def test_every_owned_node_has_its_true_spacing_on_two_ranks() -> None:
    serial, parallel = _probe(1), _probe(2)
    assert len(serial["nodes"]) == 4 * 8  # the square's boundary nodes, each counted once, by its owner
    assert parallel["nodes"] == serial["nodes"]  # every node's spacing, edges held on the other rank included
    assert serial["ratio"] == pytest.approx(0.05 * 8**2, rel=1e-12)  # 0.05 over the shortest edge, 1/n²
    assert parallel["ratio"] == pytest.approx(serial["ratio"], rel=1e-12)


@pytest.mark.skip(
    reason="needs the ghost-cell fix to `_cell_volumes` (feat/025-image-moving-2d, c6cf361): on 2 ranks "
    "`_MeshMotion` refuses its own mesh before it moves; unskip once that lands"
)
def test_a_moving_run_reports_the_same_ratio_on_two_ranks(tmp_path: Path) -> None:
    import subprocess
    import sys

    from tests.test_moving_boundary_run import _BUNDLE, _MB

    mpiexec = Path(sys.executable).parent / "mpiexec"
    ratios = []
    for ranks in (1, 2):
        out = tmp_path / f"n{ranks}"
        command = [str(mpiexec), "-n", str(ranks), sys.executable, "-m", "vcell_fenics.cli", "--simtask", str(_MB)]
        result = subprocess.run(
            [*command, "--out", str(out), "--t-final", "0.3", "--dt", "0.01"], capture_output=True, text=True
        )
        assert result.returncode == 0, result.stderr[-3000:]
        run = json.loads((out / _BUNDLE / "provenance" / "summary.json").read_text())["run"]
        ratios.append(run["front_step_ratio_max"])
    assert ratios[1] == pytest.approx(ratios[0], rel=1e-9)
