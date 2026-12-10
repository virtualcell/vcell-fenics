"""The front's step ratio: how far a moving front moves in one mesh move against its own node spacing (rear-edge
remedy 2, `backend/front_step.py`). Each route that moves a front records every move; the runner logs the largest
ratio per output and puts the run's largest in its summary, advising a smaller step above 0.3."""

from __future__ import annotations

import json
import math
from pathlib import Path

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
