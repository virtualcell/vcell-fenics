"""Run a loaded model and write its results bundle — the solver half of the CLI.

``cli`` turns files and flags into a :class:`ModelInput` and :class:`RunOptions`; this module solves
and writes the [ADR 010](../../docs/decisions/010-results-bundle-vtu-zarr.md) bundle
``<out>/<prefix>.fenics/``: one VTU per VCell domain, zarr ``(T, N)`` fields at every output time,
per-time statistics, the manifest — and, under ``provenance/``, the resolved native formalism
(``math.yaml`` / ``geometry.yaml``) and ``summary.json``.

The solver path is chosen by the model rather than by a flag:

- equations on **one** subdomain → ``realize`` → ``assemble`` → backward Euler (dt snapped per output
  interval) or adaptive method of lines (outputs recorded from the integrator's own monitor);
- equations on **two or more** subdomains of a fixed geometry → ``realize_multi_compartment`` →
  ``integrate_multi_compartment`` (adaptive method of lines over one scalar P1 block per species per
  region and a Real per region variable): any number of compartments and membranes, **membrane
  species** (receptor–ligand binding, membrane reactions), **region variables**, box-face values per
  compartment. This replaced the two-compartment routing to ``integrate_interface_coupled`` /
  ``integrate_membrane_coupled`` on 2026-09-28; those stay for their tests and cross-validation;
- a **moving** subdomain (a VCell moving-boundary front: prescribed-velocity motion of the volume it
  encloses) → ``realize`` → ``assemble`` → backward Euler through the ALE driver, remeshing when the
  moving mesh degrades; the bundle records the mesh's coordinates every row and a new segment per
  remesh (ADR 010 §2–3). A moving membrane with equations on several subdomains moves the whole partition
  through the multi-compartment solver instead (ADR 014);
- a **cell force balance** (T9, ADR 018) with species on its member, on a fixed skeleton (ADR 021 decision 3)
  → ``realize_multi_compartment`` → the multi-compartment solver, which hands the force balance to its own
  assembler on the member's mesh and strides (ADR 021 decisions 1 and 8): the velocity from the species, then
  the species by the method of lines with it held, strides of at most dt snapped per output interval. Species
  in the other compartments run beside them, coupled across a held membrane. Each row holds the species and
  the velocity solved from them, by component (``v_x``, ``v_y``; ADR 010 §3, "Vector fields"). Any other T9
  model is refused by name before a bundle starts.

Out of scope, each with its own driver: Stokes/FSI, phase field, membrane species on a moving front, and
a lone surface PDE coupled to a single bulk (§1.6.6) — those raise a message naming the limitation.
"""

from __future__ import annotations

import json
import math
import sys
import warnings
from collections.abc import Callable, Collection, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING, Any

import dolfinx
import numpy as np
from mpi4py import MPI

import vcell_fenics
from vcell_fenics.backend import fitted_normal, front_step
from vcell_fenics.backend.assemble import assemble
from vcell_fenics.backend.discrete import DiscreteProblem
from vcell_fenics.backend.geometry import Geometry
from vcell_fenics.backend.reaction_diffusion import integrate_discrete_problem
from vcell_fenics.backend.realize import ImageGeometryWarning, realize
from vcell_fenics.backend.remesh_3d import RemeshWarning
from vcell_fenics.backend.tolerances import (
    DEFAULT_TOLERANCE_FLOOR,
    SpeciesScales,
    ToleranceScaling,
    tolerance_summary,
)
from vcell_fenics.formalism import GeometryDescription, MathDescription, dump_geometry_yaml, dump_yaml
from vcell_fenics.formalism.schema import REGION_SPACE, TemplateEquation
from vcell_fenics.formalism.templates import CELL_FORCE_BALANCE
from vcell_fenics.results import BundleRecorder, BundleWriter, SolverInfo, SourceInfo
from vcell_fenics.results.schema import VECTOR_SUFFIXES, DomainKind, VectorComponent
from vcell_fenics.status import COMPILING, MESHING, SOLVING, WRITING, NullReporter, StatusReporter

if TYPE_CHECKING:
    from vcell_fenics.backend.multi_compartment import MultiCompartmentGeometry


class RunError(Exception):
    """The request cannot be run as asked (an unsupported model shape or option): a user error."""


@dataclass(frozen=True)
class ModelInput:
    """A loaded model plus where it came from and what the source suggests for the run.

    `suggested_*` are the source's own settings (a VCell simulation's duration, output interval,
    mesh size) when it carried them — used as defaults so a `.vcml` runs with no further flags, and
    always overridable.
    """

    geometry: GeometryDescription
    math: MathDescription
    source: str  # "simtask" | "vcml" | "vcell-yaml" | "native"
    provenance: dict[str, Any] = field(default_factory=dict)
    suggested_t_final: float | None = None
    suggested_output_dt: float | None = None
    suggested_h: float | None = None
    # A VCell SimulationTask says more (ADR 011 §2): an explicit output schedule, a time step, error
    # tolerances, the FEniCSx options block, and where VCell expects the job's results.
    suggested_output_times: tuple[float, ...] | None = None
    suggested_dt: float | None = None
    suggested_rtol: float | None = None
    suggested_atol: float | None = None
    suggested_fe_degree: int | None = None
    suggested_time_integration: str | None = None
    suggested_out_dir: Path | None = None
    suggested_prefix: str | None = None


@dataclass(frozen=True)
class RunOptions:
    """The resolved discretisation for one run — every field already defaulted.

    `output_times` are the rows the bundle will hold, starting with the initial state at 0 and ending
    at `t_final`; they need not be uniform. `dt` is the backward-Euler step (snapped per output
    interval so every output lands on a step); `rtol`/`atol` drive the adaptive method of lines.
    `persistent_integrator` keeps one integrator across a cell force balance's strides (a solver option, off
    by default; `integrate_multi_compartment`). `tolerance_scaling` (ADR 022): `"species"` gives each species
    its own absolute tolerance from its scale, `atol` the ceiling; `"scalar"` keeps `rtol`/`atol` for every
    unknown. `tolerance_floor`: a species whose scale is at most this fraction of the largest species' keeps `atol`
    (machine epsilon by default; raise it so a trace species cannot set the step).
    """

    h: float
    dt: float
    t_final: float
    output_times: tuple[float, ...]
    fe_degree: int
    time_integration: str  # "backward_euler" | "method_of_lines"
    rtol: float = 1.0e-6
    atol: float = 1.0e-8
    persistent_integrator: bool = False
    tolerance_scaling: ToleranceScaling = "species"
    tolerance_floor: float = DEFAULT_TOLERANCE_FLOOR

    def __post_init__(self) -> None:
        times = self.output_times
        if not times or times[0] != 0.0 or times[-1] != self.t_final or any(b <= a for a, b in pairwise(times)):
            raise RunError(f"output times must rise strictly from 0 to t_final={self.t_final}, got {list(times)}")
        if not (math.isfinite(self.tolerance_floor) and 0.0 <= self.tolerance_floor < 1.0):
            raise RunError(f"tolerance floor must lie in [0, 1), got {self.tolerance_floor!r}")


def uniform_output_times(t_final: float, output_dt: float) -> tuple[float, ...]:
    """``0, Δ, 2Δ, …, t_final`` with ``Δ ≈ output_dt`` adjusted so the last time is exactly ``t_final``."""

    n = max(1, round(t_final / output_dt))
    return (*(t_final * k / n for k in range(n)), t_final)  # the last one exactly, not t_final·n/n


def run_model(
    model: ModelInput,
    options: RunOptions,
    out_dir: Path,
    *,
    prefix: str = "results",
    write_fields: bool = True,
    flag_overrides: dict[str, Any] | None = None,
    status: StatusReporter | None = None,
) -> dict[str, Any]:
    """Realize, integrate, and write the bundle ``out_dir/<prefix>.fenics``. Returns the summary.
    ``flag_overrides`` records which settings an explicit flag took over from the model (manifest
    ``solver.overrides``); ``status`` hears each phase (meshing, compiling, solving, writing results),
    progress during the solve and a data event per written row (ADR 011 §4) — starting/completed/failed
    are the caller's, since they bracket more than the solve."""

    # The model's shape (and any refusal of it) is settled before anything is written.
    reporter = _PhasedProgress(status if status is not None else NullReporter(), options.t_final)
    # a cell force balance (T9) is realized and checked first, so a refusal writes nothing (ADR 021 decision 3)
    force_balance = _prepare_cell_force_balance(model, options, reporter) if _cell_force_balance(model.math) else None
    if force_balance is not None and options.time_integration != "method_of_lines":
        options = replace(options, time_integration="method_of_lines")  # the manifest records what runs
    if options.persistent_integrator and force_balance is None:
        log("note: --persistent-integrator applies to a cell force balance's strides only; it is ignored")
    elif options.persistent_integrator and force_balance is not None and force_balance.moving_membrane is not None:
        log(
            "note: --persistent-integrator applies to a cell force balance on a fixed skeleton; on a moving cell each "
            "mesh move remaps the species, so every stride restarts its integrator (ADR 024 decision 5); it is ignored"
        )
    moving = [] if force_balance is not None else _moving_subdomains(model)
    # a moving membrane with equations on more than one subdomain (its species, both sides' species): the
    # multi-compartment solver moves the whole partition (ADR 014); one subdomain is the moving path's (ADR 013)
    moving_partition = _moving_partition_membrane(model, moving)
    multi = (not moving and _is_multi_compartment(model)) or moving_partition is not None or force_balance is not None
    if moving_partition is not None:
        moving = []
    _refuse_a_normal_law_on_a_lone_moving_membrane(model, moving)
    if not multi and force_balance is None:
        _refuse_region_variables(model.math)
        options = _scheme_for_nonlinear(model, options)
    comm = MPI.COMM_WORLD
    bundle = out_dir / f"{prefix}.fenics"
    if comm.rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
    comm.barrier()

    writer = BundleWriter(
        bundle,
        comm=comm,
        planned_times=options.output_times,
        source=_source_info(model),
        solver=SolverInfo(
            version=vcell_fenics.__version__,
            dolfinx=str(getattr(dolfinx, "__version__", "unknown")),
            mpi_ranks=comm.size,
            options=asdict(options),
            overrides=dict(flag_overrides or {}),
        ),
        write_fields=write_fields,
    )
    recorder = BundleRecorder(writer, comm=comm)
    recorder.on_row(lambda t, row: reporter.row(t))
    # how far the front moves per mesh move against its node spacing (rear-edge remedy 2): a line per output
    front_step.reset()
    fitted_normal.reset()  # the 3D moving membrane's fitted normal and its diagnostic (vcell-fenics ADR 029)
    advised = [False, False]

    def front_step_line(t: float, row: int) -> None:
        for line in front_step.take_notes():  # e.g. the moving front's law (ADR 026 decision 2)
            log(line)
        if fitted_normal.warn_needed() and not advised[1]:  # ADR 029 decision 5: the membrane is under-resolved
            advised[1] = True
            log(f"warning: {fitted_normal.WARNING}")
        step = front_step.take_interval()
        if step is None:
            return
        log(f"t = {t:g}: largest {front_step.describe(step)} since the last output")
        if step.ratio > front_step.ADVISORY and not advised[0]:
            advised[0] = True
            log(f"warning: {front_step.ADVICE}")

    recorder.on_row(front_step_line)
    # the moving cell's time-step guard (vcell-fenics ADR 030), one per run, carried across its remeshes
    guard: Any = None
    if force_balance is not None and force_balance.moving_membrane is not None:
        from vcell_fenics.backend.step_guard import StepGuard

        guard = StepGuard(t_final=options.t_final)

        def guard_line(t: float, row: int) -> None:
            for line in guard.take_notes():
                log(line)
            line = guard.take_interval()
            if line is not None:
                log(f"t = {t:g}: {line} since the last output")

        recorder.on_row(guard_line)
    run_info: dict[str, Any] = {
        "h": options.h,
        "t_final": options.t_final,
        "fe_degree": options.fe_degree,
        "mpi_ranks": comm.size,
        "backend": "ale" if moving else "multi_compartment" if multi else "single_mesh",
    }
    if guard is not None:  # entered before the run, so a failed run's summary has them (ADR 030 decision 6)
        run_info |= {"dt_requested": options.dt, "z_target": guard.z_target, "z_max": guard.z_max}
    # each species' running maximum, across strides and remeshes (ADR 022)
    scales = SpeciesScales(floor=options.tolerance_floor)
    try:
        if force_balance is not None:
            cells, steps, strides, counts = _run_multi_compartment(
                model,
                options,
                recorder,
                reporter,
                scales,
                force_balance=force_balance,
                motion_membrane=force_balance.moving_membrane,
                step_guard=guard,
            )
            run_info |= {
                "dt": max(b - a for a, b in pairwise([0.0, *_stride_ends(options)])),  # the longest stride
                "dt_requested": options.dt,
                "strides": strides,
            }
            if force_balance.moving_membrane is not None:  # one cell moving (ADR 023; ADR 024 decision 5)
                from vcell_fenics.backend.moving_cell import SCHEME, SCHEME_NO_SPECIES

                run_info |= {
                    "moving_membrane": force_balance.moving_membrane,
                    "scheme": SCHEME if force_balance.species else SCHEME_NO_SPECIES,
                    "solves": counts["solves"],
                    "remeshes": counts["remeshes"],
                    **guard.summary(),  # the step guard's record (ADR 030 decision 6)
                }
                if force_balance.species:
                    run_info |= {"time_integration": "method_of_lines", "steps": steps, **_tolerances(options, scales)}
            else:
                run_info |= {
                    "time_integration": "method_of_lines",
                    "coupling": "staggered",
                    "steps": steps,
                    **_tolerances(options, scales),
                    "integrator": "persistent" if options.persistent_integrator else "fresh per stride",
                }
        elif moving:
            cells, steps, dt_used, remeshes, strides = _run_moving(model, moving, options, recorder, reporter, scales)
            run_info |= {
                "dt": dt_used,
                "dt_requested": options.dt,
                "time_integration": options.time_integration,
                "steps": steps,
                "remeshes": remeshes,
            }
            if options.time_integration == "method_of_lines":  # dt is the stride; steps are the integrator's
                run_info |= {"strides": strides, **_tolerances(options, scales)}
            from vcell_fenics.backend.ale import SCHEME_BACKWARD_EULER, SCHEME_METHOD_OF_LINES

            run_info["scheme"] = (  # the front's and the species' (ADR 027 decision 6)
                SCHEME_METHOD_OF_LINES if options.time_integration == "method_of_lines" else SCHEME_BACKWARD_EULER
            )
        elif multi:
            cells, steps, _, _ = _run_multi_compartment(
                model, options, recorder, reporter, scales, motion_membrane=moving_partition
            )
            run_info |= {"time_integration": "method_of_lines", "steps": steps, **_tolerances(options, scales)}
            if moving_partition is not None:  # a prescribed front's stride (ADR 027 decision 6)
                from vcell_fenics.backend.moving_partition import prescribed_front_scheme

                run_info |= {
                    "moving_membrane": moving_partition,
                    "scheme": prescribed_front_scheme(model.math, moving_partition),
                }
        else:
            cells, steps, dt_used = _run_single_mesh(model, options, recorder, reporter, scales)
            run_info |= {
                "dt": None if math.isnan(dt_used) else dt_used,  # the method of lines has no fixed step here
                "dt_requested": options.dt,
                "time_integration": options.time_integration,
                "steps": steps,
            }
            if options.time_integration == "method_of_lines":
                run_info |= _tolerances(options, scales)
    except BaseException as error:
        message = f"{type(error).__name__}: {error}"
        step = front_step.run_maximum()
        if step is not None or guard is not None:  # a run that moved its front: the ratio its failure came at
            if guard is not None:
                for line in guard.take_notes():
                    log(line)
            if step is not None:
                log(f"the run's largest {front_step.describe(step)}")
                if step.ratio > front_step.ADVISORY and not advised[0]:
                    log(f"warning: {front_step.ADVICE}")
            failed = {
                "source": model.provenance,
                "bundle": str(bundle),
                "status": "failed",
                "error": message,
                "run": run_info
                | (front_step.summary(step) if step is not None else {})
                | (guard.summary() if guard is not None else {})
                | fitted_normal.summary(),
                "outputs": recorder.records,
            }
            writer.write_provenance("summary.json", json.dumps(failed, indent=2) + "\n")
        writer.finalize("failed", message)
        raise
    largest_front_step = front_step.run_maximum()
    if largest_front_step is not None:
        run_info |= front_step.summary(largest_front_step)
    run_info |= fitted_normal.summary()  # the 3D normal and its largest h·κ and fallbacks (ADR 029 decisions 5, 8)
    if fitted_normal.warn_needed() and not advised[1]:
        log(f"warning: {fitted_normal.WARNING}")

    reporter.phase(WRITING)
    records = recorder.records
    vectors = force_balance.vectors() if force_balance is not None else {}
    components = {name for parts in vectors.values() for name in parts}
    summary: dict[str, Any] = {
        "source": model.provenance,
        "bundle": str(bundle),
        "geometry": {
            "name": model.geometry.name,
            "dim": model.geometry.dim,
            "cells": cells,
            "measure": sum(recorder.measure(domain) for domain in recorder.domains),
        },
        "run": run_info,
        **({"vectors": vectors} if vectors else {}),
        "species": [name for name in records[0]["species"] if name not in components] if records else [],
        "outputs": records,
    }
    writer.write_provenance("geometry.yaml", dump_geometry_yaml(model.geometry))
    writer.write_provenance("math.yaml", dump_yaml(model.math))
    writer.write_provenance("summary.json", json.dumps(summary, indent=2) + "\n")
    writer.finalize("completed")
    return summary


class _PhasedProgress:
    """The run's status, in phases: setup phases report no progress; the first time step — or the first
    output row past t = 0, for an integrator that reports nothing else — enters *solving*, whose progress
    is the fraction of simulated time; writing results comes at 100%."""

    def __init__(self, status: StatusReporter, t_final: float) -> None:
        self._status = status
        self._t_final = t_final
        self._solving = False

    def phase(self, name: str) -> None:
        fraction = 1.0 if name == WRITING else 0.0
        self._status.phase(name, fraction, fraction * self._t_final)

    def step(self, t: float) -> None:
        """A time step reached ``t``."""
        if self._enter_solving(t):
            return
        self._status.progress(t / self._t_final, t)

    def row(self, t: float) -> None:
        """An output row at ``t`` was written."""
        if t > 0.0:
            self._enter_solving(t)
        self._status.data(t, t / self._t_final)

    def _enter_solving(self, t: float) -> bool:
        if self._solving:
            return False
        self._solving = True
        self._status.phase(SOLVING, t / self._t_final, t)
        return True


def _cell_force_balance(math: MathDescription) -> bool:
    """Whether the model has a T9 `cell_force_balance` (ADR 018)."""

    return any(isinstance(eq, TemplateEquation) and eq.template == CELL_FORCE_BALANCE for eq in math.equations)


@dataclass
class _ForceBalanceRun:
    """A T9 model realized and checked before the bundle starts, so a refusal writes nothing. The run itself is
    the multi-compartment solver's (ADR 021 decision 8)."""

    geometry: MultiCompartmentGeometry
    compartments: set[str]
    member: str
    velocity: str
    gdim: int
    # the membrane a moving cell moves (ADR 023; ADR 024): material, or a growing front; None on a fixed skeleton
    moving_membrane: str | None = None
    species: tuple[str, ...] = ()  # a moving cell's species, on its member (ADR 024 decision 6)

    def components(self) -> list[str]:
        """The velocity's component names in the bundle (ADR 010 §3, "Vector fields")."""

        return [f"{self.velocity}{suffix}" for suffix in VECTOR_SUFFIXES[: self.gdim]]

    def vectors(self) -> dict[str, list[str]]:
        return {self.velocity: self.components()}


def _prepare_cell_force_balance(model: ModelInput, options: RunOptions, status: _PhasedProgress) -> _ForceBalanceRun:
    """Realize the geometry and check a cell force balance with species (ADR 021 decisions 3 and 8): a fixed
    skeleton, one member carrying species, species elsewhere coupled across a held membrane. The force balance is
    assembled once here, on placeholders for the species, so that what the scope check and the force balance refuse
    (a moving cell, several members, a membrane species on the cell's membrane, a slot that reads what it may not)
    is refused by name before any bundle is started, pointing at the stage that brings it. The multi-compartment
    solver's own refusals (a BC it does not apply, lab-frame advection) still come once the bundle has started,
    as on every multi-compartment run, and mark it failed."""

    from dolfinx import fem

    from vcell_fenics.backend.cell_force_balance import (
        ForceBalanceError,
        assemble_cell_force_balance,
        build_members_mesh,
        member_species,
        t9_equation,
    )
    from vcell_fenics.backend.multi_compartment import realize_multi_compartment
    from vcell_fenics.formalism.validator import validate_or_raise

    if options.fe_degree != 1:
        raise RunError(
            f"a cell force balance runs with P1 species and a P1 velocity; the element degree is "
            f"{options.fe_degree} (set it to 1)"
        )
    validate_or_raise(model.math)
    eq = t9_equation(model.math)
    from vcell_fenics.backend.moving_cell import moving_cell_scope, moving_membrane_of

    moving_membrane = moving_membrane_of(model.math)
    if moving_membrane is not None:  # one cell moving, with or without species (ADR 023; ADR 024)
        # ADR 025 lifts the image refusal for prescribed fronts only; a moving cell's scope (ADRs 023, 024) is
        # analytic geometries, and its own refusals (`moving_cell_scope`) stand
        images = [sv.name for sv in model.geometry.subvolumes if sv.type == "image"]
        if images:
            raise RunError(
                f"a cell force balance's moving cell on an image-based geometry (subvolumes {', '.join(images)}) is "
                "not in scope: one cell moving (vcell-fenics ADRs 023, 024) runs on an analytic geometry; ADR 025's "
                "image moving boundaries are prescribed fronts; a moving cell on an image is ADR 031 increment 3e"
            )
        return _prepare_moving_cell(model, options, status, eq.variable, moving_membrane, moving_cell_scope)
    if options.time_integration != "method_of_lines":
        log(
            "note: a cell force balance runs by method-of-lines strides, staggered (ADR 021 decision 1); "
            "--time-integration is ignored"
        )
    moving = _moving_subdomains(model)  # a prescribed, non-zero velocity; a stationary front (zero) is not listed
    if moving:
        raise RunError(
            f"the {CELL_FORCE_BALANCE!r} template (T9) governing {eq.variable!r} runs here only on a fixed skeleton "
            f"(ADR 021 decision 3) or with one moving membrane (ADR 023), but {', '.join(map(repr, moving))} has a "
            f"prescribed motion"
        )
    kinds = {sd.name: sd.kind for sd in model.math.subdomains}
    compartments = {e.subdomain for e in model.math.equations if kinds.get(e.subdomain) == "volume"}
    comm = MPI.COMM_WORLD
    status.phase(MESHING)
    log(f"realizing geometry {model.geometry.name!r} for the force balance on {eq.subdomain!r} at h = {options.h:g}")
    with _logged_geometry_warnings():
        geometry = realize_multi_compartment(model.geometry, h=options.h, compartments=compartments, comm=comm)
    status.phase(COMPILING)
    try:
        member, species = member_species(model.math, geometry)
        mesh = geometry.compartments[member].mesh
        placeholders = {s.variable: fem.Function(fem.functionspace(mesh, ("Lagrange", 1))) for s in species}
        assemble_cell_force_balance(
            model.math, geometry, prebuilt=build_members_mesh(model.math, geometry), fields=placeholders
        )
    except ForceBalanceError as error:
        if not str(error).startswith(("SpeciesNotYetSupported", "MovingSkeleton")):
            raise RunError(f"the cell force balance cannot be assembled: {error}") from error
        raise RunError(
            f"the {CELL_FORCE_BALANCE!r} template (T9) governing {eq.variable!r} runs here only in ADR 021 decision "
            f"3's scope (a fixed skeleton, one member carrying species, species elsewhere across a held membrane); "
            f"a moving cell runs with one moving membrane (ADR 023, ADR 024): {error}"
        ) from error
    names = {v.name for v in model.math.variables}
    gdim = mesh.geometry.dim
    clash = sorted(n for n in (f"{eq.variable}{s}" for s in VECTOR_SUFFIXES[:gdim]) if n in names)
    if clash:
        raise RunError(
            f"the velocity {eq.variable!r} is written to the bundle as {', '.join(clash)}, which the model already "
            f"uses as names; rename them"
        )
    return _ForceBalanceRun(
        geometry=geometry, compartments=compartments, member=member, velocity=eq.variable, gdim=gdim
    )


def _prepare_moving_cell(
    model: ModelInput,
    options: RunOptions,
    status: _PhasedProgress,
    velocity: str,
    membrane: str,
    scope: Callable[[Any, Any, str], Any],
) -> _ForceBalanceRun:
    """Realize and check one moving cell (ADR 023 decision 7; ADR 024 decision 6): its scope, and the force balance
    assembled once, reading placeholders for the member's species, so a refusal writes nothing. The member is
    realized with its membrane's inside."""

    from dolfinx import fem

    from vcell_fenics.backend.cell_force_balance import (
        ForceBalanceError,
        assemble_cell_force_balance,
        build_members_mesh,
    )
    from vcell_fenics.backend.multi_compartment import realize_multi_compartment

    kinds = {sd.name: sd.kind for sd in model.math.subdomains}
    compartments = {e.subdomain for e in model.math.equations if kinds.get(e.subdomain) == "volume"}
    inside = next((s.inside for s in model.geometry.surfaces if s.name == membrane), None)
    if inside is not None:
        compartments.add(inside)
    comm = MPI.COMM_WORLD
    status.phase(MESHING)
    log(f"realizing geometry {model.geometry.name!r} for the moving cell bounded by {membrane!r} at h = {options.h:g}")
    with _logged_geometry_warnings():
        geometry = realize_multi_compartment(model.geometry, h=options.h, compartments=compartments, comm=comm)
    status.phase(COMPILING)
    try:
        found = scope(model.math, geometry, membrane)
        mesh = geometry.compartments[found.member].mesh
        placeholders = {name: fem.Function(fem.functionspace(mesh, ("Lagrange", 1))) for name in found.species}
        assemble_cell_force_balance(
            model.math, geometry, prebuilt=build_members_mesh(model.math, geometry), fields=placeholders
        )
    except ForceBalanceError as error:
        raise RunError(f"the moving cell cannot run: {error}") from error
    names = {v.name for v in model.math.variables}
    gdim = geometry.parent_mesh.geometry.dim
    clash = sorted(n for n in (f"{velocity}{s}" for s in VECTOR_SUFFIXES[:gdim]) if n in names)
    if clash:
        raise RunError(
            f"the velocity {velocity!r} is written to the bundle as {', '.join(clash)}, which the model uses"
        )
    return _ForceBalanceRun(
        geometry=geometry,
        compartments=compartments,
        member=found.member,
        velocity=velocity,
        gdim=gdim,
        moving_membrane=membrane,
        species=tuple(found.species),
    )


def _scheme_for_nonlinear(model: ModelInput, options: RunOptions) -> RunOptions:
    """The single-mesh routes' time scheme (ADR 021 decision 2): a model with an expression nonlinear in its
    unknowns runs by the method of lines whatever was asked, since backward Euler assembles only affine terms. A
    linear model keeps the requested scheme. The returned options are what the manifest records."""

    from vcell_fenics.formalism.linearity import nonlinear_expressions
    from vcell_fenics.formalism.validator import validate_or_raise

    validate_or_raise(model.math)  # refused before the bundle starts, under either scheme
    if options.time_integration != "backward_euler":
        return options
    nonlinear = nonlinear_expressions(model.math)
    if not nonlinear:
        return options
    shown = "; ".join(str(e) for e in nonlinear[:3]) + (
        f"; and {len(nonlinear) - 3} more" if len(nonlinear) > 3 else ""
    )
    log(
        f"note: the model is nonlinear in its species ({shown}); backward Euler cannot assemble it, so it runs by "
        f"the method of lines (ADR 021 decision 2)"
    )
    return replace(options, time_integration="method_of_lines")


def _refuse_region_variables(math: MathDescription) -> None:
    """Region variables (§1.4.2 T5: a well-mixed species, the membrane potential) are solved by the
    multi-compartment solver. The single-mesh and moving paths refuse them before any bundle is started (#196)."""
    unhosted = [f"{v.name!r} on {v.subdomain!r}" for v in math.variables if v.space == REGION_SPACE]
    if unhosted:
        raise RunError(
            f"region variables are not solved yet here: {', '.join(unhosted)} — one value per region (a "
            f"well-mixed species or a membrane potential); only the multi-compartment solver hosts them so far "
            f"(a model with equations on two or more subdomains); see virtualcell/vcell-fenics#196"
        )


def _source_info(model: ModelInput) -> SourceInfo:
    provenance = model.provenance
    file = provenance.get("file") or provenance.get("math_file")
    job_index, task_id = provenance.get("job_index"), provenance.get("task_id")
    return SourceInfo(
        kind=model.source,
        file=str(file) if file is not None else None,
        sim_key=provenance.get("sim_key"),
        job_index=int(job_index) if job_index is not None else None,
        task_id=int(task_id) if task_id is not None else None,
    )


# -- the single-mesh path -----------------------------------------------------------------------------


def _tolerances(options: RunOptions, scales: SpeciesScales) -> dict[str, Any]:
    """The run's error control for its summary (ADR 022 decision 4): the tolerances asked for, the scaling, the
    norm, and each species' final scale and absolute tolerance."""
    return tolerance_summary(options.rtol, options.atol, options.tolerance_scaling, scales)


def _run_single_mesh(
    model: ModelInput,
    options: RunOptions,
    recorder: BundleRecorder,
    status: _PhasedProgress,
    scales: SpeciesScales,
) -> tuple[int, int, float]:
    """realize → assemble → integrate, writing a row at every output time. Returns (cells, steps, dt)."""

    comm = MPI.COMM_WORLD
    status.phase(MESHING)
    log(f"realizing geometry {model.geometry.name!r} (dim {model.geometry.dim}) at h = {options.h:g}")
    with _logged_geometry_warnings():
        geometry: Geometry = realize(model.geometry, h=options.h, comm=comm)
    domain = model.math.equations[0].subdomain
    cells = mesh_cell_count(geometry.mesh_of(domain))
    status.phase(COMPILING)
    log(f"assembling (fe_degree {options.fe_degree}, {cells} cells)")
    problem = assemble(model.math, geometry, dt=options.dt, fe_degree=options.fe_degree)
    if not isinstance(problem, DiscreteProblem):  # a CoupledGeometry cannot come out of `realize`
        raise RunError("this model assembles to a coupled bulk-surface problem, which the CLI does not drive yet")

    names = problem.variable_name.split(",")
    kind: DomainKind = "membrane" if geometry.kind_of(domain) == "surface" else "volume"
    recorder.add_domain(
        domain,
        kind,
        problem.V.mesh,
        [(name, source) for name, source in zip(names, _channels(problem.unknown, len(names)), strict=True)],
    )
    recorder.open()

    if options.time_integration == "method_of_lines":
        log(f"integrating to t = {options.t_final:g} (method of lines, adaptive; {len(options.output_times)} outputs)")

        def on_output(t: float, snapshot: Any) -> None:
            recorder.capture(t, {domain: _channels(snapshot, len(names))}, progress=t / options.t_final)

        result = integrate_discrete_problem(
            problem,
            t_final=options.t_final,
            rtol=options.rtol,
            atol=options.atol,
            tolerance_scaling=options.tolerance_scaling,
            tolerance_scales=scales,
            output_times=options.output_times,
            on_output=on_output,
            on_progress=status.step,
        )
        return cells, int(result.steps), float("nan")

    recorder.capture(0.0, progress=0.0)
    steps, dt_max = _step_backward_euler(
        problem,
        options,
        lambda t: recorder.capture(t, progress=t / options.t_final),
        on_step=status.step,
    )
    return cells, steps, dt_max


# -- the moving (ALE) path ----------------------------------------------------------------------------

# A remesh when the moving mesh's worst cell-size ratio has grown this much since it was built.
_REMESH_QUALITY_LIMIT = 4.0


def _moving_subdomains(model: ModelInput) -> list[str]:
    """The subdomains with a prescribed, non-zero velocity (a literal zero does not move, ADR 013)."""

    from vcell_fenics.backend.geometry import prescribed_velocity

    return [s.name for s in model.math.subdomains if prescribed_velocity(s) is not None]


def _run_moving(
    model: ModelInput,
    moving: list[str],
    options: RunOptions,
    recorder: BundleRecorder,
    status: _PhasedProgress,
    scales: SpeciesScales,
) -> tuple[int, int, float, int, int]:
    """Backward Euler through the ALE driver on the moving domain: the mesh moves every step (the
    conservative ALE time term keeps each species' mass), remeshing when it has degraded and continuing
    on the new mesh (conservatively remapped). Returns (cells, steps, largest dt, remeshes, strides): under the
    method of lines `steps` are the integrator's and the strides are the mesh moves.

    The equations live on one subdomain, and one subdomain moves (ADR 013 decision 4). Either they are the
    same (a prescribed volume, whose substrate moves its mesh, or a membrane carrying its own species), or
    the moving one is a membrane and the equations are on the volume it encloses, whose material is at rest
    and whose mesh the membrane drives (a VCell front). `assemble` refuses any other arrangement."""

    from vcell_fenics.backend.ale import ALEState, StepTooLarge, step_with_remeshing, stride_with_remeshing
    from vcell_fenics.backend.diagnostics import NonlinearTermError
    from vcell_fenics.backend.discrete import MeshQualityError

    comm = MPI.COMM_WORLD
    domains = sorted({equation.subdomain for equation in model.math.equations})
    if len(moving) != 1 or len(domains) != 1:
        raise RunError(
            f"the moving-boundary path solves species on one subdomain with one moving subdomain; the model "
            f"moves {moving} and has equations on {domains}"
        )
    domain = domains[0]
    if options.fe_degree != 1:
        raise RunError(f"the moving-boundary path is P1 (its remesh transfer is); got fe_degree {options.fe_degree}")
    # Backward Euler steps the mesh and the species together; the method of lines moves the mesh by a stride
    # of the same length and integrates the species over it with adaptive BDF, which also takes kinetics
    # nonlinear in the species (backward Euler cannot assemble them). Strides end on every output time.
    mol = options.time_integration == "method_of_lines"
    log(
        f"moving mesh: method of lines in strides of {options.dt:g}"
        if mol
        else f"moving mesh: backward Euler with dt = {options.dt:g}"
    )
    status.phase(MESHING)
    log(f"realizing geometry {model.geometry.name!r} (dim {model.geometry.dim}) at h = {options.h:g}")
    with _logged_geometry_warnings():
        geometry: Geometry = realize(model.geometry, h=options.h, comm=comm)
    if moving[0] in geometry.subdomains and geometry.subdomains[moving[0]].kind == "surface":
        _check_moving_membrane_shape(model, geometry.mesh_of(moving[0]), moving[0])
    _check_thick_enough_to_remesh(model, geometry.mesh_of(domain), options.h)
    cells = mesh_cell_count(geometry.mesh_of(domain))
    status.phase(COMPILING)
    log(f"assembling a moving problem on {domain!r} (fe_degree {options.fe_degree}, {cells} cells)")
    problem = assemble(model.math, geometry, dt=options.dt, fe_degree=options.fe_degree)
    if not isinstance(problem, DiscreteProblem) or problem.motion_velocity is None:
        raise RunError(
            f"{moving[0]!r} moves, but the equations on {domain!r} did not assemble to a moving problem "
            f"({domain!r} is neither the moving subdomain nor a volume it bounds)"
        )
    state = ALEState(problem=problem, md=model.math)
    names = problem.variable_name.split(",")
    recorder.add_domain(domain, "volume", problem.V.mesh, _named(problem, names), moving=True)
    recorder.open()
    recorder.capture(0.0, progress=0.0)

    steps, t, dt_max = 0, 0.0, 0.0
    try:
        for t_out in options.output_times[1:]:
            n = max(1, round((t_out - t) / options.dt))
            dt = (t_out - t) / n
            state.problem.dt.value = dt
            state.t = t
            for _ in range(n):
                remeshes = state.remesh_count
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always", RemeshWarning)
                    if mol:
                        stride_with_remeshing(
                            state,
                            h=dt,
                            t_start=state.t,
                            quality_limit=_REMESH_QUALITY_LIMIT,
                            target_h=options.h,
                            rtol=options.rtol,
                            atol=options.atol,
                            tolerance_scaling=options.tolerance_scaling,
                            tolerance_scales=scales,
                        )
                    else:
                        step_with_remeshing(state, quality_limit=_REMESH_QUALITY_LIMIT, target_h=options.h)
                for warning in caught:
                    if issubclass(warning.category, RemeshWarning):
                        log(f"warning: {warning.message}")
                    else:
                        warnings.warn_explicit(warning.message, warning.category, warning.filename, warning.lineno)
                if state.remesh_count != remeshes:
                    new_cells = mesh_cell_count(state.problem.V.mesh)
                    log(f"remeshed at t = {state.t - dt:g} (mesh quality); continuing on {new_cells} cells")
                    if state.transfers:
                        worst = max(abs(float(getattr(r, "uncorrected", 0.0))) for r in state.transfers)
                        share = max(float(getattr(r, "layer_share", 0.0)) for r in state.transfers)
                        ways = sorted({str(getattr(r, "how", "none")) for r in state.transfers})
                        node = max(state.transfers, key=lambda r: float(getattr(r, "largest_change", 0.0)))
                        at = ", ".join(f"{c:.3g}" for c in getattr(node, "largest_at", ()))
                        log(
                            f"  transfer (libsupermesh, {len(state.transfers)} fields): the slivers held up to "
                            f"{worst:.2e} of the total, put back {', '.join(ways)} (largest node change "
                            f"{float(getattr(node, 'largest_change', 0.0)):.2e} of the field's maximum, at ({at}); "
                            f"largest increment "
                            f"{max(float(getattr(r, 'largest_increment', 0.0)) for r in state.transfers):.2e} of the "
                            f"field around it; boundary layer {share:.0%} of the nodes)"
                        )
                    recorder.start_segment(
                        {domain: (state.problem.V.mesh, _channels(state.problem.unknown, len(names)))}
                    )
                steps += 1
                status.step(state.t)
            t, dt_max = t_out, max(dt_max, dt)
            recorder.capture(t_out, progress=t_out / options.t_final)
    except (StepTooLarge, MeshQualityError) as error:
        advice = front_step.step_advice(options.dt)  # the step, where a large one explains the stop (ADR 030 d5)
        raise RunError(
            f"the moving mesh failed near t = {state.t:g}: {error}" + (f" {advice}" if advice else "")
        ) from error
    except NonlinearTermError as error:
        raise RunError(
            "the model's kinetics are nonlinear in the species, which backward Euler cannot assemble; run the "
            "moving mesh with the method of lines (--time-integration method_of_lines, or the task's "
            "FEniCSxSolverOptions TimeIntegration=MethodOfLines)"
        ) from error
    except NotImplementedError as error:  # a remesh cannot carry boundary conditions yet
        raise RunError(
            f"the moving mesh needed a remesh near t = {state.t:g}, which is not possible here: {error}"
        ) from error
    # under the method of lines, the adaptive integrator's own steps (the strides are the mesh moves)
    return cells, state.steps if mol else steps, dt_max, state.remesh_count, steps


def _refuse_a_normal_law_on_a_lone_moving_membrane(model: ModelInput, moving: list[str]) -> None:
    """A moving membrane that carries the model's only species and moves by `geom.normal` is refused by name, before
    anything is realized (ADR 029 review). That model goes to the single-domain moving path as a membrane alone (ADR
    013), where the membrane is a surface mesh with no enclosing volume mesh to take a normal from, so `geom.normal`
    is unbound there and would otherwise fail as a compile error about mechanics solves."""

    from vcell_fenics.backend.front_update import mentions_normal
    from vcell_fenics.backend.geometry import prescribed_velocity

    carried = {v.subdomain for v in model.math.variables}
    for sub in model.math.subdomains:
        velocity = prescribed_velocity(sub) if sub.name in moving else None
        if sub.kind == "surface" and velocity is not None and mentions_normal(velocity) and carried == {sub.name}:
            raise RunError(
                f"the moving membrane {sub.name!r} carries the model's only species and its velocity reads "
                "geom.normal, which a membrane moving alone cannot read: the single-domain moving path has no volume "
                "mesh next to the membrane to take its normal from. Give the model a species in a compartment beside "
                "the membrane (the moving partition then moves both and reads the normal; vcell-fenics ADR 029 in "
                "3D), or write the velocity as an expression of position (e.g. a radial field s * [geom.x[0], "
                "geom.x[1], geom.x[2]] / r)"
            )


def _check_thick_enough_to_remesh(model: ModelInput, mesh: Any, h: float) -> None:
    """Refuse, at t = 0, a 3D moving region thinner somewhere than its remesh can carry (ADR 025 decision 2 in 3D):
    `remesh_3d.remesh_region_3d` stops where the region is under twice its finest mesh size (h / 2), with a message
    about a closing neck that would misdescribe a segmentation's thin process. Under MPI the region's boundary is
    gathered to rank 0, which measures it and shares the verdict."""

    from vcell_fenics.backend.remesh_3d import gather_mesh

    if mesh.topology.dim != 3:
        return
    x, cells = gather_mesh(mesh)
    verdict: tuple[float, list[float]] | str | None = None
    if mesh.comm.rank == 0:
        try:
            verdict = _thinnest(x, cells, h)
        except Exception as exc:  # shared as a message: every rank raises below, none is left in the bcast
            verdict = f"{type(exc).__name__}: {exc}"
    shared = mesh.comm.bcast(verdict, root=0)
    if isinstance(shared, str):
        raise RunError(f"measuring the moving region's thickness failed on rank 0: {shared}")
    thinnest, position = shared
    if thinnest < h:  # twice the 3D remesh's floor, h / 2
        image = any(sv.type == "image" for sv in model.geometry.subvolumes)
        what = "the segmented region (an image's thin feature)" if image else "the region"
        raise RunError(
            f"{what} is {thinnest:.3g} thick near ({', '.join(f'{c:.3g}' for c in position)}), under the {h:g} the 3D "
            f"remesh needs at h = {h:g} (twice its finest mesh size): it could not be remeshed when the front moves. "
            f"A mesh size h ≤ {thinnest:.3g} would carry it (vcell-fenics ADR 025 decision 2)"
        )


def _thinnest(x: Any, cells: Any, h: float) -> tuple[float, list[float]]:
    """The thinnest place of the region ``(x, cells)`` (whole-mesh arrays) and where it is."""

    from vcell_fenics.core.region_remesh_netgen import local_thickness

    # each boundary face, oriented away from its tetrahedron's fourth vertex (outward), as `local_thickness` needs
    local = np.array([[1, 2, 3, 0], [0, 2, 3, 1], [0, 1, 3, 2], [0, 1, 2, 3]])
    faces = cells[:, local[:, :3]].reshape(-1, 3)
    opposite = cells[:, local[:, 3]].ravel()
    _, first, counts = np.unique(np.sort(faces, axis=1), axis=0, return_index=True, return_counts=True)
    boundary, apex = faces[first[counts == 1]], opposite[first[counts == 1]]
    a, b, c = (x[boundary[:, k]] for k in range(3))
    inward = np.einsum("ij,ij->i", np.cross(b - a, c - a), x[apex] - a) > 0.0
    boundary[inward] = boundary[inward][:, ::-1]
    used, local_index = np.unique(boundary, return_inverse=True)
    triangles = local_index.reshape(-1, 3).astype(np.int64)
    thickness = local_thickness(x[used], triangles, radius=3.0 * h)
    where = int(np.argmin(thickness))
    return float(thickness[where]), [float(c) for c in x[used][where]]


def _check_moving_membrane_shape(model: ModelInput, mesh: Any, membrane: str) -> None:
    """Refuse, by name, a moving membrane that is not one closed curve (2D) or surface (3D), on the realized mesh
    and for every geometry kind and loader (ADR 025 decision 2; `backend.membrane_shape`). The prescribed-front
    paths only: a cell force balance's moving cell (ADRs 023, 024) keeps `moving_cell_scope`'s refusals and is
    outside ADR 025."""

    from vcell_fenics.backend.membrane_shape import MembraneShapeError, check_moving_membrane

    surface = next((s for s in model.geometry.surfaces if s.name == membrane), None)
    inside, outside = (surface.inside, surface.outside) if surface is not None else ("the cell", "the outside")
    geometry = model.geometry
    lower = tuple(float(o) for o in geometry.origin)
    upper = tuple(float(o) + float(e) for o, e in zip(geometry.origin, geometry.extent, strict=False))
    try:
        check_moving_membrane(mesh, membrane, inside, outside, box=(lower, upper))
    except MembraneShapeError as error:
        raise RunError(str(error)) from error


def _named(problem: DiscreteProblem, names: list[str]) -> list[tuple[str, Any]]:
    return list(zip(names, _channels(problem.unknown, len(names)), strict=True))


def _channels(unknown: Any, n_species: int) -> list[Any]:
    """Several species on one mesh are components of one vector unknown; one is the unknown itself."""

    return [unknown] if n_species == 1 else [unknown.sub(k) for k in range(n_species)]


def _step_backward_euler(
    problem: DiscreteProblem,
    options: RunOptions,
    capture: Callable[[float], object],
    on_step: Callable[[float], object] | None = None,
) -> tuple[int, float]:
    """Step through each output interval with a dt snapped so the interval is a whole number of
    steps, capturing at its end. Returns (steps taken, largest dt used)."""

    step, t, dt_max = 0, 0.0, 0.0
    for t_out in options.output_times[1:]:
        n = max(1, round((t_out - t) / options.dt))
        dt = (t_out - t) / n
        if abs(dt - options.dt) > 1e-12 * max(1.0, options.dt):
            log(f"dt {options.dt:g} → {dt:g} over [{t:g}, {t_out:g}] so the output lands on a step")
        problem.dt.value = dt
        for k in range(1, n + 1):
            step += 1
            problem.set_time(t + k * dt)
            problem.step()
            if on_step is not None:
                on_step(t + k * dt)
        t, dt_max = t_out, max(dt_max, dt)
        capture(t_out)
    return step, dt_max


# -- the two-compartment path -------------------------------------------------------------------------


def _is_multi_compartment(model: ModelInput) -> bool:
    """Whether the model needs the multi-compartment solver: its equations (field species and region
    variables) span two or more subdomains of a geometry with two or more subvolumes — two compartments, a
    compartment and its membrane, a nucleus in a cytosol in extracellular space. One subdomain is the
    single-mesh path's."""

    homes = {eq.subdomain for eq in model.math.equations}
    return len(model.geometry.subvolumes) >= 2 and len(homes) >= 2


def _moving_partition_membrane(model: ModelInput, moving: list[str]) -> str | None:
    """The moving membrane, when one surface moves and the equations span more than one subdomain (ADR 014)."""

    kinds = {sd.name: sd.kind for sd in model.math.subdomains}
    domains = {eq.subdomain for eq in model.math.equations}
    if len(moving) == 1 and kinds.get(moving[0]) == "surface" and len(domains) > 1:
        return moving[0]
    return None


def _stride_ends(options: RunOptions) -> list[float]:
    """Strides of at most ``dt``, ending on every output time (as the moving path's steps do). Each output interval is
    split into the fewest equal strides no longer than ``dt``: the count is rounded UP (a ``round`` here once gave
    strides longer than ``dt``, e.g. ``dt`` 0.1 on a 0.25 interval ran two strides of 0.125; ADR 030), with a relative
    tolerance so that an interval that ``dt`` divides exactly up to round-off is not split once more."""

    ends: list[float] = []
    t = 0.0
    for t_out in options.output_times[1:]:
        n = max(1, math.ceil((t_out - t) / options.dt - 1e-9))
        ends += [t + (t_out - t) * k / n for k in range(1, n)] + [t_out]
        t = t_out
    return ends


def _run_multi_compartment(
    model: ModelInput,
    options: RunOptions,
    recorder: BundleRecorder,
    status: _PhasedProgress,
    scales: SpeciesScales,
    *,
    motion_membrane: str | None = None,
    force_balance: _ForceBalanceRun | None = None,
    step_guard: Any = None,
) -> tuple[int, int, int, dict[str, int]]:
    """Any number of compartments and membranes, any number of species and region variables on each,
    coupled by the membrane fluxes (``integrate_multi_compartment``); every output time recorded from the
    integrator's monitor. With a cell force balance (``force_balance``, realized and checked already) the run
    strides, and its velocity is written by component on the member. Returns (cells, steps, strides) and the
    force-balance solves and remeshes, by name."""

    from vcell_fenics.backend.multi_compartment import integrate_multi_compartment, realize_multi_compartment

    if options.fe_degree != 1:
        raise RunError("the multi-compartment solver is P1 only; drop --fe-degree for this model")
    if options.time_integration != "method_of_lines" and force_balance is None:
        log("note: the multi-compartment solver is method-of-lines; --time-integration is ignored")
    kinds = {sd.name: sd.kind for sd in model.math.subdomains}
    variables: dict[str, list[str]] = {}
    for eq in model.math.equations:
        if force_balance is None or eq.variable != force_balance.velocity:
            variables.setdefault(eq.subdomain, []).append(eq.variable)
    if force_balance is not None:  # the member holds the velocity, species or not (ADR 023 decision 7)
        variables.setdefault(force_balance.member, [])
    regions = {v.name for v in model.math.variables if v.space == REGION_SPACE}

    comm = MPI.COMM_WORLD
    if force_balance is not None:
        geometry, wanted = force_balance.geometry, force_balance.compartments
    else:
        status.phase(MESHING)
        log(
            f"realizing multi-compartment geometry {model.geometry.name!r} at h = {options.h:g}: "
            + ", ".join(f"{name} ({kinds.get(name, '?')})" for name in variables)
        )
        wanted = {name for name in variables if kinds.get(name) == "volume"}
        if motion_membrane is not None:
            # the moving membrane's normal is its inside compartment's outward one, so that compartment is realized
            inside = next((s.inside for s in model.geometry.surfaces if s.name == motion_membrane), None)
            if inside is not None:
                wanted.add(inside)
        with _logged_geometry_warnings():
            geometry = realize_multi_compartment(model.geometry, h=options.h, compartments=wanted, comm=comm)
        if motion_membrane is not None and motion_membrane in geometry.membranes:
            _check_moving_membrane_shape(model, geometry.membranes[motion_membrane].mesh, motion_membrane)
            geometry = _renew_an_image_membrane(model, options, geometry, wanted, motion_membrane, comm)
    missing = sorted(name for name in variables if name not in geometry.compartments and name not in geometry.membranes)
    if missing:
        raise RunError(
            f"subdomain(s) {missing} carry equations but geometry {model.geometry.name!r} realizes no "
            f"cells or membrane facets for them at h = {options.h:g}"
        )
    status.phase(COMPILING)  # the integrator compiles and assembles its forms before the first step
    # Compartments first: a reader takes the first domain as its default, and a membrane (above all one with no
    # species, below) should never be it.
    components = force_balance.components() if force_balance is not None else []
    for name, names in sorted(variables.items(), key=lambda item: item[0] not in geometry.compartments):
        kind: DomainKind = "volume" if name in geometry.compartments else "membrane"
        sides = _sides(geometry, name)
        carries = force_balance is not None and name == force_balance.member
        recorder.add_domain(
            name,
            kind,
            geometry.mesh_of(name),
            [(variable, None) for variable in names] + [(c, None) for c in (components if carries else [])],
            sides=sides,
            moving=motion_membrane is not None,
            **(
                {
                    "vectors": {
                        c: VectorComponent(name=force_balance.velocity, component=i) for i, c in enumerate(components)
                    }
                }
                if carries and force_balance is not None
                else {}
            ),
        )
    # A membrane without species beside a compartment with some: written for its mesh and its maps onto its
    # sides, so a membrane function of the adjacent volume values (a flux) can be drawn on it (ADR 010 §3).
    for name, membrane in geometry.membranes.items():
        if name not in variables and (membrane.inside in variables or membrane.outside in variables):
            recorder.add_domain(
                name, "membrane", membrane.mesh, [], sides=_sides(geometry, name), moving=motion_membrane is not None
            )
    recorder.open()

    cells = mesh_cell_count(geometry.parent_mesh)
    if force_balance is not None and force_balance.moving_membrane is not None:
        log(
            f"moving the cell {force_balance.member!r} to t = {options.t_final:g} ({cells} cells): "
            f"{force_balance.velocity!r} solved at each stride's start and midpoint, "
            f"{force_balance.moving_membrane!r} moved by the explicit midpoint rule (ADR 023)"
            + (
                f"; {', '.join(force_balance.species)} by a midpoint predictor-corrector (ADR 024)"
                if force_balance.species
                else ""
            )
        )
    else:
        log(
            f"integrating to t = {options.t_final:g} (multi-compartment method of lines, {cells} cells; "
            + "; ".join(f"{name}: {', '.join(names)}" for name, names in variables.items())
            + (
                f"; carried by {force_balance.velocity!r} on {force_balance.member!r}, solved before each stride"
                if force_balance is not None
                else ""
            )
            + ")"
        )

    def source(variable: str, field: Any) -> Any:
        """A field as is; a region variable (one Real value, held by its owning rank) as a constant."""
        if variable not in regions:
            return field
        n_owned = field.function_space.dofmap.index_map.size_local
        value = comm.allreduce(float(np.sum(field.x.array[:n_owned].real)), op=MPI.SUM)
        return lambda x: np.full(x.shape[1], value)

    def on_output(t: float, fields: dict[str, Any]) -> None:
        sources = {name: [source(v, fields[v]) for v in names] for name, names in variables.items()}
        if force_balance is not None:  # the velocity solved from these species, by component
            velocity = fields[force_balance.velocity]
            sources[force_balance.member] += [velocity.sub(i).collapse() for i in range(len(components))]
        recorder.capture(t, sources, progress=t / options.t_final)

    if motion_membrane is None:
        result = integrate_multi_compartment(
            model.math,
            geometry,
            t_final=options.t_final,
            rtol=options.rtol,
            atol=options.atol,
            output_times=options.output_times,
            on_output=on_output,
            on_progress=status.step,
            stride_ends=_stride_ends(options) if force_balance is not None else (),
            persistent_integrator=options.persistent_integrator and force_balance is not None,
            tolerance_scaling=options.tolerance_scaling,
            tolerance_scales=scales,
        )
        return cells, int(result.steps), int(result.strides), {"solves": int(result.solves), "remeshes": 0}
    extra = {force_balance.member: len(components)} if force_balance is not None else {}
    steps, strides, counts = _run_moving_partition(
        model,
        options,
        recorder,
        status,
        geometry,
        wanted,
        motion_membrane,
        variables,
        on_output,
        comm,
        scales,
        extra,
        step_guard=step_guard,
    )
    return cells, steps, strides, counts


def _renew_an_image_membrane(
    model: ModelInput,
    options: RunOptions,
    geometry: MultiCompartmentGeometry,
    compartments: Collection[str],
    membrane: str,
    comm: MPI.Comm,
) -> MultiCompartmentGeometry:
    """A 3D image partition's moving membrane renewed before the run (vcell-fenics ADR 028 increment 2b): the image
    realization's SurfaceNets triangles (quality about 0.25, edges from 0.2 h; A3) are replaced by the membrane
    remesher's (`core.surface_remesh`, the enclosed volume kept) and the partition refilled around them, before any
    species is set, so no transfer is made and the run starts, and is measured (A3's baseline), on the renewed
    membrane. Any other geometry as it is."""

    if model.geometry.dim != 3 or not any(sv.type == "image" for sv in model.geometry.subvolumes):
        return geometry
    from vcell_fenics.backend.partition_remesh import PartitionRemeshError
    from vcell_fenics.backend.partition_remesh_3d import remesh_partition_3d

    try:
        renewed, report = remesh_partition_3d(
            geometry,
            model.geometry,
            h=options.h,
            compartments=compartments,
            moving=[membrane],
            membrane_policy="always",
            membrane_stops=False,
            t=0.0,
            comm=comm,
        )
    except PartitionRemeshError as error:
        raise RunError(
            f"renewing the image membrane {membrane!r} before the run failed ({type(error).__name__}): {error}"
        ) from error
    if report.membrane is not None:
        log(f"before the run, {report.membrane.line()}")
    log(f"  the 3D refill: {report.line()}")
    _check_moving_membrane_shape(model, renewed.membranes[membrane].mesh, membrane)
    return renewed


def _run_moving_partition(
    model: ModelInput,
    options: RunOptions,
    recorder: BundleRecorder,
    status: _PhasedProgress,
    geometry: Any,
    compartments: Collection[str],
    motion_membrane: str,
    variables: Mapping[str, list[str]],
    on_output: Callable[[float, dict[str, Any]], None],
    comm: MPI.Comm,
    scales: SpeciesScales,
    extra: Mapping[str, int] | None = None,
    *,
    step_guard: Any = None,
) -> tuple[int, int, dict[str, int]]:
    """A moving partition in segments (vcell-fenics ADR 016 decision 4, ADR 028 increments 1 and 2b in 3D): integrate
    until the mesh needs a remesh (a cell shrunk below a quarter of its as-built volume, in 3D also the smallest
    dihedral angle below a quarter of the fresh mesh's or the moving membrane past its limits, or a move that would
    tangle it, undone), remesh the whole partition from its own skeleton (in 3D renewing the moving membrane when it
    has degraded, with the membrane remesh's stops by name, and two renewals with no whole stride between a stop,
    `MembraneRemeshLoop`), transfer every species with its total kept (each logged), start a new bundle segment and
    continue, carrying the step size and any half-move left undone (with the membrane's move as the stride prepared
    it, ADR 028 A1, at the renewed membrane's provenance). In 3D
    on any number of processes (the partition gathered to rank 0, ADR 028 decision 6); in 2D on one process (under MPI a
    2D tangle stops the run as before). ``extra`` counts each domain's channels beyond its species (a moving cell's
    velocity components), which every new segment carries too. ``step_guard``, a moving cell's (ADR 030), is carried
    across the segments, so its remembered stiffness bound survives each remesh. Returns the integrator's steps, the
    strides, and the force-balance solves and remeshes, by name."""

    from vcell_fenics.backend.discrete import MeshQualityError
    from vcell_fenics.backend.moving_partition import PendingMove
    from vcell_fenics.backend.multi_compartment import integrate_multi_compartment
    from vcell_fenics.backend.partition_remesh import PartitionRemeshError
    from vcell_fenics.backend.partition_remesh_3d import peak_memory_gb, remesh_moving_partition
    from vcell_fenics.core.supermesh_transfer_3d import TransferError

    can_remesh = model.geometry.dim == 3 or comm.size == 1
    domains = list(recorder.domain_names())
    stride_ends = _stride_ends(options)
    t, steps, strides, solves, remeshes, membrane_remeshes = 0.0, 0, 0, 0, 0, 0
    guard = RenewalGuard()
    initial: dict[str, Any] | None = None
    pending: PendingMove | tuple[float, float] | None = None
    dt: float | None = None
    while True:
        try:
            result = integrate_multi_compartment(
                model.math,
                geometry,
                t_final=options.t_final,
                dt_initial=dt,
                rtol=options.rtol,
                atol=options.atol,
                output_times=options.output_times,
                on_output=on_output,
                on_progress=status.step,
                motion_membrane=motion_membrane,
                # a stride stopped at t_final with its second half pending still has that half to make
                stride_ends=[e for e in stride_ends if e > t + 1.0e-12 * max(1.0, abs(t))] or [options.t_final],
                t_start=t,
                initial=initial,
                pending_move=pending,
                stop_for_remesh=can_remesh,
                # 3D: a degraded membrane asks for a remesh that renews it (ADR 028 increment 2b)
                renew_membrane=model.geometry.dim == 3,
                tolerance_scaling=options.tolerance_scaling,
                tolerance_scales=scales,
                step_guard=step_guard,
            )
        except MeshQualityError as error:
            from vcell_fenics.backend.moving_partition import FrontCannotAdvance
            from vcell_fenics.backend.step_guard import StepGuardExhausted

            # the step, where a large one explains the stop (ADR 030 decision 5); the guard's stop names its own, and
            # `FrontCannotAdvance` already names the move's ratio, so only the suggested Δt is added to it
            advice = (
                ""
                if isinstance(error, StepGuardExhausted)
                else front_step.step_advice(options.dt, restate=not isinstance(error, FrontCannotAdvance))
            )
            raise RunError(f"the moving partition failed: {error}" + (f" {advice}" if advice else "")) from error
        steps += int(result.steps)
        strides += int(result.strides)
        solves += int(result.solves)
        if not result.needs_remesh:
            counts = {"solves": solves, "remeshes": remeshes}
            if model.geometry.dim == 3:
                counts["membrane_remeshes"] = membrane_remeshes
            return steps, strides, counts
        t, pending, dt = result.final_time, result.pending_move, result.last_dt
        trigger, peak_before = _remesh_trigger(), peak_memory_gb()
        try:
            remeshed = remesh_moving_partition(
                geometry,
                model.geometry,
                {subdomain: {name: result.fields[name] for name in names} for subdomain, names in variables.items()},
                h=options.h,
                compartments=compartments,
                moving=[motion_membrane],  # a compartment no moving surface bounds is kept exactly (3D)
                # 3D: the moving membrane renewed when it has degraded (ADR 028 increment 2b)
                membrane_policy="degraded" if model.geometry.dim == 3 else "never",
                t=t,
                pending=pending,
                comm=comm,
            )
        except (PartitionRemeshError, TransferError, MeshQualityError) as error:
            raise RunError(
                f"remeshing the moving partition at t = {t:g} failed ({type(error).__name__}): {error}"
            ) from error
        front_step.forget_failed()  # recovered: a move undone for this remesh no longer explains a later stop
        new = remeshed.geometry
        initial = remeshed.fields
        pending = remeshed.pending
        remeshes += 1
        renewed = remeshed.report is not None and remeshed.report.membrane is not None
        guard.segment(int(result.strides))
        if renewed:
            membrane_remeshes += 1
            guard.renewed(t, motion_membrane)
        lumped = sorted(name for name, kind in remeshed.kinds.items() if kind == "lumped")
        shares = comm.gather(int(new.parent_mesh.topology.index_map(new.parent_mesh.topology.dim).size_local), root=0)
        log(
            f"remeshed the moving partition at t = {t:g} ({remeshes}"
            + (f", {trigger}" if trigger else "")
            + f"): {mesh_cell_count(new.parent_mesh)} cells"
            + (f" (on {comm.size} processes: {', '.join(str(n) for n in shares or [])})" if comm.size > 1 else "")
            + (f"; lumped transfer for {', '.join(lumped)}" if lumped else "")
            + ("; the stride's second half-move follows on the new mesh" if pending is not None else "")
        )
        if remeshed.report is not None:  # decision 8: the gathered size, the times and rank 0's peak memory
            if remeshed.report.membrane is not None:
                log(f"  {remeshed.report.membrane.line()}")
            log(
                f"  the 3D refill: {remeshed.report.line()}; transfer {remeshed.transfer_seconds:.2f} s; "
                f"rank 0's peak memory {peak_before:.2f} GB before the remesh, {remeshed.peak_after_refill:.2f} GB "
                f"after the refill, {peak_memory_gb():.2f} GB after the transfer"
            )
            # every total, before and after (decision 8: kept to round-off at every remesh); each transfer checks it
            log(
                "  totals: "
                + ", ".join(
                    f"{name} {before:.15g} → {after:.15g} ({remeshed.kinds.get(name, 'copied')})"
                    for name, (before, after) in remeshed.totals.items()
                )
            )
        recorder.start_segment(
            {
                name: (new.mesh_of(name), [None] * (len(variables.get(name, [])) + (extra or {}).get(name, 0)))
                for name in domains
            }
        )
        geometry = new


class RenewalGuard:
    """`MembraneRemeshLoop` (vcell-fenics ADR 028 increment 2b): a renewal of the moving membrane needed again before
    one stride's integration has completed on the renewed membrane is a stop. The integrations completed since the
    last renewal are counted across segments (a volume-only remesh in between neither resets nor hides them); a
    segment's count includes a stride whose second half-move was left pending, since its integration completed."""

    def __init__(self) -> None:
        self.last: float | None = None
        self.strides = 0

    def segment(self, strides: int) -> None:
        """A segment ended after ``strides`` integrations."""
        self.strides += strides

    def renewed(self, t: float, membrane: str) -> None:
        """The membrane was renewed at ``t``: a stop if none was integrated since the last renewal."""
        if self.last is not None and self.strides == 0:
            raise RunError(
                f"MembraneRemeshLoop at t = {t:g}: the moving membrane {membrane!r} needed renewing again before one "
                f"stride's integration had completed on it (last renewed at t = {self.last:g}); the front moves too "
                "far in one stride for this h (vcell-fenics ADR 028 increment 2b): try a smaller --dt or a finer h"
            )
        self.last, self.strides = t, 0


def _remesh_trigger() -> str:
    """What made the last segment stop for a remesh, if the moving partition recorded it (ADR 028 decision 5)."""

    from vcell_fenics.backend import moving_partition

    return moving_partition.take_trigger()


def _sides(geometry: MultiCompartmentGeometry, name: str) -> tuple[str, ...] | None:
    """A realized membrane's two adjacent compartments; ``None`` for a compartment."""

    membrane = geometry.membranes.get(name)
    return None if membrane is None else (membrane.inside, membrane.outside)


# -- small shared helpers ------------------------------------------------------------------------------


def mesh_cell_count(mesh: Any) -> int:
    index_map = mesh.topology.index_map(mesh.topology.dim)
    return int(mesh.comm.allreduce(index_map.size_local, op=MPI.SUM))


@contextmanager
def _logged_geometry_warnings() -> Iterator[None]:
    """Report an image geometry's realization warnings (topology changed at this mesh size, a touching
    pair without a membrane) on the run log, where a VCell user sees them; other warnings pass through."""

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ImageGeometryWarning)
        yield
    for warning in caught:
        if issubclass(warning.category, ImageGeometryWarning):
            log(f"warning: {warning.message}")
        else:
            warnings.warn_explicit(warning.message, warning.category, warning.filename, warning.lineno)


def log(message: str) -> None:
    """Progress to stderr from rank 0 only."""

    if MPI.COMM_WORLD.rank == 0:
        print(f"[vcell-fenics] {message}", file=sys.stderr, flush=True)


__all__ = [
    "ModelInput",
    "RunError",
    "RunOptions",
    "log",
    "mesh_cell_count",
    "run_model",
    "uniform_output_times",
]
