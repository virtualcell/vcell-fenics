"""One cell moving in 2D: a cell force balance whose membrane moves, with or without species on the cell (ADR 023,
stage 4a; ADR 024, stage 5b).

The multi-compartment solver hands a T9 model whose one member is bounded by one moving membrane
(`integrate_multi_compartment` with ``motion_membrane``) to this module's stride loop, `stride_moving_cell`. The
membrane is either

- **material:** it moves with the member's material, `motion: {kind: unknown, variable: v}` (ADR 018 decision 2), so
  its velocity is `trace(v)`; it may carry a tension (semi-implicit, ADR 018 decision 5) or an applied traction;
- **a growing front:** a prescribed velocity that reads `trace(v)`, the species' traces, the area and the normal
  (ADR 019 decision 5), with zero traction or held at `v = 0`, and no tension.

**The stride** (ADR 023 decision 3; ADR 024 decision 2) is the explicit midpoint rule on the moving partition
(`MovingPartition`, ADRs 014–016), for the motion and the member's species together. With `F(x, m, t)` the front's
velocity (solve `v` on `x` from `m`, then the front law), a stride from `tⁿ` to `tⁿ⁺¹ = tⁿ + Δt`:

1. solve `vⁿ` on `xⁿ` from `mⁿ`;
2. move half a stride by `D₁ = (Δt/2)·F(xⁿ, mⁿ, tⁿ)` to `x^{n+½}`, carrying `mⁿ`'s moments;
3. **predictor:** integrate the species over `[tⁿ, t^{n+½}]` on `x^{n+½}`, `vⁿ` held, mesh velocity `D₁/(Δt/2)`,
   giving `m*`;
4. solve `v^{n+½}` from `m*` and evaluate `D₂ = (Δt/2)(2F(x^{n+½}, m*, t^{n+½}) − F(xⁿ, mⁿ, tⁿ))`, unmade;
5. **corrector:** restore `mⁿ` and integrate over `[tⁿ, tⁿ⁺¹]` on `x^{n+½}`, `v^{n+½}` held, mesh velocity
   `(D₁ + D₂)/Δt` (decision 3: the stride's own displacement), giving `mⁿ⁺¹`;
6. move by `D₂`, carrying `mⁿ⁺¹`'s moments.

With no species, steps 3 and 5 drop out and the stride is ADR 023's: two solves, two half-moves,
`x^{n+1} = xⁿ + Δt·F(x^{n+½})`, second order in `Δt`. Each solve's semi-implicit tension uses the length of the
half-move it drives (ADR 023 decision 4); the sizes the front and the force balance read are re-measured after every
move (ADR 023 decision 5). Nothing is rebuilt after a move; after a remesh the caller assembles all of it afresh on
the new partition and continues from ``t_start``. A remesh needed before step 6 leaves the second half pending; on
the new mesh it is made by forward Euler, `(Δt/2)·F(x, mⁿ⁺¹, t^{n+½})` from a fresh solve (ADR 024 decision 5).

**The scope** (ADR 023 decision 7; ADR 024 decision 6) is checked by `moving_cell_scope`, which refuses by name what
is outside it.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import Literal

import numpy as np
from dolfinx import fem

from vcell_fenics.backend.cell_force_balance import (
    CellForceBalance,
    ForceBalanceError,
    _is_zero,
    t9_equation,
)
from vcell_fenics.formalism.parser import parse
from vcell_fenics.formalism.schema import (
    REGION_SPACE,
    BCDirichlet,
    MathDescription,
    MotionPrescribedVelocity,
    MotionUnknown,
    TemplateEquation,
)

MembraneKind = Literal["material", "front"]

# how the summary names the stride (ADR 024 decision 5, an approximation beside Δt, h, rtol and atol)
SCHEME = "explicit midpoint, two solves per stride; species by a midpoint predictor-corrector"
SCHEME_NO_SPECIES = "explicit midpoint, two solves per stride"


@dataclass(frozen=True)
class MovingCellScope:
    """A model in the moving cell's scope: its member, the membrane bounding it, how that membrane moves, and the
    member's species."""

    member: str
    membrane: str
    kind: MembraneKind
    tension: bool  # a material membrane with a tension: the force balance carries the semi-implicit term
    species: tuple[str, ...] = ()  # the member's `bulk_radv_diff` species, in declaration order (ADR 024 d6)


def moving_membrane_of(md: MathDescription) -> str | None:
    """The membrane a T9 model moves, if any: one moving with the force balance's material (`motion: unknown`
    naming its velocity) or a growing front (a prescribed, non-zero velocity). None on a fixed skeleton."""

    from vcell_fenics.backend.geometry import prescribed_velocity

    eq = t9_equation(md)
    moving = [
        s.name
        for s in md.subdomains
        if s.kind == "surface"
        and (
            (isinstance(s.motion, MotionUnknown) and s.motion.variable == eq.variable and not _held(md, eq, s.name))
            or (isinstance(s.motion, MotionPrescribedVelocity) and prescribed_velocity(s) is not None)
        )
    ]
    return moving[0] if moving else None


def _held(md: MathDescription, eq: TemplateEquation, boundary: str) -> bool:
    return any(
        bc.variable == eq.variable
        and bc.boundary == boundary
        and isinstance(bc, BCDirichlet)
        and _is_zero(parse(bc.expression))
        for bc in md.boundary_conditions
    )


def moving_cell_scope(md: MathDescription, geometry: object, membrane: str) -> MovingCellScope:
    """Check that `md` on `geometry`, moving `membrane`, is in the moving cell's scope (ADR 023 decision 7, ADR 024
    decision 6), and return it. Refused by name: species in the medium, membrane species, region variables, a
    member species that is not a diffusing `bulk_radv_diff`, 3D, more than one process, several members, a member
    touching the box, any other membrane, and the membrane conditions with no use case yet."""

    from vcell_fenics.backend.multi_compartment import MultiCompartmentGeometry

    assert isinstance(geometry, MultiCompartmentGeometry)
    eq = t9_equation(md)

    def refuse(reason: str) -> ForceBalanceError:
        return ForceBalanceError(f"MovingCellScope: {reason} (ADR 023 decision 7, ADR 024 decision 6)")

    if geometry.parent_mesh.geometry.dim != 2:
        raise refuse("a moving cell runs in 2D only; 3D is a later stage")
    if geometry.parent_mesh.comm.size > 1:
        raise refuse(
            f"a moving cell runs on one process: the slide, the contact check and the remesh are serial, and on "
            f"{geometry.parent_mesh.comm.size} processes the partition would skip the first two"
        )
    members = eq.members or (eq.subdomain,)
    if len(members) != 1:
        raise refuse(f"one member moves at a time; {list(members)} is stage 4b")
    (member,) = members
    if member not in geometry.compartments:
        raise refuse(f"the member {member!r} has no cells in the realized geometry {geometry.name!r}")
    region = {v.name for v in md.variables if v.space == REGION_SPACE}
    kinds = {s.name: s.kind for s in md.subdomains}
    species: list[str] = []
    for other in md.equations:
        if other is eq:
            continue
        name = other.variable
        if name in region or (isinstance(other, TemplateEquation) and other.template == "region_ode"):
            raise refuse(f"the region variable {name!r} on a moving cell: its region's size changes in time")
        if kinds.get(other.subdomain) == "surface":
            raise refuse(
                f"the membrane species {name!r} on {other.subdomain!r}: a species on a solved membrane (its "
                f"`ρ∇_Γ·v_Γ`) is a later stage"
            )
        if other.subdomain != member:
            raise refuse(
                f"the species {name!r} in {other.subdomain!r}, beside the moving cell: only the member {member!r} "
                f"carries species on a moving cell"
            )
        if not isinstance(other, TemplateEquation) or other.template != "bulk_radv_diff":
            template = other.template if isinstance(other, TemplateEquation) else type(other).__name__
            raise refuse(
                f"{name!r} on the member {member!r} is governed by {template!r}; the member's species ride "
                f"{eq.variable!r} as 'bulk_radv_diff' (ADR 020 decision 4)"
            )
        if "diffusion" not in other.terms or _is_zero(parse(other.terms["diffusion"])):
            raise refuse(
                f"the non-diffusing species {name!r} on the member {member!r}: pure transport on a moving mesh needs "
                f"stabilization (#186)"
            )
        species.append(name)
    if geometry.compartments[member].faces:
        raise refuse(f"the member {member!r} touches the box ({sorted(geometry.compartments[member].faces)}): stage 4c")
    if set(geometry.membranes) != {membrane}:
        raise refuse(
            f"the moving cell's membrane {membrane!r} must be the only one; {sorted(geometry.membranes)} is stage 4b"
        )
    part = geometry.membranes[membrane]
    if member not in (part.inside, part.outside):
        raise refuse(f"the moving membrane {membrane!r} does not bound the member {member!r}")
    for bc in md.boundary_conditions:
        if bc.variable in species and bc.boundary == membrane:
            # the same rule as `member_species` at a stationary front (ADR 021 decision 3), not a new decision
            raise refuse(
                f"a {bc.kind} BC on {bc.variable!r} at the moving membrane {membrane!r}: the medium carries no "
                f"species, so a flux there is an unbalanced source; a member species takes the natural zero total "
                f"flux relative to its edge, as at a stationary front (ADR 021 decision 3)"
            )
    sub = next(s for s in md.subdomains if s.name == membrane)
    on_membrane = [bc for bc in md.boundary_conditions if bc.variable == eq.variable and bc.boundary == membrane]
    surface = eq.surfaces.get(membrane, {})
    if isinstance(sub.motion, MotionUnknown):
        kind: MembraneKind = "material"
        if on_membrane:
            raise refuse(f"a velocity condition on the material membrane {membrane!r} has no use case yet")
    else:
        kind = "front"
        if "tension" in surface:
            raise refuse(f"the growing front {membrane!r} carries a tension; a front carries none (ADR 019 decision 5)")
        if "traction" in surface:
            raise refuse(f"an applied traction on the growing front {membrane!r} has no use case yet")
        if any(not (isinstance(bc, BCDirichlet) and _is_zero(parse(bc.expression))) for bc in on_membrane):
            raise refuse(f"a growing front {membrane!r} is free or held at {eq.variable} = 0, not given a velocity")
    return MovingCellScope(member, membrane, kind, kind == "material" and "tension" in surface, tuple(species))


@dataclass
class MovingCellResult:
    """Where a moving cell's run ended: the velocity solved there, the strides, the solves and, if it stopped for a
    remesh, the half-move still to do."""

    velocity: fem.Function
    final_time: float
    strides: int
    solves: int
    needs_remesh: bool = False
    pending_move: tuple[float, float] | None = None


@dataclass
class CellSpecies:
    """The member's species, as the stride needs them (ADR 024 decisions 2 and 3); the multi-compartment solver
    builds it. Absent for a cell with no species."""

    # the states (which the force balance reads) and the views (the front's traces), from the integrator's vector
    sync: Callable[[], None]
    carry: Callable[[Callable[[], None]], None]  # make a mesh move, carrying every species' nodal moments through it
    integrate: Callable[[float, float, np.ndarray], None]  # over [t0, t1] on the mesh as it is, the mesh velocity held
    save: Callable[[], Callable[[], None]]  # the species as they are; calling the result restores them
    fields: Callable[[], dict[str, fem.Function]]  # every species by name, for an output


def stride_moving_cell(
    *,
    scope: MovingCellScope,
    velocity_name: str,
    balance: CellForceBalance,
    motion: object,
    remeasure: Callable[[], None],
    species: CellSpecies | None,
    t_start: float,
    stride_ends: Sequence[float],
    output_times: Sequence[float],
    on_output: Callable[[float, dict[str, fem.Function]], None] | None,
    on_progress: Callable[[float], None] | None,
    pending_move: tuple[float, float] | None,
    stop_for_remesh: bool,
    fresh: bool,
    velocity_override: Callable[[float, fem.Function], None] | None,
) -> MovingCellResult:
    """The moving cell's strides from ``t_start`` over ``stride_ends`` (the module docstring), on a partition the
    caller has assembled: its force balance, its `MovingPartition` (``motion``) and, with species, their
    operations. ``remeasure`` re-measures the sizes after every move. ``on_output(t, fields)`` at each of
    ``output_times``, which must be stride ends, with the velocity solved there (the next stride's first solve).
    With ``stop_for_remesh`` it returns early, ``needs_remesh`` set, when a cell has degraded or a move would tangle
    the mesh (undone); ``fresh``, a geometry just remeshed, must take its first move or the front cannot advance.
    A ``pending_move`` (the second half of a stride left undone) is made first, by forward Euler from a fresh
    solve. With species, a stride stopped before its second half has integrated them to its end: the result's
    ``final_time`` is the stride's end; with none, it is the stride's midpoint."""

    from vcell_fenics.backend.discrete import MeshTangled
    from vcell_fenics.backend.moving_partition import FrontCannotAdvance, MovingPartition

    assert isinstance(motion, MovingPartition)
    membrane = scope.membrane
    ends = [float(e) for e in stride_ends]
    velocity = balance.velocity
    solves = 0
    solved = False

    def solve(t_now: float, length: float) -> None:
        """`v` on the geometry as it is now, from the species as they are, its tension linearized over the
        half-move it drives (ADR 023 decision 4)."""
        nonlocal solves, solved
        if species is not None:
            species.sync()
        if velocity_override is not None:
            velocity_override(t_now, velocity)
        else:
            balance.solve(t_now, semi_implicit_dt=length if scope.tension else None)
        solves += 1
        solved = True

    def half_move(t_front: float, t_end: float, length: float, *, midpoint_of: np.ndarray | None = None) -> bool:
        """Prepare and make one half-move, its front reading `sim.t` at ``t_front``; False if the mesh needs a remesh
        first (the move undone)."""
        if stop_for_remesh and not fresh_mesh[0] and motion.degraded():
            return False
        if species is not None:
            species.sync()  # the front's traces read the species as they are
        motion.prepare(t_end, length, midpoint_of=midpoint_of, t_front=t_front)
        return make_move(t_end)

    def make_move(t_end: float) -> bool:
        """Make the prepared move, carrying the species; False if it would tangle the mesh (undone)."""
        try:
            if species is not None:
                species.carry(motion.apply)
            else:
                motion.apply()
        except MeshTangled as error:
            if fresh_mesh[0]:
                raise FrontCannotAdvance(
                    f"the moving membrane {membrane!r} cannot advance at t = {t_end:g}: a freshly remeshed mesh "
                    f"tangled on its first move, so the front folds or closes on itself there (vcell-fenics ADR 016 "
                    f"decision 6). {error}"
                ) from error
            if not stop_for_remesh:
                raise
            return False
        fresh_mesh[0] = False
        remeasure()
        return True

    fresh_mesh = [fresh]
    recorded = sorted(output_times) if on_output is not None else []

    def at_output(t_now: float) -> bool:
        return any(abs(t_now - r) <= 1.0e-12 * max(1.0, abs(r)) for r in recorded)

    def next_half(t_now: float) -> float:
        later = [e for e in ends if e > t_now + 1.0e-12 * max(1.0, abs(t_now))]
        return 0.5 * (later[0] - t_now) if later else 0.0

    def output(t_now: float) -> None:
        assert on_output is not None
        solve(t_now, next_half(t_now))  # this output's velocity is the next stride's first solve
        fields = species.fields() if species is not None else {}
        on_output(t_now, {**fields, velocity_name: velocity})

    def stopped(t_now: float, pending: tuple[float, float] | None = None) -> MovingCellResult:
        return MovingCellResult(velocity, t_now, strides, solves, needs_remesh=True, pending_move=pending)

    t, strides = t_start, 0
    if pending_move is not None:  # the second half of a stride, made on the new mesh by forward Euler
        t_move, length = pending_move
        solve(t_move - length, length)
        if not half_move(t_move - length, t_move, length):
            return stopped(t, pending_move)
        solved = False
        t = t_move
        if on_progress is not None:  # the stride is complete only now, on either route
            on_progress(t)
        if on_output is not None and at_output(t):  # recorded once, on the new mesh, after the redone move
            output(t)
    elif on_output is not None and t <= 0.0 and at_output(t):
        output(t)
    for t_end in ends:
        if t_end <= t + 1.0e-12 * max(1.0, abs(t)):
            continue
        half = 0.5 * (t_end - t)
        if not solved:
            solve(t, half)  # step 1: vⁿ from mⁿ
        solved = False
        if not half_move(t, t + half, half):  # step 2: D₁ = (Δt/2)·F(xⁿ, mⁿ, tⁿ)
            return stopped(t)
        first = motion.membrane_velocity.x.array.copy()
        if species is None:
            solve(t + half, half)
            solved = False
            if not half_move(t + half, t_end, half, midpoint_of=first):
                strides += 1  # the first half done; the second waits for the new mesh
                return stopped(t + half, (t_end, half))
        else:
            d1 = motion.parent_velocity.x.array * half  # the displacement just made
            restore = species.save()  # mⁿ, carried to x^{n+½}
            species.integrate(t, t + half, d1 / half)  # step 3: the predictor, vⁿ held, giving m*
            solve(t + half, half)  # step 4: v^{n+½} from m*
            solved = False
            species.sync()
            d2 = motion.prepare(t_end, half, midpoint_of=first, t_front=t + half)  # D₂, unmade
            restore()
            species.integrate(t, t_end, (d1 + d2) / (2.0 * half))  # step 5: the corrector, v^{n+½} held
            # step 6: the second half-move by D₂, carrying mⁿ⁺¹ (or left pending for the new mesh)
            if stop_for_remesh and not fresh_mesh[0] and motion.degraded():
                strides += 1
                return stopped(t_end, (t_end, half))
            if not make_move(t_end):
                strides += 1
                return stopped(t_end, (t_end, half))
        t = t_end
        strides += 1
        if on_progress is not None:
            on_progress(t)
        if on_output is not None and at_output(t):
            output(t)
    if not solved:
        solve(t, 0.0)
    return MovingCellResult(velocity, t, strides, solves)


def integrate_moving_cell(
    md: MathDescription,
    geometry: object,
    membrane: str,
    *,
    t_final: float,
    stride_ends: Sequence[float],
    output_times: Sequence[float] = (),
    on_output: Callable[[float, dict[str, fem.Function]], None] | None = None,
    on_progress: Callable[[float], None] | None = None,
    t_start: float = 0.0,
    pending_move: tuple[float, float] | None = None,
    stop_for_remesh: bool = False,
    velocity_override: Callable[[float, fem.Function], None] | None = None,
) -> MovingCellResult:
    """Move one cell with no species by its force balance from ``t_start`` to ``t_final`` over ``stride_ends`` (the
    module docstring): a thin wrapper over `integrate_multi_compartment`, which runs a moving cell with or without
    species (ADR 024 decision 1). ``on_output(t, {v: velocity})`` at each of ``output_times``, which must be stride
    ends. With ``stop_for_remesh`` it returns early, ``needs_remesh`` set; a ``pending_move`` is then made first on
    the next geometry, by forward Euler from a fresh solve."""

    from vcell_fenics.backend.multi_compartment import (
        MultiCompartmentGeometry,
        _half_move,
        integrate_multi_compartment,
    )

    assert isinstance(geometry, MultiCompartmentGeometry)
    ends = [float(e) for e in stride_ends]
    if not ends or abs(ends[-1] - t_final) > 1.0e-12 * max(1.0, abs(t_final)) or any(b <= a for a, b in pairwise(ends)):
        raise ValueError(f"stride_ends must rise strictly to t_final = {t_final}: {ends}")
    result = integrate_multi_compartment(
        md,
        geometry,
        t_final=t_final,
        output_times=output_times,
        on_output=on_output,
        on_progress=on_progress,
        motion_membrane=membrane,
        stride_ends=ends,
        t_start=t_start,
        pending_move=pending_move,
        stop_for_remesh=stop_for_remesh,
        velocity_override=velocity_override,
    )
    assert result.velocity is not None
    return MovingCellResult(
        result.velocity,
        result.final_time,
        result.strides,
        result.solves,
        needs_remesh=result.needs_remesh,
        pending_move=_half_move(result.pending_move),
    )


__all__ = [
    "SCHEME",
    "SCHEME_NO_SPECIES",
    "CellSpecies",
    "MovingCellResult",
    "MovingCellScope",
    "integrate_moving_cell",
    "moving_cell_scope",
    "moving_membrane_of",
    "stride_moving_cell",
]
