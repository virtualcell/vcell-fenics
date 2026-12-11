# ADR 027 — A prescribed moving front, second order in time

**Date:** 2026-12-10, revised 2026-12-11 after an independent review (11 findings, addressed below)
**Status:** Accepted (Jim, 2026-12-11): decisions 1–6 as recommended — 1 (a), the explicit midpoint rule on every route; 2, the species' mesh velocity the stride's own displacement (membrane species included); 3 (a), backward Euler's forms at t^{n+½} with Dirichlet values at tⁿ⁺¹; 4; 5; 6. Reviewed once. Asked for on 2026-12-10, after the FRAP moving-boundary comparison (Context)
showed the cell's path to be first order in `Δt`.

**Builds on:**
- ADR 023 decision 3 (*checked*, `023-*.md` 125–153): the explicit midpoint rule for a moving cell, `x^{n+1} = xⁿ +
  Δt·F(x^{n+½})`, as two half-moves, the second `(Δt/2)(2F(x^{n+½}) − F(xⁿ))`; second order (*inferred* there).
- ADR 024 decisions 2, 3 and 5 (*checked*): the T9 route's stride with a predicted midpoint, `sim.t` read at `tⁿ` and
  `t^{n+½}`; the species' mesh velocity `w` is the stride's own displacement over the integration interval; a pending
  half-move after a remesh is made by forward Euler. Its decision 3 and "Not decided here" leave **"the
  prescribed-front route's `w` for a front that reads `sim.t`"**, which this note takes up.
- ADR 015 decision 2 (*checked*, `015-*.md` 54–62): the moving partition's symmetric split, "the membrane's velocity
  is read at the end time of each half (the stride's midpoint, then its end)". Its "Not decided here" leaves "the
  single-mesh path's scheme" (decision 5 there).
- ADR 013 (*checked* through `assemble.py` 228–231): a volume driven by its moving membrane keeps its material at
  rest; its species are transported relative to the mesh, `−u (c − w)·∇q`.
- ADR 026 decisions 2, 3 and 6 (*checked*, accepted 2026-12-10, implementation on branch `feat/026-front-update`,
  not merged): the entropy corner rule on 2D normal-law fronts of the moving partition, applied "on each
  evaluation of the front's velocity `F(x)`, before the midpoint combination"; the gather on rank 0 under MPI, per
  evaluation.

## Context

### The measurement (2026-12-10, branch `xval/frap-moving`, `d96b352`; numbers as reported, not re-run here)

Jim's FRAP application of `movingboundary_cleavage_furrow.vcml`: a disk `x² + y² < 30` translating rigidly with front
velocity `(4, 5·sin 10t)`; Dex (`D = 10`) carries the same advection velocity, so in the cell's frame it is pure
diffusion and stays symmetric about the cell's centroid (`cross_validation/frap_moving_mb.py`, docstring). The
exact path of the centroid is `(4t, 0.5 − 0.5·cos 10t)` (`frap_moving_compare.py`, `exact_centroid`).
`frap_moving_compare.py` reports at t = 0, 0.1, 0.2, 0.3, 0.5, 0.7 and 1.0 the centroid's error, Dex's total, the
cell-frame mirror symmetry and the bleached spot's offset from the centroid.

- **vcell-fenics' y-centroid error** (the largest at those times): **0.27 at Δt = 0.1** (VCell's default time step),
  0.024 at Δt = 0.01, 0.012 at Δt = 0.005: **first order**.
- **Symmetry and Dex's total are unaffected**: Dex rides the mesh.

### Why: the front's time is read at the stride's end (*computed here*)

A rigid translation does not depend on the geometry, so a scheme's centroid is a quadrature of `F(t)` alone. The
single-domain route moves by `Δt·F(t^{n+1})` per step (next section). That sum, against `0.5 − 0.5 cos 10t` at the
seven output times, gives a largest error of **0.2701, 0.0243 and 0.0121** at Δt = 0.1, 0.01, 0.005: the measured
0.27, 0.024, 0.012 to every digit reported. The error is the right-endpoint rule's, `(Δt/2)(F(t) − F(0)) + O(Δt²)`.
So the measured error is the motion's time quadrature alone (*inferred* from the agreement; the run's route is
*inferred* below).

The same computation for the other rules, largest error at the output times:

| Δt | right endpoint (single domain today) | ADR 015's halves at `t^{n+½}`, `tⁿ⁺¹` (partition today) | explicit midpoint |
|---|---|---|---|
| 0.1 | 0.270 | 0.127 | 0.043 |
| 0.05 | 0.127 | 0.062 | 0.0104 |
| 0.025 | 0.062 | 0.030 | 0.0026 |
| 0.0125 | 0.030 | 0.015 | 0.00065 |
| 0.01 | 0.024 | 0.012 | 0.00042 |
| 0.005 | 0.012 | 0.0060 | 0.00010 |

(The partition column is what that scheme would give; the FRAP model does not run on the partition.) The explicit midpoint rule's successive orders are 2.03, 2.01 and 2.00 from Δt = 0.1 to 0.0125. At Δt = 0.1 its error is still 0.043, 9 % of the oscillation's amplitude: the
step is `ωΔt = 1`, six steps per period.

**The route the FRAP run took** (*inferred*): its equations live on one subdomain (`Cyt`), and the runner gives a
moving membrane to the partition only when the equations span more than one (`runner._moving_partition_membrane`,
959–966, `len(domains) > 1`), so it takes the single-domain moving path (`runner.py` 180–186, 272–273). (Lab-frame
`advection` is refused on the partition too, by its docstring's statement, `multi_compartment.py` 60, but that is not
what routes it.) The default scheme is backward Euler, both for a SimulationTask with a front (`cli.py` 336–337) and
otherwise (`cli.py` 440–442). Dex riding
the mesh exactly is what backward Euler gives here and the method of lines would not (next section).

### What exists (*checked* in the source at `7079649` unless marked)

Write `F(x, m, t)` for the front's velocity on geometry `x`, reading the species `m` (by `trace(…)` or, on the single
domain, the solution itself) and `sim.t`; `D₁`, `D₂` for the two half-moves where there are two.

- **The single-domain ALE route** (`runner._run_moving`, 690 ff.).
  - **Backward Euler:** `ale.step_with_remeshing` sets `sim.t` to the step's end (156, again after a remesh, 164)
    and calls `DiscreteProblem.step` (`discrete.py` 771–779), which moves the mesh (`_MeshMotion.advance`, 512 ff.:
    the velocity interpolated at that time, 516; the slide, 517–521; the harmonic extension, 522–523) and then solves
    once on the moved mesh. Every form, the advection's carrier `c` included, reads that same `sim.t`.
  - **The method of lines:** `ale.stride_with_remeshing` sets `sim.t` to the stride's end (219, 227) and moves the
    mesh (`advance_mesh`, `discrete.py` 781–790); the stride is then integrated on the moved mesh with `sim.t` at the
    integrator's stage times (`reaction_diffusion.py` 547–588, `on_time=problem.set_time`).
    `integrate_discrete_problem_moving` does the same (526–529); its docstring says "first-order in the mesh motion
    (the mesh is frozen within a stride)" (501).
  - **So:** `x^{n+1} = xⁿ + Δt·F(xⁿ, mⁿ, t^{n+1})`, one evaluation per stride, forward Euler in `x` and `m`, the right
    endpoint in `t`. The species are integrated on `x^{n+1}`.
  - **The mesh velocity** is the step's displacement over `Δt` (`_MeshMotion.velocity`, 559–564), the harmonic
    extension's inside. A lab-frame carrier is transported relative to it, `−u (c − w)·∇q` (`assemble.py` 271–280);
    conservation is the conservative time term on backward Euler (`volume_ratio`, `discrete.py` 545–547) and the
    effective dilution rate on the method of lines (548–550), both over the whole move.
  - **Why Dex rides the mesh under backward Euler** (*inferred*): for a rigid translation the harmonic extension of
    a uniform displacement is uniform, so `w = F(t^{n+1})`, and the step's carrier is `c(t^{n+1}) = F(t^{n+1})`: the
    relative transport is zero. Under the method of lines `c(t)` varies within the stride while `w` does not, so
    `∫(c − w) dt = O(Δt²)` per stride and Dex would drift from the cell at first order (*inferred*, not run).
- **The moving partition with species** (`integrate_multi_compartment`, ADRs 014–016).
  - A stride (1170–1199): the first half-move by `(Δt/2)·F` read at `t^{n+½}` (1173, through `move`, 1043–1045, and
    `MovingPartition.advance`, whose `sim.t` is `t_end` unless `t_front` is given, `moving_partition.py` 443); the
    integration over `[tⁿ, tⁿ⁺¹]` on `x^{n+½}` (1180); the second half-move read at `tⁿ⁺¹` (1195), from the species as
    they are after the integration (`carry` refreshes the traces first, 999–1003).
  - **So:** `D₁ = (Δt/2)·F(xⁿ, mⁿ, t^{n+½})`, `D₂ = (Δt/2)·F(x^{n+½}, mⁿ⁺¹, tⁿ⁺¹)`.
  - **The mesh velocity** in the integration is `motion.parent_velocity` (690) and, for a membrane species, the slid
    nodes' `membrane_mesh_velocity` (694), both set by the first half's `prepare` (458, 466): `D₁/(Δt/2)` for the
    whole stride, while the moves total `D₁ + D₂`. The membrane species' material velocity is `membrane_velocity`
    (692), also the first half's. A `prepare` with `midpoint_of` overwrites `membrane_velocity` with the combination
    `2F − midpoint_of` (`moving_partition.py` 449–450; on `feat/026-front-update`, in `_front_move`) and
    `membrane_mesh_velocity` with its own half's slid displacement (458).
  - A pending second half after a remesh is redone on the new mesh by `advance(t_end, …)` (1164–1166), read at
    `tⁿ⁺¹`.
- **The T9 route** (`moving_cell.stride_moving_cell`, ADR 024): `sim.t` at `tⁿ` for the first half-move and `t^{n+½}`
  for the second (`half_move(t, …)`, 355–358; `prepare(…, t_front=t + half)`, 368); the midpoint combination
  (`midpoint_of=first`, 358, 368); the predictor with `w = D₁/(Δt/2)` (364) and the corrector with `w = (D₁ + D₂)/Δt`
  (370) through a dedicated `w_cell` (`multi_compartment.py` 604, 686–689); a pending half by forward Euler read at
  `t^{n+½}` (332–336).

### The order of the front's position today

From the schemes above, by a Taylor expansion (*inferred*; only the sim.t case on the single domain is measured):

| The front reads | single domain (BE and MOL) | moving partition | T9 route |
|---|---|---|---|
| (i) `sim.t` | first: `Δt²/2 ∂ₜF` per step (the FRAP) | first: `Δt²/4 ∂ₜF` per stride | second |
| (ii) a species | first (forward Euler in `m`) | first in general: the halves read `mⁿ` and `mⁿ⁺¹` (a trapezoid in `m`), but at `xⁿ` and `x^{n+½}`, and a trace read at a moving node carries the `x` offset | second (the predictor; area order 2.3–3.4 measured, ADR 024 Context) |
| (iii) the normal or `geom.x` | first (forward Euler in `x`) | first: `Δt²/4 (∇F)·F` per stride; exact for a uniform normal speed on a circle (both halves equal) | second (E3's order ≥ 1.8, `tests/test_moving_cell.py`) |

On the partition the species' `w` is consistent (`∫w = D₁ + D₂`) only where the halves are equal: never for (i), and
not for (ii) or (iii) in general. ADR 015's exact-solution test (`tests/test_moving_partition_exact.py`) moves a
circle at a uniform normal speed `a n` that reads no `sim.t`, so its halves are equal and it cannot see either defect.

## Decisions

1. **The front: the explicit midpoint rule on every route, `sim.t` at `tⁿ` and `t^{n+½}`.**
   - **The rule,** as ADR 023 decision 3 and ADR 024 decision 2: evaluate `F₁ = F(xⁿ, mⁿ, tⁿ)`; half-move by
     `D₁ = (Δt/2)F₁` to `x^{n+½}`; evaluate `F₂ = F(x^{n+½}, m^{n+½}, t^{n+½})`; the second half-move is
     `D₂ = (Δt/2)(2F₂ − F₁)`. In total `x^{n+1} = xⁿ + Δt·F₂` (up to the slide, which moves nodes along the front only).
   - **Per route:**
     - **The moving partition:** the same two evaluations it makes today, read at `tⁿ` and `t^{n+½}` in place of
       `t^{n+½}` and `tⁿ⁺¹`, the second combined with the first (`prepare(…, midpoint_of=F₁, t_front=t^{n+½})`), and
       **`D₂` prepared before the integration** (`prepare`, then `apply` after it), for decision 2's `w`. No extra
       front evaluation or harmonic extension.
     - **The single domain** (backward Euler and the method of lines alike): inside `DiscreteProblem.step` and
       `advance_mesh`, so `ale.py`, `solver.py` and `reaction_diffusion.py` all take it. Both half-moves are made before
       the species step, which still integrates on `x^{n+1}`; the volume ratio, the effective dilution rate and the
       mesh velocity are taken over the whole stride (from the volumes before `D₁` to those after `D₂`). Cost: one more
       velocity interpolation, slide, harmonic extension (a vector LU solve, `discrete.py` 325–345) and quality check
       per step. ADR 015 decision 6 measured the extension's LU at 0.46 s against 0.075 s for one species' LU mass
       solve (2D, 85k cells), so a backward-Euler step with few species costs **close to twice** today's, and more in
       3D (a three-component LU) (*inferred* from those numbers; decision 5 measures it). The remedy is ADR 015's: the
       extension by CG with algebraic multigrid (0.18 s there), as the partition already solves it
       (`moving_partition.py`, `ksp_type: cg`, `pc_type: gamg`). On the method of lines the extra extension is small
       against the stride's BDF steps.
       - **Amended (implementation), decided by Jim 2026-12-11:** the single domain's harmonic extension is solved by
         CG with algebraic multigrid, with the partition's settings (`moving_partition.py`, `MovingPartition.__init__`:
         `ksp_type: cg`, `pc_type: gamg`, `ksp_rtol: 1e-10`), and by LU only if CG does not converge (an
         `ExtensionFallbackWarning`). Measured per backward-Euler step: FRAP 2D (21k cells) 0.157 s before ADR 027,
         0.255 s with the rule by LU, 0.090 s by CG + GAMG; the 3D furrow (17.6k tetrahedra) 0.71 s, 1.27 s, 0.275 s.
         CG and LU agree to 1.3e-10 (2D) and 1.4e-12 (3D) on one step's displacement (12 iterations).
     - **The T9 route:** unchanged (it is the rule).
     - **In 3D and under MPI** (review finding 10): the rule acts per node on the velocity and the displacement, so it
       is dimension-free and needs nothing gathered (unlike ADR 026's corner rule); it applies to the 3D single domain
       (ADR 025 part 2) and the 3D partition as to 2D.
   - **What the front reads at `F₂`:**
     - `sim.t`: `t^{n+½}`. `geom.normal`, `geom.x` and `region_size`: on `x^{n+½}` (the normal refreshed before each
       evaluation, as `before_advance` and `prepare` already do).
     - **A species** (a front that reads `trace(X)`, or on the single domain the solution): on the **partition**, a
       predicted `m*` as ADR 024 decision 2 (b): integrate the species over `[tⁿ, t^{n+½}]` on `x^{n+½}` with
       `w = D₁/(Δt/2)`, read the traces, restore `mⁿ` (as carried to `x^{n+½}`), then integrate the stride. Only
       when the velocity expression reads a species (known when it is compiled), so a front that does not pays
       nothing. On the **single domain**, `mⁿ` for both evaluations (lagged): its species step is first order anyway
       (decision 3), and a predictor would double a backward-Euler step.
   - **Its order** (*inferred*, a Taylor expansion of the explicit midpoint rule, [Hairer 1993] not read here): the
     front's position second order in `Δt` for (i) and (iii) on every route, and for (ii) on the partition and the
     T9 route; first order for (ii) on the single domain (the lag). For a normal-law front under ADR 026 the order is
     claimed on a smooth front only: at a corner the entropy rule moves a shock, where no order in `Δt` is claimed.
   - **Stability** (*inferred*, as ADR 023 decision 3): on a decaying mode `a' = λa` the midpoint rule needs
     `|λ|Δt ≤ 2`, against today's partition's two forward-Euler halves, `|λ|Δt ≤ 4`; the single domain's forward
     Euler is `≤ 2` already. A front reading only `sim.t`, `geom.x` and the normal has no such mode; one reading a
     species with a fast feedback may, on the partition. On a rotation the midpoint rule's amplitude grows by
     `(ωΔt)⁴/8` per step against forward Euler's `(ωΔt)²/2`.
   - **The options:**
     - **(a) The explicit midpoint rule,** as above.
     - **(b) The midpoint time only:** one evaluation, `F(xⁿ, mⁿ, t^{n+½})`, moved by `Δt` (single domain) or in two
       equal halves (partition). Second order for (i) only; first for (ii) and (iii). On the FRAP it equals (a) (a
       rigid translation does not read `x`). Cheapest on the single domain (no extra evaluation), but the fronts
       VCell's moving-boundary models write read the normal (ADR 026's normal laws, `moving_bleb`).
     - **(c) Heun's rule** (the trapezoid with a predicted end): `F(xⁿ, tⁿ)` and `F(xⁿ + ΔtF₁, tⁿ⁺¹)`, averaged.
       Second order, two evaluations, but its trial move is a whole stride (more likely to tangle than a half), and it
       does not produce the midpoint mesh the partition integrates on.
     - **(d) As today,** first order, documented, with a smaller `Δt` as the remedy (0.0125 for the FRAP's 0.03 at
       today's rate).
   - *Recommendation: (a)*, with the predictor on the partition only when the front reads a species.

2. **The species' mesh velocity is the stride's own displacement, on every route** (ADR 024 decision 3's rule).
   - **The partition:** the integration's `w = (D₁ + D₂)/Δt` in the bulk, through a dedicated function (as `w_cell`,
     `multi_compartment.py` 604) rather than `motion.parent_velocity`, which the second `prepare` overwrites. The
     predictor's `w` is `D₁/(Δt/2)`.
   - **A membrane species on the moving membrane** (revised after review finding 1): its forms read
     `motion.membrane_velocity` and `motion.membrane_mesh_velocity` (`multi_compartment.py` 692–694), and with `D₂`
     prepared before the integration both hold the second half's values: the combination `2F₂ − F₁` and `D₂,Γ/(Δt/2)`.
     So the forms read **dedicated functions**, set after `D₂` is prepared and before the integration:
     - the material velocity `v = (membrane_velocity + F₁)/2 = F₂` (what the material moves by over the stride:
       `D₁ + D₂` before the slide is `Δt·F₂`). It holds with ADR 026's corrected velocities as well, since there
       `membrane_velocity` is `2F₂ − F₁` of the corrected `F₁`, `F₂`;
     - the slid nodes' `w_Γ = (D₁,Γ + D₂,Γ)/Δt`, with `D₁,Γ` copied after the first half-move;
     - in the predictor (a front reading a species), `v = F₁` and `w_Γ = D₁,Γ/(Δt/2)`.
   - **The single domain:** `w` = the stride's total displacement over `Δt` (`_MeshMotion.velocity`), which decision
     1's two half-moves must leave in the displacement function, not the second half's.
   - **The T9 route:** unchanged.
   - **Why** (*inferred*, ADR 024 decision 3): the moves carry the material with the mesh and the transport relative
     to the mesh moves it back; for that to undo exactly the displacement the moves made, `∫w dt` over the
     integration interval must equal it. Conservation does not depend on `w` (the moments on the partition, the
     conservative time term or the effective rate on the single domain); accuracy does.
   - *Recommendation: yes.* This closes ADR 024's "Not decided here" item on the prescribed-front route's `w`.

3. **The single domain: backward Euler reads the step's `sim.t` at its midpoint on a moving mesh; what is claimed.**
   - **The issue.** With decision 1 the mesh moves by `Δt·F(t^{n+½})`. If backward Euler's forms still read
     `sim.t = tⁿ⁺¹`, a species advected with the front (the FRAP's Dex, `c = F`) sees `c(tⁿ⁺¹) − F(t^{n+½}) ≈ (Δt/2)F′`
     and drifts from the cell at first order: the error today in the cell's path would move into the cell's frame,
     where the symmetry check would see it (*inferred*).
   - **The options:**
     - **(a) Backward Euler's forms read `t^{n+½}`** on a moving mesh (sources, fluxes, carriers, coefficients);
       Dirichlet values stay at `tⁿ⁺¹`, so an output's boundary value is exact. A carrier equal to a rigid front's
       velocity then rides it exactly, as today. The method of lines keeps its stage times.
       - **The mechanism** (review finding 5). One `sim.t` Constant drives the velocity, the forms and the Dirichlet
         refreshers (`discrete.py` 792–803); `set_time` re-interpolates the Dirichlet values on the current
         coordinates, and today runs before the move (`ale.py` 156, `discrete.py` 777). So a step: evaluate `F₁` at
         `tⁿ` and `F₂` at `t^{n+½}` (setting the Constant for each); make both half-moves; refresh the Dirichlet values
         at `tⁿ⁺¹` on the moved mesh; set the Constant to `t^{n+½}` **without** a refresh; solve; restore the Constant
         to `tⁿ⁺¹`, so the outputs and the next step's `F₁` do not read the midpoint.
       - **What it does to sources** (review finding 6). A source written in the lab frame (`f(x, t)`) is integrated
         over the step at `t^{n+½}`, the midpoint quadrature of its total, against today's right endpoint. A source
         fixed in the cell's frame is evaluated on `x^{n+1}` at `t^{n+½}`, an `O(Δt)` offset (the cell has moved on by
         half a step); today's `x^{n+1}` at `tⁿ⁺¹` has none. Both are inside backward Euler's first order, whose
         implicit terms keep it first order either way. The `mms/` moving cases (backward Euler, time-dependent
         sources, `dt ∝ h²`) change in value, not in order (*inferred*).
     - **(b) Backward Euler unchanged** (one forward-Euler move at `tⁿ⁺¹`, first order throughout, riding exact); the
       midpoint rule on the method of lines only. The default stays backward Euler for a SimulationTask with a front
       (`cli.py` 336–337) and otherwise (441), so a VCell FRAP at its default step keeps the 0.27.
     - **(c) The midpoint move, backward Euler at `tⁿ⁺¹`:** the drift above. Rejected.
     - **(d) The moving single-domain path defaults to the method of lines,** as a cell force balance already does
       (`runner.py` 171–172), with (a) or (b) for an explicit backward Euler. For a SimulationTask this is
       `cli.py` 336–337's choice, which today picks backward Euler for any front.
   - **What is claimed** under (a):
     - **the front's position:** second order on both schemes (decision 1's cases);
     - **the species:** first order. Backward Euler is. The method of lines integrates on the frozen end mesh
       `x^{n+1}`, whose operator differs from the moving one by `O(Δt)` where the motion is not rigid; for a rigid
       motion it is the same operator, and with decision 2's `w` the species should be second order there
       (*inferred*). A second-order species on a deforming single domain needs ADR 015's symmetric split with the
       moments carried, ADR 015's open "single-mesh path's scheme" (Not decided here);
     - **in the summary:** the scheme by name, as the T9 route's `SCHEME` (`moving_cell.py` 66), e.g. "front: explicit
       midpoint (tⁿ, t^{n+½}); species: backward Euler, sim.t at t^{n+½}".
   - *Recommendation: (a).* It gives VCell's FRAP at its default step the second-order path (0.043 at Δt = 0.1,
     against 0.27) and keeps Dex in the cell's frame. (d) is a separate choice of default, worth taking up with the
     cost measured (decision 5).

4. **ADR 026 and remeshing.**
   - **ADR 026's corner rule** acts on each evaluation, `F₁` and `F₂`, before the combination `2F₂ − F₁`, as its
     decision 3 states and `feat/026-front-update`'s `_front_move` does (the rule on `u`, then
     `2u − midpoint_of`). Two requirements follow for the partition's prescribed route, which today never passes
     `midpoint_of`:
     - **`F₁` is the corrected velocity:** the `membrane_velocity` the first `prepare` leaves (the branch sets it to
       "the velocity the move uses"), copied before the second `prepare`, as the T9 route copies `first` (358);
     - **the slide** acts on each half-move's displacement after the combination, as now.
     - Under MPI the gather stays one per evaluation, two per stride; the predictor adds none (it integrates, it does
       not evaluate the front).
     - ADR 026's normal-law classification is unchanged: `s(t) * geom.normal` with `s` reading `sim.t` is a normal law.
     - Whichever lands second carries the merge; this note does not depend on ADR 026's being merged.
   - **The partition's remesh** (ADR 016): a remesh before a stride is as now. A remesh needed before `D₂` is made
     (the mesh degraded, or `D₂` would tangle it) leaves `D₂` pending, as ADR 024 decision 5: on the new mesh it is
     made by forward Euler, `(Δt/2)·F(x̃^{n+½}, mⁿ⁺¹, t^{n+½})`, `F₁` not being available there. The species were
     integrated with `D₂` in `w` (and a membrane species with decision 2's `v` and `w_Γ`), so that stride's `w`,
     `v` and `w_Γ` and its displacement differ by `O(Δt²)`, once (*inferred*). The
     runner's `pending_move` tuple keeps its form; its front time becomes `t_end − length`, as on the T9 route
     (`moving_cell.py` 334–335).
   - **The single domain's remesh:** both half-moves come before the species step, so there is no pending half. A
     half-move that would tangle the mesh undoes **both** (the mesh back to `xⁿ`), and the existing remesh-and-retry
     (`ale.py` 157–167, 220–229) redoes the whole stride on the fresh mesh. The scheme sets `sim.t` for each
     evaluation itself, so a rebuilt problem's `sim.t` starting at 0 (`ale.py` 155–157) does not matter. The same holds
     for a 3D image's remesh under MPI on rank 0 (ADR 025 decision 3.1): it too redoes the whole stride.
   - *Recommendation: yes.*

5. **The tests.**
   - **The FRAP translation, single domain** (a native formalism pair built in the test, not Jim's `.vcml`): the disk
     `x² + y² < 30`, `(4, 5 sin 10t)`, Dex with the same carrier, to t = 1, outputs every 0.1, at Δt = 0.1, 0.05,
     0.025, 0.0125:
     - the y-centroid's largest error against `0.5 − 0.5 cos 10t` at the outputs; **successive orders ≥ 1.8** and the
       error at Δt = 0.1 below 0.05 (the rule alone gives 0.043, 0.0104, 0.0026, 0.00065: Context);
     - under backward Euler the bleached spot's offset from the centroid below a bound set from today's run (Dex rides
       the front, decision 3); under the method of lines the offset measured, expected `O(Δt²)`;
     - Dex's total to the scheme's tolerance, as today.
   - **A front with an exact solution that reads `x` and `t`**, to separate decision 1 (a) from (b):
     - a **uniform dilation** `v = α(t)(x − c)`, `α(t) = a cos ωt`: radius `r₀ exp(∫α)`, on the single domain and,
       with a species outside the cell so it takes the partition, on the moving partition; the area's order ≥ 1.8;
     - a **rotation** of an off-centre disk about the origin, `v = ω(−y, x)`, single domain: the centroid on its exact
       circle, order ≥ 1.8.
   - **A normal speed reading `sim.t` on the partition:** a circle at `s(t) n`, `s = a(1 + sin ωt)`, radius
     `R₀ + ∫s`; the area's order ≥ 1.8 (today first, Context).
   - **The partition's exact solution** (`test_moving_partition_exact.py`): its assertions unchanged (its halves are
     equal, Context); a variant with a time-dependent speed `a(t)` (its manufactured `R`, `c` and dilution rewritten
     with `∫a`): ρ's order in the stride ≥ 1.7 as the existing test; u's measured and recorded (ADR 015 found 1.15–1.45,
     *open*).
   - **`w`** (decision 2) on the partition (revised after review finding 2): a uniform species in a uniformly dilating
     cell, the front `α(x − c)` with `α` **constant**, and the species given a **drift equal to the dilation velocity**
     `α(x − c)`. On the prescribed-front partition the species are at rest unless they drift (`multi_compartment.py`
     688–689), and zero total flux relative to the moving membrane then gives `D∂u/∂n = −(w·n)u`, so a species at rest
     would not stay uniform under either `w`. With the drift, `−u (c − w)·∇q` vanishes when `w` matches `c` held on the
     midpoint mesh: uniform to round-off with `(D₁ + D₂)/Δt`, not with the first half's. `α` is constant because a
     drift reading `sim.t` changes at the integrator's stage times while `w` is held. A membrane species riding the
     same dilation checks the dedicated `v` and `w_Γ` (decision 2) the same way.
   - **A species-reading front on the partition:** the predictor's order on a front `s(trace(X)) n`, measured; the
     cost of a stride with and without it recorded.
     - **Amended (implementation), accepted by Jim 2026-12-11:** measured 1.68 / 1.72 (h = 0.15, 5 → 10 → 20 strides
       against 80), below the 1.8 of the other fronts: the species' own time error reaches the front through
       `trace(X)`. The test keeps a threshold of 1.5 and a negative control (the predictor switched off).
   - **A pending half-move** on the partition (the trigger lowered): the stride completes by forward Euler, the totals
     kept.
   - **Tests that pin today's timing** (review finding 3): `tests/test_moving_boundary_run.py` 78–83 (backward Euler)
     and 290–299 (the method of lines) assert the front's shift is `Δt·Σ_{k=1..10} (sin kΔt, cos kΔt)` to 1e-12, the
     right endpoint. Both fail under decision 1, as they should. They are rewritten with `k − ½`, the midpoint rule's
     sum: cheap tests that tell the two timings apart.
   - **The 3D furrow** (`test_moving_boundary_run.py` 211–218, the waist against `dx/dt = −tanh(x/5)`, a front that
     reads `x`): its errors change; its bounds are re-checked and, where they were set from today's first-order
     errors, tightened with the measured values.
   - **Unchanged:** conservation (the partition's totals to round-off, the single domain's to solver precision); the
     T9 route's tests (`test_moving_cell.py`, `test_moving_cell_species.py`); the `mms/` order-regression gate (its
     moving cases refine `dt ∝ h²`, `mms/README.md` 122–133); the image moving-boundary tests.
   - **Cross-validation, no worse than today:** `cross_validation/mb_translation.py`, `mb_expansion.py`,
     `mb_swept.py`, and the FRAP comparison (`frap_moving_compare.py`) against mbsolver, at the same `Δt` and `h`.
   - **RacRho** (review finding 4): ADR 015 decision 5 (`015-*.md` 91–93) says that moving the single-mesh path's
     scheme is "measured against its own tests and the RacRho study". The RacRho
     comparison that goes through the moving-boundary runner is `cross_validation/racrho_front.py` (with
     `racrho_front_fv.py` for mbsolver): a single-domain front `(a − 1)|a − 1| n` reading `geom.normal` and `trace(a)`,
     so decision 1's lagged case. It is rerun before and after, at its recorded `h = 0.08`, `dt = 0.005` and 0.01,
     its area, centroid and leading edge against mbsolver no worse. `racrho_moving_boundary.py`, which the review
     named, moves its mesh with its own loop (`fsi._advance_ale_mesh`, lines 41 and 112), not through
     `_MeshMotion`, so this note does not change it.
   - **Cost, measured:** a backward-Euler step's wall time before and after on the FRAP and the 3D furrow (decision
     1's "close to twice"), with the extension by LU and by CG + GAMG.
   - *Recommendation: yes.*

6. **The record.**
   - The bundle's summary states the motion's scheme and, on the single domain, the species' (decision 3).
   - The module docstrings that state today's timing change with the code: `moving_partition.py` 9 ("`sim.t` is the
     move's end time"), `reaction_diffusion.py` 501, `ale.py` 155–157 and 217–218, `multi_compartment.py` 36–45.
   - When accepted, ADR 015 decision 2's "read at the end time of each half" and ADR 024's "Not decided here" item on
     the prescribed route's `w` each get a pointer to this note; the tracker records it.
   - *Recommendation: yes.*

## Not decided here

- **A second-order species on a deforming single domain:** ADR 015's symmetric split with the moments carried on the
  single-mesh path (ADR 015's "Not decided here").
- **The default scheme of the moving single-domain path** (decision 3 (d)).
- **A time-step rule** for a front (accuracy or stability); `Δt` stays the user's. At VCell's default 0.1 the FRAP's
  front still errs by 0.043 under the rule.
- **ADR 026 on the single domain** (its own "Not decided here"); when it comes, the corner rule acts per evaluation as
  in decision 4.
- **The older two-compartment integrators** (`coupled.py`, `interface_coupled.py`) and the unknown-motion path
  (`unknown_motion.py`), which the runner does not route to: unchanged.

## Review

An independent reviewer, who had not seen the author's reasoning, read the first draft (`9af8dbf`), its cited ADRs,
the source and the FRAP scripts (2026-12-11). It verified the diagnosis and every FRAP sum (the right endpoint's
0.27009, 0.02427, 0.01206; the midpoint rule's orders 2.03, 2.01, 2.00), the timing on each route, ADR 026's
composition, the order table, decision 3 (a)'s exact riding, decision 2's bulk rule and that the partition needs no
extra evaluation. Each finding was checked here in the source first; one (4) is disputed in part.

| # | Severity | Finding | Done |
|---|---|---|---|
| 1 | major | Decision 2 missed the membrane species: `prepare` overwrites `membrane_velocity` with `2F₂ − F₁` (`moving_partition.py` 449–450; the ADR 026 branch's `_front_move`) and `membrane_mesh_velocity` with `D₂`'s, and the membrane forms read both (`multi_compartment.py` 692–694). | Confirmed. Decision 2 gives the membrane forms dedicated `v = (membrane_velocity + F₁)/2` and `w_Γ = (D₁,Γ + D₂,Γ)/Δt`; Context states the overwrite. |
| 2 | major | The uniform-dilation `w` test fails under either `w`: species on the partition are at rest (688–689), and zero total flux relative to the moving membrane makes a uniform species non-uniform. | Confirmed. The test gives the species a drift equal to the dilation velocity, with `α` constant (decision 5). |
| 3 | major | `test_moving_boundary_run.py` 78–83 (BE) and 290–299 (MOL) pin the right-endpoint sum to 1e-12 and fail under decision 1. | Confirmed. Decision 5 says so and rewrites them with `k − ½`. |
| 4 | major | ADR 015 decision 5 (91–93) requires the RacRho study for a change of the single-mesh scheme; add `cross_validation/racrho_moving_boundary.py`. | The requirement confirmed. **Partly disputed:** `racrho_moving_boundary.py` moves its mesh with its own loop (`fsi._advance_ale_mesh`), which this note does not touch; the runner-driven RacRho comparison is `racrho_front.py`, which decision 5 adds (and says why not the other). |
| 5 | minor | Decision 3's split time needs its mechanism: one Constant drives the velocity, the forms and the Dirichlet refreshers; `set_time` runs before the move. | Confirmed (`discrete.py` 777, 792–803; `ale.py` 156). Decision 3 (a) spells out the order of operations. |
| 6 | minor | Decision 3 (a) pairs a source on `x^{n+1}` with `t^{n+½}`: an `O(Δt)` offset for sources fixed in the cell frame; the second-order total holds for lab-frame sources only; the MMS moving cases change in value, not order. | Agreed; stated in decision 3 (a). |
| 7 | minor | The runner routes FRAP to the single domain because its equations live on one subdomain (`runner.py` 959–966), not because the partition refuses advection (a docstring line). | Confirmed; Context fixed. |
| 8 | minor | The backward-Euler default for a SimulationTask with a front comes from `cli.py` 336–337 as well as 441. | Confirmed; named in Context and decision 3 (b), (d). |
| 9 | minor | ADR 015 decision 6 measured the extension's LU at 0.46 s against 0.075 s per species: close to 2× per BE step, worse in 3D; CG + GAMG is the remedy. | Confirmed (`015-*.md` 98–106); decision 1's cost and decision 5's measurement revised. |
| 10 | minor | 3D and MPI: the rule is per node; it changes the 3D furrow test (211–218); a 3D image remesh under MPI redoes the whole stride; the pending half's `v`/`w_Γ` mismatch is `O(Δt²)` once. | Agreed; decisions 1, 4 and 5. |
| 11 | nit | Refer to `feat/026-front-update` by name, not by SHA (it moves). | Done. |

## References

- **This repository** at `7079649`: `backend/ale.py`, `backend/discrete.py`, `backend/assemble.py`,
  `backend/reaction_diffusion.py`, `backend/multi_compartment.py`, `backend/moving_partition.py`,
  `backend/moving_cell.py`, `runner.py`, `cli.py`, `tests/test_moving_partition_exact.py`,
  `tests/test_moving_boundary_run.py`, `mms/README.md`, `cross_validation/racrho_front.py`; ADRs 013, 015,
  016, 023, 024, 025, 026. Branch `feat/026-front-update` (`backend/moving_partition.py`, `prepare` and
  `_front_move`). Branch `xval/frap-moving` at `d96b352`: `cross_validation/frap_moving_mb.py`,
  `frap_moving_compare.py`, `frap_moving_plot.py`.
- **[Hairer 1993]** Hairer E, Nørsett SP, Wanner G. *Solving Ordinary Differential Equations I*, 2nd ed. Springer
  (1993).
  - *Not read here.*
  - *Use:* the explicit midpoint rule's and Heun's order and stability (decisions 1 and 3), as ADRs 023 and 024 cite
    it.
- **[Strang 1968]** Strang G. On the construction and comparison of difference schemes. *SIAM J. Numer. Anal.*
  5:506–517 (1968).
  - *Not read here;* cited second hand through ADR 015 decision 2 ("Strang's symmetric split").
  - *Use:* the partition's symmetric split, which decision 1 keeps, and decision 3's deferred single-domain split.
