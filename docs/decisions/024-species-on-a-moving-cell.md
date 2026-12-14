# ADR 024 — Stage 5b: species on a moving cell

**Date:** 2026-11-19, revised 2026-11-28 after an independent review (17 findings, addressed below)
**Status:** Accepted (Jim, 2026-11-29): decisions 1–7 as recommended — 1 (a), one loop with `integrate_moving_cell`
as a wrapper; 2 (b), the midpoint predictor; 3; 4; 5; 6; 7 as listed. Asked for by Jim on 2026-11-19 ("start on stage 5b"). The rear-edge instability found by the
spike is deferred to its own note (Jim, 2026-11-19: "defer it (c), I don't like grid-scale smoothing as a crutch for
an unstable model or an unstable numerical method — not yet anyway").

**Builds on:**
- ADR 021 decision 3 (*checked*): stage 5 split into 5a (merged) and 5b, "a cell's species on the moving cell";
  how the solved `v` enters ADR 015's half-move stride is decided with 5b (021, "Not decided here": on which mesh
  it is solved, how often, "what that does to the split's order"; the time-step rule).
- ADR 023 (*checked*): stage 4a, one cell moving in 2D with no species. Decision 3 (c), the explicit midpoint rule,
  two solves per stride: `x^{n+1} = xⁿ + Δt·F(x^{n+½})`. Its "Not decided here" leaves 5b "how their transport's
  mesh velocity fits decision 3 (c)'s second half-move", and its implementation note says "5b … merges the two"
  loops (`integrate_moving_cell` beside `integrate_multi_compartment`).
- ADR 015 decisions 1–2 (*checked*): each move carries every species' nodal moments exactly (`M⁺u⁺ = M⁻u⁻`); the
  stride's transport relative to the mesh, `−u (c − w)·∇q`, is in conservative form; the symmetric split.
- ADR 020 decision 2 (*checked*): a member's species ride `v` in the conservative form `−∫ u (v + d)·∇q`, `d` the
  drift.
- ADR 016 (*checked*): a moving partition is remeshed in segments, each species transferred with its total kept.
- ADR 019 decision 4 (*checked*): a zero-traction edge "has no shape restoring force"; "Whether such runs stay
  resolved is measured …; the remedies available are the slide (ADR 014), the remesh (ADR 016) and, later, a
  curvature term in the front law".
- vcell-core `spec/semantics/myosin-on-moving-cell.md` at `dde8e65` (*checked*): E4's cases, the paper's numerics
  (Context), the pass criteria (spec decision 6) and what it asks of vcell-fenics (spec decision 7).

## Context

### What exists (*checked* in the source at `994d102` unless marked)

- **Species on a cell on a fixed skeleton** (5a): `integrate_multi_compartment` assembles the force balance on the
  member's mesh reading its species (`multi_compartment.py` 574), and the member's species ride `v + d` relative to
  a mesh at rest (644–648). The stride loop solves `v` before each stride and holds it (935 ff.).
- **A moving partition with species** (ADRs 014–016): the same loop, with the species at rest relative to their
  material, transported by `−u (c − w)·∇q` with `w` the first half-move's mesh velocity (650–654,
  `MovingPartition.parent_velocity`, `moving_partition.py` 401). Each move carries the moments (`move`, 963 ff.);
  a stride makes its first half-move with the front read at the stride's midpoint time (1076) and its second at
  the stride's end time (1098).
- **One cell moving with no species** (4a): a separate loop, `moving_cell.integrate_moving_cell`, dispatched from
  `integrate_multi_compartment` when T9 and a moving membrane meet (395), before `member_species` is called. It:
  - builds the motion with `velocity="trace(v)"` for a material membrane (`moving_cell.py` 211), the front's
    `trace(v)` otherwise;
  - gives each solve's semi-implicit tension the length of the half-move it drives (`semi_implicit_dt`, 202 and
    230; ADR 023 decision 4);
  - reads `sim.t` in the front at each half-move's end time (`advance(t_end, …)`, 241, 282, 286).
  Species on a moving cell are refused by name there (110), and by `member_species` both when the member has no
  species ("needs a species", `cell_force_balance.py` 371) and when its membrane would move (384–395).
- **The runner** routes a T9 model with a moving membrane to `_prepare_moving_cell` (`runner.py` 392, 443), then to
  `_run_moving_partition` (959), which already remeshes in segments and transfers species (ADR 016).
- **vcell-core's E4 cases** (`conformance/math/myosin-on-moving-cell.jsonl` at `dde8e65`): `e4_zv`, `e4_zs`,
  `e4_zs0` (and `_g05` variants), each a cell with one species `m` (`bulk_radv_diff`, diffusion
  `D (1 − m/mmax_d)`, drift `(max(0, 1 − m/mmax_u) − 1)·v_cyt`), a T9 balance with active stress `β m`, and a
  growing front reading `trace(v_cyt)`, `region_size(cell)` and, in ZV, `trace(m)`. ZV holds the edge
  (`dirichlet v_cyt = 0`); ZS and ZS0 leave it free.
- **The criteria** (spec decision 6, quoted):
  - all cases: "total myosin conserved to `1e-8` relative"; "`m ≤ m_max,d` throughout, and `m ≥ −0.01 μ_tot/π`";
  - E4-ZV, to `t = 30`: "the centroid's speed over `t ∈ [20, 30]` varies by less than 5% (a steady translation)";
    "that speed is `0.18` within 25%"; "the rear band's peak is within 10% of `m_max,u = 15`";
  - E4-ZS, to `t = 30`: "a least-squares circle fitted to the centroid's path over `t ∈ [15, 30]`, which turns
    through at least one radian"; "its radius is `1` within 50%";
  - E4-ZS0, to `t = 30`: "the centroid moves less than `0.05` in total, and the largest centroid-to-edge distance
    is within 5% of the smallest";
  - recorded approximations: "vcell-fenics' staggering lags `v` by one step, against the paper's fixed-point
    iteration (35 iterations, 1e-10)".
- **The paper's numerics** (spec, "The paper's numerics", second hand): "`Δt = c h` with `c` from 0.0002 to 0.025,
  `h` from 0.05 to 0.16".

### The spike (2026-11-19 and 2026-11-28, branch `spike/024-stage-5b`, not for merge)

A prototype put the species into `integrate_multi_compartment`'s moving loop with 4a's midpoint motion (but not 4a's
`velocity="trace(v)"` for a material membrane, nor its per-solve tension, so a material membrane with species is
*unmeasured*), and ran vcell-core's own E4 documents on a disk in a box. Measured, single process, several runs in
parallel:

- **Conservation.** Total myosin kept to 2e-14 – 5e-13 relative in every run (the criterion is 1e-8).
- **Time order** (decision 2), E4-ZV to `t = 0.5`, `h = 0.15`, `Δt` = 0.1 … 0.00625 halving; successive
  differences and their orders:

  | Scheme | area | centroid `x` | max `m` |
  |---|---|---|---|
  | (a) lagged | 3.0e-2, 1.2e-2, 7.3e-3, 4.0e-3 (1.27, 0.76, 0.87) | 1.2e-2, 9.3e-3, 5.9e-3, 3.3e-3 (0.41, 0.66, 0.82) | 0.26, 0.24, 0.17, 0.10 (0.12, 0.53, 0.71) |
  | (b) midpoint predictor | 8.5e-3, 8.2e-4, 9.4e-5, 1.9e-5 (3.37, 3.12, 2.29) | 4.8e-3, 1.7e-3, 5.5e-4, 1.7e-4 (1.44, 1.66, 1.72) | 0.096, 0.049, 0.046, 0.014 (0.96, 0.11, 1.74) |

  (b) costs 1.5× the species' integration per stride; on this `t ≤ 0.5` transient its wall time was within
  4% of (a)'s at each `Δt` (31–122 s), the two force-balance solves dominating. Only the area shows second order or better;
  under (b) the centroid's order rises toward 2 (1.72 at the finest pair) but is *not shown* to reach it, and the
  species' order is not measured beyond `max m`; second order for them is *expected* (decision 2), not shown. The nodal maximum of `m` converges slowly under both (*open*).
- **E4-ZS0** (scheme (a), `h = 0.15`, `Δt = 0.05`, to `t = 30`, 600 strides, 471 s): the cell grows to area 3.505
  and stays round; the centroid travels 0.025 in all (criterion < 0.05). Scheme (b) at `h = 0.1`, `Δt = 0.05`, to
  `t = 5`: radius ratio 1.0013, travel 0.019, `min m` 0.09, 125 s. Scheme (b) to `t = 30` at decision 7's
  configuration is *unrun*.
- **The rear edge.** Where myosin peaks on the edge, the contraction pulls it in. At large steps a one-node cusp
  forms and the run tangles or touches itself:

  | Case | `h` | `Δt` (`c = Δt/h`) | Outcome |
  |---|---|---|---|
  | ZS | 0.15 | 0.05 (0.33) | tangles at `t = 0.525` |
  | ZS | 0.15 | 0.01 (0.067) | cusp, still running at `t = 0.8` (end) |
  | ZS | 0.1 | 0.01 (0.1) | tangles at `t = 0.535` |
  | ZV | 0.15 | 0.05 (0.33) | self-contact at `t = 2.825` |
  | ZV | 0.15 | 0.02 (0.13) | zigzag rear, still running at `t = 3.5` (end) |
  | ZV | 0.1 | 0.02 (0.2) | self-contact at `t = 2.58` |
  | ZV | 0.075 | 0.01 (0.13) | self-contact at `t = 2.385` |
  | ZS | 0.1 | 0.0025 (0.025) | tangles at `t = 0.591` (217 s) |
  | ZV | 0.1 | 0.0025 (0.025) | no contact to `t = 3.0` (end, 1200 strides, 1320 s); a flat rear with a kink a few nodes long |

  The first seven runs used `c = Δt/h` of 0.067–0.33, far above the paper's 0.0002–0.025 (Context). The last two
  are at `c = 0.025`, the top of the paper's range:
  - **ZS still tangles**, a little later (`t = 0.591` against 0.535 at `c = 0.1`, the same `h`). Its failure is not
    the large step's alone.
  - **ZV does not reach contact** by `t = 3.0`, where the same `h` at `c = 0.2` touched itself at 2.58. Its rear
    flattens (a crescent at `t ≈ 2`, then a D shape) with a small kink, the rear peak falling from 21 at `t = 1.8`
    to 15.8 at `t = 3.0`.
  So a smaller `Δt` delays or removes ZV's contact at `h = 0.1`, and a finer `h` at fixed `c` brought it earlier in
  the large-`c` runs. That points at least partly to the explicit stagger's step limit for ZV, and leaves ZS open
  (*inferred* from these nine runs; the cause is not separated, and ZV at `c = 0.025` beyond `t = 3` or at a finer
  `h` is unrun). Jim deferred it (Status).
- **E4-ZV's speed** early in the run is about 0.94: the centroid moves from 1.396 to 1.868 over `t ∈ [2.0, 2.5]`,
  the same at `h = 0.15` and `h = 0.1`; at `c = 0.025` it is 0.945 over `t ∈ [2.1, 3.0]` (1.494 to 2.345). That is a transient, measured long before the criterion's window
  `t ∈ [20, 30]`, which no run reached; it is not a comparison with vcell-core's 0.18 ± 25%. The rear peak reaches
  20–23 in that transient (the criterion: 15 ± 10% at steady state), and the cell takes a crescent shape. Whether
  the steady speed would differ is *open* (not reported to vcell-core).
- **`min m`** at `h = 0.15` reached −0.30 in ZV (the criterion, `−0.01 μ_tot/π`, is −0.02 for ZV's `μ_tot = 2π`);
  at `h = 0.1` and below it stays ≥ 0.004.
- **Cost:** 0.2–0.8 s per stride at `h = 0.1–0.15` and `c ≥ 0.067`, growing as `m` sharpens (more BDF steps per
  stride); 1.1 s per stride for ZV at `h = 0.1`, `c = 0.025`. ZV to `t = 30` at that `c` would take about 12,000
  strides, some 3.5 hours on one process (*inferred*).

## Decisions

1. **One loop: the species join the moving partition's stride loop, and 4a's separate loop is folded into it.**
   - `integrate_multi_compartment` runs a T9 model on a moving membrane with or without species; the stride of
     decision 2 replaces `integrate_moving_cell`'s, and the dispatch at 395 goes.
   - **What the folded loop carries over from 4a** (Context): the motion built with `velocity="trace(v)"` for a
     material membrane; each solve's semi-implicit tension linearized over the half-move it drives; the pending
     half-move after a remesh (decision 5). The spike carried none of the first two.
   - **With no species**, as 4a runs today: the loop builds no state vector, no integrator and no mass or transport
     forms, and a stride is the two solves and two half-moves of ADR 023. `member_species`'s "needs a species"
     check (371) stays for a fixed skeleton and is lifted for a moving membrane, where a cell with no species is
     4a's model; its fixed-skeleton check (384–395) is lifted for decision 6's scope.
   - **`integrate_moving_cell` stays as a thin wrapper** over `integrate_multi_compartment`, with its signature and
     result, so `tests/test_moving_cell.py` (which imports and calls it, lines 38, 140, 234) runs as it is.
   - `moving_cell_scope` keeps its refusals and gains decision 6's scope.
   - **The options:** (a) as above; (b) add the species to `integrate_moving_cell`, which would then duplicate the
     moments, the integrator, the tolerances (ADR 022), the diffusion check (ADR 021 decision 4) and the outputs;
     (c) keep both loops. ADR 023 deferred the merge to here.
   - *Recommendation: (a), with the wrapper.*

2. **The stride: the explicit midpoint rule for the motion and the species together, with a predicted midpoint.**
   - Write `mⁿ`, `xⁿ` for the species and the geometry at a stride's start, and `F(x, m, t)` for the front's velocity
     (solve `v` on `x` from `m`, then the front law, which may read `trace(m)`, `trace(v)`, the area, the normal and
     `sim.t`). A stride from `tⁿ` to `tⁿ⁺¹ = tⁿ + Δt`, with `t^{n+½} = tⁿ + Δt/2`:
     1. solve `vⁿ` on `xⁿ` from `mⁿ` (the previous output's solve, as in 4a);
     2. **first half-move** by `D₁ = (Δt/2)·F(xⁿ, mⁿ, tⁿ)` to `x^{n+½}`, carrying `mⁿ`'s moments;
     3. **predictor:** integrate the species over `[tⁿ, t^{n+½}]` on `x^{n+½}` with `vⁿ` held and `w = D₁/(Δt/2)`,
        giving `m*`;
     4. solve `v^{n+½}` on `x^{n+½}` from `m*`, and evaluate the second half-move,
        `D₂ = (Δt/2)(2F(x^{n+½}, m*, t^{n+½}) − F(xⁿ, mⁿ, tⁿ))` (ADR 023 decision 3), without making it;
     5. **corrector:** restore `mⁿ` (as carried to `x^{n+½}`) and integrate the species over `[tⁿ, tⁿ⁺¹]` on
        `x^{n+½}` with `v^{n+½}` held and `w = (D₁ + D₂)/Δt` (decision 3), giving `m^{n+1}`;
     6. **second half-move** by `D₂`, carrying the moments of `m^{n+1}`.
   - **`sim.t` in the front:** read at `tⁿ` for the first half-move and at `t^{n+½}` for the second, as the midpoint
     rule needs. Today's loops read it at each half's end time (`t^{n+½}` and `tⁿ⁺¹`, Context), which for a front
     that reads `sim.t` makes the motion first order (*inferred*). E4's fronts do not read `sim.t`.
   - **Its order** (*inferred*, a Taylor expansion of the explicit midpoint rule on the coupled system `(x, m)`; not
     read in [Hairer 1993]): second order in `Δt` for the motion and the species' transport by `v`, against first
     for the lag. The spike measured second order or better for the area only (Context). The integrator inside each
     stage is adaptive BDF to the run's `rtol`/`atol`, as now.
   - **vcell-core's recorded approximation changes.** Spec decision 6 records "vcell-fenics' staggering lags `v` by
     one step"; under (b) that is no longer what vcell-fenics does. Telling vcell-core is a follow-up, on Jim's word
     (Not decided here).
   - **The options:**
     - **(a) Lagged:** steps 1–6 with `mⁿ` for `m*` and no predictor: `v^{n+½}` from `mⁿ`. Two solves, one
       integration per stride; first order (the spike: area order 0.8–1.3, centroid 0.4–0.8).
     - **(b) Midpoint predictor,** as above. Two solves and 1.5 integrations per stride.
     - **(c) A fixed-point iteration** per stride, as [Nickaeen 2017] (cited second hand, through ADR 020 decision
       3: "up to 35 iterations, tolerance 1e-10"). It removes the stagger's error at several solves per
       iteration; kept as a later option (ADR 023 decision 3 (d)).
   - *Recommendation: (b).*

3. **The species' mesh velocity is the stride's own displacement** (the T9 route).
   - The moves carry the material with the mesh, and the stride's transport `−u (v + d − w)·∇q` moves it back
     relative to the mesh (ADR 015 decision 1). For that to undo exactly the displacement the moves made, `w`
     integrated over the integration interval must equal the mesh's displacement over it (*inferred*). So, in
     decision 2: `w = D₁/(Δt/2)` in the predictor, `w = (D₁ + D₂)/Δt` in the corrector.
   - Today `w` is the first half-move's velocity for the whole stride (Context). That equals `(D₁ + D₂)/Δt` only when
     the two halves are equal. They are not under the midpoint rule; and for a prescribed front that reads `sim.t`
     they are not either, since today's loop reads it at `t^{n+½}` for the first half and `tⁿ⁺¹` for the second
     (1076, 1098). So the prescribed-front route's `w` is already inconsistent for a time-dependent front. This
     decision changes the T9 route only; the prescribed-front route is left as it is, and its `w` is listed in Not
     decided here.
   - `MovingPartition.advance` is split into preparing a move (velocity, slide, harmonic extension) and applying it
     (moving the meshes and the checks), so step 4 evaluates `D₂` before step 5 and step 6 applies it unchanged.
   - Conservation does not depend on `w`: the transport is in conservative form and the moves carry the moments
     (ADR 015), whatever `w` is. Its accuracy does.
   - *Recommendation: yes.*

4. **What the front reads.**
   - `trace(m)` and `trace(v)` are read at each half-move from the fields of the stage that drives it: the first
     from `mⁿ` and `vⁿ` on `xⁿ`, the second from `m*` and `v^{n+½}` on `x^{n+½}`; `sim.t` as in decision 2.
     `region_size` is re-measured after every move, for the front and the force balance (ADR 023 decision 5).
   - This replaces ADR 015's reading of the species at the end time of each half-move for the T9 route. The
     prescribed-front route (no T9) keeps its symmetric split.
   - *Recommendation: yes.*

5. **Remeshing, outputs and the restart.**
   - **A remesh** (2D serial, ADR 016) is taken between strides as now: the species are transferred with their
     totals kept, the force balance and the partition are assembled afresh, and the run continues in a new
     segment.
   - **A pending half-move.** A remesh needed before step 6 leaves the second half-move pending. On the new mesh it
     is made by forward Euler, `(Δt/2)·F(x, m^{n+1}, t^{n+½})` from a fresh solve, in place of `D₂` (4a's rule; ADR
     023's implementation note). That changes the stride's displacement by `O(Δt²)` locally (*inferred*: `D₂` and the
     forward-Euler half differ by `(Δt/2)(F(x^{n+½}) − F(xⁿ))` plus the change of `F` across the stride, each
     `O(Δt)` times `Δt/2`), so a remesh costs one first-order stride. Remeshes are rare (ADR 016), so the run's
     order is kept.
   - **Outputs:** the species on the moving mesh, `v` by component, the moving domains' coordinates and centroids,
     and the boundary, through `_run_moving_partition` as for a prescribed front with species (ADR 010 §3). The
     summary adds the strides, the solves and the remeshes, and states the scheme (decision 2) as an
     approximation beside `Δt`, `h`, `rtol` and `atol` (spec decision 6, "The approximations, recorded").
   - The persistent integrator stays refused on a moving partition.
   - *Recommendation: yes.*

6. **The scope** (refused by name outside it).
   - As 4a's (ADR 023 decision 7): 2D, one process, one member bounded by one closed moving membrane that does
     not touch the box, no other membrane; a material membrane (with or without a tension or a traction) or a
     growing front (free or held).
   - **Species:** `bulk_radv_diff` species on the member, any number, riding `v` (ADR 020).
   - **Refused:** species in the medium beside the moving cell, membrane species on its membrane (the `ρ∇_Γ·v_Γ`
     term on a solved membrane), region variables (as on every moving partition), non-diffusing species on the
     member, several members, and MPI.
   - A material membrane with species is in scope but *unmeasured* by the spike; decision 7 tests it.
   - *Recommendation: yes.*

7. **The tests.**
   - **E4-ZS0 against vcell-core's criteria** (integration): its document from the sibling checkout, to `t = 30`,
     at `h = 0.1` and `Δt = 0.05` (the spike's), under scheme (b); myosin conserved, `m` bounds, centroid travel
     < 0.05, roundness within 5%.
   - **The time order of decision 2** on E4-ZV's transient (to `t = 0.5`, `h = 0.15`, `Δt` = 0.05 … 0.00625): the
     area's rate asserted ≥ 1.8; the centroid's and `max m`'s measured and recorded.
   - **Conservation:** total myosin to 1e-11 relative over a run with moves (every stride), and across a remesh
     to the transfer's tolerance (ADR 016 decision 3).
   - **4a unchanged:** `tests/test_moving_cell.py` passes as it is, through the wrapper (decision 1).
   - **`w`** (decision 3): a uniform `m` on a cell expanding uniformly, `v = α(x − c)` through `velocity_override`
     on a material membrane, with no drift and the diffusion of a uniform field zero. The moves carry `m` diluted
     uniformly, and the transport relative to the mesh is `−u (v − w)·∇q`. With `w = (D₁ + D₂)/Δt = α(x^{n+½} − c)`,
     which equals `v` held on `x^{n+½}`, the transport vanishes and `m` stays uniform to round-off; with the first
     half's velocity, `α(xⁿ − c)`, it does not. A rigid translation would not tell them apart (both halves equal).
   - **A material membrane with species:** one stride to a few on a disk whose membrane is material with a tension,
     with a species on the member; conservation and a stable shape, checking decision 1's carried-over tension and
     `velocity="trace(v)"`.
   - **A pending half-move:** a run forced to remesh between steps 5 and 6 (the trigger lowered) completes the stride
     by forward Euler, keeps the totals, and agrees with an unremeshed run to `O(Δt²)` at that stride.
   - **The runner and the bundle:** a T9 model with a species on a moving cell through `vcell_fenics.cli` writes
     `m` and `v` on the moving mesh, the coordinates and the summary's scheme line, as 4a's runner test does for `v`.
   - **The refusals** of decision 6, through `integrate_multi_compartment` and the runner.
   - **Measured, not asserted:** E4-ZV and E4-ZS, as far as they run, recording where the rear edge fails, the
     speed, the rear peak and `min m`; the convergence of `max m` in `Δt` (Context).
   - *Recommendation: yes.*

## Not decided here

- **The rear-edge instability** of E4-ZV and E4-ZS (Context): whether it is the model's (no restoring force at a
  zero-traction or held edge, ADR 019 decision 4) or the scheme's (the explicit stagger's step limit, which the
  paper-range ZV run points to), and its remedy, including a time-step rule. Deferred
  to its own note (Jim, 2026-11-19); grid-scale smoothing of the front velocity is not taken.
- **E4-ZV's steady speed and rear peak** against vcell-core's criteria: no run has reached `t = 20`.
- **The slow convergence of `max m` in `Δt`** under both schemes.
- **Telling vcell-core** that its recorded approximation ("lags `v` by one step") no longer holds under decision 2
  (b): on Jim's word.
- **The prescribed-front route's `w`** for a front that reads `sim.t` (decision 3). *Decided by ADR 027 decision 2 (accepted 2026-12-11):* `w = (D₁ + D₂)/Δt` on every route, a membrane
  species' `v` and `w_Γ` likewise.
- **A time-step rule** tied to the front's speed and stability; the user's `Δt` is the stride, as in 4a. *Decided by
  [ADR 030](030-a-time-step-guard-for-the-moving-cell.md) (accepted 2026-12-14): a step guard makes the user's `Δt` an
  upper bound.*
- Species in the medium beside a moving cell, membrane species on it, region variables, several members, 3D, MPI.

## Review

An independent reviewer, who had not seen the author's conclusions, read the first draft, its cited ADRs, the source
at `994d102` and vcell-core's spec and vectors (2026-11-19). Its findings and what was done:

| # | Severity | Finding | Done |
|---|---|---|---|
| 1 | blocking | Decision 1 removes `integrate_moving_cell`, which `tests/test_moving_cell.py` imports, so "4a's tests stay as they are" could not hold. | A thin wrapper is kept (decision 1). |
| 2 | major | How a run with no species builds in the folded loop, and which `member_species` checks are bypassed (including "needs a species"), was not said. | Stated (decision 1; Context). |
| 3 | major | 4a's per-solve tension `Δt` and `velocity="trace(v)"` for a material membrane were not carried over, and the spike did neither; a material membrane with species is unmeasured. | Carried over (decision 1); said unmeasured (Context, decision 6); a test (decision 7). |
| 4 | major | Second order was shown for the area only; the centroid's and `m`'s rates were below 2. | Said *expected*, not shown; a finer `Δt` added (Context). |
| 5 | major | Wrong claim: a prescribed front reads its velocity at each half's end time, so the two halves differ and today's `w` is already inconsistent there. | Corrected; decision 3 limited to the T9 route; the other route's `w` listed in Not decided here. |
| 6 | major | The `w` test (a rigid translation) cannot tell the two `w`'s apart. | Replaced by a uniform expansion (decision 7). |
| 7 | major | Every failing run used `Δt/h` of 0.07–0.33, far above the paper's `c ≤ 0.025`, and 4a's zero-traction edges were stable; the failure was attributed before running in the paper's range. | Re-run at `c = 0.025`: ZS still tangles (later); ZV runs to `t = 3` without contact. The attribution is now open between the model and the stagger's step limit (Context, Not decided here). |
| 8 | major | The ZV speed of 0.95 was a transient, presented beside a steady-state criterion. | Said so, with how it was measured (Context). |
| 9 | minor | The criteria were paraphrased (the speed variation, `min m` relative to `μ_tot/π`). | Quoted (Context). |
| 10 | minor | Under (b) vcell-core's recorded approximation becomes untrue. | Stated (decision 2); a follow-up on Jim's word. |
| 11 | minor | The scheme's description was loose, and its order ignores a front reading `sim.t` at the halves' end times. | Steps rewritten; `sim.t` read at `tⁿ` and `t^{n+½}` (decision 2). |
| 12 | minor | The pending half-move after a remesh changes the stride by `O(Δt²)`; not stated or tested. | Stated (decision 5); a test (decision 7). |
| 13 | minor | No runner/bundle test with species. | Added (decision 7). |
| 14 | minor | "Same wall time" held on the `t ≤ 0.5` transient only. | Qualified (Context). |
| 15 | minor | Conservation "to 1e-12" is tighter than the spike's worst (5e-13) leaves room for. | 1e-11 (decision 7). |
| 16 | minor | ZS0's `Δt` under (b) and that decision 7's configuration is unrun were not said. | Stated (Context, decision 7). |
| 17 | nit | Line citations: the moves' lines missing. | 1076 and 1098 added; the others were checked and are right. |

## References

- **This repository** at `994d102`: `backend/multi_compartment.py`, `backend/moving_cell.py`,
  `backend/moving_partition.py`, `backend/cell_force_balance.py`, `runner.py`, `tests/test_moving_cell.py`; ADRs
  010, 014–016, 019–021, 023. The spike's code is on branch `spike/024-stage-5b` (not for merge); its scripts and
  results are not kept.
- **vcell-core** at `dde8e65`: `conformance/math/myosin-on-moving-cell.jsonl`, `spec/semantics/myosin-on-moving-cell.md`.
- **[Nickaeen 2017]** Nickaeen M, Novak IL, Pulford S, Rumack A, Brandon J, Slepchenko BM, Mogilner A. A
  free-boundary model of a motile cell explains turning behavior. *PLoS Comput. Biol.* 13:e1005862 (2017).
  doi:10.1371/journal.pcbi.1005862.
  - *Cited second hand* here, through ADRs 019 and 020 and vcell-core's spec.
  - *Use:* the E4 model, its numerics (`Δt = c h`), and the fixed-point iteration of decision 2 (c).
- **[Hairer 1993]** Hairer E, Nørsett SP, Wanner G. *Solving Ordinary Differential Equations I*, 2nd ed. Springer
  (1993).
  - *Not read here.*
  - *Use:* the explicit midpoint rule's order (decision 2).
