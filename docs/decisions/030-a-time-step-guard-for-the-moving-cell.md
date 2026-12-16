# ADR 030 — A time-step guard for the moving cell

**Date:** 2026-12-14, revised the same day after two independent reviews (10 findings, then 10; "Review")
**Status:** Accepted (Jim, 2026-12-14): every decision as recommended, including option (c) (the guard here; the semi-implicit area term in its own note, after the release), the remembered stiffness bound λ̂ that never decays, oscillatory modes flagged but not certified, and the `_stride_ends` round → ceil fix landing first as a separate change. Reviewed twice. Asked for by Jim on 2026-12-14 (writing approved), after E4-ZV failed through the
CLI at its default `Δt`.

**Amends:** ADRs 023 and 024. Both leave "a time-step rule tied to the front's speed and stability" undecided (023
line 273; 024 line 273, "the user's `Δt` is the stride"). On acceptance each gets a one-line pointer here.

**Why a new ADR, not a section in 024.** 024 deferred the rule to "its own note" (024 lines 263–266, 273). The rule
covers 023's motion as much as 024's species, and decision 4 weighs the routes of ADRs 013 and 027. A section inside
024 would hide a decision that several ADRs share.

**Builds on** (*checked* unless marked):
- ADR 023 decision 3 (c): the explicit midpoint rule, `x^{n+1} = xⁿ + Δt·F(x^{n+½})`, whose stability on
  `a' = λa` is `|λ|Δt ≤ 2` (*inferred* there, from [Hairer 1993], not read). Decision 4 there: a material membrane's
  semi-implicit tension is linearized over the length of the half-move its solve drives.
- ADR 024 decisions 2, 3 and 5: the stride's six steps; `w = (D₁ + D₂)/Δt`; the remesh between strides and the pending
  half-move made by forward Euler on the new mesh.
- ADR 015 decision 1 (every move carries the moments); ADR 016 decision 6 (a fresh mesh that tangles on its first move
  is a stop); ADR 026 decisions 1 and 3 (the corner rule and the Akima slide).

## Context

### What exists (*checked* in the source at `d32403f`)

- **The front-step ratio** (`backend/front_step.py` 1–22, 64–89): `r = max_i |d_i|/ds_i` per move, `d_i` a front
  node's displacement after the corner rule and the slide (`moving_partition.py` 1029–1037), `ds_i` its shortest
  front edge. It is computed in `prepare`, before the move (`_prepare_from`, 878–891), and recorded only when `apply`
  succeeds (1076–1079): a failed move's ratio stays in `_prepared_step` and is never logged. Above `ADVISORY = 0.3`
  (`front_step.py` 34–37) the log warns once; nothing else happens. It is an absolute measure: a rigidly translating
  front has a large `r` and no distortion.
- **The moving cell's stride** (`backend/moving_cell.py` 230–394). Step 1 solves `vⁿ` (`solve`, 268–279), passing
  `semi_implicit_dt=length` when the membrane has a tension (277), so for a tension `F` depends on the step. Step 2,
  `half_move` (281–289), checks `degraded()` (285), prepares `D₁` and makes it at once (`make_move`, 291–306, which
  sets `fresh_mesh[0] = False`). Steps 3–4 save the species (`species.save()`, 363, *after* `D₁`'s carry), integrate
  the predictor, solve `v^{n+½}` and prepare `D₂` unmade (362–368). Step 5 integrates the corrector; step 6 makes `D₂`.
- **What a move changes besides the coordinates:** the species' state and mass matrices (`carry`,
  `multi_compartment.py` 1037–1073), the re-measured sizes, `MovingPartition.time` (set in `prepare`, 858),
  `membrane_velocity`, `_growth` (set in `_apply`, read by the 100× limit, 1118–1124), and the run's
  `front_step.record`/`record_capped` (1076–1079). Nothing undoes a whole stride today.
- **Scope:** 2D, one process; MPI refused by name (`moving_cell.py` 127).
- **`Δt`'s default:** `--dt`, else the model's `suggested_dt`, else the smallest output interval (`cli.py` 424–428). A
  SimulationTask's is VCell's `<TimeStep DefaultTime>` (`cli.py` 330; `simtask.py` 183–216); a `.vcml` or a native pair
  sets none (`cli.py` 238–248). What `TimeStep` VCell would write for a T9 model is *not known*: no VCell client writes
  one yet.
- **The strides are not "at most `Δt`"** (an existing bug): `runner._stride_ends` (1017–1026) uses `round`, so a stride
  can be up to 1.5·`Δt`. Measured: `--dt 0.1` with output every 0.25 ran strides of 0.125 (the summary: `dt` 0.125,
  `dt_requested` 0.1, 24 strides to `t = 3`), identical to `--dt 0.125`.
- **The summary's `dt`** is set only after the run returns (`runner.py` 254–258), so a failed run's summary has none.
- **Two misnamed stops** (a separate message fix): the 100× limit, a `MeshQualityError` with no cell inverted, reaches
  the caller as `MeshTangled` through `apply` (1067–1075); `FrontCannotAdvance` says "the front folds or closes on itself"
  (`moving_cell.py` 301–304) whatever the cause.

### E4-ZV through the CLI (measured 2026-12-14)

vcell-core's E4-ZV (`myosin-on-moving-cell.jsonl`, case `e4_zv`), ADR 024's remeshing, `h = 0.1`, output every 0.25,
one process. D131's criteria (vcell-core, *second hand* through the diagnosis brief): speed 0.9 ± 25 % over
`t ∈ [4, 6]`, variation < 5 %, rear peak 15 ± 10 %. `r` is per output interval, from the log; `e` and the dilation
from an instrumented re-run that logged every prepared move (the rows marked †).

| stride | outcome | `r`: first move; later intervals | `e` max | dilation factor per stride | speed `[4, 6]` (var.) | rear peak |
|---|---|---|---|---|---|---|
| 0.25 (default) † | fails at t = 0.625 | 6.85 (D₁), 8.4 (D₂), 14.9 (D₁ to 0.375), 12.5; 30.7 on the failing move | 0.18 → 0.84 | 2.1–2.3 (growing) | — | — |
| 0.125 † (to t = 3) | completes | 3.36; 1.7–2.6 | 0.21 (t = 1.69) | 0.50–0.56 | 0.946 over [2, 3] | 14.3 at t = 3 |
| 0.05 † | completes | 1.32; 0.65–0.86 to t = 6 | 0.059 | 0.57 | 0.941 (0.46 %) | 13.2–13.3 |
| 0.025 | completes | 0.66; 0.33–0.38 | 0.021 (to t = 1.5) | 0.71 | 0.943 (0.38 %) | 13.2–13.4 |
| 0.01 | completes | 0.262; 0.13–0.15 | — | — | 0.943 (0.5 %) | 13.3–13.5 |
| 0.005 | completes | 0.131; 0.067–0.076 | — | — | 0.943 | 13.3–13.5 |

- `e = max over front edges |d_i − d_j| / |x_i − x_j|`, the relative motion of neighbours. The **dilation** is each
  half-move's mean edge stretch minus 1; the factor is the ratio of successive strides' `D₁` dilations, early in the run
  (t < 0.75).
- **The failing move** (`D₁` to 0.625) is the first on the mesh remeshed at `t = 0.5`. Its ratio (30.7) was logged only
  by the instrumented run; the CLI never records it (Context above).
- **Neither `r` nor `e` separates the failure.** `r` = 3.4 and `e` = 0.21 completed; the failed run's first move had
  `e` = 0.18. `r ∝ Δt` holds for the first moves (0.131, 0.262, 0.658, 1.32, 3.36, 6.85), and late in the run up to
  `Δt` = 0.025, but not at 0.05 after `t ≈ 3.6` (0.85 against 0.67 expected).
- **What separates it is the area law's instability** (a measured fit, checked against the law below). The failed run's front dilates
  and contracts uniformly in alternate half-moves (stretch 1.145, 0.785, 1.311, 0.630, 1.716), the dilation growing
  2.1–2.3× per stride; at 0.125 and 0.05 it decays 0.50–0.56× and 0.57× per stride. The explicit midpoint rule's
  amplification on `a' = λa` is `1 + z + z²/2`, `z = λΔt`: with `λ ≈ −11`, `z` = −0.55, −1.4, −2.8 at `Δt` = 0.05,
  0.125, 0.25 give 0.60, 0.58, 2.12, against the measured 0.57, 0.50, 2.1–2.3. So E4-ZV's area mode is unstable for
  `Δt > 2/11 ≈ 0.18`, and `Δt` = 0.25 lies past ADR 023 decision 3's limit. The mesh tangle is the consequence.
- **The midpoint rule measures `z` itself.** For the linear mode, `D₂ − D₁ = Δt(F^{n+½} − Fⁿ) = z·D₁`. From the logged
  dilations: (−0.215 − 0.145)/0.145 = −2.5 at 0.25 (the second review read −2.19 from the same log); −1.31 at 0.125;
  −0.57 at 0.05. So `ẑ` under-reads `z = −2.8` by 10–22 % in the nonlinear regime. The second review fitted
  `λ = ẑ/Δt` = −9.9, −8.8, −10.5, −11.6, −11.2 over the runs (±15 %).
- **Where `λ` comes from** (*checked* in E4-ZV's document, `math.json` of the runs). The front law is
  `trace(v_cyt) + (v0·V0/(A·depth·(1 + trace(m)/m_u)) − kp·(A·depth − V0))·geom.normal`, with `A = region_size(cell)`,
  `v0 = 2.5`, `V0 = π/2`, `kp = 3`, `depth = 0.5`, `m_u = 1`. ZV holds `v_cyt = 0` on the membrane, so the front moves
  at a uniform normal speed `v_p(A)` and `A' = P·v_p` (`P` the perimeter). Its uniform mode has
  `λ = P·dv_p/dA = −P·[kp·depth + v0·V0/(A²·depth·(1 + m̄))]`. With `P` between 2π (the initial disk) and about 7, the
  first term 1.5 and the second about 0.27 (the second review's estimate of `m̄`), `λ ≈ −11` to −12.4, matching the
  fit. The stiff term is the rank-one area penalty `kp(A·depth − V0)`, 85 % of `λ`; not tension, and myosin only weakly.
- At 0.125 the run is stable and close to the finer runs (speed over [2, 3]: 0.946, 0.948, 0.950 at 0.125, 0.05, 0.01).
- Cost (user + sys CPU): 194 s at 0.05 and 331 s at 0.025 to `t = 6`; 1281 s wall at 0.01.

- **A guard without memory cycles** (a toy, not the solver: `y' = −11(y − g(t))` beside a slow non-stiff drift, the
  midpoint rule, the Rayleigh quotient of decision 1, `Δt` requested 0.25 to `t = 6`). Growing back ×2 whenever
  `|ẑ| ≤ 1` returns to 0.25 within a few strides. `ẑ` then reads small, since the stiff mode's share of `D₁` is small
  near equilibrium, until the mode has grown: a burst roughly every 2 time units (2 rejections, 4 shrinks, the
  late deviation from equilibrium 0.0035 against 0.0022). With a remembered bound `λ̂` the toy takes 1 rejection, no
  shrink and no burst, at a mean step of 0.065. The toy also read `ẑ` up to +0.6 where the drift, not the stiff
  mode, changed `F` between the halves. This is the known limit of estimating stiffness from the step's own
  increments [Hairer–Wanner 1996, §IV.2] (second hand, through the second review).

## Decisions

1. **How the step limit is met.**
   - **(a) The guard only:** estimate `z` per stride, remember the stiffness, redo unstable strides (below).
   - **(b) A semi-implicit area term only.** Linearize the front law's `region_size` about `xⁿ` and solve for the
     uniform speed: `A^{n+½} ≈ Aⁿ + (Δt/2)·P·v_p`, so `v_p = g(Aⁿ)/(1 − (Δt/2)·P·g'(Aⁿ))`, a scalar (rank-one)
     correction. ADR 023 decision 4 does the same for a tension through `semi_implicit_dt`.
     - **Cost:** one derivative of the law in `region_size` (symbolic, from the compiled expression) and one scalar
       per half-move; nothing per node (*inferred*).
     - **Order:** a linearly implicit step is first order unless built as a second-order Rosenbrock/W-method, whose
       conditions with this inexact (rank-one) Jacobian are not worked out here. ADR 023/024's second order is then
       open (*inferred*).
     - **Coverage:** only laws that read `region_size`. Other stiff terms (a curvature law, myosin's own feedback,
       a stiff species) stay explicit.
     - **Safety net:** it still needs one, since it bounds only the stiffness it knows about.
   - **(c) Both:** the guard now, as the general safety net; the semi-implicit area term later, in its own note with
     its order analysed and measured. It lifts E4-ZV's step limit at its source.
   - *Recommendation: (c), the guard in this ADR.* (b) alone leaves every other stiff law unguarded, and it changes
     the scheme whose order ADRs 023/024 measured.

2. **The guard.**
   - **The estimate.** At step 4, once `D₂` is prepared (`moving_cell.py` 368) and before the corrector, a signed
     Rayleigh quotient on the front, `ẑ = ⟨D₂ − D₁, D̃₁⟩ / ⟨D̃₁, D̃₁⟩`. `D̃₁` is `D₁` with the front's rigid motion
     (its mean translation and rotation) subtracted. The denominator is floored at `(0.01·ds_min)²` per node, so a cell
     at rest does not read as unstable. For a linear mode `D₂ − D₁ = z·D₁` exactly (the second review,
     `moving_partition.py` 839–874), so `ẑ` estimates `z`, not `z/2`.
     - **The sign is kept.** A positive `ẑ` is growth (unstable physics, or a drift changing `F`, as in the toy) and is
       not a stability failure.
     - `|ẑ_vec|² − ẑ²`, from the vector quotient's part orthogonal to `D̃₁`, is logged as a flag for a complex `λ`.
     - `F^{n+½}` reads `m*` from the predictor, so the species' own stiffness, as felt by the front, is folded into
       `ẑ` (*inferred*).
   - **The memory.** `λ̂ = max over accepted and rejected strides of −ẑ/Δt` (negative `ẑ` only), never decaying. Each
     stride's step is `min(Δt_req, z_target/λ̂)`, taken as equal sub-strides `⌈remaining/step⌉` to the requested stride
     end, so sub-strides land on stride ends. A decaying `λ̂` (half-life a few output intervals) is an alternative;
     the toy shows no need for it.
   - **The rule** (decision 3's thresholds): accept when `ẑ ≥ −z_max`, update `λ̂`. Otherwise reject: restore the
     stride's start and redo it with the step `z_target/λ̂`.
   - **The floor, anchored absolutely:** a stride is stopped by name (decision 6) when a rejection comes at a step
     already at or below `z_target/(4λ̂)`. That means the stiffness keeps rising faster than it is learned. An absolute
     floor of `1e-6·t_final` guarantees termination. No multiple of `Δt_req` is used, so a large output interval
     never stops a run that a smaller `--dt` would run.
   - **The restore list:** the coordinates of every moved mesh; the species' state from before `D₁` (a new snapshot,
     since `species.save()` is taken after `D₁`'s carry); the mass matrices reassembled and the sizes re-measured;
     `fresh_mesh[0]`; `MovingPartition._growth`, `time`, `membrane_velocity` and the `first` array; the balance's
     velocity array, `solved` and its `previous` array; the run's step record (a mark-and-rewind in
     `front_step.record` and `record_capped`).
   - **Hidden solver state** (*checked*): the force balance is a direct LU solve (`discrete.py` 795–796, no initial
     guess). The species' integrators are fresh per integration, but the carried first step `dt` and the step count
     (`multi_compartment.py` 1159–1169, `_first_step` 1458) are state too and are restored. The harmonic extension
     (CG, `rtol` 1e-10) is assembled from the restored mesh; whether it starts from a stored guess is to be checked by
     decision 7's bit-for-bit test.
   - **Across a remesh:** `λ̂` and the current step live in `MovingCellResult` and the runner, so they survive
     `stride_moving_cell`'s re-entry on the new mesh.
   - **A tension:** `vⁿ` depends on the step length (`moving_cell.py` 277), so a redo re-solves it.
   - **The pending half** after a remesh (`moving_cell.py` 348–357) makes that stride two forward-Euler halves,
     `R = (1 + z/2)²`, stable for `z ∈ [−4, 0]`. The stride's `|ẑ| ≤ z_max` lies inside that range unless `ẑ`
     under-reads by more than half; z_max's margin (decision 3) covers the measured 10–22 %. It stays unchecked.
   - **Cost:** an accepted stride costs two dot products. A rejection wastes `D₁` with its carry, the predictor and one
     solve (two with a tension), about two thirds of a stride (*inferred*). With `λ̂` the toy rejects once per run.
     E4-ZV at a requested 0.25 would take three sub-strides of 0.083 per output interval, 72 strides to `t = 6`,
     about 120 s of CPU against 194 s at `Δt` = 0.05 (*inferred* from the stride counts).
   - **The options:** (a) as above; (b) stop by name at `ẑ < −z_max`, suggesting `Δt·z_target/|ẑ|`; (c) no memory
     (the first revision), which the toy shows cycling; (d) the first draft's absolute ratio `r`, which does not
     separate the failure.
   - *Recommendation: (a).*

3. **The thresholds: `z_max = 1.8`, `z_target = 1`, for a real `λ`.**
   - **`z_max = 1.8`:** 10 % inside ADR 023 decision 3's bound of 2, for `ẑ`'s measured under-read (−2.19 to −2.5
     against −2.8).
   - **`z_target = 1`:** its per-stride factor `1 − 1 + ½ = 0.5` is what the 0.125 run had (`ẑ` −1.31), and that run's
     speed is within 0.5 % of `Δt` = 0.01's.
   - **A complex `λ`:** on the imaginary axis `|R(iy)| = √(1 + y⁴/4) > 1` for every `y ≠ 0`, ×2.24 per stride at
     `|z| = 2` and ×1.12 at `|z| = 1`. The explicit midpoint rule is never stable for an oscillatory mode. These
     thresholds assume a real `λ`; the guard cannot certify an oscillatory mode and only flags one (decision 2).
   - **Where `|z| ≤ 1` costs accuracy for nothing:** once a stiff mode has relaxed, its step limit remains (that is the
     explicit method's price). The semi-implicit area term (decision 1 (b)) is the remedy for E4's mode.
   - `r` and `e` stay recorded, and the advisory stays at 0.3, as diagnostics of front resolution.
   - *Recommendation: 1.8 and 1.*

4. **The default `Δt`: unchanged; the guard makes it an upper bound.**
   - A derived default would need `λ`, which the first stride measures.
   - A `.vcml` or native run without `--dt` takes the output interval, as E4-ZV did. A SimulationTask takes VCell's
     `TimeStep`, unknown for a T9 model. Neither fails for the step's sake; E4-ZV runs at about 0.083 for a requested
     0.25.
   - *Recommendation: yes.*

5. **The scope.**
   - **The guard:** the moving cell (ADRs 023/024), where the failure was measured.
   - **Every moving route,** at minimum, gets a stop that names the step, following Jim's principle that a model which
     makes the solver fail is fixed or stopped with a helpful message. A tangle or contact stop reports the failing
     move's `r`, `e` and (where two halves exist) `ẑ`, and suggests a `Δt`:
     - on the moving partition, from the `_prepared_step` a failed `apply` leaves (`step_ratio` with the index map
       is collective already);
     - on the single-domain route, computed in `_half_move` before its inversion check (`discrete.py` 555–612).
   - **Sub-stepping those routes** (the partition's stride, or backward Euler's step) moves the species' step too; a
     later note.
   - *Recommendation: the guard on the moving cell; the helpful stop on every moving route, in the same change.*

6. **Messages and records.**
   - **The named error** (`StepGuardExhausted`, a `MeshQualityError`): "the moving cell 'C' cannot take a stable step
     at t = T: the stride's estimated λΔt was Z at Δt = S, after the stiffness learned so far (λ̂ = L) set it; the
     front law is stiffer here than an explicit step can follow, or the model is unstable."
   - **The summary** has these entered before the run starts, so a failed run has them: `dt_requested`, `z_target`
     and `z_max`. After the run it adds `strides_rejected`, `dt_effective` (the mean stride taken), `dt_smallest`,
     `lambda_hat`, the most negative `ẑ` with its time, and the complex-`λ` flag's largest value.
   - **The log:** a line when `λ̂` first caps the step, giving the effective step, and one per rejection.
   - **Not here:** the two misnamed stops, a separate message fix; the `_stride_ends` rounding (`runner.py` 1023)
     fixed separately and first (`ceil`), since it sets the stride ends the sub-strides land on.
   - *Recommendation: yes.*

7. **Verification.**
   - **E4-ZV at the default `Δt` = 0.25 through the CLI** (`h = 0.1`, to `t = 6`), logging every step taken: it
     completes, meets D131's speed criterion and its < 5 % variation, and shows no periodic burst (the toy's cycle,
     finding 1 of the second review). Not run for this note: it needs the guard.
   - **No change below the limit:** E4-ZV at `Δt` = 0.05 (`ẑ` ≈ −0.57) to `t = 1` gives identical fields and
     coordinates to `main` *after* the `_stride_ends` fix (before it, `main` itself takes other strides for some
     `Δt`), with `strides_rejected = 0` and `λ̂·Δt ≤ z_target`.
   - **Conservation through rejections:** total myosin to 1e-11 relative over a run with rejections forced by a
     lowered `z_max`.
   - **The restore:** a rejected stride redone at the same `Δt` (a test hook) gives the same state as no rejection,
     bit for bit, the step record included; this also tests the hidden-state list.
   - **A tension:** ADR 023's material disk with a rejection forced re-solves `vⁿ` and stays on its area ODE. Its
     own tests run at `Δt` up to 0.1; if their `|ẑ|` exceeds 1 the guard changes them, so `ẑ` is recorded there first.
   - **A fresh mesh:** a rejection on the first stride after a remesh still raises `FrontCannotAdvance` when the redo
     tangles; `λ̂` survives the remesh.
   - **The exhausted guard:** with the floor raised, E4-ZV at 0.25 stops with decision 6's error, its summary carrying
     `dt_requested`.
   - **The helpful stop:** a prescribed front forced to tangle names its step and a `Δt` (decision 5).
   - **Unchanged:** ADR 023's E3 tests (*checked*: `λ` −30.6 and −26.7, 023 line 91; transient `Δt` ≤ 0.0125 and
     `t = 1` at 0.01, 023 lines 254–256, so `|z|` ≤ 0.38), and ADR 024's tests. *Corrected in the implementation
     notes:* the `|z|` ≤ 0.38 bound covers E3's order tests only; ADR 024's tests run E3's front at `Δt = 0.05`, where
     `ẑ ≈ −1.85`, so the guard changes those that run through the runner.
   - *Recommendation: yes.*

## Not decided here

- The semi-implicit area term (decision 1 (b)), its order and its coverage: its own note.
- Sub-stepping the partition's prescribed front and the single-domain route (decision 5).
- An oscillatory (complex) `λ`, which the explicit midpoint rule cannot integrate stably at any step; flagged only.
- What `TimeStep` VCell should write into a moving-cell task.
- The message fix for the two misnamed stops, and the `_stride_ends` fix (decision 6).

## Review

An independent reviewer read the first draft (`a57b8e5`), its cited ADRs and the source at `d32403f`. It confirmed
that nothing runs between `prepare` and `make_move` in `half_move`, and that conservation, the output times and the
default-`Δt` description hold. Each finding below was checked in the source or the logs before it was acted on.

| # | Severity | Finding | Done |
|---|---|---|---|
| 1 | major | With a tension `F` depends on the step (`semi_implicit_dt=length`, `moving_cell.py` 277); re-preparing `D₁` is not enough, `vⁿ` must be re-solved. | Checked. Decision 1: a redo re-solves `vⁿ`; decision 6: a tension test. |
| 2 | major | The restore list was incomplete (species before `D₁`, `fresh_mesh`, the step record, `_growth`, `vⁿ`/`solved`, `time`, `membrane_velocity`). | Checked, each. Decision 1 lists them; decision 6 tests the restore and the fresh mesh. |
| 3 | major | The split count `⌈r/L⌉` was unbounded; `Δt/64` was not anchored; later sub-strides were not re-checked. | Decision 1: the smallest step is `Δt_req/64`, a stop beyond it; each sub-stride has its own `ẑ`. |
| 4 | major | `L = 0.5` rested on a misread log (0.65–0.86 to `t = 6` at 0.05, not "then smaller") and an absolute metric; `r ∝ Δt` fails late. | Checked; re-measured (`e`, the dilation, runs at 0.125). Neither `r` nor `e` separates the failure; the area law's instability does (Context). The guard now uses `ẑ` (decisions 1, 2); the scaling and 0.262 corrected. |
| 5 | major | The 0.25 failure was misdescribed (8.4 was `D₂`; 14.9 was `D₁` to 0.375; the failing move's ratio never recorded); a pending half must not hard-stop. | Checked; corrected, with the failing move's 30.7 from the re-run. Decision 1: the pending half runs unchecked, with a stability argument. |
| 6 | major (policy) | Decision 4's scope left the other routes failing unhelpfully. | Decision 4: a stop that names the step on every moving route; sub-stepping later. |
| 7 | minor | `_stride_ends` rounds, so strides can exceed `Δt`. | Checked and measured (`--dt 0.1` ran 0.125). Context; fixed separately and first (decision 5). |
| 8 | minor | "Bit-identical bundle" cannot hold with added summary keys. | "Identical fields and coordinates" (decisions 5, 6). |
| 9 | minor | The effective step should be stated and the log should say where a stride was split. | Decisions 2, 3, 5: about 0.09 for E4-ZV; `dt_effective`; rejected or shrunk per interval. |
| 10 | minor | Worst-case cost unstated; restarting each stride at the requested `Δt` wastes work; keep `D₂ − D₁` as an option. | Decision 1: the cost; the hint carried forward. `D₂ − D₁` is now the guard's quantity rather than deferred. |


The decision numbers in this first table are the first revision's; after the second review its decisions 1–6 are
2, 3, 4, 5, 6 and 7.

**The second review** read the revision (`94fe8db`), reproduced the alternating dilation (2.14 and 2.30 per stride at
0.25; 0.51–0.57 at 0.125 and 0.05) and the fitted `λ` (−8.8 to −11.6), confirmed `D₂ − D₁ = z·D₁` for a linear mode,
and derived `λ` from the document's front law (now in Context). Its findings:

| # | Severity | Finding | Done |
|---|---|---|---|
| 1 | major | `ẑ` sees the stiff mode only once it has grown; growing ×2 back to the requested step makes a periodic burst. | Reproduced in a toy (Context: a burst every ~2 time units without memory, none with). Decision 2: a remembered `λ̂` caps the step. The CLI run is in decision 7, not run (it needs the guard). |
| 2 | major | Use a signed Rayleigh quotient with the rigid motion removed; flag a complex `λ`. | Decision 2. |
| 3 | major | A complex `λ`: the midpoint rule grows on the imaginary axis at any step. | Decision 3 states it; the guard flags, cannot certify. |
| 4 | minor | `ẑ` under-reads in the nonlinear regime (−2.19 against −2.8). | `z_max = 1.8` (decision 3). |
| 5 | major | A floor of `Δt_req/64` stops runs with a long output interval. | Decision 2: the floor anchored to `λ̂`, plus an absolute `1e-6·t_final`. |
| 6 | minor | The pending forward-Euler half makes the stride `(1 + z/2)²`, stable for `z ∈ [−4, 0]`. | Decision 2, with the under-read margin. |
| 7 | minor | Restore `first` and the velocity; check hidden solver state; keep the hint across a remesh; equal sub-strides to stride ends. | Checked: the LU balance has no guess; the carried integrator step and the step count are state. Decision 2 lists all; `λ̂` in `MovingCellResult`; equal sub-strides. |
| 8 | minor | "No change" holds only after the `_stride_ends` fix. | Decision 7. |
| 9 | minor | Note the species' stiffness in `ẑ`, over-shrinking, the run cost, and check E3's figures. | Decisions 2, 3, 7; E3 checked (`|z|` ≤ 0.38). |
| 10 | major (new option) | A semi-implicit area term would remove the limit at its source. | Decision 1 (b), weighed: (c) both, the term in its own note. |

## References

- **This repository** at `d32403f`: `backend/front_step.py`, `backend/moving_partition.py`, `backend/moving_cell.py`,
  `backend/multi_compartment.py`, `backend/discrete.py`, `backend/cell_force_balance.py`, `runner.py`, `cli.py`,
  `pyvcell_bridge/simtask.py`; ADRs 013–016, 023, 024, 026, 027. The diagnosis's and the re-runs' scripts, logs and
  bundles, and the toy, are in a session scratch directory, not kept.
- **vcell-core**: `conformance/math/myosin-on-moving-cell.jsonl` (case `e4_zv`, read through the runs' `math.json`)
  and decision D131 (the criteria), *second hand* through the diagnosis brief of 2026-12-14.
- **[Hairer 1993]** Hairer E, Nørsett SP, Wanner G. *Solving Ordinary Differential Equations I*, 2nd ed. Springer
  (1993).
  - *Not read here.*
  - *Use:* the stability functions of the explicit midpoint rule (`1 + z + z²/2`) and forward Euler (decisions 2, 3),
    cited as ADR 023 does.
- **[Hairer–Wanner 1996]** Hairer E, Wanner G. *Solving Ordinary Differential Equations II: Stiff and
  Differential-Algebraic Problems*, 2nd ed. Springer (1996), §IV.2.
  - *Cited second hand*, through the second review; not read here.
  - *Use:* stiffness detection from a step's own increments, and its limit (decision 2, Context's toy); Rosenbrock
    and W-methods for decision 1 (b).

## Implementation notes (2026-12-14, branch `feat/030-step-guard`)

Built as decided: `backend/step_guard.py` (the estimate, `StepGuard`, `StepGuardExhausted`), the stride loop in
`backend/moving_cell.py` (`stride_moving_cell`: `save_stride`, `one_stride`, `judged`), the restore pieces
(`MovingPartition.save_state`, `CellSpecies.checkpoint`, `ToleranceControl.save`, `front_step.mark`/`rewind`), the
runner's guard, log and summary, and decision 5's stop (`front_step.record_failed`/`step_advice`,
`moving_cell.cannot_advance`). Tests: `tests/test_step_guard.py`. Only the deviations and what the decisions left
open are listed here.

- **The guard runs in the runner; a direct call of the solver is unguarded unless given one.** Decision 7 expected
  ADR 024's tests unchanged; measured, they are not: E3's front with myosin at `Δt = 0.05` reads `ẑ = −1.85` on its
  first stride (`λ ≈ −37`, as ADR 023 line 135's `λ ≈ −31` suggests), past `z_max`. So `integrate_multi_compartment`
  and `integrate_moving_cell` without `step_guard` run `StepGuard.off` (estimates recorded, nothing capped or
  rejected: bit for bit the stride before this ADR), and `runner.run_model` always passes an active guard. Two ADR 024
  tests that go through the CLI at `Δt = 0.05` assert the requested stride count and now fail
  (`test_the_cli_moves_a_cell_with_its_species`, `test_the_persistent_integrator_is_not_used_on_a_moving_cell`);
  Jim's decision (2026-12-14, as recommended): direct calls stay unguarded by default and the runner always guards;
  the two CLI tests keep `Δt = 0.05` and assert the guarded stride counts and the summary's record of the split
  (5 strides with one rejected and one shrunk; 2 with one rejected).
- **The floor's `λ̂`** (decision 2, "a rejection at a step at or below `z_target/(4λ̂)`"): read as `λ̂₁`, the bound the
  current chain of rejections first learned (reset by an accepted stride). With `λ̂` after the rejection's own update
  the condition can never hold (`λ̂Δt > z_max` then), and with `λ̂` before it, only when the step was already four
  times under the cap. A chain stops after at most about four rejections (*question 2*).
- **Added to the restore list:** the tolerances' running maxima and absolute tolerances (ADR 022: a predictor may
  raise them); the partition's normal, traces, displacements and prepared move. The bit-for-bit test passes with them.
- **`vⁿ` on a redo** is re-solved only when the tension's half-move length changed; without a tension it does not read
  the step, and the restored velocity is reused. An output's velocity is solved over the half of the stride the guard
  will take next.
- **A stride with no species stopped for a remesh before `D₂`** (the degraded check precedes `D₂`, as before) has no
  `ẑ`; its pending half is unchecked, as after any remesh.
- **Decision 5:** `FrontCannotAdvance` (both partition routes) names the failing move's ratio and neighbour strain and
  says a step too large may explain it when the ratio exceeds 0.3; the runner's partition and moving-mesh stops append
  the failing move's (or the run's largest) ratio and a suggested `Δt = Δt_req·0.3/r`. `ẑ` is not in those stops (only
  the moving cell has two halves; its guard logs its own). The `MeshTangled` name of the 100× limit is unchanged
  (decision 6: a separate fix).
- **Records:** the summary's most negative `ẑ` is `z_min`/`z_min_t`, the complex flag `complex_flag_max`; it also has
  `strides_shrunk` (accepted with `ẑ < −z_target`). The log adds one line per output interval (strides taken and their
  size, rejected, shrunk).

**Measured** (h = 0.1, one process):
- E4-ZV through the CLI at its default `Δt` = 0.25 to `t = 6`, on the diagnosis's 12 × 4 box: completes. The first
  stride is rejected (`ẑ = −2.65`, `λ̂ = 10.6`), then 72 strides of 0.0833 (three per output interval, every interval
  logged), none rejected or shrunk, no burst; `λ̂` 10.8 at the end, five remeshes. Speed over [4, 6] 0.9406, interval
  speeds varying 0.45 % (D131: 0.9 ± 25 %, < 5 %); myosin kept to 7e-14; 53 s user CPU (194 s at `Δt` = 0.05 before).
  On a 5 × 4 box the cell reaches the box at `t = 2.33` (contact stop, as expected).
- E4-ZV at `Δt` = 0.05 to `t = 1` through the CLI against `main` (`08268b6`): fields and coordinates identical (largest
  difference 0); `ẑ_min = −0.569`, no rejection, `λ̂Δt = 0.57`.

**After an independent code review** (2026-12-14; no defect in the estimate, the signs, the floor, `next_end`, the
restore list, the tension re-solve or the runner):
- A non-finite front law stops at once by name (`NonFiniteFront`, a `ForceBalanceError` worded `SolveFailed`, with
  the time and place): checked where the partition reads the law (`MovingPartition._check_finite`, before the 2D
  slide, which otherwise failed with an unnamed `ValueError`) and again in `StepGuard.judge` for a NaN or infinite `ẑ`,
  active or off. Before, a NaN `ẑ` could be rejected forever or divide by zero.
- A stop names only its own move: a move made, a given move with no ratio, or a recovering remesh (ALE and the
  partition) clears the failed-move record; a stop with no failed move names the last move made, as such.
- Each move's ratio is recorded with its span: a half-move on the moving partition and the first half on the
  single-domain route, a whole step otherwise. The suggested `Δt` holds a half-move to 0.3 and a whole step to 0.6
  (`front_step.suggested_dt`), and the message says which. `FrontCannotAdvance` names the ratio once; the runner
  adds only the suggested `Δt` to it.
- With a tension, an output's recorded velocity is solved over the half of the stride the guard plans; if that stride
  is rejected the redo re-solves `vⁿ` over a shorter half, and the recorded field keeps the first solve's (documented,
  an `O(Δt)` difference in the semi-implicit term).
