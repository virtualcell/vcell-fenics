# ADR 030 — A time-step guard for the moving cell

**Date:** 2026-12-14, revised the same day after an independent review (10 findings, addressed below)
**Status:** Proposed, reviewed once. Asked for by Jim on 2026-12-14 (writing approved), after E4-ZV failed through the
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
- **What separates it is the area law's instability** (*inferred*, with a measured fit). The failed run's front dilates
  and contracts uniformly in alternate half-moves (stretch 1.145, 0.785, 1.311, 0.630, 1.716), the dilation growing
  2.1–2.3× per stride; at 0.125 and 0.05 it decays 0.50–0.56× and 0.57× per stride. The explicit midpoint rule's
  amplification on `a' = λa` is `1 + z + z²/2`, `z = λΔt`: with `λ ≈ −11`, `z` = −0.55, −1.4, −2.8 at `Δt` = 0.05,
  0.125, 0.25 give 0.60, 0.58, 2.12, against the measured 0.57, 0.50, 2.1–2.3. So E4-ZV's area mode is unstable for
  `Δt > 2/11 ≈ 0.18`, and `Δt` = 0.25 lies past ADR 023 decision 3's limit. The mesh tangle is the consequence.
- **The midpoint rule measures `z` itself.** For the linear mode, `D₂ − D₁ = Δt(F^{n+½} − Fⁿ) = z·D₁`. From the logged
  dilations: (−0.215 − 0.145)/0.145 = −2.5 at 0.25; −1.31 at 0.125; −0.57 at 0.05. Each is close to `z`.
- At 0.125 the run is stable and close to the finer runs (speed over [2, 3]: 0.946, 0.948, 0.950 at 0.125, 0.05, 0.01).
- Cost (user + sys CPU): 194 s at 0.05 and 331 s at 0.025 to `t = 6`; 1281 s wall at 0.01.

## Decisions

1. **The guard: estimate `z` from each stride and keep it in the stable range.**
   - **The estimate.** At step 4, once `D₂` is prepared (`moving_cell.py` 368) and before the corrector:
     `ẑ = max_i |D₂,i − D₁,i| / max(max_i |D₁,i|, 0.01·ds_min)`, nodal norms over the front. The floor stops a cell at
     rest (`D₁ ≈ 0`) from reading as unstable. A steady translation has `D₂ ≈ D₁`, so `ẑ` is small however large `r`
     is. Measured only through the uniform dilation (Context); the nodal form near corners is *inferred*.
   - **Its use** (with `z_max = 2`, `z_target = 1`, decision 2):
     - `|ẑ| ≤ z_target`: accept; the next stride may grow ×2, up to the requested `Δt` (or the stride end it must meet).
     - `z_target < |ẑ| ≤ z_max`: accept (stable); the next stride is `Δt·z_target/|ẑ|`.
     - `|ẑ| > z_max`: **reject**. Restore the stride's start and redo it as `⌈|ẑ|/z_target⌉` sub-strides.
   - **The steps and their limits.** Each sub-stride is a whole stride of ADR 024 decision 2, with its own `ẑ`.
     Sub-strides end inside the requested stride, so output times do not move. The smallest step is `Δt_req/64`,
     counted from the requested `Δt`. A stride that would need less stops with decision 5's error, which also bounds
     the split count. The last accepted step is carried to the next stride as its first try: the hint.
   - **The restore list** for a rejection: the coordinates of every moved mesh; the species' state from *before*
     `D₁` (a new snapshot, since `species.save()` is taken after `D₁`'s carry); the mass matrices reassembled; the
     sizes re-measured; `fresh_mesh[0]` (so a retried first move on a remeshed mesh keeps ADR 016 decision 6's
     `FrontCannotAdvance`); `MovingPartition._growth`, `time` and `membrane_velocity`; `vⁿ` and `solved` (the balance
     holds `v^{n+½}`); and the run's step record, so the undone moves do not stay in the log and `run_maximum`.
     `front_step.record`/`record_capped` gain a mark-and-rewind.
   - **A tension.** `vⁿ` depends on the step length (Context). A redo re-solves `vⁿ` at the sub-stride's half
     length, one more force-balance solve.
   - **The pending half** after a remesh stays ADR 024 decision 5's forward Euler, unchecked. It is mesh motion only,
     with the species already at the stride's end. Its length is half an accepted (sub-)stride, so `|λ|·(Δt/2) ≤ 1`
     lies inside forward Euler's stability region (`|1 + z| ≤ 1` for `−2 ≤ z ≤ 0`, *inferred* for a real `λ`).
     Pending halves are routine (three at `Δt` = 0.05, the review's count, not re-checked here); no stop is added there.
   - **How it composes** (*inferred*; decision 6 tests it): moments are carried by every applied move (ADR 015). A
     rejected stride is restored by array copies, so the totals are those of its start. The midpoint rule keeps its
     order on a variable step. A run with every `|ẑ| ≤ z_target` and no growth needed takes exactly today's path. MPI
     is not reached; elsewhere `ẑ` would be reduced over the ranks.
   - **Cost.** An accepted stride costs nothing extra: `D₁` and `D₂` are already arrays. A rejection wastes `D₁` with
     its carry, the predictor and one solve (two with a tension), about two thirds of a stride (*inferred*). The hint
     limits rejections to the first stride and to abrupt changes in `λ`.
   - **The options:**
     - (a) as above;
     - (b) stop by name when `|ẑ| > z_max`, suggesting `Δt·z_target/|ẑ|`;
     - (c) adapt the next stride only, never reject: one unstable stride's growth (×2 at E4's `z = −2.8`) is accepted;
     - (d) the first draft's check of `D₁`'s absolute ratio before applying it: it needs no rollback, but `r` does not
       separate the failure (Context).
   - *Recommendation: (a).* (b) makes every user of the default re-run; (d) measures the wrong quantity.

2. **The limits: `z_max = 2`, `z_target = 1`.**
   - `z_max = 2` is ADR 023 decision 3's stability bound for real `λ`. Past it the stride amplifies the mode, as E4-ZV
     at 0.25 shows (`ẑ` −2.5, growth 2.1–2.3).
   - `z_target = 1` leaves room for `λ` to change between strides. Its per-stride factor, `1 − 1 + ½ = 0.5`, is what
     the 0.125 run had (`ẑ` −1.31), and that run's speed is within 0.4 % of `Δt` = 0.01's.
   - For E4-ZV, `λ ≈ −11` gives an effective step of about 0.09 under any requested `Δt` ≥ 0.09.
   - `r` and `e` stay recorded, and the advisory stays at 0.3, as diagnostics of front resolution, not of stability.
   - **The options:** `z_target` 0.5 (closer to the exact decay, twice the strides), 1, 1.5.
   - *Recommendation: 2 and 1.*

3. **The default `Δt`: unchanged; the guard makes it an upper bound.**
   - A derived default would need `λ`, which the first stride's `ẑ` measures.
   - The user-facing answer: a `.vcml` or native run without `--dt` takes the output interval, as E4-ZV did. A
     SimulationTask takes VCell's `TimeStep`, whose value for a T9 model is unknown. Under decision 1 neither fails for
     the step's sake; the run takes the effective step (E4-ZV: about 0.09 for a requested 0.25).
   - *Recommendation: yes.*

4. **The scope.**
   - **The guard:** the moving cell (ADRs 023/024), where the failure was measured.
   - **On the other routes** (the prescribed front on the moving partition, ADR 027; the single-domain front, ADR 013),
     at minimum a stop that follows a large step says so. This follows Jim's principle that a model which makes the
     solver fail is fixed or stopped with a helpful message. A tangle or contact stop reports the failing move's
     `r`, `e` and `ẑ` and suggests a `Δt`:
     - on the partition, from the `_prepared_step` a failed `apply` leaves (collective already: `step_ratio` with the
       index map);
     - on the single-domain route, computed in `_half_move` before its inversion check (`discrete.py` 555–612).
   - **Sub-stepping those routes** (the partition's stride, or backward Euler's step on the single-domain route) is
     possible but moves the species' step too; a later note.
   - *Recommendation: the guard on the moving cell; the helpful stop on every moving route, in the same change.*

5. **Messages and records.**
   - **The named error** (`StepGuardExhausted`, a `MeshQualityError`): "the moving cell 'C' cannot take a stable step
     at t = T: the stride's estimated λΔt was Z at Δt = S, the smallest step allowed (the requested D / 64); the front
     law is too stiff here for this h or the model is unstable."
   - **The summary** has these entered before the run starts, so a failed run has them: `dt_requested`, `z_target` and
     `z_max`. After the run it adds `strides_rejected`, `strides_shrunk`, `dt_smallest`, `dt_effective` (the mean
     stride taken) and the largest `ẑ` with its time.
   - **The log:** one line per output interval that rejected or shrank a stride, saying which and the effective step.
   - **"No change" means identical fields and coordinates**, since the summary gains keys.
   - **Not here:** the two misnamed stops, a separate message fix. The `_stride_ends` rounding bug (Context) is fixed
     separately and first (`ceil`, so strides never exceed `Δt`), since it changes which step the guard starts from.
   - *Recommendation: yes.*

6. **Verification.**
   - **E4-ZV at the default `Δt` = 0.25 through the CLI** (`h = 0.1`, to `t = 6`) completes, meets D131's speed
     criterion and records its effective step (about 0.09 expected) and its rejections.
   - **No change below the limit:** E4-ZV at `Δt` = 0.05 (`ẑ` ≈ −0.57) to `t = 1` gives identical fields and
     coordinates to `main`, `strides_rejected = strides_shrunk = 0`.
   - **Conservation through rejections:** total myosin to 1e-11 relative over a run with rejections forced by a
     lowered `z_max`.
   - **The restore:** a rejected stride redone at the same `Δt` (a test hook) gives the same state as no rejection,
     bit for bit, the step record included.
   - **A tension:** the material disk of ADR 023 decision 8, with a rejection forced, re-solves `vⁿ` and stays on its
     area ODE.
   - **A fresh mesh:** a rejection on the first stride after a remesh still raises `FrontCannotAdvance` when the redo
     tangles.
   - **The exhausted guard:** with the smallest step raised to the requested `Δt`, E4-ZV at 0.25 stops with decision
     5's error, its summary carrying `dt_requested`.
   - **The helpful stop:** a prescribed front forced to tangle names its step and a `Δt` (decision 4).
   - **Unchanged:** ADR 023's E3 tests (`λ ≈ −31`, `Δt` ≤ 0.0125, so `|z|` ≤ 0.39) and ADR 024's tests.
   - *Recommendation: yes.*

## Not decided here

- Sub-stepping the partition's prescribed front and the single-domain route (decision 4).
- A complex `λ` (an oscillatory mode), where `z_max = 2` is not the midpoint rule's bound; none has been measured.
- What `TimeStep` VCell should write into a moving-cell task.
- The message fix for the two misnamed stops, and the `_stride_ends` fix (decision 5).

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

## References

- **This repository** at `d32403f`: `backend/front_step.py`, `backend/moving_partition.py`, `backend/moving_cell.py`,
  `backend/multi_compartment.py`, `backend/discrete.py`, `runner.py`, `cli.py`, `pyvcell_bridge/simtask.py`; ADRs
  013–016, 023, 024, 026, 027. The diagnosis's and the re-run's scripts, logs and bundles are in a session scratch
  directory, not kept.
- **vcell-core**: `conformance/math/myosin-on-moving-cell.jsonl` (case `e4_zv`) and decision D131 (the criteria),
  *second hand* through the diagnosis brief of 2026-12-14; not read here.
- **[Hairer 1993]** Hairer E, Nørsett SP, Wanner G. *Solving Ordinary Differential Equations I*, 2nd ed. Springer
  (1993).
  - *Not read here.*
  - *Use:* the explicit midpoint rule's stability function `1 + z + z²/2` and forward Euler's (decisions 1, 2),
    cited as ADR 023 does.
