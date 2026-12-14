# ADR 030 — A time-step guard for the moving cell

**Date:** 2026-12-14
**Status:** Proposed. Asked for by Jim on 2026-12-14 (writing approved), after E4-ZV failed through the CLI at its
default `Δt`. Not yet reviewed.

**Amends:** ADR 023 and ADR 024, which both leave "a time-step rule tied to the front's speed and stability" undecided
(023 "Not decided here", line 273; 024 "Not decided here", line 273: "the user's `Δt` is the stride"). On acceptance
each gets a one-line pointer here.

**Why a new ADR, not an amendment section in 024.** 024 deferred the rear edge and its "time-step rule" to "its own
note" (024 lines 263–266, 273); the rule touches 023's motion as much as 024's species, and decision 4 below weighs
the routes of ADRs 013/014/027 too. An amendment section inside 024 would hide a decision that three ADRs share.

**Builds on** (*checked* unless marked):
- ADR 023 decision 3 (c): the explicit midpoint rule, two solves per stride, `x^{n+1} = xⁿ + Δt·F(x^{n+½})`; its
  stability on `a' = λa` is `|λ|Δt ≤ 2` (*inferred* there).
- ADR 024 decisions 2, 3 and 5: the stride's six steps; the species' mesh velocity `w = (D₁ + D₂)/Δt`; a remesh
  between strides and a pending half-move made by forward Euler on the new mesh.
- ADR 015 decision 1: every move carries each species' nodal moments, whatever the move.
- ADR 016 decision 6: a freshly remeshed mesh that tangles on its first move is a stop (`FrontCannotAdvance`).
- ADR 026 decisions 1 and 3: a normal-law front moves by the entropy corner rule (a corner node up to 4× its
  neighbours' speed) and an Akima slide; the capped node "counts in the geometric step ratio … reported, not
  prevented" (026 lines 185–189).

## Context

### What exists (*checked* in the source at `d32403f`)

- **The front-step ratio** (`backend/front_step.py` 1–22, 64–89): for one move, `r = max_i |d_i| / ds_i`, `d_i` a
  front node's displacement (after the corner rule and the slide, `moving_partition.py` 1029–1037) and `ds_i` its
  shortest front edge before the move. It is computed in `MovingPartition.prepare`, **before** the move is made
  (`_prepare_from`, `moving_partition.py` 878–891), and recorded only when `apply` makes it (1076–1079). It is
  reported, not acted on: above `ADVISORY = 0.3` (`front_step.py` 34–37) the log warns once and the summary adds
  `front_step_ratio_note` ("a smaller Δt is advised"). The module cites the rear-edge spike (`spike/rear_edge`
  NOTE item 2, *second hand* through that docstring): E4-ZS tangled at `r ≈ 0.39–0.44` and completed at `r ≈ 0.20`.
- **The moving cell's stride** (`backend/moving_cell.py` 230–394): step 2 prepares and at once makes `D₁`
  (`half_move`, 281–289; 352); steps 3–5 integrate the predictor, solve `v^{n+½}` and prepare `D₂` unmade
  (362–368); step 6 makes `D₂` (371–377). `D₁ = (Δt/2)·F(xⁿ)` with `F` solved before the length is chosen, so
  its ratio scales with `Δt` (exactly for a material membrane without tension, up to the corner rule and the
  slide otherwise; *inferred*).
- **Undoing a move:** `apply` restores the coordinates when a move tangles and raises `MeshTangled`
  (`moving_partition.py` 1055–1075); `carry` drops the moments it took (`multi_compartment.py` 1037–1050). Nothing
  undoes a whole stride today.
- **Scope:** the moving cell is 2D and one process; MPI is refused by name (`moving_cell.py` 127).
- **`Δt`'s default:** the CLI takes `--dt`, else the model's `suggested_dt`, else the smallest output interval
  (`cli.py` 424–428). A SimulationTask's `suggested_dt` is VCell's `<TimeStep DefaultTime>` (`cli.py` 330,
  `pyvcell_bridge/simtask.py` 183–216); a `.vcml` sets none (`cli.py` 238–248) and neither does a native pair.
  Which `TimeStep` VCell writes into a task for a moving-cell (T9) model is *not known* here: no VCell client
  produces one yet. The runner divides each output interval into strides of at most `Δt` (`runner.py`
  1017–1026).
- **The summary's `dt`** is set only after the run returns (`runner.py` 254–258); a failed run's summary has the
  ratio but no `dt` (317–330).
- **Two misnamed stops** (a separate message fix, mentioned only): the 100× cell-size-growth hard limit
  (`moving_partition.py` 1118–1124, a `MeshQualityError` with no cell inverted) reaches the caller as `MeshTangled`
  through `apply` (1067–1075); and `FrontCannotAdvance` says "the front folds or closes on itself" (`moving_cell.py`
  301–304) when the cause may be a step many times the node spacing.

### E4-ZV through the CLI (measured 2026-12-14)

vcell-core's E4-ZV (`myosin-on-moving-cell.jsonl`, case `e4_zv`, the initial gradient `g = 1` of vcell-core D130),
ADR 024's remeshing, `h = 0.1`, to `t = 6`, output every 0.25, one process. D131's criteria (vcell-core, *second
hand* through the diagnosis brief): speed 0.9 ± 25 % over `t ∈ [4, 6]`, its variation < 5 %, rear peak 15 ± 10 %.

| `Δt` | outcome | largest ratio (at) | remeshes | speed `[4, 6]` (variation) | rear peak `m` |
|---|---|---|---|---|---|
| 0.25 (the default) | **fails at t = 0.625** | 8.4 (first stride), 14.9 (t = 0.375) | 1 | — | — |
| 0.05 | completes | 1.32 (first move, t = 0.025) | 5 | 0.941 (0.5 %) | 13.2–13.3 |
| 0.025 | completes | 0.66 (first move, t = 0.0125) | 5 | 0.943 (0.4 %) | 13.2–13.4 |
| 0.01 | completes | 0.25 (first move) | 5 | 0.943 (0.5 %) | 13.3–13.5 |
| 0.005 | completes | — | 5 | 0.943 | 13.3–13.5 |

- The `Δt = 0.25` error: "the moving membrane 'cell_ec_membrane' cannot advance at t = 0.625: a freshly remeshed
  mesh tangled on its first move, so the front folds or closes on itself there (vcell-fenics ADR 016 decision 6).
  the moving partition at t = 0.625: 47 cell(s) inverted or collapsed (smallest oriented volume -0.000514)". The
  log advised a smaller `Δt` at `t = 0.25`; the run went on.
- At `Δt = 0.01` the ratio was largest in the first move (0.25 at `h = 0.1`; 0.46 at `h = 0.05`) and 0.135–0.137
  over `t ∈ [5.5, 6]`. So the front's `|F|/ds` is about 50 at the start and 27 late (*inferred*: `r/(Δt/2)`).
- Cost at `Δt = 0.01`: 1281 s wall, one process.
- The `Δt = 0.05` and `0.025` rows were run for this note (2026-12-14, the same CLI and document, two runs side by
  side, one process each): 194 s and 331 s of CPU (user + sys). Each warned once (the advisory) and went on; both meet
  D131's speed criterion, and their speeds agree with `Δt = 0.01` to 0.2 %. So on E4-ZV the run survives a largest
  ratio of 1.32 (in its first move, then smaller) and fails at 8.4–14.9; the threshold lies between, unmeasured.

## Decisions

1. **What the guard does when a half-move's ratio exceeds the limit `L`.**
   - **(a) Subdivide the stride.** Check `D₁`'s ratio after `prepare`, before `apply` (nothing to undo). Above `L`,
     split the stride into `n = ⌈r₁/L⌉` sub-strides (`D₁`'s ratio ∝ `Δt`, Context) and re-prepare `D₁` at the
     sub-stride's length. Check `D₂`'s ratio after it is prepared; above `L`, restore the stride's start (the
     coordinates of every moved mesh, the species' state vector, the mass matrices reassembled, the sizes
     re-measured) and retry it as two halves. After `k = 6` levels of halving (`Δt/64`) the stride stops with
     (b)'s error. The next stride starts again from the requested `Δt`.
   - **(b) Stop with a named error** at the first half-move above `L`: the membrane, the time, the node's position,
     the ratio and a suggested `Δt ≤ Δt·L/r`.
   - **(c) Choose `Δt` adaptively throughout** from the last ratio (grow and shrink, capped at the requested `Δt`).
   - **How (a) composes** (*inferred*, each to be tested by decision 6):
     - *ADR 024's stride:* each sub-stride is a whole stride of decision 2, two solves and 1.5 integrations, with
       `w = (D₁ + D₂)/Δt_sub`; the explicit midpoint rule on a variable step keeps its second order.
     - *Conservation:* every applied move carries the moments (ADR 015) whatever its length; a rejected `D₁` was
       never applied; a rejected stride is restored by copying arrays, so the totals are those of the stride's
       start, to round-off.
     - *Remeshing:* `degraded()` is checked before each half-move as now; a sub-stride left pending carries its own
       `(t_end, half)`; the forward-Euler pending half on the new mesh is checked too and, above `L`, stops with
       (b)'s error (it cannot be split without changing ADR 024 decision 5).
     - *Outputs:* sub-stride ends lie inside a requested stride, so the output times do not move; the output's
       solve still serves the next stride's step 1 (for a material membrane with a tension it is re-solved at the
       sub-stride's length, ADR 023 decision 4).
     - *MPI:* not reached (the moving cell is serial). A guard on an MPI route would need the ratio reduced over
       the ranks before the decision; `front_step.record` already reduces it (`front_step.py` 157–169).
     - *Bit-identity:* a run whose ratios stay below `L` takes exactly today's path.
   - **Against (b):** the default `Δt` stops E4-ZV in its first stride; every user of the CLI or of a task without
     a `TimeStep` would have to re-run. **Against (c):** it changes every run's steps, so no run is bit-identical
     to today's, and it needs a controller (growth factor, memory) for little gain over (a), whose rejected `D₁`
     costs one harmonic extension, small beside a stride's two force-balance solves.
   - **What the guard is not:** a stability or accuracy control. It bounds how far the front moves per half-move
     against its own spacing; it does not bound `|λ|Δt` for the area law (ADR 023 decision 3) nor the stagger's
     error. The midpoint rule's `D₂ − D₁ = Δt(F^{n+½} − Fⁿ)` is a free local error estimate, a later option (Not
     decided here).
   - *Recommendation: (a).*

2. **The limit `L`.**
   - **The geometric bound** (*inferred*): two neighbouring nodes moving toward each other each by half their
     spacing meet, so `r < 0.5` keeps a front segment from reversing in one move; a node moving more than its
     spacing can cross a neighbour whatever the others do. The harmonic extension spreads the move into the mesh,
     so the interior can survive larger `r` once (the `Δt = 0.25` run survived 14.9 and failed after the remesh).
   - **The measurements:** E4-ZS tangled at 0.39–0.44 before ADR 026 (second hand, Context); E4-ZV completes with
     `r ≤ 0.25` (`h = 0.1`) and 0.46 (`h = 0.05`); E4-ZV
     also completes with 0.66 and 1.32 (`Δt` = 0.025, 0.05; Context), each meeting D131's speed criterion; it fails
     after 8.4 and 14.9. So `L = 1` would have run E4-ZV; `L = 0.5` costs it about twice the strides (*inferred*:
     the ratio ∝ `Δt`), with no measured gain in the speed (0.941–0.943 at every completed `Δt`).
   - **The options:** 0.3 (today's advisory), 0.5, 1.
   - *Recommendation: 0.5,* the geometric bound, below which no front segment can reverse in one move; 1 rests on the
     harmonic extension's slack, measured on one model only. The 2× cost on E4-ZV is the price; Jim to confirm. The advisory stays at 0.3 as the log's early warning.

3. **The default `Δt`.**
   - **(a) Unchanged** (the output interval, or the task's `TimeStep`), with decision 1 making it an upper bound:
     the first stride's `D₁` check computes exactly the step a derived default would (`Δt ≤ 2L·ds/|F|`, *inferred*).
   - **(b) A moving-cell default from `h` and a front speed** estimated before the run: it needs the first solve,
     which (a) makes anyway.
   - **The user-facing answer** (*inferred* from Context): a `.vcml` or native run that omits `--dt` takes the
     output interval, as E4-ZV did; a SimulationTask takes VCell's `TimeStep`, whose value for a T9 model is not
     known until VCell writes one. Under (a) neither fails for the step's sake.
   - *Recommendation: (a).*

4. **The scope.**
   - **(a) The moving cell only** (ADRs 023/024), where it was measured.
   - **(b) Also the prescribed front on the moving partition** (ADR 027 decision 1, `multi_compartment.py`
     1234–1305): the same `prepare`/`apply` split, so the same code serves; but it runs under MPI, where the
     decision must be collective, and no prescribed-front failure has been traced to the step.
   - **(c) Also the single-domain ALE front** (ADR 013, `discrete._MeshMotion`): its move is a whole step, its
     ratio about twice the partition's for the same `Δt` (`front_step.py` 12–14), and it has no stride to split.
   - *Recommendation: (a), written so that (b) is a later, small change.* The other routes keep the advisory.

5. **Messages and records.**
   - **The named error** (the guard exhausted, or a pending half above `L`): "the moving membrane 'M' cannot keep
     its front step below L: the half-move to t = T moves a node at (x, y) by R× its local node spacing even at
     Δt = S (k halvings of the requested D); re-run with a smaller --dt or a coarser h" (`FrontStepTooLarge`, a
     `MeshQualityError`).
   - **The summary:** `dt_requested` and `front_step_limit` entered before the run starts (so a failed run has
     them), plus `substrides` (how many strides were split), `dt_smallest` (the shortest sub-stride taken) and the
     times of the first and last split. The log gives one line per output interval in which a stride was split.
   - **Out of scope here:** the 100× limit wrapped as `MeshTangled`, and `FrontCannotAdvance`'s "folds or closes"
     when the ratio was above `L` — a separate message fix (Context).
   - *Recommendation: yes.*

6. **Verification.**
   - **E4-ZV at `Δt = 0.25` through the CLI** (`h = 0.1`, to `t = 6`) completes and meets D131's speed criterion
     (0.9 ± 25 % over `[4, 6]`, variation < 5 %); its rear peak is recorded.
   - **No change below the limit:** a short moving-cell run at a `Δt` whose ratios stay below `L` gives the same
     bundle as `main`, bit for bit, and records `substrides = 0`.
   - **Conservation through splits:** total myosin to 1e-11 relative over a run that splits strides (both by `D₁`
     and by a rejected `D₂`, the latter forced by a lowered `L`), as ADR 024 decision 7.
   - **The exhausted guard:** with `k` lowered to 0, the run stops with decision 5's error, its summary carrying
     `dt_requested`.
   - **Unchanged:** ADR 023's E3 order tests and ADR 024's tests, at their own `Δt` (below `L`).
   - *Recommendation: yes.*

## Not decided here

- An accuracy control from `D₂ − D₁` (decision 1), and a stability bound for the area law (ADR 023 decision 3).
- The guard on the prescribed-front and single-domain routes (decision 4 (b), (c)), and under MPI.
- What `TimeStep` VCell should write into a moving-cell task.
- The message fix for the two misnamed stops (Context).

## References

- **This repository** at `d32403f`: `backend/front_step.py`, `backend/moving_partition.py`,
  `backend/moving_cell.py`, `backend/multi_compartment.py`, `backend/discrete.py`, `runner.py`, `cli.py`,
  `pyvcell_bridge/simtask.py`; ADRs 013–016, 023, 024, 026, 027. The diagnosis's scripts, logs and bundles are in
  a session scratch directory, not kept.
- **vcell-core**: `conformance/math/myosin-on-moving-cell.jsonl` (case `e4_zv`), decisions D130 (the initial
  gradient) and D131 (the criteria) — *second hand*, through the diagnosis brief of 2026-12-14; not read here.
- No published work is drawn on beyond what ADRs 023 and 024 cite (the explicit midpoint rule, [Hairer 1993], not
  read).
