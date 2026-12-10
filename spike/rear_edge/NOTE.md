# Spike: E4's rear edge — the model's or the scheme's? (2026-12-10, not for merge)

**Question** (ADR 024, Context "The rear edge" and Not decided here): E4-ZS tangles at its rear edge at
t ≈ 0.5–0.6 and E4-ZV touched itself at t ≈ 2.4–2.8 in the ADR 024 spike. Is that the **model** (the continuum problem
forms a corner or cusp in finite time) or the **scheme** (the time stepping, or the front's spatial discretization)?

**Remedies 1–4 accepted as recommended (Jim, 2026-12-10).**

**Revised 2026-12-10 after an independent review** (12 findings; "Review" at the end). The first version's verdict,
"the model's, not the time step's", overstated what was shown. The revised verdict is below.

**Code:** `main` at `282ecec` (stage 5b merged, ADR 024 scheme (b)). **Harness** (`spike/rear_edge/`):
- `run.py` runs vcell-core's own E4 document (`conformance/math/myosin-on-moving-cell.jsonl`) on the unit disk through
  `integrate_multi_compartment` **without remeshing**, recording each stride's shape (the turning angle at each
  membrane node, its sign alternation over 13 nodes, concave nodes), `m`, and the largest front displacement per
  half-move over the node's shorter adjacent segment (`cfl`). It replaces `MovingPartition.prepare` by a copy that is
  bit-identical to main's when its options are off (checked: a ZS run's area and turning angles agree exactly), with
  options `--tension γ` (a curvature-flow term `−γ κ n` in the front's velocity), `--wide-normal` (the front's normal
  from `p[i+2] − p[i−2]` instead of the area-weighted facet normal, which on a polygon is the perpendicular of
  `p[i+1] − p[i−1]`) and `--no-slide`;
- `modes.py` measures the linear decay rate of boundary shape modes of ZS's free edge with `m` frozen;
- `runcli.py` runs through the CLI, with the runner's remeshing, in a 12 × 4 box.

## Verdict

**Not the time step. The two cases differ:**
- **ZV's zigzag is the front's spatial discretization** (the wavelength *measured*, the reading *inferred*), set off by
  a rear event whose timing converges.
  Its onset does not move earlier as the front refines (t = 1.64–1.80 over front node spacings 0.092 to 0.038), but
  its wavelength does: it alternates node to node at every resolution, including a front 2.2 times finer than at
  h = 0.1, over an arc of 0.8–0.95. A continuum corner would appear as one kink, not as an alternation over an arc.
  The front law offers nothing to damp it: with `m` frozen and `v = 0` at the edge, every shape mode is neutral
  (item 5, *inferred*). So the zigzag is a neutral odd–even mode of the node-wise front update that grows once the
  rear flattens and retracts (*inferred*). The model is implicated only in that it has no term to damp it.
- **ZS's notch is undetermined between the model and the discretization.** It is a localized feature, one or two
  nodes at its tip, whose onset (t = 0.44–0.45) does not depend on Δt or `h` and whose angle converges in Δt at fixed
  `h` to a non-zero value. That is consistent with a continuum corner. The paper reports concavities that grow by
  positive feedback (ADR 019 decision 4, [Nickaeen 2017] pp. 9 ff., per ADR 019's review). The tip's behaviour
  under `h` is not monotone, so a continuum cusp is not shown. ZS's runs end on a geometric step limit at the tip
  (item 2), not on the notch itself.

What would settle ZS is in "Open".

1. **ZS's notch forms at the same time at every Δt and h, and its angle converges in Δt at fixed h to a non-zero
   value** (*measured*). The rear's largest turning angle first passes 0.25 rad at t = 0.440–0.450 in every run: Δt = 0.02,
   0.01, 0.005 and 0.0025 at h = 0.1; h = 0.15, 0.1 and 0.075 at Δt = 0.005; and h = 0.15 at Δt = 0.05. At t = 0.5 it is 1.58 (Δt 0.01), 1.46 (0.005) and 1.39
   (0.0025); at t = 0.7, 1.72 and 1.66 for the last two: **two digits**, falling with Δt toward a non-zero limit
   (area, centroid and `max m` agree to three digits). Across h at Δt = 0.005 the angle at t ≈ 0.52 is 2.1, 1.6 and
   2.85 rad for h = 0.15, 0.1 and 0.075: **not monotone**, so the tip's sharpening with `h` is not shown; the tip is
   one to two nodes wide at each `h`.
2. **ZS's Δt-dependent failures are a geometric step limit on the mesh's motion near the notch** (*measured*). The run
   fails at Δt = 0.02 (t = 0.50) and 0.01 (t = 0.52) and completes at 0.005 and 0.0025, though both failing steps are
   inside the free edge's linear step limit (item 6). The largest front displacement per half-move, over the node's
   shorter adjacent segment, is 0.39–0.44 at Δt = 0.01 as the notch sharpens (t = 0.46–0.52), and 0.20–0.21 at
   Δt = 0.005; the failure is cells next to the tip inverting ("cells inverted or collapsed"). So there **is** a
   CFL-type condition, `Δt |v| / ds ≲ 0.4` near a sharp tip, with ds the front's local node spacing; it ends the run
   before the notch is resolved, and the runner's remeshing would not lift it (the tip stays one node wide).
3. **ZV's rear zigzag begins at about the same time at every h and over a region of similar size, but is node-to-node
   inside it at every resolution** (*measured*). Its onset (the largest turning angle passing 0.3 rad) is at
   t = 1.65, 1.64, 1.74 and 1.80 for h = 0.1, 0.075, 0.05 and 0.035, and four or more sign flips in 13
   nodes at t = 1.84, 1.91, 1.92 and 1.87: converging, not moving earlier as `h` shrinks (the review read
   an earlier onset from the turning angle at t = 2.0, 0.59, 1.06, 1.14, which measures growth after onset). At
   t = 2.4 the rear's nodes with |turn| > 0.15 span an arc of 0.954, 0.941 and 0.937 (h = 0.1, 0.075, 0.05), and the
   turning angle alternates in sign at 13 of 15, 11 of 14 and 18 of 22 rear nodes; at h = 0.035 (front node spacing
   0.038 at the rear, 2.2 times finer than h = 0.1's 0.083) it alternates at 26 of 34 rear nodes over an arc of 0.80.
   The extent holds as the front refines while the wavelength stays at two node spacings. ZV's large-scale motion converges
   in `h` and Δt (centroid at t = 1.6: 1.025, 1.046, 1.026 for h = 0.1, 0.075, 0.05; three digits across
   Δt = 0.02, 0.01, 0.005 at h = 0.1). **Caveat:** the front's node spacing at the rear barely follows `h` (mean
   0.083, 0.092 and 0.062 at h = 0.1, 0.075 and 0.05; the slide keeps the initial loop's arc fractions while the
   perimeter grows), so the front's refinement is weaker than the `h` values suggest between h = 0.1 and 0.075. The
   h = 0.035 run (spacing 0.038) is the one that refines the front by more than a factor of two.
4. **The front's normal is not the source** (*measured*): replacing the area-weighted facet normal with the
   perpendicular of `p[i+2] − p[i−2]` (h = 0.075, Δt = 0.01) leaves the onset at t = 1.65 and the zigzag in place
   (turn 1.52 at t = 2.4 against 1.22; 8 sign flips against 11). Whether the slide feeds it is **not determined**: a run
   without the slide tangles at t = 1.64, before the onset, as the unredistributed nodes bunch. The harmonic extension
   only carries the front's displacement into the bulk and cannot feed the front's shape.
5. **With `m` frozen, the free edge's v-driven shape response is restoring on the initial disk** (*measured*,
   `modes.py`), and ZV's front law is neutral (*inferred*, below). For ZS's free edge, a normal perturbation of the
   boundary nodes changes the solved `v·n` by `λ_k` times the perturbation, with `λ_k` negative at every wavelength and
   converged in `h` (`m ≡ 1`: −3.6 at k = 2, −9.5 to −9.7 at the shortest; it scales with `m`, −9.4 per unit of `m`
   for a zigzag localized at the rear). This covers only the part of ZS's front velocity that comes through
   `trace(v)`, on the initial disk, and only the normal component: it omits the front's own `g(A) n` term (which
   adds nothing at first order for k ≥ 1, since it reads only the area and the normal) and the tangential velocity's
   contribution `v_t ∂_s δ`. For **ZV**, `v = 0` at the edge and the front's normal speed reads only the area and
   `trace(m)`; with `m` frozen and carried by the nodes, a normal perturbation changes it only through the area, so
   every mode k ≥ 1 is neutral (*inferred* from the front law, not run): ADR 019 decision 4's "no shape restoring
   force" holds for ZV. Its statement that "a front moving at a uniform normal speed forms corners" (ADR 019 decision
   4) is not tested here, and ZV's retracting, indented rear is that situation (*inferred*). So the first version's
   claim that ADR 019 decision 4 "is wrong for fixed m" is withdrawn except for this narrow result: **on ZS's free
   edge, with `m` frozen, the v-driven normal response on the initial disk decays.**
6. **The free edge's linear step limit** (*measured* decay rate, its consequence *inferred*). The explicit midpoint
   rule is stable on a real negative rate while `|λ| Δt ≤ 2`, which with item 5's rates gives
   `Δt ≤ 2η/(β m_edge) ≈ 0.2/m_edge` for E4's η = 0.5, β = 5, where `m_edge` is the largest `m` on the free edge. It
   is a linearization about the initial disk with `m` frozen, so a guide, not a bound; it does not depend on `h`.
   With `m_edge` ≤ 6 in ZS before the notch, Δt ≲ 0.033; every ZS run here was inside it, including the two that
   failed (item 2). The paper uses backward Euler (vcell-core spec, "The paper's numerics", line 57), which has no
   such limit.
7. **A curvature-flow term removes ZV's zigzag at h = 0.1 and at h = 0.05; ZS's notch needs more.** At h = 0.05,
   γ = 0.02 is still enough: the largest turning angle stays at 0.20–0.26 rad with 2 sign flips to t = 2.7.
   `−γ κ n` added to the front's velocity with γ = 0.02 (length²/time) brings ZV's largest turning angle to 0.27–0.34
   rad (against 1.1–1.2) with 2 sign flips (against 11), and changes the motion slightly: at t = 2.7 the centroid is
   2.053 against 2.064, the cell-wide maximum of `m` 17.55 against 17.18; through the CLI the speed is unchanged to
   two digits (0.945–0.952) and the cell-wide maximum of `m` at t = 4 is 14.5 against 13.4. ZS's notch angle at t = 0.7
   is 1.55 with γ = 0.02 and 1.21 with γ = 0.1, against 1.66: reduced, not removed; its rear still inverts into a V.
   **γ is a kinematic coefficient, not a line tension.** Added to the front's velocity, `−γ κ n` is curvature flow:
   γ has units of length²/time, a tension divided by a friction. A physical membrane tension enters the force balance
   as a traction (ADR 019 decision 4 (i)), where it competes with the active stress `β m`. For scale: γ = 0.02 is
   1/50 of the diffusivity D = 1, and the curvature-flow rate at the zigzag's wavelength (2 ds ≈ 0.17),
   `γ (2π/0.17)² ≈ 27`, is comparable to the v-driven rate `β m_edge / η ≈ 10 m_edge`; at the cell's scale
   (k = 2, radius 1) it is 0.08. So γ = 0.02 acts on the grid-scale zigzag and hardly on the cell's shape, which is
   why it removes the one and leaves the motion nearly unchanged; that is also why it would be a regularization at a
   chosen scale unless its value comes from the model.

The ADR 024 spike's earlier ZV readings (self-contact at t ≈ 2.4–2.8 for c ≥ 0.13, none to t = 3 at c = 0.025) came
from the prototype; on `main` ZV's trajectory does not depend on Δt (item 3) and its no-remesh runs stop on the mesh's
distortion limit at t ≈ 2.76, where the front also reaches the 5 × 4 box's end.

## Open: what would settle ZS's notch (and confirm ZV's reading)

- **ZV, a damping that is not smoothing:** a front update that damps the odd–even mode without changing the
  continuum front law. Candidates are an upwind or entropy-satisfying normal (the retracting rear's characteristics
  converge) and a staggered or edge-based front velocity. If ZV then runs through t = 4.4 without a γ term, the
  reading above is confirmed. Grid-scale smoothing of the velocity is excluded (Jim, 2026-11-19).
- **ZS, a front refined independently of `h`:** refine the front's node spacing at the tip twice at fixed bulk `h`
  (with remeshing that keeps the tip's cells shaped) and see whether the tip's angle converges (a continuum corner) or
  keeps sharpening (a cusp). The geometric step limit (item 2) has to be respected, so Δt falls with the spacing.
- **ZS, a front method that admits corners** (a level-set or entropy-satisfying update), compared with this one at
  the notch.
- **The paper's own figures** for ZS's early rear (its concavities, [Nickaeen 2017] pp. 9 ff.) against this spike's
  heart shape at t ≈ 0.45–0.7.

## Runs

No remesh (`run.py`), unit disk in a 5 × 4 box. "Turn" is the largest turning angle at a membrane node (rad; the
initial polygon gives ≈ 0.11–0.14). "Peak m" is the cell-wide maximum of `m`.

| Case | h | Δt | c = Δt/h | γ / option | Outcome | t | Rear at the end |
|---|---|---|---|---|---|---|---|
| ZS | 0.15 | 0.05 | 0.33 | – | cells inverted | 0.45 | notch forming (turn 0.43) |
| ZS | 0.1 | 0.02 | 0.2 | – | cells inverted | 0.50 | notch, one-node tip (turn 1.98) |
| ZS | 0.1 | 0.01 | 0.1 | – | cells inverted | 0.52 | notch (turn 2.23); `cfl` 0.39–0.44 |
| ZS | 0.1 | 0.005 | 0.05 | – | completed | 0.70 | notch since t ≈ 0.44 (turn 1.72); `cfl` 0.20–0.21 |
| ZS | 0.1 | 0.0025 | 0.025 | – | completed | 0.70 | as Δt = 0.005 to two digits (turn 1.66) |
| ZS | 0.15 | 0.005 | 0.033 | – | distortion > 100× | 0.545 | notch (turn 2.27) |
| ZS | 0.075 | 0.005 | 0.067 | – | front contact | 0.52 | notch tip folding (turn 2.85) |
| ZS | 0.1 | 0.0025 | 0.025 | γ 0.02 | completed | 0.70 | notch (turn 1.55) |
| ZS | 0.075 | 0.0025 | 0.033 | γ 0.02 | distortion > 100× | 0.58 | notch (turn 2.38) |
| ZS | 0.1 | 0.001 | 0.01 | γ 0.1 | completed | 0.70 | V-shaped rear (turn 1.21) |
| ZV | 0.1 | 0.02 / 0.01 / 0.005 | 0.2 / 0.1 / 0.05 | – | distortion > 100× | 2.76 / 2.77 / 2.765 | zigzag from t ≈ 1.65; three runs agree to three digits |
| ZV | 0.075 | 0.01 | 0.13 | – | distortion > 100× | 2.71 | zigzag (onset 1.64) |
| ZV | 0.05 | 0.01 | 0.2 | – | front contact | 2.52 | zigzag folding (onset 1.74) |
| ZV | 0.035 | 0.01 | 0.29 | – | completed | 2.5 | zigzag (onset 1.80; 26 sign flips in 34 rear nodes, turn 1.98 at t = 2.4) |
| ZV | 0.075 | 0.01 | 0.13 | wide normal | completed | 2.5 | zigzag (onset 1.65; turn 1.52, 8 flips at t = 2.4) |
| ZV | 0.075 | 0.01 | 0.13 | no slide | cells inverted | 1.64 | before onset (nodes bunch) |
| ZV | 0.1 | 0.005 | 0.05 | γ 0.02 | distortion > 100× | 2.755 | smooth rear (turn 0.27, 2 flips) |
| ZV | 0.05 | 0.005 | 0.1 | γ 0.02 | completed | 2.7 | smooth rear (turn ≤ 0.26, 2 flips) |

Through the CLI (`runcli.py`, with ADR 016's remeshing), unit disk in a 12 × 4 box, h = 0.1, Δt = 0.005, to t = 6
(its logs and `summary.json` are in `results/cli/`):

| Case | γ | Outcome | Remeshes | Speed over [1,2], [2,3], [3,4], [4,5], [5,6] | Peak m at t = 2, 3, 4, 5, 6 | Myosin kept |
|---|---|---|---|---|---|---|
| ZV | – | front contact at t = 4.42 (the rear zigzag) | 4 | 0.949, 0.946, 0.953 | 20.6, 16.5, 13.4 | 4.7e-13 |
| ZV | 0.02 | completed, t = 6 | 4 | 0.952, 0.944, 0.949, 0.947, 0.945 | 19.8, 16.3, 14.5, 14.1, 14.2 | 9.4e-13 |

With γ = 0.02, ZV translates steadily from t ≈ 2: its speed varies by under 1% over t ∈ [1, 6], and the cell-wide
peak of `m` settles at 14.1–14.5 (vcell-core's criterion is on the rear band's peak, 15 ± 10%, over t ∈ [20, 30]; the
cell-wide maximum is that peak here, *inferred* from the band's location). Its speed, **0.945, is five times
vcell-core's 0.18 ± 25%** (*measured*; the cause is not examined: a units or parameter difference, or the model,
*open*); γ does not change it.

**Shape-mode decay rates** (`modes.py`, ZS's free edge, `m` frozen, the initial disk; λ < 0 decays). The shortest
mode at h = 0.15 and 0.1 (79 and 89 nodes, odd) was the alternating sequence wrapped with one equal-signed pair, which
`modes.py` now replaces by the angular mode k = N/2 for odd N; its rate sits between its neighbours', so the values
stand.

| m profile | k = 2 | k = 8 | k = 16 | shortest | rear zigzag (7 nodes) |
|---|---|---|---|---|---|
| uniform 1, h = 0.15 | −3.59 | −8.29 | −9.09 | −9.48 | −9.40 |
| uniform 1, h = 0.05 | −3.60 | −8.29 | −9.13 | −9.71 | −9.61 |
| 2 − 0.075 x, h = 0.1 | −7.20 | −16.6 | −18.2 | −19.1 | −19.5 |
| uniform 4, h = 0.1 | | | | | −37.5 |
| rear band, peak 5, h = 0.1 | | | | | −34.9 |
| rear band, peak 20, h = 0.1 | | | | | −138.7 |

## Remedy: options for Jim

1. **The model's edge: a membrane tension or curvature term.** ADR 019 decision 4 records that the paper's ZS edge
   "assumes that the membrane tension is small relative to the contractile and viscous stresses" ([Nickaeen 2017]
   p. 5), so a tension is not obviously in the paper's model; and the paper reports concavities that grow by
   positive feedback (pp. 9 ff., per ADR 019's review), so ZS's notch may be the model's own behaviour.
   - (a) **Ask vcell-core** how the paper's computations stay resolved at the rear (a small tension, the level of its
     discretization, or a front method that admits corners), whether its figures show ZS's early notch, and whether
     E4's criteria were met by a solver whose rear was resolved. *Recommended:* the answer decides whether a term
     belongs in E4's documents or the rear is expected to form a corner.
   - (b) If a term is wanted, state it as a **tension in the force balance** (ADR 019 decision 4 (i), a traction
     `γ κ n` with γ a line tension), not as curvature flow in the front law; for a growing front that needs
     `geom.mean_curvature` bound on the moving partition (the vocabulary has it, `formalism/vocabulary.py` 30; only a
     mechanics solve binds it today) and a semi-implicit treatment, since curvature flow's explicit limit is
     `Δt ≲ ds²/(2γ)`. *Recommended as the implementation, once (a) says a term belongs.*
   - (c) Grid-scale smoothing of the front velocity: refused by Jim (2026-11-19), not tested.
2. **The scheme's step limits.**
   - (a) **Report the two limits per stride in the run's log and summary**: the free edge's `2η/(β m_edge)` (item 6)
     and the geometric `Δt |v| / ds` near the sharpest node (item 2), leaving Δt the user's. *Recommended:* item 2's
     failure would have been explained by it.
   - (b) Cut a stride automatically when the geometric ratio passes ~0.4: it would carry ZS past t = 0.52 at large Δt,
     but not past a tip that keeps sharpening.
   - (c) The fixed-point coupling (ADR 024 decision 2 (c)): not indicated; the failures are not the stagger's.
3. **ZV's zigzag is ours to fix, in the front's discretization.** It is the node-wise front update's odd–even mode.
   - (a) **A front update that damps the odd–even mode without changing the continuum law**, as in "Open": an
     upwind or entropy-satisfying normal for a retracting front, or an edge-based front velocity. Test it on ZV
     (h = 0.1 and 0.05) and E3/E4-ZS0's regression. *Recommended,* as its own short ADR. It is the one remedy here
     that is neither a model change nor smoothing.
   - (b) **Accept the curvature-flow term as a model term,** only if vcell-core's answer to 1 (a) gives one.
4. **ZS's notch: settle model against discretization first** ("Open"). That decides whether 1 is a model question or
   ZS needs a front method that admits corners. *Recommended before any ZS fix.*

## What to tell vcell-core (draft only — nothing posted)

> vcell-fenics ran E4-ZS and E4-ZV on its current solver (ADR 024's midpoint predictor-corrector, second order in Δt;
> the recorded approximation "vcell-fenics' staggering lags v by one step" is out of date). Both cases' large-scale
> motion converges in Δt and h. ZS's rear inverts into a notch at t ≈ 0.44–0.45 at every Δt and h we tried, with a
> tip one or two mesh nodes wide whose angle converges in Δt; our runs end at that tip (t ≈ 0.52–0.7). ZV's flattened
> rear develops a node-to-node zigzag from t ≈ 1.65–1.8; we have traced that to our front discretization (its
> wavelength follows the node spacing) and will fix it on our side. The front law has no curvature term, and ZS's
> edge assumes the membrane tension is small (paper p. 5). Questions: (1) do the paper's figures show ZS's early rear
> notch (the concavities it reports from p. 9), and does the paper's front resolve a corner there? (2) Were E4-ZS's
> criteria met by a solver that carried the rear through it, and should E4's documents carry a tension or other edge
> term? Separately, with a
> small curvature-flow term ZV runs to t = 6 in a steady translation at speed 0.945, five times E4's 0.18 — we have not
> looked into why.

## Review (2026-12-10)

An independent reviewer read the first version against its data and ADR 019. Each finding was checked here first.

| # | Severity | Finding | Done |
|---|---|---|---|
| 1 | blocking | "Neither failure depends on Δt" contradicts the table: ZS tangles at Δt 0.02 and 0.01 and completes at 0.005, both failing steps inside the linear limit; "not a CFL condition". | Agreed. Measured the displacement per half-move over the local node spacing: 0.39–0.44 (Δt 0.01) against 0.20 (0.005) at the notch; item 2 now names a geometric CFL-type limit; item 6 revised. |
| 2 | major | ZS's "three digits" overstates: the turn differs at the second digit and falls with Δt. | Agreed: two digits, converging to a non-zero value (item 1); area, centroid and `max m` do agree to three. |
| 3 | major | ZS "sharpens with h" is non-monotone. | Agreed; dropped (item 1). |
| 4 | — | Is ZV's zigzag a continuum singularity or a grid-scale instability (onset earlier with h?). | New runs (a)–(e). Disagree with the reading of an earlier onset: the onset (turn > 0.3, or ≥ 4 sign flips) does not move earlier, t = 1.64–1.80 over h = 0.1 to 0.035; the turn at t = 2.0 measures growth after onset. But the reviewer's suspicion holds for the zigzag itself: its wavelength stays at two node spacings when the front refines 2.2-fold (h = 0.035), over an arc of 0.8–0.95, so it is the front discretization's (verdict). A wider-stencil normal does not remove it; the slide's role is undetermined (the no-slide run tangles first). (d), the linearization of ZV's front law, is argued (item 5: neutral) rather than run. (e) γ = 0.02 still removes it at h = 0.05. |
| 5 | major | The ADR 019 d4 refutation is too broad. | Agreed; narrowed to ZS's v-driven normal response on the initial disk (item 5); ZV's front law is neutral, as ADR 019 says. |
| 6 | major | γ as implemented is curvature flow, not a line tension. | Agreed; item 7 says so and compares its scale with β m/η and D. |
| 7 | major | "Large-scale motion unchanged to 3 digits" with γ is wrong. | Agreed; the differences are given (item 7). |
| 8 | major | ADR 019 already quotes the paper's small-tension assumption; "level-set front" for Nickaeen 2017 is unsourced. | Agreed; removed, remedy 1 and the draft rewritten around the paper's assumption and its reported concavities. |
| 9 | minor | The Δt limit is a linearization about a disk; define `m_edge`; the paper uses backward Euler. | Done (item 6). |
| 10 | minor | Curvature flow's explicit limit is ds²/(2γ). | Corrected. |
| 11 | minor | Copy the CLI results into the spike folder; "rear peak" is the cell-wide max. | Done (`results/cli/`; "peak m" defined). |
| 12 | minor | `modes.py`'s shortest mode wraps for odd N. | Fixed; the effect on the values is noted with the table. |

## References

- **[Nickaeen 2017]** Nickaeen M, Novak IL, Pulford S, Rumack A, Brandon J, Slepchenko BM, Mogilner A. A
  free-boundary model of a motile cell explains turning behavior. *PLoS Comput. Biol.* 13:e1005862 (2017).
  doi:10.1371/journal.pcbi.1005862. *Cited second hand,* through ADR 019 (its References and decision 4: p. 5's
  small-tension assumption read there; the concavities, pp. 9 ff., cited there from its review) and vcell-core's
  `spec/semantics/myosin-on-moving-cell.md` (the paper's numerics); the model E4 encodes.
