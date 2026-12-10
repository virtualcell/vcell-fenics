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

**Not the time step. Otherwise open, with what each case shows:**
- **ZV's rear zigzag is an odd–even (sawtooth) mode that the front's centred normal cannot see; what drives it is not
  known.** The membrane's normal is the area-weighted facet normal, which on a polygon is the perpendicular of
  `p[i+1] − p[i−1]`: a centred stencil. A sawtooth `δ_i = A (−1)^i` moves `p[i+1]` and `p[i−1]` alike, so their chord,
  and the normal, are unchanged: the front update is **blind** to the mode, and with `m` frozen and `v = 0` at the edge
  it is neutral (item 5; the parity argument, *inferred*). A neutral mode does not grow by itself; the driver — the
  myosin feedback through `trace(m)`, the slide, or the nonlinearity — is untested. The sawtooth appears at t ≈ 1.8–2.2
  at every resolution, not earlier as the front refines, and its amplitude does not grow with refinement from h = 0.075
  to 0.035 (0.011, 0.011, 0.005 at t = 2.5 for front spacings 0.092, 0.062, 0.038; 0.0036 at h = 0.1, spacing 0.083),
  which argues against a short-wave instability of the continuum growing faster at shorter wavelengths (*inferred*);
  but such an instability would also show a two-node wavelength at every `h`, so it is not excluded. The centred
  normal is the prime suspect in the discretization, and a normal that sees the mode (one-sided or upwind) is the
  test (remedy 3).
- **ZS's notch is undetermined between the model and the discretization.** It is a localized feature, one or two
  nodes at its tip, whose onset (t = 0.44–0.45) does not depend on Δt or `h` and whose angle converges in Δt at fixed
  `h` to a non-zero value. That is consistent with a continuum corner; the paper reports concavities that grow by
  positive feedback ([Nickaeen 2017] pp. 9 ff., *second hand*, per ADR 019's review). The tip's behaviour under `h`
  is not monotone, so a continuum cusp is not shown.

What would settle ZS is in "Open".

1. **ZS's notch forms at the same time at every Δt and h, and its angle converges in Δt at fixed h to a non-zero
   value** (*measured*). The rear's largest turning angle first passes 0.25 rad at t = 0.440–0.450 in every run: Δt = 0.02,
   0.01, 0.005 and 0.0025 at h = 0.1; h = 0.15, 0.1 and 0.075 at Δt = 0.005; and h = 0.15 at Δt = 0.05. At t = 0.5 it is 1.58 (Δt 0.01), 1.46 (0.005) and 1.39
   (0.0025); at t = 0.7, 1.72 and 1.66 for the last two: **two digits**, falling with Δt toward a non-zero limit
   (the area agrees to three digits; the centroid and `max m` to two: x-centroid of the boundary nodes 0.5970
   against 0.6000 at t = 0.5 and 1.108 against 1.116 at t = 0.7, `max m` 8.13 against 8.22 at t = 0.7). ZS's
   large-scale motion is not shown to converge in `h`: the boundary nodes' x-centroid at t = 0.5 is 0.574, 0.597 and
   0.610 for h = 0.15, 0.1 and 0.075. Across h at Δt = 0.005 the angle at t ≈ 0.52 is 2.1, 1.6 and
   2.85 rad for h = 0.15, 0.1 and 0.075: **not monotone**, so the tip's sharpening with `h` is not shown; the tip is
   one to two nodes wide at each `h`.
2. **ZS's Δt-dependent failures may be a geometric step limit near the tip** (*inferred* from one pair). The run
   fails at Δt = 0.02 (t = 0.50) and 0.01 (t = 0.52) and completes at 0.005 and 0.0025, though both failing steps are
   inside the free edge's linear step limit (item 6). The largest front displacement per half-move, over the node's
   shorter adjacent segment, is 0.39–0.44 at Δt = 0.01 as the notch sharpens and 0.20–0.21 at Δt = 0.005: a limit
   between 0.21 (passed) and 0.40–0.44 (failed), from one pair, and confounded (the ratio is proportional to Δt, and the
   Δt = 0.01 tip was already sharper, turn 2.23 against 1.57 at t = 0.52). At Δt = 0.005 (ratio ≈ 0.2) the run still
   fails at h = 0.075 (front contact, t = 0.52) and h = 0.15 (distortion, t = 0.545).
3. **ZV's rear zigzag begins at about the same time at every h and over a region of similar size, but is node-to-node
   inside it at every resolution** (*measured*). Its onset (the largest turning angle passing 0.3 rad) is at
   t = 1.65, 1.64, 1.74 and 1.80 for h = 0.1, 0.075, 0.05 and 0.035, and four or more sign flips in 13
   nodes at t = 1.84, 1.91, 1.92 and 1.87: not moving earlier as `h` shrinks. A fixed turning angle is not an
   h-invariant onset (a smooth feature's turn ≈ κ ds crosses later at finer `h`, a sawtooth's ≈ 4A/ds earlier), so
   the amplitude-based onset is the better measure: the sawtooth amplitude (`sawtooth.py`, the alternating part of
   the rear nodes' normal offsets) first exceeds 0.002 at t = 2.4, 2.0, 2.1 and 2.2 for h = 0.1, 0.075, 0.05 and 0.035
   (the review's turn-based recount gives 1.68 at h = 0.1 and 1.76 at h = 0.05). At
   t = 2.4 the rear's nodes with |turn| > 0.15 span an arc of 0.954, 0.941 and 0.937 (h = 0.1, 0.075, 0.05), and the
   turning angle alternates in sign at 13 of 15, 11 of 14 and 18 of 22 rear nodes; at h = 0.035 (front node spacing
   0.038 at the rear, 2.2 times finer than h = 0.1's 0.083) it alternates at 26 of 34 rear nodes over an arc of 0.80.
   The extent holds as the front refines while the wavelength stays at two node spacings. ZV's large-scale motion converges
   in Δt at h = 0.1 (three digits across Δt = 0.02, 0.01, 0.005); in `h` the boundary nodes' x-centroid at t = 1.6 is
   1.025, 1.046, 1.026 and 0.989 for h = 0.1, 0.075, 0.05 and 0.035 (a node-weighted mean, so it moves with the
   nodes' distribution; the area agrees to four digits at the first three). **Caveat:** the front's node spacing at the rear barely follows `h` (mean
   0.083, 0.092 and 0.062 at h = 0.1, 0.075 and 0.05; the slide keeps the initial loop's arc fractions while the
   perimeter grows), so the front's refinement is weaker than the `h` values suggest between h = 0.1 and 0.075. The
   h = 0.035 run (spacing 0.038) is the one that refines the front by more than a factor of two.
4. **The normal, the slide and the extension.** The wider stencil `p[i+2] − p[i−2]` is as blind to the sawtooth as
   the centred one (both chords join nodes of one parity), so its run (onset 1.65, zigzag in place) cannot exclude
   the normal; the first version's "the normal is not the source" is withdrawn. The run without the slide reached a
   turning angle of 0.30 at t = 1.64 and failed there: at the onset, not before it, so the slide's role is untested.
   The harmonic extension carries the front's displacement into the bulk and so moves `m` with the mesh, which ZV's
   front reads through `trace(m)`: it is not excluded as part of a driver.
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

- **ZV, the driver:** run with the front's `trace(m)` frozen at its value at t ≈ 1.5 against live, and with the slide
  off past the onset. If the sawtooth needs the live myosin and grows faster at shorter wavelengths, it is a continuum
  short-wave instability and the remedy is the model's edge term (remedy 1), not the front update.
- **ZV, a normal that sees the mode:** a one-sided or upwind normal, an entropy-satisfying corner rule, or an
  edge-based front velocity, measured with the amplitude-based onset. If one removes the sawtooth with the
  large-scale motion unchanged, the centred normal's blindness is the discretization's part. Grid-scale smoothing of
  the velocity is excluded (Jim, 2026-11-19).
- **ZS, a front refined independently of `h`:** refine the front's node spacing at the tip twice at fixed bulk `h`
  (with remeshing that keeps the tip's cells shaped) and see whether the tip's angle converges (a continuum corner) or
  keeps sharpening (a cusp). The geometric step limit (item 2) has to be respected, so Δt falls with the spacing.
- **ZS, a front method that admits corners** (a level-set or entropy-satisfying update), compared with this one at
  the notch.
- **The paper's own figures** for ZS's early rear (its concavities, [Nickaeen 2017] pp. 9 ff.) against this spike's
  heart shape at t ≈ 0.45–0.7.

## Option 3: ZV's driver and a front update that damps the mode (2026-12-10)

All at Δt = 0.01, no remesh, to t = 2.5; amplitude is the sawtooth amplitude (`sawtooth.py`), "flips" the largest
count of sign changes of the turning angle in 13 nodes.

| Run | h | Sawtooth amplitude at t = 2.4 | Flips at t = 2.4 (most in the run) | Area, centroid x at t = 2.4 | Outcome |
|---|---|---|---|---|---|
| main | 0.075 | 0.0110 | 11 (11) | 3.8995, 1.7764 | distortion, 2.71 |
| main | 0.05 | 0.0096 | 12 (12) | 3.8992, 1.7765 | front contact, 2.52 |
| main | 0.1 | 0.0024 | 11 (11) | 3.9002, 1.7758 | distortion, 2.77 |
| `trace(m)` frozen from t = 1.5 | 0.075 | 0.0157 (0.0187 at 2.5) | 10 (11) | (motion changed: the front reads old `m`) | completed |
| one-sided normal | 0.075 | 0.0048 at t = 2.0 | 8 at t = 2.0 | 3.9168, 1.3980 at t = 2.0 | cells inverted, 2.07 |
| entropy corner rule | 0.075 | 0.0027 | 6 (7) | 3.8995, 1.7770 | completed |
| entropy corner rule | 0.05 | 0.0022 | 10 (10) | 3.8993, 1.7766 | completed |
| polyline slide | 0.075 | 0.0030 | 2 (6); a corner, turn 1.43 | 3.8934, 1.7877 | completed |
| polyline slide | 0.05 | 0.0016 | 2 (6); turn 1.69 | 3.8951, 1.7853 | completed |
| Akima slide | 0.075 | 0.0042 | 2 (6); turn 2.07 | 3.9014, 1.7740 | completed |
| **Akima slide + entropy rule** | 0.075 | **0.0007** | **2 (2)** | **3.8993, 1.7771** | completed |
| **Akima slide + entropy rule** | 0.05 | **0.0006** | **2 (2)** | **3.8993, 1.7768** | completed |
| **Akima slide + entropy rule** | 0.1 | **0.0006** | **2 (2)** | **3.9000, 1.7769** | distortion, 2.66 |

**Results** (*measured*; readings *inferred*):
- **The driver is not the myosin**: with the front's `trace(m)` frozen from t = 1.5 the sawtooth grows faster. The
  feedback through `trace(m)` does not drive it, which rules out the short-wave instability of the continuum that the
  second review left open, as far as the front's reading of `m` goes.
- **The cubic-spline slide amplifies it**: the polyline slide reduces the alternation (2 flips at t = 2.4, at most 6) but cuts the corner
  and loses area (3.8934 against 3.8995), #221's reason for the spline; Akima, local and non-overshooting, cuts the
  amplitude threefold and keeps the area.
- **A normal that sees the mode is not enough by itself**: the one-sided normal makes it worse; the entropy-satisfying
  corner rule (`run.py --entropy`: at a corner the normal motion compresses, the node keeps both adjacent edges at
  normal speed, `F (n₁ + n₂)/(1 + n₁·n₂)`) cuts it fourfold.
- **Together, the Akima slide and the corner rule remove it** at h = 0.1, 0.075 and 0.05 (amplitude ≤ 0.0007, never
  four flips), with the area within 2e-4 of main's and the centroid within 1e-3 (main's own spread across h is 1e-4
  and 7e-4).
- **Prescribed fronts** (`star.py`, a seven-toothed cell under an outward normal front at speed 0.5, h = 0.05,
  Δt = 0.005): main's update folds the valleys and tangles at t = 0.295; with the fix the run reaches its end,
  t = 1.2, its valleys kept as corners. moving_bleb's fold (ADR 025) is the same defect (*inferred*).
- **Verdict for ZV**: the sawtooth is the discretization's — the spline slide's overshoot at a corner the front law
  forms, written back every step, under a normal that cannot see the alternation — and a front update that respects
  the entropy condition removes it without changing the continuum law. Drafted as ADR 026
  (`ADR026_DRAFT.md` here; branch `docs/adr-026-front-odd-even`).

## Option 4: settling ZS's notch (2026-12-10, after remedies 1–4 were accepted)

**Method.** The realization has no front-only refinement (the membrane's nodes come from the bulk mesh at `h`), so
the front was refined with the bulk, at a step small enough to keep item 2's displacement ratio near 0.2
(Δt = 0.0025), and the notch was measured independently of the node spacing (`notch.py`): the tip is the rear node of
most negative turning angle on the axis; its **opening angle** is the angle at the tip between the chords to the
points an arc length L = 0.05, 0.1 and 0.2 away on either side, and its **depth** is the tip's distance behind the
chord joining the L = 0.2 points. A continuum corner of finite angle shows an opening that converges in `h` at each L;
a cusp shows the opening at small L falling as `h` shrinks and a breakdown time that converges from above. The
entropy-satisfying corner rule is no discriminator here: the tip is a concave corner moving inward, the rarefaction
side, where the rule leaves the vertex-normal motion unchanged.

| h | Δt | Outcome | t | Opening at t = 0.45 (L = 0.05 / 0.1 / 0.2) | Depth at 0.45 | Opening at t = 0.5 | Depth at 0.5 |
|---|---|---|---|---|---|---|---|
| 0.1 | 0.0025 | completed | 0.7 | 157° / 156° / 156° | 0.042 | 100° / 106° / 116° | 0.102 |
| 0.075 | 0.0025 | cells inverted | 0.5475 | 152° / 150° / 152° | 0.049 | 60° / 81° / 101° | 0.120 |
| 0.05 | 0.0025 | cells inverted | 0.4975 | 153° / 149° / 150° | 0.051 | (failed at 0.4975) | |
| 0.15 | 0.005 | distortion | 0.545 | 158° / 157° / 158° | 0.038 | 82° / 95° / 113° | 0.106 |
| 0.1 | 0.005 | completed | 0.7 | 157° / 155° / 155° | 0.043 | 96° / 102° / 115° | 0.104 |
| 0.075 | 0.005 | front contact | 0.52 | 150° / 150° / 151° | 0.050 | 53° / 76° / 100° | 0.122 |

**Result** (*measured*; the reading *inferred*):
- **Before t ≈ 0.45 the notch converges in `h`**: its opening at L = 0.2 is 156°, 152° and 150° and its depth 0.042,
  0.049 and 0.051 for h = 0.1, 0.075 and 0.05 (Δt = 0.0025) — the differences shrinking.
- **After it, the tip sharpens without limit as `h` shrinks, and the breakdown time falls toward t ≈ 0.5**: at
  t = 0.5 the opening at L = 0.05 is 100° at h = 0.1 and 60° at h = 0.075, and the runs fail at t = 0.5475 (h = 0.075)
  and 0.4975 (h = 0.05) where h = 0.1 completes. The tip is a single symmetric point on the axis, where myosin
  focuses, not an alternation.
- **Reading: a finite-time singularity of the continuum at the rear tip at t ≈ 0.5 — a cusp, not a corner of finite
  angle** (*inferred*). A short-wave instability of the discretization would appear wherever the front is resolved
  worst and alternate in sign; this one is localized, symmetric, and approached from a converged shape.
- **Not settled** (still open, with what would settle it): the runs fail before the cusp, so its angle and its time
  are extrapolated, not measured; a front refined at the tip independently of `h`, or a method that admits corners
  and cusps (a level set on a fixed grid for the front law with `v` from the FEM solve), would measure the tip's
  angle against L down to small L. Neither is cheap in this harness: the first needs a membrane resolution
  independent of the bulk's (not in the realization), the second a new front representation.

**Consequence for the remedies.** A cusp at the rear is the model's (remedy 1): no front discretization can carry the
run past it; the question for vcell-core is whether the paper's ZS has it (its concavities, pp. 9 ff., second hand)
and what carries the paper's runs through.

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
     and the geometric `Δt |v| / ds` near the sharpest node (item 2), leaving Δt the user's. *Recommended:* cheap; item 2's
     failures fit the geometric ratio, though from one confounded pair.
   - (b) Cut a stride automatically when the geometric ratio passes ~0.4: it would carry ZS past t = 0.52 at large Δt,
     but not past a tip that keeps sharpening.
   - (c) The fixed-point coupling (ADR 024 decision 2 (c)): not indicated; the failures are not the stagger's.
3. **ZV's zigzag: test the front's discretization first.** The centred normal cannot see the odd–even mode; whether
   that is why it grows is untested (item 3, "Open").
   - (a) **A front update that sees and damps the odd–even mode without changing the continuum law**, as in "Open":
     a one-sided or upwind normal, an entropy-satisfying corner rule, or an edge-based front velocity, once the driver
     tests show the mode is the discretization's. Test it on ZV
     (h = 0.1 and 0.05) and E3/E4-ZS0's regression. *Recommended,* as its own short ADR. It is the one remedy here
     that is neither a model change nor smoothing.
   - (b) **Accept the curvature-flow term as a model term,** only if vcell-core's answer to 1 (a) gives one.
4. **ZS's notch: settle model against discretization first** ("Open"). That decides whether 1 is a model question or
   ZS needs a front method that admits corners. *Recommended before any ZS fix.*

## What to tell vcell-core (draft only — nothing posted)

> vcell-fenics has run E4-ZS and E4-ZV on its current solver. Since vcell-fenics ADR 024 the motion and the species
> are stepped by a midpoint predictor-corrector, measured second order in Δt for the cell's area; the recorded
> approximation "vcell-fenics' staggering lags v by one step" is out of date.
>
> **E4-ZS:** at h = 0.1 the cell's area agrees to three digits between Δt = 0.005 and 0.0025. Its rear inverts into a
> notch at t ≈ 0.44–0.45 at every Δt (0.0025–0.05) and h (0.075–0.15) we tried, with a tip one or two mesh nodes wide
> whose angle converges in Δt at fixed h. Runs at the larger steps, and at h = 0.075 and 0.15, stop at that tip by
> t ≈ 0.50–0.55.
>
> **E4-ZV:** at h = 0.1 its motion agrees to three digits across Δt = 0.02, 0.01 and 0.005. From t ≈ 1.8–2.2 its
> flattened rear develops a node-to-node zigzag. It appears to be a mode our front discretization does not see; we are
> investigating it.
>
> The front law has no curvature term, and ZS's edge "assumes that the membrane tension is small relative to the
> contractile and viscous stresses" (paper p. 5).
>
> Questions:
> 1. Do the paper's figures show ZS's early rear notch? We know of the concavities it reports from p. 9 only second
>    hand.
> 2. How does the paper's computation carry the rear through such a notch: at what level of discretization, and with
>    what treatment of the front at a corner?
> 3. Were E4-ZS's criteria met by a solver that carried the rear through the notch?
> 4. Should E4's documents carry a membrane tension or another edge term?

## Review, first round (2026-12-10)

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

## Review, second round (2026-12-10)

A second independent reviewer read the revised note (`aec60d9`). Each finding was checked here first.

| # | Severity | Finding | Done |
|---|---|---|---|
| 1 | blocking | The draft to vcell-core carried ZV's speed, which Jim holds back; it overstated convergence, sourcing, the order and the fix. | Agreed. Speed removed; claims narrowed to what was measured; p. 9 marked second hand; "appears to be … investigating"; second order for the area only (ADR 024); 0.7 was a completed run's end; questions split, the "level of discretization" one added. |
| 2 | major | The wide-normal test cannot exclude the normal: the centred normal is blind to a sawtooth (same-parity chord), and so is the wider stencil. | Agreed (verified: both chords join nodes of one parity). The parity argument stated; "the normal is not the source" withdrawn; the centred normal named the prime suspect (verdict, item 4). |
| 3 | major | A neutral mode does not grow by itself; the driver is untested, and a continuum short-wave instability would also show a two-node wavelength. | Agreed. Verdict now: blind under the centred normal, driver unknown; the amplitude not growing with refinement argues against such an instability, *inferred*, not excluded. Driver tests added to "Open". |
| 4 | minor | The no-slide run failed at the onset, not before; the extension carries `m`, which ZV's front reads. | Agreed; item 4 rewritten. |
| 5 | major | A fixed turning-angle onset is not h-invariant; use an amplitude-based onset. | Agreed. `sawtooth.py` (the alternating part of the rear nodes' normal offsets): first above 0.002 at t = 2.4, 2.0, 2.1, 2.2 for h = 0.1, 0.075, 0.05, 0.035 (item 3). |
| 6 | major | ZS: only the area agrees to three digits; ZS in `h` not shown; ZV's h = 0.035 centroid missing. | Agreed; item 1 and item 3 give the numbers. |
| 7 | major | The step-limit verdict rests on one confounded pair. | Agreed; item 2 now "between 0.21 (passed) and 0.40–0.44 (failed), one pair, *inferred*"; "not the notch itself" dropped. |

## References

- **[Nickaeen 2017]** Nickaeen M, Novak IL, Pulford S, Rumack A, Brandon J, Slepchenko BM, Mogilner A. A
  free-boundary model of a motile cell explains turning behavior. *PLoS Comput. Biol.* 13:e1005862 (2017).
  doi:10.1371/journal.pcbi.1005862. *Cited second hand,* through ADR 019 (its References and decision 4: p. 5's
  small-tension assumption read there; the concavities, pp. 9 ff., cited there from its review) and vcell-core's
  `spec/semantics/myosin-on-moving-cell.md` (the paper's numerics); the model E4 encodes.
