# ADR 026 — The front update damps its odd–even mode

**Date:** 2026-12-10, revised the same day after two independent reviews (14 findings, 2 blocking; then 6; "Review" at
the end)
**Status:** Accepted (Jim, 2026-12-10): decisions 1–6 as recommended — 1 (a), the corner rule and a
non-overshooting slide; 2 (a), 2D normal-law fronts on the moving partition; 3, the implementation's choices as
listed; 4; 5; 6 (a), the front's loop gathered on rank 0 under MPI (amending ADR 025 decision 1 (a)). Asked for by Jim on 2026-12-10 (the rear-edge spike's remedy 3, "ZV's zigzag: test the front's
discretization first", accepted with remedies 1, 2 and 4).

**Builds on:**
- ADR 014 decision 4 (*checked*, `014-*.md` 132–150): the membrane's nodes slide along it, and its species are
  transported relative to that slide; "without the slide a normal-only front gathers the membrane's nodes".
- PR #221 and `discrete._slid_to_fractions` (*checked*, `backend/discrete.py` 391–409): the slide moves the nodes along
  the **periodic cubic spline** through them, back to their arc-length fractions, not along the polyline, because "a
  node sliding along a straight segment cuts the corner it leaves, and repeated every step that shrank a curved domain
  steadily (1.7 % of its area by t = 2.5 on RacRho at h = 0.08)". Where the nodes already sit at their fractions (a
  rigid motion, a uniform dilation) nothing moves (`discrete.py` 394–397, 459).
- ADR 015 decision 1 (*checked* through ADR 024's Builds on): every move carries each species' nodal moments; mass is
  kept through any move that keeps the mesh's topology, whatever the move.
- The front's normal (*checked*): `BoundaryNormal`, the area-weighted facet normal (`backend/boundary_normal.py` 4), on
  the moving partition (`moving_partition.py` 6–8, 250). On a polygon it is the perpendicular of `p[i+1] − p[i−1]`,
  which bisects the corner only where the two adjacent edges are equally long.
- Where the slide runs (*checked*): the moving partition, in 2D on one process (`moving_partition.py` 274, 397); the
  single-domain ALE path's `_MeshMotion` in 2D (`discrete.py` 454–461, 489–497).
- ADR 016 decision 6 and ADR 025's Context (*checked*): moving_bleb's prescribed outward front stops at t = 1.45 when a
  freshly remeshed front tangles at a concave corner.
- ADR 019 decision 4 (*checked*, `019-*.md` 209–210): "a front moving at a uniform normal speed forms corners".
- ADR 025 decision 3.1 (*checked*): under MPI a 3D single-domain remesh gathers to rank 0.
- The rear-edge spike (branch `spike/rear-edge`, not for merge; `spike/rear_edge/NOTE.md`, reviewed twice; the runs
  cited here are in `spike/rear_edge/results/`).

## Context

### The odd–even mode on E4-ZV (the spike, *measured* unless marked)

E4-ZV (vcell-core's own document) holds `v = 0` at the cell's edge, so its front's velocity, `trace(v) + g n`, is a
**normal law**: it moves along the normal at a speed `g` that reads the area and `trace(m)`. From t ≈ 1.8–2.2 its
flattened, retracting rear develops a **sawtooth**: the turning angle alternates in sign from node to node over an arc
of 0.8–0.95, at h = 0.1 to 0.035 (front node spacing at the rear 0.083 to 0.038), and the run ends in front contact
(t = 2.52 at h = 0.05; t = 4.42 through the CLI at h = 0.1). Its sawtooth amplitude (the alternating part of the rear
nodes' normal offsets from their neighbours' chord, `sawtooth.py`) first exceeds 0.002 at t = 2.0–2.4 and is
≈ 0.01 at t = 2.4 at h = 0.075 and 0.05.

- **The centred normal cannot see it.** A sawtooth `δ_i = A(−1)^i` moves `p[i+1]` and `p[i−1]` alike, so their chord
  and the normal are unchanged: under the current update the mode is neutral at first order (*inferred*, the parity
  argument). A wider stencil (`p[i+2] − p[i−2]`) is as blind (measured: the sawtooth stays).
- **The myosin does not set it off.** With the front's `trace(m)` frozen from t = 1.5 (h = 0.075) the sawtooth's
  amplitude is the same as live to t = 1.9 and then grows faster (0.019 at t = 2.5 against 0.011); the frozen run's
  trajectory differs, so this excludes `trace(m)` as the onset's driver at this `h`, not in general.
- **The cubic-spline slide amplifies it** (*inferred* mechanism, *measured* effect): with the slide along the polyline
  the amplitude at t = 2.4 is 0.0030 (h = 0.075) and 0.0016 (h = 0.05) against 0.011 and 0.0096, with 2 sign flips in
  13 nodes at t = 2.4 (at most 6 in the run) against 11–12, but the polyline cuts the rear's corner and loses area
  (3.8934 against 3.8995 at t = 2.4); with an Akima interpolant in place of the spline the amplitude is 0.0042 and the
  area 3.9014 (+1.9e-3). A cubic spline through a corner overshoots on both sides, and re-placing every node on it
  every step writes the overshoot back as an alternating error.
- **The front law forms a corner there** (*inferred*): a normal law with a speed varying along the front forms corners
  where its characteristics converge (Huygens' principle; ADR 019 decision 4); ZV's retracting rear is such a place.
  The entropy-satisfying motion of a corner on the compressed side is a shock: the corner moves so that both adjacent
  edges keep their normal speed, `F (n₁ + n₂)/(1 + n₁·n₂)`, `1/cos(θ/2)` times the vertex-normal update's (θ the
  turning angle). On the expanding side the vertex normal approximates the rarefaction fan.
- **An entropy-satisfying corner rule sees the mode** (it uses the two edges' normals). Its extra speed at a shock node,
  `F(1/cos(θ/2) − 1)`, is `O(A²)` for a sawtooth of amplitude `A` (measured on a polygon, `checks.py`: 2.0e-4, 8.0e-4
  and 3.2e-3 at A = 0.001, 0.002, 0.004, nodes 0.1 apart, F = −1), so the mode is **still neutral at linear order and
  damped at second order**; on a retracting front the shock nodes are the sawtooth's convex peaks, which it retracts
  faster. Alone it lowers the amplitude at t = 2.4 to 0.0027 (h = 0.075) and 0.0022 (h = 0.05).
- **The rule with the Akima slide removes the sawtooth on ZV** at h = 0.1, 0.075 and 0.05: the amplitude stays
  ≤ 0.0008 to t = 2.5 (its largest, 0.0008, at t = 1.9, h = 0.075) (main: 0.0024, 0.0110, 0.0096 at t = 2.4) and no 13-node window has more than 2 sign flips.
  These runs end no later than main's: at h = 0.1 the fix stops at t = 2.66 on the mesh's distortion limit (no remesh
  in this harness), where main stops at 2.77; the others reached t = 2.5, the runs' end. That the fix carries ZV past
  main's contact at t = 4.42 (through the CLI) is not shown; it is decision 5's acceptance test.
- **The large-scale motion**, compared before the sawtooth's onset (t = 1.6):

  | h | area, main / fix | x-centroid, main / fix | y-centroid, fix |
  |---|---|---|---|
  | 0.1 | 3.9301 / 3.9295 | 1.0220 / 1.0223 | −0.0003 |
  | 0.075 | 3.9293 / 3.9289 | 1.0225 / 1.0231 | 0.0003 |
  | 0.05 | 3.9289 / 3.9286 | 1.0224 / 1.0227 | −0.0003 |

  The fix changes the area by 3–6e-4, inside main's own spread across these `h` (1.2e-3), and the x-centroid by 3e-4,
  6e-4 and 3e-4, at or just above main's spread (5e-4): the change is of the size of the discretization error, not
  below it (1e-3 is 1–2 % of the cell size h = 0.05–0.1). At t = 2.4 the comparison is with a reference that already carries main's sawtooth, and there
  the fix's y-centroid drifts more than main's (−0.0017, 0.0009, −0.0006 at h = 0.1, 0.075, 0.05, against ≤ 5e-4 in
  magnitude): a small
  asymmetry the fix introduces (*measured*, cause not examined). Akima alone shifts the area by +1.9e-3 at t = 2.4, so
  the combined agreement there may be partly offsetting errors.
- **What did not work:** a one-sided normal (the edge after each node) sees the mode but makes it worse (amplitude
  0.0048 at t = 2.0, tangled at t = 2.07); a curvature-flow term `−γκn` removes it at γ = 0.02 but changes the model
  (the spike's remedy 1, vcell-core's question). The polyline slide with the rule was not run.

### Prescribed normal fronts: the toothed cell (*measured*, `star.py`)

A seven-toothed cell (radius `0.8 + 0.15 cos 7θ`, a species diffusing in the cell and the medium so the run takes the
moving partition) under the prescribed front `0.5 * geom.normal`, Δt = 0.005. Its exact solution is taken to be the entropy one,
`Ω(t) = {x : dist(x, Ω₀) ≤ 0.5 t}` — the project's chosen semantics for a front moving along `normalX()`,
`normalY()` at a given speed (*inferred*: VCell's moving-boundary solver's behaviour at a corner is not cited here) (the reviewer's computation and `checks.py`'s, on a 2001² grid; the realized initial
area at h = 0.05 is 2.0449 against 2.0460):

| t | exact area | main, h = 0.05 | fix, h = 0.05 | fix, h = 0.035 |
|---|---|---|---|---|
| 0.1 | 2.3924 | 2.3904 | 2.3938 | 2.3940 |
| 0.3 | 3.1279 | (3.1056 at t = 0.295, then tangled) | 3.1311 | 3.1305 |
| 0.5 | 3.9048 | – | 3.9087 | 3.9076 |
| 1.0 | 6.0428 | – | 6.0438 | 6.0444 |
| 1.2 | 6.9907 | – | 6.9916 | 6.9921 |

Main's vertex-normal update falls below the exact area as its valleys fold into swallowtails and tangles at
t = 0.295 (largest turning angle 2.9 rad); with the rule and the Akima slide the front follows the entropy solution to
within 0.0009–0.0039 (h = 0.05) and 0.0014–0.0028 (h = 0.035) to t = 1.2, its valleys kept as corners (turning angle
1.0–1.4 rad). Between the two `h` the error does not shrink measurably: it is of the size of the initial polygon's own
area error, so no order is read from it. moving_bleb's fold (ADR 025) is the same kind of event (*inferred*). A comparison of the toothed front
with mbsolver (FronTier, `cross_validation/`) would test that choice of semantics against VCell's own moving-boundary
solver; it is worth adding as a cross-validation case, not as this ADR's acceptance.

### Where the rule must not act (*measured* on polygons and on ZS, `checks.py`)

- **It is not the identity on a discrete smooth front.** It acts wherever `turn·F < 0`: on a shrinking circle every
  node is a shock node and moves `1/cos(θ/2) ≈ 1 + θ²/8` too far, an `O(h²)` departure, consistent with the continuum
  (measured radius error per step, Δt = 0.01: 3.1e-5, 7.7e-6, 1.9e-6 at N = 40, 80, 160, a factor 4 per doubling); on a
  growing convex front it is the identity (2e-16).
- **It breaks rigid and material motion.** It uses one `F = u·n` for both edges, but under a rigid translation the two
  edges' normal speeds differ and the exact motion is `u` itself: a translated circle (N = 80) departs from the exact
  polygon by 7.7e-6 per step of 0.01. For a **material** membrane (a T9 membrane moving with `trace(v)`) the continuum
  is a material curve, not a Hamilton–Jacobi front: there are no shocks, and changing the membrane's normal motion
  away from `v·n` breaks ADR 014 decision 4's premise, which supplies the membrane species' `∇_Γ·(ρ(v + d))`, the
  dilution term.
- **It worsens E4-ZS**, whose free-edge front `trace(v) + g n` is a velocity field, not a normal law: at h = 0.1,
  Δt = 0.005 the notch is sharper with the fix (opening over an arc of 0.2 at t = 0.6: 72° against 87°) and the run
  stops at t = 0.615 where main completes to t = 0.7. Its convex flanks on the retracting rear are shock nodes.
- **The Akima slide alone keeps the slide's exactness**: on a translated and a dilated polygon whose nodes sit at
  their fractions it moves no node (7e-16 and 2e-15, as the spline), since any interpolant through the nodes returns
  them at their own arc positions.
- **Conservation is unaffected:** neither change alters the mesh's topology, and each move carries the species'
  moments (ADR 015 decision 1).

## Decisions

1. **The front update for normal-law fronts: an entropy-satisfying corner rule, with a non-overshooting slide.**
   - **The corner rule.** At each front node with incoming and outgoing edge normals `n₁`, `n₂` (out of the inside
     compartment), the front's normal speed `F = u·n` along the current vertex normal `n`, and the tangential rest of
     `u`: where the normal motion compresses the corner (`turn·F < 0`), replace the normal part by
     `F (n₁ + n₂)/(1 + n₁·n₂)`; elsewhere keep it. `O(h²)`-consistent with the continuum law on a smooth front, the
     identity on an expanding convex one.
   - **The slide** moves the nodes along a periodic, local, non-overshooting interpolant of each coordinate against arc
     length instead of the periodic cubic spline, keeping #221's reason against the polyline.
   - **The options:**
     - **(a) both,** as above. *Recommended:* of the variants tried, the only one that removed the sawtooth (Context).
     - (b) the corner rule alone: the amplitude down fourfold, not removed.
     - (c) the non-overshooting slide alone: down threefold, a sharp corner left; it would also apply to material and
       vector fronts (decision 2), since it keeps rigid and dilating motion exact.
     - (d) the polyline slide: reduces the alternation, loses area (#221's reason against it).
     - (e) a one-sided or upwind normal: worse in the spike.
     - (f) a curvature term: a model change, for vcell-core (remedy 1).
   - *Recommendation: (a)* for normal-law fronts (decision 2).

2. **Where it applies: 2D normal-law fronts on the moving partition.**
   - **A front is a normal law** when its velocity is `s * geom.normal`, or `trace(v) + s * geom.normal` with `trace(v)`
     identically zero on that membrane, where the scalar speed `s` reads **neither `geom.normal` nor the solved
     velocity `v`** (it may read species, `trace(m)`, `sim.t`, `region_size`, parameters). The corner formula assumes
     both edges at a node share one speed; a speed that depends on the normal (`F(n)`, anisotropic) or a normal
     projection of a material velocity (`dot(trace(v), geom.normal) * geom.normal`) is not a normal law in this sense.
   - **`trace(v)` is identically zero** when the force balance holds `v = 0` on the whole moving membrane by a
     `dirichlet` zero condition on that membrane itself, imposed strongly (`force_balance.velocity_dirichlet`,
     `locate_dofs_topological` on the membrane's facets, `force_balance.py` 225–233; `cell_force_balance.py` 248):
     E4-ZV. The classifier checks the condition's value is zero and that it names the moving membrane; E4-ZV and
     E4-ZS are both `motion.kind: prescribed` (`tests/test_moving_cell.py` 80), so the kind does not separate them.
     Each evaluation of the front's velocity asserts `max |trace(v)| ≤ 1e-12 · max(1, max |s|)` on the membrane, so a
     classification the solve contradicts stops the run with a message.
   - The classification is made once, from the velocity expression and the membrane's conditions, when the partition
     is built, and reported in the run's log.
   - **Not**: a material membrane (`trace(v)`), a free growing front (`trace(v) + s n` with `v` free, E4-ZS), and any
     other vector velocity (a translation, a rotation): these keep the vertex-normal update. Whether they take the
     non-overshooting slide is decision 1 (c)'s question, recommended **no** here (one change at a time; the slide's
     effect on them is unmeasured beyond the exactness above).
   - **Not the single-domain ALE path for now** (`_MeshMotion`, whose boundary velocity is an interpolated vector
     expression): not prototyped; a follow-up once this lands.
   - **Not 3D** (no slide in 3D; a corner rule on a triangulated surface is its own question).
   - **The options:** (a) normal-law fronts on the moving partition, as above; (b) every front that slides (rejected:
     it breaks rigid and material motion and worsens E4-ZS, Context); (c) the cell force balance's fronts only,
     leaving prescribed ones as they are. *Recommendation: (a).*

3. **The implementation's choices.**
   - **Where the rule sits:** on each evaluation of the front's velocity `F(x)`, before the midpoint combination
     `2F(x^{n+½}) − F(xⁿ)` (ADR 023 decision 3), so both half-moves' velocities are entropy-corrected and the
     combination keeps its order; this is what the prototype did.
   - **The cap:** the factor `1/cos(θ/2)` is capped at 4, i.e. corners whose turning angle exceeds about 151° (an
     interior angle below about 29°) move at four times the normal speed along the bisector rather than at the exact
     shock speed. The capped nodes are counted in the run's log. A capped node's displacement is up to four times its
     neighbours', so it counts in the geometric step ratio of the spike's remedy 2 and can reach `FrontContact`
     earlier; both are reported, not prevented.
   - **The interpolant:** a periodic Akima (SciPy's `Akima1DInterpolator`, periodicity by wrapping four nodes each side)
     or PCHIP (shape-preserving, which Akima is not), per coordinate against arc length. Akima is lower order than the
     cubic spline on smooth data. RacRho cannot arbitrate: PR #221's area loss was on the single-domain path, which
     decision 2 leaves out. The arbiters are on the partition: the toothed front's area against the exact entropy
     solution (decision 5's 0.3 %) and ZV's sawtooth bound (amplitude < 0.001). **Akima is kept** unless it fails
     either; **PCHIP replaces it** if PCHIP meets both where Akima does not, or meets both with the toothed front's
     largest area error at least halved. **If both fail**, the ADR returns to Jim with the measurements before the code
     merges (the spline is kept meanwhile, the rule alone giving a fourfold reduction).
   - **The length a shock consumes** (a shock shortens the front): the slide redistributes the remaining length to the
     nodes' fractions as now.
   - *Recommendation: as above.*

4. **The continuum law and the existing results are unchanged.**
   - Conservation (ADR 015 decision 1) holds by construction; the tests that check it pass.
   - Orders: E3's time order (≥ 1.8, `tests/test_moving_cell.py`), E4-ZV's transient order (area ≥ 1.8), the moving
     partition's exact-solution convergence (`tests/test_moving_partition_exact.py`), the `mms/` moving cases.
   - Cross-validation: the mbsolver comparisons of prescribed fronts (`cross_validation/mb_expansion.py`,
     `mb_swept.py`, PR #221's RacRho swept errors) no worse than today's.
   - RacRho's area (PR #221's measure) is not a check here: RacRho runs on the single-domain path, which this ADR does
     not change.
   - E4-ZS0 against vcell-core's criteria (a free front, so unchanged by decision 2; run as a regression).
   - *Recommendation: yes.*

5. **The tests that show the mode damped.**
   - **ZV without γ**, h = 0.1, 0.075, 0.05 (no remesh, to t = 2.5): the sawtooth amplitude stays below 0.001 and no
     13-node window has four or more sign flips; at t = 1.6 the area differs from main's by less than 1.5e-3 and the
     x-centroid by less than 1e-3 (main's own spread across these `h`, 1.2e-3 and 5e-4, with a margin; the prototype
     measured 6e-4 for both at most).
   - **ZV through the CLI** with remeshing, h = 0.1: past t = 4.42 (main's contact) to t = 6.
   - **The mode on a polygon:** a sawtooth of amplitude `A` on a flat front retracting at speed `F`: neutral without
     the rule; with it, the peaks' extra speed `O(A²)` (doubling `A` quadruples it) and the amplitude decreasing over
     steps.
   - **The rule's consistency:** a shrinking circle's radius error per step `O(1/N²)`; a growing circle unchanged to
     round-off; a translated polygon unchanged (the rule not applied, decision 2's classification).
   - **The slide:** a translated and a dilated polygon's nodes left in place to round-off.
   - **The toothed prescribed front** (h = 0.05, Δt = 0.005, to t = 1.2): its area within **0.3 %** of the exact
     entropy solution's at t = 0.1, 0.3, 0.5, 1.0 and 1.2 (measured: at most 0.10 %, 0.0039 of 3.9048 at t = 0.5),
     where main stops at t = 0.295.
   - **moving_bleb**, measured (ADR 025 decision 5): its stop time with and without the rule.
   - *Recommendation: yes.*

6. **MPI: gather the front's loop on rank 0.** Under MPI the moving partition has no loop (`moving_partition.py` 274),
   so it has no slide and could not apply the rule: serial and parallel runs would differ in kind (ZV sawtooths and
   moving_bleb folds only under MPI). **This amends ADR 025 decision 1 (a)**, which allows "MPI without remeshing (and,
   as for analytic geometries, without the slide and the contact check)".
   - **(a) Gather the front on rank 0, at every evaluation.** *Recommended.*
     - **What is gathered:** every rank sends its owned membrane nodes' global indices, coordinates and front
       velocities (each evaluation of `F(x)`, before any combination) to rank 0. It is a collective every rank calls at
       every evaluation (twice per stride, and the predictor's), including ranks that hold no piece of the membrane.
     - **On rank 0:** the loop is ordered once by global index and its arc fractions (`_fractions`) held there by global
       index; each evaluation recomputes the vertex and edge normals from the gathered loop, applies the corner rule
       (normal-law fronts only) and keeps the corrected velocities, so the midpoint combination `2F(x^{n+½}) − F(xⁿ)`
       (ADR 023 decision 3) is formed on rank 0 from two corrected evaluations; then the slide.
     - **Back to the ranks:** the displacement is scattered by global index to every rank's owned **and ghost**
       membrane nodes, before the parent's owned-only matching and `scatter_forward` that prescribed fronts already
       use under MPI (commit `c6cf361`); `membrane_mesh_velocity` (the slide-relative transport of ADR 014 decision 4)
       gets the ghost values too.
     - **The slide reaches MPI for every partition front,** since it keeps rigid and dilating motion exact; the rule
       only for normal-law fronts (decision 2), as in serial.
     - **`FrontContact`** is evaluated on rank 0 from the same gathered loop and broadcast, so the contact check
       reaches MPI too.
     - Precedent: ADR 025 decision 2 gathers the same loop once, for a shape check; this gathers it at every
       evaluation, a stronger requirement (a 1D gather of a few hundred nodes, *inferred* small against the solve).
   - (b) Refuse a normal-law front under MPI.
   - (c) Warn and run without the rule (and without the slide, as today).
   - *Recommendation: (a).*

   - *Amended 2026-12-10 (implementation):*
     - **Decision 3's interpolant:** Akima is kept. PCHIP puts the toothed front 3.1e-3 off the exact entropy area at
       t = 1.2, past the 0.3 % bound, where Akima is within 1.0e-3; ZV's amplitude under Akima stays below 0.0008.
     - **Decision 5's MPI test** uses the disk's normal and trace-driven normal fronts (the normal-law path) and its
       rotation (the spline slide), node by node against one rank. E4-ZV cannot run under MPI: the moving cell is
       serial (ADR 023 decision 7), so it is not in that test.
     - **Decision 4's cross-validation:** the mbsolver comparisons' fronts are vector velocities on the single-domain
       path, which this ADR does not change; they were not re-run.

## Not decided here

- **E4-ZS's rear cusp** (the spike's option 4): the model's, for vcell-core (remedy 1); this ADR leaves free fronts
  alone.
- **Material and vector fronts' slide** (decision 1 (c)).
- **The single-domain ALE path** (decision 2).
- **3D fronts.**
- **The step-limit report** (remedy 2): its own small change.

## Review

An independent reviewer, who had not seen the author's reasoning, read the first draft against the spike's notes, its
scripts and runs, and the cited code (2026-12-10). It verified every Context number, the parity argument, the corner
formula, the shock and rarefaction sides, and that the toothed front follows the exact entropy solution. Each finding
was checked here first.

| # | Severity | Finding | Done |
|---|---|---|---|
| 1 | blocking | The rule is not the identity on a discrete smooth front: it acts wherever `turn·F < 0`, `1/cos(θ/2) ≈ 1 + θ²/8` on a shrinking circle. | Confirmed (`checks.py`: 3.1e-5, 7.7e-6, 1.9e-6 per step at N = 40, 80, 160; identity on a growing one). Text and decision 5's test now state `O(h²)` consistency. |
| 2 | blocking | The rule breaks rigid and material motion (one `F` for both edges); a material membrane has no shocks, and changing its normal motion breaks the dilution term's premise (ADR 014 d4). | Confirmed (a translated circle departs by 7.7e-6 per step). Decision 2 restricted to normal-law fronts, classified from the velocity and the membrane's conditions; material and vector fronts keep today's update. Akima alone keeps rigid and dilating motion exact (measured). |
| 3 | major | The single-domain path was never run with the rule or Akima. | Taken out of decision 2's scope; a follow-up. |
| 4 | major | MPI: serial and MPI would differ in kind. | Decision 6: gather the loop on rank 0 (recommended), refuse, or warn. |
| 5 | major | "Damps it nonlinearly" against a "linearized" test: the extra speed is `O(A²)`, neutral at linear order; the shock nodes on a retracting front are the convex peaks. | Agreed (`checks.py`: 2.0e-4, 8.0e-4, 3.2e-3 at A = 0.001, 0.002, 0.004; zero at the valleys). Context and decision 5 reworded. |
| 6 | major | The fix carries no ZV run further than main (h = 0.1: 2.66 against 2.77); "past t = 4.42" is a future test. | Agreed; said in Context; decision 5 keeps it as acceptance. |
| 7 | major | Baselines: main's area spread is 1.0e-3 at t = 2.4, the reference carries a sawtooth, the fix's y-centroid drifts, Akima alone shifts the area, the pre-onset comparison differs. | Agreed. Context compares at t = 1.6 (before onset) with the numbers and main's spread there (1.2e-3, 5e-4); the y-drift and Akima's shift are stated; decision 5's tolerance is concrete. |
| 8 | major | ZS "unaffected" is inferred: its flanks on a retracting rear are shock nodes. | Run: the fix sharpens ZS's notch (72° against 87° at t = 0.6) and stops it at t = 0.615 against main's 0.7. ZS is a free front, excluded by decision 2. |
| 9 | minor | Use the star's exact entropy solution. | Done: the table in Context and decision 5's test. A Hausdorff distance was not computed (the star runs did not save the boundary). |
| 10 | minor | "The only combination" → "of those tried"; the spline mechanism *inferred*. | Done. |
| 11 | minor | Frozen `trace(m)` is one `h` on a changed trajectory. | Narrowed: it excludes `trace(m)` as the onset's driver at h = 0.075, not in general. |
| 12 | minor | Decide where the rule sits, the wrap, the cap's meaning, capped nodes and the step limit, the length a shock consumes. | Decision 3. |
| 13 | minor | Akima is not shape-preserving (PCHIP is), per coordinate, lower order than the spline; #221 is a PR; the vertex normal bisects only for equal edges. | Decision 3 names PCHIP as the alternative and keeps RacRho's area as the arbiter; wording fixed. |
| 14 | minor | State conservation; list the mbsolver cross-validations. | Context and decision 4. |

### Second round (2026-12-10)

A second independent review read the revised draft (`e708b66`). It confirmed the first round's findings 1, 5, 8, 9
and 12 resolved, reproduced `checks.py` and the toothed front's areas, and agreed with the normal-law scope. Each
finding was checked here first.

| # | Severity | Finding | Done |
|---|---|---|---|
| 1 | major | The x-centroid at t = 1.6 moves by 3e-4, 6e-4, 3e-4 against main's 5e-4 spread: "less than the discretization error" fails at h = 0.075, and decision 5's tolerance would fail on the prototype. | Confirmed. Context says "of the size of the discretization error"; decision 5's tolerance is 1e-3 for the centroid and 1.5e-3 for the area, with the reason. |
| 2 | major | RacRho cannot arbitrate Akima against PCHIP: it runs on the single-domain path, which decision 2 excludes. | Agreed. Decision 3's arbiters are the toothed front's exact area and ZV's sawtooth bound, with the rule for choosing and for both failing; RacRho dropped from decision 4. |
| 3 | major | The classifier admits `dot(trace(v), n) n` and an `F(n)`; ZV's `trace(v) = 0` must be checked on the membrane itself; ZV and ZS share `motion.kind: prescribed`. | Confirmed (`force_balance.py` 225–233; `tests/test_moving_cell.py` 80). Decision 2: `s` reads neither `geom.normal` nor `v`; the zero condition checked on the whole moving membrane; a runtime assertion on `max |trace(v)|`. |
| 4 | major | Decision 6 amends ADR 025 decision 1 (a) and leaves gaps: the slide's reach, `FrontContact`, the midpoint combination, ghost nodes, `membrane_mesh_velocity`, `_fractions`, the collective. | Agreed; decision 6 now states each, and that ADR 025's gather is a one-time check. |
| 5 | minor | The amplitude reaches 0.0008 (t = 1.9, h = 0.075); the y-centroids' order by h. | Corrected. |
| 6 | minor | Tighten the toothed-front tolerance; mark the entropy solution as the project's semantics; a comparison with mbsolver? | Tolerance 0.3 % (measured 0.10 %); the semantics marked *inferred*; an mbsolver comparison recommended as a cross-validation case, not as acceptance. |

## References

- **[Osher & Sethian 1988]** Osher S, Sethian JA. Fronts propagating with curvature-dependent speed: algorithms
  based on Hamilton–Jacobi formulations. *J. Comput. Phys.* 79:12–49 (1988). *Not read here;* cited for the entropy
  condition on a propagating front (corners as shocks, rarefaction fans at expanding corners), from general
  knowledge; to be checked before acceptance.
- **[Sethian 1999]** Sethian JA. *Level Set Methods and Fast Marching Methods*, 2nd ed. Cambridge University Press
  (1999). *Not read here;* the same, and the swallowtail a front forms when tracked without the entropy condition.
- **[Akima 1970]** Akima H. A new method of interpolation and smooth curve fitting based on local procedures.
  *J. ACM* 17:589–602 (1970). *Not read here;* the interpolant prototyped, through SciPy's `Akima1DInterpolator`.
- **[Fritsch & Carlson 1980]** Fritsch FN, Carlson RE. Monotone piecewise cubic interpolation. *SIAM J. Numer. Anal.*
  17:238–246 (1980). *Not read here;* PCHIP, decision 3's alternative.
- **[Nickaeen 2017]** as in ADR 019; E4's model.
