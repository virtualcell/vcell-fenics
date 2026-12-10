# ADR 026 — The front update damps its odd–even mode

**Date:** 2026-12-10, revised the same day after an independent review (14 findings, 2 blocking; "Review" at the end)
**Status:** Proposed. Asked for by Jim on 2026-12-10 (the rear-edge spike's remedy 3, "ZV's zigzag: test the front's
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
  ≤ 0.0007 to t = 2.5 (main: 0.0024, 0.0110, 0.0096 at t = 2.4) and no 13-node window has more than 2 sign flips.
  These runs end no later than main's: at h = 0.1 the fix stops at t = 2.66 on the mesh's distortion limit (no remesh
  in this harness), where main stops at 2.77; the others reached t = 2.5, the runs' end. That the fix carries ZV past
  main's contact at t = 4.42 (through the CLI) is not shown; it is decision 5's acceptance test.
- **The large-scale motion**, compared before the sawtooth's onset (t = 1.6), changes by less than the discretization
  error main has across `h` there:

  | h | area, main / fix | x-centroid, main / fix | y-centroid, fix |
  |---|---|---|---|
  | 0.1 | 3.9301 / 3.9295 | 1.0220 / 1.0223 | −0.0003 |
  | 0.075 | 3.9293 / 3.9289 | 1.0225 / 1.0231 | 0.0003 |
  | 0.05 | 3.9289 / 3.9286 | 1.0224 / 1.0227 | −0.0003 |

  The fix changes the area by 3–6e-4 and the x-centroid by 3–6e-4; main's own spread across these `h` is 1.2e-3 in area
  and 5e-4 in centroid. At t = 2.4 the comparison is with a reference that already carries main's sawtooth, and there
  the fix's y-centroid drifts more than main's (−0.0017, −0.0006, 0.0009 against ≤ 5e-4 in magnitude): a small
  asymmetry the fix introduces (*measured*, cause not examined). Akima alone shifts the area by +1.9e-3 at t = 2.4, so
  the combined agreement there may be partly offsetting errors.
- **What did not work:** a one-sided normal (the edge after each node) sees the mode but makes it worse (amplitude
  0.0048 at t = 2.0, tangled at t = 2.07); a curvature-flow term `−γκn` removes it at γ = 0.02 but changes the model
  (the spike's remedy 1, vcell-core's question). The polyline slide with the rule was not run.

### Prescribed normal fronts: the toothed cell (*measured*, `star.py`)

A seven-toothed cell (radius `0.8 + 0.15 cos 7θ`, a species diffusing in the cell and the medium so the run takes the
moving partition) under the prescribed front `0.5 * geom.normal`, Δt = 0.005. Its exact solution is the entropy one,
`Ω(t) = {x : dist(x, Ω₀) ≤ 0.5 t}` (the reviewer's computation and `checks.py`'s, on a 2001² grid; the realized initial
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
area error, so no order is read from it. moving_bleb's fold (ADR 025) is the same kind of event (*inferred*).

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
   - **A front is a normal law** when its velocity, after the membrane's conditions, is a scalar times `geom.normal`:
     a prescribed `s * geom.normal` (VCell's moving fronts written along `normalX()`, `normalY()`), or a T9 growing
     front `trace(v) + s * geom.normal` whose membrane holds `v = 0` (`dirichlet` zero, as E4-ZV), where
     `trace(v)` vanishes. The classification is made once, from the velocity expression and the membrane's conditions,
     when the partition is built, and reported in the run's log.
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
     cubic spline on smooth data; RacRho's area test (decision 4) decides between them. *Recommendation:* Akima, as
     prototyped, unless RacRho's area is worse than today's, then PCHIP.
   - **The length a shock consumes** (a shock shortens the front): the slide redistributes the remaining length to the
     nodes' fractions as now.
   - *Recommendation: as above.*

4. **The continuum law and the existing results are unchanged.**
   - Conservation (ADR 015 decision 1) holds by construction; the tests that check it pass.
   - Orders: E3's time order (≥ 1.8, `tests/test_moving_cell.py`), E4-ZV's transient order (area ≥ 1.8), the moving
     partition's exact-solution convergence (`tests/test_moving_partition_exact.py`), the `mms/` moving cases.
   - Cross-validation: the mbsolver comparisons of prescribed fronts (`cross_validation/mb_expansion.py`,
     `mb_swept.py`, PR #221's RacRho swept errors) no worse than today's.
   - RacRho's area at t = 2.5 (PR #221's measure) no worse than today's.
   - E4-ZS0 against vcell-core's criteria (a free front, so unchanged by decision 2; run as a regression).
   - *Recommendation: yes.*

5. **The tests that show the mode damped.**
   - **ZV without γ**, h = 0.1, 0.075, 0.05 (no remesh, to t = 2.5): the sawtooth amplitude stays below 0.001 and no
     13-node window has four or more sign flips; at t = 1.6 the area and x-centroid differ from main's by less than
     main's own spread across these `h` (1.2e-3 and 5e-4).
   - **ZV through the CLI** with remeshing, h = 0.1: past t = 4.42 (main's contact) to t = 6.
   - **The mode on a polygon:** a sawtooth of amplitude `A` on a flat front retracting at speed `F`: neutral without
     the rule; with it, the peaks' extra speed `O(A²)` (doubling `A` quadruples it) and the amplitude decreasing over
     steps.
   - **The rule's consistency:** a shrinking circle's radius error per step `O(1/N²)`; a growing circle unchanged to
     round-off; a translated polygon unchanged (the rule not applied, decision 2's classification).
   - **The slide:** a translated and a dilated polygon's nodes left in place to round-off.
   - **The toothed prescribed front** (h = 0.05, Δt = 0.005, to t = 1.2): its area within 0.5 % of the exact entropy
     solution's at t = 0.1, 0.3, 0.5, 1.0 and 1.2 (measured: within 0.0039 of 3.9), where main stops at t = 0.295.
   - **moving_bleb**, measured (ADR 025 decision 5): its stop time with and without the rule.
   - *Recommendation: yes.*

6. **MPI: gather the front's loop on rank 0.** Under MPI the moving partition has no loop (`moving_partition.py` 274),
   so it has no slide and could not apply the rule: serial and parallel runs would differ in kind (ZV sawtooths and
   moving_bleb folds only under MPI).
   - **(a) Gather the membrane's nodes and velocities on rank 0, order the loop there, apply the rule and the slide, and
     scatter the displacements** — the membrane is 1D and small, and ADR 025 decision 2 gathers the same loop for its
     shape check. *Recommended:* one front update for serial and parallel runs, and it brings the slide to MPI too.
   - (b) Refuse a normal-law front under MPI.
   - (c) Warn and run without the rule.
   - *Recommendation: (a).*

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
