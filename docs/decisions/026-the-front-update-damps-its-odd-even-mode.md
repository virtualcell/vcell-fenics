# ADR 026 — The front update damps its odd–even mode

**Date:** 2026-12-10
**Status:** Proposed. Asked for by Jim on 2026-12-10 (the rear-edge spike's remedy 3, "ZV's zigzag: test the front's
discretization first", accepted with remedies 1, 2 and 4). Not yet reviewed independently.

**Builds on:**
- ADR 014 decision 4 (*checked*, `docs/decisions/014-*.md` 132–150): the membrane's nodes slide along it, and its
  species are transported relative to that slide; "without the slide a normal-only front gathers the membrane's
  nodes".
- vcell-fenics #221 and `discrete._slid_to_fractions` (*checked*, `backend/discrete.py` 391–409): the slide moves the
  nodes along the **periodic cubic spline** through them, back to their arc-length fractions; the spline, not the
  polyline, because "a node sliding along a straight segment cuts the corner it leaves, and repeated every step that
  shrank a curved domain steadily (1.7 % of its area by t = 2.5 on RacRho at h = 0.08)".
- The front's normal (*checked*): `BoundaryNormal`, the area-weighted facet normal (`backend/boundary_normal.py` 4),
  on the moving partition (`moving_partition.py` 6–8, 250) and on the single-domain path (`assemble.py` 204). On a
  polygon it is the perpendicular of `p[i+1] − p[i−1]`.
- Where the slide runs (*checked*): the moving partition, in 2D on one process (`moving_partition.py` 274, 397); the
  single-domain ALE path's `_MeshMotion` in 2D (`discrete.py` 454–461, 497).
- ADR 016 decision 6 (*checked* through ADR 025's Context): a freshly remeshed front that tangles on its first move
  stops the run (`FrontCannotAdvance`); moving_bleb's prescribed outward front stops so at t = 1.45, at a concave
  corner of its segmented boundary.
- The rear-edge spike (branch `spike/rear-edge`, not for merge; `spike/rear_edge/NOTE.md`, reviewed twice): what is
  measured below.

## Context

### The odd–even mode (the spike, *measured* unless marked)

E4-ZV (vcell-core's own document) holds `v = 0` at the cell's edge, so its front moves along its normal at a speed that
reads only the area and `trace(m)`. From t ≈ 1.8–2.2 its flattened, retracting rear develops a **sawtooth**: the
turning angle alternates in sign from node to node over an arc of 0.8–0.95, at every resolution tried (h = 0.1 to
0.035, the front's node spacing at the rear 0.083 to 0.038), and the run ends in front contact (t = 2.52 at h = 0.05,
4.42 through the CLI at h = 0.1). Its timing and large-scale motion converge in Δt and h. Measured by the sawtooth
amplitude (the alternating part of the rear nodes' normal offsets from their neighbours' chord), it first exceeds
0.002 at t = 2.0–2.4 and reaches ≈ 0.01 by t = 2.4 at h = 0.075 and 0.05.

- **The front's normal cannot see it.** A sawtooth `δ_i = A(−1)^i` moves `p[i+1]` and `p[i−1]` alike, so the centred
  normal's chord, and the normal, are unchanged: under the current update the mode is neutral at first order
  (*inferred*, the parity argument). A wider stencil (`p[i+2] − p[i−2]`) is as blind (measured: the sawtooth stays).
- **It is not the myosin.** With the front's `trace(m)` frozen from t = 1.5 the sawtooth grows faster (0.019 at
  t = 2.5 against 0.011 live, h = 0.075): the coupling through `trace(m)` does not drive it.
- **The slide amplifies it.** With the slide along the polyline instead of the spline, the amplitude at t = 2.4 is
  0.0030 (h = 0.075) and 0.0016 (h = 0.05) against 0.011 and 0.0096, and the sign alternation is reduced (2 flips in 13 nodes at t = 2.4, at most
  6 in the run, against 11–12); the rear keeps a corner instead (largest turn 1.4–1.7 rad). With a local, non-overshooting
  interpolant (Akima) in place of the spline, 0.0042 at t = 2.4. A cubic spline through a corner overshoots on both
  sides; re-placing every node on it every step writes that overshoot back as an alternating error (*inferred*).
- **The front law forms a corner there** (*inferred*): a front moving along its normal with a speed that varies along
  it forms corners where its characteristics converge (Huygens' principle; ADR 019 decision 4, *checked*, `019-cell-force-balance-for-a-single-cell.md`
  209–210: "a front moving at a uniform normal speed forms corners"). ZV's retracting rear is such a place. The entropy-satisfying motion of a
  corner is a shock: the corner moves so that both adjacent edges keep their normal speed. The vertex-normal update
  moves it at the normal speed along the bisector instead, too slowly by `1/cos(θ/2)`.
- **An entropy-satisfying corner rule sees the mode** (it uses the two edges' normals) and damps it nonlinearly:
  alone, it lowers the amplitude at t = 2.4 to 0.0027 (h = 0.075) and 0.0022 (h = 0.05); with the Akima slide, the
  amplitude stays ≤ 0.0008 throughout (h = 0.075), never four sign flips in 13 nodes. At h = 0.05 and 0.1 the same: the amplitude stays ≤ 0.0006 to t = 2.5 (main: 0.0096 and
  0.0024 at t = 2.4), never four sign flips. (At h = 0.1 the run stops at t = 2.66 on the mesh's distortion limit, as
  main's does at 2.77 without remeshing.)
- **The large-scale motion is unchanged** to the precision ZV's own refinement agrees at (h = 0.075, Δt = 0.01,
  t = 2.4): area 3.8993 (fix) against 3.8995 (main, h = 0.075) and 3.8992 (main, h = 0.05); centroid x 1.7771
  against 1.7764 and 1.7765; cell-wide maximum of `m` 18.63 against 18.80 and 19.41 (the last differs because the
  sawtooth itself perturbs `m` at the rear).
- **What does not work:** a one-sided normal (the edge after each node) sees the mode but makes it worse (amplitude
  0.0048 at t = 2.0, tangled at t = 2.07); the polyline slide removes the alternation but loses area (3.8934 against
  3.8995 at t = 2.4), the corner-cutting #221 replaced; a curvature-flow term (`−γκn`) removes it at γ = 0.02 but is a
  change to the model (the spike's remedy 1, vcell-core's question).
- **Prescribed fronts** (*measured* on a toothed cell, an outward normal front at speed 0.5, h = 0.05, Δt = 0.005):
main's update folds the valleys of a seven-toothed cell (radius `0.8 + 0.15 cos 7θ`) and the
  mesh tangles at **t = 0.295** (the largest turning angle 2.9 rad); with the corner rule and the Akima slide it runs
  to the end at **t = 1.2**, each valley kept as a corner (largest turning angle 1.0–1.4 rad, 11–14 concave nodes),
  the area growing from 2.04 to 6.99.

### Out of scope

ZS's rear notch is a different case: a single symmetric tip that sharpens without limit as `h` shrinks and breaks
down earlier at finer `h` (t = 0.5475 at h = 0.075, 0.4975 at h = 0.05), read as a finite-time cusp of the continuum
(*inferred*; the spike's option 4). The corner rule leaves it unchanged: its tip is a concave corner moving inward,
the rarefaction side. It is the model's question (remedy 1), not this ADR's.

## Decisions

1. **The front update: an entropy-satisfying corner rule, with a non-overshooting slide.**
   - **The corner rule.** At each front node with incoming and outgoing edge normals `n₁`, `n₂` (out of the inside
     compartment) and the front's velocity `u` there, split `u` into its normal part `F = u·n` along the current
     vertex normal `n` and its tangential part. Where the normal motion **compresses** the corner (a concave corner
     moving outward, or a convex one moving inward: the turning angle and `F` of opposite signs), replace the normal
     part by `F (n₁ + n₂) / (1 + n₁·n₂)`, which keeps both adjacent edges at normal speed `F` (the shock of Huygens'
     principle); elsewhere (the rarefaction side) keep the vertex-normal motion. On a smooth front `n₁ = n₂ = n` and
     the rule is the identity, so the continuum law is unchanged. The factor `1/cos(θ/2)` is capped (4 in the
     prototype, a corner of about 150°), and the capped nodes are counted in the run's log.
   - **The slide** moves the nodes along a periodic **Akima** interpolant through them (local, no overshoot at a
     corner) instead of the periodic cubic spline, keeping #221's reason for not using the polyline: it follows a
     curved front without cutting it.
   - **The options:**
     - **(a) both,** as above. *Recommended:* the only combination that removed the sawtooth with the large-scale
       motion unchanged (Context).
     - (b) the corner rule alone: the amplitude down fourfold, not removed.
     - (c) the Akima slide alone: down threefold, a sharp corner left.
     - (d) the polyline slide: removes the alternation, loses area (#221's reason against it).
     - (e) a one-sided or upwind normal: worse in the spike.
     - (f) a curvature term: a model change, for vcell-core (remedy 1).
   - *Recommendation: (a).*

2. **Where it applies: every 2D front that slides.**
   - Both 2D front motions: the moving partition (prescribed fronts and the cell force balance's growing front and
     material membrane, `moving_partition.py` 375–408) and the single-domain ALE path (`discrete.py` 491–500). The
     corner rule acts on the front's velocity whatever its law; the slide is shared (`_slid_to_fractions`).
   - **Not** 3D (no slide in 3D; a corner rule on a triangulated surface is a separate question) and not under MPI
     (no loop: `moving_partition.py` 274; ADR 025 decision 3.1's rank-0 remesh does not add a slide).
   - **Prescribed fronts change too,** including moving_bleb's (an outward normal front, ADR 025): its fold at a concave
     corner is the compressive case. On the toothed analytic front the fix carries the run from t = 0.295 to its end at t = 1.2
     (Context). moving_bleb's stop at t = 1.45, the same fold, is likely moved or removed (*inferred*; measured in the
     implementation, with ADR 025's image path).
   - **The options:** (a) every 2D front that slides, as above; (b) the cell force balance's fronts only, leaving
     prescribed fronts as they are. *Recommendation: (a):* the mode and the fold are the same defect of the update.

3. **The continuum law and the existing orders are unchanged** (the acceptance of decisions 1–2).
   - E3's time order (≥ 1.8, `tests/test_moving_cell.py`), E4-ZS0 against vcell-core's criteria, E4-ZV's transient
     order (area ≥ 1.8), the moving partition's exact-solution convergence (`tests/test_moving_partition_exact.py`),
     the `mms/` moving cases, and the dilution and conservation tests pass unchanged.
   - RacRho's area at t = 2.5 (the reason for the spline, #221) is no worse than today's.
   - *Recommendation: yes.*

4. **The tests that show the mode damped.**
   - **ZV without γ**, h = 0.1, 0.075, 0.05 and 0.035 (no remesh, to t = 2.5): the sawtooth amplitude stays below
     0.001 and no 13-node window shows four or more sign flips; the area and centroid agree with today's runs at
     t = 1.6 (before the sawtooth) to four digits.
   - **ZV through the CLI** with remeshing, h = 0.1: past t = 4.42 (today's contact) to t = 6 (measured, the
     criteria's window [20, 30] being 2.5 hours away).
   - **The mode's growth, linearized:** a sawtooth of amplitude `A` imposed on a flat retracting front at speed `F`
     decays under the rule (its valleys move `F/cos(θ/2)` against the peaks' `F`) and is neutral without it; a unit
     test on a polygon, no FEM.
   - **The corner rule's identity on smooth fronts:** a circle under a uniform normal speed, moved by the rule and
     without it, to round-off.
   - **The Akima slide** leaves a circle's and a straight segment's nodes in place (as the spline does) and keeps
     RacRho's area as above.
   - **The prescribed toothed front:** the seven-toothed cell (h = 0.05, Δt = 0.005, an outward normal front at speed 0.5) runs
     to t = 1.2 with its valleys as corners, where main stops at t = 0.295; its area agrees at h = 0.05 and 0.035 to
     the run's spatial order; moving_bleb measured (ADR 025 decision 5).
   - *Recommendation: yes.*

## Not decided here

- **ZS's rear cusp** (the spike's option 4): the model's, for vcell-core (remedy 1).
- **3D fronts and MPI:** no slide exists there; a surface corner rule is its own ADR.
- **The step-limit report** (remedy 2): its own small change.
- **The cap's value** beyond the prototype's 4, if a case needs sharper corners.

## References

- **[Osher & Sethian 1988]** Osher S, Sethian JA. Fronts propagating with curvature-dependent speed: algorithms
  based on Hamilton–Jacobi formulations. *J. Comput. Phys.* 79:12–49 (1988). *Not read here;* cited for the entropy
  condition on a propagating front (corners as shocks, rarefaction fans at expanding corners), from general
  knowledge; to be checked before acceptance.
- **[Sethian 1999]** Sethian JA. *Level Set Methods and Fast Marching Methods*, 2nd ed. Cambridge University Press
  (1999). *Not read here;* the same, and the swallowtail that a front tracked without the entropy condition forms.
- **[Akima 1970]** Akima H. A new method of interpolation and smooth curve fitting based on local procedures.
  *J. ACM* 17:589–602 (1970). *Not read here;* the interpolant used, through SciPy's `Akima1DInterpolator`.
- **[Nickaeen 2017]** as in ADR 019; E4's model.
