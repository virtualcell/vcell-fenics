# Spike: E4's rear edge — the model's or the scheme's? (2026-12-10, not for merge)

**Question** (ADR 024, Context "The rear edge" and Not decided here): E4-ZS tangles at its rear edge at
t ≈ 0.5–0.6 and E4-ZV touched itself at t ≈ 2.4–2.8 in the ADR 024 spike. Is that the **model** (the continuum problem
forms a cusp in finite time) or the **scheme** (the explicit staggered midpoint rule's step limit)?

**Code:** `main` at `282ecec` (stage 5b merged, ADR 024 scheme (b)). **Harness:** `spike/rear_edge/run.py` runs
vcell-core's own E4 document (`conformance/math/myosin-on-moving-cell.jsonl`) on the unit disk through
`integrate_multi_compartment` **without remeshing**, recording each stride's shape (the turning angle at each membrane
node, its sign alternation, concave nodes) and `m`; `modes.py` measures the linear growth rate of boundary shape modes;
`runcli.py` runs through the CLI (with the runner's remeshing) in a box long enough to travel; `run.py --tension γ`
adds a *physical* line tension to the front law (`−γ κ n`, γ fixed, not scaled with `h`) by patching
`MovingPartition.prepare` (spike only).

## Verdict

**The model's, not the time step's** (*measured*; the cause inside the model is *inferred*).

1. **Neither failure depends on Δt.** At `h = 0.1`, ZS at Δt = 0.005 and 0.0025 agree to three digits (area, centroid,
   `max m`, the notch's angle) through the notch, and both run to the end (t = 0.7). ZV at Δt = 0.02, 0.01 and 0.005
   agree to three digits to t = 2.77 and develop the same rear zigzag at the same time. A step-limit instability would
   change with Δt; these do not.
2. **The features form at the same time at every `h` and sharpen as `h` shrinks.** ZS's rear notch appears at
   t ≈ 0.45 at h = 0.15, 0.1 and 0.075, and its tip is one or two nodes wide at each (turning angle at t ≈ 0.52:
   2.1, 1.6, 2.85 rad). ZV's large-scale shape converges in `h` (centroid at t = 1.6: 1.025, 1.046, 1.026 at
   h = 0.1, 0.075, 0.05; area equal to 4 digits), while its rear zigzag, from t ≈ 1.8, grows sharper as `h` shrinks
   (largest turning angle at t = 2.4: 0.93, 1.22, 2.30 rad). A feature that keeps the grid's width as the grid
   refines is a short-wavelength feature of the continuum problem that nothing in the model limits.
3. **The frozen-myosin shape problem is restoring, not unstable** (*measured*, `modes.py`). With `m` held, a normal
   perturbation of the free (ZS) edge decays at a rate `λ_k` that is negative for every wavelength and converges in
   `h` (λ for m ≡ 1: −3.6 at k = 2, −9.6 at the node-to-node mode, the same at h = 0.15, 0.1, 0.05; it scales with
   `m`: −9.4 per unit of m at the rear-localized zigzag). The contractile stress at a traction-free edge acts like a
   tension. So ADR 019 decision 4's "a zero-traction edge has no shape restoring force" is wrong for fixed `m`; the
   notch comes from the coupling with `m` (*inferred*): myosin is carried to the rear and focuses at its centre,
   where the pull (ZS) or the slowed protrusion (ZV reads `trace(m)` with `v = 0` held at the edge) is largest, which
   deepens the indentation, which focuses more myosin. Its rate is not bounded at short wavelengths by any term of
   the model: the front law has no curvature term.
4. **A small physical line tension removes ZV's rear zigzag** (γ = 0.02: largest turning angle 0.27–0.34 rad
   against 1.1–1.2, no node-to-node sign alternation; the large-scale motion unchanged to 3 digits). ZS's notch needs
   more: γ = 0.1 lowers its angle from 1.66 to 1.21 rad but the rear still inverts into a V (a heart shape); the
   notch is a large-scale feature of ZS's early transient, its tip the part tension rounds.
5. **The step limit exists but is not what failed.** The measured decay rate gives the explicit midpoint rule's limit
   on a free edge, `|λ| Δt ≤ 2`, i.e. `Δt ≤ 2η/(β m_edge) ≈ 0.2/m_edge` for E4's η = 0.5, β = 5 — independent of `h`,
   so a time-step rule, not a CFL condition. With `m_edge` ≤ 8 in ZS that is Δt ≲ 0.025; every ZS run here but the
   first (Δt = 0.05 at h = 0.15, which failed earliest, t = 0.45) was inside it. ZV holds `v = 0` at its edge, so
   its front does not read `v` and this limit does not apply to it. The paper's steps (Δt = c h, c ≤ 0.025,
   h ≤ 0.16, so Δt ≤ 0.004) are inside it for `m_edge` up to 50.
6. **What stopped the runs** was, in order: the ALE mesh's distortion limit (cell-size ratio > 100×, ADR 016's remesh
   trigger's hard limit, since this harness does not remesh), then front contact where the rear zigzag or the
   notch's tip folds. ZV at h = 0.1 stopped at t ≈ 2.76 on distortion alone (its front reached the box's end at
   x ≈ 3 too); the CLI runs below remesh.

The ADR 024 spike's earlier ZV readings (self-contact at t ≈ 2.4–2.8 for c ≥ 0.13, none to t = 3 at c = 0.025) came
from the prototype, which lacked 4a's material-membrane handling; on `main` the ZV trajectory does not depend on Δt.
They are superseded by this spike (*measured* on main; the prototype difference *inferred*).

## Runs

No remesh (`run.py`), unit disk in a 5 × 4 box, to t = 0.7 (ZS) or 3 (ZV). "Turn" is the largest turning angle at a
membrane node (rad; the disk's own polygon gives ≈ 0.12).

| Case | h | Δt | c = Δt/h | γ | Outcome | t | Rear at the end |
|---|---|---|---|---|---|---|---|
| ZS | 0.15 | 0.05 | 0.33 | – | mesh tangled | 0.45 | notch forming (turn 0.43) |
| ZS | 0.1 | 0.02 | 0.2 | – | mesh tangled | 0.50 | notch, one-node tip (turn 1.98) |
| ZS | 0.1 | 0.01 | 0.1 | – | mesh tangled | 0.52 | notch (turn 2.23) |
| ZS | 0.1 | 0.005 | 0.05 | – | **completed** | 0.70 | notch since t ≈ 0.45 (turn 1.72), travelling with the cell |
| ZS | 0.1 | 0.0025 | 0.025 | – | **completed** | 0.70 | same as Δt = 0.005 to 3 digits (turn 1.66) |
| ZS | 0.15 | 0.005 | 0.033 | – | mesh distortion | 0.545 | notch (turn 2.27) |
| ZS | 0.075 | 0.005 | 0.067 | – | front contact | 0.52 | notch tip folding (turn 2.85) |
| ZS | 0.1 | 0.0025 | 0.025 | 0.02 | completed | 0.70 | notch (turn 1.55) |
| ZS | 0.075 | 0.0025 | 0.033 | 0.02 | mesh distortion | 0.58 | notch (turn 2.38) |
| ZS | 0.1 | 0.001 | 0.01 | 0.1 | completed | 0.70 | V-shaped rear, rounder tip (turn 1.21) |
| ZV | 0.1 | 0.02 | 0.2 | – | mesh distortion | 2.76 | rear zigzag from t ≈ 1.8 (turn 1.17, 11 sign flips in 13 nodes) |
| ZV | 0.1 | 0.01 | 0.1 | – | mesh distortion | 2.77 | identical to Δt = 0.02 to 3 digits |
| ZV | 0.1 | 0.005 | 0.05 | – | mesh distortion | 2.765 | identical to Δt = 0.02 to 3 digits |
| ZV | 0.075 | 0.01 | 0.13 | – | mesh distortion | 2.71 | zigzag (turn 1.22 at t = 2.4) |
| ZV | 0.05 | 0.01 | 0.2 | – | front contact | 2.52 | zigzag folding (turn 2.30 at t = 2.4, 2.84 at the end) |
| ZV | 0.1 | 0.005 | 0.05 | 0.02 | mesh distortion | 2.755 | **smooth rear** (turn 0.27, 2 sign flips) |

Through the CLI (`runcli.py`: the runner, with ADR 016's remeshing), unit disk in a 12 × 4 box, h = 0.1,
Δt = 0.005, to t = 6:

| Case | γ | Outcome | Remeshes | Speed over [1,2], [2,3], [3,4], [4,5], [5,6] | Peak `m` at t = 2, 3, 4, 5, 6 | Myosin kept |
|---|---|---|---|---|---|---|
| ZV | – | **front contact at t = 4.42** (the rear zigzag) | 4 | 0.949, 0.946, 0.953 | 20.6, 16.5, 13.4 | 4.7e-13 |
| ZV | 0.02 | **completed, t = 6** | 4 | 0.952, 0.944, 0.949, 0.947, 0.945 | 19.8, 16.3, 14.5, 14.1, 14.2 | 9.4e-13 |

With the tension, ZV reaches a steady translation by t ≈ 2: its speed varies by under 1% over t ∈ [1, 6]
(vcell-core's criterion: under 5% over [20, 30]) and its rear peak settles at 14.1–14.5 (criterion 15 ± 10%). Its
speed, **0.945, is five times vcell-core's 0.18 ± 25%** (*measured*; the cause is not examined here: a units or
parameter difference between E4's document and the paper's reported speed, or the model, *open*). The tension leaves
the speed unchanged (0.945–0.952 either way), so the discrepancy is not the tension's.

**Shape-mode growth rates** (`modes.py`, ZS's free edge, `m` frozen, h = 0.1 unless stated; λ < 0 decays):

| m profile | k = 2 | k = 8 | k = 16 | node-to-node | rear zigzag |
|---|---|---|---|---|---|
| uniform 1, h = 0.15 | −3.59 | −8.29 | −9.09 | −9.48 | −9.40 |
| uniform 1, h = 0.05 | −3.60 | −8.29 | −9.13 | −9.71 | −9.61 |
| 2 − 0.075 x, h = 0.1 | −7.20 | −16.6 | −18.2 | −19.1 | −19.5 |
| uniform 4, h = 0.1 | | | | | −37.5 |
| rear band, peak 5 | | | | | −34.9 |
| rear band, peak 20 | | | | | −138.7 |

## Remedy: options for Jim

The fix belongs to the model, so it is vcell-core's to decide; what vcell-fenics should do meanwhile is the second
question.

1. **The model: a curvature term in the front law** (ADR 019 decision 4's named later remedy), a line tension `γ`
   of the membrane in physical units, the same at every `h`.
   - (a) **Ask vcell-core** whether the paper's model has one (Nickaeen 2017's boundary condition, a membrane tension
     or a regularizing term in its level-set front), and if so add it to E4's documents. *Recommended.* The spike
     shows γ = 0.02 is enough for ZV and that ZS's early heart shape needs γ ~ 0.1 or more, so its value changes the
     physics and cannot be a numerics choice.
   - (b) Add a `geom.mean_curvature` reading to the moving partition's front laws (it exists in the formalism's
     vocabulary, `formalism/vocabulary.py` 30, but only a mechanics solve binds it) so a document can state the term;
     needed by (a) whatever the paper says. *Recommended as the implementation of (a).* Its explicit step limit,
     `Δt ≲ ds²/(4γ)`, would want a semi-implicit treatment for small `h` (as the material membrane's tension already
     has, ADR 018 decision 5).
   - (c) A grid-scale smoothing of the front velocity: refused by Jim (2026-11-19) and not tested here.
2. **The scheme: a time-step rule** for a free edge, `Δt ≤ 2η/(β m_edge)` from the measured decay rate (with the
   viscosity and active-stress slots read where they are), checked at each stride and reported or enforced.
   - (a) **Warn when a stride exceeds it** (the run's log and summary), leaving Δt the user's. *Recommended:* cheap,
     and it explains a failure if one comes; no failure here needed it.
   - (b) Sub-stride automatically. More machinery for a limit the paper's steps already satisfy.
   - (c) The fixed-point iteration (ADR 024 decision 2 (c)): not indicated: the failures do not depend on Δt.
3. **The runner already carries the motion between features.** The no-remesh harness stops on mesh distortion; the
   runner's remeshing carries ZV through four remeshes, to the zigzag's contact at t = 4.42 without tension and to
   t = 6 (the run's end) with γ = 0.02. Nothing to decide beyond (1). ZV to t = 30 at these settings is about
   6,000 strides, some 2.5 hours on one process (*inferred* from 1,790 s for 1,200 strides).
4. **E4-ZV's speed** (0.945 against vcell-core's 0.18) is a separate question for vcell-core, on Jim's word (he asked
   on 2026-11-19 that it not be filed without his approval).

## What to tell vcell-core (draft only — nothing posted)

> E4-ZS and E4-ZV's rear edges, as specified, are not resolved by refinement in vcell-fenics. Both runs are
> independent of the time step (ZS at Δt = 0.005 and 0.0025, ZV at Δt = 0.02, 0.01 and 0.005 agree to three digits
> at h = 0.1), and their large-scale motion converges in h, but the rear forms a feature as narrow as the mesh at
> every h: ZS's rear inverts into a notch at t ≈ 0.45 whose tip is one or two mesh nodes wide at h = 0.15, 0.1 and
> 0.075; ZV's flattened rear develops a node-to-node zigzag from t ≈ 1.8 whose amplitude grows as h shrinks
> (h = 0.1, 0.075, 0.05). With myosin frozen, the free edge is shape-stable (every boundary mode decays, at a rate
> ≈ β m/η that converges in h), so the feature comes from myosin focusing at the rear, which no term in the front law
> limits at short wavelengths. A line tension in the front law, −γ κ n with γ fixed, removes ZV's zigzag at γ = 0.02
> without changing its large-scale motion, and ZV then runs (with remeshing) to t = 6 in a steady translation; ZS's
> notch is reduced but not removed at γ = 0.1. **Question:** does the
> paper's model include a membrane tension or other curvature term at the cell edge (or a smoothing in its level-set
> front), and with what value? If so, E4's documents should state it; if not, E4-ZS and E4-ZV's criteria may need a
> regularization to be met by any converged solver. The recorded approximation "vcell-fenics' staggering lags v by
> one step" is also out of date: since vcell-fenics ADR 024 the motion and the species use a midpoint
> predictor-corrector, second order in Δt.
