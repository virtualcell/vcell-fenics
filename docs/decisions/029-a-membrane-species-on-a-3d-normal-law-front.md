# ADR 029 — A membrane species on a 3D normal-law front

**Date:** 2026-12-13, revised the same day after one independent review (3 major, 1 minor–major, 5 minor findings and
a list of missing decisions; addressed below)
**Status:** Accepted (Jim, 2026-12-13): decisions 1–9 as recommended — 1 (b), 2, 3, 4, 5 (the 1-ring quadratic fit and its failure policy), 6, 7 (VCell's 3D normal laws with membrane species refused until this lands), 8, 9 (`geom.mean_curvature` left unbound). Reviewed once. Asked for by Jim on 2026-12-13: fix the cause of the O(1) local dilution error
on a 3D membrane that moves by `s · geom.normal`, rather than keep refusing such models.

**Builds on:**
- ADR 014 decisions 1 and 4 (*checked*, `014-*.md` 72–82, 132–146): a membrane species rides the membrane's material
  velocity `v`; the membrane's nodes may slide, and the species is transported relative to the slide; "in 3D,
  `w_mesh = v` on the membrane (no slide)".
- ADR 015 (*checked* through `multi_compartment.py` 1036–1075): every mesh move carries each species' nodal moments,
  `M⁺u⁺ = M⁻u⁻`, so every total is kept to round-off.
- ADR 027 decisions 1 and 2 (*checked* through `multi_compartment.py` 1243–1271): the explicit midpoint rule for a
  prescribed front, the normal evaluated afresh at `tⁿ` and `t^{n+½}`; the membrane forms read `v = F₂` and
  `w_Γ = (D₁,Γ + D₂,Γ)/Δt`, equal in 3D.
- ADR 028 (accepted, Amendment 1 accepted 2026-12-12) and its increment 1 (branch `feat/028-increment-1` at `17c8523`,
  not merged): the 3D partition, the rank-0 front surface (`_FrontSurface`), the pending move made by node
  identity, and the refusal this note removes. Decision 1 (c2) names "a smooth local reconstruction of the old
  surface (a quadric …)" for increment 2's membrane remesh (`028-*.md` 275–277).

Code citations are to `feat/028-increment-1` at `17c8523` unless marked.

## Context

### What runs today (*checked* in the source)

- On a moving membrane, `geom.normal` is `BoundaryNormal` (`backend/boundary_normal.py` 51–62): the area-weighted
  facet normal `∫_Γ n φᵢ ds` of the inside compartment's boundary, normalized at each node. The partition builds it
  at `moving_partition.py` 505 and refreshes it before each evaluation of the front (840); the single-domain ALE
  front builds it on its volume mesh (`assemble.py` 209, bound at 626–627).
- `geom.normal` is bound elsewhere to other objects, which this note does not change (decision 3):
  `cell_force_balance.py` 213 (`ufl.FacetNormal`, for a T9 member's boundary tractions, reached by the runner),
  `unknown_motion.py` 360 and `coupled.py` 210, 376 (curvature-projection or surface normals of drivers the runner
  does not route to for a prescribed front).
- In 3D the front's displacement is `h · v` at the nodes (`moving_partition.py` 852), so the membrane's node velocity
  `w_Γ` equals the material velocity `v` (863; `multi_compartment.py` 1267–1271).
- The membrane species' form adds `−u (v + d − w_Γ)·∇_Γ q` (`multi_compartment.py` 724–730, `d` a drift); in 3D it
  vanishes, and the dilution is the moment carry alone: the species rides the nodes.
- In 2D `v` is the P1 nodal `s·n_polygon` and only the nodes are slid (`moving_partition.py` 845–852 and
  `_front_move`; ADR 014 decision 4, ADR 026 decision 2), so `w_Γ ≠ v` and the species is transported relative to
  the slide: an ALE split with a smooth nodal `v`, decision 1 (c) below.
- A native 3D model whose moving membrane reads `geom.normal` and carries species is refused
  (`runner.py` 838–866, called at 181). A VCell model is not: `normalX()`/`normalY()`/`normalZ()` import as
  `geom.normal[i]` (`tests/test_simtask.py` 357–380). `tests/test_partition_remesh_3d.py` 413 records the defect
  as a known limitation.
- The single-domain path takes exactly one equation (`assemble.py` 9–10). A volume species driven by its moving
  membrane reads `geom.normal`; a lone membrane species (T2) on its own moving surface compiles its velocity without
  `__normal__` (631–633), so `geom.normal` there is a `CompileError` (`compiler.py` 229–236; *checked* by reading,
  not run). No membrane species on that path reads the normal.

### The defect (*relayed* from the 2026-12-13 study, `scratchpad/dilution.py`, `rho_short.py`; not re-run here)

On a sphere `R = 0.5` expanding at `v = 0.2·geom.normal`, each node's discrete dilution rate against `2a/R`:
max error 0.44, 0.09, 0.34 at realized `h` = 0.2, 0.1, 0.05; 0.14 → 0.11 on icospheres; L2 falling about half an
order; totals exact. The manufactured membrane species' max error stalls near 5e-3 (h = 0.1, 0.05), correlated
−0.93 to −0.96 with each node's rate error. With the exact radial field at the nodes the rate error is 6e-7 and `ρ`
converges at order 2.

**Why (*inferred*, consistent with every measurement below).** At a node of valence 5 or 7 the area-weighted normal
is wrong by O(h), mostly tangentially (Meek & Walton 2000 report this order for the common vertex-normal
weightings). The nodes then slide tangentially by amounts that differ by O(h)·s from node to node: a tangential
velocity whose surface divergence is O(1), which the species, riding the nodes, sees.

### Which velocity the species sees (*derived here*, then *measured*)

At `ρ = 1`, one move under the node velocity `w` followed by the stride's transport gives each node the dilution
rate `(M⁻¹ r)ᵢ` with `rᵢ = ∫ φᵢ ∇_Γh·w − ∫ (v − w)·∇_Γh φᵢ` (the moment carry, then the residual term above). On a
flat facet `K`, `∫_K φᵢ ∇_K·w + ∫_K w·∇_K φᵢ = ∫_∂K (w·μ_K) φᵢ`; summed over the facets the two `w` terms cancel
except at the edges, where `μ_K + μ_L ≈ θ_e n_e` (θ_e the dihedral angle), so
`rᵢ = ∫ v·∇_Γh φᵢ + Σ_e θ_e ∫_e (w·n_e) φᵢ` to leading order. **The species sees the tangential part of `v`, and of
`w` only its normal part at the edges**, which a tangential error of O(h) changes at O(h²). So the fix is a `v` whose
nodal values are those of a smooth field to O(h²); how the nodes move is secondary. The review confirmed the
derivation and the measurement (c) ≈ (b) below.

### The experiments (*measured* 2026-12-13; `scratchpad/adr029x/`; ≈ 3 min CPU in all)

**The meshes.** "Realized" is the `pm` membrane of `tests/test_moving_partition_3d.py::_cell` at h = 0.2, 0.1, 0.05
(76, 310, 1249 nodes), its nodes projected onto the sphere; the **"realized ellipsoid" is that sphere mesh scaled by
(1.2, 1, 0.8)** onto semi-axes (0.6, 0.5, 0.4), not a Netgen ellipsoid. Icospheres (levels 3–5) are scaled the same
way, and also onto the thin ellipsoids (0.6, 0.5, 0.1) and (0.6, 0.5, 0.05). On an ellipsoid the normal speed varies,
`s = 0.2 (1 + z + 1.2 xy)`, exact rate `s·H` (H the sum of the principal curvatures); errors relative to `max |s·H|`.

**The normals.** `n_area` (today's); `n_q2`, a quadratic height-function fit (5 coefficients, through the node, in
the frame of `n_area`) over the 2-ring; `n_q1`, the same fit over the 1-ring (valence ≥ 5); `n_c2`, a cubic over the
2-ring; Max's (1999) weights; the exact normal.

**Per-node rate, max error** (`rates.py`, `guard*.py`; no time stepping):

| (w, v) | sphere, realized h = 0.2 / 0.1 / 0.05 | sphere, icosphere 3 / 4 / 5 | ellipsoid, realized | ellipsoid, icosphere |
|---|---|---|---|---|
| now: `s·n_area`, `v = w` | 0.44 / 0.092 / 0.34 | 0.12 / 0.11 / 0.11 | 0.37 / 0.070 / 0.33 | 0.10 / 0.093 / 0.091 |
| (a) `w = s·n_area`, P0 `v = s_K n_K` | 0.38 / 0.40 / 0.42 | 0.34 / 0.34 / 0.34 | 0.31 / 0.38 / 0.33 | 0.28 / 0.28 / 0.28 |
| `s·n_q2`, `v = w` | 2.0e-2 / 3.6e-3 / 1.0e-3 | 3.0e-3 / 5.7e-4 / 1.3e-4 | 0.24 / 7.0e-2 / 2.1e-2 | 3.3e-2 / 9.7e-3 / 2.5e-3 |
| (c) `w = s·n_area`, `v = s·n_q2` | 2.3e-2 / 4.2e-3 / 1.2e-3 | 3.5e-3 / 6.7e-4 / 1.6e-4 | 0.26 / 7.2e-2 / 2.1e-2 | 3.3e-2 / 9.7e-3 / 2.5e-3 |
| `s·n_c2`, `v = w` | 0.12 / 1.2e-2 / 4.6e-3 | 3.7e-3 / 6.7e-4 / 1.8e-4 | 0.11 / 1.4e-2 / 5.0e-3 | 5.6e-3 / 2.3e-3 / 1.1e-3 |
| **(b) `s·n_q1`, `v = w`** | 1.1e-2 / 1.2e-3 / 5.4e-4 | 5.0e-4 / 1.1e-4 / 2.7e-5 | 7.2e-2 / 2.3e-2 / 8.6e-3 | 1.1e-2 / 3.3e-3 / 1.3e-3 |
| Max (1999) weights, `v = w` | 5e-10 / 8e-10 / 2e-9 | ≤ 4e-9 | 7.4e-2 / 2.7e-2 / 3.5e-2 | 2.6e-2 / 2.5e-2 / 2.5e-2 |
| exact normal, `v = w` | 5e-10 / 8e-10 / 2e-9 | ≤ 4e-9 | 2.3e-2 / 8.2e-3 / 2.6e-3 | 5.2e-3 / 2.3e-3 / 1.1e-3 |

The L2 errors (`rates.log`, `guard2.log`) fall with h in every row, (a)'s included; (a)'s max does not. The (b) rows
use `guard2.py`'s guard (decision 5), which kept the 1-ring fit at every node of these meshes.

**Thin ellipsoids** (icosphere 3 / 4 / 5; `guard.py`, `guard2.py`, and the review's `rev029/thin.py`, which this
reproduces). Rate max error:

| semi-axes | `n_area` | `n_q2` | `n_q1`, guard (ii) of decision 5 | 1-ring, curvature-span guard → `n_area` | exact normal |
|---|---|---|---|---|---|
| (0.6, 0.5, 0.1) | 0.15 / 0.10 / 0.099 | 0.77 / 0.32 / 0.087 | 0.30 / 0.10 / 0.027 | 0.16 / 0.10 / 0.099 | 0.085 / 0.013 / 0.005 |
| (0.6, 0.5, 0.05) | 0.38 / 0.15 / 0.10 | 0.80 / 0.84 / 0.34 | 0.44 / 0.33 / 0.11 | 0.38 / 0.15 / 0.10 | 0.35 / 0.090 / 0.014 |

What the experiments show:
- **(a) with a P0 per-facet `v` fails, and the failure is the P0 discretisation's, not the ALE split's.** A per-facet
  normal is orthogonal to `∇_Γh q` on its facet, so the species sees only the edge term, a dihedral-angle mean
  curvature, not pointwise consistent on irregular meshes (*inferred*; cf. Hildebrandt et al. 2006, *not read
  here*). (a) would also need a DG0 vector space for `v`, which the form does not have.
- **An ALE split helps exactly when `v` is smooth:** (c) equals the `n_q2` row to two digits.
- **The fit's stencil is what matters.** The 2-ring quadratic spans 2h–3h; on the coarse realized ellipsoid and on
  thin ellipsoids it is worse than `n_area` (angle 0.19 vs 0.098 rad at realized h = 0.2; rate 0.77 vs 0.15 on
  (0.6, 0.5, 0.1)). The 1-ring quadratic is better on every case and converges in max on the resolved ones at about
  order 2 on the sphere (icospheres) and 1.4–1.7 on the ellipsoid, within 3.3× of the exact normal's own floor (first order in
  max on the ellipsoid: the pointwise error of a P1 surface divergence, *inferred*).
- **Where the mesh does not resolve the curvature, nothing converges yet.** The rim of (0.6, 0.5, 0.1) has curvature
  radius 0.1²/0.6 ≈ 0.017 against edges of 0.075 / 0.038 / 0.019; even the exact normal errs by 0.085 at level 3.
  There `n_q1` is worse than `n_area` at level 3, equal at 4, four times better at 5; on (0.6, 0.5, 0.05) (radius
  0.004) worse at every level measured (0.11 vs 0.10 at level 5). **A guard falling back to `n_area` where the fit's span × curvature exceeds 0.5
  reproduces `n_area`'s stall** (0.099 at level 5), falling back at 15–34 % of the nodes.
- **A sphere under a uniform speed cannot tell a good normal from a bad one:** the exact normal and Max's weights
  are exact there (every facet is scaled by the same factor); Max's weights then stall at 2.5e-2 on the ellipsoid.

**Time stepping, in a NumPy model of the scheme** (`rho_ts.py`, `rho_ts2.py`; *not the solver*): `v = w`, the front
moved by explicit Euler (not ADR 027's midpoint rule), moment carry, backward-Euler diffusion `D = 0.1` on the moved
mesh, 100 steps to `t = 0.5`, a sphere expanding at `a = 0.2`, exact `ρ = (R₀/R(t))²`. Max relative error of `ρ`:

| normal | realized h = 0.2 / 0.1 / 0.05 | icosphere 2 / 3 / 4 |
|---|---|---|
| `n_area` (now) | 2.4e-2 / 4.0e-3 / 1.8e-3 | 9.1e-4 / 9.9e-4 / 3.6e-4 |
| `n_q2` | 1.8e-3 / 1.6e-4 / 1.5e-5 | 1.9e-4 / 5.4e-6 / 2.2e-6 |
| `n_q1` | 8.8e-4 / 6.6e-5 / 5.3e-6 | 2.1e-5 / 6.8e-6 / 5.5e-7 |
| exact | ≤ 8e-15 (the similarity) | ≤ 8e-15 |

L2 alike (`rho_ts2.log`). The logs' "total" column compares the final discrete area with `4πR₀²`: it is the
inscribed polyhedron's initial area deficit carried along, **not a conservation check** (conservation is
structural, decision 1). No non-spherical case was time-stepped; decision 6 makes one the primary test.

## Decisions

1. **The species' material velocity on a 3D normal-law front.**
   *What this decision does and does not decide* (added at acceptance, after Jim's question of 2026-12-13): the O(h)
   error of today's area-weighted normal at irregular nodes (valence 5 or 7, where the facet normals' errors do not
   cancel) is the defect, and **every option below except (a) removes it** by giving the species a second-order normal
   (a quadratic fit is O(h²) whatever the valence, given ≥ 5 points). The choice between (b) and (c) decides only how
   the *nodes* move: with the fitted normal too (b), or with today's normal and the tangential difference transported
   out of the species (c); the species' accuracy is the same (*measured*, the experiments above). What remains after
   the fit is the per-node rate's O(h) floor that even the exact normal has on a curved P1 surface (*measured* on the
   ellipsoid icospheres, ≈ first order), which converges, unlike today's stall.
   - **(a) An ALE split with a P0 normal-only `v`** (`s_K n_K` per facet; the nodes keep `s·n_area`). *Measured:*
     O(1), non-converging; needs a DG0 `v`. Rejected.
   - **(b) A second-order vertex normal, `v = w`:** `geom.normal` on a 3D moving membrane becomes the normal of a
     local quadratic height-function fit (Jiao & Zha 2008's approach, *not read here*) over the node's 1-ring, in the
     frame and orientation of `n_area`, under decision 5's guard. The form is unchanged (`v = w_Γ`, the transport
     term zero). *Measured:* the per-node rate converges in max on resolved meshes (table); `ρ` in the NumPy model
     better by 2.5 orders at realized h = 0.05.
   - **(c) An ALE split with a smooth `v`: `v = s·n_fit`, `w = s·n_area`** — the 2D arrangement in 3D. *Measured:*
     the species' rate equals (b)'s. It needs the same fit, makes `v ≠ w_Γ` (the existing conservative term then
     acts, a relative speed O(h)·s), and leaves the nodes' O(h) tangential noise in the mesh.
   - **(d) BGN-type motion** (Barrett, Garcke & Nürnberg 2008, *not read here*; `core/bgn_curve.py` is 2D): it
     governs `w`'s tangential part, which by the derivation does not reach the species; it would still need (b)'s
     `v`. A mesh-quality choice (decision 2).
   - **Conservation (all options):** the moment carry is untouched and keeps every total to round-off; the transport
     term `∫ u (v − w_Γ)·∇_Γh q` vanishes at `q = 1`, so it moves mass, never creates it.
   - **Stability:** (b) adds no surface advection; no SUPG or upwinding. (c)'s relative advection is O(h)·s
     (*inferred* harmless).
   - **Composition:** the normal is evaluated where `BoundaryNormal.refresh` is called today (`moving_partition.py`
     840: each half-move's start, ADR 027's `tⁿ` and `t^{n+½}`), so the midpoint rule and the predictor are
     unchanged; a pending move (ADR 028 A1) stores a displacement already made from it; after a membrane remesh
     (ADR 028 increment 2) the rings are rebuilt.

   *Recommendation: (b).* (b) and (c) give the species the same accuracy; (b) is one velocity, no new term acting,
   and smooth node motion (decision 2); (c) is kept as the form a later slide would use.

2. **Which motion the nodes take.**
   - (a) **The same as the species, `s·n_q1`:** the nodes' tangential motion becomes smooth (node-to-node differences
     O(h²)·s instead of O(h)·s), which should slow the degradation ADR 028 decision 4 measured (*inferred*, to be
     measured on the furrow).
   - (b) **`s·n_area` (today's)**, the species on `s·n_q1` (decision 1 (c)).
   - (c) **A tangential redistribution** (a slide, or BGN): ADR 028 decision 4 measured that a slide on fixed
     connectivity does not hold the furrow's triangles and chose increment 2's membrane remesh; if one is built
     later, its species form is (c) of decision 1.

   *Recommendation: (a).*

3. **Scope.**
   - **Changed:** the nodal `BoundaryNormal` where it is a front's velocity in 3D: the partition (`moving_partition.py`
     505) and the single-domain ALE front (`assemble.py` 209). The single-domain front carries no membrane species
     that reads it (Context), so there it changes the nodes' tangential motion only, and the values of
     `tests/test_backend_front_on_membrane.py`'s 3D cases (`test_an_expanding_front_grows_at_its_normal_speed_and_
     keeps_the_mass[3]`, 123–139; the normal's direction, 109–121), which must still pass (*inferred*: a
     tolerance of 1e-2 on the size, the mass exact).
   - **Unchanged, by decision:** `cell_force_balance.py` 213's `FacetNormal` (a T9 member's tractions, integrated on
     facets, where the facet normal is the right object); `unknown_motion.py` 360 and `coupled.py` 210, 376 (their
     own drivers' curvature or surface normals). So `geom.normal` keeps several discrete meanings in 3D; this note
     changes the one a prescribed front moves by.
   - **2D:** unchanged (the polygon normal converges, *relayed* from the 2026-12-13 study; ADR 026 stays).
   - **Bulk species near the front** are *inferred* unaffected: at rest, they are transported relative to the mesh
     (`multi_compartment.py` 717–723), so at an interior node the carry and the transport cancel exactly
     (`∫ φᵢ ∇·w − ∫ w·∇φᵢ = ∫_∂ (w·n) φᵢ = 0`); at a front node only `w·n_K` enters, which a tangential error of
     O(h) changes at O(h²).
   - **Other readers of the front's velocity:** none in the bulk forms (*checked*: `membrane_velocity` and `stride_v`
     are read only by the membrane species' term, `multi_compartment.py` 608–639, 724–730, 1211).

   *Recommendation: the partition and the single-domain front in one change; the other bindings unchanged.*

4. **Where it is computed, and its cost (MPI).** A 1-ring crosses ranks only at partition boundaries, but the fit
   needs every neighbour's coordinates.
   - (a) **On rank 0**, through `_FrontSurface` (`moving_partition.py` 400–437), which today only gathers: the
     triangles once per mesh, the coordinates per move. New code: the rings built once per mesh (topology is fixed
     between remeshes) and **a scatter of the normals back by global index**. *Measured:* the per-node Python loop
     takes 0.6 s at 10,242 nodes (both rings built and fitted), paid at each normal evaluation, two per stride
     (three with a predictor). Plan: cache the rings, and batch the fits as stacked 5 × 5 normal equations
     (`np.linalg.solve` over padded rings): *inferred* tens of milliseconds.
   - (b) **Distributed**, with the ghost layer's coordinates (DOLFINx's shared-facet ghosting gives the cells that
     share a facet; a membrane node's whole 1-ring on its owner is *not checked*).

   *Recommendation: (a), vectorized, timed in the implementation on the 3D furrow.*

5. **The fit's stencil, degree and failure policy.**
   - **Stencil and degree:** 1-ring quadratic (recommended: the smallest span, best on every measured case); 2-ring
     quadratic (worse where `h` is coarse against the curvature); 2-ring cubic (better than the 2-ring quadratic on
     the ellipsoid at fine `h`, worse at coarse, and needs ≥ 9 neighbours).
   - **Failure policy.** Options: (i) a curvature-span guard (span × fitted curvature > 0.5 → `n_area`): *measured* to
     reproduce `n_area`'s stall on thin features, so it buys nothing; (ii) **structural guards only**: valence < 5 →
     the 2-ring fit; a rank-deficient system, or a fit more than 0.35 rad (20°) from `n_area` (a fold, a crease, a
     mesh that does not resolve the surface) → `n_area` for that node; *measured* (`guard2.py`): fires at 32 of 642
     nodes on (0.6, 0.5, 0.05) level 3, none elsewhere; (iii) refuse a run whose membrane is under-resolved.
   - **A resolution diagnostic** in any case: the largest `h·κ` (fitted span × fitted curvature) and the count of
     fallback nodes, per move, in the run summary, with a warning above `h·κ = 1`, where the measured thin-feature
     errors exceed `n_area`'s.
   - **Creases** (CSG unions, image membranes): no normal exists at a crease; `n_area` and the fit both round it.
     The 20° guard keeps today's behaviour at sharp creases (*inferred*). A crease rule for a 3D normal law (2D has
     ADR 026's entropy corner rule) is not decided here.

   *Recommendation: 1-ring quadratic; policy (ii); the diagnostic and warning.*

6. **Verification** (what must pass before decision 8).
   - **Primary, discriminating: a translating ellipsoid** moved by `(c·n)·geom.normal`. A rigid translation's normal
     speed is `c·n`, so the exact surface is the ellipsoid centred at `c t`; the speed varies over it, the exact
     dilution is `(c·n)·H`, and no sphere-exact normal passes by accident. Manufactured `ρ = 1 + t²` (uniform), source
     `2t + (1 + t²)(c·n)H` with `n` and `H` the exact ellipsoid's at `x − c t`, written as expressions of position
     (not `geom.normal`). `ρ`'s max and L2 errors at order ≥ 1.8 in L2 and ≥ 1 in max over two refinements, short
     `t` (normal-only motion slides the nodes along the body; *inferred* the mesh lasts a fraction of a semi-axis of
     travel). Netgen-meshed analytic ellipsoid, not a scaled sphere.
   - **The per-node rate test (fast, unit):** `rates.py` as a test on icospheres and realized meshes, sphere and
     ellipsoid: the fitted normal's max angle error at order ≥ 1.7; the rate's max error falling, within 5× the
     exact normal's floor below h = 0.2 (3.3× measured; the 2-ring fit's 8.6× would not pass); the thin cases as a
     regression on the guard and diagnostic, not on order.
   - **The manufactured expanding sphere** with `a·geom.normal` (`_manufactured`, `tests/test_moving_partition_3d.py`
     411–455): order ≥ 1.8 in max and L2. Necessary, not sufficient.
   - **Conservation:** every total to round-off, with and without remeshes. **MPI:** two ranks equal one to 1e-10.
     **The remesh:** the ellipsoid case through increment 1's refills; after increment 2, through a membrane remesh.
   - **VCell:** a 3D SimulationTask whose front calls `normalX()`…`normalZ()` with a membrane species runs (a 3D
     variant of `tests/test_simtask.py` 357–380). **2D:** the 2D tests bit-identical.
   - **The known-limitation test inverted:** `tests/test_partition_remesh_3d.py` 413 asserts, with the fitted
     normal, that the per-node max error falls with h.

   *Recommendation: all of these; the ellipsoid and sphere runs in the integration set, the rest in the fast suite.*

7. **Until this lands: VCell's 3D normal laws with membrane species.** Increment 1 refuses native ones only (Jim,
   2026-12-13). (a) Leave VCell's running, with the O(1) local error; (b) **refuse them too**, by the same check on
   the imported `geom.normal`, naming `normalX()`…`normalZ()` in the message.

   *Recommendation: (b):* the error is the same, and a VCell user cannot see it. (Whether VCell's moving-boundary
   solver evaluates these in 3D at all is *not checked*.)

8. **Removing the refusal.** (a) **Remove `_refuse_a_3d_normal_law_with_membrane_species`** (`runner.py` 838–866)
   and its tests (`test_moving_partition_3d.py` 709, with decision 7's VCell variant) once decision 6 passes, for
   native and VCell models alike; the run summary names the normal (`3D geom.normal: quadratic fit over the 1-ring`)
   and decision 5's diagnostic, as ADR 027 decision 6 names the scheme. (b) Keep it for creased membranes.

   *Recommendation: (a)*, decision 5's guard and warning covering creases.

9. **`geom.mean_curvature` on a moving membrane** (today a `CompileError` outside a mechanics solve). (a) **Leave it
   unbound**; (b) bind the same fit's curvature (the trace of its Hessian; first order at best at the nodes,
   *inferred*); (c) a weak projection `κ = H·n`, as the mechanics assembler does.

   *Recommendation: (a)* until a model asks for it; then (b), measured as decision 6 measures the normal.

## Not decided here

- A crease or corner rule for a 3D normal law (decision 5).
- Whether the fit's nodal motion (decision 2 (a)) delays ADR 028's membrane-quality stop; measured on the furrow in
  the implementation.

## Review

One independent review (2026-12-13), which confirmed the derivation, the (c) ≈ (b) measurement, conservation, the
code paths, ADR 027's composition and the table's orders. Every finding was checked and is addressed.

| # | Severity | Finding | Response |
|---|---|---|---|
| 1 | major | (a) was a straw man: a P0 `v` has zero divergence per facet; the 2D analogue is (c), not (a); say whether (b) or (c). | Confirmed (`moving_partition.py` 845–852: 2D's `v` is P1 nodal, only `w` slid). (a) reframed as the P0 discretisation's failure; (c) named as 2D's arrangement; (b) recommended with reasons (decision 1). |
| 2 | major | The guard misses the real failure: the 2-ring fit is worse than `n_area` on thin ellipsoids and coarse meshes. | Reproduced (thin table). Measured the 1-ring fit: better on every case. Measured a curvature-span guard: it reproduces `n_area`'s stall. Decision 5: 1-ring, structural guards, a resolution diagnostic, creases. |
| 3 | major | No non-spherical time-stepped case; the translating-expanding sphere is still a sphere. | Agreed. Decision 6's primary test is a translating ellipsoid under `(c·n)·geom.normal`, with a manufactured `ρ`. Not run here. |
| 4 | minor–major | "`geom.normal` means one thing in 3D" is wrong (`cell_force_balance.py` 213, `unknown_motion.py` 360, `coupled.py` 210/376); list the 3D single-domain tests. | Confirmed. Claim withdrawn; decision 3 lists each binding and decides it; the tests named. |
| 5 | minor | `rho_ts.py` is a NumPy model with an explicit-Euler front; its "total" is the polyhedral area error. | Confirmed; said so. |
| 6 | minor | The "realized ellipsoid" is a scaled sphere mesh. | Confirmed; said so. |
| 7 | minor | `_FrontSurface` only gathers; the scatter is new; the Python fit is ~0.5 s at 10,242 nodes, 2–3× per stride. | Confirmed (0.6 s measured); decision 4 gives the cost and the plan. |
| 8 | minor | The 10× threshold is tight (8.6× at h = 0.1); invert `test_partition_remesh_3d.py` 413. | Confirmed for the 2-ring fit; the 1-ring's worst is 3.3×, the bound tightened to 5×; the inversion added (decision 6). |
| 9 | minor | Mark the defect's numbers as relayed. | Done. |
| 10 | — | Missing decisions: mean curvature, VCell meanwhile, the fit's failure policy, quadratic vs cubic. | Decisions 5, 7 and 9 added. |

## Implementation notes (2026-12-13, branch `feat/029-fitted-normal`)

Built as decided; the deviations and choices the decisions left open:

1. **The failure policy is decision 5 (ii)'s text, not `guard2.py`'s.** `guard2.py` retried the 2-ring after a
   rejected 1-ring fit; the code fits the 1-ring (the 2-ring only below valence 5) and falls back to `n_area` on a
   rank-deficient or > 20° fit. On every resolved mesh measured neither fires, so the measured rows are unchanged;
   on (0.6, 0.5, 0.05) level 3 the fallback count is the same 32 nodes.
2. **Rank deficiency** is decided on the singular values of the design matrix, its coordinates scaled by the fit's
   span: the smallest below **1e-3** of the largest, a condition number above 1e3 (`fitted_normal._RANK_TOLERANCE`).
   A valence-4 octahedron node's 2-ring is rank-deficient this way (four distinct offsets for five coefficients),
   and keeps `n_area`. The first build used 1e-8; the review (finding 2) noted that a valence-5 node's fit is an
   exactly determined 5 × 5 system, so a sliver-like stencil could keep slopes far off within 20°. *Measured*
   (s_min/s_max per node): its smallest is 0.22–0.34 on the realized sphere and ellipsoid at h = 0.2 / 0.1 / 0.05
   (valence-5 nodes 0.24–0.37), 0.26–0.29 on icospheres 3–5, 0.23–0.30 on the translating ellipsoid's membrane
   after its run and remesh (h = 0.1, 0.05; t = 0.4), and 2.4e-2 and 6.1e-3 on the unresolved thin ellipsoids
   (0.6, 0.5, 0.1) and (0.05) at level 3. So 1e-3 changes no node on any measured mesh (the fallback counts are
   0 everywhere and 32 on (0.05), at 1e-8, 1e-4 and 1e-3 alike), and the convergence is unchanged; it rejects a
   stencil some two orders worse-conditioned than the worst unresolved one. Chosen over sending ill-conditioned
   valence-5 nodes to the 2-ring, which would depart from decision 5's letter and which nothing measured needs.
7. **A failure on rank 0** (a non-finite coordinate or normal, checked before the SVD, or any error in the fit) is
   broadcast, and every rank raises `NormalFitFailed` by name, instead of the other ranks waiting in the scatter
   (review finding 1).
8. **A membrane moving alone by `geom.normal`** (its species the model's only ones) goes to the single-domain moving
   path, which has no volume mesh to take a normal from; the runner now refuses it by name before realizing anything
   (`_refuse_a_normal_law_on_a_lone_moving_membrane`, 2D and 3D), in place of the compiler's message about mechanics
   solves (review finding 5).
3. **The diagnostic's `h·κ`** is the largest over every full-rank fit, the ones the 20° guard rejects included
   (the conservative reading: a fold warns). It is recorded at each evaluation (two or three per stride), not per
   move; the summary gives the run's largest `h·κ` and the largest fallback count of one evaluation
   (`normal_fit_h_kappa_max`, `normal_fit_fallback_nodes_max`), and `normal_3d` names the normal (decision 8).
   **The warning threshold stays at h·κ = 1** (Jim, 2026-12-14), although a coarse run warns: the (0.6, 0.5, 0.4)
   ellipsoid at h = 0.3 reaches h·κ ≈ 1.5.
4. **The fit runs only when the front reads `geom.normal`** (`mentions_normal`), on both paths: a front given as an
   x-expression (the 3D furrow) pays nothing and is unchanged.
5. **The single-domain front** has no `_FrontSurface`; there the same rank-0 fit (`SurfaceFit`) is built inside
   `BoundaryNormal(fitted=True)` over the volume mesh's exterior facets. Its other callers (`coupled.py`) keep
   `fitted=False`.
6. **Composition.** Every evaluation of the partition's front law goes through `MovingPartition.prepare` (both
   half-moves of the midpoint rule and the predictor's re-evaluation), which fits after the area normal is copied;
   `prepare_given` (a pending move) evaluates nothing. A remesh builds a new partition, so new stencils.

**Measured** (the tests in `tests/test_fitted_normal.py`, `tests/test_fitted_normal_3d.py`,
`tests/test_partition_remesh_3d.py`):
- Per-node rate through `MovingPartition.prepare`, realized sphere h = 0.2 / 0.1 / 0.05: 1.07e-2 / 1.21e-3 / 5.39e-4
  (the table's (b) row reproduced through the solver). Realized ellipsoid: 7.2e-2 / 2.25e-2 / 8.6e-3, within 2.8× and
  3.3× of the exact normal's floor below h = 0.2. Icosphere ellipsoid 1.1e-2 / 3.3e-3 / 1.3e-3; angle order 1.98.
- The expanding sphere (`a · geom.normal`, one remesh): ρ max 2.01e-3 / 4.73e-4 / 1.10e-4, L2 1.64e-3 / 4.08e-4 /
  1.01e-4 at h = 0.2 / 0.1 / 0.05: orders 2.11 (max) and 2.02 (L2) on the last refinement.
- The translating ellipsoid (the primary test; Netgen ellipsoid (0.6, 0.5, 0.4), `c = (0.2, 0.1, 0.15)`, t = 0.4,
  strides 2 / 4 / 8, one remesh at t = 0.2): ρ max 4.15e-2 / 1.19e-2 / 2.64e-3, L2 1.21e-2 / 3.51e-3 / 8.58e-4 at
  h = 0.2 / 0.1 / 0.05: orders 1.80 / 2.18 (max) and 1.78 / 2.03 (L2). The test asks ≥ 1.8 of both on the last
  refinement, tighter than decision 6's ≥ 1 in max.
- Conservation through a remesh: ρ and the bulk total kept to 1e-15 relative.
- 2D: a 2D normal-law partition run and a 2D single-domain front, every array equal to `origin/main`'s (9b6ea02).
- The 3D single-domain sphere growth (`test_backend_front_on_membrane.py`): the size error went from 5.3e-5 to
  3.2e-6; its 3D tolerance tightened from 1e-2 to 2e-5, which the area-weighted normal fails.
- **Cost** at 10,242 nodes (one rank): the study's per-node loop 0.55 s per evaluation; now 38 ms (gather, batched
  SVD fit, scatter), the stencils 14 ms once per mesh.

## References

- **This repository**, branch `feat/028-increment-1` at `17c8523`: `backend/boundary_normal.py`,
  `backend/moving_partition.py`, `backend/multi_compartment.py`, `backend/assemble.py`, `backend/compiler.py`,
  `backend/cell_force_balance.py`, `backend/unknown_motion.py`, `backend/coupled.py`, `runner.py`,
  `tests/test_moving_partition_3d.py`, `tests/test_partition_remesh_3d.py`, `tests/test_backend_front_on_membrane.py`,
  `tests/test_simtask.py`; ADRs 014, 015, 026, 027, 028. Scripts kept outside the repository (session scratchpad):
  `dilution.py`, `rho_short.py` (the defect), `adr029x/rates.py`, `guard.py`, `guard1.py`, `guard2.py`, `rho_ts.py`,
  `rho_ts2.py` and their logs; the review's `rev029/thin.py`.
- **[Meek & Walton 2000]** Meek DS, Walton DJ. On surface normal and Gaussian curvature approximations given data
  sampled from a smooth surface. *Comput. Aided Geom. Des.* 17:521–543 (2000). *Not read here;* cited from memory.
  *Use:* the vertex-normal weightings are first order on general meshes.
- **[Max 1999]** Max N. Weights for computing vertex normals from facet normals. *J. Graphics Tools* 4(2):1–6
  (1999). *Not read here.* *Use:* the weights exact on a sphere, measured above as the sphere test's blind spot.
- **[Jiao & Zha 2008]** Jiao X, Zha H. Consistent computation of first- and second-order differential quantities for
  surface meshes. *Proc. ACM Symp. Solid and Physical Modeling* 159–170 (2008). *Not read here.* *Use:* the
  least-squares local polynomial fit of decisions 1 (b) and 5.
- **[Hildebrandt et al. 2006]** Hildebrandt K, Polthier K, Wardetzky M. On the convergence of metric and geometric
  properties of polyhedral surfaces. *Geom. Dedicata* 123:89–112 (2006). *Not read here.* *Use:* discrete mean
  curvature converges only weakly in general, the *inferred* reason for decision 1 (a)'s measured failure.
- **[Dziuk & Elliott 2007]** Dziuk G, Elliott CM. Finite elements on evolving surfaces. *IMA J. Numer. Anal.*
  27:262–292 (2007). *Not read here.* *Use:* ESFEM, the nodes moved by the smooth velocity.
- **[Elliott & Styles 2012]** Elliott CM, Styles V. An ALE ESFEM for solving PDEs on evolving surfaces. *Milan J.
  Math.* 80:469–501 (2012). *Not read here.* *Use:* the ALE split of decision 1 (a) and (c).
- **[Barrett, Garcke & Nürnberg 2008]** Barrett JW, Garcke H, Nürnberg R. On the parametric finite element
  approximation of evolving hypersurfaces in R³. *J. Comput. Phys.* 227:4281–4307 (2008). *Not read here*
  (as in ADR 028). *Use:* decisions 1 (d) and 2 (c).
