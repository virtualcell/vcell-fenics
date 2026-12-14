# ADR 029 — A membrane species on a 3D normal-law front

**Date:** 2026-12-13
**Status:** Proposed. Not yet reviewed: an independent review is required before this goes to Jim (CLAUDE.md,
"Independent review before asking Jim for decisions"). Asked for by Jim on 2026-12-13: fix the cause of the O(1)
local dilution error on a 3D membrane that moves by `s · geom.normal`, rather than keep refusing such models.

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

- `geom.normal` on a moving membrane is `BoundaryNormal` (`backend/boundary_normal.py` 51–62): the area-weighted
  facet normal `∫_Γ n φᵢ ds` of the inside compartment's boundary, normalized at each node. The partition builds it
  at `moving_partition.py` 505 and refreshes it before each evaluation of the front (840); the single-domain ALE
  front builds it on its volume mesh (`assemble.py` 209). `coupled.py` 364 also uses it; the runner no longer routes
  to that integrator (CLAUDE.md).
- In 3D the front's displacement is `h · v` at the nodes (`moving_partition.py` 852), so the membrane's node velocity
  `w_Γ` equals the material velocity `v` (863; `multi_compartment.py` 1267–1271).
- The membrane species' form adds `−u (v + d − w_Γ)·∇_Γ q` (`multi_compartment.py` 724–730, `d` a drift); in 3D it
  vanishes, and the dilution is the moment carry alone: the species rides the nodes.
- In 2D the nodes are slid back along the moved front (ADR 014 decision 4; ADR 026 decision 2's Akima slide for a
  normal law), so `w_Γ ≠ v` and the species is transported relative to the slide.
- A native 3D model whose moving membrane reads `geom.normal` and carries species is refused
  (`runner.py` 838–866, called at 181). A VCell model is not: `normalX()`/`normalY()`/`normalZ()` import as
  `geom.normal[i]` (`tests/test_simtask.py` 357–380).
- The single-domain path takes exactly one equation (`assemble.py` 9–10). A volume species driven by its moving
  membrane reads `geom.normal` (`assemble.py` 209, 626–627); a lone membrane species (T2) on its own moving surface
  compiles its velocity without `__normal__` (631–633), so `geom.normal` there is a `CompileError`
  (`compiler.py` 229–236; *checked* by reading, not run). So no membrane species on that path reads the normal.

### The defect (*measured* 2026-12-13, `scratchpad/dilution.py`, `rho_short.py`; numbers as reported in the brief)

On a sphere `R = 0.5` expanding at `v = 0.2·geom.normal`, each node's discrete dilution rate against `2a/R`:
max error 0.44, 0.09, 0.34 at realized `h` = 0.2, 0.1, 0.05; 0.14 → 0.11 on icospheres; L2 falling about half an
order; totals exact. The manufactured membrane species' max error stalls near 5e-3 (h = 0.1, 0.05), correlated
−0.93 to −0.96 with each node's rate error. With the exact radial field at the nodes the rate error is 6e-7 and `ρ`
converges at order 2.

**Why (*inferred*, consistent with every measurement below).** At a node of valence 5 or 7 the area-weighted normal
is wrong by O(h), mostly tangentially (Meek & Walton 2000 show this order for the common vertex-normal weightings).
The nodes then slide tangentially by amounts that differ by O(h)·s from node to node, i.e. a tangential velocity
whose surface divergence is O(1), and the species, riding the nodes, sees it.

### Which velocity the species sees (*derived here*, then *measured*)

At `ρ = 1`, one move under the node velocity `w` followed by the stride's transport gives each node the dilution
rate `(M⁻¹ r)ᵢ` with `rᵢ = ∫ φᵢ ∇_Γh·w − ∫ (v − w)·∇_Γh φᵢ` (the moment carry, then the residual term above). On a
flat facet `K`, `∫_K φᵢ ∇_K·w + ∫_K w·∇_K φᵢ = ∫_∂K (w·μ_K) φᵢ`; summed over the facets the two `w` terms cancel
except at the edges, where `μ_K + μ_L ≈ θ_e n_e` (θ_e the dihedral angle), so
`rᵢ = ∫ v·∇_Γh φᵢ + Σ_e θ_e ∫_e (w·n_e) φᵢ` to leading order. **The species sees the tangential part of `v`, and of
`w` only its normal part at the edges**, which a tangential error of O(h) changes at O(h²). So the fix must give the
species a `v` whose tangential part relative to the facets is smooth; how the nodes move is secondary.

### The experiment (*measured* 2026-12-13, `scratchpad/adr029x/rates.py`, `rho_ts.py`; ≈ 1 min CPU)

`rates.py` computes the rate above for several (w, v) pairs, with no time stepping, on the realized `pm` membranes of
`tests/test_moving_partition_3d.py::_cell` (h = 0.2, 0.1, 0.05; nodes projected onto the sphere) and on icospheres
(levels 3–5), each also mapped onto an ellipsoid with semi-axes (0.6, 0.5, 0.4) under a varying normal speed
`s = 0.2 (1 + z + 1.2 xy)` (exact rate `s·H`, H the sum of the principal curvatures). Error relative to `max |s·H|`.
The fitted normals are least-squares height functions over each node's 2-ring, in the frame of the area-weighted
normal, through the node (quadratic: 5 coefficients; cubic: 9).

| (w, v) | sphere, realized h = 0.2 / 0.1 / 0.05 | sphere, icosphere 3 / 4 / 5 | ellipsoid, realized | ellipsoid, icosphere |
|---|---|---|---|---|
| now: `s·n_area`, `v = w` | 0.44 / 0.092 / 0.34 | 0.12 / 0.11 / 0.11 | 0.37 / 0.070 / 0.33 | 0.10 / 0.093 / 0.091 |
| (a) `w = s·n_area`, `v = s_K n_K` per facet | 0.38 / 0.40 / 0.42 | 0.34 / 0.34 / 0.34 | 0.31 / 0.38 / 0.33 | 0.28 / 0.28 / 0.28 |
| (b) `s·n_quad`, `v = w` | 2.0e-2 / 3.6e-3 / 1.0e-3 | 3.0e-3 / 5.7e-4 / 1.3e-4 | 0.24 / 7.0e-2 / 2.1e-2 | 3.3e-2 / 9.7e-3 / 2.5e-3 |
| (b′) `s·n_cubic`, `v = w` | 0.12 / 1.2e-2 / 4.6e-3 | 3.7e-3 / 6.7e-4 / 1.8e-4 | 0.11 / 1.4e-2 / 5.0e-3 | 5.6e-3 / 2.3e-3 / 1.1e-3 |
| (c) `w = s·n_area`, `v = s·n_quad` | 2.3e-2 / 4.2e-3 / 1.2e-3 | 3.5e-3 / 6.7e-4 / 1.6e-4 | 0.26 / 7.2e-2 / 2.1e-2 | 3.3e-2 / 9.7e-3 / 2.5e-3 |
| Max (1999) weights, `v = w` | 5e-10 / 8e-10 / 2e-9 | ≤ 4e-9 | 7.4e-2 / 2.7e-2 / 3.5e-2 | 2.6e-2 / 2.5e-2 / 2.5e-2 |
| reference: exact normal, `v = w` | 5e-10 / 8e-10 / 2e-9 | ≤ 4e-9 | 2.3e-2 / 8.2e-3 / 2.6e-3 | 5.2e-3 / 2.3e-3 / 1.1e-3 |

Max errors. The L2 errors (`rates.log`) fall with h in every row, (a)'s included; (a)'s max does not. What it shows:
- **(a), a normal-only material velocity, is worse than today and does not converge.** `v ⊥ ∇_Γh q` on every facet,
  so the species sees only the edge term, a dihedral-angle mean curvature, which is not pointwise consistent on
  irregular meshes (*inferred*; cf. Hildebrandt et al. 2006, *not read here*).
- **(c) equals (b) to two digits:** the derivation's claim, measured. The species sees `v`; the nodes' tangential
  noise does not reach it.
- **(b) converges in max:** about order 2 on the sphere, 1.7–2.0 on the ellipsoid, toward the exact normal's own
  floor, which is first order in max on the ellipsoid (the pointwise error of a P1 surface divergence, *inferred*).
- **A sphere under a uniform speed cannot tell a good normal from a bad one:** the exact normal and Max's weights are
  exact there (every facet is scaled by the same factor), and Max's weights stall at 2.5e-2 on the ellipsoid.
- Cubic beats quadratic on the ellipsoid at fine `h`; on the coarsest realized mesh it is worse (few ring points
  for 9 coefficients).

`rho_ts.py` time-steps the solver's scheme in NumPy (not the solver): `v = w`, moment carry, backward-Euler
diffusion `D = 0.1` on the moved mesh, 100 steps to `t = 0.5`, sphere expanding at `a = 0.2`, exact
`ρ = (R₀/R(t))²`. Max relative error of `ρ`:

| normal | realized h = 0.2 / 0.1 / 0.05 | icosphere 2 / 3 / 4 |
|---|---|---|
| area-weighted (now) | 2.4e-2 / 4.0e-3 / 1.8e-3 | 9.1e-4 / 9.9e-4 / 3.6e-4 |
| quadratic fit | 1.8e-3 / 1.6e-4 / 1.5e-5 | 1.9e-4 / 5.4e-6 / 2.2e-6 |
| exact | 6e-15 (the similarity again) | 8e-15 |

L2 behaves alike (`rho_ts.log`). A non-spherical time-stepped case was not run: it needs the exact surface's
evolution (decision 4 proposes one).

## Decisions

1. **The species' material velocity on a 3D normal-law front.**
   - **(a) An ALE split with a normal-only material velocity** (`v = s n_K` per facet, or `s·n` projected per facet;
     the nodes keep `s·n_area`; the 3D analogue of 2D's slide). *Measured:* O(1), non-converging, worse than today
     (table). Conservation would be kept (the transport is in conservative form), but the dilution is wrong.
   - **(b) A second-order vertex normal, `v = w`:** `geom.normal` in 3D becomes the normal of a local quadratic
     height-function fit over each node's 2-ring, in the frame (and with the orientation) of the area-weighted
     normal (Jiao & Zha 2008's approach, *not read here*). The form is unchanged (`v = w_Γ`, the transport term
     zero). *Measured:* per-node rate converging in max at about order 2 to the floor; `ρ` on the sphere better by
     about two orders at h = 0.05 and still falling. *Inferred:* the nodal `v` is then within O(h²) of the smooth
     field, which Dziuk–Elliott's ESFEM error analysis (*not read here*) asks for second order in L2.
   - **(c) Both: the mesh by `s·n_area`, the species by `s·n_quad`.** *Measured:* the species' rate equals (b)'s.
     It needs the fit anyway, adds a nonzero relative transport (`v ≠ w_Γ`, the existing conservative term), and
     leaves the nodes' tangential noise in the mesh. Useful only as the form a future slide would use.
   - **(d) BGN-type motion** (Barrett, Garcke & Nürnberg 2008, *not read here*; `core/bgn_curve.py` is 2D): it
     governs the nodes' tangential motion, i.e. `w`. The derivation and (c) show that `w`'s tangential part does
     not reach the species, so (d) would still need a smooth `v`; it is a mesh-quality choice (decision 2).
   - **Conservation (all options):** the moment carry is untouched and keeps every total to round-off; the transport
     term `∫ u (v − w_Γ)·∇_Γh q` vanishes at `q = 1`, so it moves mass, never creates it.
   - **Stability:** (b) adds no surface advection (`v = w_Γ`); no SUPG or upwinding is needed. (c)'s relative speed
     is O(h)·s (*inferred* harmless).
   - **Composition:** the normal is evaluated where `BoundaryNormal.refresh` is called today (`moving_partition.py`
     840, each half-move's start, ADR 027's `tⁿ` and `t^{n+½}`), so the midpoint rule and the predictor are
     unchanged; a pending move (ADR 028 A1) stores a displacement already made from it; after a membrane remesh
     (ADR 028 increment 2) the rings are rebuilt from the new triangles. 2D is untouched (decision 3).
   - **Where it is computed (MPI):** a 2-ring crosses ranks. Options: (i) on rank 0 through `_FrontSurface`
     (`moving_partition.py` 398–437: the triangles gathered once, the coordinates gathered per move), the rings
     built once per mesh, the normals scattered back by global index; (ii) distributed, with a second ghost layer
     (*inferred* unavailable in DOLFINx 0.10's standard ghost modes). (i) follows ADR 028 decision 6 (b); its
     cost is one extra gather and scatter per evaluation and a vectorized batch of 5 × 5 least-squares solves
     (*inferred* small next to the stride; to be timed).
   - **Degree:** quadratic by default; cubic where the ring has at least 12 points is better on the ellipsoid
     (table) — an open question for Jim.

   *Recommendation: (b), quadratic, computed on rank 0 (i), the area-weighted normal kept as the fit's frame and as
   the fallback where a ring has fewer than 6 points.*

2. **Which motion the nodes take** (separate from what the species sees).
   - (a) **The same as the species, `s·n_quad`** (with (b) above): one velocity; the nodes' tangential motion becomes
     smooth (node-to-node differences O(h²)·s instead of O(h)·s), which should slow the triangles' degradation that
     ADR 028 decision 4 measured (*inferred*, to be measured on the furrow).
   - (b) **`s·n_area` (today's)**, with the species on `s·n_quad` (decision 1 (c)): no gain for the species, the
     noise kept.
   - (c) **A tangential redistribution** (a slide, or BGN): ADR 028 decision 4 measured that a slide on fixed
     connectivity does not hold the furrow's triangles and chose the membrane remesh (increment 2) as the renewal.
     If one is built later, (c)'s measurement says its species form is ready: `v` smooth, `w_Γ` free.

   *Recommendation: (a).*

3. **Scope.**
   - (a) The partition's moving membrane in 3D only (what lifts the refusal).
   - (b) **Every 3D `BoundaryNormal` the runner reaches:** the partition and the single-domain ALE front, so that
     `geom.normal` means one thing in 3D. The single-domain front carries no membrane species that reads it (Context), so
     there it changes only the nodes' tangential noise (decision 2), not an accuracy the tests measure.
   - **Bulk species near the front** are *inferred* unaffected either way: at rest, they are transported relative to
     the mesh (`multi_compartment.py` 717–723), so at an interior node the carry and the transport cancel exactly
     (`∫ φᵢ ∇·w − ∫ w·∇φᵢ = ∫_∂ (w·n) φᵢ = 0`); at a front node only `w·n_K` enters, which a tangential error of
     O(h) changes at O(h²).
   - **Other readers of the front's velocity:** none found in the bulk forms (*checked*: `membrane_velocity` and
     `stride_v` are read only by the membrane species' term, `multi_compartment.py` 608–639, 724–730, 1211);
     membrane sources read the traces, not `v`.
   - **Not in scope:** 2D (the polygon normal converges, measured 2026-12-13; ADR 026's corner rule and slide stay);
     `coupled.py`'s integrators (not routed); `geom.mean_curvature` on a moving membrane (the fit could supply it;
     not decided here).

   *Recommendation: (b), the partition first; the single-domain front in the same change if `_FrontSurface`'s gather
   serves it, else as a follow-up.*

4. **Verification** (what must pass before decision 5).
   - **The rate test, fast (unit):** `rates.py` as a test on icospheres and realized meshes, sphere under a uniform
     speed and ellipsoid under a varying one: the fitted normal's max angle error falls at ≥ 1.7; the per-node rate's
     max error falls at ≥ 1.5 and, below h = 0.2, stays within 10× the exact normal's floor (8× measured at 0.05). It catches what a sphere alone cannot
     (Max's weights pass the sphere and fail here).
   - **The manufactured expanding sphere** with `a·geom.normal` (`_manufactured`, `tests/test_moving_partition_3d.py`
     411–455, its velocity switched to the normal law): `ρ`'s max and L2 errors at order ≥ 1.8 between h = 0.1 and
     0.05. A sphere test, so necessary, not sufficient.
   - **A non-uniform normal law with a known surface:** a sphere translating at `c` while expanding at `a`, moved by
     `(a + c·n)·geom.normal`. The exact surface is the sphere centred at `c t` of radius `R₀ + a t`; the normal speed
     varies over it; the exact dilution is `(a + c·n)·2/R`. A manufactured `ρ` gets its source from the normal time
     derivative and this dilution, written with the exact `n = (x − c t)/R` (not `geom.normal`). Same orders.
   - **Conservation:** every total to round-off (the existing tests' tolerance), with and without remeshes.
   - **MPI:** two ranks equal one to 1e-10 (the fit runs on rank 0 on the same gathered data).
   - **The remesh:** the non-uniform case run through increment 1's refills; after increment 2, through a membrane
     remesh.
   - **VCell:** a 3D SimulationTask whose front calls `normalX()`…`normalZ()` with a membrane species runs (a 3D
     variant of `tests/test_simtask.py` 357–380).
   - **2D unchanged:** the 2D partition and single-domain tests bit-identical.

   *Recommendation: all of these; the two manufactured cases in the integration set, the rest in the fast suite.*

5. **The refusal.**
   - (a) **Remove `_refuse_a_3d_normal_law_with_membrane_species`** (`runner.py` 838–866) and its test (`test_
     moving_partition_3d.py` 709) once decision 4 passes; VCell imports are covered by the same code, since they
     reach `geom.normal`. The run summary names the normal (`3D geom.normal: quadratic fit over the 2-ring`), as
     ADR 027 decision 6 names the scheme.
   - (b) Keep it for creased membranes (CSG unions, SurfaceNets images), where a fit smooths the crease. 3D image
     partitions are refused anyway (`_refuse_a_3d_image_partition`); a CSG crease is a question for Jim.

   *Recommendation: (a).*

## Not decided here

- Whether VCell's 3D normal laws with membrane species should be refused **until** this lands (increment 1 refuses
  native ones only; Jim's question of 2026-12-13).
- A normal law at a crease or corner in 3D (2D has ADR 026's entropy corner rule); the fit's behaviour there.
- `geom.mean_curvature` on a moving membrane, which the same fit could provide.
- Whether VCell's moving-boundary solver evaluates `normalX()` in 3D at all (*not checked* in `../vcell-mbsolver`).

## Review

Not yet reviewed.

## References

- **This repository**, branch `feat/028-increment-1` at `17c8523`: `backend/boundary_normal.py`,
  `backend/moving_partition.py`, `backend/multi_compartment.py`, `backend/assemble.py`, `backend/compiler.py`,
  `runner.py`, `tests/test_moving_partition_3d.py`, `tests/test_simtask.py`; ADRs 014, 015, 026, 027, 028.
  Scripts kept outside the repository (session scratchpad): `dilution.py`, `rho_short.py` (the defect),
  `adr029x/rates.py`, `adr029x/rho_ts.py` and their logs (this note's experiment).
- **[Meek & Walton 2000]** Meek DS, Walton DJ. On surface normal and Gaussian curvature approximations given data
  sampled from a smooth surface. *Comput. Aided Geom. Des.* 17:521–543 (2000).
  - *Not read here;* cited from memory. *Use:* the vertex-normal weightings are first order on general meshes.
- **[Max 1999]** Max N. Weights for computing vertex normals from facet normals. *J. Graphics Tools* 4(2):1–6
  (1999). *Not read here.* *Use:* the weights exact on a sphere, measured above as the sphere test's blind spot.
- **[Jiao & Zha 2008]** Jiao X, Zha H. Consistent computation of first- and second-order differential quantities for
  surface meshes. *Proc. ACM Symp. Solid and Physical Modeling* 159–170 (2008). *Not read here.* *Use:* the
  least-squares local polynomial fit of decision 1 (b) and its order.
- **[Hildebrandt et al. 2006]** Hildebrandt K, Polthier K, Wardetzky M. On the convergence of metric and geometric
  properties of polyhedral surfaces. *Geom. Dedicata* 123:89–112 (2006). *Not read here.* *Use:* discrete mean
  curvature converges only weakly in general, the *inferred* reason for decision 1 (a)'s measured failure.
- **[Dziuk & Elliott 2007]** Dziuk G, Elliott CM. Finite elements on evolving surfaces. *IMA J. Numer. Anal.*
  27:262–292 (2007). *Not read here.* *Use:* ESFEM, the nodes moved by the smooth velocity; the *inferred* order.
- **[Elliott & Styles 2012]** Elliott CM, Styles V. An ALE ESFEM for solving PDEs on evolving surfaces. *Milan J.
  Math.* 80:469–501 (2012). *Not read here.* *Use:* the ALE split of decision 1 (a) and (c).
- **[Barrett, Garcke & Nürnberg 2008]** Barrett JW, Garcke H, Nürnberg R. On the parametric finite element
  approximation of evolving hypersurfaces in R³. *J. Comput. Phys.* 227:4281–4307 (2008). *Not read here*
  (as in ADR 028). *Use:* decision 1 (d) and 2 (c).
