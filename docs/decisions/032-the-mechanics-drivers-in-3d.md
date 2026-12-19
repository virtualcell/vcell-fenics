# ADR 032 — The mechanics drivers in 3D: unknown motion, Stokes/FSI/multiphase, Cahn–Hilliard

**Date:** 2026-12-19
**Status:** Proposed. Not yet reviewed. Asked for by Jim on 2026-12-18. The verification matrix's rows 13 (unknown
motion, curvature forces), 14 (Stokes / FSI / multiphase) and 15 (Cahn–Hilliard) are 2D only and "driver only"
(`docs/overview.md` 147–149). Jim's direction: these are **not** deferred. "I will add mechanics to vcell math
description when we have a solver." So the solver comes first, and VCell's math gains the constructs after.

**Would amend:** the module docstrings' scope lines (`unknown_motion.py` 45–48; `cahn_hilliard.py` 46–48; `fsi.py`
54–56, which this note's X5 contradicts in 3D); `docs/modeling/multiphase-cytoplasm-ale.md`'s status ("None of it is
reachable from the CLI", 12–13) once increment M1 routes the first template.

**Reuses without re-deciding** (ADR 031, accepted 2026-12-19, on branch `docs/adr-031-moving-cell-3d` at `617bc61`,
*checked*):
- the **facet normal** for weak-form tractions and tension, and the fitted normal (ADR 029) for nodal motion (ADR 031
  decision 2);
- **MUMPS** for every direct solve of a force balance, in serial too (decision 2 (iv) (b));
- the six rigid modes in 3D (decision 5);
- the remesh on rank 0 with its outcome broadcast (ADR 028 decision 6, ADR 025 decision 3.1 (b));
- the 3D MMS harness on fixed domains (`mms/README.md` "3D fixed domains": nested, not re-meshed, levels).

Everything marked *checked* was read in the source at `origin/main` `8766b05`. *Measured* means run here
(2026-12-19), with scripts in the session's `scratchpad/adr032x/` (not committed). Everything else is *inferred*.

## Context

### What each row is today (*checked*)

**Row 13: unknown motion, curvature forces** (`backend/unknown_motion.py`, 483 lines)
- **What it models.** One closed membrane, a codim-1 mesh with no bulk, moves by a velocity solved from a
  `weak_form` force balance (`assemble_unknown_motion`, 308–400). An optional T2 receptor dilutes with it
  (`_build_receptor`, 403–455, with the conservative ALE time term). The force balance may read `geom.normal` and
  `geom.mean_curvature`. Those come from a weak projection `∫κ·φ = ∫∇_Γ X : ∇_Γ φ` (122–161), oriented from the ordered
  loop's signed area (`_orient`, 167–182).
- **The step is staggered and explicit in the geometry** (`UnknownMotionProblem.step`, 102–119): project κ, solve the
  force balance, move by `dt·v`. `redistribute=True` switches to the 2D BGN scheme (`core/bgn_curve.py`, through
  `bgn_curve_mesh.bgn_redistribute_membrane`). With a receptor, the BGN step is split in two: the normal flow with
  dilution, then a tangential re-node with a conservative 1D remap (`_BGNReceptorMotion`, 202–284).
- **3D is refused by name for curvature only.** `_CurvatureProjection.__init__` raises "a consistently oriented
  surface normal is not implemented yet" (139–145). `test_curvature_on_a_3d_membrane_is_refused_by_name`
  (`tests/test_backend_unknown_motion.py` 353) tests that refusal. A 3D force balance with no curvature is not
  refused, but no test runs one (*inferred* from the code: nothing else in the path reads the dimension).
  `ordered_membrane_loop` (used by `_orient` and the BGN paths) is a 2D loop walk.
- **Verification.** The MMS `unknown_motion_receptor_dilution` (order ≈ 2, `mms/README.md` 51–54). Curvature flow is
  first order against `r² = r₀² − 2σt/η` (test file, 169–191).

**Row 14: Stokes / FSI / multiphase**
- **`stokes.py`.** Taylor–Hood P2/P1 under four boundary treatments: Dirichlet (56–111), Nitsche normal slip
  (114–183), traction (186–240), and surface tension as `−γ∮ inner(I − n⊗n, ∇v)` with the facet normal (243–303).
  All solve with `DIRECT_MUMPS`. All are written in `gdim`.
  - **The pressure is pinned at `pressure_to_mixed[0]`** (97, 171), a *local* index. On n ranks that pins n dofs.
    `multiphase.py` 187 does the same.
- **`stokes_hdiv.py`.** BDM/DG with a strong `v·n`. The boundary dofs are located with entity dimension **1**
  (`locate_dofs_topological(..., 1, facets)`, 97): facets in 2D, edges in 3D.
- **`multiphase.py`.** A two-phase mixture `[P2, P2, P1]` with interphase drag and a mixture pressure (113–262),
  written in `gdim`.
- **`fsi.py`.** The cell interior is one mesh, and the membrane is its exterior boundary.
  - Each step solves Stokes, then moves the mesh by `dt·v` on the boundary, harmonically extended
    (`_harmonic_displacement` / `_apply_displacement`, 76–101). There is no remesh and no quality check.
  - Species ride along with `relative_advection` and the bulk dilution `c ∇·v_carrier` (209–255, 258–472).
  - The docstring claims the volume is "conserved (to the O(dt) forward-Euler integration error)" (54–56).
- **Tests.** All 2D: `test_backend_stokes.py`, `test_fsi_stokes_mms.py` (Taylor–Hood orders on the unit square),
  `test_backend_fsi.py` (19 tests: Laplace fixed point, ellipse relaxation at area held to 1 %, species),
  `test_backend_multiphase.py`, `test_backend_stokes_hdiv.py`. None runs on more than one rank.

**Row 15: Cahn–Hilliard** (`backend/cahn_hilliard.py`)
- **The scheme.** A mixed `(φ, μ)` P1–P1 Newton solve, θ-scheme, Eyre's convex splitting (148–202). The solve is
  `direct_lu` (195): PETSc's native LU in serial, MUMPS on several ranks (`linear_solvers.py` 84–92). The free energy
  and the integrals reduce over ranks (84–92).
- **It is already a formalism template.** `cahn_hilliard` (`formalism/templates.py` 161–176): slots `mobility`,
  `interface_width` and `well_height`, volume subdomains, time-dependent. `run_cahn_hilliard` and
  `iter_cahn_hilliard` drive it from a MathDescription (264–321).
- **Tests.** 2D: conservation, energy decay, the tanh interface, the dispersion relation, Gibbs–Thomson
  (`tests/test_backend_cahn_hilliard.py`, 18 tests).

### How each is reached (*checked*)
- **The runner routes none of them.** `runner.run` sends a T9 model to the force balance and everything else to the
  moving, multi-compartment or single-mesh paths (`runner.py` 167–190).
- **On the single-mesh path, `assemble` refuses every template but T1 and T2** (`assemble.py` 67, 561–563): "backend
  v1 supports templates [...], not 'cahn_hilliard'". A `weak_form` equation is refused there too. Unknown motion is
  refused at 640–643 ("unknown motion are later increments"). So a Cahn–Hilliard or unknown-motion model through the
  CLI stops by name (*inferred*: the path was read, not run).
- **The formalism.**
  - T6–T8 (Stokes, elasticity, hyperelasticity) are sketched for v2 only (`declarative-formalism.md` §1.4.3, 461–469;
    Appendix B.1). The same section says the Stokes/FSI drivers "solve these physics as Python entry points but are
    not templates".
  - Unknown motion is in the formalism (§1.10.3), with the force balance written as a `weak_form` (§1.5). Its §1.10.3
    "Practical v1 caveat" admits that.
  - `cahn_hilliard` is registered and "runs through `run_cahn_hilliard`, not through `assemble()` or the CLI" (2279).
- **The contract with VCell** (Jim, 2026-10-08, `docs/modeling/cell-mechanics/README.md` 41): VCell owns math
  generation and emits *templated* equations that this repository verifies. Weak forms are a development tool. So
  rows 13 and 14 need templates before VCell can reach them. Row 15 has one already.

### The experiments (*measured*; one process unless stated, one thread, about 12 minutes of CPU in all)

**X1. Mean-curvature flow of a closed triangulated surface: three schemes** (`mcf3d.py`, pure NumPy/SciPy). The
surface is a jittered Fibonacci sphere (the convex hull, as ADR 031 X1). `m = 1`, so `V = −2/R` and
`R² = R₀² − 4t`. The three schemes:
- **explicit:** today's 2D unknown-motion step in 3D. κ is the lumped weak Laplacian of position, then `X += dt·m·κ`.
- **Dziuk:** `M X^{n+1}/dt + m A X^{n+1} = M X^n/dt`, on the geometry of step n [Dziuk 1991]. This is also T9's
  semi-implicit tension (ADR 018 decision 5).
- **BGN:** the coupled `(X^{n+1}, κ)` system with the normal velocity `= m κ`. The normal is the mass-lumped
  area-weighted vertex normal [Barrett, Garcke & Nürnberg 2008], the 3D analogue of `core/bgn_curve.py`.

The sphere at `t = 0.1`. The error is the mean radius minus the exact radius:

| nodes (h) | scheme | dt = 0.01 | 0.005 | 0.0025 | 0.00125 | worst triangle quality at the end |
|---|---|---|---|---|---|---|
| 800 (0.125) | BGN | 7.3e-3 | 2.8e-3 | 4.0e-4 | −8.6e-4 | 0.41 → 0.47 (start 0.40) |
| 800 | Dziuk | 9.1e-3 | 4.7e-3 | 2.4e-3 | 1.2e-3 | 0.37 → 0.30 |
| 3200 (0.063) | BGN | 8.7e-3 | 4.3e-3 | 1.9e-3 | 7.2e-4 | 0.28 → 0.30 (start 0.28) |
| 3200 | Dziuk | 9.2e-3 | 4.7e-3 | 2.4e-3 | 1.2e-3 | 0.27 → 0.23 |

- **Both semi-implicit schemes are first order in `dt`**, and stable at `dt` up to 2.5 h².
- **The explicit scheme is stable only below about 0.1–0.2 h².** At `dt/h²` = 0.1, 0.2, 0.4, 0.8 the radii's spread
  over the nodes at `t = 0.1` was 4e-3, 0.10, 0.28, 0.82 (800 nodes) and 8e-3, 0.13, 0.19, 0.52 (3200 nodes).
- **The schemes differ on an ellipsoid, not on a sphere.** Take the axes (1, 0.6, 0.4) and flow to `t = 0.06`, where
  the volume falls from 1.00 to 0.19–0.21. BGN keeps the mesh: the worst quality goes 0.19 → 0.23 (dt 0.002) or 0.25
  (dt 0.0005), and the longest-to-shortest edge ratio 15 → 14 or 13. Dziuk degrades it: 0.19 → 0.084 or 0.069, edge
  ratio 15 → 50 or 65.

**X2. Taylor–Hood Stokes in 3D, unchanged** (`drivers3d.py stokes`). `solve_incompressible_stokes` on the unit cube,
`u* = curl(0, 0, sin πx sin πy sin πz)`, `p* = cos πx sin πy · z`:

| n | dofs | ‖u − u*‖ | ‖p − p*‖ | ‖∇·u‖ | wall (assembly + MUMPS) |
|---|---|---|---|---|---|
| 4 | 2,312 | 2.59e-2 | 2.54e-1 | 0.42 | 1.0 s |
| 8 | 15,468 | 3.14e-3 | 2.05e-2 | 0.12 | 3.2 s |
| 12 | 49,072 | 9.26e-4 | 4.88e-3 | 0.052 | 5.3 s |
| 16 | 112,724 | 3.90e-4 | 1.88e-3 | 0.030 | 18.2 s |

- Velocity order 3.0 (12 → 16). Pressure 3.3 there, above P1's 2, so still pre-asymptotic.
- **On two ranks the velocity errors are unchanged, but the pressure's are not**: 2.075e-2 against 2.054e-2 (n = 8),
  4.891e-3 against 4.876e-3 (n = 12). That is the per-rank pin (Context). Each rank drops one continuity equation, so
  two ranks drop two, where one is redundant (*inferred* mechanism; the difference is measured).

**X3. H(div) Stokes in 3D** (`drivers3d.py hdiv`). `solve_incompressible_stokes_hdiv_slip` on a cube raises
`RuntimeError: Entity-to-cell connectivity has not been computed. Missing dims 1->3`, from the entity dimension 1 at
`stokes_hdiv.py` 97. It is a 2D-only line, not a numerical limit.

**X4. Cahn–Hilliard in 3D, unchanged** (`drivers3d.py ch`).
- **Setup.** `solve_cahn_hilliard` on the unit cube, `M = 1`, `W = 1`, `ε = 0.08`, the mode
  `½ + 0.005 cos πx cos πy cos πz` (`k = √3 π`). The exact rate is `σ = Mk²(W − ε²k²)` = 23.998. Four calls of 25
  steps at `dt = 2e-4`.

| n | dofs | solver | growth rate | error | `∫φ` drift | s / step |
|---|---|---|---|---|---|---|
| 16 | 9,826 | native LU | 24.200 | +0.84 % | 1.1e-14 | 1.60 |
| 16 | 9,826 | MUMPS | 24.200 | +0.84 % | 1.2e-14 | 0.63 |
| 24 | 31,250 | MUMPS | 24.041 | +0.18 % | 2.2e-14 | 2.00 |
| 16, two ranks | 9,826 | MUMPS (`direct_lu` picks it) | 24.200 | +0.84 % | 1.8e-15 | 1.10 |

- The 3D dispersion relation holds and converges.
- The cost is the problem: a resolved interface (`δ = ε/√(2W)`) in a cell-sized box needs fine `h` in three
  dimensions.

**X5. The force-balance FSI step in 3D, unchanged** (`fsi3d.py`). `step_force_balance_fsi`, `γ = 0.5`, screening 1, on
a unit ball (gmsh, only here; `src/` stays gmsh-free) and on a volume-preserving prolate stretch `(1.3, 1.3^−½, 1.3^−½)`.

| h | P2 velocity dofs | ball: mean p (exact 2γ/R = 1) | ball: max\|v\| | ellipsoid: volume change per step (dt = 0.02) | s / step |
|---|---|---|---|---|---|
| 0.25 | 7,365 | 1.0074 | 4.8e-2 | −0.21 % | 2.9 |
| 0.18 | 18,276 | 1.0035 | 6.0e-2 | −0.15 % | 1.9 |
| 0.13 | 45,498 | 1.0015 | 4.0e-2 | −0.11 % | 5.1 |

- **The Laplace pressure converges.**
- **The equilibrium ball's spurious velocity does not fall with `h`.**
- **The ellipsoid relaxes, with the area falling monotonically, but it loses volume.** Over 25 steps of 0.02 at
  h = 0.25 it lost 5.18 %, and over 50 steps of 0.01 also 5.18 %. The loss is independent of `dt` and about first
  order in `h` (0.21 : 0.15 : 0.11 against h 0.25 : 0.18 : 0.13). So the docstring's "O(dt)" (`fsi.py` 54–56) is not
  what limits it in 3D.
- **Two candidate causes, neither separated here** (*inferred*):
  - the mesh moves by the P1 interpolant of a P2 velocity whose net flux vanishes only before interpolation;
  - the spurious tangential velocity along a polyhedral boundary cuts its corners.
- The 2D test's 1 % bound at h = 0.06 is consistent with the same `O(h)` loss (*inferred*).

## Decisions

1. **Scope and order among the three rows.**
   - **What each needs, from the experiments:**
     - **Row 15 (Cahn–Hilliard)** runs in 3D unchanged, conserving to round-off and matching the 3D dispersion relation
       (X4). Its template exists. What is missing is the runner's route, the bundle, 3D and MPI tests, and the solver
       choice (decision 3.4). It is **a thin wrapper away**.
     - **Row 14, fixed domain (Stokes, multiphase)** runs in 3D at the design order (X2). It has two 2D-only defects:
       the per-rank pressure pin (X2) and H(div)'s entity dimension (X3). It is **a few lines away**.
     - **Row 14, moving (FSI)** runs in 3D, but its volume loss is `O(h)` (X5) and it has no remesh, so a 3D cell
       stops when its mesh tangles. It **needs new numerics:** a volume-consistent mesh move, and a remesh reusing ADR
       025's 3D single-domain path.
     - **Row 13 (unknown motion)** needs a 3D curvature scheme. The explicit one has a stability limit near 0.1–0.2 h²
       (X1), and the 2D orientation and loop walk do not carry over. It also needs a 3D conservative re-node for its
       receptor. It **needs the most new numerics.**
   - **Options:**
     - **(a) By effort:** 15, then 14 fixed, then 14 moving, then 13. Each increment lands a matrix ✓ before the next
       begins.
     - (b) By what VCell's math is likely to gain first. Stokes (T6) and a membrane's curvature motion are the mechanics
       families on the roadmap (`declarative-formalism.md` Appendix B.1); a phase field is not. That puts 14, 13, 15.
     - (c) All three at once in separate PRs.
   - *Recommendation: (a).* It also serves (b)'s concern. Row 14's fixed-domain step comes second, and it is the solver
     a T6 template would compile to, so its formalism note can start as soon as that step lands. Row 15 first costs
     little and gives VCell one mechanics-adjacent template it could emit now (decision 2).

2. **How each becomes reachable from a model.**
   - **Options:**
     - **(a) Templates, each decided in its own formalism note** (CLAUDE.md: a change to the formalism starts as its
       own note). The runner routes a template once its solver is verified in 3D and under MPI.
     - (b) Route the existing `weak_form` and unknown-motion models through the runner as they are. That is rejected
       as VCell's interface: the 2026-10-08 contract makes weak forms a development tool.
     - (c) Driver-specific CLI flags (`--driver fsi`). They put a solver choice where a model belongs.
   - **What (a) means per row:**
     - **Row 15:** no formalism change. The runner routes the existing `cahn_hilliard` template (a route, a bundle
       writer for `φ`, the refusals for what the template lacks). That is a solver change inside ADR 011's contract,
       decided here as increment M1.
     - **Row 14:** a **T6 note** after M2. It needs:
       - the slot envelope (viscosity, screening, forcing, the pressure as an internal multiplier as `μ` is for
         Cahn–Hilliard);
       - how a cell's interior with a tense boundary composes with motion kind `unknown`;
       - whether it shares T9's surface slots (`tension`, `traction`, `templates.py` 154–158).
       The two-phase mixture is a later slot of T6 or its own template; that note decides which.
     - **Row 13:** a **note on curvature-driven membrane motion** after M4. Two candidates, recorded and not decided:
       - (i) `geom.mean_curvature` in a front's velocity law. That is VCell's existing moving-boundary construct. ADR
         029 decision 9 left `geom.mean_curvature` unbound "until a model asks for it". A curvature term would then
         need the semi-implicit treatment of decision 3.1, not the explicit front update (X1's limit);
       - (ii) a membrane force-balance template (drag, tension, normal pressure) whose solution is the motion.
   - *Recommendation: (a).* The note posts the two formalism notes when their increments land, not before.

3. **The 3D numerics, per driver.**
   1. **Curvature and its stability (row 13).**
      - (a) The explicit projection with a 3D orientation (the sign of the enclosed volume, as `membrane_shape` orients
        a closed surface). Rejected: stable only below about 0.1–0.2 h² (X1). That is 4e-4 at h = 0.063.
      - (b) Dziuk's scheme. Stable and first order, but the mesh degrades on a non-spherical surface: the edge ratio
        went 15 → 50–65 on the ellipsoid (X1).
      - **(c) BGN for surfaces:** a new `core/bgn_surface.py` beside `bgn_curve.py`, pure NumPy/SciPy on the gathered
        surface. Stable, first order, and the mesh kept (X1). It solves a system of 4N unknowns for N nodes.
        - Its normal is the scheme's own lumped area-weighted normal, not ADR 029's fitted normal. The scheme's
          stability and its tangential behaviour depend on that choice (*inferred* from the scheme's structure;
          [BGN 2008] *not read here*).
        - The receptor keeps the 2D decomposition (`_BGNReceptorMotion`): the normal flow with dilution, then the
          tangential re-node with a conservative surface transfer, `core.surface_transfer.SurfaceTransfer` (ADR 028
          increment 2b's, already 3D).
        - A lone membrane's renewal (`core.surface_remesh.remesh_surface`, the same increment's) when BGN alone does
          not keep it.
      - (d) ADR 029's fitted curvature (its decision 9 (b)) as the force. It is explicit, so it has (a)'s limit. It is
        the right tool for a curvature that a *reaction* reads (curvature-sensing proteins), not for the motion.
      - *Recommendation: (c)* for the motion, and the general staggered force balance (`step`, 114–119) kept for
        non-curvature laws. A mixed law (curvature plus other forces) takes the curvature part implicitly in BGN and the
        rest explicitly, as `_calibrate_mobility` already ties BGN's mobility to the force balance (287–305).
   2. **Stokes solvers in 3D (row 14).**
      - **(a) MUMPS, as today** (`DIRECT_MUMPS`, consistent with ADR 031 decision 2 (iv) (b)). 18 s at 113k dofs
        (X2), about 5 s a step at 45k (X5). A cell at h ≈ 0.1 is about 50–100k P2/P1 dofs (*inferred* from X5's
        ball).
      - (b) A block preconditioner: MINRES with AMG on the velocity block (rigid-mode near-null space as ADR 031 X4)
        and a pressure-mass Schur approximation. It needs a non-convergence policy and acceptance of iterative
        round-off in the moved positions (ADR 031 decision 6's argument).
      - *Recommendation: (a)*. (b) gets its own note when a run passes about 200k dofs, and each FSI run logs its dofs
        and solve time.
   3. **FSI mesh motion, volume and remeshing (row 14, moving).**
      - **Remeshing:** the FSI cell is one mesh whose boundary is the membrane. So it is ADR 025's 3D single-domain
        path (`backend/remesh_3d.py`, rank 0, with `supermesh_transfer_3d` for its species), not ADR 028's partition.
        A cell in a medium with species is the partition, and it is not in this note's scope.
      - **Volume** (X5). The options:
        - (a) accept and record the loss;
        - (b) restore the volume after each move by a normal offset, as `remesh_3d` step 6 does at a remesh;
        - (c) move the boundary nodes by a displacement whose swept volume equals `dt∮v·n` facet by facet (a
          GCL-type move);
        - (d) a P2 (isoparametric) geometry.
      - *Recommendation:* M3 first separates X5's two candidate causes: the same run with the mesh moved by the P2
        velocity's exact facet fluxes, and the spurious current measured against `h` on a Netgen ball with its
        vertices on the sphere. Then (c) if the interpolation is the cause, and (b) as the fallback. The choice is
        recorded in M3's notes. (d) is out of scope: no other path here carries a curved geometry.
      - **H(div) in 3D:** the entity dimension becomes `tdim − 1` (X3), with a 3D test. Nothing else changes.
   4. **Cahn–Hilliard's cost in 3D (row 15).** The fourth-order split is dimension-free, so it does not change, and nor
      does the convex splitting. The cost is the 3D grid at a resolved `δ`.
      - **(a) MUMPS for its Newton solve**, `direct_lu` → `DIRECT_MUMPS` (2.5× faster at 9.8k dofs, X4), as ADR 031
        decided for the force balance.
      - (b) An iterative block solver (GMRES with an AMG-based preconditioner for the `(φ, μ)` block). A later note,
        if a 3D run needs more than about 200k dofs.
      - (c) Adaptivity. Out of scope.
      - *Recommendation: (a)*, with the run's dofs and time per step logged, and the summary warning when `h > δ/2`
        (the resolution the 2D tanh test needs is the reference, *inferred*).

4. **MPI, per driver.**
   - **Row 15:** parallel already. Two ranks reproduce one rank's growth rate and conserve to 2e-15 (X4). Needs only a
     2-rank test.
   - **Row 14, fixed:** **the pressure pin** (`stokes.py` 97, 171; `multiphase.py` 187). The options:
     - (a) pin one *global* dof: the rank that owns it passes it, every other rank passes an empty array;
     - (b) a PETSc constant-pressure null space instead of a pin.
     - *Recommendation: (a)*. It is the smallest change, and MUMPS's behaviour on a singular system is not relied on.
     - Then a 2-rank test against one rank, to round-off (X2's `n = 8` velocity already agrees).
   - **Row 14, moving:** `_apply_displacement` maps dofs to geometry nodes per rank with a k-d tree (`fsi.py` 89–95),
     over local arrays with ghosts (*inferred* correct; tested in M3). The harmonic extension is CG + GAMG, parallel.
     The remesh is on rank 0 (ADR 025). The volume correction (decision 3.3) reduces over ranks.
   - **Row 13:** the membrane is gathered to rank 0 for the BGN solve and scattered back, as ADR 029's `SurfaceFit`
     does (decision 4 (a)). The surface has a few thousand nodes, so a serial sparse direct solve of 4N unknowns is
     small against the gather (*inferred*). The receptor's T2 solve stays parallel. This also lifts row 13's 2D serial
     limit: `ordered_membrane_loop` is gathered the same way.
   - **Comparison targets** follow ADR 031 decision 6: node by node to 1e-9 before the first remesh, and integrals
     after it.

5. **Verification.**
   - **Row 15, 3D:**
     - the dispersion relation (X4's case, to 2 % at n = 24);
     - `∫φ` to 1e-12;
     - monotone energy;
     - the 3D tanh profile of a planar interface;
     - **Gibbs–Thomson in 3D**, the droplet's `μ` shift scaling as `2/R` (the sum of the principal curvatures)
       against 2D's `1/R`;
     - 2 ranks against 1.
     - The template has no `source` slot, so a manufactured solution needs a test-only forcing argument on
       `solve_cahn_hilliard`. Exact solutions suffice for the ✓, and the forcing hook gets an MMS case (E).
   - **Row 14, fixed:**
     - the 3D Taylor–Hood orders (X2's case, at levels 8, 12, 16; velocity ≥ 2.7, pressure ≥ 1.8);
     - the multiphase manufactured solution in 3D;
     - H(div) in 3D: `‖v·n‖` on the boundary and `‖∇·v‖` to round-off;
     - 2 ranks against 1.
   - **Row 14, moving:**
     - the ball's Laplace pressure `2γ/R` converging (X5);
     - the ellipsoid relaxing with the area monotone and the volume to the tolerance M3 decides (decision 3.3);
     - species conserved to 1e-12 through moves and a remesh;
     - 2 ranks against 1.
   - **Row 13:**
     - the sphere's `R² = R₀² − 4mt`, first order in `dt` (X1);
     - the ellipsoid's mesh quality bounded (X1's case);
     - a receptor on the shrinking sphere, uniform and conserved: `ρ = ρ₀ (R₀/R)²` exactly;
     - the MMS `unknown_motion_receptor_dilution` in 3D on the nested ball (`mms/README.md`'s harness);
     - 2 ranks against 1.
   - **Refusals tested by name:** what each increment does not lift.
   - *Recommendation: yes.*

6. **Increments and their order.** Each increment is one PR, and each lifts only its own refusals.

   | # | What lands | Matrix cells | Effort (*inferred*) |
   |---|---|---|---|
   | M1 | Row 15 in 3D and on 2 ranks; MUMPS; the runner routes `cahn_hilliard` with a bundle | row 15: 3D, MPI ✗ → ✓; From VCell "driver only" → ~ (the runner routes it; VCell does not yet emit it) | small (2–3 days) |
   | M2 | Row 14 on fixed domains in 3D and on 2 ranks: the pin, H(div)'s dimension, the 3D Stokes and multiphase tests | row 14: 3D, MPI ✗ → ~ (fixed domains) | small (2–3 days) |
   | M3 | Row 14 moving in 3D: the volume diagnosis and fix, the remesh through ADR 025's 3D path, species, MPI | row 14: 3D, MPI ~ → ✓ | medium (1–2 weeks) |
   | M4 | Row 13 in 3D: `core/bgn_surface.py`, the rank-0 gather, the 3D signed curvature, the receptor's 3D re-node and renewal, MPI | row 13: 3D R → ✓, MPI ✗ → ✓ | large (2–3 weeks) |

   - **Not yet decided:** the T6 note after M2, and the curvature-motion note after M4 (decision 2). The "From VCell"
     cells of rows 13 and 14 move only when VCell emits those templates.
   - *Recommendation: yes,* in this order. M1 and M2 are independent and may run in parallel.

## Not decided here

- **The templates themselves:** T6 and the curvature-motion construct (decision 2), each its own formalism note.
- **Navier–Stokes, elasticity and hyperelasticity (T7, T8).** Nothing in the code solves them today.
- **A cell in a medium with species under FSI** (the partition, ADR 028), and the two-phase mixture's per-phase
  closed-cell normal matching ("Open seam", `multiphase-cytoplasm-ale.md` §9).
- **Iterative solvers** for Stokes and Cahn–Hilliard (decisions 3.2 and 3.4), until a run's size asks for them.
- **Approach C** (the regularizing phase-field membrane, `approaches.md` §C). Row 15 is the *resolved* condensate use
  (`cahn_hilliard.py` 16–27), and its 3D solver is a prerequisite for C, not C itself.
- **Bending (Willmore) forces** on a 3D membrane. BGN has a fourth-order analogue [BGN 2008] (*not read here*).

## Questions for Jim

1. Order (a), effort first (15 → 14 fixed → 14 moving → 13), or (b), value to VCell's math first (14 → 13 → 15)?
2. Row 15 through the runner (M1) means a `cahn_hilliard` model in a SimulationTask would run if VCell emitted one.
   Is that wanted now, or should the route stay off until VCell has a phase-field construct?
3. For row 13's eventual template: a curvature term in VCell's existing front velocity law (decision 2, (i)), or a
   membrane force-balance template (ii)? The answer decides whether M4's BGN solver must take a general front law's
   curvature part implicitly.
4. FSI volume (decision 3.3): is a per-step volume restoration (b) acceptable as the fallback, given that it is
   conservative by construction rather than by the discretization?

## References

- **This repository** at `8766b05`: `backend/unknown_motion.py`, `stokes.py`, `stokes_hdiv.py`, `multiphase.py`,
  `fsi.py`, `cahn_hilliard.py`, `slip.py`, `linear_solvers.py`, `assemble.py`, `fitted_normal.py`,
  `partition_membrane_3d.py`, `remesh_3d.py`, `runner.py`; `core/bgn_curve.py`, `surface_transfer.py`,
  `surface_remesh.py`; `formalism/templates.py`; `docs/modeling/declarative-formalism.md`, `approaches.md`,
  `multiphase-cytoplasm-ale.md`, `cell-mechanics/README.md`; `docs/overview.md`; `mms/README.md`; ADRs 011, 018,
  025, 028, 029, and 031 (branch `docs/adr-031-moving-cell-3d`).
- **[Dziuk 1991]** Dziuk G. An algorithm for evolutionary surfaces. *Numer. Math.* 58:603–611 (1991).
  - *Not read here;* cited through ADR 018 and `ACKNOWLEDGEMENTS.md`.
  - *Use:* X1's Dziuk scheme (decision 3.1 (b)).
- **[BGN 2008]** Barrett JW, Garcke H, Nürnberg R. On the parametric finite element approximation of evolving
  hypersurfaces in R³. *J. Comput. Phys.* 227:4281–4307 (2008).
  - *Not read here;* X1 implements the scheme from its structure as `core/bgn_curve.py` states it for curves.
  - *Use:* decision 3.1 (c), and bending (Not decided).
  - `core/bgn_curve.py` (2D) names the method but has no entry in `ACKNOWLEDGEMENTS.md`. M4 adds one for both.
- **[Taylor & Hood 1973]**, **[Brezzi, Douglas & Marini 1985]**, **[Cahn & Hilliard 1958]**, **[Eyre 1998]**, as listed
  in `ACKNOWLEDGEMENTS.md`. *Not read here.* *Use:* the existing drivers that X2–X5 run.
