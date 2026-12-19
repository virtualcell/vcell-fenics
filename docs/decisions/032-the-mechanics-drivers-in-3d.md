# ADR 032 — The mechanics drivers in 3D: unknown motion, Stokes/FSI/multiphase, Cahn–Hilliard

**Date:** 2026-12-19
**Status:** Accepted (Jim, 2026-12-19, "start on ADR 032": the recommendations as written): mechanics first — M2 (Stokes and multiphase on fixed 3D domains), M3 (moving FSI, isoparametric geometry as the candidate remedy, decided by its first experiment), M4 (unknown motion, BGN surfaces, the receptor by ALE), M1 (Cahn–Hilliard) at any time. Reviewed once (11 findings, 1 high; "Review" at the end). Asked for by Jim on 2026-12-18. The
verification matrix's rows 13 (unknown motion, curvature forces), 14 (Stokes / FSI / multiphase) and 15
(Cahn–Hilliard) are 2D only and "driver only" (`docs/overview.md` 147–149). Jim's direction: these are **not**
deferred. "I will add mechanics to vcell math description when we have a solver." So the solver comes first, and
VCell's math gains the constructs after.

**Would amend:**
- the module docstrings' scope lines: `unknown_motion.py` 45–48 and `cahn_hilliard.py` 46–48;
- `fsi.py` 54–56. Its "O(dt)" volume claim is wrong in 3D (X5, X6), and *inferred* wrong in 2D too, where the same
  flat-boundary mechanism applies;
- `docs/modeling/multiphase-cytoplasm-ale.md`'s status ("None of it is reachable from the CLI", 12–13), once
  increment M1 routes the first template.

**Reuses without re-deciding** (ADR 031, accepted 2026-12-19, on branch `docs/adr-031-moving-cell-3d` at `617bc61`,
*checked*):
- the **facet normal** for weak-form tractions and tension, and the fitted normal (ADR 029) for nodal motion (ADR 031
  decision 2);
- **MUMPS** for every direct solve of a force balance, in serial too (decision 2 (iv) (b));
- the six rigid modes in 3D (decision 5);
- the remesh on rank 0 with its outcome broadcast (ADR 028 decision 6, ADR 025 decision 3.1 (b));
- the 3D MMS harness on fixed domains (`mms/README.md` "3D fixed domains": nested, not re-meshed, levels).

Everything marked *checked* was read in the source at `origin/main` `8766b05`. *Measured* means run here
(2026-12-19), with scripts in the session's `scratchpad/adr032x/` (and the reviewer's `scratchpad/rev032/diag.py`),
none committed. Everything else is *inferred*.

## Context

### What each row is today (*checked*)

**Row 13: unknown motion, curvature forces** (`backend/unknown_motion.py`, 483 lines)
- **What it models.** One closed membrane, a codim-1 mesh with no bulk, moves by a velocity solved from a
  `weak_form` force balance (`assemble_unknown_motion`, 308–400). An optional T2 receptor dilutes with it
  (`_build_receptor`, 403–455, with the conservative ALE time term). The force balance may read `geom.normal` and
  `geom.mean_curvature`. Those come from a weak projection `∫κ·φ = ∫∇_Γ X : ∇_Γ φ` with a **consistent** mass matrix
  (122–161), oriented from the ordered loop's signed area (`_orient`, 167–182).
- **The step is staggered and explicit in the geometry** (`UnknownMotionProblem.step`, 102–119): project κ, solve the
  force balance, move by `dt·v`.
- **`redistribute=True` switches to the 2D BGN scheme** (`core/bgn_curve.py`, through
  `bgn_curve_mesh.bgn_redistribute_membrane`).
  - BGN's mobility is a single `m`, fitted by least squares as `−(v·κ)/(κ·κ)` from one force-balance solve
    (`_calibrate_mobility`, 287–305). It fails on a flat membrane.
  - With a receptor, the BGN step is split in two: the normal flow with dilution, then a tangential re-node with a
    conservative 1D remap (`_BGNReceptorMotion`, 202–284).
- **3D is refused by name for curvature only.**
  - `_CurvatureProjection.__init__` raises "a consistently oriented surface normal is not implemented yet" (139–145).
    `test_curvature_on_a_3d_membrane_is_refused_by_name` (`tests/test_backend_unknown_motion.py` 353) tests it.
  - A 3D force balance with no curvature is not refused, but no test runs one (*inferred*: nothing else in the path
    reads the dimension).
  - `ordered_membrane_loop`, which `_orient` and the BGN paths use, walks a 2D loop.
- **Verification.** The MMS `unknown_motion_receptor_dilution` (order ≈ 2, `mms/README.md` 51–54). Curvature flow is
  first order against `r² = r₀² − 2σt/η` (test file, 169–191).

**Row 14: Stokes / FSI / multiphase**
- **`stokes.py`.** Taylor–Hood P2/P1 under four boundary treatments, all solved with `DIRECT_MUMPS` and all written in
  `gdim`:
  - Dirichlet (56–111);
  - Nitsche normal slip (114–183);
  - traction (186–240);
  - surface tension as `−γ∮ inner(I − n⊗n, ∇v)` with the facet normal (243–303). This is the Laplace–Beltrami weak
    form whose source is [Bänsch 2001] (`ACKNOWLEDGEMENTS.md`).
- **The pressure pin.** Three functions pin the pressure at `pressure_to_mixed[0]`, a *local* index:
  `solve_incompressible_stokes` (97), `solve_incompressible_stokes_slip` (171) and `multiphase.solve_two_phase_stokes`
  (187). On n ranks that pins n dofs.
  - The traction and surface-tension variants (`stokes.py` 186–303) and `solve_two_phase_stokes_surface_tension`
    (`multiphase.py` 202–262) have no pin.
  - So the FSI force-balance loops are not affected.
- **`stokes_hdiv.py`.** BDM/DG with a strong `v·n`. The boundary dofs are located with entity dimension **1**
  (`locate_dofs_topological(..., 1, facets)`, 97): facets in 2D, edges in 3D.
- **`multiphase.py`.** A two-phase mixture `[P2, P2, P1]` with interphase drag and a mixture pressure (113–262),
  written in `gdim`.
- **`fsi.py`.** The cell interior is one mesh, and the membrane is its exterior boundary.
  - Each step solves Stokes, then moves the mesh by `dt·v`: the P2 velocity is interpolated at the P1 geometry's
    boundary vertices, then harmonically extended (`_harmonic_displacement` / `_apply_displacement`, 76–101).
  - There is no remesh and no quality check.
  - Species ride along with `relative_advection` and the bulk dilution `c ∇·v_carrier` (209–255, 258–472).
- **Tests.** All 2D: `test_backend_stokes.py`, `test_fsi_stokes_mms.py`, `test_backend_fsi.py` (19 tests: Laplace
  fixed point, ellipse relaxation at area held to 1 %, species), `test_backend_multiphase.py`,
  `test_backend_stokes_hdiv.py`. None runs on more than one rank.

**Row 15: Cahn–Hilliard** (`backend/cahn_hilliard.py`)
- **The scheme.** A mixed `(φ, μ)` P1–P1 Newton solve, θ-scheme, Eyre's convex splitting (148–202). The solve is
  `direct_lu` (195): PETSc's native LU in serial, MUMPS on several ranks (`linear_solvers.py` 84–92). The free energy
  and the integrals reduce over ranks.
- **It is already a formalism template.** `cahn_hilliard` (`formalism/templates.py` 161–176) has three constant slots:
  `mobility`, `interface_width` and `well_height`. It is defined on volume subdomains, time-dependent, and has no
  `source`. `run_cahn_hilliard` and `iter_cahn_hilliard` drive it from a MathDescription (264–321).
- **Tests.** 2D: conservation, energy decay, the tanh interface, the dispersion relation, Gibbs–Thomson
  (`tests/test_backend_cahn_hilliard.py`, 18 tests).

### How each is reached (*checked*)
- **The runner routes none of them.** `runner.run` sends a T9 model to the force balance and everything else to the
  moving, multi-compartment or single-mesh paths (`runner.py` 167–190).
- **On the single-mesh path, `assemble` refuses every template but T1 and T2** (`assemble.py` 67, 561–563). That
  includes `cahn_hilliard` and `weak_form`. It refuses unknown motion separately (640–643). So such a model through the
  CLI stops by name (*inferred*: the path was read, not run).
- **The formalism.**
  - T6–T8 are sketched for v2 only (`declarative-formalism.md` §1.4.3, 461–469; Appendix B.1). The Stokes/FSI drivers
    "solve these physics as Python entry points but are not templates".
  - Unknown motion is in the formalism (§1.10.3), with its force balance written as a `weak_form` (§1.5).
  - `cahn_hilliard` is registered and "runs through `run_cahn_hilliard`, not through `assemble()` or the CLI" (2279).
- **VCell cannot carry any of them** (*checked* here; VCell's Java *not checked*, as ADR 031 found):
  - `pyvcell_bridge/` has no `cahn_hilliard` mapping (no match for "cahn" or "phase" in it).
  - VCell's MathDescription has no phase-field or mechanics construct (Jim, 2026-12-18: he will add mechanics once
    there is a solver).
  - So a SimulationTask cannot carry rows 13–15 today. Even a routed `cahn_hilliard` is reachable only from native
    formalism YAML.
- **The contract with VCell** (Jim, 2026-10-08, `docs/modeling/cell-mechanics/README.md` 41): VCell owns math
  generation and emits *templated* equations that this repository verifies. Weak forms are a development tool.

### The experiments (*measured*; one process unless stated, one thread, about 15 minutes of CPU in all)

**X1. Mean-curvature flow of a closed triangulated surface: three schemes** (`mcf3d.py`, pure NumPy/SciPy).
- **The mesh.** A jittered Fibonacci sphere (the convex hull, as ADR 031 X1). Its worst triangle quality is 0.40 at
  800 nodes and 0.28 at 3200. `m = 1`, so `V = −2/R` and `R² = R₀² − 4t`. Every scheme uses the same mesh, `dt` and
  lumped mass.
- **The three schemes:**
  - **explicit:** κ is the *lumped* weak Laplacian of position, then `X += dt·m·κ`. This is like today's 2D step,
    which projects with the consistent mass matrix, but not identical to it.
  - **Dziuk:** `M X^{n+1}/dt + m A X^{n+1} = M X^n/dt`, on the geometry of step n [Dziuk 1991]. This is also T9's
    semi-implicit tension (ADR 018 decision 5).
  - **BGN:** the coupled `(X^{n+1}, κ)` system with the normal velocity `= m κ`. The normal is the mass-lumped
    area-weighted vertex normal [BGN 2008], the 3D analogue of `core/bgn_curve.py`.

The sphere at `t = 0.1`. The error is the mean radius minus the exact radius:

| nodes (h) | scheme | dt = 0.01 | 0.005 | 0.0025 | 0.00125 | worst triangle quality at the end |
|---|---|---|---|---|---|---|
| 800 (0.125) | BGN | 7.3e-3 | 2.8e-3 | 4.0e-4 | −8.6e-4 | 0.41 → 0.47 (start 0.40) |
| 800 | Dziuk | 9.1e-3 | 4.7e-3 | 2.4e-3 | 1.2e-3 | 0.37 → 0.30 |
| 3200 (0.063) | BGN | 8.7e-3 | 4.3e-3 | 1.9e-3 | 7.2e-4 | 0.28 → 0.30 (start 0.28) |
| 3200 | Dziuk | 9.2e-3 | 4.7e-3 | 2.4e-3 | 1.2e-3 | 0.27 → 0.23 |

- **Dziuk is cleanly first order in `dt`, and so is BGN at 3200 nodes.** At 800 nodes BGN's error changes sign as the
  spatial error takes over, so its order there is not resolved. Both are stable at `dt` up to 2.5 h².
- **The explicit scheme is stable only for `dt = O(h²)`.** At `dt/h²` = 0.1, 0.2, 0.4, 0.8, with h the *mean* spacing,
  the radii's spread over the nodes at `t = 0.1` was 4e-3, 0.10, 0.28, 0.82 (800 nodes) and 8e-3, 0.13, 0.19, 0.52
  (3200 nodes). The constant, about 0.1–0.2, belongs to these jittered meshes and this lumped projection. The `O(h²)`
  scaling is the conclusion.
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
  4.891e-3 against 4.876e-3 (n = 12). That is the per-rank pin. Each rank drops one continuity equation, and only one
  of them is redundant (*inferred* mechanism; the difference is measured). It is small, and confined to the three
  pinned functions (Context).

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
- The cost is the 3D grid at a resolved interface (decision 3.4).

**X5. The force-balance FSI step in 3D, unchanged** (`fsi3d.py`; the reviewer's `diag.py`).
`step_force_balance_fsi`, `γ = 0.5`, screening 1. The geometry is a unit ball (gmsh, used only here; `src/` stays
gmsh-free) and a volume-preserving prolate stretch `(1.3, 1.3^−½, 1.3^−½)`.

| h | P2 velocity dofs | ball: mean p (exact 2γ/R = 1) | ball: max\|v\| | ball: ‖v‖_L2 | ellipsoid: volume change per step (dt = 0.02) |
|---|---|---|---|---|---|
| 0.25 | 7,365 | 1.0074 | 4.8e-2 | 1.01e-2 | −0.21 % |
| 0.18 | 18,276 | 1.0035 | 6.0e-2 | 6.45e-3 | −0.15 % |
| 0.13 | 45,498 | 1.0015 | 4.0e-2 | — | −0.11 % |

- **The Laplace pressure converges.** The ellipsoid's area falls monotonically.
- **The volume loss is independent of `dt` and about first order in `h`.** At h = 0.25 the ellipsoid lost 5.18 % in
  25 steps of 0.02 and the same in 50 of 0.01.
- **The cause is identified (`diag.py`, re-run here at h = 0.25):**
  - **The P2 velocity's boundary flux is about 1e-17**, as the pressure enforces.
  - **Its P1 interpolant's flux at the vertices is −0.44** (−0.32 at h = 0.18). That predicts the measured loss over
    10 steps of 0.02 exactly: −2.1 % (−1.5 %).
  - **The equilibrium ball loses volume at the same rate as the ellipsoid** (−2.13 % against −2.09 % over 10 steps).
  - On the ball the boundary velocity is mostly normal: ‖v·n‖ 3.7e-2 against ‖v_t‖ 9e-3. So tangential
    corner-cutting is ruled out.
  - The interpolant's flux, 0.44, exceeds what a smooth normal field of that L2 size could carry: ‖v·n‖·√A ≈ 0.13.
    So the P2 normal velocity oscillates within each facet, inward at the vertices and outward between them
    (*inferred* from that bound).
- **This is the known parasitic-current problem.** Surface tension enters through the Laplace–Beltrami form on a
  piecewise-flat boundary, where the curvature sits on the edges and vertices, and the P1 pressure cannot balance it
  [Bänsch 2001; Gross & Reusken 2007; Ganesan, Matthies & Tobiska 2007; all *not read here*].
  - The ball's L2 parasitic velocity falls with h (1.01e-2 → 6.45e-3); only its max does not.
  - Moving the vertices samples the inward part, so even a sphere at rest shrinks.
- **The 2D test** (`test_backend_fsi.py`, area held to 1 % at h = 0.06) fits the same `O(h)` loss (*inferred*).

**X6. The same ball on a curved (isoparametric P2) geometry** (`fsi_curved.py`). The same solve and the same gmsh
ball with second-order geometry. Each of 10 steps of 0.02 moves every geometry node by `dt·v` at that node. On the P1
mesh that is the vertices only; on the P2 mesh it is the vertices and edge midpoints, the P2 velocity's own nodes. No
harmonic extension is needed, since v is moved everywhere.

| h | geometry | max\|v\| | ‖v‖_L2 | volume change, 10 steps |
|---|---|---|---|---|
| 0.25 | flat (P1) | 4.8e-2 | 1.01e-2 | −2.13e-2 |
| 0.25 | curved (P2) | 3.0e-4 | 6.0e-5 | −4.7e-11 |
| 0.18 | flat (P1) | 6.0e-2 | 6.45e-3 | −1.53e-2 |
| 0.18 | curved (P2) | 1.6e-4 | 2.0e-5 | −5.1e-12 |

- On curved geometry the parasitic current is 170–320× smaller and falls at about order 3.3 in h.
- The ball holds its volume to round-off. This was not run on the relaxing ellipsoid; M3 does that.

## Decisions

1. **Scope and order among the three rows.**
   - **What each needs, from the experiments:**
     - **Row 15 (Cahn–Hilliard)** runs in 3D unchanged, conserving to round-off and matching the 3D dispersion relation
       (X4). Its template exists. Missing: the runner's route, the bundle, 3D and MPI tests, MUMPS. It is **a thin
       wrapper away**. But VCell cannot carry it (Context), so its value to VCell is a solver ready for a construct
       VCell does not yet have.
     - **Row 14, fixed domain (Stokes, multiphase)** runs in 3D at the design order (X2). Two small defects remain:
       the pin (X2) and H(div)'s entity dimension (X3).
     - **Row 14, moving (FSI)** needs a **curved geometry** to stop a cell at rest from shrinking (X5, X6), plus a
       remesh. That is new numerics.
     - **Row 13 (unknown motion)** needs a 3D curvature scheme (X1), a rank-0 gather and a 3D receptor transport
       (decision 3.1). That is the most new numerics.
   - **Options:**
     - (a) **By effort:** 15, then 14 fixed, then 14 moving, then 13. Each increment lands a ✓ quickly. The first
       delivers a route no VCell document can use yet.
     - (b) **By what VCell's math needs first:** 14 fixed, then 14 moving, then 13, then 15. Jim's direction
       ("mechanics in VCell math once there is a solver") points at mechanics, which is rows 14 and 13. Stokes (T6)
       and a membrane's curvature motion are the families on the roadmap (`declarative-formalism.md` Appendix B.1); a
       phase field is not. The fixed-domain Stokes step is also what a T6 template would compile to.
     - (c) All three at once in separate PRs.
   - *Recommendation: (b), with M1 (row 15) slotted anywhere it is free.* M1 is small and independent of the rest.
     Doing it first gains a ✓, not VCell reach. That reverses the first draft's (a).

2. **How each becomes reachable from a model.**
   - **Options:**
     - **(a) Templates, each decided in its own formalism note** (CLAUDE.md). The runner routes a template once its
       solver is verified in 3D and under MPI.
     - (b) Route `weak_form` and unknown-motion models through the runner as they are. Rejected as VCell's
       interface: the 2026-10-08 contract makes weak forms a development tool.
     - (c) Driver-specific CLI flags (`--driver fsi`). They put a solver choice where a model belongs.
   - **What (a) means per row:**
     - **Row 15:** no formalism change and no separate note. The runner routes the existing `cahn_hilliard` from native
       formalism YAML (M1). **M1 refuses by name:**
       - any boundary condition other than no-flux;
       - a reaction or source, or coupling to another species or equation;
       - a non-constant slot (already refused, `cahn_hilliard.py` 205–215);
       - a moving domain, a membrane, or several compartments;
       - an initial condition outside the template's expression vocabulary.
       "From VCell" stays "driver only" until VCell has a construct and `pyvcell_bridge` maps it.
     - **Row 14:** a **T6 note** after M2. It needs:
       - the slot envelope (viscosity, screening, forcing, the pressure as an internal multiplier, as `μ` is for
         Cahn–Hilliard);
       - how a cell's interior with a tense boundary composes with motion kind `unknown`;
       - whether it shares T9's surface slots (`tension`, `traction`, `templates.py` 154–158).
       The two-phase mixture is a later slot of T6 or its own template; that note decides which.
     - **Row 13:** a **note on curvature-driven membrane motion** after M4. Two candidates, recorded and not decided:
       - (i) `geom.mean_curvature` in a front's velocity law. That is VCell's existing moving-boundary construct; ADR
         029 decision 9 left it unbound "until a model asks for it". Its curvature part would then need decision
         3.1's semi-implicit treatment;
       - (ii) a membrane force-balance template (drag, tension, normal pressure) whose solution is the motion.
   - **What VCell would have to add** (*inferred*; its Java not checked):
     - for each template, a MathDescription construct;
     - its mapping in `pyvcell_bridge`;
     - `FenicsSolver` routing;
     - output of the new fields (pressure, phase velocities, `φ`) in the bundle VCell reads (ADR 010);
     - and, for row 13 (i), curvature in VCell's own front-law expressions.
   - *Recommendation: (a).*

3. **The 3D numerics, per driver.**
   1. **Curvature and its stability (row 13).**
      - (a) The explicit projection with a 3D orientation (the sign of the enclosed volume, as `membrane_shape` orients
        a closed surface). Rejected: stable only for `dt = O(h²)` (X1).
      - (b) Dziuk's scheme. Stable and first order, but the mesh degrades on a non-spherical surface (X1).
      - **(c) BGN for surfaces:** a new `core/bgn_surface.py` beside `bgn_curve.py`. Stable, first order, and the mesh
        kept (X1). It solves a system of 4N unknowns for N nodes.
        - Its normal is the scheme's own lumped area-weighted normal, not ADR 029's fitted normal (*inferred* from the
          scheme's structure; [BGN 2008] *not read here*).
      - (d) ADR 029's fitted curvature (its decision 9 (b)) as the force. It is explicit, so it has (a)'s limit. It is
        for a curvature that a *reaction* reads, not for the motion.
      - **A mixed force law** (curvature plus other forces) needs those forces as an explicit right-hand side in BGN's
        normal-velocity row. `_calibrate_mobility` (287–305) cannot serve:
        - it fits one `m` by least squares against κ, so any other force is folded into `m`;
        - it fails on a flat membrane.
        So M4 builds the BGN system from the force balance's terms: the curvature coefficient in the implicit row, the
        rest evaluated at step n.
      - **The receptor's transport.** The 2D decomposition (normal flow with dilution, then a tangential re-node with a
        conservative remap) does not carry over cleanly:
        - in 3D, moving a polyhedron's vertices tangentially changes the surface by `O(h²κ)`;
        - `SurfaceTransfer` would turn that area change into a density change;
        - it would also need a surface supermesh at every step.
        - **Options:**
          - (i) the decomposition with `core.surface_transfer.SurfaceTransfer`;
          - **(ii) ALE:** BGN's node velocity is the mesh velocity `w`, and the receptor is advected relative to it by
            `v − w`. That uses the existing conservative ALE time term (`_build_receptor`) and the T2 slot
            `relative_advection`, so no per-step transfer is needed.
        - `core.surface_remesh.remesh_surface` (ADR 028 increment 2b) renews the membrane only when BGN alone does not
          keep it. Only then is `SurfaceTransfer` used.
      - *Recommendation:* (c) for the motion, with the mixed-law right-hand side; (ii) for the receptor, with its
        mass conserved by the conservative time term to solver precision and measured. The general staggered force
        balance (`step`, 114–119) stays for non-curvature laws.
   2. **Stokes solvers in 3D (row 14).**
      - **(a) MUMPS, as today** (`DIRECT_MUMPS`, consistent with ADR 031 decision 2 (iv) (b)). 18 s at 113k dofs (X2),
        about 5 s a step at 45k (X5). FSI refactorizes on every moved mesh, and the cost of a 3D direct factorization
        grows faster than the dofs.
      - (b) A block preconditioner: MINRES with AMG on the velocity block (rigid-mode near-null space, as ADR 031 X4)
        and a pressure-mass Schur approximation. It needs a non-convergence policy, and acceptance of iterative
        round-off in the moved positions (ADR 031 decision 6).
      - *Recommendation: (a).* There is no dof threshold; this note does not support one. Each FSI run logs its dofs,
        factorization time per step, step count and MUMPS's peak memory. (b) gets its own note when a run's solve
        time per step × steps, or its memory, is what stops it.
   3. **FSI: the boundary's geometry, the volume and remeshing (row 14, moving).**
      - **The defect** (X5): a parasitic current from tension on a flat boundary, sampled at the vertices by the mesh
        move, shrinks even a sphere at rest. A per-step volume restoration would hide that defect, not fix it.
      - **Options:**
        - **(a) An isoparametric (P2) geometry.** The membrane is curved, and the mesh moves at the velocity's own
          nodes. X6: parasitic current 170–320× smaller and falling about as h³, the ball's volume held to 1e-11.
          - Its cost: every piece that moves or rebuilds the cell must handle a P2 geometry. That means the harmonic
            extension (P2 vector, or P1 on the vertices plus the midpoints placed), `remesh_3d` (a new P1 boundary
            lifted to P2 by putting its midpoints on the old curved surface), the species transfer
            (`supermesh_transfer_3d` assumes affine cells, *inferred*), and the results bundle's VTU (ADR 010: P1
            cells today).
        - (b) A better curvature for the tension load on the flat boundary, for instance a projected curvature vector
          or [Bänsch 2001]'s treatment (*not read here*). It keeps the P1 geometry, but its parasitic-current
          reduction is not measured here.
        - (c) Restore the volume each step by a normal offset. Rejected as a fix, for the reason above. It may stay
          only as a remesh's existing last step (`remesh_3d` step 6).
        - (d) Accept the loss. Rejected: `O(h)` per unit time, on a cell at rest.
      - **The experiment that decides it, M3's first step:** on the relaxing ellipsoid and on the ball, (a) against
        (b) at h = 0.25, 0.18, 0.13. Measure the volume over 50 steps, ‖v‖_L2 of the ball, and the cost per step. (a) is
        chosen if (b) does not bring the ball's parasitic L2 within 10× of (a)'s. The 10× is a proposal, for Jim to
        accept or change.
      - *Recommendation: (a)*, the isoparametric geometry, decided by that experiment.
      - **Remeshing:** the FSI cell is one mesh whose boundary is the membrane, so it is ADR 025's 3D single-domain path
        (`backend/remesh_3d.py`, rank 0), extended to P2 as above. A cell in a medium with species is ADR 028's
        partition, and not in scope.
      - **H(div) in 3D:** the entity dimension becomes `tdim − 1` (X3), with a 3D test.
   4. **Cahn–Hilliard's cost in 3D (row 15).** The fourth-order split and the convex splitting are dimension-free.
      - **(a) MUMPS for its Newton solve**, `direct_lu` → `DIRECT_MUMPS` (2.5× faster at 9.8k dofs, X4).
      - (b) An iterative block solver for the `(φ, μ)` system. A later note, when a run's time per step × steps, or its
        memory, binds (decision 3.2's criterion).
      - (c) Adaptivity. Out of scope.
      - **The resolution check.** The equilibrium profile is `φ = ½[1 + tanh((x − c)/(2δ))]` with `δ = ε/√(2W)`
        (`cahn_hilliard.py` 22–23). That `δ` is the logistic scale: φ goes from 0.12 to 0.88 over `4δ`, which is taken
        as the interface width. The summary warns when `h > δ`, so that the width spans at least four cells. The bound
        is to be confirmed against the 2D tanh test's refinement in M1 (*inferred*).
      - *Recommendation: (a)*, with the dofs, time per step and the `h/δ` check logged.

4. **MPI, per driver.**
   - **Row 15:** parallel already. Two ranks reproduce one rank's growth rate and conserve to 2e-15 (X4). It needs only
     a 2-rank test.
   - **Row 14, fixed: the pressure pin** in the three pinned functions. The options:
     - (a) pin one *global* dof: the owning rank passes it, every other rank passes an empty array;
     - (b) a PETSc constant-pressure null space;
     - (c) a mean-zero constraint through a Real-space Lagrange multiplier.
     - *Recommendation: (a).* It is the smallest change, and nothing relies on MUMPS's behaviour on a singular
       system. Then a 2-rank test against one rank. FSI is unaffected, since its variants have no pin.
   - **Row 14, moving:** `_apply_displacement` maps dofs to geometry nodes per rank with a k-d tree (`fsi.py` 89–95),
     over local arrays with ghosts (*inferred* correct; tested in M3). The harmonic extension is CG + GAMG, parallel.
     The remesh is on rank 0 (ADR 025).
   - **Row 13:** the membrane is gathered to rank 0 for the BGN solve and scattered back, as ADR 029's `SurfaceFit`
     does (decision 4 (a)). The receptor's T2 solve stays parallel. This also lifts row 13's 2D serial limit
     (`ordered_membrane_loop`).
   - **Comparison targets** follow ADR 031 decision 6: node by node to 1e-9 before the first remesh, and integrals
     after it.

5. **Verification.**
   - **Row 15, 3D:**
     - the dispersion relation (X4's case, to 2 % at n = 24);
     - `∫φ` to 1e-12;
     - monotone energy;
     - a planar interface's tanh profile, with the width defined as in decision 3.4;
     - **Gibbs–Thomson in 3D**: the droplet's `μ` shift scales as `2/R` (the sum of the principal curvatures), where
       2D's scales as `1/R`;
     - 2 ranks against 1.
     - A manufactured case needs a test-only forcing argument on `solve_cahn_hilliard` (the template has no `source`).
   - **Row 14, fixed:**
     - the 3D Taylor–Hood orders (X2's case at 8, 12, 16; velocity ≥ 2.7, pressure ≥ 1.8);
     - the multiphase manufactured solution in 3D;
     - H(div) in 3D: `‖v·n‖` on the boundary and `‖∇·v‖` to round-off;
     - 2 ranks against 1 with the pin fixed.
   - **Row 14, moving:**
     - the ball's Laplace pressure converging;
     - **the ball's L2 parasitic velocity falling with h**;
     - **the ball's volume held over many steps (≥ 100)** to a bound set by M3's experiment;
     - the ellipsoid relaxing, with the area monotone and the volume held;
     - species conserved to 1e-12 through moves and a remesh;
     - 2 ranks against 1.
   - **Row 13:**
     - the sphere's `R² = R₀² − 4mt`, first order in `dt` at a fixed fine `h`;
     - **an h-convergence on the ellipsoid** against a fine-`h`, fine-`dt` reference, plus its mesh quality bounded;
     - a receptor on the shrinking sphere: its total conserved to 1e-12, and its density converging to `ρ₀ (R₀/R)²`
       in `h` and `dt` (a convergence target, not round-off);
     - where a renewal transfers it, the transfer's local density error (ADR 028's `c_const` measure);
     - the MMS `unknown_motion_receptor_dilution` in 3D on the nested ball;
     - 2 ranks against 1.
   - **Refusals tested by name:** those that remain after each increment (decision 6).
   - *Recommendation: yes.*

6. **Increments and their order** (decision 1 (b)). Each increment is one PR, and each lifts only its own refusals.

   | # | What lands | Matrix cells | Refused after it, by name | Effort (*inferred*) |
   |---|---|---|---|---|
   | M2 | Row 14 on fixed domains in 3D and on 2 ranks: the pin, H(div)'s dimension, the 3D Stokes and multiphase tests | row 14: 3D, MPI ✗ → ~ (fixed domains) | none new: the drivers are Python entry points, not routed | small (2–4 days) |
   | M3 | Row 14 moving in 3D: the decision-3.3 experiment, then a P2 geometry through the move, the remesh and the transfer; species; MPI | row 14: 3D, MPI ~ → ✓ | a cell in a medium with species; a P2 geometry in the runner's other paths | large (3–5 weeks: the P2 geometry touches the extension, the remesh, the transfer and the VTU) |
   | M4 | Row 13 in 3D: `core/bgn_surface.py` with the mixed-law RHS, the rank-0 gather, the signed 3D curvature, the receptor by ALE, renewal, MPI | row 13: 3D R → ✓, MPI ✗ → ✓ | several membranes or receptors; a membrane coupled to a bulk; bending | large (3–4 weeks) |
   | M1 | Row 15 in 3D and on 2 ranks; MUMPS; the runner routes `cahn_hilliard` from native YAML, with a bundle | row 15: 3D, MPI ✗ → ✓; From VCell stays "driver only" | decision 2's list for M1 | small (3–5 days), any time |

   - **Not yet decided:** the T6 note after M2, and the curvature-motion note after M4 (decision 2). The "From VCell"
     cells move only when VCell emits those templates.
   - `ACKNOWLEDGEMENTS.md` gets BGN (2D and 3D) in M4, and the parasitic-current remedy actually used in M3.
   - *Recommendation: yes,* in this order.

## Not decided here

- **The templates themselves:** T6 and the curvature-motion construct (decision 2), each its own formalism note.
- **Navier–Stokes, elasticity and hyperelasticity (T7, T8).** Nothing in the code solves them today.
- **A cell in a medium with species under FSI** (the partition, ADR 028), and the two-phase mixture's per-phase
  closed-cell normal matching ("Open seam", `multiphase-cytoplasm-ale.md` §9).
- **Iterative solvers** for Stokes and Cahn–Hilliard (decisions 3.2 and 3.4), until a run's cost asks for them.
- **A curved geometry outside FSI.** ADR 031's T9 cell has the same flat-boundary tension. Its tension form is
  facet-exact by decision (ADR 031 decision 2), and whether it has the same parasitic current is not measured here.
- **Approach C** (the regularizing phase-field membrane, `approaches.md` §C). Row 15 is the *resolved* condensate use
  (`cahn_hilliard.py` 16–27); its 3D solver is a prerequisite for C, not C itself.
- **Bending (Willmore) forces** on a 3D membrane. BGN has a fourth-order analogue (*not read here*).

## Questions for Jim

1. Order (b), mechanics first (14 fixed → 14 moving → 13, with Cahn–Hilliard whenever free), or (a), effort first?
2. Should the runner route `cahn_hilliard` from native YAML now (M1), knowing that no VCell document can reach it
   until VCell has a phase-field construct?
3. For row 13's eventual template: a curvature term in VCell's existing front velocity law (decision 2, (i)), or a
   membrane force-balance template (ii)?
4. FSI's boundary (decision 3.3): is an isoparametric (P2) geometry acceptable as the expected remedy, given its reach
   into the remesh, the transfer and the VTU? The alternative is a better curvature estimate on flat facets. M3's
   first experiment decides, against the 10× criterion proposed there.

## Review

One independent review (2026-12-19) of `56a8149`.
- **Verified:** every code citation; X2–X4; X1's fairness (same mesh, same `dt`, same lumped mass); the BGN system's
  structure; that rows 15 and 14 on fixed domains are small steps.
- **Ran a new FSI diagnostic** (`diag.py`), which identified X5's cause. X6 was added to decide the remedy.

| # | Severity | Finding | Answer |
|---|---|---|---|
| 1 | high | X5's cause is a parasitic current (P2 flux 1e-17, its P1 interpolant's −0.44; a ball at rest shrinks as fast as the ellipsoid; ‖v‖_L2 falls). A per-step volume restoration would hide it. The remedy literature is curved boundaries or a better curvature | X5 rewritten; X6 measured: curved geometry 170–320× less current, ball volume to 1e-11. Decision 3.3 re-decided for (a), isoparametric, behind a stated experiment; restoration rejected; question 4; `fsi.py`'s O(dt) docstring named wrong |
| 2 | low | Which functions the pin affects; the tension and traction variants have none, so FSI is unaffected; a third option | Context, X2, decision 4 (option (c), Real-space multiplier) |
| 3 | low | X1's explicit scheme uses a lumped mass where 2D uses a consistent one; the 0.1–0.2 constant is mesh-specific; BGN's order is loose at 800 nodes | X1 reworded: the `O(h²)` conclusion kept, the constant attributed to the mesh; BGN's order at 800 nodes called unresolved |
| 4 | medium | The 3D receptor re-node is not shown to work: a tangential move changes a polyhedron, and the transfer needs a supermesh each step; consider ALE; "exactly" is not reachable | Decision 3.1: ALE (ii) recommended, the transfer only at renewals; decision 5 sets convergence targets |
| 5 | medium | `_calibrate_mobility` cannot carry a mixed law | Context; decision 3.1: an explicit RHS in BGN's normal-velocity row |
| 6 | medium | M1's VCell value overstated: no bridge mapping and no VCell construct; re-weigh decision 1 | Context ("VCell cannot carry any of them"); decision 1 now recommends (b), mechanics first, with both orderings presented; question 2 corrected |
| 7 | low–medium | List what M1 refuses | Decision 2, row 15 |
| 8 | low | The 200k-dof threshold is unsupported | Dropped; decisions 3.2 and 3.4 use time per step × steps and memory, logged per run |
| 9 | inferred | The effort estimates are optimistic | Decision 6: M3 3–5 weeks (P2 geometry), M4 3–4 weeks |
| 10 | — | Verification additions: the ball's L2 and long-run volume; the ellipsoid's h-convergence and the transfer's local error; the interface width | Decision 5; decision 3.4 defines the width from `δ` |
| 11 | — | Missing: BGN acknowledgement, Bänsch and the parasitic-current literature, the refusals after each increment, what VCell must add | Decision 6 (ACKNOWLEDGEMENTS in M4 and M3; the refusals column); decision 2 (VCell's side); References |

## Implementation notes

### M2 (2026-12-19, branch `feat/032-m2-stokes-3d`): deviations and findings only

- **The pin (decision 4 (a)) is chosen by position.** `stokes.pin_one_pressure_dof` pins the pressure node that is
  lexicographically smallest over the whole mesh. The first version compared exact dof coordinates, and one rank and
  two pinned *different* nodes. The coordinates are tabulated cell by cell and carry partition-dependent round-off
  (~1e-17) (*measured*). They are now compared as integers on a grid of 1e-9 of the mesh's extent.
- **Every rank that holds the pinned dof marks it, ghost copies included.** The decision's wording has every other
  rank pass an empty array. DOLFINx zeroes a constrained row and column in each rank's own cell matrices, so a ghost
  left unmarked would add its cells' entries to the pinned row (*inferred* from DOLFINx's assembly; not tested
  separately).
- **X2 understated the old pin's effect on the slip variants.** At n = 8 on two ranks against one (*measured*):
  - Dirichlet: the pressure error went from 2.054e-2 to 2.075e-2, as X2 found.
  - Nitsche slip and the two-phase mixture: the pressure error roughly tripled (7.82e-3 → 2.21e-2 and 7.41e-3 →
    2.20e-2), and the velocity error rose (1.69e-3 → 1.76e-3 and 1.67e-3 → 1.74e-3).
  - Node by node, the pressure differed by 0.37–0.92 of its max, and the velocities by up to 1.7e-2.
  - With the global pin, the errors are identical to four digits, and every field agrees node by node to ≤ 9.5e-12.
- **MUMPS everywhere in the three modules.** `solve_two_phase_overdamped` moved from `direct_lu` (PETSc's native LU
  in serial) to `DIRECT_MUMPS`, by ADR 031 decision 2 (iv) (b). Every MUMPS solve in `stokes.py`, `multiphase.py` and
  `stokes_hdiv.py` now logs its cost through `solver_checks.solve_direct_logged`: dofs, ranks, wall time and MUMPS's
  INFOG(21)/(22) memory. The time is that of the whole `solve()` (assembly, factorization and solve), not the
  factorization alone. DOLFINx's `LinearProblem` does not separate them.
- **The H(div) pressure is pinned too, by Jim's decision (2026-12-19).** Decision 4 did not list it.
  - **Why:** BDM/DG with a strong `v·n` on the whole boundary leaves the DG pressure's constant free. Unpinned, MUMPS
    factorized the singular system without complaint, but left a constant of 1e2–6e2 on a field of order 1 (unit cube,
    n = 4 and 6, *measured*). The constant differed between rank counts.
  - **How:** the same `pin_one_pressure_dof`, with `per_cell=True`. A DG node has one dof per cell, so the key is the
    node together with its cell's centroid. Exactly one dof is pinned.
  - **Two ranks against one, node by node, relative to the field's max** (*measured*):
    - before, with the constant removed: 2.3e-9 (n = 4) and 6.4e-10 (n = 6);
    - after, constant included: 9.6e-11 (n = 4) and 4.7e-10 (n = 6). That is still above the other drivers'
      ≤ 1e-11. The cause is not investigated.
    - The velocity agrees to 2.2e-12 (n = 4) and 2.6e-12 (n = 6).
  - **Errors:** unchanged to four digits at every level.
- **No `mms/` case.** The MMS harness runs formalism math descriptions, and Stokes is not a template (decision 2). The
  3D orders are `tests/` cases (MMS code **E**).

**Results** (`tests/test_stokes_3d.py`; unit cube, `n`³ × 6 tetrahedra; one process, this Mac):

| driver | levels | velocity order | pressure order | largest level: dofs, wall, MUMPS memory |
|---|---|---|---|---|
| Taylor–Hood, Dirichlet (X2's case) | 8, 12, 16 | 3.01 | 3.31 | 112,724; 11.7 s; 2.27 GB |
| Taylor–Hood, Nitsche slip | 4, 8, 12, 16 | 3.00 | 2.08 (12 → 16) | 112,724; 12.0 s; 2.27 GB |
| two-phase mixture `[P2, P2, P1]` | 4, 8, 12 | 2.99 | 2.07 | 95,947; 14.1 s; 2.64 GB |
| H(div) BDM2/DG1 | 4, 6, 8, 10 | 3.22 | 1.87 (8 → 10) | 135,600; 24 s; 3.94 GB |

- **The free-slip manufactured fields:** `U = (sin πx cos πy cos πz, cos πx sin πy cos πz, −2 cos πx cos πy sin πz)`
  and `V = (sin πx cos πy cos πz, −cos πx sin πy cos πz, 0)`, with `p = cos πx cos πy cos πz`. Both are
  divergence-free and have zero `u·n` and zero tangential strain on every face, so they are exact free-slip
  solutions on the cube.
- **H(div):** `∇·u` ≤ 8e-12 and `v·n` ≤ 3e-15 at every level.
- **Memory grows faster than the dofs:** 2.3k → 113k dofs takes MUMPS from 11 MB to 2.3 GB. That is decision 3.2's
  trigger for an iterative solver, in M3's FSI loop.

- **The integration-marked order tests pass under pytest** (`-m integration`, two workers, 59 s).

M2 is stacked on `docs/adr-032-mechanics-drivers-3d` (the ADR's PR).

## References

- **This repository** at `8766b05`:
  - `backend/`: `unknown_motion.py`, `stokes.py`, `stokes_hdiv.py`, `multiphase.py`, `fsi.py`, `cahn_hilliard.py`,
    `slip.py`, `linear_solvers.py`, `assemble.py`, `fitted_normal.py`, `partition_membrane_3d.py`, `remesh_3d.py`;
    `runner.py`; `pyvcell_bridge/`;
  - `core/`: `bgn_curve.py`, `surface_transfer.py`, `surface_remesh.py`; `formalism/templates.py`;
  - docs: `docs/modeling/declarative-formalism.md`, `approaches.md`, `multiphase-cytoplasm-ale.md`,
    `cell-mechanics/README.md`; `docs/overview.md`; `mms/README.md`;
  - ADRs 010, 011, 018, 025, 028, 029, and 031 (branch `docs/adr-031-moving-cell-3d`).
- **[Dziuk 1991]** Dziuk G. An algorithm for evolutionary surfaces. *Numer. Math.* 58:603–611 (1991). *Not read here*;
  through ADR 018 and `ACKNOWLEDGEMENTS.md`. *Use:* X1's Dziuk scheme.
- **[BGN 2008]** Barrett JW, Garcke H, Nürnberg R. On the parametric finite element approximation of evolving
  hypersurfaces in R³. *J. Comput. Phys.* 227:4281–4307 (2008).
  - *Not read here;* X1 implements the scheme from its structure as `core/bgn_curve.py` states it for curves.
  - *Use:* decision 3.1 (c). Not yet in `ACKNOWLEDGEMENTS.md`, for 2D or 3D; M4 adds it.
- **[Bänsch 2001]** Bänsch E. Finite element discretization of the Navier–Stokes equations with a free capillary
  surface. *Numer. Math.* 88:203–235 (2001).
  - *Not read here;* listed in `ACKNOWLEDGEMENTS.md`.
  - *Use:* the source of `stokes.py`'s tension form, and a candidate curvature treatment (decision 3.3 (b)).
- **[Gross & Reusken 2007]** Gross S, Reusken A. Finite element discretization error analysis of a surface tension
  force in two-phase incompressible flows. *SIAM J. Numer. Anal.* 45:1679–1700 (2007).
  - *Not read here;* cited from memory, bibliographic details unchecked.
  - *Use:* the parasitic-current mechanism on flat boundaries (X5).
- **[Ganesan, Matthies & Tobiska 2007]** Ganesan S, Matthies G, Tobiska L. On spurious velocities in incompressible
  flow problems with interfaces. *Comput. Methods Appl. Mech. Engrg.* 196:1193–1202 (2007).
  - *Not read here;* cited from memory, bibliographic details unchecked.
  - *Use:* spurious velocities and the isoparametric remedy (decision 3.3 (a)).
- **[Taylor & Hood 1973]**, **[Brezzi, Douglas & Marini 1985]**, **[Cahn & Hilliard 1958]**, **[Eyre 1998]**, as listed
  in `ACKNOWLEDGEMENTS.md`. *Not read here.* *Use:* the existing drivers that X2–X6 run.
