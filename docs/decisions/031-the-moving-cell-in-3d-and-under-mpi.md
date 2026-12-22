# ADR 031 — The moving cell in 3D and under MPI

**Date:** 2026-12-18
**Status:** Accepted (Jim, 2026-12-19): decisions 1–8 as recommended — 2 (iv) (b), MUMPS everywhere for the force balance (2D results change in their last digits: accepted); 3 (b), rigid plus normal node motion; increments 3a–3e with MPI last (3d); the semi-implicit size term not before 3b; the 3D E1 and E3 vectors proposed to vcell-core after 3b passes them here. VCell's routing of 3D T9 models is a question for the VCell side. Reviewed once (12 findings, 4 major; "Review" at the end). Asked for by Jim on 2026-12-18: the T9 cell force balance with a moving membrane (ADRs 018–024; the
verification matrix's rows 10–12) in 3D and on several processes.

**Would amend:** ADR 018 decision 7's "3D: … A moving 3D run is refused, since there is no 3D partition remesher"
(`018-*.md` 327–328; ADR 028 is that remesher); ADR 023 decision 7 and ADR 024 decision 6 (the scope: "2D, one
process"); ADR 030 decision 2 (the rigid motion the estimate removes, and where it is computed).

**Builds on** (*checked* in the source at `origin/main` `8766b05` unless marked):
- ADRs 023 and 024: one cell moving in 2D, a material membrane or a growing front, with or without `bulk_radv_diff`
  species on the member; the explicit midpoint rule with a midpoint predictor for the species; `w = (D₁ + D₂)/Δt`;
  a pending half-move made by forward Euler after a remesh.
- ADR 028 with Amendment 1 and its implementation notes: the 3D moving partition, refilled from its own skeleton on
  rank 0 (increment 1), its moving membrane renewed by local surface operations when it degrades (increment 2b), the
  pending half-move carried by node identity or at its provenance on the old triangles (A1 (a′)).
- ADR 029: `geom.normal` on a moving 3D membrane is a 1-ring quadratic fit's normal; `cell_force_balance.py`'s
  `FacetNormal` is left unchanged "by decision" (`029-*.md` decision 3).
- ADR 030: the step guard, `ẑ = ⟨D₂ − D₁, D̃₁⟩/⟨D̃₁, D̃₁⟩` with the front's rigid motion removed; the memory `λ̂`;
  the restore list.
- ADR 026: the entropy corner rule and the Akima slide, 2D only (`026-*.md` decision 2, "Not 3D").

## Context

### What exists (*checked* unless marked)

- **The refusals.** `moving_cell_scope` refuses 3D (`backend/moving_cell.py` 126–127, "a moving cell runs in 2D only;
  3D is a later stage") and more than one process (128–132). The MPI message names "the slide, the contact check and
  the remesh" as serial and says the partition "would skip the first two". That is out of date: since ADR 026
  decision 6 the 2D slide and contact check run on rank 0 from the gathered loop (`moving_partition.py` 328–335,
  `_FrontLoop`). What is still serial is the 2D partition's remesh (`runner.py` 1286,
  `can_remesh = model.geometry.dim == 3 or comm.size == 1`). The runner also refuses every moving cell on an image
  geometry, whatever its dimension (`runner.py` 486–494). No test asserts the 3D or MPI refusals (overview, row 12's evidence).
- **The force balance is dimension-free and MPI-aware.** The term builders take any `gdim` (`force_balance.py`
  92–102, 147–186; the 3D deviator pinned in both dimensions, 81–89). The finiteness check, the energy diagnostic and
  the coefficient minima reduce over ranks (`cell_force_balance.py` 143, 441, 850, 887). The solve is a direct LU
  (`discrete.py` 803–804, `direct_lu`): PETSc's own in serial, MUMPS on several ranks (`linear_solvers.py` 84–92).
  The runner's fixed-skeleton route has no dimension check (`runner.py` 455–545). It writes `v` by component over
  `VECTOR_SUFFIXES[:gdim]` (448, 533, 587). The only 3D test is
  `test_backend_force_balance.py::test_a_3d_force_balance_solves_with_a_wall` (767–774): finite and non-zero, no
  species and no reference value. The only MPI coverage is the ghost-facet classification (overview, row 10).
- **The 3D partition already moves a membrane by a given vector velocity.** In 3D `MovingPartition.prepare` moves the
  membrane's nodes by `h·membrane_velocity`, the midpoint combination `2F − F₁` applied first (`moving_partition.py`
  893–896). There is no slide, and the front-law classification and `_check_held` are 2D only (`law` and
  `_held_trace` are set inside `if gdim == 2`, 567–597). `trace(v)` for the solved velocity is bound in any dimension
  (`vector_traces`, 468–512). The fitted normal replaces `geom.normal` when the front reads it (546–547, 890–891).
  The triggers are the tetrahedra's volume and dihedral angle and the membrane's A3 limits (`degraded`, 813–851). The
  pending move is a collective `PendingMove` (`pending`, 928–956). In 3D it must find every node's twin
  (`prepare_given`, 971–975, `PendingMoveLost`) unless the membrane was renewed (`partition_membrane_3d.remap_pending`,
  332).
- **The moving cell does not use ADR 028's pending move.** Its pending half is `(end time, length)`, made by forward
  Euler from a fresh solve (`moving_cell.py` 449–455). `multi_compartment._half_move` refuses a `PendingMove` for a
  moving cell (352–358). ADR 028 A1 measured what that costs a rotating sphere: about `θ²/4` of radius per pending
  remesh, 2.5 % and 4.8 % by `t = 2` (`028-*.md` A1).
- **With no species, a remesh stop comes before `D₂` exists.** On that path (`moving_cell.py` 413–418) the midpoint
  solve is followed by the `degraded()` check, which returns `(t_end, half)` *before* `D₂` is prepared and before the
  guard judges the stride. With species the order is the other way: `D₂` is prepared and judged first (433–437), and
  the degraded check comes after the corrector (440–442).
- **The step guard is 2D and one-process.** `_rigid_free` removes the mean translation, and the rotation only
  `if points.shape[1] == 2` (`step_guard.py` 82–93). `estimate` is documented "One process" (103–104). It is fed by
  `prepared_front`, which returns this rank's rows, owned and ghost (`moving_partition.py` 1221–1228). So on two
  ranks each would compute its own `ẑ` and could reach a different verdict (*inferred* from the code).
- **What a rejected stride restores** is rank-local: `save_state` (1174–1219), `_save_balance` (`moving_cell.py`
  236–253), the species' `checkpoint` (`multi_compartment.py` 1198–1215). Each rank restores its own part.
- **`region_size`** is re-measured after every move by `remeasure_sizes` (`multi_compartment.py` 540–544). In 3D it
  is the member's volume. vcell-core lowers `measure(c)` in 3D units, with a `depth` only for a 2D geometry
  (vcell-core `spec/semantics/moving-resolved-cell.md` decision 3, *checked* at `9a3285d`).
- **vcell-core refuses 3D moving cells too:** "Several moving cells, junctions and 3D stay refused, as vcell-fenics
  refuses them" (`moving-resolved-cell.md`, decision 5's target work, *checked* at `9a3285d`).

### What vcell-core's vectors give a 3D analogue (*checked* at vcell-core `9a3285d`)

- **E1** (`conformance/math/carried-disk.jsonl`, case `e1`): a unit disk carried at `(VX, 0)` as a *prescribed*
  front, with the exact solution `1 + exp(−λ²Dt) J₁(λr′) cos θ′` in the moving frame (`λ` = 1.8412, the first zero
  of `J₁′`). It is not T9.
- **E3** (`moving-resolved-cell.jsonl`, `zs` and `zv`): T9 `laplacian`, `α = 0.5`, `ζ = 1`, `σ_a = 1`, a growing front
  `trace(v) + v_p·n`. The documents write `v_p` in 3D units, `kp = 3`, `V0 = π/2`, `depth = 0.5`, `S = region_size·depth`;
  the `exact` field restates it in area units, `k = kp·d = 1.5`, `a₀ = π`. The two laws differ:
  - ZV (held, `v = 0`): `v_p = v₀a₀/a − k(a − a₀)`, and `da/dt = 2√(πa)·v_p(a)`;
  - ZS (free): `v_p = v₀a₀/a − k(a − a₀(a₀/a)²)`, and `da/dt = 2√(πa)(v_p + u_r(R))`, with `u_r = C I₁(R/ℓ)`,
    `C = −σ_a ℓ/(α I₁′(R/ℓ))` and `ℓ = √(α/ζ)`.
- **E4** (`myosin-on-moving-cell.jsonl`: `e4a`, `e4_zv`, `e4_zs`, `e4_zs0`, the `g05` variants): 2D, criteria in
  the paper's terms (speed, rear peak, travel, roundness). No 3D counterpart, and the paper is 2D.

### The experiments (*measured* 2026-12-18; scripts in the session's `scratchpad/adr031x/`, not committed; about three minutes of CPU in all)

**X1. The net force of a uniform pressure on a closed triangulated sphere** (`normals_and_guard.py`). The sphere is a
convex hull of jittered Fibonacci points. The table gives `|∫ p n dA| / (p·A)` for three normals: the facet normal,
the P1 interpolant of the area-weighted vertex normal, and the P1 interpolant of ADR 029's fitted normal
(`fitted_normal.fit_normals`).

| nodes | h | facet | area-weighted P1 | fitted P1 |
|---|---|---|---|---|
| 200 | 0.25 | 6e-17 | 1.7e-4 | 4.9e-4 |
| 800 | 0.13 | 3e-16 | 1.4e-5 | 1.0e-4 |
| 3200 | 0.063 | 1e-16 | 3.3e-6 | 1.1e-5 |
| 12800 | 0.031 | 5e-16 | 7.3e-7 | 1.0e-6 |

The facet normal integrates to zero over a closed polyhedron exactly (the divergence theorem on each flat facet).
Neither nodal normal does: a uniform pressure would push the cell with a net force of 1e-4 to 1e-6 of `p·A`.

**X2. `ẑ` on a 3D front, with and without the rotation removed** (`normals_and_guard.py`). The front is a unit sphere
of 3200 nodes. The motion is a translation at 0.9 (E4-ZV's speed), a rotation `ω`, and a stiff shape mode, a P2
radial deformation with `λ = −11` (E4-ZV's 2D stiffness, ADR 030), at `Δt = 0.15`. So the true `z = −1.65`, inside the
rejection bound 1.8. `D₁` and `D₂` are built as the stride builds them, `D₂ = (Δt/2)(2F(x + D₁) − F(x))`.

| `ω` (axis) | `ẑ`, translation removed (today's code in 3D) | `ẑ`, all six rigid modes removed |
|---|---|---|
| 0 | −1.650 | −1.650 |
| 0.1 (z or y) | −1.323 | −1.65 (−1.649 to −1.653) |
| 0.3 (z or y) | −0.512 | −1.64 to −1.67 |
| 1.0 (z or y) | −0.064 | −1.51 to −1.92 |

Today's code in 3D reads a turning cell's stiff mode as nearly neutral. So it would accept a stride outside the
stability bound (*inferred*: the guard was not run, only its estimate). With the six rigid modes removed the
estimate holds to within 16 % at `θ = ωΔt = 0.15`. The script does not rotate the mode. The spread at `ω = 1` is the
midpoint rule's own centripetal term, `D₂ − D₁ ∋ (Δt²/2) ω × (ω × r)`, which is not rigid and so is not removed. Its
size against the mode's depends on the mode's chosen amplitude (0.05), so the 16 % is this script's, not a bound.

**X3. How stiff a size law is in 3D** (`stiffness.py`). E3's ZV law in its area form, `v_p = v₀S₀/S − k(S − S₀)`
with `v₀ = 2.5` and `k = 1.5` (the `exact` field's constants, not the documents' `kp = 3`, `V0 = π/2`, `depth = 0.5`),
linearized at its equilibrium. `S` is the disk's area in 2D (`S₀ = π`). In 3D it is the ball's volume with
`S₀ = 4π/3`: the same law, constants and form applied to a volume, which is **this note's choice**, not a vcell-core
vector. Then `λ = |∂S|·v_p′(S*)`.
- 2D: `S* = 4.3463` (vcell-core's `zv` exact area is 4.346293, a check on the script), `λ = −14.2`, so `Δt < 0.141`.
- 3D: `S* = 5.466`, `λ = −27.8`, so `Δt < 0.072`.

With the same constants the 3D law is about twice as stiff. Its rate scales with the surface area where the 2D
law's scales with the perimeter.

**X4. The cost of one 3D force-balance solve** (`solver_cost2.py`, revised after the review; the first version,
`lu_cost.py`, compared GAMG with PETSc's native LU only). P1 vector on a box mesh `[−1, 1]³`, one process and one
thread. Three solvers:
- PETSc's native LU, what `direct_lu` uses in serial today;
- MUMPS, what it uses on several ranks;
- CG + GAMG at `rtol = 1e-10`, given either the 3 translations (GAMG3) or the 6 rigid modes (GAMG6) as near-null
  space.

Two operators: `laplacian` (`α = 0.5`), and `symmetric` with `η = 0.5` and `η_b = 0`. Four ways of holding the rigid
motions: drag 1; drag 0.01; drag 1 on half the box only ("partial"); or no drag and a wall, `v = 0` on `x = −1`. The
GAMG columns give the time, the iterations and the relative difference from MUMPS's solution. Every GAMG solve
converged (reason 2).

| dofs | operator, drag | native LU | MUMPS | GAMG3 | GAMG6 |
|---|---|---|---|---|---|
| 10,125 | lap, 1 | 0.66 s | 0.15 s | 0.06 s, 15, 7e-11 | 0.10 s, 14, 1e-10 |
| 10,125 | sym, 0.01 | 0.68 s | 0.16 s | 0.12 s, 79, 4e-10 | 0.14 s, 44, 3e-10 |
| 36,501 | lap, 1 | 8.8 s | 1.34 s | 0.25 s, 16, 9e-11 | 0.44 s, 15, 9e-11 |
| 36,501 | sym, 1 | — | 1.39 s | 0.33 s, 32, 2e-10 | 0.52 s, 25, 2e-10 |
| 36,501 | sym, 0.01 | — | 1.39 s | 0.50 s, 94, 4e-10 | 0.63 s, 55, 1e-9 |
| 36,501 | sym, partial | — | 1.38 s | 0.42 s, 64, 9e-11 | 0.59 s, 44, 2e-10 |
| 36,501 | sym, wall | — | 1.35 s | 0.39 s, 71, 3e-11 | 0.57 s, 50, 2e-10 |
| 89,373 | lap, 1 | 57 s | 6.8 s | 0.65 s, 16, 2e-10 | 1.23 s, 16, 7e-11 |
| 89,373 | sym, 0.01 | — | 6.9 s | 1.45 s, 106, 1e-9 | 1.87 s, 66, 3e-10 |
| 89,373 | sym, wall | — | 6.8 s | 1.27 s, 83, 3e-11 | 2.21 s, 58, 1e-10 |

(The other rows at 10k and 89k behave like these; the full log is the script's output.)
- MUMPS is 4–8× faster than native LU.
- For the `symmetric` operator the rotations help GAMG's iteration count (79 → 44 at drag 0.01), but not its time at
  these sizes. For `laplacian` they do nothing, as expected: there only the translations are near-null.
- GAMG's solution differs from MUMPS's by 1e-10–1e-9.

For scale, Netgen's unit ball has 535, 4,118 and 7,987 nodes at `maxh` = 0.2, 0.1 and 0.07 (1.6k, 12k and 24k
velocity dofs). There MUMPS is a few tenths of a second a solve, and a stride takes two. A box is not a ball, so the
times are only indicative for a cell's mesh (*inferred*).

## Decisions

1. **Scope and order.**
   - **(a) Analytic geometries first, in four increments** (decision 8): the 3D force balance with species on a fixed
     skeleton (row 10), then row 11 serial, then row 12 serial, then both under MPI. Images come after.
   - (b) Rows 11 and 12 together. Species add the predictor, the corrector and the bulk transfer beside a renewed
     membrane. Their failures would then be indistinguishable from the motion's, which ADR 024 kept apart in 2D.
   - (c) Images with the analytic increments. The pieces exist: ADR 028 increment 2b renews an image membrane before
     the run (`runner._renew_an_image_membrane`). But a rasterized cell starts with a SurfaceNets membrane. Separating
     its shape error from the force balance's needs the rasterized-twin test that rows 8 and 16 use (overview row 16).
     And the runner refuses every image moving cell today, 2D included (`runner.py` 486–494), so 2D image cells are
     not running either.
   - **What stays out of scope, unchanged** (ADR 023 decision 7, ADR 024 decision 6): several members, a member
     touching the box, another membrane, species in the medium, membrane species on the moving membrane (the solved
     `ρ∇_Γ·v_Γ` dilution), region variables, and non-diffusing species.
   - *Recommendation: (a).* Images (2D and 3D) follow as a fifth increment: lift `runner.py` 486–494 once a
     rasterized-twin moving cell matches its analytic run as row 16's twins do.

2. **The 3D force balance, and which normal it reads.**
   - **What row 10 lacks in 3D** (*checked*: no code refuses it; Context). Not code, but a test that would show it
     right, and a solver that scales:
     - **(i) A 3D fixed-skeleton run with species** through the multi-compartment solver and the runner: a member
       species riding `v` (ADR 020), on a ball in a box, with conservation to round-off and `v` written by component.
     - **(ii) A reference value.** A manufactured solution for T9 is possible inside the formalism (*derived here*).
       Take an irrotational `v = ∇ψ` with the `laplacian` operator. Then `−αΔv + ζv − ∇σ_a = ∇(ζψ − αΔψ − σ_a)`,
       which vanishes for `σ_a = ζψ − αΔψ`, an `active_stress` expression of `geom.x`. On the free membrane the
       natural condition is the traction `t = α(∇∇ψ)n + σ_a n`, an expression of `geom.x` and `geom.normal`. That is
       the one place the force balance reads the normal (`cell_force_balance.py` 474–521). The `symmetric` operator
       works the same way, since `∇·(2η dev ε(∇ψ)) = (4/3)η∇Δψ` is also a gradient (*derived*). It becomes an `mms/`
       case on a 3D ball, the force balance's first.
       - **What it does not exercise:** it tests the viscous, drag and active-stress terms and the traction only. Not
         the tension or the semi-implicit tension, not a wall or `dirichlet` condition, not the coupling to species,
         and not the geometry error, which the traction's facet normal folds into the data. Those are covered by the
         3D E3 runs (decision 7), the wall case, and the species run (i).
     - **(iii) A two-rank solve against one rank** (none today, Context).
     - **(iv) The solver** (X4). Today's serial native LU costs 9 s at 36k dofs and 57 s at 89k. MUMPS costs 1.3 s
       and 6.8 s, and at a cell's size (12k–24k dofs at `h` = 0.1–0.07) a few tenths of a second.
       - **(a) CG + GAMG in 3D.** 4–10× faster than MUMPS at 36k–89k dofs. But it needs, beyond what exists:
         - a non-convergence policy (the harmonic extension falls back to LU, `discrete.py` 356–389);
         - a near-null space rebuilt after every move and every refill, because the rotation modes depend on the
           coordinates, set on the matrix before `PCSetUp`;
         - for the `symmetric` operator with `η_b = 0`, the ten conformal Killing fields of `dev ε` as its kernel.
           Drag removes them from the exact null space, but not from the near-null space when the drag is small:
           drag 0.01 took 79–106 iterations with three modes (X4);
         - acceptance that its answer differs from a direct one by 1e-10–1e-9. That perturbation reaches the moved
           positions, and so the thresholds (decision 6).
       - **(b) MUMPS everywhere,** in serial too (`DIRECT_MUMPS`, `linear_solvers.py` 76–81).
         - One solver at every rank count, so serial and parallel do not differ by a solver.
         - No iterative non-convergence path.
         - ADR 030's exact-restore argument kept as it is (a direct solve, no initial guess, `moving_cell.py`
           237–238).
         - The change applies to 2D as well. It changes 2D results in their last digits (*inferred*: another
           factorization's rounding), so the 2D moving-cell tests' tolerances are rechecked.
       - (c) Native LU as today.
       - (d) A user option.
       - The `symmetric` operator with `η_b = 0` and a weak drag stays SPD only through the drag or the wall, as ADR
         018 decision 4 requires. A direct solve does not care how weak.
   - **The normal in tractions and in the tension: the facet normal** (ADR 029 decision 3 left it unchanged; this
     decision gives the reason):
     - **(a) The facet normal** (`force_balance.py` 147; `cell_force_balance.py` 213 for `geom.normal` in a
       traction). The tension term `γ∇_Γ·φ` evaluated with the facet normal is the exact first variation of the
       polyhedral membrane's area: `d/dε |Γ_h + εφ| = ∫ ∇_Γ·φ` on each flat facet [Dziuk 1991]. So the
       semi-implicit scheme (ADR 018 decision 5) dissipates the discrete area it measures. And nothing has to be
       gathered at each solve.
       - **The criterion is discrete compatibility with the bulk terms.** The bulk pressure and active stress enter
         as `∫_{Ω_h} σ ∇·φ`. On the polyhedral domain that equals `−∫ ∇σ·φ + ∫_{∂Ω_h} σ φ·n_facet` exactly, facet by
         facet. So a traction `σ n` written with the facet normal balances a uniform bulk stress identically, node by
         node. With any nodal normal it balances it only to `O(h)` pointwise. X1's net force is one integrated
         symptom of that.
       - The manufactured case (ii) would show the pointwise mismatch directly: its traction `σ_a n` must cancel the
         bulk term's boundary part.
       - This agrees with ADR 029, whose decision 3 kept `FacetNormal` for tractions.
     - (b) ADR 029's fitted normal. It is second order at the nodes, but it is not the variation of any discrete
       area. A uniform pressure then pushes the cell with a spurious net force, 1e-4 of `p·A` at `h ≈ 0.13` (X1). That
       is a small self-propulsion, but on exactly the quantity a migrating cell is measured by: its centroid.
     - **Where each belongs.** The force balance is a weak form integrated facet by facet, so it takes the facet
       normal. The front's velocity is evaluated at nodes, so it takes the fitted normal (ADR 029, already in place
       through `MovingPartition`). The two meanings of `geom.normal` in 3D are recorded in the summary, as ADR 029
       decision 8 does for the front.
   - *Recommendation:* (i)–(iii) as row 10's 3D test set; (iv) (b), MUMPS everywhere, with GAMG left for a later note
     if cells past about 100k dofs make the cost bind; the normal (a).

3. **The moving membrane in 3D: ADR 028's partition, and which motion its nodes take.**
   - **Reused unchanged:** the harmonic extension with static regions held (`moving_partition.py` 600–660), the rank-0
     refill (increment 1), the membrane renewal by local operations (increment 2b), its stops and `RenewalGuard`, and
     the contact stop. The member's species are the inside compartment's, so they take the bulk transfer: exact on a
     refill, locally conservative with the sliver correction beside a renewed membrane (ADR 028 decision 2). The
     medium carries no species in scope.
   - **What differs from a prescribed front.** The velocity is the force balance's, read at the membrane through
     `trace(v)` (ADR 023 decision 2). A material membrane moves by `trace(v)`. A growing front moves by `trace(v)` plus
     `s·n`, with `n` the fitted normal (decision 4). In 2D the slide removes the tangential part of either: the cubic or
     Akima slide puts the nodes back at their arc-length fractions (`moving_partition.py` 558–597; ADR 026 decision
     2). In 3D nothing does (Context). So a free front's nodes, or a material membrane's, follow the cytoplasm's
     tangential flow. In E4-ZS-type cells that flow converges on the myosin peak at the rear (*inferred* from the 2D
     model, ADR 024 Context). The triangles there shrink at the rate of the flow's surface divergence. They are
     renewed when the shortest edge passes A3's limit, and each renewal is an inexact bulk transfer beside the
     membrane. Two renewals within one stride's integration stop the run (`MembraneRemeshLoop`).
   - **The options for the nodes' motion:**
     - (a) **As the law says:** the full `trace(v)` (+ `s·n`); the renewal absorbs the crowding.
     - (b) **Rigid plus normal.** Split the front's displacement (after the midpoint combination, as ADR 028
       decision 4 requires of any slide) into its least-squares rigid part (decision 5's six modes) and the rest.
       Keep the rigid part whole and only the normal component of the rest, `((d − d_rigid)·n_fit) n_fit`. The front's
       shape depends only on its normal motion, so the geometry is unchanged to first order (the projection changes the
       surface by `O(|d_t|² κ)`, *inferred*). A translating or turning cell's mesh moves rigidly (no crowding). The
       tangential flow no longer moves the nodes. This is the 3D counterpart of the 2D slide: both keep the normal
       motion and discard a reparametrization. It changes `w`, the mesh velocity, not the material's `v`.
       - **The transport form does not change.** The member's species move by `carrier − w_cell`
         (`multi_compartment.py` 724–730), with `w = (D₁ + D₂)/Δt` (ADR 024 decision 3). No membrane species is in
         scope; when one is, it is transported relative to `w_Γ` as in 2D (ADR 014 decision 4).
       - **Its numerical effect does** (*inferred*).
         - Under (a), `w = v` at the membrane's nodes. So the mesh's discrete volume rate equals `∫ ∇·v_h` over the
           member, a GCL-like identity. A uniform concentration then stays uniform whatever `v` is.
         - Under (b), `v − w` at a membrane node is tangential to `n_fit`, not to its facets. So between the mesh's
           volume change and the material's divergence there is a local inconsistency of `O(h)·|v_t|`. It moves mass
           locally but creates none: the transport is conservative and the moves carry the moments.
         - The semi-implicit tension's "dissipates the area it measures" (ADR 018 decision 5) assumes the nodes move
           by `Δt·v`. Under (b) that holds to first order only.
       - **A test that separates them:** a uniform concentration under a divergence-free, non-rigid tangential flow
         (`velocity_override`). Under (a) it stays uniform to round-off. Under (b) its departure is measured and
         recorded against `h`.
     - (c) **A tangential relaxation** (a 3D slide). ADR 028 decision 4 measured one failing on the furrow at h = 0.5.
     - (d) **Normal only** (no rigid part kept). Rejected: a translating sphere's equator nodes would stand still
       while the cell passes through them, so its leading triangles stretch and its trailing ones crowd at once
       (*inferred*).
   - **Not decided by measurement here.** (b)'s benefit is inferred. It must be measured in increment 2 on a
     material sphere with a converging tangential flow (`velocity_override`): renewals per unit time with (a) and
     (b), the centroid's and the volume's drift against a run with no projection, and the totals.
   - **Not a first departure from `trace(v)`.** In 2D the cubic or Akima slide already moves a material membrane's
     nodes differently from `trace(v)`: every 2D front is slid back to its arc-length fractions after the midpoint
     combination, by the Akima slide for a normal law and the cubic one otherwise (`moving_partition.py` 1074–1077,
     material membranes included; the log names which, 589–597). (b) is the 3D analogue of that slide.
   - *Recommendation: (b)*, behind both measurements: fewer renewals, and the uniform-concentration departure small
     against the discretization error. If either fails, (a), and the note records it. Mesh motion, refill and renewal
     are ADR 028's, unchanged.

4. **Front laws in 3D.**
   - **A material membrane** moves with `trace(v)` (subject to decision 3). It needs no corner rule: the force
     balance's tension and drag smooth it, and the semi-implicit tension damps grid-scale modes (ADR 018 decision 5).
     In 3D that damping also acts on a rigid rotation, at `Δt|ω|²∫γ(1 + (ω̂·n)²)` (`018-*.md` 248–255), a first-order
     drag on a turning cell that 2D does not have the same way.
   - **A growing front**, `trace(v) ± s·n`, reads ADR 029's fitted normal, which is second order whatever the
     valence. That is what the 3D E3 test (decision 7) measures. ZV-type fronts hold `v = 0`, so they are normal laws
     in ADR 026's sense. In 3D their `_check_held` assertion (`moving_partition.py` 1030–1048) is not made, because the
     classification (`front_law`) runs only in 2D, where it also selects the corner rule and the Akima slide. This
     decision takes **only the held check** into 3D: the held variable is found from the membrane's `dirichlet`
     zero condition as `front_law` finds it, and `_held_trace` is set; the corner rule and the slide stay 2D. It costs
     one reduction per evaluation.
   - **A compressing front** (a non-uniform `s` at a concave rear, E4-ZV's case): ADR 026's corner rule is the
     intersection of the two offset edges, `F(n₁ + n₂)/(1 + n₁·n₂)`, and it is 2D. Options:
     - (a) **none in 3D:** a front that focuses into a cusp stops by name (`FrontCannotAdvance` after a fresh mesh's
       first move, or a renewal's quality or contact stop), as ADR 028 decision 7 already says for 3D prescribed
       normal laws;
     - (b) **face offsetting:** the 3D generalization of that intersection, each node moved to the least-squares
       intersection of its incident facets' offset planes, `(Σ A_k n_k n_kᵀ)⁻¹ Σ A_k F n_k`, restricted to its
       well-conditioned eigenspace. This is Jiao's face-offsetting method [Jiao 2007], *not read here*. It is new code,
       for 3D prescribed fronts as much as for the cell.
   - *Recommendation:* the material and growing fronts as above; the compressing front (a) now. (b) gets its own note
     if the 3D E4-ZV run (decision 7) shows the rear mode that 2D E4-ZV showed (ADR 026 Context).

5. **Time stepping.**
   - **The stride is unchanged:** ADR 024's midpoint predictor-corrector, with `w = (D₁ + D₂)/Δt`. Nothing in it
     depends on the dimension (*checked*: `moving_cell.py` 400–446 reads only `MovingPartition`'s dimension-free API).
   - **The pending half-move: ADR 028 A1 (a′) for the moving cell,** in place of forward Euler.
     - Carry the prepared membrane displacement `D₂,Γ` (`MovingPartition.pending`). After a refill, make it by node
       identity. After a renewal, make it at each new node's provenance on the old triangles (`remap_pending`).
     - That removes the `θ²/4`-per-remesh drift A1 measured on the rotating sphere, which a turning 3D cell would show
       (*inferred*: the same forward-Euler half, the same remeshes).
     - `D₂` was prepared from the predictor's `m*` and `v^{n+½}` (ADR 024 decision 2 (b)). Carrying it is exactly the
       stride's move, where a re-solve on the new mesh would read `mⁿ⁺¹` (the reason A1 chose (a′) over (a)).
     - **With no species there is no `D₂` to carry today** (Context: `moving_cell.py` 413–418 stops for a remesh
       before preparing it). So on that path the order changes to the species path's. After the midpoint solve,
       prepare `D₂` and let the guard judge it. Only then check `degraded()`. If a remesh is needed, the stride
       stops with `motion.pending(t_end, half)`, the prepared `D₂,Γ`, as the pending move. A rejected stride is
       restored before any remesh is asked for. A stride that would need a remesh *and* is rejected is redone at the
       shorter step first; the degraded check then comes again on the redo. The cost is one extension solve
       (preparing `D₂`) on a stride that then stops, *inferred* small against a remesh.
     - `_half_move`'s refusal (`multi_compartment.py` 352–358) is lifted in 3D. 2D keeps forward Euler until the 2D
       pending move is converted too (ADR 028 A1's last item; not this note).
   - **The guard's rigid motion: six modes in 3D** (X2). With the front's node positions `xᵢ` and displacements `dᵢ`:
     - Let `c` be the node-weighted centroid and `rᵢ = xᵢ − c`. The translation removed is the mean displacement,
       `d̄ = mean(dᵢ)`; write `dᵢ′ = dᵢ − d̄`.
     - The rotation removed is the least-squares infinitesimal rotation `ω`, from `I ω = Σ rᵢ × dᵢ′` with the
       inertia tensor `I = Σ (|rᵢ|² 𝟙 − rᵢ rᵢᵀ)`.
     - The rigid-free displacement is `dᵢ′ − ω × rᵢ`. With centred `rᵢ` the translation and rotation fits decouple,
       since `Σ ω × rᵢ = 0` (*derived*). In 2D the formula reduces to `step_guard.py` 88–92's scalar `ω`.
     - `I` is singular only for collinear nodes, which no closed surface has. A guard against `det I = 0` keeps the
       translation-only result.
     - The same function removes the rigid part of `D₂ − D₁`, as in 2D, and serves decision 3 (b).
   - **The stiffness.** A size law's `λ` scales with the surface area (X3: −27.8 against −14.2 with E3's constants).
     The guard learns it, as it learned E4-ZV's in 2D, and caps the step at `z_target/λ̂` (about 0.036 here). The
     semi-implicit size term (ADR 030 decision 1 (b), "its own note") would lift that limit at its source. It is not
     part of this note, but 3D makes it twice as useful (open question 1). The tension's own stiffness is
     semi-implicit already (ADR 018 decision 5).
   - *Recommendation: yes,* each item as stated.

6. **MPI.**
   - **Parallel as they are:** the force balance (MUMPS, decision 2; its checks reduce), the species'
     integrator (the multi-compartment solver's, parallel since stage 5a), the moves' moment carry, `remeasure_sizes`,
     and the partition's harmonic extension.
   - **On rank 0, as ADR 028 already does:** the 3D contact stop, the refill, the renewal with its stops, the fitted
     normal (`_FrontSurface`, `moving_partition.py` 408–448) and the pending move's remap. Each outcome is broadcast
     before the next collective.
   - **What the moving cell assumes serial** (Context), and the change for each:
     - **The guard's estimate** reads this rank's rows of the front, ghosts included (`prepared_front`). It becomes a
       reduction over owned rows only. Every sum is a reduction: the mean, the centroid, `I` and the torque (decision
       5), the inner products, and the node count. `ds_min` is a MIN; the place of the largest `|D₂ − D₁|` is a MAXLOC,
       as `front_step.record` does (`front_step.py` 270–280). The non-finite check is reduced, so every rank raises
       `NonFiniteFront` together.
       - Then **rank 0's `ẑ` and flag are broadcast**, and every rank judges with them. The MPI standard does not
         promise that an allreduce returns bit-identical results on every rank. A verdict that differed would split
         the ranks into different strides, and they would deadlock.
     - **The restore** (rank-local on every rank, Context) needs no change. Each rank restores its part, and the
       reassembly and re-measure that follow are collective (*inferred*). This is tested by ADR 030's bit-for-bit redo
       test on two ranks.
     - **`moving_cell_scope`'s MPI refusal** (128–132) is lifted in 3D. In 2D it stays, with a corrected message: the
       2D partition does not remesh on several processes (`runner.py` 1286; overview "Where the matrix is heading", row
       9), so a parallel 2D moving cell would stop at its first remesh. It is lifted when that follow-up gathers the 2D
       remesh to rank 0.
   - **Reproducibility.** MUMPS with `MUMPS_REPRODUCIBLE` keeps two runs on the same ranks identical
     (`linear_solvers.py` 33). Two ranks against one agree to round-off per solve, not bit for bit. The harmonic
     extension of the partition is CG + GAMG at `rtol = 1e-10` (`moving_partition.py` 640–652), and its aggregation
     depends on the partition. So the interior's moved positions differ between rank counts by about 1e-10
     (*inferred* from X4's GAMG differences). The membrane's own positions differ only by the direct solves'
     round-off, about 1e-14 (*inferred*).
   - **What can be compared across rank counts.** A refill re-meshes from the moved positions. Its thresholds (the
     tetrahedra's `degraded`, the membrane's A3 limits, the renewal's stops) and the guard's verdict are comparisons
     against a bound. A 1e-10 difference can move one of them to another stride. After that the two runs are on
     different meshes and can be compared only to the discretization error. ADR 028's 1.1e-11 was a prescribed front
     with bit-identical input to each move; a solved front does not have that. So:
     - **node by node, to 1e-9, before the first refill or renewal** (a run short enough to have none, and a run
       compared at the last output before its first);
     - **through refills, integrals only:** totals to 1e-12 on each run, and the volume, centroid and `region_size`
       history against one rank to a tolerance set from that run's own `h`-refinement difference;
     - the guard's `λ̂` and the strides taken are recorded, not compared.
   - **Rank 0's memory.** Refills and renewals gather the whole partition to rank 0. ADR 028 measured 1.82 GB there at
     137k tetrahedra (A5 and its increment 1 notes). A migrating cell refills repeatedly, so the peak is logged at
     each refill, as ADR 028 already does.
   - *Recommendation: yes,* the reduction with rank 0's `ẑ` broadcast, and the comparison targets above.

7. **Verification.**
   - **Rigid motions through `velocity_override`** (`moving_cell.py` 272, 311–312). The override gives `v` exactly, so
     these test the moving machinery with the force balance's errors removed.
     - **A translating ball with a carried species, E1 in 3D** (*derived*, not in vcell-core). `u = 1 + exp(−λ²Dt)
       j₁(λr′) cos θ′` in the frame moving at `(VX, 0, 0)`, with `λ` ≈ 2.0816, the first zero of `j₁′`. It is exact
       for a species with no flux relative to the moving membrane. The centroid's displacement is exactly `VX·t`, and
       the field converges in `h` and `Δt`. Run through refills, so the bulk transfer is in it.
     - **A turning ball**, the twin of ADR 028's rotating sphere on the moving-cell path: the radius at stride ends
       within ADR 028 decision 8's bound, with A1 (a′) (decision 5) asserted to remove the per-remesh step.
   - **3D E3, exact ODEs on a sphere** (*derived here*; a uniform normal speed keeps a sphere a sphere). With
     `V = region_size(cell)`, `S(V) = (36π)^{1/3}V^{2/3}` and `R = (3V/4π)^{1/3}`:
     - **ZV:** `dV/dt = S(V)·v_p(V)` (X3's law: E3's ZV law in area-form constants, applied to the volume; this note's choice), `λ = −27.8`. Test the transient's order in `Δt` (≥ 1.8, ADR 023's
       method, `h` fixed) and `V` against the ODE at equilibrium.
     - **ZS:** with E3's ZS law, not ZV's, in the same volume form (this note's choice):
       `v_p(V) = v₀V₀/V − k(V − V₀(V₀/V)²)`, `V₀ = 4π/3`. Then `dV/dt = S(V)(v_p(V) + u_r(R))`, with `u_r = C i₁(R/ℓ)` and `C = −σ_a ℓ/(α i₁′(R/ℓ))`, where `i₁` is the
       modified spherical Bessel function. This is E3's 2D formula with `I₁` replaced by `i₁`. It comes from the radial
       field `f(r) r̂`, whose vector Laplacian is `(f″ + 2f′/r − 2f/r²) r̂`, with `α f′(R) = −σ_a` at the free edge.
     - Both read `region_size` only, so the space error is the fitted normal's and the polyhedral volume's. `h` and
       `Δt` are refined separately (`motility-end-to-end.md`'s warning, ADR 023 decision 8).
   - **The force balance's manufactured case** (decision 2 (ii)) on a fixed 3D ball: order in `h`, L2 expected near 2
     (*inferred*; the curved 3D cases show L∞ 1.62–1.83, overview).
   - **3D E4, measured and recorded, not asserted.** E4-ZS0's law on a ball:
     - myosin conserved to round-off over moves, refills and renewals;
     - the centroid's travel and the roundness, recorded against the 2D criteria for comparison only, since the
       paper and the criteria are 2D;
     - an E4-ZV-type run, recording its speed, the guard's `λ̂`, and whether its rear develops the mode of decision 4.
   - **MPI:** each of the above on two ranks against one, to decision 6's targets: node by node to 1e-9 before the
     first refill or renewal; through refills, totals to 1e-12 and the volume, centroid and `region_size` histories
     to a tolerance set from the run's own `h`-refinement difference. Also one rejected stride redone on two ranks, and
     a refusal test for 2D MPI.
   - **Refusals** (none tested today, Context): 2D MPI, images, and each out-of-scope item of decision 1, through
     `integrate_multi_compartment` and the runner.
   - **For vcell-core** (to send on Jim's word, not changed from here): two 3D vectors this note can check exactly, E1
     in 3D (the carried ball) and E3 in 3D (ZV and ZS on a ball, the ODEs above). Also the lifting of vcell-core's own
     3D refusal (`moving-resolved-cell.md` decision 5) once increment 3b lands.
   - *Recommendation: yes.*

8. **Increments and refusals.** Each increment is one PR. Each lifts only its own refusal.

   | # | What lands | Matrix cells | Refused until then, by name |
   |---|---|---|---|
   | 3a | Row 10 in 3D: decision 2 (i)–(iv), the T9 MMS case, MUMPS for the force balance in every dimension | row 10: 3D ~ → ✓, MPI ~ → ✓ (a solve), MMS gains the force balance | — (row 10 3D is not refused today) |
   | 3b | Row 11 in 3D, serial: lift `moving_cell_scope`'s 3D refusal for a cell with no species; the six-mode guard (dimension-free, reduced); A1 (a′) for the cell in 3D; decision 3 (b) behind its measurement; `_check_held` in 3D; the rigid-motion and E3-3D tests | row 11: 3D R → ✓ | 3D with species (to 3c); MPI (to 3d) |
   | 3c | Row 12 in 3D, serial: species on the 3D cell; E1-3D; E4-3D measured | row 12: 3D R → ✓ | MPI (to 3d) |
   | 3d | Rows 11 and 12 on several ranks in 3D: lift the MPI refusal in 3D | rows 11, 12: MPI R → ✓ (3D) | 2D MPI (to the 2D remesh gather) |
   | 3e | Images (every image moving cell is refused today, 2D included), after a rasterized-twin moving cell (decision 1) | rows 11, 12 on images | images (`runner.py` 486–494) |

   - **Stays refused by name, with no date:** several members, a member on the box, other membranes, medium and
     membrane species, region variables, non-diffusing species (decision 1); a 3D compressing front's cusp
     (decision 4 (a)).
   - **The refusal messages** name the increment that lifts them, as ADR 023's do ("stage 4b").
   - *Recommendation: yes,* in this order. 3d may merge with 3c if the 3c tests run under `mpiexec -n 2` from the
     start (the cheaper path, *inferred*).

## Not decided here

- **The semi-implicit size term** (ADR 030 decision 1 (b)), which 3D's doubled stiffness makes more pressing.
- **A 3D corner rule** (decision 4 (b)), until 3D E4-ZV asks for one.
- **A frame that moves with the cell.** A migrating cell sweeps through a fixed box, so the volume mesh refills about
  as often as it travels a few cells' width (*inferred*, from ADR 028 S1's interval of 0.20–0.25 at ω = 3). A box
  re-centred on the cell would remove most refills. That is a geometry change, not this note.
- **Several cells, contact between cells, a cell on the box** (stages 4b and 4c of ADR 019).
- **The 2D partition's parallel remesh,** which decides 2D MPI (overview, row 9's follow-up).
- **The VCell Java side:** whether `FenicsSolver` routes a 3D T9 model at all is *not checked*. The local `../vcell`
  checkout at `b9663d3462` has no match for "fenics" (reported by the review), so it could not be checked there
  (question 5).
- **The cost as a cell travels** (*inferred*, not measured):
  - the fitted normal is computed on rank 0 at each evaluation, two per stride (three with a predictor); ADR 029
    planned it batched at tens of milliseconds at 10k nodes;
  - each refill was 57 s a stride after it at 457k tetrahedra (ADR 028 S4), and a translating cell refills about
    every few cell widths of travel (next item);
  - a cost per stride and per refill is logged in increment 3b's E3-3D run and recorded in the tracker.

## Questions for Jim

1. Should the semi-implicit size term (ADR 030 decision 1 (b)) come before 3b, given 3D's doubled size stiffness, or
   stay after it?
2. Decision 3 (b), rigid plus normal, is the 3D analogue of the 2D slide, which already moves a material membrane's
   nodes differently from `trace(v)` (`moving_partition.py` 1074–1077). It touches the mesh, not the material, at an
   `O(h)·|v_t|` local cost (decision 3). Acceptable, given the two measurements it waits on?
3. Is the order 3a → 3b → 3c → 3d right, or should MPI (3d) ride along with each increment?
4. Should the two 3D vectors (E1-3D and E3-3D) be proposed to vcell-core now, or after 3b shows they pass here?
5. Does VCell's `FenicsSolver` route a 3D T9 model today, or refuse it? It could not be checked here.
6. MUMPS for every force-balance solve, 2D included (decision 2 (iv) (b)): it changes 2D moving-cell results in their
   last digits. Acceptable?

## Review

One independent review (2026-12-18) of `60bdfe2`. It re-ran X1–X3, which reproduced exactly. It checked every code
citation in the source. It confirmed the six-mode least-squares rotation, the MMS identity, the 3D ZS radial solution
and its sign, E1-3D's `λ`, `θ²/4` against A1's 0.0028, and the split between the facet normal for tractions and the
fitted normal for motion. Twelve findings, each answered in the note:

| # | Severity | Finding | Answer |
|---|---|---|---|
| 1 | major | A1 (a′) is undefined for a cell with no species: that path stops for a remesh before `D₂` is prepared or judged | Context; decision 5: on that path `D₂` is prepared and judged before the degraded check, and the prepared `D₂,Γ` is carried |
| 2 | major | X4 compared GAMG with native LU only; MUMPS is far faster; weigh "MUMPS everywhere" | X4 re-measured with MUMPS (1.34 s vs 8.8 s at 36k dofs); decision 2 (iv) now recommends (b), MUMPS everywhere, and states what GAMG would need |
| 3 | major | The near-null-space claim was imprecise (translations only for `laplacian`; conformal Killing fields for `symmetric`, `η_b = 0`, with small drag) | X4 measured `symmetric`, `η_b = 0`, drag 0.01, partial drag and a wall; decision 2 (iv) (a) states it; GAMG is no longer recommended |
| 4 | major | Node-by-node agreement across rank counts through refills is likely unattainable | Decision 6: node by node before the first refill; integrals, with tolerances from the run's own `h` difference, after it; decision 7 follows |
| 5 | minor–major | Net force is one symptom; the criterion is discrete compatibility with the bulk stress term | Decision 2: the compatibility argument, with the MMS showing it directly; ADR 029 decision 3 agrees |
| 6 | minor–major | 3 (b) leaves the transport form unchanged but has an `O(h)·|v_t|` GCL-like effect, and it weakens the semi-implicit tension's dissipation to first order; question 2 misframed | Decision 3: the form (`multi_compartment.py` 724–730), the effect, the uniform-concentration test, the 2D slide as precedent; question 2 reframed |
| 7 | minor | E3 mis-stated: ZS's law differs from ZV's; the vectors' constants are `kp = 3`, `V0 = π/2`, `depth = 0.5` | Context; X3 and decision 7 name the laws and label the 3D forms as this note's choice |
| 8 | minor | Say what the MMS does not exercise | Decision 2 (ii) |
| 9 | minor | Broadcast `ẑ` from rank 0; drop the gather strawman | Decision 6 |
| 10 | minor | X2's explanation did not match the script; "would accept" is inferred | X2 rewritten: the midpoint rule's centripetal term; amplitude-dependent; inferred marked |
| 11 | minor | `_check_held` in 3D needs `front_law`, which also selects the corner rule and slide | Decision 4: only the held check is taken into 3D |
| 12 | minor | Missing: rank-0 memory, the fit and refill costs, the VCell routing question, all images refused | Decision 6 (memory); Not decided (costs, VCell); question 5; decisions 1 and 8, Context (images) |

## Implementation notes (increment 3a, 2026-12-19)

Built on branch `feat/031-3a-force-balance-3d`. Deviations and what the ADR did not settle, only:

- **No refusal had to be lifted.** As Context says, the runner's fixed-skeleton route already ran in 3D; the 3D run
  with species (decision 2 (i)) passed unchanged. The tractions already read the facet normal (decision 2's (a)); no
  code changed for it. What 3a adds is the solver and the tests.
- **MUMPS everywhere** (decision 2 (iv) (b)) is a new optional field on the IR, `DiscreteProblem.solver_options`
  (`backend/discrete.py`; None keeps `direct_lu`), set to `DIRECT_MUMPS` by `assemble_force_balance`. It is an IR
  field, so it is named here (CLAUDE.md: an IR change starts as a note). **2D results changed in their last digits**,
  as accepted: the 2D myosin disk's velocity by 2.2e-15 of its maximum; a material disk relaxing from radius 1.2 to
  t = 0.5 (20 strides) by 3.6e-15 in area and 1.8e-15 in node position (native LU against MUMPS, measured). The 2D
  force-balance, moving-cell and step-guard tests (236) pass without any tolerance changed.
- **The manufactured case** (decision 2 (ii)) is a new `mms/` harness, `force_balance` (solver label `fenics-qs`,
  quasi-static), with two cases rather than one: 3D with the `symmetric` operator and a bulk viscosity
  (`force_balance3d_symmetric_ball`), and the 2D twin with the `laplacian` operator (`force_balance_laplacian_disk`),
  so each operator is checked once. P1 velocity (the runner refuses other degrees for T9). Expected order 2 in L²;
  measured L² 1.93 (3D, nested h = 0.1 / 0.05) and 1.95 (2D, re-meshed h = 0.1 / 0.05 / 0.025). The suite's gate
  reads the nodal L∞ order: 1.68 and 1.61, which pass its 1.5 threshold with a thin margin in 2D (the same shortfall
  the curved cases show, `mms/README.md`). The 3D base level h = 0.2 is pre-asymptotic (L² order 1.59 from it), so
  the gate sweeps the two refined levels, as the other 3D ball cases do. Both cases take under 30 s and are in the
  default gate.
- **Two ranks against one** (decision 2 (iii); decision 6's target): the 3D species run through the CLI, every field
  node by node to ≤ 2.6e-14 of its scale (asserted 1e-12), totals to rtol 1e-12. The velocity's components are
  compared against the velocity's maximum, not each its own: `v_y` is only the mesh's asymmetry (the myosin has no
  gradient in y), and against its own tiny maximum the gap read 0.35. The mesh is small (317 member tetrahedra, 151
  and 166 per rank).
- **The refusal messages** now name their increments (decision 8): 3D names 3b (3c with species); the MPI message is
  corrected as decision 6 says (the 2D partition's remesh is what stays serial) and names 3d.

## Implementation notes (increment 3b, 2026-12-20)

Built on branch `feat/031-3b-moving-cell-3d` (from `main` at `7f4291d`). One process, no species on the cell, analytic
geometries; species (3c), several processes (3d) and images (3e) stay refused, each message naming its increment.
Tests: `tests/test_moving_cell_3d.py`, the 3D estimate in `tests/test_step_guard.py`. Deviations and what the ADR did
not settle, only:

- **The order change of decision 5 is made in 3D only.** On the no-species path a 3D stride now prepares `D₂`, has the
  guard judge it, and only then asks `degraded()`; a remesh (or a move undone for one) leaves `motion.pending(...)`,
  the prepared `D₂,Γ`. **2D keeps its order** and its forward-Euler half: there the change would let the guard judge
  (and learn `λ̂` from) strides it skipped before, which changes later steps, so 2D results would move. *The
  conservative option, taken; question 1 below.* The species path is unchanged (3c's).
- **`_half_move` accepts a `PendingMove` in 3D only** (`multi_compartment._half_move(pending, gdim)`), and
  `stride_moving_cell` makes it by `prepare_given` with no solve, unjudged (it was judged when prepared).
- **The moving cell's partition now renews its membrane.** `_move_a_cell_alone` did not set
  `MovingPartition.remesh_membrane`, so a degraded 3D membrane would have stopped (`MembraneDegraded`) rather than
  asked for a renewal. It takes `renew_membrane` (the runner passes it in 3D, as for a prescribed front);
  `integrate_moving_cell` gained the same argument.
- **Decision 3 (b)** is `MovingPartition(node_motion="rigid_plus_normal")`, in 3D only. The rigid fit is decision
  5's (`step_guard.rigid_fit`), so one function serves both. The normal is fitted at every evaluation when (b) is on,
  whether or not the law reads `geom.normal`. `moving_cell.NODE_MOTION_3D` selects it (``"law"`` is (a), kept for the
  measurement).
  - **How it meets the midpoint rule (fixed after review).** As first built, the raw velocities were combined and the
    combination projected, `D₂ = P₂((Δt/2)(2F₂ − F₁))` with `D₁ = P₁((Δt/2)F₁)`. The stride then moved by
    `Δt·P₂F₂ + (Δt/2)(P₁ − P₂)F₁`, and `P₁ − P₂ = O(Δt)` wherever the flow slides along a membrane whose normal turns
    (a review finding, derived): a first-order stride. Measured on a pure strain `v = diag(0.6, 0.1, −0.4)·x` on a
    ball (h = 0.3, t = 0.5, Δt = 0.1 … 0.0125): Richardson order of `∫x²/∫z²` 0.73 and 0.88, of the volume 1.00.
    Now the combination is made in projected displacements, `D₂ = Δt·P₂(F₂) − D₁`: orders 1.97 and 1.99 (volume 2.09,
    2.05). The earlier tests had not seen it: every one applied `P` to a field it leaves unchanged (rigid motions, E3's
    radial laws). `tests/test_moving_cell_3d.py::test_a_sliding_strain_flow_is_second_order_in_dt` is the
    discriminating test; it also asserts the nodes stay within 1e-2 of the exact ellipsoid (7.2e-3 with the fitted
    normal, 1.25e-2 with the unfitted area-weighted one, measured; the projection is even in the normal, so a flipped
    sign cannot show and needs no test).
  - **Which velocity each consumer reads.** `membrane_velocity` holds the law's velocity at the evaluation (`F₁`,
    then `F₂`, raw, uncombined): `_check_held`, `_check_finite` and the next half's `midpoint_source` read it in law
    mode only. `membrane_mesh_velocity` is the projected displacement over the half-move; under (b) the stride's
    second half reads it as `midpoint_source` (`D₁/(Δt/2)`), and the pending move and the guard read the projected
    displacements (`pending`, `prepared_front`). The bulk's mesh velocity `w` is `parent_velocity`, the extension of the
    projected displacement; 3c's species will move by `carrier − w` with the carrier the solved `v` in the bulk, not
    `membrane_velocity` (no membrane species is in scope). In 2D `membrane_velocity` is still the corner-corrected
    combination `2F₂ − F₁`, as before.
  - **The measurement decision 3 asked for, its renewal half** (no species, so the uniform-concentration half waits
    for 3c): a material sphere (radius 0.5, h = 0.15, Δt = 0.05) in the tangential flow `(−xz, −yz, x² + y²)`,
    converging on its north pole. (a) needed a renewal at t = 1.8, which stopped by name (`MembraneRemeshTooCoarse`,
    τ 0.138 > 0.1); (b) ran to t = 2 with no renewal (one volume refill). At 4× the flow: (a) at t = 0.475, (b) at
    t = 0.75, both then too coarse. Volume −6.5 % (a) and −3.2 % (b) by t = 1.8 and 2: the stretched triangles' chords
    at the diverging pole, not a transport error (there is none here).
  - **A finding the ADR did not foresee** (*measured*, then *inferred*): (b) keeps the rigid fit whole, and a purely
    tangential flow with a non-zero mean (here `+z`) has a rigid fit, a translation. The nodes then slide along the
    sphere at that translation's tangential part (node centroid +0.21 in z by t = 2, against +0.28 under (a)). So (b)
    delays crowding by a converging flow but does not remove it. *Question 2 below.*
- **The held check in 3D** (decision 4): `front_law` now classifies in every dimension; in 3D only its held variable is
  used (`_held_trace`, checked by `_check_held`, whose message no longer reads `self.law`); the corner rule and the
  slide stay 2D. **A compressing 3D front** needed no code: its stops are ADR 028's (`FrontCannotAdvance` on a fresh
  mesh's first move, the renewal's stops, contact). No 3D cusp is tested in 3b (E4-ZV-3D needs species, 3c).
- **`Estimate.position` with nothing to estimate** (a zero denominator) is `()`, as on `main`; a first build of 3b
  returned the largest node there (the review's nit, restored).
- **The guard's estimate is written collectively** (decision 6): owned rows only, every sum reduced, `ds_min` a MIN,
  the place a MAXLOC (an allgather), the non-finite check reduced, rank 0's `ẑ` and flag broadcast; the rigid fit is
  reduced and rank 0's broadcast too. It runs on one process here (the MPI refusal stands); tested on two ranks in 3d.
- **Measured** (one process; `test_moving_cell_3d.py`'s docstring has the list):
  - E1-3D's geometry, translating through a refill with a pending move: every membrane node within 1.3e-15 of
    `x₀ + VX·t`, the volume within 4e-16.
  - The turning ball (ADR 028's rotating sphere on this path, h = 0.15, ω = 3, Δt = 0.05, t = 2): 8 refills, 3 with a
    pending move, no renewal; radius drift 2.534e-3, the midpoint rule's own `(1 + θ⁴/4)^{20} − 1` to four digits
    (2.77e-3 with 6 pending before the review's fix). The forward-Euler half
    had added `θ²/4` per pending remesh (A1: 2.5–4.8 %).
  - E3-3D at h = 0.3, over t ≤ 0.05: Richardson orders in `Δt` 2.22 (ZV) and 2.77 (ZS); the volume within 1.6e-3
    (ZV) and 8.6e-4 (ZS) of the exact ODE at the finest `Δt`, 7.5e-4 and 4.1e-4 at h = 0.2 (the fitted normal's and
    the polyhedral area's space error). ZV settles on its root to 3.4e-10 by t = 1.
  - The guard in 3D: ZV at Δt = 0.1 reads `ẑ` = −2.68 on its first stride, is rejected once, learns `λ̂` = 27.3
    (X3: 27.8 at the root) and caps the step at 0.037. The estimate's unit test (X2's sphere): with six modes `ẑ`
    within 1.4 % of −1.65 at ω ≤ 0.3; the translation alone reads −0.82.
  - Cost: about 1 s a stride for E3-3D at h = 0.3 (5,156 tetrahedra: two MUMPS solves, two extensions, two fits);
    the turning ball's 40 strides and 8 refills at h = 0.15 took 76 s in all.
- **Known flat-geometry errors** (Jim's measurement of 2026-12-20, before this increment: the T9 force balance at rest
  under pure tension on a 3D ball, flat P1 geometry), recorded as known, not fixed:
  - **No parasitic volume leak:** the net flux is zero at the discrete Laplace pressure.
  - **The discrete equilibrium pressure is `O(h²)` above `γ(d − 1)/R`**, +1.3 % at h = 0.3. Here the material ball
    (`laplacian`, ζ = 1, γ = 0.5, `P = 2γ + kp(V₀ − V)`, kp = 0.5, h = 0.3) settled 0.23 % below `V₀`, a Laplace
    pressure +0.39 % above `2γ/R` (this mesh's).
  - **A zero-flux shape current** whose maximum (about 0.02) does not fall with h; here the residual `|v|` at rest
    was 2.9e-3, and the node centroid moved by 1.8e-4 over t = 1.5–3 (the nodes' slow slide; the volume settled
    to 1e-7).
  - **With `η_b = 0` and a weak drag** the 3D dilation mode is held only by the drag, so a fixed `P = 2γ/R` makes
    the volume drift (flux −83 at ζ = 0.01).
  - **What the tests do about it:** 3D rest-state tests use a volume-dependent pressure (E3's `kp(V − V₀)` form), never
    a fixed `P`, and assert the discrete equilibrium (the excess's sign and size), not `γ/R`. A curved geometry would
    reduce both errors 30–100×, but needs P2 node motion in `MovingPartition`: out of scope for 3b.
  - **A stiffness trap:** with kp = 3 the same ball's pressure law is about `λ ≈ −70` (*inferred*); unguarded (a direct
    call) at Δt = 0.05 its membrane degraded by t = 0.125. The runner guards every run; the test takes kp = 0.5.
- **Questions for Jim** (3b):
  1. Should 2D take decision 5's order too (judge `D₂` before the degraded check), accepting that 2D moving-cell
     results change where a stride stopped for a remesh?
  2. Decision 3 (b) keeps the rigid fit's translation, which a tangential flow with a mean also has, so its nodes
     still slide (measured above). Keep (b) as accepted, or revisit how its rigid part is chosen (a later note; a fit
     to the normal component alone leaves a sphere's rotation undetermined, *inferred*)?

## References

- **This repository** at `8766b05`: `backend/moving_cell.py`, `backend/step_guard.py`, `backend/moving_partition.py`,
  `backend/multi_compartment.py`, `backend/force_balance.py`, `backend/cell_force_balance.py`,
  `backend/fitted_normal.py`, `backend/discrete.py`, `backend/linear_solvers.py`, `backend/partition_membrane_3d.py`,
  `runner.py`; ADRs 014, 018–030; `docs/overview.md` (the verification matrix).
- **vcell-core** at `9a3285d`: `conformance/math/carried-disk.jsonl`, `moving-resolved-cell.jsonl`,
  `myosin-on-moving-cell.jsonl`; `spec/semantics/moving-resolved-cell.md`, `myosin-on-moving-cell.md`.
- **[Dziuk 1991]** Dziuk G. An algorithm for evolutionary surfaces. *Numer. Math.* 58:603–611 (1991).
  - *Cited second hand,* through ADR 018 decision 5 and `force_balance.py` 12–15.
  - *Use:* that the tension form with the facet normal is the polyhedral area's first variation (decision 2).
- **[Jiao 2007]** Jiao X. Face offsetting: a unified approach for explicit moving interfaces. *J. Comput. Phys.*
  220:612–625 (2007).
  - *Not read here.*
  - *Use:* the 3D counterpart of ADR 026's corner rule (decision 4 (b)), proposed for a later note.
- **[Jiao & Zha 2008]** The quadratic-fit normal, through ADR 029 (`fitted_normal.py`). *Not read here.* *Use:* X1's
  fitted normal.
- **[Hairer–Wanner 1996]** *Solving Ordinary Differential Equations II*, §IV.2, through ADR 030. *Not read here.*
  *Use:* the stiffness estimate that decision 5 extends to 3D.
- **[Nickaeen 2017]** Nickaeen M et al. A free-boundary model of a motile cell explains turning behavior. *PLoS
  Comput. Biol.* 13:e1005862 (2017).
  - *Cited second hand,* through ADRs 019–024 and vcell-core's E3/E4.
  - *Use:* the 2D ZS/ZV laws whose 3D forms decision 7 derives.
