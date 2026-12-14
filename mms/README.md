# Manufactured-solution (MMS) verification suite

A **persistent** suite of Method-of-Manufactured-Solutions cases, each recorded as a **math description**
whose `source` term is the manufactured forcing that makes a chosen exact solution `u*(x, t)` the *true*
solution of the PDE. Each case runs through the solvers and its numerical result is compared to the
**known** `u*` — measuring the true `L2`/`L∞` error and the **convergence order**.

Why MMS (vs the conservation tests): a scheme can conserve every integral exactly while converging at the
wrong rate, or to the wrong answer. MMS checks the *solution itself* against a closed form, so it catches
**correctness** defects — wrong order, stale boundary data, term-consistency bugs — that conservation is
blind to. (The moving-bulk case below was found this way in the first hour of building the suite.)

## Three solvers, one manufactured model

Each case is solver-agnostic — a math description + an exact solution + metadata — so the **same** case is
checked against every applicable solver:

| solver | runner | env | applies to |
|---|---|---|---|
| vcell-fenics (BE + MOL/ALE) | `runner.py` | `.pixi/envs/dev` | static + moving |
| pyvcell **fvsolver** (fixed-grid FV) | `runner_fv.py` | `../pyvcell/.venv` | static (box) |
| pyvcell **mbsolver** (moving front) | `runner_mb.py` | `../pyvcell/.venv` | moving boundary |

```bash
.pixi/envs/dev/bin/python  mms/runner.py    mms/cases/<case>.yaml   # vcell-fenics (BE + MOL)
../pyvcell/.venv/bin/python mms/runner_fv.py mms/cases/<case>.yaml   # fvsolver  (fixed-grid FV)
../pyvcell/.venv/bin/python mms/runner_mb.py mms/cases/<case>.yaml   # mbsolver  (moving front)
```

### Harnesses (`harness:` — vcell-fenics runner dispatch)

Each case names the solver family it exercises; the dev runner dispatches on it:
- **`bulk`** / **`membrane`** — a single field on a volume / surface mesh, through `assemble` (BE) and
  `integrate_discrete_problem[_moving]` (MOL). Geometry: `disk` / `disk_membrane` / `box`.
- **`coupled`** — two bulk compartments meeting at a membrane, single-sided interface fluxes + optional
  outer-wall Dirichlet, through `assemble_interface_coupled` (BE) and `integrate_interface_coupled` (MOL).
  Geometry: `split_box_two_bulk` — a **nested structured** split-box (n = round(1/h)) so the coupled spatial
  order is not swamped by the mesh-topology noise a re-meshed disk-in-annulus injects (~0.65). The combined
  per-compartment error vs `u*` is reported. (`coupled_two_bulk_diffusion` → order ≈ 2, BE *and* MOL — the
  standing guard against the interface-flux over-count that had made BE silently wrong on all coupled work.)
- **`unknown_motion`** — a receptor on a membrane whose velocity is **solved** from a weak-form force
  balance, then moved, then diluted, through `assemble_unknown_motion` (BE). The manufactured force `η v =
  η k x` yields `v = k x`, so the receptor obeys the same closed-form dilution as the prescribed case with
  the velocity now solved (`unknown_motion_receptor_dilution` → order ≈ 2, dt ∝ h²).
- **`member_transport`** — a species on the member of a cell force balance (T9), carried by the velocity in
  the conservative form `−∫ m (v + w)·∇q` (ADR 020 decision 2), with the velocity **prescribed** from the case's
  `velocity` in place of the solve (`velocity_override`), through the multi-compartment solver, which carries a
  cell's species (ADR 021 decision 8), by the method of lines (`mol_rtol: 1e-9`, one stride, the velocity being
  steady). Geometry: `disk_in_box`, the membrane snapped onto the circle on the parent mesh and the cell's submesh
  (issue #249). `member_transport_carried`: a compressible `v = (1 − r²)(x, y)` that vanishes on the held membrane
  → order 1.83 (L∞; 1.8 by the earlier backward-Euler path, before 2026-11-17); with the carrier's sign flipped
  the error stays at 2.0. `member_transport_reading` (ADR 021 decision 7): the same, with a diffusion
  `0.1 + 0.01 m` and E4's drift cut-off `(max(0, 1 − m/15) − 1) v` that read the species → order 1.75 (L∞; L² 2.1).
- **Transport that reads the species on the single mesh** (`bulk` harness, ADR 021 decision 7):
  `bulk_species_reading_transport_disk`, a diffusion `0.1 + 0.01 c` and a drift `[c/10, 0]` on a fixed disk with
  the exact solution held on the boundary, by the method of lines → order 1.7 (L∞; L² 2.06). With either slot
  frozen at a constant the error stays at 1.7e-3 / 4.4e-2 at every h. Both cases' sources were derived with sympy
  (in pyvcell's env, a dev-time tool) and read `sim.t`. `bulk_species_reading_transport_moving_disk`: the same slots
  on a rigidly translating disk → order 1.51 (L∞), with `dt_rule: 2*h**2` over t = 0.2 (strided ALE is first order
  in the stride, even for a translation: a fixed stride floors the error).

`applicable_solvers` in each case declares which apply. The fv/mb runners author the case as VCML — the
manufactured forcing is a **general-kinetics** volume source `∅ → u` with net rate `J = f` (mass-action
*drops* a spatial/signed zeroth-order source; general kinetics sets the rate directly — verified). They run
the native solver and compare to the same recorded `u*`:
- **fvsolver** — fixed-grid, so its natural MMS is a **box** with zero-flux-compatible `u*` (e.g.
  `cos(x)cos(y)` on `[0,π]²`); reads the case's `fv:` block (`ic`, `source_j`, `diffusion`) + `fv_mesh_sizes`,
  and reports the h-order (verified: `box_static_diffusion` → order 1.98).
- **mbsolver** — the front deformation dictates the closed form, so the manufactured solution is the
  **radially dilating disk** (`u = u0·e^{−2k t}`, `R = R0·e^{k t}`); reads the `mb:` block and checks the
  per-frame mean + front radius against those `exact:` forms (verified: `mb_expansion_dilution` →
  0.9 %/1.5 %). A spatially *varying* `u*` under the moving front needs per-node sampling this build does
  not expose — a follow-up.

## Running

```bash
.pixi/envs/dev/bin/python mms/runner.py --all                 # every case, vcell-fenics
.pixi/envs/dev/bin/python mms/runner.py mms/cases/<case>.yaml # one case
```

The command line runs every applicable vcell-fenics solver of a case. `run_case(path, solvers=[...])` runs only
the named ones; the order-regression gate (`tests/test_mms_suite.py`, one test per case and solver) uses it, so
each test sweeps its own solver only. The verdict (`order(L∞) ≥ expected_order_h − 0.5` over `resolutions_h`)
is the same either way.

## Case format (`cases/*.yaml`)

```yaml
name: ...
description: ...            # what it exercises; note if it exposes a defect
harness: bulk              # runner dispatch: bulk | membrane | coupled | unknown_motion | member_transport
dim: 2
geometry: {kind: disk, radius: 1.0, volume_subdomain: cyto, boundary: edge}
exact: {c: "2 + np.sin(x)*np.cos(y)"}   # u*(x,y,z,t) — numpy-evaluable, for the error norm
t_final: 1.0
dt: 0.01
resolutions_h: [0.1, 0.05, 0.025]
expected_order_h: 2.0
applicable_solvers: [fenics-be, fenics-mol, mbsolver]
params: {k: 0.25, D: 0.1}    # for reference / VCML authoring
math: |                      # the vcell-fenics MathDescription: the manufactured source lives in `source`,
  math_description: ...      # the IC is u*(·,0), the BC is u* on the boundary
```

**The load-bearing discipline — every moving case must be validated against its static reduction.** A
manufactured forcing is only trustworthy if the *static* version of the case (motion off) converges at the
theoretical order; if it doesn't, the forcing derivation (or the runner) is wrong, not the solver. Each
moving case therefore has, or is paired with, its static twin (see `static_bulk_diffusion.yaml`). A moving
case that fails while its static twin passes is a genuine solver finding.

## Manufacturing the forcing

For a lab-frame solution `u*` on a mesh moving (Lagrangian) at velocity `v`, the ALE conservation-form
residual is `∂_t u* + ∇·(u* v) − D∇²u* − reaction(u*)`, so the source is

```
f = ∂_t u* + ∇·(u* v) − D∇²u* − reaction(u*)      (= v·∇u* + u*∇·v + ∂_t u* − D∇²u* − reaction  )
```

A *static* case is the `v = 0` reduction, `f = ∂_t u* − D∇²u* − reaction`. On a moving boundary, a
position-dependent Dirichlet `u*` must be re-evaluated at the moved boundary each step (the runner calls
`set_time` to refresh it — see the finding below).

## Findings so far

**The moving-mesh solver is consistent — but first-order in time. Measure spatial order with dt ∝ h².**
An MMS sweep (8 contrived motion × physics cases) first appeared to show a defect: every case with
`∇·v ≠ 0` (expansion, contraction, anisotropic stretch) failed to hold a steady `u*` — `L∞` order ≈ 0 at
the fixed `dt` the runner used. **On independent verification this was a measurement artifact, not a solver
bug.** The backward-Euler + strided-motion moving scheme is **O(dt) in time** (expected), so at fixed `dt`
the temporal floor dominates and the `h`-order collapses. The tell: even a *constant* and a *linear* `u*`
(zero P1 interpolation error) show the same plateau, and the error halves *cleanly with dt* (ratio 2.00) —
a temporal floor, not an `h`-inconsistency. Refining **dt ∝ h²** recovers the true spatial order: the
expansion case then converges at **order 2.01 / 1.99**. The `∇·v = 0` cases (translation, shear) are the
same story. So the runner now refines `dt ∝ h²` on moving/time-dependent cases (`_dt_for`), and the moving
cases pass. *(Lesson baked into the suite: for a time-first-order scheme, an `h`-only MMS sweep measures the
temporal floor; always refine dt with h, or the sweep manufactures phantom defects. The adversarial verify
phase of the authoring workflow shared this blind spot — it is corrected here.)*

**Disk-membrane node floor — pick sub-floor `resolutions_h` for a STATIC membrane sweep.** The gmsh-free
`make_disk_membrane_geometry` builds the circle with `npts = max(128, ceil(2πR/h))`, so every `h ≳ 2πR/128 ≈
0.049` (R=1) yields the *same* 128-node membrane — an h-only static sweep at `[0.2, 0.1, 0.05]` then measures
a single mesh and reports order ≈ 0 (a fixture artifact, not a solver defect; `membrane_static_diffusion` was
tripped by it and now uses `[0.04, 0.02, 0.01]` → 158/315/629 nodes, order 1.99). **Moving membrane cases
are affected too** (corrected 2026-12-14): refining dt ∝ h² on a single 128-node membrane measures only how
large the time error is beside a fixed spatial floor. `membrane_expansion_dilution` at `[0.2, 0.1, 0.05]`
read 1.88 while backward Euler's forward-Euler move made the time error large, and 1.46 once ADR 027's
explicit midpoint move cut it about five-fold, its error lower at every level (L∞ 3.1e-4 / 9.4e-5 / 4.1e-5
against v0.3.0's 2.0e-3 / 5.2e-4 / 1.5e-4; the floor ≈ 2.2e-5 is the same at any `h ≥ 0.05`, measured). It
now uses the sub-floor `[0.04, 0.02, 0.01]`: order 2.00.

**The same trap on a bulk disk** (2026-12-14). `moving_bulk_expansion_diffusion` ran on the re-meshed `disk`
at `[0.1, 0.07, 0.05]`, whose spatial L∞ order is only ≈ 1.3 (at a fixed dt, h 0.1 → 0.05: 1.96e-3 → 8.2e-4
now, 2.04e-3 → 8.1e-4 at v0.3.0, measured). Its method-of-lines order, 1.60 at v0.3.0, was propped up by the
coarse level's time error; ADR 027's midpoint move cut that error (L2 1.58e-3 / 9.3e-4 / 5.4e-4 against
1.93e-3 / 1.09e-3 / 6.1e-4) and the order read 1.39. On a `nested_disk` (`base_h: 0.2`, `[0.2, 0.1, 0.05]`)
it is 1.85 (method of lines) and 1.92 (backward Euler). A moving case's order is the spatial order only when
the spatial sweep is clean: a mesh that does not refine with `h`, or refines unevenly, lets the time error's
size set the measured order.

**Real gotcha that survived: the moving Dirichlet-BC refresh.** `step()` moves the mesh but does **not**
re-evaluate a position-dependent Dirichlet BC `g(x)` at the moved boundary unless `set_time` is called — so
a spatially-varying Dirichlet on a moving boundary silently uses stale (initial) positions (worth ~100× of
the error before the runner started refreshing it). The runner works around it by calling `set_time` each
step; a cleaner fix would refresh position-dependent BCs inside `step()` after the move. Tracked as a
follow-up. (This one is a genuine, if minor, solver gap — independent of the temporal floor above.)

## 3D moving boundaries (planned)

The moving-boundary path now runs on tetrahedra, with 3D remeshing (tracker "3D moving boundaries"). There
is **no mbsolver in 3D**, so here the manufactured solution *is* the reference — MMS is the verification.
The suite's discipline carries over unchanged: **every moving case has a static twin**, and **dt ∝ h²** for
the spatial order (the moving scheme is O(dt)). Costs are 3D: keep `resolutions_h` short, and put the finest
level under `integration`.

**Runner work first.**
- 3D geometries for the dev runner: `ball` (the analytic sphere via `realize`, as the tests do) and `box3d`
  (a structured tetrahedral box, for nested refinement like `split_box_two_bulk`). A `nested_ball` —
  refinements that keep the boundary nodes nested — would remove the re-meshed-boundary noise that
  `nested_disk` removes in 2D.
- The forcing formula is dimension-free (`f = ∂_t u* + ∇·(u* v) − D∇²u* − reaction`); only the case
  derivations change (∇² and ∇·v in three components).

**Cases** (each with its static twin):

| case | motion (∇·v) | exact u* | exercises |
|---|---|---|---|
| `bulk3d_translation_diffusion_ball` | rigid `v = (0.4, −0.2, 0.3)` (0) | `2 + sin x·cos y·cos z` (lab-steady) | moving-mesh advection + source consistency, no dilution |
| `bulk3d_expansion_timedependent_ball` | radial `v = k·x` (3k) | `e^{−3kt}(2 + cos x·cos y·cos z)`-type | the conservative ALE time term (the `u*∇·v` dilution in 3D) |
| `bulk3d_anisotropic_stretch_ball` | `v = (a x, −b y, c z)` (a − b + c) | a time-dependent `u*` | per-axis stretch; tetrahedra flattening toward slivers (the dihedral trigger) |
| `bulk3d_labframe_swept_ball` | a front sweeping lab-frame species (`advection` slot) | lab-frame `u*` with `f = ∂_t u* + ∇·(u* c) − D∇²u*`, c = 0 | VCell's swept semantics in 3D: the mesh velocity w must cancel (the `c − w` transport) |
| `bulk3d_ring_squeeze_remesh_ball` | the furrow ring `−A e^{−y²/σ²}(x, 0, z)` | a lab-steady `u*` held across remeshes | **3D remeshing**: the implicit rebuild + volume restoration + interpolation/rescale transfer; report the error per remesh count, not only per h |

**What to measure.** L2/L∞ vs `u*` and the spatial order (≈ 2 for P1 with dt ∝ h²); for the remesh case also
the error jump at each remesh (the interpolation transfer is O(h²) per remesh and only globally
conservative, so the order must survive a fixed number of remeshes), and the volume history against the
exact motion's.

**Later:** 3D membrane species on a moving surface (a surface PDE with the `ρ ∇_Γ·v_Γ` dilution on an
expanding sphere, `ρ* = e^{−2kt}(2 + cos 2θ)` — the 2D membrane case's analogue) once the codim-1 3D path
exists; an exact 3D supermesh remap would let the remesh case assert local conservation too.

## Roadmap

- Fill the matrix (solver × motion × physics) — **bulk**, **membrane**, **coupled**, and **unknown-motion**
  are done (membrane: static surface diffusion `ρ*=cos2θ` → order 2, moving surface dilution
  `ρ*=e^{−kt}(2+cos2θ)` on an expanding circle → order 2; coupled two-bulk diffusion → order 2 BE *and* MOL;
  unknown-motion solved-velocity receptor dilution → order 2); extend to more physics (reaction, binding).
- Box geometry now runs through the dev runner too (`box_static_diffusion` is checked by vcell-fenics *and*
  fvsolver against the same `u*`); add a **spatially-varying** mbsolver case once per-node sampling is
  available, to close the loop on all three sharing one case.
- Promote the passing cases into the `pixi run check` gate (order-regression guard).
