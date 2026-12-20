# vcell-fenics — overview

> **Documentation review (2026-10-08):** See the [documentation map](README.md) and
> [discrepancy register](reviews/2026-10-08-documentation-discrepancies.md) for distinctions
> between historical plans and current implementation. New modeling discussion lives in the
> [cell-mechanics workspace](modeling/cell-mechanics/README.md).

A short tour for someone new to the codebase. For the deep design, read
[`docs/modeling/declarative-formalism.md`](modeling/declarative-formalism.md);
for the code structure, [`docs/architecture.md`](architecture.md); to see it run,
the notebooks in [`docs/notebooks/`](notebooks/). The routing list below names each capability's entry point;
the [verification matrix](#verification-matrix-2026-12-09) after it says, per problem class, how far each is
tested (2D, 3D, MPI, conservation, manufactured solutions, VCell oracles). Both are dated; the earlier v1 summary
is in this file's history.

## What this is

`vcell-fenics` explores **FEniCSx (DOLFINx) as a backend for cell-mechanics and
cell-migration modelling**, in the context of Virtual Cell, and runs as a **VCell solver**: a
VCell SimulationTask in, a VTU + zarr results bundle out ([ADR 011](decisions/011-vcell-solver-contract.md),
[ADR 010](decisions/010-results-bundle-vtu-zarr.md)). Rather than writing a finite-element program per
model, you write a **declarative description of the math** and a backend turns it into a solve. The
aim is "one math description, many solvers" — the same model runs on the DOLFINx backend here and on
VCell's finite-volume and moving-boundary solvers, which is how it is cross-validated
([`cross_validation/`](../cross_validation/README.md)).

## The three-artifact model

A run is a triple, each referenced by *name* (not file path):

| Artifact | What it is | Where |
|---|---|---|
| **MathDescription** | *What* is solved: subdomains, variables, equations, parameters, BCs, motion. | `vcell_fenics.formalism` (doc §2) |
| **GeometryDescription** | *Where*: VCell-style subvolumes (analytic / CSG / image / compartmental), surface classes, named faces — the source of truth for the domain ([ADR 007](decisions/007-geometry-source-of-truth.md)). Realized into a body-fitted Netgen mesh by `backend/realize.py`. | `vcell_fenics.formalism.geometry_schema`, [geometric formalism](modeling/geometric-formalism.md) |
| **SolverConfiguration** | *How approximately*: time step, final time, FE degree, time integration (backward Euler or method of lines). | `vcell_fenics.backend.solver` |

The split means the same MathDescription runs on a test disk or a real cell mesh
unchanged, and a parameter sweep varies only the SolverConfiguration.

## Running a model

The one-shot runner is the CLI (`vcell_fenics.cli`; the solve lives in `vcell_fenics.runner`): a VCell
SimulationTask, a `.vcml`, a VCell math + geometry YAML pair, or a native formalism pair in — a results
bundle out. The commands are in [`CLAUDE.md`](../CLAUDE.md); the container is
[`docker/README.md`](../docker/README.md).

In Python, the single-mesh path is three calls:

```python
from vcell_fenics.formalism import load_yaml
from vcell_fenics.backend import run, SolverConfiguration, make_disk_membrane_geometry

md = load_yaml(MODEL_YAML)                       # parse + validate
geometry = make_disk_membrane_geometry("disk_membrane", surface_subdomain="membrane")
problem = run(md, geometry, SolverConfiguration(dt=0.01, t_final=1.0))
problem.unknown                                  # the final field(s)
```

A MathDescription is plain YAML (or JSON, or in-memory dataclasses). The reserved names are
namespaced ([ADR 006](decisions/006-namespaced-builtins.md)): `geom.x`, `geom.radius`, `geom.azimuth`,
`sim.t`.

```yaml
math_description:
  geometry: disk_membrane
  subdomains:
    - { name: membrane, kind: surface, motion: { kind: prescribed, velocity: "r_dot * geom.x / geom.radius" } }
  variables:
    - { name: rho, subdomain: membrane }
  equations:
    - template: surface_pde_with_dilution
      variable: rho
      subdomain: membrane
      temporality: time_dependent
      terms: { diffusion: "0.05" }
      initial_condition: "1.0 + 0.3 * cos(2 * geom.azimuth)"
  parameters:
    - { name: r_dot, value: 1.0 }
```

## What runs today (2026-12-09)

Three milestones are distinct for every feature: the **formalism** can express it, a **backend
driver** solves it, and the **CLI** routes to that driver. The matrix names the entry point for each.

**Through the CLI / runner** (`src/vcell_fenics/runner.py` picks the path from the model, not a flag):

| Model shape | Path | Notes |
|---|---|---|
| Equations on **one** subdomain, fixed geometry | `realize` → `assemble` → backward Euler (`solver.run`) or method of lines (`reaction_diffusion.integrate_discrete_problem`, PETSc `TS` BDF, GMRES + ILU) | T1 bulk reaction-advection-diffusion, T2 surface PDE with dilution, spatial T4 (a field without transport), coupled multi-species, Dirichlet / Neumann / Robin BCs on labelled faces, time-dependent data through `sim.t`. A model nonlinear in its species runs by the method of lines whatever was asked: backward Euler cannot assemble it, so the runner switches and logs a note (`runner._scheme_for_nonlinear`, ADR 021 decision 2; `test_cli.py`, `test_moving_boundary_run.py::test_nonlinear_kinetics_on_a_moving_mesh_switch_to_the_method_of_lines`). A SimulationTask defaults to the method of lines. |
| Equations on **two or more** subdomains, fixed geometry | `realize_multi_compartment` → `multi_compartment.integrate_multi_compartment` (method of lines, exact or matrix-free Newton) | Any number of compartments and membranes; species on each, **membrane species** (receptor–ligand binding), **region variables** (T5 `region_ode`: a well-mixed species, a membrane potential), box-face values per compartment, analytic and **image** geometries ([ADR 012](decisions/012-image-geometry-realization.md)), 2D and 3D, MPI (tested in 2D and 3D). |
| A **moving** subdomain (a VCell moving-boundary front) | `realize` → `assemble` → backward Euler through the ALE driver (`ale.run_moving_with_remeshing`) | One prescribed-velocity front, stated as the membrane's motion (ADR 013): the volume it encloses keeps its material at rest and its mesh follows the membrane; species are transported in the lab frame relative to that mesh. Species on the moving membrane (with VCell's `Dilution` flag) and outside it run on the multi-compartment solver, which moves the whole partition (ADR 014), carrying every species' nodal moments through each move so every total is kept exactly (ADR 015); it is remeshed from its own skeleton with every total kept: in 2D on one process (ADR 016), in 3D on rank 0, under MPI too (ADR 028; `runner.py` `can_remesh`); a 2D partition under MPI stops at its first tangle. The velocity may read the membrane's normal (`geom.normal`, VCell's `normalX()`) and depend on the species (one-step lag on the single mesh; a midpoint predictor on the partition). Every route moves the front by the explicit midpoint rule, second order in Δt, with the species' mesh velocity the stride's whole move and backward Euler's forms at the step's midpoint (ADR 027). 2D and 3D, remeshing when the mesh degrades (2D: Netgen on the deformed polygon with a conservative remap; 3D: `remesh_region_3d` and libsupermesh's projection with the slivers' mass put back where it was lost, ADR 025 decision 3.2), P1 only, a new bundle segment per remesh. A lone moving membrane in 3D (a surface mesh with no volume beside it) cannot remesh (`backend/ale.py`) and stops at its first remesh. Backward Euler by default; a source nonlinear in the species (e.g. RacRho's `a²/(1+a²)`) switches the run to the method of lines, with a note in the log. In 2D a membrane-driven volume's boundary nodes slide along the membrane to keep their spacing. |
| A **cell force balance** (T9: the cytoplasm's velocity from its stresses) | `multi_compartment.integrate_multi_compartment`, its strides through `backend/moving_cell.py` when the cell moves | On a fixed skeleton with species on the member (ADRs 020–021, stage 5a); one cell moving in 2D on one process, its membrane material or a growing front, with no species (ADR 023, stage 4a). With species on the member too (ADR 024, stage 5b: a midpoint predictor-corrector). Other T9 models are refused by name. |

Refused with a message, never mis-solved: FastSystem, field data, steady tasks, `StartTime ≠ 0`
(`pyvcell_bridge/simtask.py`); non-diffusing species on a moving membrane or in a compartment where a front moves, membrane species without VCell's `Dilution` flag, more than one front, a moving membrane that is not one closed curve or surface (ADR 025 decision 2, by name, for every loader), a normal-law velocity on a lone moving membrane (`runner.py`), a cell force balance's moving cell on an image geometry (`runner.py`), a 3D moving region thinner than its remesh can carry (at `t = 0`, `runner._check_thick_enough_to_remesh`); region variables outside the
multi-compartment solver; boundary conditions across a remesh; `region_size` on ADR 013's single moving mesh (a moving partition
re-measures it after every move).

**Backend drivers with their own Python entry points, not routed by the CLI** (each verified by its
tests; the status of each is in the note it implements):

| Driver | What it solves | Where |
|---|---|---|
| `backend/coupled.py` | one bulk + one surface on its boundary, coupled by `trace(·)` (§1.6.6) through `assemble()` | formalism §3.6 |
| `backend/interface_coupled.py` | the older two-compartment and two-compartment-plus-membrane integrators, kept for their tests and cross-validation | formalism §3.6 |
| `backend/weakform.py`, `backend/unknown_motion.py` | the weak-form escape hatch (§1.5) and mechanics-driven membrane motion with curvature forces (§1.10.8) | formalism §3.6 |
| `backend/stokes.py`, `stokes_hdiv.py`, `slip.py`, `multiphase.py`, `fsi.py` | incompressible Stokes (Taylor–Hood and H(div)), Nitsche slip, the two-phase overdamped mixture with drag, and the dynamic FSI loops (prescribed, surface-tension force balance, two-phase) with co-moving species | [multiphase note](modeling/multiphase-cytoplasm-ale.md) §9–10 |
| `backend/cahn_hilliard.py` (`run_cahn_hilliard`, the `cahn_hilliard` template) | resolved diffuse-interface phase separation (condensates), convex-splitting, energy-stable | [approaches](modeling/approaches.md) §C |
| `core/` remaps and `bgn_curve*` | conservative surface and 2D bulk remaps across a remesh, the Approach-A trace correction, BGN tangential redistribution | [surface remap](modeling/conservative-surface-remap.md), [ALE driver](modeling/ale-remesh-driver.md) |

**Verification is standing infrastructure.** [`mms/`](../mms/README.md) is the manufactured-solution
suite with an order-regression gate, run against this backend and VCell's fvsolver / mbsolver;
[`cross_validation/`](../cross_validation/README.md) compares whole models against both VCell solvers.
`tests/` holds the per-driver conformance, conservation, eigenmode and convergence tests.

## Verification matrix (2026-12-09)

The goal is a symmetric, modular system: the same model solved in 2D and 3D, with local mass conservation,
the expected convergence, a manufactured solution where one can be built, and a comparison with the VCell
oracle that fits. This matrix records how far each problem class is from that, **from the tests, not the
design notes**: a mark means a test, the `mms/` gate or a `cross_validation/` script shows it. It was built on
2026-12-09 at `22321a0` and updated 2026-12-10 for ADR 025 (accepted, then part 1 built) and 2026-12-12 for ADR 028
increment 1 (rows 8 and 9), then 2026-12-13 for increment 1 as merged (#293) and the solver checks (#291), 2026-12-14 for ADR 029 (rows 7 and 8), and 2026-12-15 for ADR 028 increment 2b (rows 8, 9 and 16). On 2026-12-17 it was audited cell by cell against the tests at `1dff36d` (0.4.1) and VCell's `master` (`530b564f21`), and corrected where a cell credited a design note, an older integrator or a superseded vcell-core vector. On 2026-12-18 the Tier A tests (branch `test/matrix-tier-a`) moved rows 2, 3, 4, 5 and 6, and the 3D fixed-domain MMS cases (branch `mms/3d-fixed`) moved the MMS cells of rows 3 and 4 to S and, by Jim's decision, the 3D cells of rows 1 and 4 to ✓. On 2026-12-19 ADR 031 increment 3a (branch `feat/031-3a-force-balance-3d`) moved row 10's 3D and MPI cells to ✓, and ADR 032 M2 moved row 14's 3D and MPI cells to ~ (fixed domains). On 2026-12-20 ADR 031 increment 3b (branch `feat/031-3b-moving-cell-3d`) moved row 11's 3D cell to ✓ (one process; MPI stays R). Update it
when a PR changes a cell; the table [after it](#where-the-matrix-is-heading) says which planned work will change which cells.

Codes: ✓ tested · ~ partial · ✗ none found · R refused by name. Conservation: **L** local (nodal moments or
per-cell volume, kept through moves), **G** only the total is tested. MMS: **S** in the `mms/` suite and gate,
**E** a manufactured or exact solution in `tests/` only. Oracles: **fv** fvsolver and **mb** mbsolver through
`cross_validation/` (hand-run, point-in-time numbers), **E1…E5** vcell-core's conformance cases, **exact** an
analytic solution.

| # | Problem class | 2D | 3D | MPI | From VCell | Conservation | MMS | Oracle |
|---|---|---|---|---|---|---|---|---|
| 1 | Bulk reaction–advection–diffusion, fixed | ✓ | ✓ | ✓ | ✓ | G | S | fv 2D/3D, E5, exact |
| 2 | Surface PDE on a fixed membrane | ✓ | ✓ | ~ | ~ | G | S | exact |
| 3 | Multi-compartment, fixed | ✓ | ✓ | ✓ | ✓ | G | S | fv 2D/3D |
| 4 | Membrane species coupled to both sides | ✓ | ✓ | ✓ | ✓ | G | S | fv 2D/3D |
| 5 | Region variables (T5) | ✓ | ✓ | ✓ | ~ | G | ✗ | exact |
| 6 | Image geometry, fixed | ✓ | ✓ | ~ | ✓ | G | ✗ | fv 3D, rasterized twin 2D |
| 7 | Prescribed front, species in its volume (one domain) | ✓ | ✓ | ✓ | ✓ | G (BE 1e-12; MOL 1e-4) | S | mb 2D, exact |
| 8 | Moving partition, membrane species with dilution | ✓ | ✓ | ✓ | ✓ | L | E | none (mb has no membrane state) |
| 9 | Remeshing and transfer | ✓ | ✓ | ~ | ✓ | L | E | mb 2D (weak), exact waist 3D |
| 10 | T9 on a fixed skeleton, with species | ✓ | ✓ | ✓ | ~ | G | S | E2, E4a |
| 11 | T9 moving, no species | ✓ | ✓ | R | ~ | n/a | ✗ | E3, exact (E3-3D, rigid motions) |
| 12 | T9 moving, with species | ✓ | R | R | ~ | L | ✗ | E4-ZV (speed), E4-ZS0 |
| 13 | Unknown motion, curvature forces | ✓ | R | ✗ | driver only | G | S | exact |
| 14 | Stokes / FSI / multiphase | ✓ | ~ | ~ | driver only | G | E | exact |
| 15 | Cahn–Hilliard | ✓ | ✗ | ✗ | driver only | G | ✗ | exact |
| 16 | Moving boundary on an image geometry | ✓ | ✓ | ✓ | ~ | L | E | rasterized twins (mb refuses images) |

Of 16 rows: 2D ✓ 16, 3D ✓ 12, MPI ✓ 8 (three of them moving: rows 7, 8 and 16; in 3D the single-domain path and the
partition, both remeshed on rank 0; in 2D the partition without its remesh; rows 3–5 in 2D and 3D; row 10 in 3D), local conservation 4 (all moving), the MMS
gate 7 (rows 1, 3, 4 and 10 also in 3D, on fixed domains), a VCell solver (fv or mb) 6, row 9's weakly.

The evidence below quotes numbers as measured when each test was written. The tests assert looser bounds: for
example two ranks against one to < 1e-9 where 3.3e-12 was measured, totals at rtol 1e-12 where 1e-14 was measured,
and orders > 1.8 where 2.0–2.1 were measured (`test_moving_partition_3d.py`, `test_fitted_normal_3d.py`).

**Evidence, by row** (test file::test, unless named otherwise):

1. MMS: 34 bulk cases, all 2D (box at order 2.0, disk at 1.5); about 13 of them move their mesh (row 7), and only
   the static ones run in the default gate (`test_mms_suite.py`), the rest under `integration`. `test_backend_convergence.py` (space 1.7–2.3,
   backward Euler in time 0.8–1.3). MPI: `test_mpi_solve.py::test_method_of_lines_solves_agree_under_mpi` (one 2D
   method-of-lines solve, integration) and the container's MPI smoke run; no backward-Euler or 3D solve under MPI. 3D: `cross_validation/compare_3d.py` (L∞ orders 1.87, 1.99) and
   `compare_3d_advection.py`, whose advective form loses 0.1–0.3% at outflow. E5a–c run in vcell-core. MMS in 3D
   (2026-12-18, integration): `bulk3d_reaction_diffusion_box` (structured box, L∞ order 2.00 BE, 1.98 MOL) and
   `bulk3d_reaction_diffusion_ball` (nested ball, 1.83 BE, 1.62 MOL; L2 1.97, 1.87), a time-dependent u* with a decay
   that reads the species ([`mms/README.md`](../mms/README.md), "3D fixed domains").
2. MMS `membrane_static_diffusion` (1.99); `test_backend_surface_diffusion.py` (exact eigenmode decay). MPI (~): only
   coupled to the bulk, as row 4's receptor in `test_mpi_solve.py` probe (d) and `test_multi_compartment_mpi_3d.py`; no
   standalone surface PDE under MPI. **3D (2026-12-18)**, on the runner's multi-compartment path:
   `test_multi_compartment_3d.py`, surface diffusion on a fixed sphere (R = 1) from Y_1 (z/r) and Y_2 (xy/r²), against
   the exact decay e^{−D l(l+1) t/R²}; h 0.4, 0.2, 0.1: the decay rate's error 5.0e-2, 1.2e-2, 3.0e-3 (l = 1) and
   9.9e-2, 2.4e-2, 6.1e-3 (l = 2), the L2 error 1.0e-2, 2.5e-3, 6.2e-4 and 6.0e-2, 1.5e-2, 3.7e-3: orders 1.98–2.05
   (integration; asserted > 1.8); a constant + Y_1 keeps its total to 5e-15 (asserted 1e-12).
3. MMS on the runner's `multi_compartment` path (2026-12-18, integration): `coupled_two_bulk_diffusion_multi_compartment`
   (2D nested split box, L∞ order 1.78, L2 2.00, the older integrators' errors to three digits) and
   `coupled3d_exchange_ball_in_box` (3D nested ball in a box, a manufactured pair meeting the permeability flux at
   every point of the sphere: L∞ 1.70, L2 1.83). `coupled_two_bulk_diffusion` stays on the older
   `integrate_interface_coupled` and `assemble_interface_coupled`, the guard of the latter's over-count fix. `test_multi_compartment.py` (exchange conserved to 1e-12; since #304 a tight integration keeps
   the total to 1e-13 relative, `test_a_tight_integration_keeps_the_total_to_round_off`);
   3D through the CLI in `test_image_run.py`. fv: `coupled_perm_convergence.py`, `nucleus_compare.py`,
   `compare_coupled_3d.py` (the last on the older integrator). MPI in 3D (2026-12-18):
   `test_multi_compartment_mpi_3d.py` runs VCell's lowered `coupled_3d` through the CLI on two ranks (both holding
   cells) against one: every field node by node to ≤ 1.6e-14 of its maximum (asserted 1e-10), every total as on one
   rank and the exchange kept (rtol 1e-10). The 2D probe (d) in `test_mpi_solve.py` is the older bound, rel 1e-5.
4. `test_backend_membrane_coupled.py` (second order in space, first in time against the exact binding ODE);
   `test_multi_compartment.py::test_the_receptor_model_matches_the_membrane_coupled_solver`. 3D on the older
   integrator (`test_backend_coupled_3d.py`, `compare_membrane_3d.py`). MMS on the runner's path, in 3D only
   (2026-12-18, integration): `membrane3d_receptor_binding_ball_in_box`, a receptor on the sphere binding from both
   sides with manufactured c, e and R (the exact surface Laplacian of R* checked numerically): L∞ order 1.66, L2
   1.90 over the three fields. No 2D MMS case on this path; the 2D order tests run the older integrator. MPI in 3D (2026-12-18): VCell's lowered `receptor_3d` (receptors binding ligand from both sides) through the CLI, two ranks against one node by node to ≤ 1.5e-14, ∫s_cyto + ∫s_ext + KMOLE ∫R kept (rtol 1e-10). 3D ✓ (Jim, 2026-12-18): the MMS case and the MPI run together.
5. `test_backend_region_variables.py` (exact relaxation; the fast-diffusion limit) and the MPI probe (c) both run the
   older coupled integrators, which the runner refuses region variables on. On the runner's path: a region variable
   conserved to 1e-10 (`test_multi_compartment.py`). **3D on the runner's path (2026-12-18)**,
   `test_multi_compartment_3d.py` on a ball (r = 0.5) in a box: a membrane potential's exact relaxation, error 9.0e-4
   at rtol 1e-6 and 9.1e-6 at 1e-9 (the integrator's alone); a well-mixed cytosol against the two-pool exchange ODE
   from the realized sizes, gap 3.1e-3 of N₀ at D = 10 and 3.1e-4 at D = 100 (the fast-diffusion limit, integration),
   |cyt| N + ∫e kept to 1.3e-14. MPI in 3D: the same model through the CLI on two ranks, node by node to ≤ 2.2e-14
   (`test_multi_compartment_mpi_3d.py`), each region variable a Real owned by one rank.
6. 3D through the CLI in `test_image_run.py`. **2D (2026-12-18):** `test_image_run_2d.py` solves the three-pool exchange
   on an 81 × 81 image of nested disks through the CLI (multi-compartment path): totals kept to 1.9e-15 (asserted
   1e-12), the realized areas within 3.7 % (nucleus) and 0.15 % (cytosol). Its rasterized twin (integration) against
   the analytic disks at h = 0.04: the largest per-species total's gap at t = 1 is 7.9 %, 5.2 %, 1.4 % at voxels
   0.05, 0.025, 0.0125 (the nucleus each time, its realized area 5.6 %, 3.7 %, 0.8 % short).
   `cross_validation/image_nuclear.py` against fv (0.79%).
7. The MMS moving cases are carried volumes, not ADR 013's swept front. Conservation is G: the tests assert totals
   (rtol 1e-12 under backward Euler), not nodal moments. E1 (vcell-core's carried disk) runs in vcell-core's
   `tools/oracle/motility_solve.py` only; no test here reads its vector. `test_backend_ale_3d.py`,
   `test_moving_boundary_run.py` (the 3D furrow; the translation's exact displacement). MOL keeps the mass to
   1e-4 only (`test_backend_mol_moving.py`). mb: `mb_translation`, `mb_expansion`, `mb_swept`. MPI:
   `test_moving_mpi.py` (two ranks against one, analytic and image; it stopped at the first move before the ghost
   cell volumes were sent forward, 2026-12-10); in 3D `test_image_moving_3d.py` (the furrow on two ranks through
   its rank-0 remesh, fields as on one rank to ≈ 2e-15, ADR 025 decision 3.1 (b)).
8. `test_moving_partition_exact.py` (convergence to an exact solution; the membrane species second order in the
   stride); `test_moving_partition.py` (ligand kept to 1e-12). The CLI-level test asserts conservation to only
   1e-4. MPI: `test_moving_mpi.py` (two ranks, every total to 1e-12, the area as on one rank; it hung before the
   ghost front nodes were filled from their owners, 2026-12-10); since ADR 026 the slide and the contact check run in
   parallel on rank 0 (fields node by node as on one rank to ≤ 6.1e-12, asserted below 1e-10), the 2D remesh does
   not. **3D (ADR 028 increments 1 and 2b, analytic and image geometries):** `test_moving_partition_3d.py`: the rotating sphere to
   t = 2 through 8–9 remeshes, its radius at the midpoint rule's own 2.5e-3, totals to 1e-12; a manufactured
   solution on both sides of a sphere expanding non-uniformly, `a(1 + ½ z/|x|) x/|x|`, through a forced remesh
   (h 0.2 → 0.1: u 2.08, ρ 2.02 max and 2.00 L2, the outside's 1.27, which the graded analytic meshes limit: its own
   P1 interpolant reaches only 1.39 and 1.56 on them); two ranks against one node by node to ≤ 3.3e-12 through two
   remeshes; a static nucleus kept bit for bit (its tetrahedra, nodes and species) across every move and remesh.
   **A 3D normal-law front** (`s · geom.normal`, VCell's `normalX/Y/Z()` included) with membrane species
   (ADR 029): the nodes and the species move by a 1-ring quadratic-fit normal, second order at any valence, where
   the area-weighted normal was O(h) wrong at valence-5/7 nodes. `test_fitted_normal_3d.py`: a rigidly translating
   ellipsoid with a manufactured species, through a remesh, h 0.2 → 0.1 → 0.05: ρ max 4.2e-2, 1.2e-2, 2.6e-3
   (order 2.18 last) and L2 order 2.03; the expanding sphere's ρ max order 2.11 (it had stalled near 5e-3); the
   per-node dilution rate on realized spheres 1.1e-2, 1.2e-3, 5.4e-4 (was 0.09–0.34); totals to 1e-15; two ranks
   as one to 6.4e-13; a VCell `normalX()` SimulationTask runs. **The moving membrane renewed** (increment 2b) when
   its triangles degrade: an expanding sphere runs past twice its radius (R/R₀ = 2.67), ρ's error 4.5e-3, 2.4e-3 at
   h = 0.1, 0.07 (order 1.8), totals to 1e-14; the 3D furrow at h = 1 renews its membrane where increment 1 stopped
   (t = 3.45) and stops by name (`MembraneRemeshTooCoarse`: its 0.5-wide groove is under h, the renewal would change
   the area by −2.6 %), or with that stop lifted runs on to contact at t = 4.6, totals to 1e-14; two ranks against
   one through a renewal; a 3D image partition runs through the CLI, its SurfaceNets membrane renewed before the
   run.
9. 2D: Netgen + a supermesh projection (single domain); the partition's projection or lumped transfer
   (`test_moving_partition_remesh.py`, totals to 1e-12). 3D (ADR 025 decision 3.2): libsupermesh's projection
   over the old and new regions' overlap, the slivers' mass restored on the boundary layer only
   (`core/supermesh_transfer_3d.py`, consistent per field unless it would go negative, as ADR 016;
   `test_backend_ale_3d.py`: a linear field exact on coinciding meshes, the interior untouched, non-negative; the 3D
   furrow's slivers hold 5e-4 – 2.3e-3 of the total per remesh, put back at the nearest boundary nodes where they
   were lost, Jim 2026-12-10: no node away from a sliver changes, the largest node change 3–7 % of the field's
   maximum). The 3D remesh multiplies the node count 6.7–8.7×. Under MPI the 3D
   single-domain remesh is gathered to rank 0 (decision 3.1 (b)). The 3D partition (ADR 028 increment 1) is refilled
   from its own skeleton on rank 0, under MPI too, with the node count as realized (1.00–1.01×), the compartments'
   projection and the membranes' identity exact (`test_partition_remesh_3d.py`: an unmoved remesh reproduces a linear
   field, totals to 1e-12); the 2D partition remeshes on one process only (`runner.py` `can_remesh`). Increment 2b
   renews the moving membrane (local edge operations, the enclosed volume restored) with the planar surface
   supermesh transfer for its species (conservative to round-off) and the sliver-corrected transfer for the two
   compartments beside it (`test_partition_membrane_3d.py`: totals to 1e-12, an affine pending move exact at the new
   vertices' provenance; the renewal's stops by name: the 1 % area bound and τ = 0.1 on a uniform species' change).
10. E2's record has no criteria, so E2 is a runs-and-conserves check. MMS `member_transport_carried` (1.83),
    `member_transport_reading` (1.75) cover transport under a prescribed velocity; the Bessel relaxation (> 1.8);
    myosin conserved to 1e-11. vcell-core E2 through the CLI, E4a (`test_e4a.py`), contract C's vectors. **The force
    balance itself (ADR 031 increment 3a, 2026-12-19):** MMS `force_balance3d_symmetric_ball` (a gradient velocity on
    a nested 3D ball, the `symmetric` operator with bulk viscosity, drag, active stress and a facet-normal traction;
    L∞ 1.68, L² 1.93) and its 2D twin `force_balance_laplacian_disk` (L∞ 1.61, L² 1.95), both in the default gate.
    3D with species (`test_cell_force_balance_3d.py`): a myosin-like `m` riding `v` on a held ball through the CLI,
    `v_x`, `v_y`, `v_z` written, ∫m kept to 1.6e-15. MPI: the same run on two ranks against one, node by node,
    ≤ 2.6e-14 of each field's (the velocity's) maximum (asserted 1e-12), totals to rtol 1e-12; MUMPS at both rank
    counts. Not yet tested: the tension, a `dirichlet` wall and the species coupling against a reference value in
    3D (ADR 031 decision 2 (ii), "What it does not exercise").
11. `test_moving_cell.py` (E3 second order in Δt; E3's exact area). **3D, one process (ADR 031 increment 3b,
    2026-12-20)**, `test_moving_cell_3d.py`: E3-3D (ZV, ZS on a ball) against its exact volume ODEs, Richardson orders
    in Δt 2.22 and 2.77 at h = 0.3, the volume within 1.6e-3 and 8.6e-4 of the ODE (7.5e-4, 4.1e-4 at h = 0.2), ZV on
    its root to 3.4e-10; the step guard in 3D (six rigid modes; ZV at Δt = 0.1 rejected once, `λ̂` 27.3 against 27.8);
    rigid motions through `velocity_override` and refills with the prepared move pending (ADR 028 A1 (a′)): a
    translating ball exact to 1.3e-15, a turning ball's radius drift 2.534e-3, the midpoint rule's own to four digits; a
    material ball with a tension at its discrete equilibrium (the flat geometry's Laplace pressure +0.39 % at h = 0.3,
    a known error); the CLI route. MPI refused by name (`moving_cell_scope`, increment 3d; tested under
    `mpiexec -n 2`).
12. `test_moving_cell_species.py` (PR #276): totals kept to < 1e-11 over moves and across a remesh.
    - **E4-ZV meets vcell-core's speed criterion** (D131: 0.9 ± 25 % over t ∈ [4, 6]) through the CLI at its default
      Δt = 0.25: `test_step_guard.py::test_e4_zv_at_its_default_step_completes_and_meets_d131s_speed` (integration;
      measured 0.9406, varying 0.45 %, myosin to 7e-14, ADR 030). Its rear has no odd–even mode
      (`test_front_update_runs.py`, ADR 026). The speed is asserted from hard-coded values, not read from the
      vector's criteria; the rear peak and the "all" criteria are not asserted.
    - **E4-ZS0 meets vcell-core's criteria** (D132): `test_vcell_cores_e4_zs0_meets_its_criteria` (integration, #309)
      reads them live and asserts the total travel (≤ 0.4), the rest over t ∈ [4, 6] (mean speed < 0.01) and the
      roundness. Measured against vcell-core `ab080b2`: travel 0.1926, rest speed 9e-5, roundness 0.34 %, peak `m`
      0.25. D132 replaced the bound of 0.05, set at g = 0.1, after D130's g = 1, at which the paper's own
      stationary cell travels about 0.2 (Fig 1a).
    - E4-ZV's area at Δt orders 3.15, 2.19 were measured 2026-12-09, before D130. ZS still notches at its rear (ADR
      024, Not decided here; vcell-core #197). 3D and MPI refused in code (`backend/moving_cell.py`
      `moving_cell_scope`), with no test asserting the refusals.
13. MMS `unknown_motion_receptor_dilution` (2, backward Euler); curvature flow first order against the exact
    radius. 3D refused.
14. `test_fsi_stokes_mms.py`, `test_fsi_species_mms.py` (with a dilution negative control), Stokes and multiphase
    manufactured solutions in 2D.
    - **3D and MPI on fixed domains** (ADR 032 M2, `test_stokes_3d.py`): free-slip and Dirichlet manufactured flows
      on the unit cube. Orders (velocity, pressure): Taylor–Hood Dirichlet 3.01, 3.31; Nitsche slip 3.00, 2.14; the
      two-phase mixture 2.99, 2.07; H(div) BDM2/DG1 3.25, 1.81 with `∇·u` and `v·n` at ≤ 8e-12. Two ranks against
      one, node by node, ≤ 1e-11 of each field's max (the H(div) pressure, pinned at one DG dof, ≤ 4.7e-10).
    - **Partial:** moving FSI (`fsi.py`) is still 2D only (ADR 032 M3), so 3D and MPI are ~.
15. `test_backend_cahn_hilliard.py` (∫φ conserved, the tanh interface, the dispersion relation, Gibbs–Thomson);
    2D.
16. ADR 025 part 1 (2D): `test_image_moving_boundary.py`.
    - **Rasterized twins against the analytic runs.** Off-lattice disks at voxel sizes 2h, h and h/2, with a
      half-voxel-shift control. At h/2 the area is within 0.42 % (furrow) and 1.4 % (partition), the centroid
      within 0.06 voxel, and the fields' L2 within 1.5 % and 0.8 %. That is above the analytic runs' own h → h/2
      change of 0.10 % and 0.02 %: the realization's smoothing biases the shape, which the test records, not asserts.
    - **Totals** are kept to 1e-12 through moves and remeshes, a static nucleus included.
    - **Shapes no path carries** are refused by name through all three loaders.
    - **MPI:** `test_moving_mpi.py`, and the shape check on two ranks.
    - **"From VCell" (~):** VCell no longer refuses them. It routes 2D image moving boundaries to FEniCSx since its
      PR #2578, and 3D image moving partitions since #2602 (`threeDImageRefusal` lifted outright, `cb00cb7b37`). It
      still refuses a lone moving membrane on a 3D image and a lone normal-law membrane (`FenicsSolver.java`
      `loneMembraneOnA3DImageRefusal`, `loneNormalLawRefusal`). No test here runs a VCell image moving-boundary
      document end to end, and tracker I9 is still open.
    - **MMS (E):** an expanding sphere on a segmented-image skeleton against the exact density, through renewals
      (`test_moving_partition_3d.py::test_an_expanding_sphere_on_an_image_skeleton_runs_through_a_renewal_and_converges`).
    - **3D (✓):** the single-domain path (species inside the front; ADR 025 part 2,
      `test_image_moving_3d.py`); a 3D image on the moving partition runs since ADR 028 increment 2b, its
      SurfaceNets membrane renewed before the run. The 3D twin (the furrow's ball,
      voxels 2h, h, h/2 at h = 1): volume within 47 %, 10 %, 3.9 % against the analytic run's own 1.3 % from
      h to h/2, the centroid within 0.07, 0.03, 0.008 voxel (a half-voxel shift: 0.52); recorded, not asserted,
      as in 2D. Under MPI it remeshes on rank 0 and matches one rank to ≈ 2e-15. A region thinner than the 3D
      remesh can carry is refused at `t = 0`.

**The largest gaps against the goal:**

- **No 3D manufactured solution for anything that moves.** Since 2026-12-18 the `mms/` gate has 3D fixed-domain cases
  (rows 1, 3 and 4); the moving `bulk3d_*` cases planned in [`mms/README.md`](../mms/README.md) are unbuilt. On the
  curved 3D cases the L∞ order is 1.62–1.83 (L2 1.83–1.97), the curved-boundary shortfall the 2D disk shows too.
- **The runner's own fixed-domain path has manufactured solutions only for rows 3 and 4.** Row 5's exact relaxation and fast-diffusion limit run on it in 3D only
  (2026-12-18), in 2D still on the older integrators; row 4 has no 2D case on it; most 3D fv comparisons still use the older
  two-compartment integrators, which the runner no longer routes to.
- **Two oracle cases are written but unpushed:** the FRAP mbsolver comparison (row 7, `xval/frap-moving`) and
  E4-ZV/ZS against vcell-core's full criteria (row 12, `test/e4-zv-zs-criteria`). Neither is on `origin`.
- **Local conservation is shown only where things move.** Fixed domains are continuous P1, tested on totals.
  The 3D remesh is locally conservative away from its boundary layer (ADR 025 decision 3.2).
- **A 2D moving partition in parallel** slides and checks contact on rank 0 (ADR 026) but does not remesh (ADR 016
  decision 8), so a parallel 2D run stops at its first tangle; the 3D partition remeshes on rank 0 (ADR 028).
- **The moving cell, rows 11 and 12, is 2D-only** (refused in 3D by name until ADR 031 increment 3b; row 10's fixed
  skeleton runs in 3D and on several ranks since increment 3a). Row 8 in 3D renews its moving membrane (ADR 028 increment
  2b), but a front that creases it more sharply than h resolves (the 3D furrow's groove at h ≥ 0.5) stops by name at
  its first renewal, and the finer h it names is past what rank 0 refills on one machine.
- **No VCell oracle** for membrane species on a moving front, a moving cell with species, image moving
  boundaries, or any 3D moving case: mbsolver has no membrane state, no 3D and no images. Exact solutions and
  rasterized twins stand in.
- The `mms/` gate passes a case at its expected order minus 0.5 (`mms/runner.py:701`).

## Where the matrix is heading

The matrix above is what the tests show. This table is **plans, not tests**. It lists, per row, the work that is
accepted or written and which cells it will change; a row with no planned work says so. Statuses as of 2026-12-18.
When the work lands, the cell moves into the matrix with its test.

| # | Gap today | Planned work | Status | Cells it changes |
|---|---|---|---|---|
| 7 | 3D has no manufactured solution in the `mms/` gate | Five 3D moving cases: translation, expansion, anisotropic stretch, the swept front, the furrow through remeshes ([`mms/README.md`](../mms/README.md), "3D moving boundaries (planned)") | Designed; not scheduled | MMS → S in 3D |
| 7 | — | The FRAP moving-boundary comparison, mbsolver against vcell-fenics (`cross_validation/frap_moving_mb.py`) | Written; on local branch `xval/frap-moving` (`d96b352`, unpushed, 128 commits behind main; it predates ADR 027's change to the mb scripts) | Oracle: one more mb case |
| 8 | A 3D front that creases its membrane under h (the furrow's groove) stops at its first renewal; the h it names is too fine for rank 0 | A parallel remesh and transfer (ADR 028, Not decided here), or a faster refill | No design note | 3D: the furrow to t = 12 |
| 8, 16 | VCell refused a 3D image moving partition (`FenicsSolver.threeDImageRefusal`) | ADR 028 decision 7 | **Done** in VCell #2602 (2026-12-16): lifted outright, not gated on the solver version (`cb00cb7b37`). VCell still refuses a lone moving membrane on a 3D image | VCell-side 3D image partitions (row 16's evidence) |
| 8 | No oracle for membrane species on a moving front | None: mbsolver has no membrane state | No plan | — |
| 9 | The 2D partition remeshes on one process only | Gathering its skeleton and both transfers to rank 0, as 3D does (ADR 028 implementation notes) | A recorded follow-up; no design note | MPI ~ → ✓ |
| 12 | E4-ZV's criteria beyond its speed, and E4-ZS | `test_vcell_cores_e4_zv_meets_its_criteria`, `…_e4_zs_…` (ZS as a strict xfail) | Partly on main: E4-ZV's speed (`test_step_guard.py`, hard-coded); E4-ZS0 done (#309). The rest on local branch `test/e4-zv-zs-criteria` (`de6962a`, unpushed, no PR) | Oracle: E4-ZV's full criteria |
| 1, 3, 4 | No 3D manufactured solution for fixed domains; the coupled MMS case ran the older integrator | 3D box and ball, a 3D ball-in-box exchange and receptor binding, and the 2D coupled case on the multi-compartment path (`mms/README.md`, "3D fixed domains") | **Done** 2026-12-18 on branch `mms/3d-fixed` (unpushed): MMS → S for rows 3 and 4, row 1 now also in 3D | — |
| 4, 5 | No 2D manufactured solution for row 4 on the runner's path; none for row 5 | None | No plan | — |
| 10–12 | 3D and MPI refused for the moving cell | [ADR 031](decisions/031-the-moving-cell-in-3d-and-under-mpi.md): row 10 in 3D (3a), rows 11 and 12 in 3D serial (3b, 3c), then MPI in 3D (3d), images after (3e) | Accepted 2026-12-19. **3a done** (branch `feat/031-3a-force-balance-3d`): row 10 3D and MPI ~ → ✓, the force balance's MMS. **3b done** (branch `feat/031-3b-moving-cell-3d`, unpushed): row 11 3D R → ✓, serial. 3c–3e not started | 3D and MPI R → ✓ for rows 11, 12 (3D) |
| 13–15 | 2D only; "driver only" | [ADR 032](decisions/032-the-mechanics-drivers-in-3d.md): Stokes/multiphase on fixed 3D domains (M2), FSI moving in 3D on a curved (P2) boundary (M3), unknown motion with BGN surfaces (M4), Cahn–Hilliard in 3D, MPI and through the runner from native YAML (M1, any time); the T6 and curvature-motion templates in later formalism notes | Accepted 2026-12-19. M2 built (branch `feat/032-m2-stokes-3d`): row 14 3D and MPI ✗ → ~ | 3D and MPI → ✓ for rows 13–15 |

**Read together:** the planned work deepens the moving partition in 3D (rows 8, 9 and 16; its VCell side has landed)
and adds one oracle case each to rows 7 (mbsolver) and 12 (vcell-core's E4). Both of those are written but sit on
unpushed local branches. When it all lands, 3D ✓ stays at 8 of 16 rows (rows 2 and 5 gained theirs on 2026-12-18, Tier A): rows 8 and 16
lose their 3D caveats, but no row gains a 3D mark. The sparse places, with no plan at all, are anything 3D or parallel for a moving cell (rows 11 and 12, until ADR 031's increments 3b–3d), the mechanics drivers (13–15), and a 3D
manufactured solution anywhere outside the moving partition.


## Repo layout

```
src/vcell_fenics/
  formalism/        pure Python, no FEniCSx: math schema, loader/dumper, expression parser, validator,
                    templates (T1–T5, cahn_hilliard, weak_form), vocabulary; the geometry formalism
                    (geometry_schema / _io / _validator) and the Rvachev implicit-field lowering
  backend/          DOLFINx: compiler (AST → UFL), DiscreteProblem IR, assemble, realize (Netgen),
                    solver (BE), reaction_diffusion (MOL), multi_compartment, ale + remesh_3d,
                    labels + label_surfaces (image geometries), diagnostics, and the dedicated drivers
                    (coupled, interface_coupled, weakform, unknown_motion, stokes*, slip, multiphase,
                    fsi, cahn_hilliard)
  core/             approach-agnostic NumPy kernels + DOLFINx bridges: surface / bulk remaps, the
                    Netgen region remesher, BGN redistribution
  pyvcell_bridge/   VCell in: SimulationTask XML, VCML/pyvcell math + geometry, expressions, overrides
  results/          the results bundle (ADR 010): writer, reader, recorder, VTU, ParaView export
  runner.py, cli.py, status.py   the one-shot runner, its argv, the VCell status protocol
  viz.py            PyVista / XDMF helpers
tests/              pytest (82 files); test_backend_* drive the conformance models through the formalism
mms/                manufactured-solution suite (README is the source of truth)
cross_validation/   comparisons against VCell's fvsolver / mbsolver (README is the source of truth)
docker/             the container image and its reference
docs/               see README.md (the documentation map)
```

A key property: **`formalism/` has no FEniCSx dependency** (it's pure parsing and
validation); DOLFINx enters only in `backend/`. `src/` is gmsh-free: the mesher is LGPL Netgen
([ADR 008](decisions/008-gmsh-license-isolation.md)); gmsh is a dev/test-only dependency.

## Working in the repo

```bash
pixi install                 # resolve + install (after editing deps)
pixi run -e dev check        # the gate: ruff lint + format-check + mypy --strict + pytest
pixi run -e dev test         # just the tests
pixi run -e dev test tests/test_backend_dilution.py
pixi run -e dev notebooks     # launch JupyterLab on docs/notebooks/
```

`pixi run -e dev check` must stay green. See [`CLAUDE.md`](../CLAUDE.md) for the
quality conventions (e.g. how FEniCSx's partial type stubs are handled — ADR 005).

The notebooks are committed **pre-executed** (plots and outputs render without
running). To run them interactively, `pixi run -e dev notebooks` opens JupyterLab
rooted at `docs/notebooks/`; the dev env's Python is the kernel.

## Where to go next

- **The map**: [`docs/README.md`](README.md) — which document owns what.
- **Design rationale**: `docs/modeling/declarative-formalism.md` (the spec) and
  `docs/decisions/` (ADRs 001–012; ADR 004 = the DiscreteProblem IR; ADR 005 = the typing
  posture; ADR 011 = the VCell solver contract).
- **Code structure**: `docs/architecture.md`.
- **Progress and what's next**: the [integration tracker](integration/vcell-solver-integration.md).
- **See it run**: `docs/notebooks/` (01 surface diffusion, 02 the two-species
  moving membrane, 03 validation + the IR).
- **Still outside the backend** (demand-driven): the mechanics templates T6–T8 (Stokes, elasticity,
  hyperelasticity — the drivers above are not templates), T3 and point-subdomain T4 in the backend,
  the value-equality interface BC, remeshing a lone moving 3D
  *surface* (the partition's membrane is renewed, ADR 028), BCs across a remesh, the full §3.4
  SolverConfiguration. The formalism's Appendix B is the consolidated list.
