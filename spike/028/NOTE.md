# ADR 028 spikes S1–S5 (2026-12-11) — spike branch `spike/028-3d-partition`, not for merge

Everything here was run on macOS arm64 (this Mac), serial unless stated, from `origin/main` at `bb220f0`. Numbers are
*measured* unless marked *inferred*. Logs are in `spike/028/out/`.

## What the spike code is

- `src/vcell_fenics/backend/partition_remesh_3d.py` (spike): `skeleton_3d` (every parent face between two regions and
  every box face, from the parent's own vertex array, oriented by the apex test, the region volumes checked by the
  divergence theorem), `precheck_3d` (collapsed triangles, then folds per surface with **one orientation per
  surface**), `refill_in_child` (decision 1.1 (b): `sys.executable netgen_child.py in.npz out.npz`, PMI/MPI variables
  removed, a `tempfile` directory under `$TMPDIR`), `remesh_partition_3d` (the refill through `_mesh_on_rank0`, then
  `_tag_facets` and `partition_geometry`, the fresh mesh's smallest dihedral, added surface points counted),
  `transfer_membrane_3d` (decision 3 (a): identity by coordinate, a named stop on any unmatched node, the total checked).
- `src/vcell_fenics/backend/netgen_child.py`: the child; imports only numpy and `netgen.meshing`.
- `runner._run_moving_partition`: `can_remesh = comm.size == 1` (3D too), the 3D route, timings logged.
- `moving_partition.degraded`: decision 5's volume trigger plus the **relative dihedral trigger** (smallest dihedral
  below 0.25 × the fresh mesh's, no absolute floor); `multi_compartment`: the solver build's time.
- Spike scripts in `spike/028/`: `s2_criteria.py`, `s3_child.py`, `s4_scale.py`, `s5_sphere.py`, `s5_furrow.py`,
  `s5_bulk.py`, `surface_transfer.py`, `isoremesh.py`, `s1_radius.py`; models `math3d.yaml`/`geom3d.yaml` (the
  rotating sphere), `furrow_math.yaml`/`furrow_geom.yaml` (the 3D furrow, a species outside and one on the membrane).

## S1 — the rotating sphere through increment 1

`python -m vcell_fenics.cli --math spike/028/math3d.yaml --geometry spike/028/geom3d.yaml --h H --dt 0.05 --t-final 2`
(a ball r = 0.5 in [-1, 1]³ rotating about z at ω = 3; a species inside, outside and on the membrane).

| | h = 0.15 | h = 0.1 |
|---|---|---|
| Reached t = 2 | yes (was: tangled at t = 0.3) | yes |
| Remeshes | 9 (6 by the dihedral trigger, 3 by the volume ratio, 0 by a tangle) | 8 (7 dihedral, 1 volume, 0 tangle) |
| Interval | 0.20–0.25 every time (no remesh loop) | 0.20–0.25 |
| Fresh mesh's smallest dihedral, series | 14.5 (realized), 17.7, 16.8, 18.0, 19.6, 14.9, 15.2, 14.6, 17.1, 18.9° | 23.2, 23.8, 21.9, 20.4, 20.4, 22.6, 22.3, 21.6° |
| Tetrahedra per refill | 8.3k–8.6k | 43.6k–48.0k |
| Totals at each remesh (relative) | compartments ≤ 4.1e-15, membrane ≤ 1.4e-16 | compartments ≤ 1.1e-14, membrane ≤ 4.3e-16 |
| Added surface points | 0 at every remesh (skeleton 2,698 → 2,698 triangles) | 0 (6,166 → 6,166) |
| Membrane triangle quality min | 0.899–0.905 (as built 0.90) | 0.920 → 0.913 |
| Wall / peak RSS | 245 s / — | 480 s / 1.67 GB |

**Per-remesh cost at h = 0.1 (about 45k tetrahedra), seconds:** skeleton extraction 0.011; pre-checks 0.005; child total
1.7–2.5 (its `netgen.meshing` import 0.065, interpreter + numpy + file I/O 0.10–0.12, Netgen's fill 1.6–2.3); array
I/O 0.002; mesh distribution (`create_mesh`) 0.09; tagging and submeshes 0.37–0.48; transfer of the three species
1.8–2.4; **solver rebuild 2.9–3.5 (the largest single item)**. At h = 0.15 (8.4k): child 0.36–0.48 (Netgen 0.2–0.3),
tagging 0.26–0.48, transfer 0.8–1.1, solver rebuild 2.1–3.4.

**Finding (not foreseen in the ADR): the radius drifts by θ²/4 at every remesh that leaves a pending half-move.** The
membrane's x–y radius (`s1_radius.py`, each segment's mesh): 0.5 → 0.5225 by t = 2 at h = 0.15 (+4.5 % max, +3.1 %
mean), 0.5125 at h = 0.1 (+2.5 %). Without a remesh the midpoint rule gives +1.3e-4 over four strides (Δt = 0.05) and
+1.5e-5 at Δt = 0.025, matching the ADR's `√(1 + θ⁴/4)` per stride. The jumps come in steps of 0.0014–0.0030 exactly at
the remeshes with a pending second half: ADR 027 decision 6 makes that half by forward Euler on the new mesh "`F₁` not
being available there", whose amplification for a rotation is `1 + θ²/8` per half, so the stride grows `r` by `θ²/4`
= 0.0056 relative (θ = 0.15), measured 0.0030 / 0.5 = 0.006 per pending remesh (*inferred* from the match; not
confirmed by a fixed run). ADR 027 calls the mismatch `O(Δt²)`, "once"; with a remesh every 4–5 strides it is a
first-order error that accumulates. **Decision 8's assertion (radius within 1e-2) fails at h = 0.15 and passes at
h = 0.1 only by luck of the trigger.** In increment 1 the membrane's nodes are kept exactly (0 added points, matched
to 1.6e-16), so `F₁` *is* available on the new mesh: carry `midpoint_of` across the remesh by node identity (the
membrane identity map) and complete the stride by the midpoint rule. Recommended as an amendment to decision 5
("the pending half-move … unchanged") for 3D increment 1.

**Conclusion for the ADR.** Decision 1 (a) with 1.1 (b), 2 (a), 3 (a) and 5's relative dihedral trigger work as
written on the rigid case: totals to round-off, the skeleton kept exactly, no remesh loop, the fresh dihedral does not
drift down across refills on a rigid motion (it does on a degrading front: S2's furrow, 20.7 → 12.2 → 3.6°). The
solver rebuild, not Netgen, dominates the cost at this size.

## S2 — the membrane criteria on real skeletons

`s2_criteria.py KIND h [voxel]`: the realized partition's membrane (CSG route, forced label route, a rasterized
image through the 3D image realization: SurfaceNets + Taubin), its vertices moved by the furrow's ring velocity by
the explicit midpoint rule, Δt = 0.05, no slide, no bulk.

| Membrane | as-built quality min | longest / shortest edge (× h) | edge ratio | sharpest fold (cos) |
|---|---|---|---|---|
| CSG h = 1 / 0.5 | 0.900 / 0.909 | 1.52 / 0.68; 1.47 / 0.56 | 2.2 / 2.6 | 0.984 / 0.996 |
| label route (analytic), h = 1 | 0.265 | 1.59 / 0.27 | 6.0 | — |
| image h = 1, voxel 2 / 1 / 0.5 | 0.246 / 0.308 / 0.271 | 1.50–1.56 / 0.21–0.23 | 6.9–7.3 | 0.800 (voxel 1) |
| image h = 0.5, voxel 0.5 | 0.228 | 1.57 / 0.24 | 6.5 | 0.868 |

**Every image membrane has edges under h/4 as built (0.21–0.24 h), so the absolute `h/4` test fires at t = 0 on all of
them** (measured; the second review's finding, until now inferred). No relative test fires at t = 0.

Time each criterion fires (t of 12):

| criterion | CSG h=1 | CSG h=0.5 | label h=1 | image h=1 (vox 1) | image h=1 (vox 0.5) | image h=1 (vox 2) | image h=0.5 |
|---|---|---|---|---|---|---|---|
| longest > 2h (absolute, first draft) | 2.4 | 1.25 | 2.5 | 2.75 | 2.55 | 4.45 | 1.3 |
| longest > 1.46 × as-built | 2.85 | 1.4 | 3.25 | 3.4 | 3.15 | 5.1 | 1.6 |
| **longest > 2 × as-built** | **4.55** | **2.25** | 5.4 | 5.5 | 5.25 | 9.1 | **2.5** |
| shortest < 0.5 × as-built | 11.3 | 7.75 | never | never | never | never | 11.5 |
| edge ratio > 2 × / 4 × as-built | 4.05 / 7.25 | 2.25 / 4.55 | 5.4 / never | 6.7 / never | 5.25 / never | 9.1 / never | 2.5 / 7.05 |
| **quality < 0.5 × as-built min** | 3.45 | 2.2 | 11.8 | 5.7 | 10.9 | never | 5.65 |
| quality < 0.1 (absolute) | never | 7.1 | never | never | never | never | 6.2 |
| a fold sharper than 60° (cos < 0.5) | 0.9 | 0.65 | — | 0.45 | — | — | 0.8 |

Against the volume mesh (the CLI on `furrow_math.yaml`, h = 1, increment 1 with no membrane stop): volume-ratio
remeshes at t = 0.85, 2.15, 4.0, then at t = 6.65 **the fold pre-check refused the skeleton by name** (cos −0.948);
no tangle, no Netgen abort. The fresh mesh's smallest dihedral fell 20.7 → 12.2 → 3.6° as the kept membrane degraded.

**Recommended factors (decision 5):** longest edge > **2 ×** its as-built longest; shortest < **0.5 ×** its as-built
shortest; smallest quality < **0.5 ×** its as-built smallest, with **0.1** as an absolute floor below which no fill is
attempted; **drop the edge-ratio test** (in all seven runs it fired with or after the longest-edge test: ratio 2× is
the same event, 4× later). With these, increment 1 stops the furrow at t = 4.55 (h = 1) and 2.25 (h = 0.5) — later than
the first draft's 2.4 and 1.25 — and an image membrane does **not** stop at t = 0. The fold test is not a usable
trigger: the furrow's groove (0.5 wide in y) creases the membrane at t = 0.45–0.9 at h ≥ 0.5, long before anything else;
it stays a pre-check only.

## S3 — Netgen on degraded skeletons, out of process

`s3_child.py CASE [h]`, h = 0.1: each case's pre-checks, then the child forced past them.

| case | inverted old tets | orientation (divergence) | collapsed | fold (cos) | the child, forced |
|---|---|---|---|---|---|
| unmoved | 0 | pass | pass | pass (0.0, box edges) | filled 43.5k tets, 1.9 s |
| kink (`0.1 1.0 0 1.6`) | 114 | **fires** | pass | **fires (−1.000)** | **signal 6 or 11** ("SYSTEM ERROR: more elements on face"); named stop, parent alive |
| twist 3.0 | 873 | **fires** | pass | pass (−0.258) | filled (42.5k): Netgen meshed an inconsistent skeleton |
| one membrane triangle collapsed | 2 | pass | **fires** | — | exit 2, "boundary mesh is overlapping"; named stop |
| a needle triangle (area 5e-9, above the 1e-8 h² test) | 0 | pass | pass | pass | filled |
| membrane cap pushed to within 0.01 of the box | 104 | **fires** | pass | **fires (−0.994)** | signal 10; named stop |

- **The orientation check (region volumes by the divergence theorem) fires first and on every case with inverted
  cells**, including twist 3.0, which the fold test misses and Netgen fills anyway (a mesh of an inconsistent
  partition). The fold test, *with one orientation per surface* (a surface's (a, b) and (b, a) triangles are the
  same surface; checking them as two groups, as a first version did, reported −0.25 for the kink), catches the kink
  and the touch. Order: orientation, collapsed, fold.
- **The child turns every abort into a named stop with Netgen's last lines;** the signal varies between runs (6, 10,
  11). Under `mpiexec -n 2` (rank 0 spawns, rank 1 waits on the broadcast): both ranks alive, the outcome on both,
  exit 0. With `TMPDIR` a fresh directory: works, the temporary directory removed.
- **Child startup on this Mac:** `netgen.meshing` import 0.062–0.067 s; interpreter + numpy + the rest 0.09–0.15 s;
  about 0.16–0.21 s a remesh; array I/O 2 ms (45k tets) to 7 ms (457k).

**Conclusion:** decision 1.1 (b) works as designed. Add the divergence-theorem orientation check to the pre-checks
(1.1 (a) lists it; it is the one that fires first) and specify the fold check per surface with one orientation.

## S4 — scale

`s4_scale.py 0.45`: the furrow partition (CSG) realized, a stride, one remesh end to end, the transfer, the rebuild.

| step | value |
|---|---|
| realized | 188k tets in 21.9 s |
| refill | **457k tets** (Netgen 20.1 s, 44 µs/tet; child overhead 0.21 s; I/O 7 ms) |
| skeleton + pre-checks | 0.05 + 0.03 s (30.6k skeleton triangles) |
| tagging + submeshes | 1.3 s |
| transfer (both species) | 10.9 s |
| solver rebuild | 4.7 s |
| one stride, before / after | 22.4 s / 57.7 s |
| **peak RSS, rank 0** | 1.31 GB before the transfer, **4.29 GB after it**, 4.48 GB at the end; the child 0.75 GB |

- **Per remesh at ~460k: about 39 s** (refill 23 + transfer 11 + rebuild 5); 8 remeshes about 5 minutes
  (*extrapolated*). The transfer's libsupermesh build is the memory peak (+3 GB at 188k → 457k).
- **Finding: the refill multiplies the tetrahedra 2.4× at h = 0.45 (1.8× at h = 1)** against the CSG realization at the
  same h, and a stride costs 2.6× more after it: `_netgen_from_surfaces` fills at a uniform `maxh`, while the CSG
  realization is graded. Increment 1 should pass Netgen the realization's grading (or record the cost); the ADR's
  "Nodes: as realized" (decision 1's table) is not what happens on the CSG route.

## S5 — the moving membrane's remesh and its surface transfer (decides increment 2)

**MMG is not on conda-forge** (`pixi search '*mmg*'`: only unrelated `mmg_toolbox`, `mmgp`), so (c2) is new code; the
spike's is `isoremesh.py` (split > 4/3 L, collapse < 4/5 L with a link condition, valence flips, tangential smoothing,
vertices back onto the old triangles; optional curvature-adapted size `L(p) = clip(√(8 ε / κ), L/4, L)`).

**The surface transfer** (`surface_transfer.py`): for each old triangle, the new triangles near it (normals agreeing,
within a gap of h of its plane) projected orthogonally into its plane; all these blocks laid side by side in one plane
and intersected by **one call of libsupermesh's planar kernel** (`core.supermesh.mixed_mass_matrix`, d = 2); rows and
columns summed back. **Measure: the old triangle's own plane.** Then each block's column is scaled so that old node
`i`'s share of each old triangle, `area / 3`, is distributed whole (exactly 1 where the projected candidates tile the
triangle; an old triangle that nothing covers sends its mass to the nearest new node). So `Σ_j B_ji = ∫ φ_i dA_old`
exactly and the total is kept with no other correction. Projection `M_new c = B c_old`; the lumped variant
`c_j = (B c_old)_j / m_j` for positivity.

**On smooth surfaces** (`s5_sphere.py`: unit sphere and ellipsoid (1, 0.7, 0.5); old and new two unrelated
inscribed triangulations, the new one rotated with 13 % more points):

| h | A_new/A_old − 1 | old coverage | constant 1 → | conservative total | L2 error: conservative / lumped / interpolant (sphere) |
|---|---|---|---|---|---|
| 0.2 | +9.9e-4 | 1 ± 1e-12 | [0.9946, 1.0020] | 4e-16 | 2.50e-2 / 6.14e-2 / 2.12e-2 |
| 0.1 | +2.5e-4 | 1 ± 1e-12 | [0.9983, 1.0006] | 1e-16 | 6.83e-3 / 1.90e-2 / 5.65e-3 |
| 0.05 | +6.2e-5 | 1 ± 1e-12 | [0.9994, 1.0002] | 3e-16 | 1.58e-3 / 5.10e-3 / 1.33e-3 |
| 0.025 | +1.5e-5 | 1 ± 4e-12 | [0.9999, 1.0000] | 3e-16 | 4.13e-4 / 1.89e-3 / 3.60e-4 |

Second order (ratios 3.6–4.3 per halving), 1.18–1.21× the interpolant's error on the sphere and 1.6–1.7× on the
ellipsoid (1.41e-4 against 8.2e-5 at 0.025; the consistent variant 1.2×); the area change and the constant's spread
are `O(h²)` (decision 3 (b)'s measure effect). Totals ≤ 5.4e-16 on both.

**On the furrow's degraded membrane** (`s5_furrow.py`; the membrane moved as in S2; field `2 + 0.2x + sin(y/2)cos(0.4z)`;
relative L2):

| case | remesher | vertices old → new | quality min | old→new distance | A_new/A_old − 1 | V_new/V_old − 1 | total (cons.) | L2: cons. / consistent / interpolant | constant 1 → |
|---|---|---|---|---|---|---|---|---|---|
| CSG h=1, t=3 | c2 | 355 → 416 | 0.72 | 0.77 h | −4.6e-2 | −2.1e-3 | 1e-16 | 1.2e-1 / 1.2e-2 / 6.4e-3 | [0.77, 2.03] |
| | c1 | → 2,404 | 0.26 | 0.57 h | −2.9e-2 | 1e-14 | 3e-16 | 1.6e-1 / 1.4e-2 / 1.4e-3 | [−0.32, 3.12] |
| CSG h=0.5, t=1.4 | c2 | 1,431 → 1,624 | 0.70 | 0.45 h | −1.1e-2 | −6.1e-4 | 4e-16 | 3.5e-2 / 2.6e-3 / 1.7e-3 | [0.82, 1.54] |
| | c2 adapted (ε = 0.025h / 0.01h / 0.003h) | → 3,217 / 6,701 / 14,364 | 0.42 / 0.38 / 0.42 | 0.18 / 0.15 / 0.12 h | −5.9e-3 / −5.2e-3 / −3.5e-3 | ≈ −1e-3 | ≤ 3e-16 | 2.2e-2 / 2.2e-2 / 1.8e-2 (cons.) | [0.92, 1.38] … [0.90, 1.36] |
| CSG h=0.5, t=2.25 | c2 | → 1,705 | 0.64 | 0.57 h | −1.8e-2 | −8.5e-4 | 1e-16 | 6.3e-2 / 3.4e-3 / 1.6e-3 | [0.90, 1.84] |
| | c1 | → 9,894 | 0.22 | 0.55 h | +1.5e-3 | 6e-15 | 4e-16 | 8.0e-2 / 5.0e-3 / 3.5e-4 | [−0.57, 2.17] |
| CSG h=0.5, t=4 | c2 | → 1,881 | 0.58 | 0.80 h | −2.6e-2 | −1.7e-3 | 0 | 8.2e-2 / 5.0e-3 / 1.6e-3 | [0.90, 1.97] |
| | c1 | → 10,424 | 0.23 | 0.59 h | −6.7e-3 | 2e-14 | 0 | 1.0e-1 / 6.4e-3 / 3.3e-4 | [−0.47, 2.70] |
| image h=1, t=3.4 | c2 / c1 | 562 → 431 / 2,214 | 0.55 / 0.23 | 0.75 / 0.69 h | −6.5e-2 / −3.4e-2 | −1.4e-2 / 5e-15 | ≤ 4e-16 | 1.5e-1 / 1.7e-1 (cons.) | |
| image h=0.5, t=1.6 | c2 / adapted | 2,238 → 1,821 / 4,003 | 0.64 / 0.33 | 0.40 / 0.20 h | −1.3e-2 / −7.8e-3 | −3.2e-3 / −2.4e-3 | ≤ 4e-16 | 4.3e-2 / 2.3e-2 (cons.), 2.5e-3 / 2.2e-3 (consistent) | |
| image h=0.5, t=2.5 | c1 | → 9,690 | **0.033** | 0.38 h | −1.2e-2 | −3e-14 | 1e-16 | 5.5e-2 (cons.), min −0.78 | |

Other measurements:
- **Phong lift** (vertices on the old triangles' Phong surface): area loss 4.5–8× smaller at h = 0.5 without adaptation
  (−0.2 to −0.4 %; 1.5× at h = 1), but with adaptation it folded (cos −1.000, quality 0.016, 111 nodes uncovered). Not robust.
- **Restoring the area by a uniform normal offset changes the volume by +0.8 % to +10 %** (offsets 0.03–0.18 h):
  rejected. **Restoring the volume moves the area by 0.05–0.8 %** (offsets 0.002–0.023 h), shrinking the area loss.
- **c1** multiplies the surface's vertices 5–6× against unadapted c2 (2.4× against adapted), its region's tetrahedra 2.4–8×, makes edges down to 0.01–0.11 h,
  leaves new nodes nearly uncovered (`w/m` down to 0.003), and its conservative transfer goes negative (min −1.26).
- **Per-compartment sliver transfer** (`s5_bulk.py`, CSG h = 1, the membrane moved to t = 2, refilled (the old
  partition), then remeshed by c2-adapted and refilled (the new): `Transfer3D` per compartment): totals 0 to 7e-16
  relative (uncorrected changes −6.9e-3 inside, −2.3e-4 to −5.6e-3 outside); the local correction taken in 5 of 6
  fields, the layer factor once (outside, Gaussian); volumes −0.42 % inside, +0.036 % outside; old-only mass 0.68 % of
  the inside's; no uncovered new node. No mass crosses the membrane (each compartment alone). Accuracy at this
  coarse h is poor (linear field 3.3e-2 inside, the lumped variant 0.18–0.27): not a verdict, h = 1 has a few
  thousand inside tetrahedra.
- Costs: B for 13k–52k triangles 0.2–1.1 s (one libsupermesh call); c2 in pure Python 0.1–24 s.

**What S5 decides.**
1. **Conservation is solved:** the per-old-node normalized surface supermesh keeps every total to ≤ 6e-16 in every
   transfer measured (sphere, ellipsoid, furrow CSG and image, folded necks included), with no global factor and no correction step.
2. **Accuracy is limited by the area the remesh changes locally, not by the transfer.** Where the old surface is
   smooth, the transfer is second order at the interpolant's accuracy. Where the old membrane is creased (the furrow's
   groove, normals > 60° apart from t ≈ 0.5), any new triangulation removes or adds area locally (c2 −0.35 % to −6.5 %
   globally even refined 10×; c1 −3.4 % to +0.15 %); keeping `∫ρ dA` then raises the density there by the local area
   ratio (the constant → up to 1.4–2.0, a **remesh-induced concentration**), while the consistent variant keeps the
   density (L2 2e-3) and changes the total by the area change (0.35–6.3 %). Neither is free: the choice is which error to
   make, and it must be bounded and logged.
3. **(c2) over (c1):** adapted c2 is closer to the old surface (old→new 0.12–0.20 h against c1's 0.38–0.59 h at
   h = 0.5; unadapted c2 is not: 0.45–0.80 h), 2.4–6× fewer vertices, better triangles (0.33–0.72 against 0.03–0.26),
   no uncovered new nodes, a transfer that stays non-negative. Only c1 keeps the volume to round-off.

### Draft amendment to ADR 028 (decision 3 (b), increment 2) — for Jim's review, not applied

> **Amended (S5, 2026-12-11), proposed.** The moving membrane is remeshed by **(c2), local operations**: split, collapse
> (with the link condition and a normal check), valence flips and tangential smoothing, every new vertex placed on the
> old membrane's triangles (closest point), at a size adapted to the old membrane's curvature, `L(p) = clip(√(8 ε / κ),
> h/4, h)` with `ε = 0.025 h`; then the enclosed volume restored by a uniform normal offset (measured 0.002–0.023 h;
> the area moves 0.05–0.8 %). Not the area: restoring it by an offset changes the volume by 0.8–10 %. Not (c1): 2.4–6× the
> vertices, edges to 0.01 h, quality to 0.03, nodes the transfer leaves uncovered. Not MMG (not packaged on
> conda-forge). The membrane species are transferred by **the surface supermesh in the old triangles' planes**: the
> new triangles near each old triangle (normals agreeing, within h of its plane) projected into its plane and
> intersected by libsupermesh's planar kernel in one call, each old node's `∫ φ_i dA_old` distributed whole over the
> pieces (which is exactly 1 where the projections tile, and sends an uncovered old triangle's mass to the nearest new
> node), then `M_new c = B c_old`, or the lumped `c_j = (B c_old)_j / m_j` for a non-negative field the projection
> would make negative. **The measure is the old triangle's plane; the total is kept exactly** (≤ 6e-16 measured,
> folded necks included) and smooth fields are transferred at second order (L2 1.2× the interpolant's on a sphere,
> 1.7× on an ellipsoid). **The remesh-induced dilution is bounded, not removed:** the remesh logs `A_new / A_old`
> and the range of `w_j / m_j` (the local area ratio a conservative transfer turns into a density change) at every
> membrane remesh and stops by name if `|A_new / A_old − 1| > 1e-2` (measured with the adapted c2 −0.35 % to −0.93 % at
> h = 0.5 on the furrow; unadapted −1.1 % to −2.6 % at h = 0.5 and −4.6 % to −6.5 % at h = 1, where the groove is
> narrower than h); new triangles projecting onto no old
> triangle take values only through the lumped fallback's nearest-node rule, with no mass. The bulk: `Transfer3D` per
> compartment beside the moving membrane, as decision 2 (b) (measured: totals ≤ 7e-16, the local correction in 5 of
> 6 fields).

## Riskiest remaining unknowns

1. **The furrow's groove is narrower than h** (0.5 wide at h ≥ 0.5): every membrane remesh there changes the local area
   by percents, so a conservative membrane transfer concentrates the species locally by 1.4–2× at each remesh. Whether
   that converges under refinement (h ≤ 0.25, the groove resolved) is unmeasured; increment 2's refinement study
   decides whether the 1e-2 area stop is the right bound.
2. **The pending half-move after a remesh** (S1): forward Euler gives a first-order drift per remesh (θ²/4 for a
   rotation); carrying `F₁` across the 3D refill by node identity is untested.
3. **The refill's uniform `maxh`** multiplies the CSG realization's tetrahedra 1.8–2.4× and the stride cost 2.6×; the
   grading Netgen should be given is open.
4. **Rank-0 memory at scale:** 4.3–4.5 GB at 457k tetrahedra, from the libsupermesh transfer; under MPI the gather
   adds to it (not measured here; the spike is serial).
5. **The fresh mesh's dihedral drifts down on a degrading front** (20.7 → 3.6° in three refills of the furrow at h = 1):
   with the relative trigger, a refill whose fresh angle is already tiny would re-fire quickly; increment 1's membrane
   stop (S2 factors) comes first on the furrow (t = 4.55 against the drift's third refill at 4.0), but the margin is
   small.
6. The spike's c2 is a sketch in pure Python (24 s at 14k vertices); a production remesher (robust collapse/flip
   rules, near-contact handling, MPI on rank 0) is new code of real size.
