# ADR 028 — The moving partition in 3D

**Date:** 2026-12-11, revised twice on 2026-12-11 after independent reviews (first round 7 major and 2 minor
findings, second round 4 major and 4 minor; both addressed below)
**Status:** Accepted (Jim, 2026-12-11): decisions 1–8 as recommended, with the order (a): run every spike first (S1–S5, S5 deciding increment 2's surface transfer), then build increment 1 as the foundation and ship it, then increment 2. Reviewed twice. **Amendment 1 (spikes S1–S5) accepted 2026-12-12 (Jim): A1–A7 as recommended.** Asked for by Jim on 2026-12-11 (option (a): remesh the whole 3D partition, so
that 3D moving-boundary models with species on both sides of the moving membrane, or on it, run past the point
where the mesh degrades, on analytic and image geometries).

**What this note proposes, in two increments** (decision 1):
- **Increment 1: the tetrahedra renewed, the membrane kept.** The partition is refilled from its own skeleton, so
  every compartment and membrane is kept exactly and every transfer is exact. It carries a 3D partition past
  tangles of the *volume* mesh when the moving membrane moves **nearly rigidly** (a translating or rotating cell,
  a slight change of shape). It does **not** renew the moving membrane's own triangles, and a front that stretches
  or crowds them stops by name early: the 3D furrow at about t = 2.4 of 12 at h = 1 and t = 1.3 at h = 0.5 with the
  first draft's thresholds, an expanding sphere at about 1.5 times its radius (Context). Who gains: **3D analytic**
  moving-boundary models with species outside the cell or on its membrane whose cell moves mostly rigidly; VCell
  refuses only 3D images (`threeDImageRefusal`), so these already reach the solver and today stop at their first
  tangle. The 3D image refusal stays.
- **Increment 2: the moving membrane renewed.** The moving membrane's surface is remeshed when it degrades, every
  other face kept, with a conservative surface transfer for its species and the per-compartment sliver transfer for
  the bulk. This is what a VCell user's 3D image cell with species outside it or on its membrane needs over a
  meaningful time; the 3D image refusal (here and in VCell) is lifted only after it, tested on an image skeleton.

**Builds on:**
- ADR 014 (*checked*, `014-*.md` 132–152): a prescribed front on a multi-compartment partition; decision 4, the
  membrane's mesh may slide, its species transported relative to the slide, "2D and serial only; in 3D,
  `w_mesh = v` on the membrane (no slide)".
- ADR 015: each mesh move carries every species' nodal moments exactly (cited through `moving_partition.py` 1–28,
  *checked*).
- ADR 016 (*checked*, the whole note): the 2D whole-partition remesh from its own skeleton, the main precedent.
  Decision 1 (the skeleton, every region kept exactly), 2 (the trigger, the undo, the pending half-move), 3 (the
  transfer), 4 (segments), 5 (contact a stop), 6 (`FrontCannotAdvance`), 8 ("2D, serial", with 3D's open items
  listed), 9 (libsupermesh).
- ADR 025 (*checked*, decisions 3, 3.1, 3.2 and "Not decided here"): 3D image geometries on the single-domain path,
  the moving partition refused in 3D; 3.1 (b), a 3D remesh gathered to rank 0; 3.2 (a), libsupermesh with a local
  sliver correction; the 3D remesh's node multiplication (6.7–8.7×) left open.
- ADR 026 decision 6 and ADR 027 (*checked* through `moving_partition.py` 275–336, 599–637): the front loop gathered
  on rank 0 (2D); the explicit midpoint rule, two half-moves per stride.
- ADR 012 (image realization: label field, SurfaceNets, Netgen), ADR 010 (a remesh starts a bundle segment), ADR 008
  (Netgen and libsupermesh, LGPL, in process).

**Would amend:** `SOLVER-RELEASE.md` rows 5 and 6 (the entrypoint also writes under `$TMPDIR`; the Netgen child in
the smoke tests, decision 1.1), `backend/partition_remesh.py` (a 3D skeleton, the 3D membrane transfer, MPI), `backend/
moving_partition.py` (a 3D contact check, the 3D triggers), `backend/multi_compartment.py` (none expected:
its segment entry points are dimension-free, Context), `runner._run_moving_partition` (`can_remesh`) and
`runner._refuse_a_3d_image_partition` (removed in increment 2), and, in `../vcell`,
`FenicsSolver.threeDImageRefusal` (decision 7).

## Context

### Why (*checked* unless marked)

- **A 3D image application with species outside the cell or on its membrane is refused on both sides.**
  - vcell-fenics: `runner._refuse_a_3d_image_partition` (`runner.py` 837–849), called before realization for every
    loader (187–188): "… the moving partition does not remesh in 3D (vcell-fenics ADR 025 decision 3) …".
  - VCell: `FenicsSolver.threeDImageRefusal` (`vcell-core/src/main/java/org/vcell/solver/fenics/FenicsSolver.java`
    391–412, branch `fenics/image-moving-boundaries` at `930c7b4d06`): "… the FEniCSx solver runs a moving boundary
    only with every species inside the moving compartment … (it cannot yet rebuild a 3D mesh of both sides of the
    moving membrane together) …". It is deliberately stricter than the solver for species on the moving membrane
    alone (its javadoc, 382–387).
- **An analytic 3D partition runs, but only until its first tangle.**
  - `can_remesh = model.geometry.dim == 2 and comm.size == 1` (`runner.py` 1180), so `stop_for_remesh` is false in
    3D; a move that tangles raises `MeshTangled` (`multi_compartment.py` 1108–1116), which the runner turns into
    `RunError("the moving partition failed: …")` (`runner.py` 1209–1210).
  - *Checked by experiment (2026-12-11, this note's probe, not committed):* a sphere of radius 0.5 in the box
    `[-1, 1]³` rotating rigidly about z at ω = 3, a species in each compartment and one on the membrane, h = 0.15,
    Δt = 0.05: the run stopped at t = 0.3 with "error: RunError: the moving partition failed: the moving partition
    at t = 0.3: 1 cell(s) inverted or collapsed (smallest oriented volume -2.14e-05); the motion has tangled the
    mesh." A rotation keeps the membrane's own triangles in shape (not exactly rigid under the explicit midpoint
    rule, decision 8); it is the outside compartment, sheared
    against the fixed box, that tangles, exactly ADR 016's 2D remesh test case (`tests/test_moving_partition_remesh.py`
    42–56).
  - There is no 3D test of the moving partition (*checked*: no 3D geometry in `tests/test_moving_partition*.py`);
    its code is written for any dimension (ADR 016 decision 8).

### What exists (*checked* in the source on `main` at `fcdf62b` unless marked)

**The 2D partition remesh** (ADR 016):
- `partition_remesh.skeleton` builds the partition's region-boundary and box segments from the parent's own vertex
  array and refuses `tdim != 2` (`partition_remesh.py` 67–73); `remesh_partition` refuses `dim != 2` or more than one
  process (149–150), meshes with `realize._netgen_from_curves` through `_mesh_on_rank0` (153) and rebuilds tags,
  submeshes and maps with the realizer's tail `multi_compartment.partition_geometry` (165; `multi_compartment.py` 212).
- `transfer_compartment` (183–216): libsupermesh's projection per compartment, the lumped variant for a non-negative
  field the projection would make negative, the total check. Its arrays come from the P1 space whatever the
  dimension (`_p1_arrays`, 168–174), and `core/supermesh.py` handles triangles and tetrahedra (its docstring, 1–7);
  it reads only the local process's arrays, so it is serial.
- `transfer_membrane` (219–263) reads 2D coordinates (`[:, :2]`) and interpolates along old segments: 2D only.
- **The segments** are dimension-free: `integrate_multi_compartment` stops with `needs_remesh` and a pending
  half-move (`multi_compartment.py` 1099–1118, 1199–1272), and the runner loops remesh → transfer → new bundle
  segment (`runner.py` 1147–1248).
- **The trigger** is per cell, `|K| < REMESH_SHRINK · |K_built|` with `REMESH_SHRINK = 0.25`
  (`moving_partition.py` 111, 571–580), through `signed_cell_volumes`, any dimension.
- **2D only:** the slide and the contact check run on the front loop gathered to rank 0, built only `if gdim == 2`
  (`moving_partition.py` 431–476, 519–563). In 3D, `prepare` moves the membrane by `h·v` and sets
  `membrane_mesh_velocity` to the same, so no slide (616–624).
- **The membrane species' form would take a 3D slide:** it transports relative to the nodes' velocity,
  `−u (v + d − w_Γ)·∇q` (`multi_compartment.py` 704–711), as ADR 014 decision 4 specifies; under the strided
  method of lines `w_Γ` is the stride's own displacement (ADR 027 decision 2; `multi_compartment.py` 1221, 1239).
  With `w_Γ = v` today, a normal-only front gathers the membrane's nodes where it retracts (ADR 014 decision 4's
  measurement, in 2D before the slide: spacing spread 2.8 → 4.7).

**What exists in 3D:**
- **The single-domain 3D remesh** `backend/remesh_3d.py` (ADR 025 decision 3): a lattice at half the mesh size
  padded around one region (400–425), inside/outside by point location, SurfaceNets projected onto a signed
  distance, a Netgen fill (`realize.netgen_fill_surface`), a snap onto the old surface (`snap_to_surface`, 351), the
  volume restored; surfaces of decreasing fidelity, a fold check before Netgen (`_MAX_FOLD_COS`, 64–80), a fill
  accepted only if complete (its docstring, 1–46). Gathered to rank 0 under MPI, refused past `_MAX_IMAGE_TETS`
  (90–140). Its header records why it does not remesh the old surface directly: "Netgen's STL surface mesher, fed
  that surface, hangs or segfaults" (3–5). Its lattice has no box faces (ADR 025 decision 3). It multiplies the node
  count 6.7–8.7× (ADR 025, decision 3.2's amendment).
- **Its trigger** adds a relative sliver test to the size ratio: the smallest dihedral angle down to a quarter of the
  fresh mesh's, or below an absolute 1° (`ale.py` 100–143), after an absolute 5° threshold fired on fresh Netgen meshes and
  remeshed every step (tracker, 3M2 findings).
- **The 3D conservative transfer** `core/supermesh_transfer_3d.py` (ADR 025 decision 3.2): libsupermesh over
  `Ω_old ∩ Ω_new`, the old-only slivers' mass put back on the nearest new boundary nodes facing its way, the
  lumped variant's extrapolation taken back locally, a layer factor as fallback; a rank-0 gather under MPI (1–56;
  MPI 46–50).
  It is written for one region whose boundary moved by slivers.
- **The 3D shape check** `backend/membrane_shape.py` (1–24): one closed, consistently oriented surface; pockets,
  pieces, open and touching surfaces named; rank 0 under MPI. Called on the partition path (`runner.py` 1044).
- **`local_thickness`** (`core/region_remesh_netgen.py` 133–163): at each surface vertex, the distance across the
  region to a facing vertex along the inward normal, creases excluded; used by the 3D thickness refusal
  (`runner.py` 852–901).
- **The conservative surface remap is 1D only:** `core/surface_remap.py` works in arc length on a closed polyline
  (1–30); `surface_remap_mesh.py` is "serial only, a single closed-loop P1 membrane in 2D" (1–25);
  `docs/modeling/conservative-surface-remap.md` defers "the 3D triangle-surface supermesh" (34, 49–52). The ALE
  driver refuses a 3D membrane mesh: "remeshing a moving 3D membrane (a surface mesh) is not implemented yet"
  (`ale.py` 322–324). libsupermesh intersects planar triangles and tetrahedra, not triangles on a surface in 3D
  (ADR 016, Context, *checked in its source* there).
- **3D partition realization** (`multi_compartment.realize_multi_compartment`, 198–210):
  - *analytic, nested closed surfaces:* each surface marched, re-meshed through Netgen's STL mesher
    (`realize._remesh_surface`, 1187–1194), merged with the CSG box surface under one `FaceDescriptor` per
    surface, `GenerateVolumeMesh` (`_netgen_box_with_surfaces`, 1135–1171);
  - *a junction or a surface touching the box, and every image:* the label route (`_realize_label_partition`,
    1352–1407): a label grid, `label_surfaces.extract_boundary` (VTK SurfaceNets on every label pair at once,
    sentinel labels for the box faces, Taubin smoothing constrained at junctions, projection; `label_surfaces.py`
    1–20), then `_netgen_from_surfaces` (1448–1487).
  - **`_netgen_from_surfaces` keeps its input triangles** as the surface mesh ("Its triangles *are* the surface
    mesh — one closed, conforming (non-manifold at junction curves) surface"), one `FaceDescriptor` per region pair,
    and fills every domain; `_check_not_degenerate` refuses collapsed triangles first, because Netgen "aborts the
    process" on one ("more elements on face", then a segfault) (1490–1498).
  - 3D images are meshed serially on rank 0 up to `_MAX_IMAGE_TETS` = 4M tetrahedra (`realize.py` 99–101,
    1370–1377) and distributed by `_mesh_on_rank0` (542–588).

### The moving membrane's triangles degrade, and a simple slide does not hold them (*checked by experiment*)

The 3D furrow's ring velocity (tracker, 3D moving boundaries), `v = −exp(−y²/0.25)·tanh(ρ/5)·(x, 0, z)/ρ`, moved the
nodes of a triangulated sphere of radius 5.48 (its convex hull, a Fibonacci point set) by the explicit midpoint rule
to t = 12 (Δt = 0.05), no bulk mesh. The reviewer's probe (`scratchpad/furrow_q.py`), re-run here, and a variant with
a tangential slide (`scratchpad/furrow_slide.py`: two passes per step of umbrella smoothing projected onto the vertex
normals' tangent planes, factor 0.5, no reprojection):

| h | slide | quality min, t = 0 / 4 / 8 / 12 | longest / shortest edge, t = 0 / 4 / 8 / 12 | enclosed volume, t = 0 / 12 |
|---|---|---|---|---|
| 1.0 | none | 0.806 / 0.351 / 0.169 / 0.083 | 1.7 / 4.1 / 8.7 / 14.5 | 680.2 / 540.2 |
| 1.0 | umbrella | 0.806 / 0.727 / 0.365 / 0.192 | 1.7 / 2.7 / 9.7 / 19.0 | 680.2 / 520.0 |
| 0.5 | none | 0.805 / 0.221 / 0.095 / 0.054 | 1.7 / 7.3 / 22.4 / 55.2 | 687.0 / 559.2 |
| 0.5 | umbrella | 0.805 / 0.100 / 0.016 / 0.103 | 1.7 / 7.1 / 37.7 / 28.4 | 687.0 / 552.6 |

(Quality `4√3·A / Σℓ²`, 1 for an equilateral triangle.)
- **Without a slide the triangles degrade steadily, and faster at a finer `h`:** a floor of 0.1 is crossed near
  t = 10 at h = 1 and near t = 8 at h = 0.5, of the run's 12. The ring is 0.5 wide in y; the neck it pinches
  compresses the surface around it about ninefold (*inferred* from the waist law `sinh(x/5) = sinh(√30/5) e^{−t/5}`).
- **A slide on a fixed connectivity does not fix it.** It helps early at h = 1 and fails at h = 0.5 (quality 0.016 at
  t = 8). The neck's shrinking area must lose triangles, which only a change of connectivity can do: the same
  reason ADR 016 gave for the 2D notch's cells.
- **Unprojected tangential moves cut chords:** the slid runs lost 20 and 7 more units of volume than the unslid ones
  by t = 12 (3 % and 1 %).
- **When the size and shape criteria fire** (the second reviewer's probe, `scratchpad/rev2_crit.py`, re-run here;
  as built the longest edge is 1.37 h and the edge ratio 1.69): at h = 1, an edge longer than `2h` at t = 2.4, the
  edge ratio past four times its as-built value at t = 6.45, quality below 0.1 at t = 11.0; at h = 0.5, at t = 1.3,
  3.75 and 7.65, and an edge shorter than `h/4` at t = 9.1. An expanding sphere's longest edge passes `2h` at
  `R/R₀ ≈ 2/1.37 ≈ 1.46` (*derived*). So the size criterion, not the shape one, is what ends increment 1, four to six
  times earlier than the quality floor.
- A rigid rotation or translation does not degrade the membrane at all; the probe's bulged and twisted spheres
  (below) degrade it moderately.
- ADR 016 decision 8 named this the 3D blocker (`016-*.md` 268–279): the labelled-surface mesher keeps the
  membrane's triangles, "so a 3D whole-partition remesh would renew the tetrahedra but never the moving membrane's
  own triangles".

### The refill probe (2026-12-11; *checked by experiment*, `scratchpad/spike/skel3d.py`, not committed)

A partition meshed by Netgen's CSG (a ball of radius 0.5 in `[-1, 1]³`, two regions), moved by a prescribed map of
its nodes, its parent's region-boundary and box faces taken as a 3D `LabelBoundary` (sides from the two tetrahedra
beside each face, the normal oriented from `pairs[:, 0]` into `pairs[:, 1]` by the apex test), handed to
`realize._netgen_from_surfaces` at the same `h`. Usage `skel3d.py h stretch twist kink`.

| Case (h = 0.1 unless noted) | Old / new tets | Membrane quality min / median | Sharpest fold (cos) | Refill | Region volumes | Skeleton |
|---|---|---|---|---|---|---|
| Unmoved | 46,671 / 43,296 | 0.898 / 0.993 | — | 1.6 s | equal to 15–16 digits | every face kept |
| Twist 0.8 rad (tangential shear) | 46,671 / 43,669 | 0.639 / 0.897 | 0.962 | 1.6 s | equal | every face kept |
| Upper pole bulged 0.15 | 46,671 / 41,179 | — | — | 1.5 s | equal | — |
| Twist 2.0 (245 old tets inverted) | 46,671 / 40,929 | 0.341 / 0.566 | — | 1.8 s | — | — |
| Twist 2.5 (800 inverted) | 46,671 / 41,538 | 0.263 / 0.455 | 0.581 | 1.9 s | — | — |
| Twist 3.0 (1,582 inverted) | — | — | — | **failed** (caught): "Stop meshing since too many attempts in domain 1" | — | — |
| Kink: x stretched 1.6× on the upper half only (`0.1 1.0 0 1.6`; 114 inverted) | — | 0.411 / 0.959 | **−1.000** | **process aborted**: "SYSTEM ERROR: more elements on face", then `MPI_Abort` | — | — |
| h = 0.07, bulge 0.075 | 87,468 / 96,803 | 0.890 / 0.994 | — | 4.0 s | equal | every face kept |

- "Every face kept": the new mesh's region-boundary and box faces are exactly the skeleton's triangles (6,208 of
  6,208 and 12,690 of 12,690, by rounded coordinates). **Netgen added no surface point in these three cases;** that
  it never does is *empirical*, and the membrane transfer checks it (decision 3).
- The kinked case was reproduced; its membrane folds back on itself (cos −1.000), while its triangle quality (0.41)
  is better than the twist-2.5 case's that refilled (0.26). So the fold, not the quality, predicts the abort here,
  and `remesh_3d._MAX_FOLD_COS` (−0.9) would have refused it before Netgen. One case; the spike tests more (S3).
- The transfer on the refilled twist-0.8 mesh, per region, with `core.supermesh` (the kernel ADR 016 decision 3
  uses): total changed by 2.2e-16 and 1.2e-16 (relative), a linear field reproduced to 1.5e-13 and 4.9e-13; 1.5 s and
  1.9 s for `B` and the masses (2k and 45k tetrahedra; the first includes compiling the kernel).
- The fresh mesh's smallest tetrahedron fell from 4.3e-5 (as realized) to 5.5e-9 at h = 0.07: small kept skeleton
  triangles force small tetrahedra beside them (ADR 016 decision 7's 2D effect), and the skeleton keeps them for good.
- What the probe does **not** show: a real front's motion, the solver in the loop, MPI, image skeletons (SurfaceNets
  and Taubin, which start below the CSG sphere's 0.898; ADR 012), and the fresh mesh's smallest dihedral angle.
- A fresh interpreter importing only `numpy` and `netgen.meshing`, with the PMI variables removed, starts in
  0.12–0.13 s (*measured*, macOS arm64, three runs).

### Cost and size (*inferred* unless marked)

- A box meshed at `h` has about `6√2 · V / h³` tetrahedra (`realize.py` 99–100). A segmented cell in a
  20 × 20 × 12 µm box at h = 0.4: about 640k.
- **Refill:** about 37–41 µs per tetrahedron in the probe (43k in 1.6 s, 97k in 4.0 s; *measured*), so about 25 s at
  640k if linear.
- **Transfer:** libsupermesh took 6.8 s for 132k → 105k tetrahedra (ADR 016's spike; *measured* there), about 50 µs
  per old tetrahedron, so about 30 s at 640k over all compartments. Memory: the spike's kernel stored every
  candidate pair (2.5 GB at 132k) before ADR 016 decision 3 dropped empty pairs; the shipped kernel's memory at this
  size is unmeasured.
- **The solver rebuild** (spaces, forms, PETSc objects) is unmeasured in 2D and 3D (ADR 016, Cost).
- **Per run:** about 55 s per remesh plus the solver rebuild at 640k; the 3D furrow's VCell Quick Run remeshed 8
  times (tracker, V-3D), so about 8 minutes of remeshing plus 8 rebuilds for a run of that kind.
- **Per move under MPI** (decision 6): the contact check gathers the moving membrane and the faces beside it to
  rank 0. A cell of area about 300 µm² at h = 0.4 has about 4.5k triangles and 2.3k vertices, about 100 kB per move:
  small beside a stride's solves.
- **Node counts:** the refill keeps the skeleton and fills at `h` (9,400 → 8,761 points unmoved; *measured*), against
  the lattice route's 6.7–8.7× (ADR 025).
- The 3D furrow's single-domain remesh takes 30–40 s at 23k → 170k tetrahedra (tracker, 3M2 findings; *measured*
  there): the lattice route is the expensive one.

## Decisions

1. **How the 3D partition is rebuilt.** The three options, against what a remesh must deliver:

   | | (a) Refill from the skeleton | (b) Labelled lattice of the whole box | (c) Remesh the moving membrane, refill the rest |
   |---|---|---|---|
   | Moving membrane's triangles | **kept as they are** (never renewed) | renewed | renewed |
   | Static membranes, nested compartments, box | kept exactly | rebuilt at every remesh (they drift) | kept exactly |
   | Compartment regions | identical | change by slivers everywhere | change by slivers along the moving membrane only |
   | Bulk transfer | exact (decision 2 (a)) | sliver correction per compartment (2 (b)) | sliver correction for the two compartments beside the moving membrane (2 (b)); the others exact |
   | Membrane transfer | identity (3 (a)) | surface supermesh for every membrane (3 (b)) | surface supermesh for the moving membrane (3 (b)); the others identity |
   | Nodes | as realized | 6.7–8.7× (ADR 025) | as realized, plus the membrane remesher's |
   | What exists | `_netgen_from_surfaces`; probe above | `extract_boundary`, `_realize_label_partition` | the refill; `remesh_3d`'s surface pipeline; no surface remesher for a partition, no 3D surface transfer |
   | Runs the 3D furrow to its end | no: stops by the size criterion at t ≈ 2.4 (h = 1), 1.3 (h = 0.5) (Context) | yes (*inferred*) | yes (*inferred*) |
   | Moving membrane on the box or at a junction | yes | yes | (c1) no (a closed enclosed region is needed); refused anyway by `membrane_shape` (decision 7) |

   - **(a) Refill from its own skeleton.** Every parent face between two regions, and every box face, becomes a 3D
     `LabelBoundary` triangle built from the parent's own vertex array (junction curves and box edges shared), sides
     the regions of the tetrahedra beside it (a box face's outside negative, as in 2D), oriented by the apex test;
     `_netgen_from_surfaces` fills every compartment at the run's `h`; `partition_geometry` rebuilds tags, submeshes
     and maps. Every region keeps exactly its polyhedron and every membrane its triangles (*checked by the probe*
     for one closed membrane inside the box; *inferred* for junction curves and membranes on the box, which
     `_netgen_from_surfaces` already fills from SurfaceNets). This is ADR 016 decision 1 in 3D, except that the
     moving membrane is never renewed.
   - **(b) A labelled lattice rebuild of the whole box:** rasterize the moved partition at `h/2` (each node's region
     by point location), each membrane's signed distance its indicator; `extract_boundary` and
     `_netgen_from_surfaces`, with the image path's fallback levels. Any topology, robust, renews everything, but
     moves every region at every remesh, static ones included.
   - **(c) Remesh the moving membrane's surface, refill the rest.** When the moving membrane degrades (decision 5),
     a new triangulation of that surface alone replaces it in the skeleton; every other face is kept; the refill
     follows. Two ways to make the new surface, chosen by the spike (S5):
     - **(c1) the single-domain pipeline on the enclosed region:** rasterize the region the moving membrane encloses
       (nested compartments included, as one label), SurfaceNets at the lattice, projected and snapped onto the old
       surface, the enclosed volume restored (`remesh_3d.py` 1–46). It exists and is tested on the 3D furrow; but its
       new surface must not come within a lattice cell of a nested membrane or the box, which the contact stop
       (decision 4) must then guarantee with a margin of a lattice cell, not `h/4` (still open); and its lattice at
       `h/2` is what multiplies nodes. It is feasible only because the moving membrane must be one closed surface
       (`membrane_shape`, decision 7), which excludes a moving membrane on the box or at a junction curve: the
       single-domain lattice has no box faces and one label.
     - **(c2) local surface operations:** split long edges, collapse short ones, flip edges toward better triangles,
       and smooth tangentially, every vertex placed on a smooth local reconstruction of the old surface (a quadric or
       vertex-normal patch), the enclosed volume restored by a normal offset. Close to the old surface and to `h`;
       new code, or MMG's `mmgs`, whose licence and packaging are unchecked against ADR 008.

   *Recommendation: staged, (a) then (c).*
   - **Increment 1, (a)**, with the guards of decisions 1.1 and 5. Everything in it is also needed by (c): the 3D
     skeleton, the refill, the rank-0 gather, the triggers, the segments, the contact stop, the out-of-process
     Netgen. It already carries the motions that keep the membrane (a translating or rotating cell, a slight change
     of shape). A front that degrades the membrane stops by name (decision 5), not by a tangle.
   - **Increment 2, (c)**, its surface remesher chosen by S5 and recorded as an amendment here; the conservative
     surface transfer (decision 3 (b)) and the per-compartment sliver transfer (decision 2 (b)) come with it. It is
     required before the 3D image refusal is lifted (decision 7).
   - **Not (c) directly:** it would put the two inexact transfers, the only new numerical pieces, in the same
     increment as the infrastructure, so a failure could be either. Increment 1 is *not* the reference for those
     transfers (it stops on exactly the fronts that need them); their references are the manufactured convergence
     test, the single-domain furrow run (for the inside species) and the coinciding-surface tests (decision 8).
   - **Not (b):** it disturbs every region at every remesh to renew one surface.
   - **Not a slide** as the renewal: measured not to hold the furrow's triangles (Context, decision 4).

   **1.1. Netgen out of process.** Netgen aborts the process on some skeletons it cannot fill (the probe's kinked
   case: "more elements on face", then PETSc's handler called `MPI_Abort`, which ends every rank). A forked child
   would inherit the MPI and PETSc state (its abort can still end the job) and is unsafe with the threads of
   PETSc, Netgen and BLAS. So:
   - **(a) In process, with pre-checks** (the region volumes by the divergence theorem, ADR 016's 2D hang; no
     collapsed triangle, `_check_not_degenerate`; no fold sharper than `_MAX_FOLD_COS`). The probe's abort would have
     been caught by the fold check; one case.
   - **(b) The pre-checks, and the refill in a freshly spawned interpreter** on rank 0 that imports only `numpy` and
     `netgen.meshing`, launched with `sys.executable`, with the PMI and MPI environment variables removed, the
     skeleton and the result passed through files in a `tempfile` directory under `$TMPDIR`. The runner has no scratch
     directory of its own (*checked*: none in `runner.py`); under SlurmProxy `TMPDIR=/solvertmp` is a bind of the job's
     scratch, and `/tmp` under `--containall` is a small tmpfs (`SOLVER-RELEASE.md` 32–35). So `SOLVER-RELEASE.md` row
     5's contract ("writes only to the results directory and a writable JIT cache") is amended to add `$TMPDIR`, and
     the child is exercised in CI smoke tests (c) and (d) under Apptainer `--containall` (row 6). An abort or a signal
     becomes a named stop with Netgen's last lines; rank 0 broadcasts the outcome before the collective that
     distributes the new mesh, so no rank waits in it. Startup 0.12–0.13 s (*measured on macOS arm64 only*), plus
     writing and reading the arrays (*inferred* well under a second at 640k tetrahedra).
   - *Recommendation: (b).* The same risk exists in the in-process image realization (`realize.py` 1490–1498 guards
     collapsed triangles only); moving it out of process too is Not decided here.
   - A failure stops the run by name, as in 2D, with its own wording: `_netgen_from_surfaces`'s messages ("the image
     geometry's surfaces … try another h") are written for realization and would mislead after a remesh, so the
     remesh rewords them, as `remesh_partition` does in 2D (`partition_remesh.py` 152–158).

2. **The bulk species transfer.**
   - **(a) Increment 1: `partition_remesh.transfer_compartment` unchanged, per compartment.** Old and new compartment
     submeshes cover the same polyhedron, so libsupermesh's projection keeps each total to round-off and reproduces
     linear fields, with the lumped variant for positivity (ADR 016 decision 3) and the `1e-12` total check. *Probe:*
     totals to 2e-16, linear fields to 5e-13. No mass can cross a membrane: each compartment is projected alone and
     its region does not change. That the regions are identical rests on Netgen adding no surface point, which is
     empirical (Context) and checked by decision 3's identity.
   - **(b) Increment 2: `supermesh_transfer_3d.Transfer3D` for the two compartments beside the moving membrane.** Its
     overlap projection and local sliver correction work region by region: a sliver that belonged to the inside and
     now lies outside carries the inside's mass, which goes back to the inside's new boundary nodes beside it.
     `Transfer3D` returns each old-only sliver's mass to its own region's new boundary, facing the same way
     (*checked*, its docstring 23–37), so applied per compartment it keeps each compartment's total; the
     concentration beside the membrane changes by the sliver's share (*inferred*). A new node in a new-only sliver
     (covered by no old cell) takes the nearest covered node's value, an extrapolation carrying no old mass, and the
     lumped variant's extrapolated mass is taken back from that node's neighbourhood (`take_back`, its docstring
     21–34). Its "facing its way" test with slivers on both sides of one membrane is untested. The other compartments
     keep (a).

   *Recommendation: (a), then (b) in increment 2.*

3. **Membrane species.**
   - **(a) Increment 1: identity by coordinate.** The new membrane's triangles are the old ones (*probe*), so each new
     node takes its old twin's value (`moving_partition._matching`'s rule); `transfer_membrane` gains a 3D branch that
     requires every new node to match an old one within `_ON_OLD` (an added node means the skeleton changed: a named
     stop, which also guards decision 2 (a)) and checks the total. Exact. The remesh adds no dilution and must not
     (`conservative-surface-remap.md` 54–66: a remesh is a fixed-time geometry swap); the dilution `ρ ∇_Γ·v` stays in
     the moving-mesh time term and the relative transport (ADR 014 decision 4).
   - **(b) Increment 2: a conservative surface supermesh between the old and new moving membrane.** For each old
     triangle, the new triangles near it (an R-tree on bounding boxes; `rtree` is already a libsupermesh dependency,
     ADR 016) projected into its plane and intersected there with libsupermesh's planar triangle intersection, `B`
     assembled with the P1 kernel on each piece (the common-refinement transfer of Jiao and Heath 2004, *second
     hand*). What it must settle, **decided by S5 and recorded as an amendment** before increment 2's code:
     - **The measure.** Projection into an old triangle's plane changes the new triangles' area by `O(h² κ)`
       everywhere a curved surface is remeshed, not only at slivers; `B` is assembled on the old triangles' measure
       and `M` on the new surface's, and the difference is closed by a local correction near where it arises, as
       `Transfer3D` does in the bulk, not by one global factor.
     - **New triangles that project onto no old triangle** (a folded or tightly curved neck): they take the nearest
       old triangle's values, an extrapolation with no old mass, the mass then corrected locally as above.
     - **No remesh-induced dilution.** Keeping `∫ ρ dA` while the remesh changes the membrane's area changes the mean
       density by `A_old / A_new`, which is a dilution the remesh made. (c1) restores the enclosed *volume*, not the
       area, so it would cause one; (c2) keeps the area to `O(h² κ)` (*inferred*). The membrane remesh must keep the
       area to a stated bound (`|A_new / A_old − 1|` asserted and logged at each remesh), or restore it; S5 measures
       it for both.
     (c) A lumped nearest-patch transfer: first order, simpler, a fallback.

   *Recommendation: (a), then (b) in increment 2.*

4. **The 3D slide and the 3D contact check.**
   - **The slide.** Options: (a) none, `w_Γ = v`, as today; (b) a tangential relaxation each move; (c) a tangential
     motion from a parametric formulation (Barrett–Garcke–Nürnberg 2008, *not read*), which changes how the front is
     advanced.
     - **Measured** (Context): a simple tangential relaxation helps briefly at h = 1, fails at h = 0.5, and its
       unprojected moves cost volume. A fixed connectivity cannot follow a shrinking neck. So the slide is not the
       renewal; increment 2's remesh is.
     - **If a slide is built later** (to delay remeshes), two conditions found by the review: the slid nodes must be
       placed on a smooth reconstruction of the moved surface, with a volume-restoring normal correction, since
       `snap_to_surface` (`remesh_3d.py` 351–367) projects onto the flat moved triangles, so slid nodes land on
       chords and a convex membrane loses volume at every move, and that normal component would enter `w_Γ` and
       the dilution (*inferred*: small, local); and it is applied after the midpoint combination, as the 2D front
       does (`moving_partition._front_move` combines `2u − midpoint_of`, then slides; 682–685), so the tangential
       part is not doubled by the second half-move's `2F − F₁` (616–624 apply that combination to the velocity in 3D).
   - **The contact stop** (ADR 016 decision 5 in 3D): (a) none, a closing notch then surfacing as a misleading
     `FrontCannotAdvance`; (b) the gap across each compartment beside the moving membrane: after each move, on rank 0,
     at every front vertex, the distance to the facing part of each adjacent compartment's boundary (the front
     itself, the box, another membrane), found as `local_thickness` finds it (a partner along the normal whose own
     normal faces back, creases excluded) and measured exactly to the partner's triangles
     (`remesh_3d._closest_on_triangles`); stop below `δ = min(h/4, g₀/2)`, `g₀` the smallest as built. One definition
     covers a notch closing, a neck pinching, and the front reaching the box or another membrane. `local_thickness`
     loops in Python over vertices and needs vectorizing at image scale. (c) Triangle–triangle distances with a
     geodesic exclusion zone: exact, but its definition near creases is open.

   *Recommendation: slide (a), none; contact (b).* Increment 2 revisits `δ` for (c1) (a lattice cell, decision 1).

5. **When to remesh, and the segment contract.**
   - **The volume mesh, before each half-move** (ADR 016 decision 2): any tetrahedron below a quarter of its as-built
     volume (`REMESH_SHRINK`, unchanged), **or** the smallest dihedral angle below a quarter of the fresh mesh's,
     **with no absolute floor.** The single-domain trigger's 1° floor (`_SLIVER_FLOOR_DEGREES`, `ale.py` 100–143)
     would fire at once on a refill whose kept small skeleton triangles give it a dihedral under 1° (the probe's fresh
     smallest tetrahedron 5.5e-9), and remesh every step: the 3M2 failure the relative test was made to avoid
     (tracker, 3M2 findings). A fresh mesh whose smallest dihedral is itself tiny is logged, with where. Without the
     floor, the inversion guard still holds (`CellOrientation`: undo, remesh, redo, then `FrontCannotAdvance`). Since
     the refill keeps the skeleton, each fresh mesh's smallest dihedral, and with it the relative baseline, may drift
     down across refills; S1 logs that series.
   - **The moving membrane, by shape and by size, every threshold relative to the as-built membrane** (the realized
     one, or the last membrane remesh). Absolute thresholds would fire at t = 0 on a label-route or image membrane,
     whose SurfaceNets and Taubin edges include some under `h/4` as built (the second review; *inferred* from
     `label_surfaces.py`'s per-lattice-cell vertices, not measured here):
     - shape: the smallest triangle quality `4√3·A / Σℓ²` below a fraction of its as-built smallest (with 0.1 as a
       floor below which no fill is attempted; the probe refilled at 0.26);
     - size: the longest edge grown past a factor of its as-built longest, the shortest shrunk below a factor of its
       as-built shortest, or the longest-to-shortest ratio grown past a factor of its as-built value. Shape alone
       misses an expanding sphere, whose quality is constant while its edges grow as `R/R₀`, and lets the furrow's
       edge ratio reach 14–55 before the quality fires (Context).
     - The factors are set by S2 on analytic and image membranes. The first draft's absolute `2h` and `h/4` correspond,
       on the CSG sphere, to a factor of about 1.46 on the longest edge (Context's timings).
     - In increment 1 either is a **named stop**: "the moving membrane's surface mesh has degraded at t = … (…); the
       3D partition does not yet remesh its moving membrane". In increment 2 it triggers the membrane remesh.
     - Increment 1's stop comes earlier at a finer `h` (Context), so increment 1 does not support refinement studies
       of membrane-degrading fronts; decision 8 places them in increment 2.
   - **On a tangle:** undo, remesh, redo once; a fresh mesh that tangles on its first move is `FrontCannotAdvance`
     (ADR 016 decisions 2 and 6), unchanged. The pending second half-move and the restart (`t_start`, `initial`,
     `pending_move`, ADR 027 decision 6's forward-Euler pending half) are unchanged: the segment machinery is
     dimension-free (Context).
   - **Outputs:** each remesh starts a bundle segment (ADR 010); an output time on a remesh is recorded once, after it
     (ADR 016 decision 4). Unchanged.

   *Recommendation: yes.* The fractions are judgements; the spike records them at each remesh and tunes them.

6. **MPI: the whole partition on rank 0.**
   - **(a) Serial only** (ADR 016 decision 8): under MPI a 3D partition stops at its first tangle, as today.
   - **(b) Gather to rank 0** (ADR 025 decision 3.1 (b), Jim's choice for the single domain): every rank sends its
     owned skeleton triangles (global vertex indices with coordinates) to rank 0, which refills (decision 1.1), and
     `_mesh_on_rank0` distributes the new parent (`realize.py` 542–588); each compartment's fields are gathered for
     the transfer and scattered back as `Transfer3D` does (`supermesh_transfer_3d.py` 46–50); the contact check runs
     on rank 0 from the moving membrane and its neighbouring faces gathered at each move (about 100 kB at image
     scale, Context), as ADR 026 decision 6 gathers the 2D front. A gathered parent over `_MAX_IMAGE_TETS` is refused
     by name. The same code lifts the 2D partition's serial-only remesh (`runner.py` 1180).
   - **(c) Parallel remesh** (libsupermesh's `Parallel_Supermesh.F90`, a parallel mesher): out of scope.

   *Recommendation: (b)*, logging the gather's size; 2D and 3D both.

7. **Scope, the refusals that remain, and VCell.**
   - **Increment 1 adds no refusal and lifts none.** An analytic 3D partition runs today until its first tangle
     (Context); after increment 1 it remeshes its volume mesh and stops by name when its moving membrane degrades.
   - **`runner._refuse_a_3d_image_partition` (837–849, called at 187–188) and VCell's `threeDImageRefusal` stay**
     until increment 2 is built and the furrow-type test passes on an **image** skeleton (decision 8). Image skeletons
     come from SurfaceNets and Taubin smoothing (`realize.py` 1352–1400), start worse than the probe's CSG spheres,
     and increment 1 would keep them for good.
   - **Kept:** the moving membrane is one closed surface (`membrane_shape`, ADR 025 decision 2); region variables on
     a moving partition refused (ADR 014 decision 5); a topology change (contact, decision 4) is a stop; one moving
     membrane per partition.
   - **No thickness refusal in increment 1:** `_check_thick_enough_to_remesh` exists because the lattice remesh
     cannot carry a region under `h` (ADR 025 decision 2); the refill has no lattice. Increment 2 with (c1) brings the
     lattice back for the region the moving membrane encloses, and with it that refusal.
   - **Not in scope:** 3D normal-law fronts keep moving by `h·v` (ADR 026's entropy corner rule is 2D: `law` is set
     only `if gdim == 2`, `moving_partition.py` 440–453), so a 3D front that focuses into a cusp stops by
     `FrontCannotAdvance`.
   - **VCell** (`../vcell`): `FenicsSolver.threeDImageRefusal` (391–412 on `fenics/image-moving-boundaries`), with its
     `REMEDY_3D_IMAGE_MOVING`, is removed or gated on the solver version in a follow-up there, once a vcell-fenics
     release carries increment 2.

   *Recommendation: yes.*

8. **Tests and acceptance.**
   - **Increment 1:**
     - **The rotating sphere** (the 3D twin of `test_moving_partition_remesh.py`'s rotating disk; *measured* to tangle
       at t = 0.3, h = 0.15) runs to t = 2 through several remeshes; each compartment's and the membrane's total to
       `1e-12` at every remesh. It is not exactly rigid: the explicit midpoint rule's amplification for a rotation is
       `√(1 + θ⁴/4)` per stride, `θ = ωΔt` (*derived*), so at ω = 3, Δt = 0.05 the radius in x–y grows about 6e-5 per
       stride, 2.5e-3 by t = 2; asserted within 1e-2 relative, and the membrane triangles' quality within 1e-2 of the
       as-built.
     - **An unmoved remesh:** every field reproduced (the same polyhedra; linear fields exact, totals to round-off).
     - **A nested static compartment** (a nucleus inside a translating cell): its surface and its species' values
       identical, bit for bit, across every remesh.
     - **A manufactured convergence test on both sides** (not an exact discrete solution; there is none on both
       sides, even in 2D: `test_moving_partition_exact.py` 1–12 covers the inside and the membrane with a source and a
       Robin flux). The membrane expanding as a sphere, `R(t) = R₀ + a t`; the inside and the membrane as in the 2D
       test, in 3D. The outside a manufactured `u_out = e^{−t} (2 + cos πx cos πy cos πz)` on the box `[-1, 1]³`, whose
       normal derivative vanishes on every box face (no-flux walls), driven by its source `F = ∂_t u − D Δu`. On the
       sphere it is not radial, so its coupling needs a **space-varying** Robin coefficient: with `n` the outside
       compartment's outward normal at the membrane (into the cell, `v·n = −a`), the total flux relative to the moving
       membrane (ADR 014 decision 3) `D ∂ₙu_out + (v·n) u_out = c_out(x, t) trace(u_out)`, so
       `c_out = (D ∂ₙu_out + (v·n) u_out) / u_out`, finite since `u_out ≥ e^{−t} > 0`. The membrane's source carries
       both exchanges, `−c(t) trace(u) − c_out(x, t) trace(u_out)` with the signs of what it gives up, plus the known
       remainder that keeps `ρ` exact, now space-varying. A uniform outside field would not do: under ADR 013's
       material at rest with no-flux walls it is swept and concentrated (ADR 014 decision 3), and it shows no rates.
       **Short enough to stay inside increment 1:** R₀ = 0.5, a = 0.2 reaches the size stop near t = 1.2 (`R/R₀ ≈ 1.46`)
       and the box as `R → 1`; the test runs to t = 0.5 (`R/R₀ = 1.2`), with `a` and the end time parameters. With a
       fixed number of forced remeshes, the same at every refinement, it converges at its rates. Added as an `mms/`
       case too.
     - **The membrane stop:** the furrow front on a ball with an outside and a membrane species stops by name with the
       size criterion, before any tangle; an expanding sphere stops by the size criterion; a label-route (image)
       membrane does not stop at t = 0 (the thresholds are relative).
     - **The Netgen child:** a kinked skeleton (the probe's) is refused by the fold check; a skeleton forced past it
       stops by name when the child aborts, and the run's other ranks end cleanly (under `mpiexec -n 2`); the child
       runs in CI smoke tests (c) and (d), Apptainer `--containall` with `TMPDIR=/solvertmp`.
     - **MPI:** the rotating sphere under `mpiexec -n 2` through a remesh, against serial to the transfer's tolerance.
     - **Cost:** per remesh, the gathered size and the refill, transfer and solver-rebuild times in the log; one case
       at about 500k tetrahedra recorded in the tracker, with rank 0's peak memory.
   - **Increment 2:**
     - **The 3D furrow with species outside the cell and on its membrane** (it degrades the membrane) to t = 12 at
       h and h/2, the membrane remeshed: each total to `1e-12` at every remesh; the inside species against the
       single-domain path's run of the same front (they share the front; the outside species with zero diffusion and
       zero initial value), within the two transfers' difference.
     - **The manufactured solution** with forced membrane remeshes, still converging.
     - **The rasterized 3D image twin** (ADR 025 decision 5's images, a species outside and one on the membrane)
       against its analytic run at voxel sizes `2h`, `h`, `h/2`, through membrane remeshes: the condition for lifting
       the image refusal.
     - **The surface transfer:** linear surface fields reproduced and totals kept on coinciding surfaces; the local
       correction's size logged and confined near the remeshed region; non-negative where the old field was.

   *Recommendation: yes.*

## Spike plan (what is measured first)

On a spike branch, not merged, the refill (1 (a)) out of process (1.1 (b)), `transfer_compartment` and the 3D
membrane identity wired into `_run_moving_partition` for 3D serial:

- **S1. The rotating sphere** at h = 0.15 and 0.1 to t = 2: remesh count, per-remesh cost (refill with the child's
  overhead, rebuild, transfer, solver rebuild separately), totals, the fresh mesh's smallest dihedral and volume, and
  whether the next tangle comes at a similar interval (no remesh loop without the 1° floor); the series of fresh
  smallest dihedrals across refills (decision 5).
- **S2. The membrane criteria on real skeletons:** the furrow front on a realized partition, analytic and **image**,
  no slide: membrane shape and size against time, the time each criterion fires, against when the tetrahedra tangle;
  how far an image skeleton's starting quality and edge spread sit from a CSG sphere's; and the relative factors of
  decision 5.
- **S3. Netgen on degraded skeletons:** more cases like the kink (folds, near-collapsed triangles, near-touching
  surfaces): which pre-check catches each; the child process turning an abort into a named stop.
- **S4. Scale:** the 3D image fixture (`tests/fixtures/simtask/image3d_SimID_274630052_0__0.simtask.xml`) or a
  synthetic segmented cell at about 500k tetrahedra: refill and transfer time, rank 0's peak memory.
- **S5 (before increment 2). The membrane remesher and its transfer:** (c1) and (c2) on the furrow's degraded
  membrane and an image membrane: the new surface's distance from the old, its triangles' quality and size, node
  counts, the enclosed volume **and the area** (`A_new / A_old`), and clearance from a nested membrane; and a first
  surface-supermesh transfer between the two, with decision 3 (b)'s measure, unprojected triangles and area bound
  settled and recorded as an amendment.

## Not decided here

- **The lattice rebuild (1 (b)).**
- **A tangential slide** to delay membrane remeshes (decision 4's conditions if built).
- **Running the image realization's Netgen out of process** (decision 1.1).
- **A 3D entropy corner rule** for normal-law fronts (ADR 026 is 2D), and curvature-dependent front laws.
- **Several moving membranes, topology changes** (division, fusion): stops.
- **A parallel remesh and transfer** (6 (c)), and patch remeshing (ADR 016, Not decided here).
- **MMG** for (c2) or as a volume adapter: licence and packaging unchecked against ADR 008.
- **Faster linear solves for the 3D partition** (CG + AMG, as the extension took in ADR 027's implementation).

## Review

An independent reviewer, who had not seen the author's conclusions, read the first draft (`2aaf634`) and its cited
sources (2026-12-11). It confirmed the Context's citations, the refill probe, decision 3 (a)'s soundness and the
t = 0.3 stop. Each finding was checked here before it was acted on.

| # | Severity | Finding | Done |
|---|---|---|---|
| 1 | major | Option 1 (a) never renews the moving membrane's triangles, so "past the point where the mesh degrades" overstates; ADR 016 decision 8 named this the 3D blocker. The furrow front degrades a sphere's triangles to quality 0.08 (h = 1) and 0.054 (h = 0.5) by t = 12, edge ratio 14.5 and 55, earlier at a finer h. | Confirmed: the reviewer's probe re-run, same numbers; a slide variant added, which does not hold them either (Context). Decision 1 compares (a), (b), (c) on renewal, exactness, cost and the users' need; recommends increment 1 = (a) with guards, increment 2 = (c) with a conservative surface transfer, required before the image refusal is lifted; Status says what each delivers. |
| 2 | major | Decision 5's membrane trigger is shape-only: an expanding sphere keeps its quality while its edges grow; the furrow's edge ratio reaches 14–55 first. | Agreed. A size criterion added (edges against `2h` and `h/4`, and the edge ratio against four times its as-built value). |
| 3 | major | The dihedral trigger's absolute 1° floor re-fires on a refill whose kept small triangles give it a sub-degree angle (the probe's 5.5e-9 tetrahedron): the 3M2 failure. | Agreed (`ale.py` 103–104, 140–143 *checked*). The partition's trigger is relative to the fresh mesh only; a tiny fresh angle is logged. |
| 4 | major | The slide's `snap_to_surface` projects onto the flat moved triangles: slid nodes land on chords, a convex membrane loses volume every move, the normal part enters `w_Γ`; where the slide sits relative to `2F − midpoint_of` is unsaid. | Confirmed (`remesh_3d.py` 351–367; the slide probe lost 1–3 % more volume by t = 12). The slide is no longer recommended (it does not hold the furrow, Context); decision 4 records both conditions for a later one: a smooth reconstruction with a volume-restoring correction, applied after the midpoint combination as `_front_move` does in 2D. |
| 5 | major | The probe's abort went through `MPI_Abort`; a forked child inherits MPI state and is unsafe with PETSc/Netgen/BLAS threads. Recommend a spawned subprocess importing only netgen and numpy, PMI removed, arrays by file; cost it; the image realization has the same risk. | Agreed. Decision 1.1 recommends exactly that; startup measured (0.12–0.13 s); the realization's risk noted, its move out of process left open. The kink's fold (cos −1.000) would also have been caught by `_MAX_FOLD_COS`. |
| 6 | major | Decision 8's "exact solution" is not: the 2D test is manufactured (inside and membrane only); uniform fields are not exact outside under material-at-rest with no-flux walls and show no rates. | Confirmed (`test_moving_partition_exact.py` 1–12; ADR 014 decision 3). A manufactured outside solution with zero normal derivative on the box specified, also as an `mms/` case; the furrow (which degrades the membrane) added to both increments' tests. |
| 7 | major | Decision 7 lifts the image refusal before the riskiest case is tested: image skeletons start worse than CSG spheres and (a) keeps them for good. | Agreed. Both refusals stay until increment 2 passes the furrow-type test on an image skeleton. |
| 8 | minor | The kink is not reproducible from `skel3d.py`; the rotating sphere is not exactly rigid under the midpoint rule; the Netgen messages mislead after a remesh; per-move gather and per-run remesh costs unstated. | All four done: the kink restored as the script's fourth argument and re-run (it aborts the same way; fold measured); the rotation's amplification `√(1 + θ⁴/4)` derived and a tolerance set; the messages reworded (1.1); the gather (about 100 kB per move) and the per-run cost (about 8 × 55 s plus rebuilds) estimated. |
| 9 | note | Decisions 2 and 3's exactness rests on Netgen adding no surface point, empirical in three probes, guarded by a named stop. | Agreed; said so in Context and decisions 2 and 3. |

No finding is disputed. One addition beyond the review: the slide probe shows that a fixed-connectivity slide cannot
follow a shrinking neck, which is why decision 1 recommends a membrane remesh, not a slide, as the renewal.

### Second round (2026-12-11): the staged revision (`90d4987`)

A second independent reviewer read the revision and its sources. It found the staging coherent and decision 1.1
and the volume trigger close to ready, and confirmed the 2D Robin form, ADR 014 decision 3's relative flux, that
VCell's refusal covers images only, `SOLVER-RELEASE.md`'s `TMPDIR` rules, the rotation's amplification and the box's
no-flux condition. Each finding was checked here before it was acted on; none is disputed.

| # | Severity | Finding | Done |
|---|---|---|---|
| 1 | major | The size criterion stops increment 1 four to six times earlier than the note said: the furrow at t = 2.4 (h = 1) and 1.3 (h = 0.5) by an edge past `2h`, an expanding sphere at `R/R₀ ≈ 1.46`. Say increment 1 carries near-rigid motion, and who gains. | Confirmed: `rev2_crit.py` re-run, same times. Status, Context and decision 1's table corrected; increment 1 named for 3D analytic models with species outside or on the membrane whose cell moves mostly rigidly (VCell refuses only images). |
| 2 | major | Make every size threshold relative to the as-built membrane: a label-route or image membrane has edges under `h/4` as built, so absolute thresholds fire at t = 0. | Agreed (the image edges *inferred* from SurfaceNets, not measured). Decision 5's shape and size tests are relative; S2 sets the factors; a test that an image membrane does not stop at t = 0. |
| 3 | major | The manufactured outside is not radial on a sphere: it needs a space-varying Robin coefficient, and the membrane's source a space-varying remainder; R₀ = 0.5, a = 0.2 hits the size stop near t = 1.2; call it a manufactured convergence test. | Agreed. `c_out(x, t) = (D ∂ₙu_out + (v·n) u_out) / u_out` with the outside normal's sign, the membrane's source carrying both exchanges and the remainder; the run ends at t = 0.5 (`R/R₀ = 1.2`), parametrized; renamed. |
| 4 | major | Increment 2's surface transfer: specify it or leave it to S5 explicitly — the measure (projection changes area by `O(h²κ)` everywhere), new triangles that project onto nothing, and (c1)'s volume restore changing the area, a remesh-induced dilution; how 2 (b)'s new-only slivers get values. | Decision 3 (b) lists the three questions and leaves them to S5, recorded as an amendment before increment 2's code; an area bound `|A_new/A_old − 1|` required and logged; S5 measures the area. Decision 2 (b): new-only nodes extrapolated from the nearest covered node with no mass, the lumped variant's extrapolated mass taken back (`take_back`, *checked*). |
| 5 | minor | (c1) is feasible only because `membrane_shape` excludes moving membranes on the box or at junctions; the `δ` margin near nested membranes stays open. | Said in (c1) and decision 1's table; the margin marked open. |
| 6 | minor | The runner has no scratch directory: use `tempfile` under `$TMPDIR`, amend `SOLVER-RELEASE.md` row 5's contract, broadcast before the distributing collective, `sys.executable`, startup measured on macOS only, the child in CI smoke (c) and (d). | Confirmed (no scratch directory in `runner.py`; row 5 and lines 32–35 read). All done in decision 1.1; `SOLVER-RELEASE.md` added to Would amend. |
| 7 | minor | Without the 1° floor the inversion guard remains, but the fresh smallest dihedral may drift down across refills, and the baseline with it. | Said in decision 5; S1 logs the series. |
| 8 | minor | Increment 1 cannot be the reference for the membrane transfer (it stops on those fronts); the references are the manufactured test, the single-domain furrow run and the coinciding-surface tests. | Agreed; decision 1's "Not (c) directly" corrected. |

## Amendment 1 (spikes S1–S5), proposed 2026-12-12

**Status:** accepted (Jim, 2026-12-12): A1–A7 as recommended — A1 (a′), the prepared membrane displacement carried across a pending remesh; A2 (a), the refill as realized, capped at maxh = 2h; A3, the relative membrane limits and the fresh-dihedral stop; A4 (a), the pre-check order; A5, memory re-measured after A2, blocked assembly only past a job budget; A6 (a′), local edge operations + volume restore, the planar surface supermesh, the global 1e-2 and local max|w/m − 1| > τ stops, τ set by the convergence test; A7, the measurement order. Increment 1 merged (#293), 2a merged (#302); **2b built 2026-12-15** (branch `feat/028-inc2b-membrane-remesh`; its implementation notes below). Reviewed once (its Review below). Asked for by Jim (2026-12-12): record what the spikes settled. Decisions 1–8
above stay as accepted; each decision below says which one it amends, and none takes effect until it is accepted.

**The evidence.** Branch `spike/028-3d-partition` at `d114fc0` (not for merge), from `main` at `bb220f0`: the spike
code in `src/vcell_fenics/backend/partition_remesh_3d.py` (the 3D skeleton, the pre-checks, the child launcher, the
refill, the membrane identity transfer), `src/vcell_fenics/backend/netgen_child.py` (the child), and small changes to
`runner._run_moving_partition` (`can_remesh = comm.size == 1`, the 3D route, timings), `moving_partition.degraded`
(decision 5's relative dihedral trigger) and `multi_compartment` (the solver build's time); scripts and models in
`spike/028/`; the spike's own write-up `spike/028/NOTE.md`; logs in `spike/028/out/`. Everything ran on macOS arm64,
serial unless stated. A number below cited "measured in spike S*n*" was read here in the log named, or, where no log
holds it, in `NOTE.md`'s section for that spike (said so each time); "*inferred*" marks reasoning; "*checked*" marks
source read for this amendment.

### What the spikes found, in one place

- **S1, the rotating sphere through increment 1** (`out/s1_h015.log`, `out/s1_h01.log`): it reached t = 2 at h = 0.15
  (9 remeshes) and h = 0.1 (8), where `main` tangles at t = 0.3. No remesh loop (one every 0.20–0.25), no tangle, totals
  to ≤ 1.1e-14 (compartments) and ≤ 4.3e-16 (membrane) at every remesh, 0 added surface points, and the fresh smallest
  dihedral stayed at 14.5–19.6° (h = 0.15) and 20.4–23.8° (h = 0.1) across refills. **But the radius drifted** (A1).
- **S2, the membrane criteria** (`spike/028/s2_criteria.py`; its tables are in `NOTE.md` § S2, not in a log; the CLI
  run on the furrow is `out/s2_furrow_h1.log`): image membranes start with edges at 0.21–0.24 h, so absolute
  thresholds fire at t = 0; relative factors do not (A3).
- **S3, Netgen on degraded skeletons** (`spike/028/s3_child.py`; `NOTE.md` § S3, no log): decision 1.1 (b) works; the
  pre-checks need an order and one fold rule (A4).
- **S4, scale** (`out/s4_h045.log`): a refill multiplies the CSG realization's tetrahedra 2.4× (A2); rank 0 peaks at
  4.3–4.5 GB from the transfer (A5).
- **S5, increment 2's membrane remesh and transfers** (`out/s5_sphere.log`, `out/s5_furrow_early.log`,
  `out/s5_furrow.log`, `out/s5_bulk.log`): (c2) over (c1); the surface transfer conserves to round-off; the area a
  remesh changes in the furrow's groove is the accuracy limit (A6).

### Decisions

**A1. The pending second half-move after a remesh: complete the midpoint rule.** *Amends decision 5* ("the pending
second half-move … unchanged") *and, for the partition, the forward-Euler pending half of ADR 027 decision 4.* (Decision
5 cites that rule as "ADR 027 decision 6"; it is decision 4, `027-*.md` 267–273, *checked*.)

- **What the log's radius is** (*checked* on the spike branch): `membrane_rxy_max`, the membrane's largest x–y radius,
  is computed in `remesh_partition_3d` (`partition_remesh_3d.py` 233–237) on the geometry as it stands at the remesh.
  The trigger for a pending remesh is checked after the stride's integration, before `D₂` is made
  (`multi_compartment.py` 1258–1273 on `main`), so at a pending remesh the reading is taken at the **midpoint**
  `x̃^{n+½}`, after the first half-move `D₁ = (Δt/2)F₁`, a forward-Euler half that inflates a rotation's radius by
  `θ²/8` (≈ +0.0014 at r = 0.5, θ = ωΔt = 0.15). At a non-pending remesh it is taken at a stride end.
- **Found (measured in spike S1, `out/s1_h015.log`, `out/s1_h01.log`).** Remeshes that left a pending half-move (the
  log's "the stride's second half-move follows on the new mesh"): 8 of 9 at h = 0.15, 4 of 8 at h = 0.1. At h = 0.1 the
  readings are 0.5015 (pending), 0.5031, 0.5046 (pending), 0.5076 (pending), 0.5106 (pending), 0.5121, 0.5123, 0.5124.
  With the midpoint readings corrected by −0.0014, every interval fits +0.0028–0.0030 per pending remesh and about
  1e-4 otherwise (*derived* here): e.g. 0.5031 (a stride end, after one pending remesh) + 0.0014 (the midpoint
  transient) ≈ 0.5046, the next, pending, reading. The last three readings are stride ends: **0.5124 at h = 0.1,
  +2.5 %**. At h = 0.15 the last reading, 0.5225 at t = 2, is a midpoint one (pending); the radius after it is about
  0.5225 − 0.0014 + 0.0028 ≈ 0.524, **about +4.8 %** (*inferred* from the same correction). Decision 8's assertion,
  radius within 1e-2 relative, **fails at both h**. (`NOTE.md` § S1 says it passes at h = 0.1 "by luck of the
  trigger"; +2.5 % says otherwise.)
- **Why** (*inferred*, matching the corrected steps; not confirmed by a corrected run). The pending half is made on the
  new mesh by forward Euler from the midpoint, `(Δt/2)·F(x̃^{n+½}, t^{n+½})` (`multi_compartment.py` 1199–1206,
  *checked*), so that stride is `(I + (Δt/2)A)²` for a rotation `A`, whose modulus is `≈ 1 + θ²/4`: +0.0028 at
  r = 0.5 per pending remesh, as measured. The midpoint rule's own error is `√(1 + θ⁴/4)` per stride (decision 8),
  about 6e-5. ADR 027 decision 4 calls the mismatch `O(Δt²)` "once"; with a remesh every four to five strides it
  recurs at a rate set by the remesh interval, a first-order error that accumulates.
- **What makes the fix possible in increment 1** (measured in spike S1: 0 added surface points at every remesh, the
  membrane matched by coordinate to 1.6e-16 per `NOTE.md` § S1). The membrane's nodes are the same before and after
  the refill, so anything the stride computed on the membrane's nodes (`membrane_velocity` and
  `membrane_mesh_velocity` live on the membrane's P1 vector space, `moving_partition.py` 421, 426, *checked*) is
  defined on the new membrane by node identity, the map decision 3 (a) already builds.
- **What the pending stride keeps, whichever option** (*checked*: every mesh move, the pending one included, goes
  through `carry`, which keeps each species' nodal moments through the move, `multi_compartment.py` 1017–1063). So the
  totals across the pending move are kept to the mass solve's tolerance whatever `D₂` is. What is not exact is the
  **consistency** of the stride (*inferred*): the species were integrated over the stride on the old mesh with
  `w = (D₁ + D₂,old)/Δt`, where `D₂,old` was prepared there; on the new mesh the move's interior is a fresh extension of the membrane's
  displacement, so `D₂,new ≠ D₂,old` away from the membrane even when the membrane part agrees, and the bulk field after
  the move differs from the one the integration assumed by a local `O(|D₂,new − D₂,old|)` term (the compartment
  volumes agree, since the membrane and box parts agree). On the membrane, carrying the prepared membrane displacement
  makes it exact.
- **Options.**
  - **(a) Carry `F₁`** with the pending move and re-evaluate: `prepare(…, midpoint_of=F₁, t_front=t^{n+½})`, i.e.
    `(Δt/2)(2F₂ − F₁)`. For a prescribed front, `F₂` re-evaluated at identical nodes and time equals the stride's;
    for a front that reads a species, `F₂` would read `mⁿ⁺¹` instead of the predictor's `m^{n+½}` (ADR 024 decision
    2 (b)): not the stride's move.
  - **(a′) Carry the prepared membrane displacement `D₂,Γ`** (equivalently the prepared `2F₂ − F₁` on the membrane) by
    node identity and make exactly that move on the membrane, the interior by the new mesh's extension. The membrane's
    move, `w_Γ` and the membrane species' stride are then exactly the ones integrated, for every front law; the bulk
    keeps the interior-extension residual above. Needs `prepare`/`advance` to accept a given membrane displacement.
  - **(b) Keep forward Euler and loosen decision 8's tolerance** to cover the drift: it hides a first-order error that
    grows with the number of remeshes, and finer h remeshes more.
  - **(c) Remesh only at stride boundaries:** when the second half-move cannot be made, undo the first and the
    stride's integration and redo the stride on the new mesh, as the single domain does (ADR 027 decision 4, last
    item). No pending half and no residual, any increment, but each remesh then repeats a stride's integration
    (measured in spike S4: 57.7 s a stride after the refill at 457k tetrahedra, `out/s4_h045.log`), and the state at
    `xⁿ` must be kept.
- *Recommendation: (a′)* in increment 1. In increment 2, where the membrane is renewed, `D₂,Γ` is interpolated onto the
  new vertices at their **closest points on the old membrane's triangles** (P1 barycentric there): A6's (c2) places
  them on the old triangles, but its volume-restoring normal offset (0.002–0.023 h, A6) then moves them off, so the
  interpolation is at the projection, not at the vertex; an `O(h²)` plus `O(offset)` change (*inferred*); forward
  Euler as a fallback only if that fails, logged. **Untested** (*inferred*). The test that would show it: S1's rotating
  sphere at h = 0.15 and 0.1, Δt = 0.05, to t = 2,
  - **the radius measured at stride ends and output times, never at a remesh** (a reading at a pending remesh is at
    the midpoint and shows the `+θ²/8` transient even when fixed): no step at the pending remeshes, and the drift by
    t = 2 at the no-remesh level `(√(1 + θ⁴/4))^{40} − 1 ≈ 2.5e-3` (decision 8), within a factor of two, against
    2.5 % and about 4.8 % now; decision 8's 1e-2 assertion then stands as written;
  - **each compartment's and the membrane's total across the pending move itself** (before and after `D₂` on the new
    mesh), not only across the transfer, which is all S1 compared: to the mass solve's tolerance; and the bulk residual
    measured as the difference between a stride completed on the new mesh and the same stride with no remesh (one
    stride, an unmoved-skeleton remesh forced at its midpoint).
  The same pending-half rule exists in 2D (`multi_compartment.py` 1258–1273 is dimension-free, *checked*) and the 2D
  remesh keeps its front's vertices too (ADR 016 decision 1), so the 2D partition has the same drift (*inferred*, not
  measured); (a′) applies there unchanged and the rotating-disk test (`test_moving_partition_remesh.py`) gains the
  same radius assertion, at stride ends.

**A2. The refill's size grading.** *Amends decision 1 (a)* (its table's "Nodes: as realized").

- **Found (measured in spike S4, `out/s4_h045.log`):** the furrow partition realized by the CSG route at h = 0.45 has
  188k tetrahedra; its first refill has 457k, 2.4× (1.8× at h = 1, `NOTE.md` § S4), and a stride costs 22.4 s before
  and 57.7 s after, 2.6×. The same shows in S1 and S2's logs: the rotating sphere 24,954 → 43.6k–48.0k at h = 0.1
  (`out/s1_h01.log`; 7,393 → 8.3k–8.6k at h = 0.15, `out/s1_h015.log`), the furrow 24,679 → 44,511 at h = 1
  (`out/s2_furrow_h1.log`). So S1's trigger behaviour (remesh interval, fresh dihedral series) was measured on refills
  finer than the realization, and must be re-measured after A2.
- **Why** (*checked* in the source, the effect *inferred*): the CSG route meshes the box surface at `maxh = h` and fills
  with `merged.GenerateVolumeMesh()`, **no `maxh`** (`realize.py` 1158, 1166), so Netgen grades the interior from the
  surface's own sizes; the label route (`realize.py` 1469) and the spike's child (`netgen_child.py` 34) fill with
  `maxh = h`, uniformly. Image partitions are realized by the label route, so for them "as realized" holds already
  (*inferred*; S4 measured only the CSG route).
- **Options.**
  - **(a) Fill as the realization did, with a cap:** the child is told which route realized the partition and calls
    `GenerateVolumeMesh(maxh = 2h)` for the CSG route (the realization passes none, `realize.py` 1166), `maxh = h` for
    the label route. The cap because, with none, the tetrahedra follow the skeleton's triangles, and the moving
    membrane's edges may grow to 2× as built before A3 stops the run, and deep in the outside compartment nothing
    bounds them (*inferred*). The cap's factor is a judgement for the measurement to confirm.
  - **(b) Grade from the skeleton:** restrict Netgen's local mesh size at each skeleton vertex to its mean incident edge
    length, with Netgen's grading toward the interior (the API, e.g. a local-h restriction on `netgen.meshing.Mesh`,
    is *not checked*). Same for both routes; image partitions would coarsen too.
  - **(c) Cap the count:** raise `maxh` until the refill has no more tetrahedra than the as-built mesh. Iterative,
    several Netgen fills per remesh.
  - **(d) Accept** and record the 2–2.6× cost.
- *Recommendation: (a)* in increment 1, (b) left as a measured follow-up for image partitions. **Measure:** the
  tetrahedra of an **unmoved remesh and of the first refill** against the as-built at h = 1 and 0.45 (target within
  1.2×; later refills legitimately differ as the front moves), the stride time after against before, and that the S1
  properties hold (no added surface point, totals to round-off, no remesh loop, the fresh
  dihedral series); a graded interior has larger tetrahedra beside the box, so decision 5's volume ratio is re-checked
  on the rotating sphere.

**A3. The membrane criteria's factors, and the dihedral baseline.** *Amends decision 5* (its "factors are set by S2").

- **Found (measured in spike S2; `NOTE.md` § S2, the furrow's ring velocity, no slide, Δt = 0.05, seven runs: CSG h = 1
  and 0.5, label route h = 1, image h = 1 at voxels 2, 1, 0.5, image h = 0.5).**
  - As built, image membranes have quality 0.23–0.31 and shortest edges 0.21–0.24 h (CSG: 0.90–0.91 and 0.56–0.68 h),
    so the absolute `h/4` test fires at t = 0 on every image membrane; no relative test does.
  - Longest edge past 2× its as-built: t = 4.55 / 2.25 (CSG h = 1 / 0.5), 5.4 (label), 5.25–9.1 (image h = 1), 2.5
    (image h = 0.5). Quality below 0.5× its as-built smallest: 3.45 / 2.2 (CSG), 11.8 (label), 5.7, 10.9, never
    (image h = 1, voxels 1, 0.5, 2), 5.65 (image h = 0.5). Shortest below 0.5×: 11.3 / 7.75 (CSG), 11.5 (image
    h = 0.5), never otherwise. The edge-ratio test at 2× fired with or after the longest-edge test in six of the seven
    runs; on CSG h = 1 it fired before it (4.05 against 4.55), but after the quality test (3.45); it was never first
    of the three. At 4× it fired later still or never.
  - **With all three recommended criteria, the first to fire is** (*derived* from S2's table): CSG h = 1 at **t = 3.45**
    and CSG h = 0.5 at **t = 2.2**, both by the quality test; image h = 1 (voxel 1) at 5.5 and image h = 0.5 at 2.5,
    by the longest edge. `NOTE.md` § S2's "the furrow stops at t = 4.55 (h = 1) and 2.25 (h = 0.5)" counts the edge
    tests only. Either way later than the absolute `2h` test: the accepted Context's 2.4 and 1.3 (the second reviewer's
    probe), 2.4 and 1.25 in S2's table.
  - The fold test fires first of all (cos < 0.5 by t = 0.45–0.9): the groove creases the membrane early; as a trigger
    it would stop every furrow at once. As a pre-check it refused the furrow's skeleton by name at t = 6.65, after three
    volume-ratio remeshes (measured in spike S2, `out/s2_furrow_h1.log`; no tangle, no Netgen abort).
  - **The fresh dihedral on a degrading front** (measured in spike S2, `out/s2_furrow_h1.log`): the three refills'
    fresh smallest dihedrals 20.7°, 12.2°, 3.6° (t = 0.85, 2.15, 4.0, h = 1), against 14.5–23.8° throughout S1's rigid
    rotation. With decision 5's relative trigger (a quarter of the fresh), a 3.6° fresh mesh re-triggers at 0.9°.
- **Options for the factors:** (a) longest > 2×, shortest < 0.5×, quality < 0.5× its as-built smallest with an absolute
  floor of 0.1, the edge-ratio test dropped; (b) the same with the longest at 1.46× (the first draft's `2h` on the CSG
  sphere): stops at 2.85 / 1.4 (CSG), earlier than needed; (c) keep the edge-ratio test as well: it was never the first of the three to fire.
- **Options for the dihedral baseline:** (a) as accepted, no floor, the fresh value logged; (b) a named stop when a
  refill's fresh smallest dihedral falls below a fraction (a quarter) of the **as-realized** mesh's fresh smallest
  dihedral ("the refilled mesh is already poor at t = …: the moving membrane has degraded"), relative so that a
  realization with small angles of its own does not stop at once. The as-realized value is measured and logged at
  the run's start: it comes from a different mesher route (the CSG or label realization, not the refill) and was not
  logged for the furrow; (c) an absolute floor on the fresh value (the 1° that
  decision 5 removed for the reason it gives).
- *Recommendation: factors (a); dihedral baseline (b).* Factors (a) let an image membrane run and stop the CSG furrow
  at 3.45 (h = 1) and 2.2 (h = 0.5), before the furrow's third refill (t = 4.0, h = 1) whose fresh angle was 3.6°; so
  on the furrow (b) would not fire, and it exists for fronts the membrane tests miss. (b) is a judgement: the quarter
  is untested on any front other than the furrow, where it would have fired at the 4.0 refill (3.6 < 0.25 × 20.7, taking
  the first refill's 20.7° for the as-realized value, which the log does not record: *inferred*). In increment 2 the
  same condition triggers a membrane remesh instead of stopping. The 0.1 absolute quality floor sits close to an image
  membrane's 0.5× (0.11–0.15): kept as the floor below which no fill is attempted, as decision 5 says.

**A4. The pre-checks' order and the fold rule.** *Amends decision 1.1* (the pre-checks of (a), kept by (b)).

- **Found (measured in spike S3; `NOTE.md` § S3, h = 0.1, the child forced past the pre-checks in each case):**

  | Case | Orientation (divergence) | Collapsed | Fold (cos) | The child, forced |
  |---|---|---|---|---|
  | unmoved | pass | pass | pass | filled, 43.5k tets, 1.9 s |
  | kink (114 inverted) | **fires** | pass | **fires** (−1.000) | signal 6 or 11, "more elements on face"; named stop, parent alive |
  | twist 3.0 (873 inverted) | **fires** | pass | pass (−0.258) | **filled**: a mesh of an inconsistent partition |
  | one membrane triangle collapsed | pass | **fires** | — | exit 2, "boundary mesh is overlapping"; named stop |
  | needle triangle (area 5e-9) | pass | pass | pass | filled |
  | membrane cap within 0.01 of the box (104 inverted) | **fires** | pass | **fires** (−0.994) | signal 10; named stop |

  - The orientation check (each region's oriented boundary encloses exactly its cells' volume, divergence theorem;
    `partition_remesh_3d.py` 84–100 on the spike branch, *checked*) fires on every case with inverted cells, including
    twist 3.0, which the fold check misses and Netgen fills anyway.
  - The fold check must treat a surface's `(a, b)` and `(b, a)` triangles as one surface with **one orientation**
    (`partition_remesh_3d.py` 112–125); checked as two groups, a first version reported cos −0.25 for the kink
    instead of −1.000.
  - The child: the signal varies between runs (6, 10, 11); every abort became a named stop with Netgen's last lines.
    Under `mpiexec -n 2` (rank 0 spawns, rank 1 waits on the broadcast) both ranks stayed alive with the outcome and
    exited 0; with `TMPDIR` a fresh directory it worked and the temporary directory was removed. Startup 0.16–0.21 s a
    remesh (`netgen.meshing` import 0.062–0.067 s in S3, 0.063–0.070 s in spike S1's `out/s1_h01.log`, its `child_import`), array
    I/O 2 ms at 45k tetrahedra, 7 ms at 457k (`out/s4_h045.log`).
- **Options:** (a) orientation, collapsed, fold, in that order, the fold with one orientation per surface, each a named
  stop before the child; (b) the fold check alone, as decision 1.1 (a) and the probe suggested: misses twist 3.0, whose
  refill is silently wrong; (c) no pre-checks, the child alone: twist 3.0 again, and a needless Netgen run per failure.
- *Recommendation: (a).* Decision 1.1 (b) itself is confirmed as written (macOS only; the Apptainer `--containall`
  smoke tests of decision 8 remain to run). The needle case shows the collapsed test's `1e-8 h²` area bound lets a
  near-degenerate triangle through and Netgen filled it; no change proposed, one case.

**A5. Rank 0's memory and the cost per remesh.** *Amends decision 6* (the gather to rank 0) *and the Context's cost
estimates.*

- **Found (measured in spike S4, `out/s4_h045.log`, serial):** rank 0's peak RSS 1.31 GB before the transfer, **4.29 GB
  after it**, 4.48 GB at the end, at 188k → 457k tetrahedra (the child 0.75 GB). Per remesh about 39 s: refill 23.3 s
  (Netgen 20.1 s, 44 µs a tetrahedron), transfer 10.9 s, solver rebuild 4.7 s; skeleton and pre-checks 0.08 s, tagging
  and submeshes 1.3 s. At about 45k tetrahedra (measured in spike S1, `out/s1_h01.log`) the solver rebuild is the
  largest single item, 2.9–3.5 s, against the child's 1.7–2.5 s and the transfer's 1.8–2.4 s.
- **Where the memory goes** (*checked* in `core/supermesh.py` 84–131, 193–232; the attribution *inferred*): the kernel
  holds every candidate pair from libsupermesh's tree search at once, appends 16 COO triplets (24 bytes each) per
  intersecting pair, then Python copies the three arrays and builds a CSR matrix from them, so the triplets exist two
  to three times over. Not profiled.
- **Options.**
  - **(a) A size limit:** refuse by name above a gathered size, as `_MAX_IMAGE_TETS` does for realization.
  - **(b) A memory guard:** estimate the transfer's peak from the tetrahedron counts (about 6.5 kB per new
    tetrahedron here, (4.29 − 1.31) GB / 457k, *inferred* from one point) and stop by name before starting if it exceeds the memory available.
  - **(c) Reduce the transfer's memory:** call the kernel on blocks of new cells and sum the partial CSR matrices, or
    accumulate per new cell; the result is identical.
  - **(d) Accept** and record it.
- *Recommendation: re-measure the peak after A2, then decide (c); then (a)* with the limit set from the re-measured
  peak. At 6.5 kB per new tetrahedron the transfer adds about 0.3–0.7 GB at 45k–100k tetrahedra, and A2 should cut
  the 457k case by about 2.4× (*inferred*). (c) is needed before increment 1 ships if the re-measured peak at the
  largest size decision 8 records (about 500k tetrahedra) exceeds a job-memory budget stated with it; the budget is not
  set here (VCell's per-job memory request for this solver is unchecked). If it is needed, blocked assembly over new
  cells is the first fix (`core/supermesh.py` 88–130, 225–231, *checked*): local to that file, the result identical,
  and it also serves the 2D partition and `Transfer3D`; (b) needs a reliable memory figure inside a
  Slurm or Apptainer job, which is unchecked. The solver rebuild is left as measured; it does not dominate at scale
  (4.7 s of 39 s at 457k). Per run, the furrow's eight remeshes at that size are about 5 minutes (*extrapolated* in
  `NOTE.md` § S4), against the Context's 8 minutes.

**A6. Increment 2's membrane remesh and its transfers.** *Decides decision 1 (c)'s choice between (c1) and (c2) and
decision 3 (b)'s three open questions, which decision 1 and the spike plan's S5 left to this amendment; amends decision
2 (b) with its measurement.*

- **The remesher (measured in spike S5, `out/s5_furrow.log`, `out/s5_furrow_early.log`):**
  - **(c1), the single-domain lattice pipeline:** keeps the enclosed volume to round-off (≤ 3e-14), but 5–6× the
    vertices of unadapted (c2) (2.4× adapted), edges down to 0.01–0.11 h, quality down to 0.033 (image h = 0.5,
    t = 2.5), old-to-new distance 0.38–0.69 h, and its conservative transfer goes negative (min −0.45 to −1.26 for a
    positive field).
  - **(c2), local operations** (`spike/028/isoremesh.py`, after Botsch & Kobbelt 2004: split above 4/3 L, collapse
    below 4/5 L with the link condition, valence flips, tangential smoothing, each vertex placed on the old triangles
    by closest point; optionally sized by curvature, `L(p) = clip(√(8ε/κ), L/4, L)`, the chord whose sagitta is ε):
    quality 0.55–0.72 unadapted, 0.33–0.42 adapted; old-to-new distance 0.40–0.80 h unadapted, 0.12–0.20 h adapted;
    volume change −0.06 % to −1.4 % before the restore.
  - **MMG is not on conda-forge** (`pixi search '*mmg*'`: only unrelated packages; `NOTE.md` § S5), so (c2) is new code
    either way.
  - **A Phong lift** of the new vertices (Boubekeur & Alexa 2008) cut the area loss 4.5–8× at h = 0.5 unadapted, but
    with adaptation it folded (cos −1.000, quality 0.016, 111 nodes uncovered; `NOTE.md` § S5). Not robust.
- **The surface transfer (measured in spike S5, `out/s5_sphere.log`; `spike/028/surface_transfer.py`):** per old
  triangle, the new triangles near it (normals agreeing, within h of its plane) projected orthogonally into its plane;
  all blocks laid side by side and intersected by **one** call of libsupermesh's planar kernel
  (`core.supermesh.mixed_mass_matrix`, d = 2); each old node's share `∫ φ_i dA_old` of each old triangle distributed
  whole over that triangle's pieces (an old triangle nothing covers sends its share to the nearest new node). So
  `Σ_j B_ji = ∫ φ_i dA_old` and the total is kept with no other correction.
  - Totals kept to ≤ 6e-16 in every transfer measured: sphere, ellipsoid, furrow CSG and image, folded necks included.
  - Second order on smooth surfaces: L2 error 2.50e-2, 6.83e-3, 1.58e-3, 4.13e-4 at h = 0.2 … 0.025 on the unit sphere,
    1.15–1.21× the interpolant's (4.13e-4 / 3.60e-4 at h = 0.025); on the ellipsoid (1, 0.7, 0.5) 1.6–1.7×. `A_new/A_old − 1` and a constant's spread
    are `O(h²)` (+9.9e-4 at h = 0.2 to +1.5e-5 at 0.025).
  - **This settles decision 3 (b)'s first two questions:** the measure is the old triangle's own plane, with no
    separate local correction needed for the total; a new triangle that projects onto no old one takes a value through
    the lumped variant's nearest-node rule, with no mass.
- **Decision 3 (b)'s third question, the remesh-induced dilution, is bounded, not removed** (measured in spike S5,
  `out/s5_furrow.log`, `out/s5_furrow_early.log`). In the furrow's groove (0.5 wide, narrower than h at h ≥ 0.5,
  creased beyond 60° from t ≈ 0.5) every new triangulation changes the area: unadapted (c2) −1.1 % to −2.6 % at h = 0.5
  and −4.6 % to −6.5 % at h = 1; adapted (c2) at ε = 0.025 h −0.59 % (CSG, t = 1.4) and −0.78 % (image, t = 1.6), −0.51 %
  and −0.63 % after the volume restore (`out/s5_furrow_early.log`), and −0.52 %, −0.35 % at ε = 0.01 h and 0.003 h
  (`NOTE.md` § S5's table, no log); (c1) −3.4 % to +0.15 %. A conservative transfer turns that into a local density
  change (a constant field becomes 0.67–2.23 unadapted, 0.79–1.58 adapted; L2 2.2–15 %); a density-keeping (consistent)
  transfer is accurate (L2 2.2e-3 to 1.2e-2) and changes the total by about the area change (0.6–6.3 % logged).
  - **Restoring the area** by a uniform normal offset changes the enclosed volume by +0.8 % to +10 % (offsets
    0.03–0.18 h): rejected. **Restoring the volume** (offsets 0.002–0.023 h) moves the area by 0.05–0.8 % toward the
    old.
  - **The global ratio hides the local effect:** adapted image (c2) at h = 0.5 changed the area by only −0.78 %, yet a
    constant field went to [0.79, 1.58] and `w_j/m_j` reached 1.30 (`out/s5_furrow_early.log`; adapted CSG: 1.23,
    [0.92, 1.38]; unadapted at h = 0.5: 1.29–1.66, `out/s5_furrow_early.log`, `out/s5_furrow.log`). The groove's local area change averages out in `A_new/A_old`.
  - (`NOTE.md`'s draft amendment gives the adapted range as −0.35 % to −0.93 %; −0.93 % is in no log or table found
    here, so this amendment uses the logged values.)
- **The per-compartment sliver transfer** (decision 2 (b); measured in spike S5, `out/s5_bulk.log`, CSG h = 1, the
  membrane moved to t = 2 and remeshed by adapted (c2), both partitions refilled, `Transfer3D` per compartment): totals
  0 to 7.4e-16 relative (uncorrected −6.9e-3 to +4.3e-3); the local correction taken in 5 of 6 fields, the layer
  factor once (outside, a Gaussian); region volumes −0.42 % inside, +0.036 % outside; no uncovered new node; no mass
  crosses the membrane. Accuracy at h = 1 is poor (a linear field 3.3e-2 inside, the lumped variant 0.17–0.27 on the
  Gaussian and near-zero fields): a few thousand inside tetrahedra, not a verdict.
- **Options for the remesher:** (a) (c2), adapted, then the enclosed volume restored by a uniform normal offset;
  (b) (c1); (c) (c2) with a Phong lift; (d) MMG's `mmgs`, built and packaged here.
- **Options for the area:** (a) log `A_new/A_old` and the range of `w_j/m_j` at every membrane remesh, and stop by
  name if `|A_new/A_old − 1| > 1e-2`: misses the concentrating cases above; (a′) the same, and also stop by name if
  the local quantity `max_j |w_j/m_j − 1|` (the local area ratio a conservative transfer turns into a density change,
  equivalently a constant field's image) exceeds a bound `τ`; (b) restore the area (rejected above: volume); (c) switch
  to the consistent transfer where the area changed (accurate, not conservative); (d) no bound.
- *Recommendation: remesher (a), area (a′), the transfer as measured, and decision 2 (b) as written.* Adapted (c2) is
  the only option that is close to the old surface, has good triangles, leaves no node uncovered and keeps a positive
  field positive; (c1)'s volume exactness does not pay for its triangles. The global 1e-2 bound is a judgement that the
  logged adapted cases pass (−0.51 % to −0.78 %) and unadapted ones at h = 0.5 and every case at h = 1 fail. **`τ` is
  not set here:** every furrow remesh measured at h = 0.5 has `max |w_j/m_j − 1|` of 0.23–0.66 (0.23–0.30 adapted), against ≤ 3e-3 on the
  smooth sphere at h = 0.2 (`out/s5_sphere.log`), so any `τ` that bounds the concentration would stop the furrow at its
  first membrane remesh at h = 0.5; `τ` comes from the convergence test below, before increment 2's code.
  - **The convergence test (an S5 follow-up, before increment 2's code):** one front state (the CSG furrow membrane
    realized at h, moved to t = 1.4 and to t = 4), remeshed by adapted (c2) at the same h, for h = 0.5, 0.25, 0.125;
    measured per remesh: `max |c_const − 1|` (a constant field's image under the conservative transfer),
    `max |w_j/m_j − 1|`, `A_new/A_old − 1`, and the L2 error of the smooth field `2 + 0.2x + sin(y/2)cos(0.4z)` for
    the conservative and consistent variants. **Expected** (*inferred*): once h resolves the groove (0.5 wide: two
    cells at h = 0.25), the local quantities fall as on the smooth sphere, about 4× per halving (`O(h²)`); if they
    stay `O(1)`, the crease itself concentrates at every remesh whatever h, and option (c) near creases, or another
    remedy, is needed. The groove narrows as the furrow pinches, so the later state may need a finer h than the earlier.
  - **Consequence for decision 8's increment-2 test:** adapted (c2) was measured only at t = 1.4 (CSG) and 1.6 (image)
    at h = 0.5, and not at h = 1; unadapted (c2) already fails the global bound at h = 0.5 (−1.1 % to −2.6 %) and h = 1.
    Which h, if any, carries the furrow to t = 12 under these bounds is unknown; the convergence test decides the
    test's h, and "h and h/2" may have to be 0.25 and 0.125 (*inferred*).

**A7. What remains unknown, and what increment 1 measures first.** *Amends the Spike plan (it is done) and decision 8
(what increment 1 adds to its tests).*

- **Increment 1 measures first, before its other tests:**
  1. **The radius drift with A1** on the rotating sphere, at stride ends, and the totals across the pending move
     itself and the bulk residual of a pending stride (A1's test).
  2. **The grading** (A2's measurements), then S1's trigger behaviour re-measured on graded refills.
  3. **Rank 0's memory** after A2 (and A5 (c) if needed), at about 500k tetrahedra, with the per-remesh times, recorded in the tracker as
     decision 8 already requires.
  4. **The MPI solver loop:** the spike ran the refill's child under `mpiexec -n 2` (S3) but never the solver loop with
     a remesh under MPI; decision 6 (b)'s gather, `_mesh_on_rank0`'s distribution and the gathered transfer are
     untested in 3D.
  5. **Nested-membrane clearance:** no spike case had a static membrane inside the moving one; decision 4's contact stop
     and decision 8's nested-compartment test are untested, and S5 did not measure clearance from a nested membrane
     (its plan asked for it).
- **Productionising (c2)** (increment 2): the spike's remesher is pure Python, sequential and untuned (0.1–24 s, 24 s at
  14k vertices; `NOTE.md` § S5). Production needs robust collapse and flip rules (normal and fold checks per
  operation), near-contact handling (a remesh must not move the membrane within the contact stop's `δ` of a nested
  membrane or the box), vectorized or compiled inner loops, rank 0 under MPI, and its own tests (closed, consistently
  oriented output, `membrane_shape` passing, the area bound). A code-size estimate is not made here.
- **Also unknown:** the Apptainer `--containall` behaviour of the child (decision 8's smoke tests); image skeletons
  through the full loop (S2 measured only their criteria, without the bulk mesh); a 3D normal-law front (out of scope,
  decision 7).
- *Recommendation: yes,* these five measurements first, in that order, each recorded in the tracker before the next
  part of increment 1 is built on it.

### What this amendment would change, if accepted

- Decision 5: the pending half-move completed by the stride's own prepared membrane displacement (A1 (a′)); the membrane criteria's factors (A3); the
  fresh-dihedral named stop (A3 (b)).
- Decision 1 (a): the refill fills as the realization did, capped at `maxh = 2h` (A2). Decision 1.1: the pre-checks' order and fold rule (A4).
- Decision 6: the transfer's peak re-measured after A2, reduced if over a stated budget, and a size limit (A5).
- Decisions 1 (c), 2 (b), 3 (b): increment 2's remesher, transfer, global and local area bounds, and the convergence test that sets the local one (A6).
- Decision 8: A1's radius test (at stride ends) and pending-move totals; A6's furrow test at the h the convergence test
  sets; A7's measurements first.
- The accepted Context's "the 3D furrow at about t = 2.4 of 12 at h = 1 and t = 1.3 at h = 0.5" (Status and decision 1's
  table) becomes 3.45 and 2.2 with A3's factors.

### Review

An independent reviewer, who had not seen the author's conclusions, read the first version of this amendment
(`4f9962e`), `spike/028/NOTE.md`, the logs and the spike code (2026-12-12). It verified nearly every number against the
logs and the source. Each finding was checked here before it was acted on.

| # | Severity | Finding | Done |
|---|---|---|---|
| 1 | major | A1's "not one to one" caveat is a logging artefact: `membrane_rxy_max` is read at the remesh, which for a pending remesh is the midpoint, inflated by `θ²/8` (≈ +0.0014); corrected, every interval fits +0.0028–0.0030 per pending remesh; h = 0.15's 0.5225 is a midpoint reading too. The test must read the radius at stride ends. | Confirmed (`partition_remesh_3d.py` 233–237 on the spike branch; the trigger after the integration, `multi_compartment.py` 1258–1273; the readings re-derived, e.g. 0.5031 + 0.0014 ≈ 0.5046). Caveat removed; h = 0.15's drift now about +4.8 % after the correction (*inferred*); A1's test reads the radius at stride ends and outputs only. |
| 2 | major | A1 (a) does not make the pending stride exact: the species were integrated with `w = (D₁ + D₂,old)/Δt`; `D₂,new`'s interior is a fresh extension, so bulk totals across the pending move are not exact; a species-reading front's re-evaluated `F₂` reads `mⁿ⁺¹`, not the predictor. Carry the prepared `D₂,Γ` instead; measure totals across the pending move. | Partly disputed, partly adopted. **Totals are kept:** every move goes through `carry`, which keeps each species' nodal moments (`multi_compartment.py` 1017–1063, *checked*), so the residual is a local consistency error, not a total; A1 says so. The predictor point is right: (a′) carrying `D₂,Γ` by identity added and recommended. A1's test and A7 measure the totals across the pending move and the bulk residual of one forced pending stride. |
| 3 | major | A6's global area stop misses the concentrating cases: adapted image (c2) at h = 0.5 changes the area −0.78 % yet a constant goes to [0.79, 1.58], `w/m` to 1.30. Bound the local quantity; make the convergence question a test with an expected rate; "start at h = 0.5" rests on t = 1.4/1.6 only. | Confirmed (`out/s5_furrow_early.log`). Option (a′) adds a stop on `max |w_j/m_j − 1| > τ`, recommended, with `τ` set by a specified convergence test (h = 0.5, 0.25, 0.125, one front state at t = 1.4 and 4, expected `O(h²)` once the groove is resolved); "start at h = 0.5" replaced by "the convergence test decides the h". Noted that every measured furrow remesh at h = 0.5 has `max |w/m − 1|` 0.23–0.66. |
| 4 | minor–major | A2 (a) with no `maxh` lets tetrahedra grow without bound beside a stretched membrane and deep outside; cap it (e.g. 2h). Define the 1.2× target on an unmoved remesh or the first refill. S1 and S2's refills are also ~2× (24,954 → 43.6k–48k; 24,679 → 44,511), so S1's trigger behaviour must be re-measured after A2. | Confirmed (`realize.py` 1166; the logs' cell counts; at h = 0.15 the ratio is only 1.1–1.2×). A2 (a) now caps at `maxh = 2h`; the target defined on an unmoved remesh and the first refill; the re-measurement added to A2 and A7. |
| 5 | minor | A3 (b): log the as-realized fresh dihedral (another mesher route; not logged for the furrow). "The edge ratio at 2× fired with or after the longest edge in all seven runs" is false for CSG h = 1 (4.05 against 4.55). | Confirmed against `NOTE.md` § S2's table. Both fixed: the as-realized value measured and logged at the start; the edge ratio fired before the longest edge on CSG h = 1, but after the quality test, so never first. |
| 6 | minor | A5: make (c) conditional on the peak re-measured after A2 against a stated job-memory budget (about 6.5 kB per new tetrahedron, 0.3–0.7 GB at 45k–100k; A2 cuts the 457k by about 2.4×); blocked assembly stays the right first fix. | Agreed ((4.29 − 1.31) GB / 457k = 6.5 kB). A5 recommends re-measuring after A2, then (c) if the peak at about 500k exceeds a budget stated with it; the budget is left unset (VCell's job memory request unchecked). |
| 7 | minor | Numbers: unadapted constant range 0.67–2.23; the sphere's error 1.15–1.21× the interpolant; `child_import` 0.063–0.070 s; the absolute-`2h` time at h = 0.5 is 1.25 in S2's table; increment 2's interpolation "on the old triangles" fails after the volume offset. | All confirmed in the logs and fixed; the interpolation is at the closest points on the old triangles. |

### References for Amendment 1

- **The spike** (branch `spike/028-3d-partition`, `d114fc0`, not for merge): `spike/028/NOTE.md` (*read*), `spike/028/out/`
  (all eight logs *read*), `src/vcell_fenics/backend/partition_remesh_3d.py`, `netgen_child.py` and the spike's diffs to
  `runner.py`, `moving_partition.py`, `multi_compartment.py` (*read*), `spike/028/isoremesh.py`,
  `surface_transfer.py`, `s2_criteria.py` (headers *read*).
- **This repository** at `6d23452`: `backend/multi_compartment.py` 1199–1273, `backend/moving_partition.py` 421,
  583–698, `backend/realize.py` 1158, 1166, 1469, `core/supermesh.py` 84–131, 193–232, `runner.py` 1180, 1218; ADR 027
  decision 4 (*all checked*).
- **[Botsch & Kobbelt 2004]** Botsch M, Kobbelt L. A remeshing approach to multiresolution modeling. *Proc.
  Eurographics/ACM SIGGRAPH Symposium on Geometry Processing (SGP '04)*, 185–192 (2004). doi:10.1145/1057432.1057457.
  - *Not read; cited from memory* (as the spike's `isoremesh.py` docstring also says); details unverified.
  - *Use:* the split/collapse/flip/smooth scheme of A6's (c2).
- **[Boubekeur & Alexa 2008]** Boubekeur T, Alexa M. Phong tessellation. *ACM Trans. Graph.* 27(5):141 (2008).
  doi:10.1145/1409060.1409094.
  - *Not read; cited from memory;* details unverified.
  - *Use:* the Phong lift A6 measured and rejected.
- **[Farrell & Maddison 2011]**, **[Jiao & Heath 2004]**, **[Schöberl 1997]**: as in the References below, for the
  planar supermesh kernel, the common-refinement surface transfer and the refill.

## Implementation notes (increment 1, 2026-12-12)

Increment 1 is built as decisions 1–8 and A1–A5 say, with these deviations and choices the note left open (each the
most conservative reading; the measurements are in the tracker's progress log):

- **Decision 2 (a), the bulk transfer:** `transfer_compartment`'s rule (the consistent projection, the lumped
  variant for a non-negative field it would make negative, the `1e-12` total check), run through
  `core.supermesh_transfer_3d.Transfer3D` for its rank-0 gather and scatter, built with `correction=False` and
  applied with `conserve=False`: no sliver correction, since the compartments do not change (a new keyword; the
  single-domain path is unchanged).
- **Decision 6 (b), the gather:** every rank sends its owned part of the **whole parent** (nodes by input index,
  cells, regions) to rank 0, which extracts the skeleton there, rather than each rank sending its skeleton
  triangles: the same skeleton in a canonical order whatever the partition, at the cost of gathering the
  tetrahedra (bounded by `_MAX_IMAGE_TETS`). **The 2D partition stays serial:** its skeleton, its compartment and
  membrane transfers read local arrays only, and lifting them is not part of this increment.
- **The kept skeleton's coordinates** are given back bit for bit after the refill (a guard; the child's round trip
  was measured exact).
- **Decision 4 (b), the 3D contact stop:** a self-gap partner is a vertex along the normal (either way) whose own
  normal points back (cosines 0.8, as `local_thickness`), the gap measured exactly to the partner's incident
  triangles; to another membrane, vertex to triangle both ways (an edge–edge closest pair is not searched). `g₀` and
  `δ` are measured on the realized partition and kept across remeshes, as the membrane baseline is.
- **A3, the quality floor:** the stop fires below `max(0.5 × q_built, 0.1)`.
- **A1 (a′)** is applied to the prescribed front (2D and 3D). A moving cell's pending half-move (ADR 024) is
  unchanged (forward Euler from a fresh solve).
- **A5:** the re-measured peak exceeded 2 GB at 137k tetrahedra (2.76 GB, the transfer adding 1.36 GB), so the
  supermesh kernel now assembles blocks of 16,384 new cells and sums the partial matrices (`core.supermesh.
  BLOCK_CELLS`): 1.82 GB there. No memory guard (A5 (b)).
- **Decision 8's manufactured test** is a test only (`tests/test_moving_partition_3d.py`): the `mms/` harnesses have
  no moving-partition runner. Its outside field's rate (1.27 at h 0.2 → 0.1) is explained by the third-level study
  below.

**Code review (2026-12-13).** An independent reviewer read increment 1's code and found no blocking defect (A1, the
transfers, the blocked assembly, the MPI collectives and the region tagging checked sound). Its findings, and what
was done:
1. The skeleton check compared triangles only: it now compares each triangle with its unordered region pair, so a
   refill that swapped two domains is `SkeletonChanged`, not a later `RemeshLostMass` (tested).
2. The orientation check's triple products were taken about the origin: now about the skeleton's lowest corner, so a
   box far from the origin does not lose its volume to cancellation (tested at a shift of 1e6).
3. A pending move's unmatched node raised a bare `RuntimeError`: now `PendingMoveLost`, a `MeshQualityError`, so the
   runner reports "the moving partition failed".
4. The child's 3600 s timeout is a parameter of `remesh_partition_3d` (default unchanged); the docstring says the
   other ranks wait in the broadcast meanwhile.
5. Collect the blocks' COO triplets and convert once: not done; holding every block's triplets until the end would
   give back part of A5's saving, and the blocked sum is tested equal to the unblocked matrix.
6. Tests tightened: ρ across the forced pending stride below 1e-10 (measured 1.1e-12); two ranks against one below
   1e-9 (measured ≤ 1.2e-11); the manufactured rates of u and ρ above 1.8.

**The third level of the manufactured test (2026-12-13, measured; scratch scripts, not committed).**
- At h = 0.2 / 0.1 / 0.05 (strides 4 / 16 / 16), with the forced remesh: u 9.84e-2 / 2.04e-2 / 5.80e-3 (rates 2.27,
  1.82); w 2.90e-2 / 1.21e-2 / 3.97e-3 (1.27, 1.61); ρ (max) 2.02e-2 / 5.05e-3 / 5.03e-3 (2.00, 0.01).
  - 64 strides at h = 0.1 changed none of them by more than 4 %.
- **w is the meshes', not the solver's.** The realized CSG meshes are graded with no `maxh`: the outside's longest edge
  is 0.54, 0.41, 0.21. w's own P1 interpolant converges at only 1.39 and 1.56 on them, against 1.64 and 1.93 on
  uniformly refined meshes. The solver's w stays 1.3–1.45 times the interpolant.
  - The remesh adds 2–5 % to w's error; a run with no remesh has the same error.
- **ρ's stall is the discrete normal, a pre-existing limitation, not increment 1's.**
  - The front was `a * geom.normal`. Moving the nodes by `BoundaryNormal` (the area-weighted facet normal, normalized
    at each node) makes each node's dilution rate wrong by O(1) relative: largest 0.44, 0.09, 0.34 on the realized
    meshes, 0.11–0.14 on icospheres, not falling with h.
  - ρ's error correlates −0.93 to −0.96 with that per-node error from the first strides.
  - With the smooth field a·x/|x| evaluated at the nodes, the per-node rate is exact (6e-7, the Δt alone). ρ then
    converges at 2 (two strides: 6.9e-4 / 2.35e-4 / 5.5e-5; t = 0.5: 1.21e-2 / 3.07e-3).
  - This is evolving-surface FEM's condition (Dziuk–Elliott): nodes moved by the smooth velocity sampled at the nodes.
  - The code is on `main` (`boundary_normal.py`, 5382f47; the moment carry, ADR 015).

**Decisions after that study (Jim, 2026-12-13, "as recommended").**
- **(b) Static compartments are kept.**
  - A remesh refills a compartment if and only if a moving surface bounds it (`partition_remesh_3d.refilled_regions`,
    written for any number of moving membranes; the partition runs one).
  - Every other compartment keeps its tetrahedra and coordinates bit for bit, and its species are copied. Netgen fills
    only the refilled regions, the kept ones' surfaces being fixed walls. The two meshes are stitched on their shared
    nodes, which are bit for bit the same. The whole stitched skeleton, region pairs included, is checked against the
    old one.
  - The mesh motion holds every node of a static region exactly. The triggers (the volume ratio, the dihedral angle and
    its as-realized baseline) read only the refilled regions.
  - Measured before the change: a static nucleus's nodes drifted by about 6e-14 per move (3.8e-13 after six). The
    iterative extension solve met its Dirichlet values only to its tolerance. Held nodes and the front now take their
    values exactly after the solve (3D).
  - **Follow-up, option (c):** refill each connected region separately, so a moving membrane's far side is not refilled
    with its near side.
- **D (a): the manufactured both-sides test moves the membrane by a smooth, non-uniform radial field.** The field is
  v = a(1 + ε z/|x|) x/|x|, an x-expression. Its exact surface divergence is in the membrane's source. A fast test
  records the `geom.normal` limitation.
  - Measured at h 0.2 → 0.1: u 3.28e-2 → 7.76e-3 (rate 2.08); ρ max 1.67e-2 → 4.12e-3 (2.02); ρ L2 6.84e-3 → 1.71e-3
    (2.00); w 2.91e-2 → 1.21e-2 (1.27, the meshes').
- **E (b): a native 3D front reading `geom.normal` with species on its membrane is refused by name**
  (`runner._refuse_a_3d_normal_law_with_membrane_species`), on every path.
  - **Superseded the same day:** Jim chose to fix the cause, in ADR 029 (accepted 2026-12-13): a 1-ring
    quadratic-fit normal for 3D moving membranes. That replaces the issue first planned here.
  - **VCell too (ADR 029 decision 7):** VCell's `normalX()/normalY()/normalZ()` import as `geom.normal[i]`
    (`tests/test_simtask.py`), the same limitation, so the refusal covers every source until ADR 029 lands and
    removes it (its decision 8).

## Implementation notes (increment 2a, 2026-12-15)

Increment 2 is built in two phases (Jim, 2026-12-15): **2a**, the membrane remesher and the membrane transfer as
standalone tools with their tests (`core/surface_remesh.py`, `core/surface_transfer.py`); **2b**, wiring them into
the partition remesh and lifting the refusals. 2a changes no solver path. Everything below is *measured* on this Mac
(arm64, loaded by other jobs) unless marked. Deviations from A6, and choices A6 left open (each the most
conservative reading):

- **The remesher (A6 (c2)) is vectorized:** each pass applies an independent set of operations at once (no two
  splits or flips on one triangle, no two collapses with a shared star triangle), not the spike's edge-by-edge
  loop. Same thresholds (split above 4/3 L, collapse below 4/5 L, valence flips, half-weight tangential smoothing,
  6 iterations), same size field `clip(√(8ε/κ), h/4, h)`, `ε = 0.025 h`, same curvature. The target length is
  interpolated to each new vertex on its old triangle and averaged over an edge's ends (the spike took the old vertex
  nearest the midpoint).
- **Placement:** the closest point on old triangles that face the vertex's own normal (the spike searched every
  candidate): a vertex in the groove is not placed on the opposite wall.
- **Robustness rules A7 asked for**, none in the spike: every operation must leave each touched triangle facing like
  the old surface (its normal along the sum of its vertices' old vertex normals, interpolated at their provenance:
  the bisector at a crease), no poorer than min(its parent's or star's quality, 0.3), turned by under 60° (45° and
  near-coplanar for a flip); flips also when they improve a pair's quality 1.5× (not only valence); and **every pass
  drops the operations that leave a dihedral sharper than min(the input's sharpest, cos −0.9)**, so a remesh does not
  make a fold past −0.9, the bound A4's pre-check (`check_folds`) refuses, that the input did not have (the final
  check catches one the volume offset might make). The output is checked closed,
  oriented, with the input's Euler characteristic, no zero-area triangle and that fold bound
  (`SurfaceRemeshFailed`); an input that is not a closed outward 2-manifold is `SurfaceNotClosed`. **No global
  self-intersection check** (A6 does not ask for one); near-contact with a nested membrane or the box (A7) is 2b's.
  Without these rules this module's first version folded the furrow at h = 0.25, t = 4 (cos −0.998) and drove a
  triangle's quality to 0.016 by repeated splits.
- **The volume restore:** a uniform offset along the remeshed surface's area-weighted vertex normals, by Newton's
  method, to `|V − V_old| ≤ 1e-14 V_old` (measured ≤ 4e-15). The provenance returned (old triangle, barycentric) is
  the position **before** the offset, A1's closest point.
- **The transfer** is the spike's matrix: candidates are also cut by an exact in-plane reach test (centroid
  distances within the two triangles' reaches), which removes only non-overlapping pairs (7× faster at 9k
  vertices), the projection solved by a sparse LU (the spike: CG); the **lumped variant takes back** the mass an
  uncovered node's extrapolated value adds (`take_back`, as `Transfer3D`), which the spike did not (non-negative
  fields only, else `SurfaceTransferError`). The transfer reports `A_new/A_old`, `max |w/m − 1|`,
  `max |c_const − 1|`, the w/m range, uncovered nodes and the old coverage, for 2b's stops.
- **The test membranes:** the furrow's sphere as Netgen's CSG meshes it alone (1591 vertices at h = 0.5), not the
  task's realization (1431), for speed; the realized membrane is reproduced in an integration test.
- **Speed (A7: "vectorized or compiled inner loops"):** the spike's `isoremesh.py` and this module run back to back on the
  same furrow membranes (t = 1.4, adapted), the machine loaded by other jobs: about 14k output vertices (h = 0.2)
  788 against 5,230–5,280 vertices/s (17.9 s against 2.6 s), about 50k (h = 0.095) 819 against 5,420–5,450 (61.3 s
  against 9.0 s): **6.6–6.7×, short of the 10× asked** (before the code review's fixes, which cost more: see
  there). Before the robustness rules above it measured 8–11×; the remaining time is spread over the passes
  (closest-point placement about a quarter, the collapse's star tests, normals and qualities). A compiled kernel,
  or fewer passes, would be the next step (not done). The transfer: 0.2 s at 3k, 0.7 s at 12k new vertices.
- **The groove convergence study (A6, the input to τ)**, `tests/test_surface_groove_convergence.py` (integration),
  levels h = 0.5, 0.25, 0.125 as A6 asked and 0.0625 added:

  | t | measure | h = 0.5 | 0.25 | 0.125 | 0.0625 | rates |
  |---|---|---|---|---|---|---|
  | 1.4 | max\|w/m − 1\| | 0.227 | 0.181 | 0.079 | 0.022 | 0.33, 1.20, 1.84 |
  | 1.4 | max\|c_const − 1\| | 0.351 | 0.265 | 0.128 | 0.036 | 0.41, 1.05, 1.83 |
  | 1.4 | A_new/A_old − 1 | −5.3e-3 | −2.3e-3 | −6.1e-4 | −2.2e-4 | |
  | 1.4 | L2 conservative / consistent | 2.2e-2 / 1.9e-3 | 1.3e-2 / 5.3e-4 | 3.7e-3 / 1.5e-4 | 1.2e-3 / 3.8e-5 | |
  | 4 | max\|w/m − 1\| | 0.703 | 0.503 | 0.278 | 0.110 | 0.48, 0.85, 1.34 |
  | 4 | max\|c_const − 1\| | 1.257 | 0.922 | 0.479 | 0.181 | 0.45, 0.95, 1.41 |
  | 4 | A_new/A_old − 1 | −1.3e-2 | −4.6e-3 | −1.5e-3 | −4.0e-4 | |
  | 4 | L2 conservative / consistent | 5.4e-2 / 4.5e-3 | 2.6e-2 / 1.2e-3 | 1.0e-2 / 3.2e-4 | 2.8e-3 / 7.8e-5 | |

  (L2 relative to the field's mean, 2; totals kept to ≤ 7e-16 at every level; the t = 4 rows re-measured after the code
  review below.) **The local concentration converges,
  but A6's expected O(h²) appears only from h = 0.125 → 0.0625 at t = 1.4, and not yet at t = 4**: the maxima sit
  in the groove (|y| < 0.1), whose bottom is curved far more sharply than its 0.5 width (*inferred*: the old
  triangles there still meet at 53° at h = 0.125, `sharpest_fold` cos 0.60); outside the groove (|y| ≥ 1) the same
  quantity is O(h²) at every level (0.052, 0.012, 0.003 at t = 1.4). For example, τ = 0.1 on `max |w/m − 1|`
  passes the t = 1.4 state from h = 0.125 and the t = 4 state at none of the four levels (0.110 at h = 0.0625);
  τ = 0.3 passes t = 1.4 at every level and t = 4 from h = 0.125. τ is Jim's (question below).
- **A6's own membrane reproduced** (the furrow task's CSG realization at h = 0.5, 1431 vertices, moved to t = 1.4;
  the integration test): 3033 vertices (spike 3217), quality 0.650 → 0.748 (spike's output 0.423), offset 3.2e-3 h
  (4.2e-3), A − 1 = −0.60 % before the restore (−0.59 %) and −0.54 % after (−0.51 %); before the restore max w/m
  1.287 (1.232) and a constant's image [0.93, 1.50] ([0.92, 1.38]); after it, max|w/m − 1| 0.298 and
  max|c_const − 1| 0.513. So the global numbers match the spike's, the triangles are better, and the local
  concentration is somewhat **worse** (*inferred*: the stricter rules refuse some operations in the groove, and the
  volume offset adds about 0.01).
- **Code review (2026-12-15).** An independent reviewer found the independent sets, topology checks, provenance,
  the Newton volume step and the transfer's conservation sound, and eight findings, each fixed and tested:
  1. *(major)* The transfer sent mass to another sheet of the same facing within `gap`: three spheres (r = 1, a
     cavity at 0.92, a nested ball at 0.85), gap = h = 0.2, a field on the outer sheet: half its mass landed on
     the ball 0.15 away, the total still kept (re-measured here on the committed code: 0.500). Now a pair is cut only
     between triangles of the same membrane (connected components, each new one matched to the old one most of its
     vertices are nearest) and only from the **nearest layer**: a same-facing candidate further across the old
     triangle's plane than the nearest one plus the old surface's own relief there (the largest height of its
     neighbours' vertices) takes nothing. `gap` stays as an outer bound (2b passes h). Tested: the three spheres
     (0 on the wrong sheets, both variants), the nearest-layer rule alone with the component rule switched off, and
     a lamella 0.08 thick (thinner than gap) keeping a field on its upper face.
  2. *(minor)* The tests now check placement facing (the old surface's interpolated orientation, or the vertex's old
     triangle's normal, agrees with the vertex's normal). `place` searches the large old triangles (reach above
     twice the median) through their own k-d tree with an exact certificate and ball fallback, and widens to 4k
     ordinary candidates where the k nearest centroids do not certify the result; tested against every old triangle
     beside the large triangles that close a sphere with its polar cap removed (it failed before: 0.03–0.09 off).
     *Residual:* for ordinary triangles the 4k widening is not certified.
  3. *(minor)* Smoothing judges only triangles with a moved vertex (a triangle bad before blocks nothing), reverts
     only the moved offenders until none is left, and counts a step that reverts everything
     (`operations["smooth_all_reverted"]`).
  4. *(minor)* A pass drops only its offending operations and retries the rest until none offends (no 4-round
     cut-off); `operations["commit_rounds_max"]` reports the rounds.
  5. *(minor)* The volume is restored per connected surface (`SurfaceRemesh.vertex_offset`; `offset` is now the
     largest), each matched to its old component through the provenance; a changed component count is
     `SurfaceRemeshFailed`. Tested on a sphere, a cavity and a ball.
  6. *(minor)* The lumped variant treats nodes with `w < 0.5 m` (not only `w = 0`) as uncovered: their value is
     raised to the nearest well covered node's, the mass that adds taken back from its neighbours.
  7. *(nit)* The block spacing scales with the triangles' reach (no absolute `+1`).
  8. *(nit)* The groove study's docstring says each level moves a different discretisation of the sphere.
  The changes moved the t = 4 levels a little (the table's t = 4 rows are re-measured below) and cost speed:
  about 4.0–4.3k vertices/s at 14k and 50k vertices (from 5.2–5.4k), so about 5× the spike's (788–819, measured
  earlier the same day under similar load), further from the 10× asked.
- **Jim's decisions on the questions below (2026-12-15).** 2a provides the measures; 2b applies the stops.
  1. **The local stop bounds `max |c_const − 1|`** (how far a uniform species is distorted), **τ = 0.1**: past it a
     run stops by name, giving the measured value and suggesting a finer h. Decision 8's "h and h/2" furrow tests
     run at **h = 0.125 and 0.0625**. (On the table above, τ = 0.1 on the constant passes t = 1.4 at h = 0.0625
     (0.036) and not at 0.125 (0.128); t = 4 at none of the levels (0.181 at 0.0625).)
  2. **The global 1 % area stop is kept.**
  3. **A poor triangle left by a refused operation is accepted;** A3's quality stop catches it.
  4. **Edges at 1.35–1.5 L after the last smoothing are accepted.**
  5. **The 6.5 GB peak** of the integration run is profiled in 2b.
  6. **Speed is not pursued before 2b:** 6.6× accepted for now (about 5× after the review's fixes, measured above).
- **Questions for Jim** (A6 does not settle them; answered above):
  1. **τ and its measure:** `max |w/m − 1|` (A6's stop) or `max |c_const − 1|` (what a species sees, about 1.5×
     larger here)? The table above is the evidence; decision 8's furrow test at "h and h/2" may need h = 0.125 and
     0.0625 to stay under a τ of, say, 0.1.
  2. **The global 1e-2 area bound** passes from h = 0.25 at both states, and fails at h = 0.5, t = 4 (−1.29 %).
  3. **Edges after the last smoothing** reach 1.35–1.5 L (A6 gives no bound): accepted as is.
  4. **A refused operation leaves a poor triangle:** at h = 0.0625, t = 4 the output's smallest quality was 0.220 (before the review below)
     (0.32–0.78 at the other levels), where the neck's operations were all refused by the fold rules. 2b's
     quality stop (A3, 0.5× as built, floor 0.1) would see it; nothing here retries.

## Implementation notes (increment 2b, 2026-12-15)

2b wires 2a's tools into the 3D partition remesh (`backend/partition_membrane_3d.py`, `partition_remesh_3d.
remesh_partition_3d(membrane_policy=…)`, `transfer_membrane_remeshed`, `transfer_compartment_3d(slivers=True)`) and
lifts the 3D image refusal (`runner._refuse_a_3d_image_partition` removed). Measured on this Mac unless marked.
Deviations from decisions 1–8 and A1–A7, and choices they left open (each the most conservative reading):

- **When the membrane is renewed.** At a remesh, if the gathered membrane has passed A3's limits (the same test that
  stopped increment 1, now a remesh trigger in `MovingPartition.degraded` where the run can remesh), or if the
  refill's smallest dihedral would stop the run (A3 (b): renew, refill once more, and only then `RefillTooPoor`).
  A volume-only remesh keeps the membrane, as in increment 1 (no inexact transfer it does not need).
- **The stops run before Netgen**, on rank 0, on the remeshed surface and its `SurfaceTransfer` (built once,
  `gap = h`): the global area stop (1e-2), the local stop τ = 0.1 on `max |c_const − 1|` (both
  `MembraneRemeshTooCoarse`, giving the value, the place, t and a suggested h from the groove study's slowest rates,
  1.4 for the local and 1.5 for the area measure, aiming at half the bound: it errs fine), A3's quality floor on the
  remeshed membrane (`MembraneRemeshTooPoor`) and the contact threshold of decision 4 to itself, the box and every
  other membrane (`MembraneRemeshContact`, A7's near-contact rule). They apply whether or not the membrane carries a
  species (the conservative reading: a remesh that would distort one is refused even when none is there).
- **The baseline after a renewal** (decision 5's "the realized one, or the last membrane remesh"): the edge limits are
  rebased on the renewed membrane (a curvature-sized remesh has edges from h/4 to about 4/3 h, which the realized
  membrane's limits would trip at once); **the quality floor stays the realized membrane's** (a renewal never lowers
  it), the realized dihedral baseline and the contact threshold unchanged.
- **A remesh loop** (not in the ADR): a renewal needed again before one stride's integration has completed on the
  renewed membrane is a stop by name (`MembraneRemeshLoop`, suggesting a smaller Δt or a finer h); the integrations
  are counted across segments since the last renewal (`runner.RenewalGuard`), so a volume-only remesh in between
  neither resets nor hides them (the code review's finding 1).
- **The trigger follows the remesh's policy** (the review's finding 2): `integrate_multi_compartment(renew_membrane=…)`
  asks for a remesh on a degraded membrane only for a driver whose remesh renews it (the runner in 3D); any other
  caller stops by name (`MembraneDegraded`), as in increment 1, rather than remeshing without end.
- **A failed first fill is not retried with a renewed membrane** (a pre-check's fold or collapse, a Netgen abort): the
  ADR asks for the retry only on the fresh-dihedral condition (A3 (b)); the run stops by name as in increment 1 (the
  review's note 6).
- **The bulk beside a renewed membrane** takes `Transfer3D` with its local sliver correction (decision 2 (b)) per
  compartment; the lumped fallback and the layer factor as in ADR 025. Every other compartment as increment 1 (kept,
  or the exact refill transfer). Every total is checked (`RemeshLostMass`) by each transfer and again on the
  assembled finite-element fields, and logged before and after. The membrane transfer requires a one-to-one node match
  both ways (`SkeletonChanged` otherwise; the review's finding 3).
- **The membrane's species**: `SurfaceTransfer`'s conservative projection, its lumped variant for a non-negative
  field the projection would make negative (ADR 016 decision 3's rule, which A6 did not restate).
- **A1 across a renewal**: the pending move's displacement interpolated (P1) at each new vertex's provenance, its
  closest point on the old triangles before the volume offset (`remap_pending`), on rank 0 and broadcast; the move is
  then made by node identity as in increment 1. The fitted normal (ADR 029) is rebuilt with the new partition's
  `MovingPartition`, as after any remesh.
- **Image membranes are renewed before the run** (decision 7 left "at the first remesh or at t = 0" open):
  `runner._renew_an_image_membrane`, policy `"always"`, before any species is set, so the SurfaceNets triangles
  (quality about 0.25, A3) are never carried and no transfer is made; the area, local and quality stops are left out
  there (their subject is the transfer), and A3's baseline is measured on the renewed membrane. The contact stop is
  kept (A7; the review's finding 4): the renewed membrane is checked against the **realized** membrane's gap and
  threshold, and the run's contact baseline is the realized gap (`realized_contact_gap`), never one the renewal
  narrowed. The
  enclosed volume is kept; the surface moves by the remesher's distance from SurfaceNets' (under 0.2 h, A6). The
  alternative, renewing at the first remesh, would carry the SurfaceNets triangles until then and add an inexact
  transfer at a time the front did not ask for one.
- **MPI**: the membrane remesh, the stops, the surface transfer and the pending move's carry run on rank 0 inside the
  existing gather (`_mesh_on_rank0`'s build), each outcome broadcast before the next collective.
- **Memory (Jim's 2a item 5).** Profiled on the groove study at t = 4, h = 0.125 and 0.0625 (97k → 126k membrane
  vertices): rank 0's peak was 11.8 GB at h = 0.0625 (2.6 GB at 0.125), the transfer's candidate pairs (every new
  triangle within `reach + gap` of each old one, before the cuts: 4.8 GB live) and the remesher's closest-point
  candidates (2.2 GB live). Both now run in blocks (`surface_transfer.CHUNK` old triangles, `surface_remesh.
  PLACE_BLOCK` points; each test is per old triangle or per point, so the result is bit for bit the same, checked):
  live peaks 1.1 GB and 0.42 GB, the process peak 5.9 GB. The rest is the allocator: after the remesh returns, the
  process holds 3.2 GB with 0.13 GB live (macOS keeps freed pages; sampled RSS against `tracemalloc`). These membranes
  are far larger than any partition this machine refills (a 3D partition with a 126k-vertex membrane would have
  millions of tetrahedra, past `_MAX_IMAGE_TETS`).
- **Decision 8's furrow at h = 0.125 and 0.0625 is not run** (the full partition, not the membrane alone): the CSG
  realization at h = 0.45 already has 188k tetrahedra (S4) and grows about as h^-2.5 (*inferred*), so h = 0.125 is
  several million, past `_MAX_IMAGE_TETS` (4M) and hours a stride here. The early state's convergence at those h is the
  groove study's (2a, the membrane alone, the same remesher and transfer). The partition tests run at h = 1 (and 0.5,
  recorded below): there the furrow stops by name at its first renewal.

**Measured.**
- **CSG furrow, h = 1** (`test_the_furrow_renews_…`): three volume remeshes (t = 0.85, 1.85, 3.1), then at t = 3.45 (where
  increment 1 stopped) the membrane is renewed (quality 0.447 < 0.45) and the renewal is refused:
  `MembraneRemeshTooCoarse`, `A_new/A_old − 1 = −2.64 %` (max |c_const − 1| 0.561), "try h ≤ 0.32". Totals to
  1.4e-14 (w) and 3.4e-15 (ρ) over the run. With the two stops lifted (the machinery test): 355 → 1247 vertices,
  quality 0.447 → 0.739, one more volume remesh (t = 4.3), then the groove's walls within h/4 of each other at t = 4.6,
  a contact stop by name; totals to 1.4e-14 and 1.2e-14.
- **CSG furrow, h = 0.5** (recorded, not a test: 137k tetrahedra, about 25 minutes here): volume remeshes at t = 0.55
  and 1.2, then at t = 2.2 (increment 1's stop at this h) the renewal is refused by the local stop: max|c_const − 1|
  0.641, "try h ≤ 0.08"; totals to 2.3e-14; rank 0's peak 1.9 GB.
- **Image furrow, voxel 1, h = 1** (`test_image_moving_3d.py`): the SurfaceNets membrane renewed before the run (562 →
  553 vertices, quality 0.308 → 0.758, `A − 1` −0.22 %), volume remeshes at t = 0.7, 1.8, 2.95, then at t = 3.25 the
  renewal is refused (−2.47 %, max|c_const − 1| 1.14, "try h ≤ 0.34"); with the area and local stops lifted the renewed
  membrane comes within 0.241 of itself across the groove, under h/4: `MembraneRemeshContact`. B_pm's total to 1.4e-14.
  Dex had drifted by 1.4e-12, 3.8e-12, 1.4e-11 at t = 1, 2, 3, between remeshes; found and fixed (next item).
- **The Dex drift was the integrator's linear tolerance, on `main` and on every mesh** (measured with the furrow's
  Dex model, the CLI's tolerances rtol = atol = 1e-9, 0.05 strides, no remesh, `scratchpad/drift/drift.py`):
  - the **CSG** partition drifts as much (−2.2e-12 by t = 0.5, about −1.2e-13 per stride), so it is not the image
    mesh, the renewal or a remesh; a **fixed** CSG partition (no move, no moment carry) drifts too (−8.8e-13 by t =
    0.5), so it is not the carry either (the review's hypothesis 5, measured and ruled out);
  - it grows with the integrator's steps: at rtol 1e-6, atol 1e-8 (fewer steps) the same runs stay at 1e-15;
  - its source is each implicit step's linear solve, GMRES/ILU at PETSc's default relative tolerance 1e-5 (the
    multi-compartment integrator set none; Newton stops on its own 1e-8 residual reduction), whose leftover residual's
    sum is that step's mass error: with a direct LU solve, or `ksp_rtol` 1e-10, every case returns to round-off
    (fixed CSG 8e-15 by t = 0.25; moving CSG −1.2e-14, image with its renewed membrane −1.3e-16 by t = 0.5), and
    setting 1e-5 back brings the drift back (−5.6e-13 by t = 0.25). Since only the solver path changed, the drift is
    `main`'s (da717d4) as well; main's image partition was refused, its CSG partition shows it.
  - **The fix:** `multi_compartment.KSP_RTOL = 1e-10`, set on the integrator's KSP (PETSc options can still
    override). Every total is then kept to round-off by the integration as by the moves and the transfers; the
    image furrow test asserts Dex to 1e-12 again.
  - **One run does not fit, unexplained:** the moving image run with `ksp_rtol` set back to 1e-5 through PETSc's
    options stayed at 6e-15 by t = 0.5, where the fixed CSG run with the same option reproduced the drift. Both image
    runs took 71 s (no cost seen).
- **Expanding sphere** (R₀ = 0.3, radial speed 0.5) to t = 1, R/R₀ = 2.67 (increment 1 stopped it near 2): renewed at
  t = 0.65 (h = 0.1) and 0.6 (h = 0.07) by the longest edge; max|c_const − 1| 0.044, 0.021 (order 2.1); ρ's largest
  error at t = 1 against (R₀/R)² 4.5e-3, 2.4e-3 (order 1.8); totals to 1.1e-14. At h = 0.2 the renewal is refused
  (τ: 0.116 > 0.1, "try h ≤ 0.1").
- **MPI** (`test_the_expanding_sphere_through_a_membrane_renewal_on_two_ranks_as_on_one`, h = 0.1 to t = 0.8): one
  renewal on both, the fields node by node against one rank at t = 0.8: w 1.1e-11, ρ 2.9e-15; totals to 1e-12.
- **Expanding sphere on an image skeleton** (the ball segmented at voxels of h/2; the review's recommendation): renewed
  before the run and once in it, totals to round-off, ρ's largest error at t = 1 against (R₀/R)² 8.5e-2, 4.1e-2 at
  h = 0.1, 0.07 (order 2.06); larger than the analytic run's because the segmented membrane's nodes do not lie at
  radius R₀ (a radius off by a quarter voxel gives about 0.1 here), which (R₀/R)² does not see.
- **Unchanged:** the rotating sphere (h = 0.15, 0.1) never renews its membrane (asserted), its radius and totals as in
  increment 1.
- **Test times here** (two workers): the furrow tests 270 s and 600 s, the expanding sphere 580 s, the MPI case 490 s,
  the image furrow 506 s.
- **Questions for Jim** (each settled here by the most conservative option, recorded above):
  1. **Decision 8's furrow "to t = 12" is out of reach at any h this machine refills:** at h = 1 and 0.5 the first
     renewal is refused by the area or local stop (the groove is under h), and the h it names (0.32, 0.08) means
     millions of tetrahedra. Accept the stop as the honest end, or plan the larger run (cluster, a parallel remesh)?
  2. **The quality floor after a renewal** stays the realized membrane's (never lowered); the edge limits are
     rebased. Relative to the renewed membrane instead?
  3. **Image membranes renewed before the run** (not at the first remesh): the run starts on the remesher's surface,
     within 0.2 h of SurfaceNets', its enclosed volume kept.
  4. **The stops apply with no membrane species** (a bulk-only 3D image partition stops at the same renewal).
  5. **`MembraneRemeshLoop`** (two renewals with no whole stride between) is new.
  6. **The image twin against its analytic run "through membrane remeshes"** (decision 8) cannot be made: both stop at
     their first in-run renewal at h = 1. The image furrow's run to that point is the test.
  7. **The integrator's linear tolerance** is now 1e-10 for every multi-compartment run (fixed partitions too), so
     totals hold to round-off at tight integrator tolerances; it changes every multi-compartment result in its last
     digits.

## References

- **This repository** at `fcdf62b`: `backend/moving_partition.py`, `backend/partition_remesh.py`,
  `backend/multi_compartment.py`, `backend/remesh_3d.py`, `backend/realize.py`, `backend/label_surfaces.py`,
  `backend/membrane_shape.py`, `backend/ale.py`, `backend/discrete.py`, `core/supermesh.py`,
  `core/supermesh_transfer_3d.py`, `core/surface_remap.py`, `core/surface_remap_mesh.py`,
  `core/region_remesh_netgen.py`, `runner.py`, `SOLVER-RELEASE.md`, `tests/test_moving_partition_remesh.py`,
  `tests/test_image_moving_3d.py`, `docs/modeling/conservative-surface-remap.md`, `ACKNOWLEDGEMENTS.md`; ADRs 010,
  012, 014, 015, 016, 025, 026, 027; the tracker's 3D moving-boundaries section.
- **Probes** (this session's scratchpad, not committed): `furrow_q.py` and `rev2_crit.py` (the reviewers'), `furrow_slide.py`,
  `spike/skel3d.py`.
- **`../vcell`**, branch `fenics/image-moving-boundaries` at `930c7b4d06`:
  `vcell-core/src/main/java/org/vcell/solver/fenics/FenicsSolver.java` 324–412 (*read*).
- **[Schöberl 1997]** Schöberl J. NETGEN: an advancing front 2D/3D-mesh generator based on abstract rules.
  *Comput. Visual. Sci.* 1:41–52 (1997). doi:10.1007/s007910050004.
  - *Not read here;* cited second hand through `ACKNOWLEDGEMENTS.md` (160) and ADR 008.
  - *Use:* the refill (decision 1 (a)) and every realization route.
- **[Farrell & Maddison 2011]** Farrell PE, Maddison JR. Conservative interpolation between volume meshes by local
  Galerkin projection. *Comput. Methods Appl. Mech. Eng.* 200:89–100 (2011). doi:10.1016/j.cma.2010.07.015.
  - *Not read here;* cited second hand through `ACKNOWLEDGEMENTS.md` (50–52); libsupermesh's source was read for
    ADR 016.
  - *Use:* the bulk transfer (decision 2) and the planar triangle intersection of 3 (b).
- **[Farrell et al. 2009]** Farrell PE, Piggott MD, Pain CC, Gorman GJ, Wilson CR. Conservative interpolation between
  unstructured meshes via supermesh construction. *Comput. Methods Appl. Mech. Eng.* 198:2632–2642 (2009).
  doi:10.1016/j.cma.2009.03.004.
  - *Not read here;* second hand through `ACKNOWLEDGEMENTS.md` (47–49).
  - *Use:* the supermesh idea behind decisions 2 and 3 (b).
- **[Gibson 1998]** Gibson SFF. Constrained elastic surface nets: generating smooth surfaces from binary segmented
  data. MICCAI 1998, *LNCS* 1496:888–898. doi:10.1007/bfb0056277.
  - *Not read here;* second hand through `ACKNOWLEDGEMENTS.md` (87–88) and ADR 012.
  - *Use:* the image realization the 3D image partition starts from, option 1 (b), and (c1)'s surface.
- **[Taubin 1995]** Taubin G. A signal processing approach to fair surface design. SIGGRAPH '95, 351–358.
  doi:10.1145/218380.218473.
  - *Not read here;* second hand through `ACKNOWLEDGEMENTS.md` (89–90).
  - *Use:* the smoothing in option 1 (b)'s `extract_boundary`.
- **[Jiao & Heath 2004]** Jiao X, Heath MT. Common-refinement-based data transfer between non-matching meshes in
  multiphysics simulations. *Int. J. Numer. Methods Eng.* 61:2402–2427 (2004). doi:10.1002/nme.1147.
  - *Not read; cited from memory,* its details unverified (the reviewer should check the citation).
  - *Use:* the surface supermesh of decision 3 (b), increment 2.
- **[Barrett, Garcke & Nürnberg 2008]** Barrett JW, Garcke H, Nürnberg R. On the parametric finite element
  approximation of evolving hypersurfaces in ℝ³. *J. Comput. Phys.* 227:4281–4307 (2008).
  doi:10.1016/j.jcp.2007.11.023.
  - *Not read; cited from memory,* its details unverified.
  - *Use:* option 4 (c), a tangential motion with good mesh properties, not recommended.
- **[Dziuk & Elliott 2007]** Dziuk G, Elliott CM. Finite elements on evolving surfaces. *IMA J. Numer. Anal.*
  27(2):262–292 (2007). doi:10.1093/imanum/drl023.
  - *Not read here; cited from memory,* details unverified.
  - *Use:* the condition the third-level study found decisive, nodes moved by the smooth velocity sampled at the nodes.
- **[Van Oosterom & Strackee 1983]** The solid angle of a plane triangle. *IEEE Trans. Biomed. Eng.* BME-30(2):125–126.
  - *Not read here;* second hand through `membrane_shape.py` (21–23).
  - *Use:* the 3D shape check that decision 7 keeps.
