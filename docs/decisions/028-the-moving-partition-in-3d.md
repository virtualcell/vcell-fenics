# ADR 028 — The moving partition in 3D

**Date:** 2026-12-11, revised twice on 2026-12-11 after independent reviews (first round 7 major and 2 minor
findings, second round 4 major and 4 minor; both addressed below)
**Status:** Accepted (Jim, 2026-12-11): decisions 1–8 as recommended, with the order (a): run every spike first (S1–S5, S5 deciding increment 2's surface transfer), then build increment 1 as the foundation and ship it, then increment 2. Reviewed twice. Asked for by Jim on 2026-12-11 (option (a): remesh the whole 3D partition, so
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
- **[Van Oosterom & Strackee 1983]** The solid angle of a plane triangle. *IEEE Trans. Biomed. Eng.* BME-30(2):125–126.
  - *Not read here;* second hand through `membrane_shape.py` (21–23).
  - *Use:* the 3D shape check that decision 7 keeps.
