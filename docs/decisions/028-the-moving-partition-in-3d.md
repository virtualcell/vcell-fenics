# ADR 028 — The moving partition in 3D

**Date:** 2026-12-11
**Status:** Proposed, not yet reviewed. Asked for by Jim on 2026-12-11 (option (a): remesh the whole 3D partition,
so that 3D moving-boundary models with species on both sides of the moving membrane, or on it, run past the point
where the mesh degrades, on analytic and image geometries).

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

**Would amend:** `backend/partition_remesh.py` (a 3D skeleton, the 3D membrane transfer, MPI), `backend/
moving_partition.py` (a 3D slide, a 3D contact check, a 3D trigger), `backend/multi_compartment.py` (none expected:
its segment entry points are dimension-free, Context), `runner._run_moving_partition` (`can_remesh`) and
`runner._refuse_a_3d_image_partition` (removed), and, in `../vcell`, `FenicsSolver.threeDImageRefusal` (decision 7).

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
    mesh." A rigid rotation keeps the membrane's own triangles perfect; it is the outside compartment, sheared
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
- **The membrane species' form is ready for a 3D slide:** it transports relative to the nodes' velocity,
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
  fresh mesh's, or below 1° (`ale.py` 100–143), after an absolute 5° threshold fired on fresh Netgen meshes and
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

### The probe (2026-12-11; *checked by experiment*, scripts in the session's scratchpad, not committed)

A partition meshed by Netgen's CSG (a ball of radius 0.5 in `[-1, 1]³`, two regions), its parent's region-boundary
and box faces taken as a 3D `LabelBoundary` (sides from the two tetrahedra beside each face, the normal oriented
from `pairs[:, 0]` into `pairs[:, 1]` by the apex test), handed to `realize._netgen_from_surfaces` at the same `h`:

| Case (h = 0.1 unless noted) | Old / new tets | Membrane triangle quality, min / median | Refill | Region volumes | Skeleton |
|---|---|---|---|---|---|
| Unmoved | 46,671 / 43,296 | 0.898 / 0.993 | 1.6 s | equal to 15–16 digits | every face kept |
| Twist 0.8 rad (tangential shear of the membrane) | 46,671 / 43,669 | 0.639 / 0.897 | 1.6 s | equal | every face kept |
| Upper pole bulged 0.15 (non-uniform normal move) | 46,671 / 41,179 | — | 1.5 s | equal | — |
| Twist 2.0 (old mesh already 245 tets inverted) | 46,671 / 40,929 | 0.341 / 0.566 | 1.8 s | — | — |
| Twist 2.5 (800 inverted) | 46,671 / 41,538 | 0.263 / 0.455 | 1.9 s | — | — |
| Twist 3.0 (1,582 inverted) | — | — | **failed**: "Stop meshing since too many attempts in domain 1" (caught) | — | — |
| A kinked (non-smooth) stretch of the upper half | — | — | **process aborted**: "SYSTEM ERROR: more elements on face", `MPI_Abort` | — | — |
| h = 0.07, bulge 0.075 | 87,468 / 96,803 | 0.890 / 0.994 | 4.0 s | equal | every face kept |

- "Every face kept": the new mesh's region-boundary and box faces are exactly the skeleton's triangles (6,208 of
  6,208 and 12,690 of 12,690, compared by rounded coordinates). Netgen adds no surface point.
- The transfer on the refilled twist-0.8 mesh, per region, with `core.supermesh` (the kernel ADR 016 decision 3
  uses): total changed by 2.2e-16 and 1.2e-16 (relative), a linear field reproduced to 1.5e-13 and 4.9e-13; 1.5 s and
  1.9 s for `B` and the masses (2k and 45k tetrahedra; the first includes compiling the kernel).
- The fresh mesh's smallest tetrahedron fell from 4.3e-5 (as realized) to 5.5e-9 at h = 0.07: small kept skeleton
  triangles force small tetrahedra beside them (ADR 016 decision 7's 2D effect).
- What the probe does **not** show: a real front's motion, the solver in the loop, MPI, image skeletons, and why the
  kinked case aborted (its triangles' quality was not recorded before the abort).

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
- **No node multiplication** under decision 1 (a): the refill keeps the skeleton and fills at `h` (9,400 → 8,761
  points unmoved; *measured*), against the lattice route's 6.7–8.7× (ADR 025).
- The 3D furrow's single-domain remesh takes 30–40 s at 23k → 170k tetrahedra (tracker, 3M2 findings; *measured*
  there): the lattice route is the expensive one.

## Decisions

1. **How the 3D partition is rebuilt.**
   - **(a) Refill from its own skeleton.** Every parent face between two regions, and every box face, becomes a 3D
     `LabelBoundary` triangle built from the parent's own vertex array (so junction curves and box edges are shared),
     sides the regions of the tetrahedra beside it (a box face's outside negative, as in 2D), oriented by the apex
     test; `_netgen_from_surfaces` fills every compartment at the run's `h`; `partition_geometry` rebuilds tags,
     submeshes and maps.
     - **Every region keeps exactly its polyhedron, every membrane exactly its triangles** (*checked by the probe*,
       for one closed membrane inside the box). For a junction curve or a membrane on the box it is *inferred*:
       `_netgen_from_surfaces` already fills such non-manifold skeletons from SurfaceNets (the label route), and the
       parent's own faces share their vertices. This is ADR 016 decision 1 in 3D, with one difference: in 2D Netgen
       may add points on old segments; in the probe it added none to the surface, which the 3D membrane transfer
       (decision 3) then requires and checks.
     - **What it cannot do: renew the moving membrane's own triangles.** They degrade with the front's motion
       (ADR 016 decision 8), so (a) needs decision 4's slide, or a stop when they degrade (decision 5).
     - Before Netgen: each region's oriented boundary must enclose exactly its tetrahedra's volume (the divergence
       theorem; ADR 016 found a 2D skeleton with swapped sides makes Netgen hang), no collapsed triangle
       (`_check_not_degenerate`), and no fold sharper than `remesh_3d._MAX_FOLD_COS` between neighbouring skeleton
       triangles. These guard against Netgen aborting the process (the probe's kinked case); whether they suffice is
       the spike's question S3.
     - A Netgen failure stops the run by name, as in 2D: a fallback that alters the skeleton would change the regions.
   - **(b) A labelled lattice rebuild of the whole box.** Rasterize the moved partition at `h/2` (each lattice node's
     region by point location in the parent), with each membrane's signed distance as its indicator; then
     `extract_boundary` (SurfaceNets on every label pair, box sentinels, constrained smoothing, projection) and
     `_netgen_from_surfaces`, with the image path's fallback levels.
     - Conforming by construction, any topology, robust (SurfaceNets' own surface never overlaps), and it renews
       every surface, the moving membrane included.
     - But every region changes by slivers, at every remesh, including static membranes and nested compartments
       that never moved; mass in a sliver that changes sides must be returned to its own compartment (decision 2);
       membrane species need a surface remap between non-coincident surfaces (decision 3, not built); node counts
       grow 6.7–8.7× (ADR 025); lattice cost on rank 0.
   - **(c) Hybrid:** (a), and, only when the moving membrane's triangles have degraded, a surface remesh of that
     membrane alone (local edge flips, splits and collapses with tangential smoothing, the new vertices snapped onto
     the old surface, `remesh_3d.snap_to_surface`), every other face kept. The bulk regions then change only by
     slivers along the moving membrane (`supermesh_transfer_3d`'s correction per compartment) and the membrane needs
     decision 3's surface remap.

   *Recommendation: (a)*, with decision 4's slide keeping the moving membrane's triangles. It is the only option
   whose transfers are exact (decisions 2 and 3), it keeps static compartments untouched, it adds no nodes, and the
   probe shows Netgen refilling a moved partition in seconds. (b) and (c) are recorded under Not decided here, as the
   routes if the spike shows that a slide cannot keep the membrane's triangles (S2).

2. **The bulk species transfer.**
   - **(a) Under 1 (a): `partition_remesh.transfer_compartment` unchanged, per compartment.** Old and new compartment
     submeshes cover the same polyhedron, so libsupermesh's projection keeps each total to round-off and reproduces
     linear fields, with the lumped variant for positivity (ADR 016 decision 3) and the `1e-12` total check. *Probe:*
     totals to 2e-16, linear fields to 5e-13. No mass can cross a membrane: each compartment is projected alone and
     its region does not change.
   - **(b) Under 1 (b) or (c): `supermesh_transfer_3d.Transfer3D` per compartment.** Its overlap projection and local
     sliver correction work region by region. What several compartments change: a sliver that belonged to
     compartment A and now lies in B carries A's mass, which must go back to A's new boundary nodes beside it, not
     to B; `Transfer3D` already returns each old-only sliver's mass to its own region's new boundary, facing the same
     way (*checked*, its docstring 23–37), so applied per compartment it keeps each compartment's total; the
     concentration beside the membrane changes by the sliver's share (*inferred*). Its "facing its way" test across
     a membrane whose two sides both have slivers is untested.

   *Recommendation: (a)*, follows from 1 (a). (b) is the route for 1 (b)/(c).

3. **Membrane species.**
   - **(a) Under 1 (a): identity by coordinate.** The new membrane's triangles are the old ones (*probe*), so each new
     node takes its old twin's value (`moving_partition._matching`'s rule); `transfer_membrane` gains a 3D branch
     that requires every new node to match an old one within `_ON_OLD` (an added node would mean the skeleton
     changed: a named stop) and checks the total. Exact. The slide (decision 4) keeps the membrane's triangles in
     shape between remeshes, transporting the species relative to it through the existing form; that form already
     supplies the dilution (`ρ ∇_Γ·v`) through the moving-mesh time term and the relative transport (ADR 014 decision
     4), so **the remesh adds no dilution** and must not (`conservative-surface-remap.md` 54–66: a remesh is a
     fixed-time geometry swap).
   - **(b) For 1 (b)/(c): a conservative surface supermesh between two triangulations of nearly the same surface.**
     New code: for each old triangle, the new triangles near it (an R-tree on bounding boxes; `rtree` is already a
     libsupermesh dependency, ADR 016) projected into its plane and intersected there with libsupermesh's planar
     triangle intersection, `B` assembled with the P1 kernel on each piece (the common-refinement transfer of Jiao and
     Heath 2004, *second hand*). It conserves in the projected frame; the geometric gap between the two surfaces
     needs a local correction, as `Transfer3D` makes in the bulk. Or (c) a lumped nearest-patch transfer: first order,
     simpler.

   *Recommendation: (a).* (b) and (c) go with 1 (b)/(c) under Not decided here.

4. **The 3D slide and the 3D contact check.**
   - **The slide.** Options:
     - **(a) None** (as today): `w_Γ = v`. The remesh renews only the tetrahedra; the membrane's triangles degrade
       with the front's tangential non-uniformity, and decision 5 stops the run when they do.
     - **(b) A tangential relaxation each move:** each membrane node's displacement is the front's `h·v` plus a
       tangential correction toward its area-weighted neighbour average (tangential Laplacian smoothing), projected
       onto the moved surface's tangent plane and snapped back onto the moved surface (`snap_to_surface`), at most a
       fraction of the local spacing per move. `membrane_mesh_velocity` takes it, the harmonic extension carries it
       into the parent, the species are transported relative to it (`multi_compartment.py` 704–711); conservation is
       ADR 015's moments, which do not depend on how the nodes move. This is ADR 014 decision 4's slide in 3D; the 2D
       one restores arc-length fractions, which a surface does not have, so the 3D rule is a relaxation, not a
       restoration (*design, untested*). The snap changes the discrete surface by `O(h² κ)` per move (*inferred*), a
       geometric error of the same order as the 2D spline slide's.
     - **(c) A tangential motion from a parametric formulation** (Barrett–Garcke–Nürnberg, *second hand*): good mesh
       properties by construction, but it changes how the front is advanced, not only the node motion.
   - **The contact stop** (ADR 016 decision 5 in 3D). Options:
     - **(a) None:** a closing notch or neck shows up as a tangle on a fresh mesh, `FrontCannotAdvance` (ADR 016
       decision 6), with a misleading message.
     - **(b) The gap across each compartment beside the moving membrane:** after each move, on rank 0, at every
       front vertex, the distance to the facing part of each adjacent compartment's boundary (the front itself, the
       box, another membrane) found as `local_thickness` finds it (a partner along the normal whose own normal faces
       back, creases excluded), measured exactly to the partner's triangles (`remesh_3d._closest_on_triangles`).
       Stop when it falls below `δ = min(h/4, g₀/2)`, `g₀` the smallest as built. One definition covers a notch
       closing in the outside compartment, a neck pinching in the inside one, and the front reaching the box or
       another membrane. `local_thickness` loops in Python over vertices; it needs vectorizing at image scale.
     - **(c) Triangle–triangle distances** with a geodesic exclusion zone (graph distance on the surface's edges),
       the literal 3D form of the 2D "more than `h` apart along the front": exact, but the exclusion's cost and
       definition near creases are open.

   *Recommendation: slide (b), contact (b).* The slide is what lets 1 (a) work: it keeps the membrane's triangles
   so the refill can keep them. The spike measures first how fast the triangles degrade without it (S2); if a real
   front stays usable to its contact or its end, (a) is the first increment and (b) follows.

5. **When to remesh, and the segment contract.**
   - **The trigger, before each half-move** (ADR 016 decision 2): any tetrahedron below a quarter of its as-built
     volume (`REMESH_SHRINK`, unchanged), **or** the smallest dihedral angle below a quarter of the fresh mesh's or
     below 1° (`ale.py`'s `_SLIVER_FRACTION` and `_SLIVER_FLOOR_DEGREES`, the single-domain 3D trigger: a flattened
     tetrahedron can keep its volume). Relative to the fresh mesh, because the refill's own smallest tetrahedra can
     be small (the probe's 5.5e-9).
   - **The membrane's triangles:** if their quality (`4√3·A / Σℓ²`) falls below a floor (0.1 proposed; the probe
     refilled at 0.26) the refill cannot help: the run stops by name ("the moving membrane's surface mesh has
     degraded at t = …"), not by a remesh loop. With decision 4's slide this should not fire; without it, it is the
     limit.
   - **On a tangle:** undo, remesh, redo once; a fresh mesh that tangles on its first move is
     `FrontCannotAdvance` (ADR 016 decisions 2 and 6), unchanged. The pending second half-move and the restart
     (`t_start`, `initial`, `pending_move`, ADR 027 decision 6's forward-Euler pending half) are unchanged: the
     segment machinery is dimension-free (Context).
   - **Outputs:** each remesh starts a bundle segment (ADR 010); an output time on a remesh is recorded once, after
     it (ADR 016 decision 4). Unchanged.

   *Recommendation: yes*, the two triggers and the named membrane stop; the fractions are judgements the spike
   records at each remesh and tunes.

6. **MPI: the whole partition on rank 0.**
   - **(a) Serial only** (ADR 016 decision 8): under MPI a 3D partition stops at its first tangle, as today.
   - **(b) Gather to rank 0** (ADR 025 decision 3.1 (b), Jim's choice for the single domain): every rank sends its
     owned skeleton triangles (global vertex indices with coordinates) to rank 0, which refills, and `_mesh_on_rank0`
     distributes the new parent (the realization's route, `realize.py` 542–588); each compartment's fields are
     gathered for the transfer and scattered back as `Transfer3D` does (`supermesh_transfer_3d.py` 46–50); the slide
     and the contact check on rank 0 from the gathered front, as ADR 026 decision 6 does in 2D. A gathered parent over
     `_MAX_IMAGE_TETS` is refused by name, at realization (it would already be refused there for an image) and before
     a remesh. The same code lifts the 2D partition's serial-only remesh (`runner.py` 1180).
   - **(c) Parallel remesh** (libsupermesh's `Parallel_Supermesh.F90`, a parallel mesher): out of scope.

   *Recommendation: (b)*, logging the gather's size; 2D and 3D both.

7. **Scope, the refusals that remain, and VCell.**
   - **Lifted:** `runner._refuse_a_3d_image_partition` (837–849) and its call (187–188), for analytic and image
     geometries alike, once decisions 1–6 are built and decision 8's tests pass.
   - **Kept:** the moving membrane is one closed surface (`membrane_shape`, ADR 025 decision 2; pockets, pieces, open
     and touching surfaces refused); region variables on a moving partition (ADR 014 decision 5); a topology change
     (contact, decision 4) is a stop; one moving membrane per partition.
   - **No thickness refusal for the partition:** `_check_thick_enough_to_remesh` exists because the lattice remesh
     cannot carry a region under `h` (ADR 025 decision 2); the refill has no lattice, so a thin compartment is
     carried as realized, and the contact stop (decision 4) covers it closing (*inferred*).
   - **Not in scope:** 3D normal-law fronts keep moving by `h·v` (ADR 026's entropy corner rule is 2D: `law` is set
     only `if gdim == 2`, `moving_partition.py` 440–453), so a 3D front that focuses into a cusp stops by
     `FrontCannotAdvance`.
   - **VCell** (`../vcell`): `FenicsSolver.threeDImageRefusal` (391–412 on `fenics/image-moving-boundaries`) is removed,
     or gated on the solver version that carries this ADR, in a follow-up there once a vcell-fenics release carries
     it; the refusal's remedy text (`REMEDY_3D_IMAGE_MOVING`) goes with it.

   *Recommendation: yes.*

8. **Tests and acceptance.**
   - **The rotating sphere** (the 3D twin of `test_moving_partition_remesh.py`'s rotating disk; *measured* to tangle
     at t = 0.3, h = 0.15): runs to t = 2 through several remeshes; each compartment's and the membrane's total to
     `1e-12` at every remesh; the membrane triangles unchanged in shape (a rigid rotation); a linear field in each
     compartment reproduced across an unmoved remesh.
   - **An exact solution:** an expanding sphere `r(t)` with a species inside and outside and a membrane species, the
     3D form of `tests/test_moving_partition_exact.py` (uniform fields diluted exactly; the membrane species `ρ r²`
     constant), with a fixed number of forced remeshes, converging at its rates; and a translating sphere (decision 5's
     dihedral trigger and the slide on a non-uniform node motion).
   - **A nested static compartment** (a nucleus inside the moving cell): its surface and its species' values
     identical, bit for bit, across every remesh (decision 1 (a)).
   - **Local conservation:** across a remesh with no motion, every field identical to round-off (same polyhedra; the
     projection of a field onto a refill of the same skeleton reproduces linear fields and keeps totals); the lumped
     variant non-negative on a steep front.
   - **The rasterized 3D image twin** (ADR 025 decision 5's sphere/furrow images, with a species outside the cell and
     one on its membrane) against its analytic run, at voxel sizes `2h`, `h`, `h/2`, through at least one remesh.
   - **The slide** (if decision 4 (b) is built): on the 3D furrow front with species outside and on the membrane, the
     membrane triangles' quality stays above a floor to t = 5; ρ's total exact; a negative control without the slide
     shows the degradation.
   - **The contact stop:** two lobes approaching (a front pushing toward the box, and a notch closing) stop by name
     at the predicted time.
   - **MPI:** the rotating sphere and the image twin under `mpiexec -n 2` through a remesh, against serial to the
     transfer's tolerance (the same rank-0 refill, so the same mesh).
   - **Cost:** the run's log states, per remesh, the gathered size, refill, transfer and solver-rebuild times; one
     measured case at about 500k tetrahedra (an image cell) recorded in the tracker, with rank 0's peak memory.
   - **Overlap with the single-domain path:** a model whose only species are inside the front, run on both paths
     (the partition by forcing two subdomains, an outside species with zero diffusion and zero initial value):
     the inside species agree to the transfer's difference (exact here, interpolated-and-corrected there).

   *Recommendation: yes.*

## Spike plan (what is measured first)

On a spike branch, not merged, the refill (1 (a)), `transfer_compartment` and the 3D membrane identity wired into
`_run_moving_partition` behind `can_remesh` for 3D serial:

- **S1. The rotating sphere** at h = 0.15 and 0.1 to t = 2: remesh count, per-remesh cost (refill, rebuild,
  transfer, solver rebuild separately), totals, fresh-mesh smallest dihedral and volume, and whether the next tangle
  comes at a similar interval (no remesh loop). Retires: the loop works in 3D; the fresh mesh's quality.
- **S2. A non-uniform normal front** (the 3D furrow's ring velocity on a ball in a box, with an outside species and a
  membrane species), without a slide: membrane triangle quality against time, against when the tetrahedra tangle.
  Retires decision 4's question: is the slide needed in the first increment, and how fast the triangles degrade.
- **S3. Netgen on degraded skeletons:** reproduce the probe's abort ("more elements on face"), record the skeleton's
  smallest triangle quality, sharpest fold and smallest triangle area at that point, and check which pre-check
  catches it; if none is reliable, run the refill in a forked child on rank 0 so an abort becomes a named stop.
- **S4. Scale:** the 3D image fixture (`tests/fixtures/simtask/image3d_SimID_274630052_0__0.simtask.xml`) or a
  synthetic segmented cell at about 500k tetrahedra: refill and transfer time, rank 0's peak memory.

## Not decided here

- **The lattice rebuild (1 (b)) and the hybrid surface remesh (1 (c))**, with the per-compartment sliver transfer
  (2 (b)) and a conservative surface supermesh (3 (b)): the routes if a slide cannot keep the membrane's triangles.
- **A 3D entropy corner rule** for normal-law fronts (ADR 026 is 2D), and curvature-dependent front laws.
- **Several moving membranes, topology changes** (division, fusion): stops.
- **A parallel remesh and transfer** (6 (c)), and patch remeshing (ADR 016, Not decided here).
- **MMG** as a surface and volume adapter (ADR 016, Not decided here): licence and packaging unchecked against ADR 008.
- **Faster linear solves for the 3D partition** (CG + AMG, as the extension took in ADR 027's implementation).

## References

- **This repository** at `fcdf62b`: `backend/moving_partition.py`, `backend/partition_remesh.py`,
  `backend/multi_compartment.py`, `backend/remesh_3d.py`, `backend/realize.py`, `backend/label_surfaces.py`,
  `backend/membrane_shape.py`, `backend/ale.py`, `backend/discrete.py`, `core/supermesh.py`,
  `core/supermesh_transfer_3d.py`, `core/surface_remap.py`, `core/surface_remap_mesh.py`,
  `core/region_remesh_netgen.py`, `runner.py`, `tests/test_moving_partition_remesh.py`,
  `tests/test_image_moving_3d.py`, `docs/modeling/conservative-surface-remap.md`, `ACKNOWLEDGEMENTS.md`; ADRs 010,
  012, 014, 015, 016, 025, 026, 027; the tracker's 3D moving-boundaries section.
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
  - *Use:* the image realization the 3D image partition starts from, and option 1 (b).
- **[Taubin 1995]** Taubin G. A signal processing approach to fair surface design. SIGGRAPH '95, 351–358.
  doi:10.1145/218380.218473.
  - *Not read here;* second hand through `ACKNOWLEDGEMENTS.md` (89–90).
  - *Use:* the smoothing in option 1 (b)'s `extract_boundary`.
- **[Jiao & Heath 2004]** Jiao X, Heath MT. Common-refinement-based data transfer between non-matching meshes in
  multiphysics simulations. *Int. J. Numer. Methods Eng.* 61:2402–2427 (2004). doi:10.1002/nme.1147.
  - *Not read; cited from memory,* its details unverified (the reviewer should check the citation).
  - *Use:* the surface supermesh of option 3 (b), not recommended now.
- **[Barrett, Garcke & Nürnberg 2008]** Barrett JW, Garcke H, Nürnberg R. On the parametric finite element
  approximation of evolving hypersurfaces in ℝ³. *J. Comput. Phys.* 227:4281–4307 (2008).
  doi:10.1016/j.jcp.2007.11.023.
  - *Not read; cited from memory,* its details unverified.
  - *Use:* option 4 (c), a tangential motion with good mesh properties, not recommended now.
- **[Van Oosterom & Strackee 1983]** The solid angle of a plane triangle. *IEEE Trans. Biomed. Eng.* BME-30(2):125–126.
  - *Not read here;* second hand through `membrane_shape.py` (21–23).
  - *Use:* the 3D shape check that decision 7 keeps.
