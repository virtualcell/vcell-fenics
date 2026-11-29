# ADR 025 — Moving boundaries on 2D image geometries

**Date:** 2026-11-29
**Status:** Proposed. Asked for by Jim on 2026-11-28 (issue #182: "are we ready to solve this?"; a spike, then
this note). Depends on PR #274, which moves the image refusal into the shared `check_moving_boundary`, so that a
`.vcml` and a SimulationTask are refused, or let through, alike.

**Builds on:**
- Issue #182 (*checked*, opened 2026-09-26): moving boundaries on image geometries are refused on both sides, and a
  plan in four phases: (1) one closed moving compartment with no holes, nothing inside or touching it, not cut by
  the image edge; (2) holes; (3) nested, non-moving compartments; (4) compartments cut by the image edge. A later
  comment: VCell's own moving-boundary solver refuses image geometries too
  (`MovingBoundaryFileWriter.getLevelFunction()`, as quoted there), so FEniCSx would be the only VCell solver for
  them. Another: a real user model (moving_bleb) has hit the refusal; vcell#2262 tracks VCell's messages.
- ADR 012 (*checked*, its decision headings): image realization, a label field, conforming boundaries, Netgen.
- ADR 014 (*checked*, `moving_partition.py` 1–24): a prescribed front on a multi-compartment partition. Every
  compartment and membrane moves together; a membrane without a velocity, and the box, are held fixed.
- ADR 015: each move carries every species' moments (cited through `moving_partition.py` 20–24, *checked*).
- ADR 016 (*checked*): the whole-partition remesh from its own boundary skeleton (decision 1), contact a stop
  (decision 5), a front that cannot advance a stop (decision 6), no traced segment far below `h` (decision 7), and
  2D serial only (decision 8).
- PR #274 (*checked*, branch `fix/vcml-moving-boundary` at `ae8b0c5`): `check_moving_boundary` in
  `pyvcell_bridge/simtask.py` (365–418), used by both loaders.

## Context

### What refuses today (*checked*)

- **vcell-fenics:** `check_moving_boundary` (`simtask.py` 379–384) refuses any geometry with an image subvolume,
  before anything is realized: "… on an image-based geometry (subvolumes …); the moving-boundary path does not yet
  run on images". Nothing else in the moving paths looks at the subvolume type (*checked* by searching
  `runner.py`, `moving_partition.py`, `partition_remesh.py`, `ale.py` for "image").
- **VCell:** `FenicsSolver.unsupportedReasons` (`vcell-core/src/main/java/org/vcell/solver/fenics/FenicsSolver.java`
  256–277 in the local `../vcell` at `3d2e8cc1cf`) adds "The FEniCSx solver does not yet run moving-boundary
  simulations on image-based geometries" for each image subvolume.

### The two moving paths (*checked* in `runner.py`)

A prescribed front goes one of two ways (`run_model`, 174–180, 245):
- **The single-domain ALE path** (`_run_moving`, 627): the species live on one subdomain, either the moving one or
  the volume a moving membrane encloses (ADR 013). Its 2D remesh (`ale._remesh`, 281–330) meshes the region from
  **one** closed boundary loop (`BulkBoundaryTrace.boundary_loop`, `core/surface_remap_trace.py` 69, through
  `ordered_membrane_loop`, which raises "membrane is not a single closed loop", `core/surface_remap_mesh.py` 70,
  79). Its 3D remesh is `remesh_3d.remesh_region_3d`, which rebuilds the region on a lattice padded around its
  bounding box (`remesh_3d.py` 324) with no box faces (108).
- **The moving partition** (`_moving_partition_membrane`, 793–800): one moving membrane and equations on more
  than one subdomain, through the multi-compartment solver (ADR 014). It remeshes the whole partition from its
  skeleton in 2D on one process only (`can_remesh`, 991; `partition_remesh.remesh_partition`, 149); elsewhere it
  runs until a move would tangle and stops. The skeleton remesh is tested on nested loops, a membrane ending on
  the box and a three-region junction (`tests/test_partition_remesh.py` 6, 117). The moving membrane itself
  must be one closed loop: its slide orders it with `ordered_membrane_loop` (`moving_partition.py` 272–277), in
  2D on one process. Other membranes are held fixed and checked for contact (`moving_partition.py` 162–168;
  `tests/test_moving_partition.py` 362).

So #182's phases 2 and 3 (holes, nested compartments) are already carried by the moving partition for analytic
geometries; the issue predates ADRs 014–016 (opened 2026-09-26; ADR 014 added 2026-11-09, ADR 016 2026-11-10,
*checked* in git). A nested static membrane inside a moving one is not refused for an analytic geometry, but no
test moves such a partition end to end (*checked*: the moving-partition tests' second membrane is a straight wall
in a contact-check unit test).

### Membrane species on a moving front (*checked*)

The moving partition carries diffusing membrane species that dilute with the membrane (ADR 014).
`check_moving_boundary` refuses non-diffusing ones (`simtask.py` 394–399) and those whose math lacks VCell's
`Dilution` (400–405), and non-diffusing species in any compartment (406–412).

### The spike (2026-11-28, not for merge)

moving_bleb (BioModel 294599465): an image geometry with two subvolumes (EC, Cyt), species A in EC and X, B on
the membrane `Cyt_EC_membrane`, the front `(sobj_Cyt1_EC0_velX, sobj_Cyt1_EC0_velY)`. Its `.vcml` was patched with
`Dilution="true"` and the front injected (pyvcell's reader drops it; the bug that PR #274 fixes), and the image
refusal was bypassed. At VCell's `h = 0.04` (132,062 cells):
- It ran through the moving partition unchanged: two remeshes at t = 1.4 (132,156 and 132,672 cells), then
  `FrontCannotAdvance` at t = 1.45: "a freshly remeshed mesh tangled on its first move, so the front folds or
  closes on itself there (vcell-fenics ADR 016 decision 6)".
- The cause is the model's front, not the image path. The front moves along the outward normal, and the segmented
  boundary has sharp concave corners (one turns by about 65° at t = 0, measured on the realized membrane); a front
  moving along its normal folds into a cusp at a valley once its displacement exceeds the valley's radius of
  curvature (ADR 016 decision 6). ADR 016 found the same in its spikes: at `h = 0.04` the image geometry and the
  35-tooth analytic recast both tangle at t ≈ 1.4–1.5 without a remesh (ADR 016 Context), and with remeshes the
  image run stopped by contact at t = 1.75 and the 35-tooth recast (at `h = 0.1`) by folding at t = 2.55 (its
  "Spike results"). The 2026-11-28 run includes decision 7, which ADR 016's image run did not; why it now stops
  by folding at t = 1.45 rather than by contact at t = 1.75 is *not established*.
- Found on the way: a `.vcml` moving boundary ran on its initial shape with no warning (pyvcell's reader drops
  the `<Velocity>`). Fixed by PR #274; moving_bleb's `.vcml` is now refused with the image reason.

## Decisions

1. **The scope: in 2D, an image geometry runs wherever an analytic geometry of the same shape runs.**
   - The image enters only through the realization (ADR 012), which gives each moving path the same objects it
     gets from an analytic geometry: tagged parent mesh, compartment and membrane submeshes, facet tags (*checked*:
     `realize_multi_compartment` takes "any analytic, box-touching or image geometry", `multi_compartment.py` 8).
     The spike ran moving_bleb so, unchanged.
   - **The options:**
     - **(a) Parity**, as above, with decision 2's refusals for the shapes neither path can carry, whatever the
       geometry's kind. Nested static compartments, holes on the partition path, membrane species with dilution,
       and MPI without remeshing are allowed as they are for analytic geometries.
     - **(b) #182's phase 1 only:** one closed moving compartment, no holes, nothing inside or touching it.
       This refuses for an image what is allowed for an analytic geometry of the same shape, and its reason (the
       phases 2–3 machinery) was written before ADRs 014–016.
   - *Recommendation: (a).*

2. **The refusals: by shape, from the realized geometry, for every geometry kind.**
   - After realization and before integration, the runner checks the realized moving membrane and refuses, each
     by name:
     - **"the moving membrane is not one closed curve"**, with what it is: several pieces (two cells sharing a
       label), or an open curve (a membrane cut by the image edge, #182 phase 4). Detected on the membrane submesh:
       every vertex on exactly two segments and one connected component. Today this surfaces as
       `ordered_membrane_loop`'s bare `ValueError`, at setup on the moving partition (2D, one process) and only
       at the first remesh on the single-domain path (*inferred* from where `ordered_membrane_loop` is called,
       `ale.py` 319, `moving_partition.py` 275).
     - **On the single-domain path only, "the moving region has N boundary loops"** (a hole, #182 phase 2):
       its remesh needs one (`ale._remesh`). Detected as the number of connected components of the region's
       exterior facets. The message says that species on both sides of the hole's membrane would take the moving
       partition, which carries it.
   - A front closer to the box or another membrane than `h` as built is not refused: the contact check already
     honours a narrow gap as built (`moving_partition.py` 162–168).
   - **The options:**
     - **(a) The realized geometry** in vcell-fenics, as above: one check for analytic and image geometries, on
       what is meshed. The smoothing of the label field (ADR 012) can join or split thin parts of a
       segmentation, so the voxels need not show the meshed topology (*inferred*).
     - **(b) The label image** before realization (connected components, edge contact, flood fill), in
       `check_moving_boundary`: earlier and cheaper, but a second definition of the shape beside the mesh's, and
       for images only.
     - **(c) Both.**
   - The image line in `check_moving_boundary` becomes a 2D-only refusal (decision 3).
   - *Recommendation: (a).* VCell's own pre-check is a follow-up (Not decided here).

3. **3D image geometries stay refused.**
   - `check_moving_boundary`'s image refusal is kept for `dim == 3`, its message naming 3D.
   - Why (*checked* unless marked):
     - the moving partition does not remesh in 3D (ADR 016 decision 8), and moving_bleb's image tangles in 2D
       without a remesh at t ≈ 1.4–1.5 (ADR 016 Context); a segmented surface's voxel-scale detail would make an
       early tangle likely in 3D too (*inferred*);
     - the single-domain 3D remesh's surface only approximates the old one and its transfer is globally, not
       locally, conservative (`remesh_3d.py` 1–40; #181);
     - its lattice is padded around the region with no box faces (`remesh_3d.py` 108, 324), so a region touching
       the box is outside its design (#182 item 3);
     - no 3D twin (#182's sphere) has been run.
   - **The options:** (a) keep refused; (b) allow the single-domain path in 3D, measured against the sphere twin.
   - *Recommendation: (a)*, until a 3D ADR (ADR 016 decision 8's items).

4. **Membrane species are in scope, as for an analytic geometry.**
   - Diffusing membrane species with VCell's `Dilution` ride the moving partition (ADR 014); the existing
     refusals stand (Context). moving_bleb's X and B ran so in the spike.
   - *Recommendation: yes.*

5. **The tests.**
   - **The rasterized twin** (#182's verification): the furrow disk, and a disk under a uniform outward front,
     rasterized into a label image at three voxel sizes and run against the analytic geometry with the same
     front, `h` and `Δt`, through both paths (species inside only; species inside, outside and on the membrane).
     Asserted: the area and centroid over time, and each species' total, approach the analytic run's as the
     voxel size shrinks; the rates are measured and recorded, not asserted, since the realization's error in
     the voxel size is not established (*inferred* that it is first order at a staircase-smoothed boundary).
   - **Conservation:** each species' total across forced remeshes of an image partition, to ADR 016's tolerance
     (`1e-12` of its scale, `partition_remesh.py` 52).
   - **The refusals** of decisions 2 and 3, through the runner and both loaders: two cells on one label; a cell
     cut by the image edge; a hole on the single-domain path; a 3D image. And a nested static compartment inside
     a moving image cell, which runs (decision 1 (a)).
   - **moving_bleb, measured, not asserted** (an integration test with its own document, `Dilution` set): it runs
     through the remeshes to `FrontCannotAdvance`; the time of the stop and the remeshes recorded.
   - **The `.vcml` and SimulationTask paths:** a 2D image moving model is let through by both (PR #274's shared
     check).
   - *Recommendation: yes.*

## Not decided here

- **VCell's side:** lifting the image clause of `FenicsSolver.unsupportedReasons` (`FenicsSolver.java` 269–277)
  for 2D, a pre-check of the shapes of decision 2, and the messages of vcell#2262. A follow-up in `../vcell` once
  this lands.
- **A moving membrane cut by the image edge** (#182 phase 4): a front with a fixed part on the box.
- **3D** (decision 3).
- **Fronts that fold at a segmentation's corners** (the spike): a curvature term in the front law (ADR 019
  decision 4 names it as a later remedy) is the model's choice; smoothing the realized shape beyond ADR 012's is
  not proposed.
- **Why moving_bleb now stops at t = 1.45 by folding** rather than at t = 1.75 by contact (Context).
- **A comment on #182** with the spike's result: on Jim's word.

## References

- Gibson, S. F. F. (1998). Constrained elastic surface nets: generating smooth surfaces from binary segmented data.
  *MICCAI 1998*, LNCS 1496, 888–898. *Cited second hand*, through `ACKNOWLEDGEMENTS.md` (87) and ADR 012 (49, VTK
  SurfaceNets); the image realization this note relies on.
- Schöberl, J. (1997). NETGEN: an advancing front 2D/3D-mesh generator based on abstract rules. *Computing and
  Visualization in Science* 1, 41–52. *Cited second hand*, through `ACKNOWLEDGEMENTS.md` (160) and ADR 008; the
  mesher of the realization and of both 2D remeshes.
- Issue virtualcell/vcell-fenics#182 and virtualcell/vcell#2262 (*read*, #182 in full; #2262 as quoted in #182).
