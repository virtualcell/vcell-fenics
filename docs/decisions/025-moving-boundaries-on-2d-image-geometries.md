# ADR 025 — Moving boundaries on image geometries: 2D, and 3D on the single-domain path

**Date:** 2026-11-29, revised 2026-11-29 after an independent review (11 findings, addressed below)
**Status:** Accepted (Jim, 2026-12-10): 1 (a), parity in 2D; 2 (a), the realized geometry; **3 (b), the 3D
single-domain path allowed, measured against a sphere twin** (not the recommendation, which was (a)); 4, membrane
species in scope; 5, the tests. Decisions 1, 2, 3 and 5 and the title are amended to match 3 (b), marked "Amended
2026-12-10"; a second independent review of the amendments (Review, second round) added decisions 3.1 and 3.2, **accepted (Jim,
2026-12-10): 3.1 (b), remesh on rank 0** (not the recommendation, which was (a)), **3.2 (a), libsupermesh in the 3D
remesh**. Asked for by Jim on 2026-11-28 (issue #182: "are we ready to solve this?"; a spike, then
this note). Builds on PR #274 (merged 2026-12-09, `e333f3d`), which moves the image refusal into the shared `check_moving_boundary`, so that a
`.vcml` and a SimulationTask are refused, or let through, alike.

**Builds on:**
- Issue #182 (*checked*, opened 2026-09-26): moving boundaries on image geometries are refused on both sides, and a
  plan in four phases: (1) one closed moving compartment with no holes, nothing inside or touching it, not cut by
  the image edge; (2) holes; (3) nested, non-moving compartments; (4) compartments cut by the image edge. It asks
  for the refusals "VCell before the run, and vcell-fenics as the backstop". A later comment: VCell's own
  moving-boundary solver refuses image geometries too (`MovingBoundaryFileWriter.getLevelFunction()`, as quoted
  there), so FEniCSx would be the only VCell solver for them. Another: a real user model (moving_bleb) has hit
  the refusal; vcell#2262 tracks VCell's messages.
- ADR 012 (*checked*, its decision headings): image realization, a label field, conforming boundaries (VTK
  SurfaceNets), Netgen.
- ADR 013 decision 4 (cited through `backend/geometry.py` 510–580, *checked*): a volume driven by its membrane is
  bounded by that membrane alone.
- ADR 014 (*checked*, `moving_partition.py` 1–24): a prescribed front on a multi-compartment partition. Every
  compartment and membrane moves together; a membrane without a velocity, and the box, are held fixed.
- ADR 015: each move carries every species' moments (cited through `moving_partition.py` 20–24, *checked*).
- ADR 016 (*checked*): the whole-partition remesh from its own boundary skeleton (decision 1), contact a stop
  (decision 5), a front that cannot advance a stop (decision 6), no traced segment far below `h` (decision 7,
  analytic contours only, below), and 2D serial only (decision 8).
- PR #274 (*checked*, merged as `e333f3d`; the code is unchanged from `ae8b0c5`): `check_moving_boundary` in
  `pyvcell_bridge/simtask.py` (365–418), called by `cli.load_vcml` (213) and the SimulationTask check (331).

## Context

### What refuses today (*checked*)

- **vcell-fenics:** `check_moving_boundary` (`simtask.py` 379–384) refuses any geometry with an image subvolume,
  before anything is realized: "… on an image-based geometry (subvolumes …); the moving-boundary path does not yet
  run on images". Nothing else in the moving paths looks at the subvolume type (*checked* by searching
  `runner.py`, `moving_partition.py`, `partition_remesh.py`, `ale.py` for "image").
- **A gap:** `cli.load_pair` (251–288), the native and math+geom YAML pair, never calls `check_moving_boundary`, so
  a pair with an image subvolume and a moving surface is not refused today; it runs.
- **VCell:** `FenicsSolver.unsupportedReasons` (`vcell-core/src/main/java/org/vcell/solver/fenics/FenicsSolver.java`
  273–278 in the local `../vcell` at `3d2e8cc1cf`) adds "The FEniCSx solver does not yet run moving-boundary
  simulations on image-based geometries" for each image subvolume of a moving-membrane math.

### The two moving paths (*checked* in `runner.py`)

A prescribed front goes one of two ways (`run_model`, 174–180, 245):
- **The single-domain ALE path** (`_run_moving`, 646): the species live on one subdomain, either the moving one or
  the volume a moving membrane encloses (ADR 013). `assemble` refuses, through `cross_validate`
  (`assemble.py` 89–91) and `_moving_surface_diagnostics` (`geometry.py` 510–580), a volume carrying equations
  whose boundary includes a box face or another surface besides its moving membrane. Its 2D remesh
  (`ale._remesh`, 281–330) meshes the region from **one** closed boundary loop: for a VCell front, whose mesh is
  the enclosed volume, `BulkBoundaryTrace.boundary_loop()` (`ale.py` 316; `core/surface_remap_trace.py` 69),
  which orders it with `ordered_membrane_loop` and its "membrane is not a single closed loop"
  (`core/surface_remap_mesh.py` 70, 79). Its 3D remesh is `remesh_3d.remesh_region_3d`, which rebuilds the region
  on a lattice padded around its bounding box (`remesh_3d.py` 324) with no box faces (108).
- **The moving partition** (`_moving_partition_membrane`, 793–800): one moving membrane and equations on more
  than one subdomain, through the multi-compartment solver (ADR 014). It remeshes the whole partition from its
  skeleton in 2D on one process only (`can_remesh`, 1017; `partition_remesh.remesh_partition`, 149); elsewhere it
  runs until a move would tangle and stops. The skeleton remesh is tested on nested loops, a membrane ending on
  the box and a three-region junction (`tests/test_partition_remesh.py` 6, 117). The moving membrane must be one
  closed loop for the slide (`ordered_membrane_loop`, `moving_partition.py` 272–277) and for the contact check
  (set up at 324–339, used at 432–434), and both exist only in 2D on one process: under MPI neither runs, for any geometry.

So of #182's phases 2 and 3, the moving partition already carries one kind of hole: **another subvolume with its
own, static membrane** (a nucleus inside the cell), held fixed and checked for contact. It is not refused for an
analytic geometry, but no test moves such a partition end to end (*checked*: the moving-partition tests' second
membrane is a straight wall in a contact-check unit test, `tests/test_moving_partition.py` 362). It does **not**
carry the hole most common in a segmentation, **a pocket of the outside label inside the cell**: the moving
membrane is then two loops, which `ordered_membrane_loop` refuses (above). The issue predates ADRs 014–016 (opened
2026-09-26; ADR 014 added 2026-11-09, ADR 016 2026-11-10, *checked* in git).

**Islands.** The label field's clean-up absorbs only pieces that smoothing severed: a subvolume with more pieces
than it has in the image loses its smallest excess pieces, each under 2% of the subvolume (`labels.py` 148,
152–174). An island present in the raw image (segmentation noise) is kept (*checked*), so the moving cell's label
in several pieces makes its membrane several loops.

*Amended 2026-12-10 (implementation):* that holds only for islands about `h` across or larger. The label field is
resampled and smoothed at ≈ `h` (`labels.py` 330–358, `smoothed_label_grid`), so a raw island well under `h`
vanishes from the realized geometry, with a warning ("subvolume … has 1 connected piece(s) at h = … (2 in the
image)"), and the run goes on with one closed cell; a larger island is kept and refused (decision 2). The tests
check both (`tests/test_image_moving_boundary.py`: a one-voxel island at `h = 0.5` runs with the warning; an
island about 1 across is refused as a second piece).

### Membrane species on a moving front (*checked*)

The moving partition carries diffusing membrane species that dilute with the membrane (ADR 014).
`check_moving_boundary` refuses non-diffusing ones (`simtask.py` 394–399) and those whose math lacks VCell's
`Dilution` (400–405), and non-diffusing species in any compartment (406–412). On a segmented front the dilution
`ρ ∇_Γ·v_Γ` is the front's normal speed times the curvature, which is rough at the voxel scale, and the front reads
an area-weighted facet normal (`moving_partition.py` 6–7). The totals do not depend on it (each move carries the
moments, ADR 015); the local values do (*inferred*).

### The spike (2026-11-28, not for merge)

moving_bleb (BioModel 294599465): an image geometry with two subvolumes (EC, Cyt), species A in EC and X, B on
the membrane `Cyt_EC_membrane` (A + X → B, so X + B is conserved on the membrane), the front
`(sobj_Cyt1_EC0_velX, sobj_Cyt1_EC0_velY)`. Its `.vcml` was patched with `Dilution="true"` and the front injected
(pyvcell's reader drops it; the bug that PR #274 fixes), and the image refusal was bypassed. At VCell's
`h = 0.04` (132,062 cells), output every 0.1:
- It ran through the moving partition unchanged: two remeshes at t = 1.4 (132,156 and 132,672 cells), then
  `FrontCannotAdvance` at t = 1.45: "a freshly remeshed mesh tangled on its first move, so the front folds or
  closes on itself there (vcell-fenics ADR 016 decision 6)".
- **X + B** stayed at 2404.33096961 to 1.5e-14 relative from t = 0 to t = 1.4, the last output, written after
  the first remesh (read from the bundle's `stats`). X and B stayed positive (min X ≥ 8.5; min B rose from its
  initial 1e-5). No measure of oscillation along the membrane was taken.
- **Why it stops** (*inferred*): the front moves along the outward normal, and the segmented boundary has sharp
  concave corners (one turns by about 65° at t = 0, measured on the realized membrane); a front moving along its
  normal folds into a cusp at a valley once its displacement exceeds the valley's radius of curvature (ADR 016
  decision 6). ADR 016 found the same kind of stop on moving_bleb's shapes: at `h = 0.04` the image geometry and
  the 35-tooth analytic recast both tangle at t ≈ 1.4–1.5 without a remesh (its Context).
- **Not explained:** ADR 016's spike carried the image run by remeshes at t = 1.6 and 1.7 to contact at t = 1.75.
  That spike had no stop for a fresh mesh that tangles (decision 6 came after it; on the 35-tooth recast it
  remeshed "20+ times" instead), so where this run stops, it would have remeshed again; that may account for part
  of the difference (*inferred*). Its first tangle came at t = 1.6, this run's at t = 1.4, which is not explained:
  its `Δt` is not recorded in ADR 016, and ADR 016's decision 7 does not apply to images (it is in
  `realize._netgen_box_with_contours`, 620–657, the analytic contour path).
- Found on the way: a `.vcml` moving boundary ran on its initial shape with no warning (pyvcell's reader drops
  the `<Velocity>`). Fixed by PR #274; moving_bleb's `.vcml` is now refused with the image reason.

## Decisions

1. **The scope: in 2D, an image geometry runs wherever an analytic geometry of the same shape runs.**
   - The image enters only through the realization (ADR 012), which gives each moving path the same objects it
     gets from an analytic geometry: tagged parent mesh, compartment and membrane submeshes, facet tags (*checked*:
     `realize_multi_compartment` takes "any analytic, box-touching or image geometry", `multi_compartment.py` 8).
     The spike ran moving_bleb so, unchanged.
   - *Amended 2026-12-10 (decision 3 (b)):* in 3D an image runs on the single-domain path, the species in the
     volume the front encloses (ADR 013), as an analytic geometry does; a 3D image on the moving partition
     (species outside the cell or on its membrane) stays refused (decision 3).
   - **The options:**
     - **(a) Parity**, as above, with decision 2's refusals for the shapes neither path can carry, whatever the
       geometry's kind. A static subvolume with its own membrane inside the cell, membrane species with dilution,
       and MPI without remeshing (and, as for analytic geometries, without the slide and the contact check) are
       allowed.
     - **(b) #182's phase 1 only:** one closed moving compartment, no holes, nothing inside or touching it.
       This refuses for an image what is allowed for an analytic geometry of the same shape, and its reason (the
       phases 2–3 machinery) was written before ADRs 014–016.
   - *Recommendation: (a).*

2. **The refusals: by shape, from the realized geometry, in the runner, for every geometry kind and loader.**
   - After realization and before assembly, the runner checks the moving membrane and refuses unless it is **one
     closed curve**, naming what it is instead:
     - **several closed loops, one inside another:** "the cell's region has N holes (pockets of `<outside>`
       inside `<inside>`)";
     - **several closed loops side by side:** "`<inside>` is in N pieces", with their areas, so that a speck of
       segmentation noise is visible as such;
     - **an open curve:** "the moving membrane ends on the box (the image edge)" (#182 phase 4).
   - **How, under MPI too:** the membrane submesh is 1D and small. Each rank sends its owned segments, as pairs
     of global vertex indices with their coordinates, to rank 0; rank 0 counts each vertex's segments (two for a
     closed curve) and the connected components, tells nesting from side by side by point-in-polygon, and
     broadcasts the verdict. This is one check for serial and parallel runs, independent of the slide.
   - **In 3D** (*amended 2026-12-10*, for decision 3 (b)): the same check, written once for both dimensions,
     reads the moving membrane as a surface: one closed surface (each edge on exactly two triangles, one
     connected component). Several components are refused by name as pieces, or as pockets when one encloses
     another (point in polyhedron); an edge on one triangle only is a surface ending on the box (the image edge),
     which `remesh_3d`'s padded lattice cannot carry (decision 3). An edge on more than two triangles (two parts
     of the region touching along an edge, which voxel corners can produce) is refused as "the surface touches
     itself". Under MPI the check is made on rank 0 with global vertex indices, as in 2D.
   - **Why pockets and pieces are refused in 3D** (*second review*): in 2D for want of a per-loop slide and
     contact check; in 3D the single-domain path has neither even for one surface, and `remesh_3d` rebuilds from
     the mesh's own boundary with no single-component assumption found. The 3D refusal is a choice, to keep one
     shape rule in both dimensions until a several-surface region is tested; it says so.
   - **Thin features in 3D** (decision 3): the check also measures `local_thickness` on the realized surface and
     refuses a region thinner than the remesh can carry, naming it as the image's feature.
   - The existing refusal of a single-domain volume bounded by more than its moving membrane (ADR 013,
     `geometry.py` 510–580) stays as it is; a hole that is another subvolume is refused there on the
     single-domain path and carried on the moving partition.
   - A front closer to the box or another membrane than `h` as built is not refused: the contact check already
     honours a narrow gap as built (`moving_partition.py` 162–168).
   - **Pockets and islands are refused, not repaired.** Carrying a membrane of several loops needs a slide and a
     contact check per loop; absorbing raw islands of the moving cell's label would change the user's geometry.
     Both are listed in Not decided here.
   - **The options:**
     - **(a) The realized geometry**, in the runner, as above: one check for analytic and image geometries and
       for every loader (it also closes `load_pair`'s gap), on what is meshed. The smoothing of the label field
       can join or split thin parts of a segmentation, so the voxels need not show the meshed topology
       (*inferred*; `labels.py` 334–358 warns when pieces merge or split).
     - **(b) The label image** before realization (connected components, edge contact, flood fill), in
       `check_moving_boundary`: earlier and cheaper, but a second definition of the shape beside the mesh's, for
       images only, and not reached by `load_pair`.
     - **(c) Both.**
   - **What users see until VCell's side lands:** #182 asked for VCell to refuse first. Until a VCell pre-check
     exists (Not decided here), a model outside this scope is refused by the solver after submission, after
     realization, as a failed run with these messages.
   - *Recommendation: (a).*

3. **3D image geometries: the single-domain path allowed, measured against a sphere twin; the moving partition
   refused** (*amended 2026-12-10*: Jim chose (b)).
   - **Allowed:** a 3D image with a prescribed front whose species live in the volume it encloses, on the
     single-domain ALE path (`_run_moving`, ADR 013), with its 3D remesh (`remesh_3d.remesh_region_3d`) when the
     mesh degrades, as for an analytic geometry. Decision 2's check, in its 3D form, runs first.
   - **Refused, in the runner, before realization:** a 3D image on the moving partition (species outside the
     cell or on its membrane), so the SimulationTask, `.vcml` and pair loaders all meet it. The image line leaves
     `check_moving_boundary`.
   - **What the 3D path does not give today** (*checked* unless marked):
     - **Local conservation across a remesh.** The transfer interpolates and rescales the total by one factor
       (`core/bulk_remap_mesh.remap_bulk_function_3d`, 94–116; `remesh_3d.py` 40–41; #181). The conservative
       transfer the 2D partition uses, libsupermesh (`core/supermesh.py`, ADR 016 decisions 3 and 9), already
       intersects tetrahedra and is tested at `d = 3` (total to 1e-12, linear fields reproduced, a lumped variant
       that stays non-negative: `tests/test_core_supermesh.py` 31, 54); it is not wired into the 3D remesh. #181
       predates it and still lists it as an option. What wiring it in leaves is #181's item 2: `remesh_3d` keeps
       the old *volume*, not the old boundary (SurfaceNets on a sampled signed distance, a partial vertex snap,
       then every boundary node offset to restore the volume, `_restore_volume`, 223–250), so Ω_new and Ω_old
       differ by slivers about a lattice cell thick, whose mass a projection over Ω_old ∩ Ω_new loses or leaves
       empty. Decision 3.2.
     - **MPI.** `remesh_region_3d` is serial (`remesh_3d.py` 86): it builds the surface from each rank's own
       exterior facets (253–271) and locates lattice nodes in the local mesh only (333–335). `_run_moving` has no
       process-count guard (`runner.py` 646–760), unlike the partition's `can_remesh` (1017), so under `mpiexec` a
       3D run would go to its first remesh and then fail (*inferred*). Decision 3.1.
     - **Thin features.** Every 3D remesh raises `PinchOffError` where the region is thinner than twice the mesh
       floor, i.e. under `h` (`remesh_3d.py` 93–100), with a message about "a neck closing toward a split". A
       thin protrusion of a segmentation is not a closing neck; it would stop the run at its first remesh with
       that message. Decision 2's 3D check therefore measures `local_thickness` at `t = 0` and refuses, naming
       the image's thin feature and the `h` that would carry it.
     - **Size.** Realization meshes the whole box, up to `_MAX_IMAGE_TETS` = 4M tetrahedra (`realize.py` 101),
       and `remesh_3d` builds a lattice over the region's bounding box at a spacing down to `h/4` with point
       location on every node, in serial (`remesh_3d.py` 328–335): a cell 100 `h` across is about 64M lattice
       nodes (*inferred*). The 3D furrow tests cover a ball of radius ≈ 5.5 at `h = 1`. The run's log states the
       lattice size before each remesh; a limit is set from decision 5's measurement, not guessed here.
     - Its remeshed surface only approximates the old one, and its lattice has no box faces (`remesh_3d.py` 108,
       324): a region touching the box is refused (decision 2; ADR 013's check refuses a box face on this path
       already, `geometry.py` 510–580).
   - **Why the partition stays refused in 3D:** it does not remesh in 3D (ADR 016 decision 8), so a segmented
     front would run only until its first tangle; and it has no 3D slide or contact check (`moving_partition.py`
     274, 324–339).
   - **The options** (as proposed): (a) keep 3D refused; (b) allow the single-domain path in 3D, measured against
     the sphere twin. *Recommendation was (a)*, until a 3D ADR (ADR 016 decision 8's items); **Jim chose (b).**

   **3.1. MPI on the 3D single-domain path** (*accepted 2026-12-10: Jim chose (b)*).
   - **(a) Refuse a 3D moving run on more than one process,** by name, before realization, for analytic and image
     geometries alike (the same gap exists for an analytic 3D front today), until the remesh is parallel.
   - **(b) Remesh on rank 0:** gather the mesh, remesh and transfer there, and distribute the new mesh. The
     image realization already meshes serially on rank 0 (`realize.py` 99), so this has a precedent; it costs a
     gather per remesh.
   - *Recommendation was (a)* now, with (b) as the follow-up once 3.2 lands; **Jim chose (b).** So under MPI a 3D
     single-domain remesh gathers the region's mesh and every transferred field to rank 0, remeshes and makes
     3.2's transfer there, and distributes the new mesh and fields (as the image realization distributes its
     mesh, `realize.py` 99). It applies to analytic and image geometries alike, so it also closes today's gap for
     an analytic 3D front under MPI. The gather is recorded in the run's log with its size; a run whose gathered
     mesh would exceed the serial realization's limit (`_MAX_IMAGE_TETS`) is refused by name.

   **3.2. A locally conservative 3D transfer** (*accepted 2026-12-10: (a)*; the project's goal is local
   conservation in 2D and 3D).
   - **(a) Wire libsupermesh into the 3D remesh in this ADR's implementation,** for analytic and image
     geometries: `core/supermesh.py`'s projection over Ω_old ∩ Ω_new, with the slivers' mass corrected on the
     boundary layer only (#181's option (c): the boundary cells take the difference, the interior is untouched),
     the lumped variant by default for positivity (as the 2D partition's transfer allows, ADR 016 decision 3),
     and the correction's size logged at each remesh. Acceptance as #181's (linear fields exact and the total to
     round-off on coinciding domains; the 3D furrow's correction confined to the boundary layer), and the
     memory at image scale measured (ADR 016 decision 8 records a 132k → 105k tetrahedra spike in 6.8 s, memory
     untested at scale; the kernel allocates every candidate pair).
   - **(b) Ship the 3D image path with the global rescale,** recorded as its approximation, and do (a) under
     #181 as its own increment.
   - *Recommendation: (a).* The kernel exists and is tested in 3D; the remaining work is the sliver correction
     and wiring, not a new transfer, and without it every 3D moving row stays globally conservative only.
   - *Amended 2026-12-10 (implementation, after its independent review):*
     - **The projection per field** follows ADR 016 decision 3's rule, which "as the 2D partition's transfer allows"
       refers to: the consistent projection, or the lumped variant for a non-negative field the consistent one would
       make negative (below `-1e-12` of its maximum). So #181's linear exactness holds by default; the lumped variant
       is normalized by each node's covered mass, and a new node outside the old region takes its nearest covered
       neighbour's value.
     - **The slivers' mass is put back where it was lost** (*decided by Jim, 2026-12-10: local redistribution*, over
       one factor on the boundary layer). Each old node's mass outside the new region, `(m_old_i − Σ_j B_ji)·c_i`
       (exactly the old field's mass in the old-only sliver, node by node), is added to the nearest new boundary nodes
       facing its way (outward normals agreeing, so no mass crosses a narrow groove or neck) within two boundary edges
       of the nearest such: 8 of them in proportion to their lumped masses, widened to 16 or 32 if 8 would raise a
       node by more than a quarter of the field around it. The lumped variant's extrapolated mass,
       `m_j c_j − (B c_old)_j`, is taken from node `j`'s own neighbourhood (the nodes sharing a cell with it) in
       proportion to what each still holds, never more than a node holds, the rest from the next ring out (at most
       three).
       The consistent projection needs no taking back: its total is the overlap's mass exactly. The total is restored
       with no factor, nodes away from the slivers are untouched (to round-off), and the lumped variant stays
       non-negative. Measured on the 3D furrow's forced remeshes (h = 1): every remesh took this path; the largest
       node change is 2.8–5.2 % (analytic) and 3.5–7.3 % (voxel-0.5 image) of the field's maximum, at the slivers,
       where the layer factor changed every layer node by 0.1–0.2 %; the largest increment 3.1–9.3 % and 5.1–7.9 % of
       the field around the receiving node (bound 25 %). Spreading over the nearest new nodes of any kind
       rather than boundary nodes only would halve the largest change but reach further inward (measured on a test
       ball); not taken.
     - **The layer factor is the fallback only** (two paths in all): if the local correction cannot be made (a debt
       unmet within three rings, an increment over the bound even with 32 receivers, a lumped field of both signs, or
       the total missed by more than `1e-12` of `Σ m |c|`), the boundary layer (the new nodes not wholly covered or on
       the boundary) is scaled by one factor within [0.5, 2]; past it, a positive deficit scales the layer by 2 and adds
       the rest by mass, a negative one scales the whole field, a zero field takes a uniform addition. The log names
       the path taken.
     - **The layer is most of a 3D remesh's nodes** (60–83 %): the remesh multiplies the node count 6.7–8.7× with a
       surface from SurfaceNets at half the lattice spacing, so boundary nodes are 58–74 % of the new nodes. Recorded,
       not changed (Not decided here).
     - **The thickness check** (decision 2 in 3D) applies to every 3D moving region, analytic ones and runs that may
       never remesh included: whether a run remeshes is not known at its start.

4. **Membrane species are in scope, as for an analytic geometry.**
   - Diffusing membrane species with VCell's `Dilution` ride the moving partition (ADR 014); the existing
     refusals stand (Context).
   - Evidence: in the spike, X + B was kept to 1.5e-14 relative through t = 1.4, across a remesh, and both
     stayed positive (Context). The local effect of a rough curvature on the dilution is measured by decision 5's
     twin, not assumed.
   - *Recommendation: yes.*

5. **The tests.**
   - **The rasterized twin** (#182's verification): the furrow disk, and a disk under a uniform outward front,
     rasterized into a label image and run against the analytic geometry with the same front, `h` and `Δt`,
     through both paths (species inside only; species inside, outside and on the membrane).
     - **Voxel sizes** `2h`, `h` and `h/2`, with `h` fixed. Above `h` the voxels limit the shape; below it the
       realization at `h` does, so the difference is expected to level off (*inferred*).
     - **Asserted:** the differences from the analytic run (area and centroid over time, each species' total,
       and the membrane species' L2 difference on the analytic membrane) do not grow from `2h` to `h` to `h/2`;
       at `h/2` each is within the analytic run's own change from `h` to `h/2` (its discretisation error), so an
       image run is as good as the mesh allows. Rates measured and recorded, not asserted.
   - **Conservation:** each species' total across forced remeshes of an image partition, to ADR 016's tolerance
     (`1e-12` of its scale, `partition_remesh.py` 52).
   - **A static subvolume inside a moving image cell** (a nucleus), and its analytic twin: both run through a
     forced remesh; totals kept as above; the contact stop fires against the nested membrane when the front is
     driven onto it.
   - **The 3D twin** (*amended 2026-12-10*, decision 3 (b); revised after the second review): a uniform outward
     front on a centred ball is an exact dilation, so it never triggers a remesh, and a uniform field is copied
     exactly; it would show nothing. Instead: the 3D furrow's front (`tests/test_moving_boundary_run.py` 162,
     183, which does remesh) on a ball with a **non-uniform** initial species, rasterized at voxel sizes `2h`,
     `h` and `h/2`, against the analytic ball, plus one run with remeshes forced at fixed times. Asserted as the
     2D twin for the volume, the centroid, the waist and the species field; the **uncorrected** transfer's mass
     change at each remesh logged (as #181's table did with `conserve=False`), since the rescaled total is exact
     by construction. Under 3.2 (a), the boundary-layer correction's size is asserted small instead.
   - **Thin features:** a 3D image with a protrusion thinner than `h` is refused at `t = 0` by decision 2's
     check, not stopped at its first remesh.
   - **Under MPI** (3.1 (b)): the 3D furrow, analytic and rasterized, run under `mpiexec -n 2` through at least
     one remesh on rank 0; the result agrees with the serial run to the transfer's tolerance (same rank-0 remesh,
     so the same mesh), and every species' total is kept across the remesh.
   - **The 3D transfer** (3.2 (a)): #181's acceptance — linear fields reproduced and the total kept to round-off
     on coinciding domains with no rescale; the 3D furrow's boundary-layer correction logged and small, the
     interior untouched; non-negative under the lumped variant; the transfer's time and peak memory at the
     largest test mesh recorded.
   - **The refusals** of decisions 2 and 3, through the runner and all three loaders: a pocket of the outside
     label inside the cell; two cells on one label, and an island about `h` across (*amended 2026-12-10
     (implementation)*: a one-voxel island under `h` is dropped by the realization with a warning, and that run
     goes on; see Context, Islands); a cell cut by the image edge; in 3D,
     the same three as surfaces, and a 3D image on the moving partition. Decision 2's check is also run under `mpiexec -n 2` (as `tests/test_realize_mpi.py` runs realization),
     refusing the same shapes and letting a closed one through to its first output.
   - **moving_bleb, measured, not asserted** (an integration test with its own document, `Dilution` set): it runs
     through the remeshes to `FrontCannotAdvance`; the time of the stop, the remeshes and X + B recorded.
   - **The `.vcml`, SimulationTask and pair paths:** a 2D image moving model, and a 3D one with species inside
     only, are let through by all three.
   - *Recommendation: yes.*

## Not decided here

- **The 3D remesh's node multiplication** (6.7–8.7×, its surface from SurfaceNets at half the lattice spacing), a
  cost of its own and why the boundary layer is most of the mesh (decision 3.2's implementation amendment).

- **VCell's side:** lifting the image clause of `FenicsSolver.unsupportedReasons` (`FenicsSolver.java` 273–278)
  for 2D, a pre-check of decision 2's shapes, and the messages of vcell#2262. A follow-up in `../vcell` once
  this lands.
- **A moving membrane of several loops** (pockets, several cells): a slide and a contact check per loop.
- **Absorbing raw islands** of the moving cell's label below a size.
- **A moving membrane cut by the image edge** (#182 phase 4): a front with a fixed part on the box.
- **3D on the moving partition** (no 3D partition remesh, slide or contact check): a 3D ADR. Local
  conservation of the 3D remesh is decision 3.2.
- **Fronts that fold at a segmentation's corners** (the spike): a curvature term in the front law (ADR 019
  decision 4 names it as a later remedy) is the model's choice; smoothing the realized shape beyond ADR 012's is
  not proposed.
- **Why moving_bleb's first tangle moved from t = 1.6 to t = 1.4** since ADR 016's spike (Context).
- **A comment on #182** with the spike's result: on Jim's word.

## Review

An independent reviewer, who had not seen the author's conclusions, read the first draft and its cited sources
(2026-11-29). Each finding was checked in the source before it was acted on. Its findings and what was done:

| # | Severity | Finding | Done |
|---|---|---|---|
| 1 | major | The proposed "the moving region has N boundary loops" refusal never fires: `_moving_surface_diagnostics` already refuses a single-domain volume bounded by a box face or another surface, and a same-label pocket is refusal 1's case. | Confirmed (`geometry.py` 510–580, `assemble.py` 89–91). Refusal dropped; the existing check cited (decision 2, Context). |
| 2 | major | "Holes on the partition path are allowed" overstates: only a hole that is another subvolume with its own membrane is carried; a pocket of the outside label makes the membrane two loops, and "two cells sharing a label" misdescribes it. Raw islands? | Confirmed. Context separates the two kinds of hole; decision 2 names pockets, pieces and open curves separately and refuses pockets and islands; `drop_fragments` checked: it absorbs only pieces smoothing severed, so raw islands are kept. Repair listed in Not decided here. |
| 3 | major | `cli.load_pair` never calls `check_moving_boundary`, so the 3D refusal has no home on the native path. | Confirmed (`cli.py` 251–288). The 3D refusal and decision 2's checks move to the runner, for all loaders; the gap is noted in Context. |
| 4 | major | Under MPI the slide and contact check do not run, so a membrane in pieces is not detected; the proposed check needs a parallel definition; no MPI test. | Confirmed (`moving_partition.py` 272, 406). Decision 2 gathers the membrane's segments to rank 0; an `mpiexec -n 2` test added (decision 5). |
| 5 | major | With `h` fixed, the twin's difference levels off once voxels are below `h`; say how `h` relates to the voxel sizes and what is asserted. | Agreed (*inferred*, as the reviewer said). Voxels `2h`, `h`, `h/2`; non-growth and a bound by the analytic run's own `h`-to-`h/2` change asserted. |
| 6 | minor–major | Dilution on a segmented front: the curvature is noisy; decision 4 rested on "it ran". Give X + B across the remeshes, sign, and a twin tolerance. | Read from the spike's bundle: X + B to 1.5e-14 through t = 1.4, across the first remesh; both positive. Oscillation not measured (said so). Twin asserts the membrane species' L2 difference. |
| 7 | minor | Citations: the Java image clause is 273–278; `ale.py` 319 is the codim-1 branch, a VCell front reaches `boundary_loop()` at 316. | Confirmed; both corrected. |
| 8 | minor | Parity vs 3D: a 3D analytic moving partition runs, so the 3D image refusal is a choice. | Agreed; decision 1 says parity is 2D by choice. |
| 9 | minor | A nested static compartment has no end-to-end test; assert conservation and contact against it, with an analytic twin. | Added to decision 5. |
| 10 | minor | #182 asked for a VCell pre-check first; until then users fail after submission. | Said in decision 2. |
| 11 | minor | "The model's front, not the image path" is asserted while the t = 1.75 → 1.45 change is unexplained; check ADR 016's spike parameters. | Marked *inferred*. Checked: ADR 016's spike had no decision 6 stop (it remeshed again where this run stops), and its decision 7 does not apply to images (the first draft wrongly said this run differed by it); its `Δt` is not recorded, so the earlier first tangle stays unexplained (Not decided here). |

### Second round (2026-12-10): the amendments for decision 3 (b)

An independent reviewer, who had not seen the author's reasoning, read the amended passages against
`remesh_3d.py`, `ale.py`, `runner.py`, `realize.py`, `moving_partition.py`, `core/supermesh.py` and its tests, the
3D furrow tests and #181. It found no analytic-only assumption blocking a 3D image region on the single-domain path
(`remesh_3d` needs only the current tetrahedral mesh and builds its own signed distance), and confirmed the
lattice padding, the missing box faces, the global rescale and the 3D partition's refusal. Each finding was checked
in the source before it was acted on.

| # | Severity | Finding | Done |
|---|---|---|---|
| 1 | major | The 3D remesh is serial (`remesh_3d.py` 86) and `_run_moving` has no process-count guard, so a 3D run under MPI fails at its first remesh; decision 5's MPI test stops before one. | Confirmed. Decision 3 says so; decision 3.1 (proposed) chooses refuse or remesh on rank 0; decision 5's MPI test follows it. |
| 2 | major | The sphere twin never remeshes: a uniform outward front on a centred ball is an exact dilation, a uniform field is copied exactly, and the rescaled total is exact by construction. | Agreed (*inferred*, as the reviewer said). The twin uses the 3D furrow's front, a non-uniform species, forced remeshes, and the uncorrected transfer's mass change logged. |
| 3 | major | The 3D supermesh exists: `core/supermesh.py` intersects tetrahedra through libsupermesh, tested at `d = 3`; #181 predates it. What remains is wiring and #181's item 2, the slivers, since `remesh_3d` keeps the old volume, not the old boundary. | Confirmed (also raised by Jim). Decision 3 says what exists; decision 3.2 (proposed) wires it in with a boundary-layer correction. |
| 4 | major | `PinchOffError` fires at every 3D remesh where the region is under `h` thick, with a message about a closing neck: a segmentation's thin protrusion stops the run misleadingly. | Confirmed (`remesh_3d.py` 93–100). Decision 2's 3D check measures `local_thickness` at `t = 0` and refuses, naming the image's feature; a test added. |
| 5 | minor–major | Cost: the realization meshes the whole box (up to 4M tetrahedra) and the remesh lattice spans the bounding box at down to `h/4`, serially. | Stated in decision 3 (*inferred* size); the lattice size logged; a limit set from decision 5's measurement. |
| 6 | minor | Why pockets and pieces are refused in 3D is not stated: the 2D reason (a per-loop slide and contact check) does not apply. | Decision 2 says the 3D refusal is a choice, for one shape rule in both dimensions. |
| 7 | minor | The 3D check is right, but a non-manifold edge (more than two triangles) is a third case. | Added: refused as "the surface touches itself"; rank 0, global indices under MPI. |
| 8 | minor | Citations: the contact check is at `moving_partition.py` 324–339 / 432–434, not 406; the 3D transfer statement is `remesh_3d.py` 40–41, its code `bulk_remap_mesh.py` 94–116; `_run_moving` at 646, `can_remesh` at 1017. | Corrected. |

## References

- Gibson, S. F. F. (1998). Constrained elastic surface nets: generating smooth surfaces from binary segmented data.
  *MICCAI 1998*, LNCS 1496, 888–898. *Cited second hand*, through `ACKNOWLEDGEMENTS.md` (87) and ADR 012 (49, VTK
  SurfaceNets); the image realization this note relies on.
- Schöberl, J. (1997). NETGEN: an advancing front 2D/3D-mesh generator based on abstract rules. *Computing and
  Visualization in Science* 1, 41–52. *Cited second hand*, through `ACKNOWLEDGEMENTS.md` (160) and ADR 008; the
  mesher of the realization and of both 2D remeshes.
- Issue virtualcell/vcell-fenics#182 and virtualcell/vcell#2262 (*read*, #182 in full; #2262 as quoted in #182).
