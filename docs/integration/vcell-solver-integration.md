# vcell-fenics as a VCell solver — design and progress

> **Documentation review (2026-10-08):** See the [documentation map](../README.md) and
> [discrepancy register](../reviews/2026-10-08-documentation-discrepancies.md) for distinctions
> between historical plans and current implementation. New modeling discussion lives in the
> [cell-mechanics workspace](../modeling/cell-mechanics/README.md).

**Started:** 2026-09-22 · **Status:** the vcell-fenics side (steps 0–10, PRs #147–#156) and the
VCell Java side **V0–V5** (vcell #2084–#2091) are merged, and the image is multi-arch and public on
GHCR. FEniCSx runs from the VCell desktop (Docker Quick Run → the browser field viewer) and on the
cluster (Slurm/Apptainer, single rank), behind `vcell.fenics.enabled`. Since then (status as of
2026-10-08): **moving boundaries in 2D and 3D** ([M1–M5](#moving-boundaries-m1m5),
[3M1–3M3](#3d-moving-boundaries-3m13m3-v-3d)), **image geometries** ([I1–I6](#image-geometries-i1i6)),
the **multi-compartment solver** with membrane species and region variables (progress entries of
2026-09-27/28), and **run phases in the status** (2026-10-01) are merged on both sides; the opening
summaries below are the 2026-09-22 design and are superseded where the progress log says so. Open
threads are in the risks section and the log. The VCell-side plan is
[`../vcell/docs/plan-fenics.md`](https://github.com/virtualcell/vcell/blob/master/docs/plan-fenics.md).
This is a living document: update the status table and the progress log as steps land.

Related records: [ADR 010 — results bundle](../decisions/010-results-bundle-vtu-zarr.md),
[ADR 011 — VCell solver contract](../decisions/011-vcell-solver-contract.md),
[`docker/README.md`](../../docker/README.md) (container reference).

## Goal

Run vcell-fenics as a first-class VCell solver:

- **HPC** — under Apptainer/Singularity on the Slurm cluster, launched by VCell's
  `HtcSimulationWorker` → `SlurmProxy` like every other solver image.
- **Desktop** — in Docker when Docker is available, launched by the VCell client's local run.
- **Input** — the **SimulationTask XML** VCell hands every solver
  (`SimID_<simKey>_<jobIndex>__<taskId>.simtask.xml`: MathDescription + Simulation/SolverTaskDescription
  + Geometry).
- **Output** — a results bundle (VTK unstructured-grid meshes + zarr field data) that the new
  **3D field viewer** (`../vcell/webapp-viewer` + `FieldViewerServer`) and pyvcell can read, including
  while the run is still in progress.
- **Status** — progress/data/completion reported the way VCell expects, locally and on the cluster.

The design deliberately does **not** squeeze FEniCSx through VCell's legacy seams (the Cartesian
`.log`/`.mesh`/`.zip` dataset, the Swing `PDEDataViewer`, COMSOL-style `VtuVarInfo` RPCs). FEniCSx gets
its own self-describing output and a dedicated viewing path; VCell reuses only what fits naturally
(the SimulationTask input, the Slurm/Apptainer job plumbing, solver registration, the field viewer).

## Discovery summary (2026-09-22)

What exists today, and what shaped the design:

| Area | Finding | Where |
|---|---|---|
| Solver input | `SimulationTask` root: `TaskId`, `JobIndex`; children `MathDescription`, `Simulation` (`SolverTaskDescription`, `MathOverrides`, `MeshSpecification`), `Geometry`, optional `FieldFunctionIdentifierSpec`. Sim key = `Simulation/Version@KeyValue`. | `../vcell/vcell-core/.../xml/XmlHelper.java` `simTaskToXML`/`XMLToSimTask` |
| Python parsing | **Nothing reads `<SimulationTask>`.** pyvcell's `VcmlReader` handles `<BioModel>` only and drops StartTime, TimeStep, non-uniform OutputOptions, MathOverrides; its `visit_MathDescription/visit_Geometry/visit_Simulation` are reusable against a stub `Application`. | `../pyvcell/pyvcell/vcml/vcml_reader.py` |
| Parameter scans | Scan index = `jobIndex % scanCount`; odometer over **sorted** scanned-constant names, first name slowest. "Immortalized by stored datasets" — must match exactly. | `MathOverrides.java` `scanIndexToScanParameterCoordinate` |
| Local status | `MathExecutable` scans the solver's **stdout** for `[[[data:<t>]]]` / `[[[progress:NN%]]]`; anything else inside `[[[…]]]` throws. | `AbstractCompiledSolver.java`, `LangevinSolver.getApplicationMessage` |
| HPC status | Solvers post REST WorkerEvents (STARTING 999, DATA 1000, PROGRESS 1001, FAILURE 1002, COMPLETED 1003). A job only completes on **1003**; the postprocessor sends worker-exit, not 1003. Langevin's `--vc-send-status-config` is the Python-friendly precedent. | `WorkerEvent.java`, `SimulationStateMachine.java`, `LangevinSolver.java`, `../vcell/docker/build/batch/entrypoint.sh` |
| HPC images | One SIF per solver image, `oras://ghcr.io/virtualcell/<img>_singularity:<tag>`, pre-pulled to the cluster; `SlurmProxy` picks the image per solver from `vcell.htc.*.apptainer.image` + `.solver.list`. | `../vcell/docs/apptainer-image-build.md`, `SlurmProxy.generateScript` |
| Local execution | No Docker/Apptainer use from Java today; quick run requires a native executable in `localsolvers/`. Docker launch is new code. | `ClientSimManager.createQuickRunSolver`, `SimulationListPanel.canQuickRun` |
| Viewer | `FieldViewerServer` (vtk.wasm) already serves solver-produced body-fitted meshes through a "VTU seam" (Chombo static, MovingBoundary per-timestep) — **cell data only** today. `VtuGridParser`: one piece, little-endian, inline binary-uncompressed or ascii; no `VTK_LINE`; triangle area ignores z. | `../vcell/vcell-client/.../viz/FieldViewerServer.java`, `VtuGridParser.java`, `../vcell/webapp-viewer/README.md` |
| Viewer design intent | VCell's renderer design already anticipates FEniCSx: body-fitted meshes, topology piecewise-constant between remeshes, thin/stateless serving. | `../vcell/docs/3d-renderer-design.md`, `salad-3d-renderer-design.md` §8.8–8.13 |
| Precedents | COMSOL (retired FEM solver) wrote `.vtu` + point data and derived its variable list from the simtask. pyvcell / `pythonData` store FV results as zarr `(t,c,z,y,x)` with `axes/channels/times` attrs. | `ComsolVtkFileWriter.java`, `../pyvcell/pyvcell/_internal/simdata/zarr_writer.py` |
| vcell-fenics today | `cli.py` takes `.vcml`/YAML, writes XDMF + `summary.json`; MOL and interface-coupled paths record only t=0 and t_final; no progress markers. | `src/vcell_fenics/cli.py` |

## Decisions

| Topic | Decision |
|---|---|
| Results, fixed mesh (the common case) | **VTU mesh per domain, written once + zarr v2 field arrays** `(T, N)` of P1 point data + per-time stats |
| Results, moving / remeshed mesh (the exception) | **Same format + segments**: a remesh starts a new segment with its own VTU; ALE coordinates are a per-segment zarr array. A fixed run is the one-segment case. The schema reserves this now; it is implemented when the ALE/remesh drivers are wired to the CLI |
| ParaView | Via an **export** command (bundle → PVD or XDMF), not natively |
| SimulationTask parsing | A **vcell-fenics adapter** reusing pyvcell's visitors; upstream to pyvcell later |
| Scope of the first execution | Design docs + the **vcell-fenics side**; the VCell Java side is a follow-up (below) |

### Why VTU + zarr (full comparison goes in ADR 010)

| Format | static | ALE | remesh | multi-domain | readers | verdict |
|---|---|---|---|---|---|---|
| XDMF3 + HDF5 | ✓ | format ✓, dolfinx writer ✗ | ✓ (custom writer) | file per domain | ParaView, h5py, jhdf | close; XDMF upstream dormant, two files, HDF5 not HTTP/mid-run friendly |
| VTKHDF | ✓ | ✓ | ✓ (Steps offsets) | ✓ (PDC blocks) | ParaView, VTK 9.6, jhdf | strongest standard; custom writer (dolfinx 0.10's is static, single-array); HDF5 not web-native |
| ADIOS2 / VTX | ✓ | ✓ (`VTXMeshPolicy.update`) | ✗ file per segment | ✗ | ParaView only | no Java/JS readers |
| VTU + PVD | mesh every step | ✓ | ✓ | ✗ | everything | bloated |
| **VTU + zarr** | ✓ | ✓ (coords array) | ✓ (segments) | ✓ | Python; tiny Java/JS readers | **chosen** — simplest common case, chunk-per-(var,time) is HTTP- and mid-run-friendly, pyvcell zarr heritage |
| Exodus II | ✓ | ✓ | ✗ | ✓ (blocks) | ParaView, netCDF-Java | not dolfinx-native |

## Results bundle (schema 1)

```
<out>/SimID_<key>_<job>_.fenics/        zarr v2 group directory
  .zattrs     {"vcell_fenics": manifest}   written by us atomically (temp file + os.replace)
  mesh/<domain>.vtu                        VTK XML UnstructuredGrid: inline binary, uncompressed, UInt32 header, little-endian
  <domain>/<var>                           zarr (T, N) '<f8', chunks (1, N), zlib, fill NaN; columns == VTU point order
  stats/<domain>/<var>                     zarr (T, 4) mean, total, min, max (MPI-reduced FEM integrals)
  provenance/{math,geometry}.yaml, summary.json   (convenience, not contract)
```

Manifest (`.zattrs["vcell_fenics"]`): `schema: 1`, `profile: fixed|segmented`,
`status: running|completed|failed`, `message`, `progress`, `times` (rows written so far —
authoritative), `planned_times`, `segments`,
`domains{name: {kind: volume|membrane, dim, gdim, mesh, n_points, n_cells, cell_type}}`,
`variables[{name, domain, assoc: "point", element: "P1", path, stats, vector}]`, `stats_columns`,
`solver{version, dolfinx, options, overrides, mpi_ranks}`,
`source{kind, file, sim_key, job_index, task_id}`, `updated`.

- **Domain names are VCell's own** CompartmentSubDomain / MembraneSubDomain names.
- **Segments are reserved now.** A fixed run has exactly
  `segments = [{index: 0, t0: 0, count: T, motion: "none", prefix: ""}]`. A segmented run adds
  entries with `prefix: "seg0001/"`, each with its own `<prefix>mesh/<domain>.vtu` and
  `<prefix><domain>/<var>`. `motion: "ale"` means `<prefix><domain>/_coords` exists with shape
  `(T_seg, N, 3)`.
- **Membrane adjacency** (optional, 2026-10-07): a membrane domain carries
  `adjacent{version, compartments, maps{compartment: path}}`, and `<prefix><membrane>/_adjacent/<compartment>`
  is an int32 `(n_points,)` map of each membrane point onto that compartment's point (the same vertex).
  Multi-compartment runs also write species-less membranes (mesh and maps only), after the compartments.
  ADR 010 §3 has the details.
- **Vector fields** (optional, 2026-11-15): a vector, such as a cell force balance's velocity `v`, is written as
  scalar variables `v_x`, `v_y` (`v_z` in 3D), each tagged `vector{name, component}`. A reader that ignores the
  tag shows each component as an ordinary field. ADR 010 §3 has the details.
- **Reader rules:** reject an unknown `schema`; ignore unknown keys; take row counts from `times` /
  `count`, never from array shapes.
- **Mid-run safety:** a row is written before its time is appended to `times`, so a reader polling
  during the run never sees a partial row.

## CLI and container contract

```
vcell-fenics --simtask SimID_<key>_<job>__<task>.simtask.xml [--out DIR] [--output-prefix P]
             [--vc-print-status | --vc-send-status-config=FILE] [-tid N]
             [--h --dt --t-final --fe-degree --time-integration]     # explicit overrides, logged
mpiexec -n N vcell-fenics …                                          # inside the container; rank 0 writes
```

- **Settings precedence:** explicit flag > `<FEniCSxSolverOptions ElementDegree MaxElementSize
  TimeIntegration/>` (a new element the Java side will add) > generic SolverTaskDescription
  (TimeStep, ErrorTolerance, OutputOptions) > h derived from MeshSpecification > defaults. In
  simtask mode the default integrator is method of lines, driven by ErrorTolerance.
- **Status:**
  - stdout carries only markers: `[[[progress:NN.N%]]]` / `[[[data:<t>]]]` (rank 0, flushed,
    throttled). Library output (Netgen, PETSc) goes to stderr.
  - REST WorkerEvents 999/1001/1000/1003/1002 follow the Langevin query string and properties-format
    config. Messaging failures never abort the solve. COMPLETED is sent only after the bundle is
    finalized.
- **Exit codes:**
  - 0: success.
  - 2: model or user errors — unsupported features, nonlinear backward Euler, FastSystem (since
    2026-09-27), field data, StartTime ≠ 0, steady tasks, and moving-boundary simtasks outside the
    supported scope (originally all of them; see "Moving boundaries" below). These also send FAILURE.
  - 1: a crash (also sends FAILURE; `comm.Abort(1)` under MPI). 143: SIGTERM, the manifest marked
    failed.
  - 1: crashes (`comm.Abort` under MPI).
- **Solver name:** if the simtask's `Solver` isn't FEniCSx, warn but run, so finite-volume simtasks
  can be cross-validated.

## Work plan — vcell-fenics side

One commit per step. Status: ☐ not started · ◐ in progress · ☑ done.

| # | Step | Status | Notes / commit |
|---|---|---|---|
| 0 | This tracking document | ☑ | |
| 1 | ADR 010 (results bundle) + ADR 011 (VCell solver contract, incl. Java follow-up) | ☑ | ADR 010 §6 awaits the step-2 spike |
| 2 | Spike: zarr v2 via zarr-python 3, VTU encoding vs `VtuGridParser`, `TS.interpolate` output hooks, MPI point-order keys | ☑ | all 13 checks pass; ADR 010 §6 |
| 3 | MPI-correct `realize()` (confirm the suspected mesh duplication with a test first) + `NonlinearTermError` as a user error | ☑ | two real bugs: crash + lost partition-boundary membrane facets; `tests/test_realize_mpi.py` |
| 4 | Output-time hooks in the MOL and interface-coupled integrators | ☑ | `backend/output_times.py`; steps unperturbed |
| 5 | `results/` package: schema, VTU writer/strict reader, P1 gather, bundle writer, recorder, reader | ☑ | byte-identical VTU at n = 1, 2, 3 |
| 6 | Move run logic into `runner.py`; every input kind writes the bundle (XDMF → export) | ☑ | MOL + interface-coupled now write every output time |
| 7 | SimulationTask adapter + MathOverrides/scans + `--simtask` | ☑ | the fvsolver smoke task solves end to end in ~4 s |
| 8 | Status protocol: stdout markers, REST WorkerEvents, exit codes, SIGTERM | ☑ | checked against ports of VCell's parser and Langevin's REST client |
| 9 | Export for ParaView (PVD / XDMF) | ☑ | `vcell-fenics-export` |
| 10 | Container (writable FFCx cache under Apptainer) + GitHub Actions: multi-arch image, SIF build, ORAS push | ☑ | CI green on #156: image, Docker + MPI + SIF smoke |

### Step details

1. **Design docs.**
   - `docs/decisions/010-results-bundle-vtu-zarr.md`: the format comparison, the decision, the
     schema, and a "validated by spike" section.
   - `docs/decisions/011-vcell-solver-contract.md`: simtask in, bundle out, status protocol, exit
     codes, container contract, and the Java follow-up list.
2. **Spike.**
   - `pixi add "zarr>=3.1,<4"` and add `vtk` explicitly (already 9.6.1 via pyvista). Check the lock
     solves on osx-arm64, linux-64 and linux-aarch64.
   - `scripts/spike_results_bundle.py` checks:
     - `.zarray` has a zlib compressor, `<f8`, C order and NaN fill;
     - a stdlib decode (json + zlib + numpy) round-trips;
     - pyvcell's zarr 2.18 (`../pyvcell/.venv`) reads the bundle;
     - a Python port of `VtuGridParser` accepts the VTU;
     - `TS.interpolate` on BDF at output times agrees with stepping to each output time
       (MATCHSTEP) within rtol;
     - `input_global_indices` keys agree between serial and `mpiexec -n 2`.
   - Fallback if zarr 3's v2 writing misbehaves: a ~60-line stdlib v2 writer.
3. **MPI realize.**
   - `backend/realize.py:551,804` run Netgen on every rank and pass the full `cells`/`points` to
     `create_mesh(comm, …)`, which probably gives N copies of the mesh.
   - First `tests/test_realize_mpi.py` (`integration`: serial vs `mpiexec -n 2` cell count and
     area). If duplication is confirmed, mesh on rank 0 only (empty arrays elsewhere) and broadcast
     the material tags.
   - Add `NonlinearTermError` to `cli._USER_ERRORS`. The fvsolver smoke simtask is nonlinear, so
     backward Euler can't run it and MOL is the simtask default.
4. **Output-time hooks.**
   - `backend/reaction_diffusion.py`:
     - `_run_time_stepper(..., monitor=)` via `ts.setMonitor`;
     - a shared `_output_monitor` that interpolates (`ts.interpolate`) into a separate snapshot
       Function;
     - `integrate_discrete_problem(..., output_times=, on_output=, on_progress=)` plus rtol/atol.
   - The same for `integrate_interface_coupled` in `backend/interface_coupled.py`.
   - Stepping to each output time stays only as a fallback, because it restarts BDF every interval.
   - Test: `tests/test_backend_output_times.py`.
5. **Results package** (`src/vcell_fenics/results/`):
   - `schema.py`: a pydantic `Manifest` plus a JSON Schema at `docs/results-bundle.schema.json`.
   - `vtu.py`: `write_vtu` with vtk writer settings Binary / NoCompressor / UInt32 / LE, and
     `read_vtu_strict`, which mirrors `VtuGridParser`.
   - `gather.py`: `P1Layout` maps owned dofs to `input_global_indices` keys, `Gatherv`s them to
     rank 0 and canonicalizes cells.
   - `writer.py`: `BundleWriter`.
   - `recorder.py`: replaces `cli._Recorder`.
   - `reader.py`: `Bundle`, plus a `--require-status` CLI.
   - Tests: `tests/test_results_bundle.py`, and `tests/test_results_mpi.py` (`integration`).
6. **Runner.**
   - Move `run_model` and the path functions out of `cli.py` into `src/vcell_fenics/runner.py`.
   - `RunOptions.output_times` replaces `output_dt`.
   - All input kinds write the bundle; XDMF moves to export.
   - Update `tests/test_cli.py`, `docker/README.md` and `CLAUDE.md`.
7. **Simtask.**
   - `pyvcell_bridge/simtask.py`: `read_simtask()` returns a frozen `SimulationTask`.
   - `pyvcell_bridge/overrides.py`: an exact port of the Java scan odometer, `resolve_overrides`,
     `apply_overrides`.
   - `--simtask` becomes a fourth input kind; output naming is `--output-prefix` >
     `SimID_<KeyValue>_<JobIndex>_` > filename.
   - Fixtures in `tests/fixtures/simtask/`. Tests in `tests/test_simtask.py`, including an
     `integration` end-to-end run of the smoke fixture (times `[0, .005, .01]`, status completed).
8. **Status.**
   - `src/vcell_fenics/status.py`:
     - `StatusReporter`;
     - `StdoutMarkers`, which writes to a saved fd with fd 1 redirected to stderr;
     - `MessagingConfig`;
     - `RestWorkerEvents` (urllib, Basic auth, throttled, never raises);
     - `Fanout`.
   - Tests port VCell's stdout parser and use a threaded `http.server` to capture the POSTs.
9. **Export.** `results/export.py` provides `export_bundle(bundle, out, fmt="pvd"|"xdmf")`, plus a
   `vcell-fenics-export` console script.
10. **Container + CI.**
    - `docker/entrypoint.sh`: when the FFCx cache is read-only (a SIF), copy it into a writable
      cache.
    - `docker/Dockerfile`: pre-warm with the simtask fixture.
    - `.github/workflows/container.yml`:
      - native amd64 + arm64 builds and a manifest merge to `ghcr.io/virtualcell/vcell-fenics`;
      - a Docker smoke test (markers, bundle status, n=2 parity);
      - an `apptainer build` + `--containall` smoke test;
      - `apptainer push oras://ghcr.io/virtualcell/vcell-fenics_singularity:<tag>`.

### Verification

- For every step: `pixi run -e dev check`. For MPI and end-to-end tests:
  `pixi run -e dev test-integration`.
- **End-to-end:**
  `pixi run -e dev python -m vcell_fenics.cli --simtask tests/fixtures/simtask/SimID_1585623750_0__0.simtask.xml --out <tmp> --vc-print-status`.
  - stdout parses as VCell markers;
  - `python -m vcell_fenics.results <tmp>/SimID_1585623750_0_.fenics --require-status completed`
    passes;
  - `mpiexec -n 2` gives the same bundle;
  - the export opens in ParaView/pyvista.
- **Numbers:** cross-check against VCell's FV solution of the same simtask with the
  `cross_validation/` harness.
- **Container:** the CI Docker and SIF smoke jobs. Local Docker builds on the development Mac need
  IPv6 disabled in Docker Desktop.

## Follow-up — VCell Java side (`../vcell`, separate plan)

**Built (2026-09-22), per [`../vcell/docs/plan-fenics.md`](https://github.com/virtualcell/vcell/blob/master/docs/plan-fenics.md):**
- V1 registration: vcell #2085.
- V2 Docker Quick Run: #2086.
- V3 bundle reader and field viewer (point data): #2087, #2088.
- V4 Slurm/Apptainer, single rank: #2089, plus vcell-fluxcd #56 for dev, awaiting a dev deploy.
- V5 remote viewing through the data server: #2090.
- Geometry check (analytic 2D/3D only, as issues before a run): #2091.

Still open: V6 (FEniCSx options and UI), V7 (MPI), turning the gate on, and pyvcell `FenicsResult`.
The original list follows for reference.

- **Solver definition:**
  - `SolverDescription.FEniCSx` (database name `FEniCSx`; features Spatial and Deterministic;
    uniform and explicit output only) and a `SolverFactory` maker.
  - A `FenicsSolver` class: `initialize` writes `SimID_*_.fenicsMessagingConfig`; the argv is
    `vcell-fenics --simtask …`.
  - `SolverTaskDescription` options, with `XMLTags`, Xmlproducer/XmlReader, and VCML
    `getVCML`/`readVCML`, which the database stores.
- **HPC:**
  - `SlurmProxy`: image property `vcell.htc.vcellfenics.apptainer.image` plus a solver list,
    `ntasks` for MPI.
  - `HtcSimulationWorker` required-property wiring.
  - `vcell-fluxcd`: `submit.env` and prepull-job entries.
- **Local:**
  - Docker detection.
  - `docker run --rm -v <userdir>:<userdir> --user uid:gid ghcr.io/virtualcell/vcell-fenics:<tag> vcell-fenics --simtask …`
    from `ClientSimManager.createQuickRunSolver`.
  - `SimulationListPanel.canQuickRun` allows FEniCSx when Docker is available.
  - UX for the image pull.
- **UI:**
  - A FEniCSx options panel in `SolverTaskDescriptionAdvancedPanel` that hides itself.
  - A FEM mesh-size panel in `MeshTabPanel`.
  - Size estimates in `SimulationWorkspace.checkSimulationParameters`.
- **Viewing:**
  - A FEniCSx data source in `FieldViewerServer` that reads the bundle: fixed profile = `STATIC`
    mode, segmented = `TIME_VARYING`.
  - **Point-data** support in `/info`, `/field`, `/timeseries` and `/stats`, and in the viewer.
  - `VtuGridParser`: `VTK_LINE`, and 3D triangle area.
  - FEniCSx results open the field viewer directly (the Swing `PDEDataViewer` is Cartesian-only),
    which needs viewer packaging (vcell #1851).
  - Remote byte serving of bundle files through the data server or vcell-rest.
  - Sim-data cleanup must remove the `.fenics/` directory.
- **pyvcell:**
  - A `FenicsResult` reader for the bundle, following `sim_results`' zarr conventions.
  - Later, upstream the SimulationTask reader.

## Moving boundaries (M1–M5)

VCell moving-boundary applications list only VCell's MovingBoundary solver. The ALE backend solves
these problems (cross-validated against mbsolver: `cross_validation/mb_translation.py`,
`mb_expansion.py`); at the start of this work the SimulationTask path refused them all
(`simtask.check_supported`), so they weren't solved on the initial shape. **As of 2026-10-08 the
scoped set below runs through the CLI in 2D and 3D** (M1–M5, 3M1–3M3). `simtask._check_moving_boundary`
still refuses: no membrane `<Velocity>`, a dimension other than 2 or 3, image subvolumes, more than
one moving front, membrane species, and species outside the moving compartment; boundary conditions
are not refused up front but fail at the first remesh (`assemble.rebuild_on_mesh`). *Updated 2026-12-09:* since
ADRs 014–016, membrane species that dilute (VCell's `Dilution`) and species outside the moving compartment run on
the moving partition; `simtask.check_moving_boundary` (shared with `.vcml` since #274) now refuses no
`<Velocity>`, a dimension other than 2 or 3, image subvolumes, more than one front, non-diffusing species on the
moving membrane or in a swept compartment, and membrane species without `Dilution`. Since ADR 013 (2026-11-09) the front is stated as the membrane's motion, may read the normal,
and the enclosed volume's material is at rest.

**First-pass scope** (decided 2026-09-22):
- 2D, with species in the **moving interior volume** only (the fixture `SimID_274641196`: three
  diffusing species in `cell`, an empty `ec`, front velocity `sin(t)`, `cos(t)`).
- **Remeshing included.**
- **Species-dependent front velocities allowed** (explicit one-step lag).
- Membrane species on a moving front come later: no backend path handles a moving cell with
  membrane species and an empty exterior yet.

| Step | What | State |
|---|---|---|
| M1 | **Bridge.** Read `MathDescription/MembraneSubDomain/<Velocity>` (pyvcell drops it) into a `FrontVelocity` for `importer._front_motion` (prescribed motion on the inside compartment, v = v_b). Specific refusals: no velocity, 3D (lifted by 3M1), more than one moving membrane, variables on the membrane or exterior, Dirichlet on the moving interior (as built, BCs fail at the first remesh rather than up front). Classify the velocity as prescribed or species-coupled. Fix `inlining._IDENT_RE`: `findall("sin(t)") → ['si','t']`. | ✅ #160 |
| M2 | **Bundle** (ADR 010 §2–3, schema 1). Per-row `_coords` `(T_seg, N, 3)` for an ALE domain, `profile: segmented`, and a new `seg000N/` segment per remesh. The recorder re-assembles the measure per row. Reader: segments and coords. PVD export with moving points and per-segment meshes. ADR amendment. | ✅ #161 |
| M3 | **Runner.** A `_run_moving` branch (backend `ale`, forced to backward Euler because MOL moving has no output hooks). It uses `ale.step_with_remeshing` with `set_time` before each step and again after each remesh (the drivers never advanced `sim.t`, and `rebuild_on_mesh` resets it). A new recorder segment per remesh. Mesh-quality failures become user errors. | ✅ #162 |
| M4 | **Cross-validation vs mbsolver.** The fixture simtask (translation); an expansion forcing remeshes; a species-dependent velocity. README and tracker; a new image. | ✅ #163. `cross_validation/mb_swept*.py`: the real fixture through the CLI vs mbsolver. Translation agrees to 0.41 % → 0.22 % under refinement (carried control 14 %); deforming fronts converge toward ours as mbsolver refines (our front is within 0.02 of exact); the remeshing case separates the conventions 5× (mbsolver limited to mesh 31 there). | Image `sha-bfdf853` (multi-arch, plus SIF).
| M5 | **VCell.** `Feature_Moving` on FEniCSx; refusals mirrored as issues; `FenicsBundle` reads `_coords`; the viewer serves per-row geometry; default image bump. | ✅ virtualcell/vcell#2093 (merged 2026-09-23): tests on two real moving bundles (translation; a remesh across two segments). Default image `sha-bfdf853`; vcell-fluxcd #56 pinned to match (for the user to merge). Browser check: the viewer re-fetches each row's moved mesh while scrubbing, and shows the remeshed shape. |

### Multi-species compartments and membrane species (#183)

Two common VCell shapes were refused by the runner although the backend solves them. Now routed:

- **Two compartments, several species in each** (reactions within a compartment may couple them):
  `integrate_interface_coupled` is generalized to one scalar P1 block per species (exact Jacobian;
  with one species each, the original two-block solver unchanged). Test: the VCell permeability
  model plus a converted species and an inert one — conserved to 3e-13.
- **Both compartments plus membrane species** (a membrane receptor binding ligand from both sides):
  the runner detects equations on the two compartments *and* the membrane between them and solves with
  `integrate_membrane_coupled`, which gained output-time/progress hooks; the membrane is recorded as a
  `membrane` domain. VCell receptor model through the CLI: the KMOLE-reconciled total is flat to 1e-14
  (2D and 3D).
- Still refused, with an accurate message: membrane species with bulk species on **one side only**
  (the solver needs species in both compartments), and membrane species on a moving front.

### 3D moving boundaries (3M1–3M3, V-3D)

The 2D cleavage-furrow BioModel ("Furrow") gets a **3D application with the same kinematics**: a sphere
`x² + y² + z² < 30` pinched by an **axisymmetric contractile ring**,
`v = −exp(−y²/0.25)·tanh(ρ/5)·(x, 0, z)/ρ`, `ρ = √(x² + z²)` — its xy cross-section is exactly the 2D
furrow's front. Decided 2026-09-24: the ring (not the 2D field unchanged), 3D remeshing in the first pass,
the application added to the user's BioModel.

| Step | Scope | Status |
|---|---|---|
| 3M1 | **3D moving meshes.** The bridge, importer (Z front component), runner, `_MeshMotion` (vector-P1 harmonic extension) and bundle were already dimension-agnostic; the 2D-only refusal is lifted for analytic geometries. A hand-built 3D furrow fixture. | ✅ #176 |
| 3M2 | **3D remeshing** (`backend/remesh_3d.py`): the deformed region rebuilt implicitly — a lattice at h/2, inside/outside by point location, the signed distance to the old boundary; SurfaceNets projected onto it; Netgen fills the surface directly (its STL resampler hung/segfaulted on the motion-degraded surface). The volume is restored exactly after each rebuild (corner-cutting lost 3.5–6 % per remesh, compounding). Thin places refine the (global) rebuild to thickness/3, down to h/2; thinner is a `PinchOffError` — a clean stop with "a finer h runs further", not a Netgen crash. The transfer: non-matching interpolation + global mass rescale. A relative sliver trigger (the smallest dihedral angle down to a quarter of the fresh mesh's). | ✅ #177 |
| 3M3 | **Verification**: mass (1e-12 across remeshes), exact volume at remeshes, the **mid-plane against the exact waist motion** (`cross_validation/furrow3d_midplane.py`: at z = 0 the ring is the 2D furrow's field, and the waist obeys sinh(x/5) = sinh(√30/5)·e^{−t/5}). The 3D waist converges with h but lags (+0.36 µm at t = 5, h = 0.6; 2D: 0.015): the 0.5 µm groove needs h ≲ 0.2 or local surface refinement. The remesh snaps its new boundary onto the old surface (halves the early error). The hand-built fixture replaced by the task VCell generates for "Furrow 3D" (`furrow3d_SimID_516481304_0__0`). The 3D MMS plan (`mms/README.md`). Docs. | ✅ #178 |
| V-3D | **VCell** (virtualcell/vcell, branch `fenicsx/mb-3d`): `MembraneSubDomain.velocityZ` (VCML, XML `<Velocity><Z>`, compare), `DiffEquMathMapping` generates it for 3D, FEniCSx runs 3D moving boundaries, the native Moving Boundary solver (x/y-only input) refuses 3D. The kinematics table shows Z on 3D geometries. "Furrow 3D" authored in the `movingboundary_cleavage_furrow` BioModel (sphere, ring, FEniCSx, 12 s, 31³) and Quick Run: 8 remeshes, mass exact, the viewer shows the sphere pinched into two lobes. Default image `sha-223b767`; vcell-fluxcd #56 re-pinned. | ✅ vcell #2097 |
| 3P1 | **The 3D moving partition, increment 1** (ADR 028): species outside the moving membrane or on it, analytic geometries; the tetrahedra refilled from the partition's own skeleton (Netgen in a spawned child, rank 0 under MPI), exact transfers, the pending half-move completed by the midpoint rule (A1); the moving membrane's triangles kept, a front that degrades them stopped by name (the 3D furrow at t = 3.45, h = 1). 3D images still refused. | 🚧 branch `feat/028-increment-1` |
| 3P2 | **Increment 2:** the moving membrane remeshed (A6 (c2)), a conservative surface transfer, the per-compartment sliver transfer; then the 3D image refusal lifted here and in VCell. 2a: the remesher and transfer, standalone (`core/surface_remesh.py`, `core/surface_transfer.py`). | 🚧 2a merged (#302); 2b branch `feat/028-inc2b-membrane-remesh` (the tools wired into the partition remesh; the 3D image refusal lifted here; VCell's still to remove) |

Findings so far:
- **The first cluster run failed at a remesh (2026-09-25), and the remesh now falls back.** The 3D furrow
  at h ≈ 0.645 ran to t = 12 on macOS/arm64 and failed on the cluster (linux/amd64) at t ≈ 5 with Netgen's
  "boundary mesh is overlapping". The same input on the amd64 image showed why. At t = 0.9 Netgen gave up
  part-way ("too many attempts") and returned a *partial* volume mesh, which the remesh accepted and the
  exact volume restore then inflated. The distorted meshes set off bursts of remeshes (14 to t = 5.6, up
  to 112k cells) until one surface overlapped. `remesh_3d` now tries surfaces of decreasing fidelity
  (projected and snapped → projected → smoothed → SurfaceNets' own, as image geometries do). It accepts a
  fill only if it is complete (its volume equals the volume the surface encloses) and untangled after the
  restore, and reports a fallback as a warning on the run log. On the amd64 image: 4 remeshes to t = 5.6,
  a steady 40k cells, mass to 5e-14. A remesh that fails at every level now reports its time, mesh size
  and each level's reason.
- **Cost.** At the task's own mesh (h ≈ 0.39) the first 3D remesh goes from 23k to 170k tetrahedra (the
  h/2 surface lattice grades the volume mesh near the boundary) and a remesh takes 30–40 s; a 30 s run is
  hours. Coarser meshes (h ≈ 0.7–1) run in minutes. Faster linear solves for the step and the harmonic
  extension (CG + AMG instead of LU) are the follow-up.
- **The 3D neck thins much faster than the 2D waist**, exponentially (the ring's velocity ∝ ρ/5 at the axis):
  it never actually splits, but it outruns a fixed mesh. At h = 1 the furrow remeshes every 1–3 s (volume exact
  at each) and stops cleanly at t ≈ 14.6 s — a resolution limit, reported as such; a finer h runs further.
  Following the neck further needs *local* refinement (the rebuild refines the whole region); a real
  division (topology change) is out of scope.
- **Two traps found on the way:** an absolute 5° sliver trigger fired on fresh Netgen meshes and remeshed every
  step (compounding surface noise into a spurious fin); a floor of h/4 made each remesh ~200k tets / 35 s.

## Image geometries (I1–I6)

VCell image-based geometries (segmented 2D/3D label images, 16 % of the corpus), realized **body-fitted
and smoothed**, any topology — nested regions, regions cut by the image edge, junctions where three
subvolumes meet. Design: [ADR 012](../decisions/012-image-geometry-realization.md).

| Step | Scope | Status |
|---|---|---|
| I1 | **Voxels** in `GeometryImage.compressed_content` (VCell's hex-zlib, vertex-centred lattice); import, IO, validation; the image3d simtask fixture. | ✅ #168 |
| I2 | **Label field** (`backend/labels.py`): analytic overlay, per-axis Gaussian smoothing, ≈ h resampling, speck + pinch clean-up, topology report. | ✅ #169 |
| I3 | **Conforming boundaries** (`backend/label_surfaces.py`): SurfaceNets with box-face sentinels, orientation, constrained Taubin, projection onto the smooth interfaces. | ✅ #170 |
| I4 | **Realize** (`_realize_image_partition`): 2D SplineGeometry, 3D direct Netgen surface; vectorized facet tagging; the interface-coupled wall fix; warnings logged. | ✅ #172 |
| I5 | **End to end + cross-validation**: a PDE model on VCell's tutorial image through the CLI; `cross_validation/image_nuclear*.py` vs fvsolver (filling curve 1.7 %, field 0.8 % relL2 at h = 1 µm); robust pinch repair and a boundary-smoothing fallback; the image in the container warm-up; the two-compartment solver refuses several species per compartment clearly. | ✅ #173; image `sha-a651c4b` (multi-arch, plus SIF) |
| I6 | **VCell**: lift the image refusal in `FenicsSolver.unsupportedReasons` (keep refusing images in moving-boundary apps); bump the default image and the vcell-fluxcd pin. | ✅ virtualcell/vcell#2094 (merged 2026-09-23): default image `sha-a651c4b`; vcell-fluxcd #56 pinned to match (for the user to merge). |
| I7 | **Moving boundaries on 2D images** ([ADR 025](../decisions/025-moving-boundaries-on-2d-image-geometries.md) part 1): the image refusal lifted for 2D; the moving membrane's shape checked on the realized mesh in the runner (`backend/membrane_shape.py`, curves and surfaces, MPI on rank 0), for every geometry kind and loader; a 3D image front refused in the runner until part 2; prescribed fronts under MPI (both paths); the T9 moving cell outside ADR 025, refused on an image. | ✓ #278 |
| I8 | **Moving boundaries on 3D images** (ADR 025 part 2): the single-domain path, the rank-0 remesh under MPI (3.1), libsupermesh in the 3D remesh with a boundary-layer sliver correction (3.2), the thin-feature check at `t = 0`, the 3D furrow twin. | branch `feat/025-image-moving-3d` |
| I9 | **VCell**: lift `FenicsSolver`'s image refusal for 2D moving-boundary apps; a pre-check of ADR 025 decision 2's shapes; vcell#2262's messages. | ☐ |

## Risks and open questions

- `TS.interpolate` accuracy with BDF and time-dependent Dirichlet data (spike; stepping fallback).
- zarr-python 3 writing `zarr_format=2`, and the three-platform lock (stdlib-writer fallback).
- `(1, N)` chunks mean T files per variable on NFS; revisit if runs output thousands of times.
- Apptainer `/dev/shm` sizing for MPICH under `--containall` (verified in CI).
- No real simtask exercises the interface-coupled or membrane paths; they're covered through the
  YAML-pair input and writer unit tests.
- Local Docker builds on the development Mac fail on IPv6 egress; CI is the reliable build path.
- **Flaky test (pre-existing):** `tests/test_backend_output_times.py::test_recording_does_not_perturb_the_integration`
  fails intermittently (about 1 in 6 on `main`), only inside a pytest session after the file's first test: two
  plain runs are bitwise identical, and so are a monitored and a plain run in a fresh process, so state leaks
  between tests (most likely PETSc's global options). Not a solver defect; worth isolating.

## Progress

Newest first. One entry per landed step or notable finding.

- **2026-12-20** — **ADR 031 increment 3b: one cell moving in 3D with no species on it, one process** (branch
  `feat/031-3b-moving-cell-3d`). `moving_cell_scope` lifts its 3D refusal for a cell with no species; species (3c),
  several processes (3d) and images (3e) stay refused by name. The membrane moves on ADR 028's partition, renewed when
  it degrades; its nodes take the rigid part of their displacement plus the normal part of the rest (decision 3 (b));
  the held-front check runs in 3D. A 3D stride judges `D₂` before asking for a remesh and carries the prepared move
  across it (ADR 028 A1 (a′)); 2D keeps its order. The guard removes six rigid modes, its estimate written
  collectively. Measured (`tests/test_moving_cell_3d.py`): E3-3D second order in Δt (2.22 ZV, 2.77 ZS), within 1.6e-3
  of its exact ODE at h = 0.3; ZV guarded at Δt = 0.1 (`λ̂` 27.3); a translating ball exact to 1.3e-15 through a
  refill; a turning ball 2.534e-3, the midpoint rule's own, through 8 refills. Review fix: the midpoint rule
  combined in projected displacements (a sliding strain flow: first → second order in Δt). Cost about 1 s a stride at
  h = 0.3 (5k tetrahedra). Known flat-geometry errors recorded in the ADR (the Laplace pressure `O(h²)` high, a
  zero-flux shape current). Matrix row 11: 3D R → ✓.

- **2026-12-19** — **ADR 032 M2: Stokes and multiphase on fixed 3D domains, and on two ranks** (branch
  `feat/032-m2-stokes-3d`, stacked on the ADR's branch). These are drivers, not templates, so nothing new is routed.
  - **The pressure pin.** The pin was per rank and is now one global node, chosen by position
    (`stokes.pin_one_pressure_dof`). With the old pin, two ranks had tripled the slip and two-phase pressure errors.
    Now the errors are identical and every field agrees with one rank's node by node to ≤ 9.5e-12.
  - **H(div) in 3D.** The facet dimension is `tdim − 1`.
  - **MUMPS and its cost.** Every Stokes and multiphase solve uses MUMPS and logs its dofs, wall time and memory.
  - **3D orders** (velocity, pressure; `tests/test_stokes_3d.py`): Taylor–Hood Dirichlet 3.01, 3.31; slip 3.00, 2.14;
    two-phase 2.99, 2.07; H(div) 3.25, 1.81, with `∇·u` at round-off.
  - **Matrix.** Row 14 3D and MPI ✗ → ~. Moving FSI is still 2D (M3).
  - **H(div) pressure pinned too** (Jim, 2026-12-19): one DG dof chosen by position and cell; two ranks match one to ≤ 4.7e-10.

- **2026-12-19** — **ADR 031 increment 3a: the cell force balance (T9) on a fixed 3D skeleton with species, under
  MPI** (branch `feat/031-3a-force-balance-3d`, stacked on the ADR's branch). The force balance solves by MUMPS at every
  rank count (`DiscreteProblem.solver_options`; 2D results change by ≤ 3.6e-15). New `mms/` harness `force_balance`:
  a gradient velocity on a nested 3D ball (`symmetric`, L∞ 1.68, L² 1.93) and its 2D twin (`laplacian`, 1.61, 1.95),
  both in the default gate. `tests/test_cell_force_balance_3d.py`: a myosin-like species on a held ball through the CLI
  (∫m kept to 1.6e-15), two ranks against one node by node (≤ 2.6e-14), and a 3D moving cell refused by name
  (increment 3b). Matrix row 10: 3D and MPI → ✓.
- **2026-12-18** — **MMS on 3D fixed domains and on the runner's multi-compartment path** (branch `mms/3d-fixed`).
  Harness: geometry kinds `box3d` (structured, through `realize`), `ball` and `ball_in_box` (realized once, then
  nested by uniform refinement with the sphere snapped: Netgen's graded fill does not refine with h), and a
  `multi_compartment` harness on `integrate_multi_compartment`. Cases (L∞ order; L2): 3D bulk box 2.00 / 1.98 (BE /
  MOL), ball 1.83 / 1.62 (L2 1.97 / 1.87); 3D ball-in-box exchange 1.70 (1.83); 3D receptor binding from both sides
  1.66 (1.90); the 2D coupled case on the multi-compartment path 1.78 (2.00), the older integrators' errors to three
  digits. Matrix rows 3 and 4 MMS → S. `mms/README.md` "3D fixed domains" holds the levels and costs.
- **2026-12-18** — **Verification matrix Tier A: cheap gaps closed by tests only** (branch `test/matrix-tier-a`; no solver
  change). On the runner's multi-compartment path: surface diffusion on a fixed 3D sphere against the exact
  spherical-harmonic decay, second order in h (`test_multi_compartment_3d.py`, row 2 3D ✓); region variables in 3D, a
  membrane potential's exact relaxation and a well-mixed cytosol's fast-diffusion limit (row 5 3D ✓); VCell's lowered
  `coupled_3d` and `receptor_3d` and the region model on two ranks against one, node by node to ≤ 2.2e-14
  (`test_multi_compartment_mpi_3d.py`, rows 3–5 MPI ✓ in 3D); a fixed 2D image model through the CLI, with its
  rasterized twin approaching the analytic run (`test_image_run_2d.py`, row 6 2D ✓). Every capability tried worked.
  `docs/overview.md`'s matrix updated.
- **2026-12-15** — **The method of lines' linear solve tightened to `KSP_RTOL` = 1e-10** (branch `fix/mc-ksp-rtol`;
  `linear_solvers.KSP_RTOL`, set in `multi_compartment` and both `interface_coupled` integrators, still overridable by
  `-ksp_rtol`). At PETSc's default 1e-5 each step's GMRES residual leaked mass: about 1e-12 of a fixed total by t = 2 at
  rtol = atol = 1e-9, found by the ADR 028 increment-2b investigation; now round-off
  (`test_a_tight_integration_keeps_the_total_to_round_off`). The wall time did not grow: fewer Newton iterations
  outweigh the extra Krylov ones (CLI receptor 2D and tutorial-image 3D runs, median 25.7→24.6 s and 28.2→25.0 s).
  `reaction_diffusion` already set 1e-9 and measured at round-off.
- **2026-12-15** — **ADR 028 increment 2b: the moving membrane renewed in the 3D partition; the 3D image refusal
  lifted** (branch `feat/028-inc2b-membrane-remesh`, not yet a PR; ADR 028's increment-2b notes hold the details).
  - **Built:** `backend/partition_membrane_3d.py` (the membrane out of the skeleton, `remesh_surface`, the
    `SurfaceTransfer` and the stops before Netgen: `MembraneRemeshTooCoarse` for the 1 % area bound and τ = 0.1 on
    max|c_const − 1| with a suggested h, `MembraneRemeshTooPoor`, `MembraneRemeshContact`; the pending move at the new
    vertices' provenance); `remesh_partition_3d(membrane_policy=…)`; the sliver-corrected bulk transfer beside a renewed
    membrane; the membrane limits a remesh trigger (`MovingPartition.degraded`); `MembraneRemeshLoop`; every total
    logged per remesh; an image membrane renewed before the run; `runner._refuse_a_3d_image_partition` removed.
  - **Measured:** the CSG furrow at h = 1 renews its membrane at t = 3.45 (increment 1's stop) and stops by name, the
    renewal −2.64 % in area (try h ≤ 0.32); with the stops lifted it runs on to contact in its groove at t = 4.6, totals
    to 1.4e-14. The image furrow (voxel 1, h = 1): SurfaceNets membrane renewed before the run (quality 0.31 → 0.76),
    stops by name at t = 3.25 (−2.47 %, try h ≤ 0.34). The expanding sphere runs to R/R₀ = 2.67, ρ order 1.8
    (h 0.1 → 0.07), totals 1e-14. The 2a groove study's memory: 11.8 GB at h = 0.0625 (the transfer's candidate pairs and the remesher's placement candidates), 5.9 GB with both in blocks (the same result).
  - **Fixed on the way:** the multi-compartment integrator's linear solve ran at PETSc's default relative tolerance
    (1e-5), so at tight integrator tolerances (rtol = atol = 1e-9) totals drifted about 1e-13 per stride, on CSG
    partitions as on images and with no mesh motion; `KSP_RTOL = 1e-10` keeps them to round-off.
  - **Not run:** the furrow at h = 0.125 and 0.0625 on the full partition (millions of tetrahedra, past rank 0's
    4M limit); the early state's convergence is 2a's groove study.

- **2026-12-15** — **ADR 028 increment 2a: the membrane remesher and transfer, standalone** (branch
  `feat/028-inc2a-surface-tools`, not yet a PR; ADR 028's increment-2a notes hold the details). Jim chose increment 2
  for 0.4.1 (3D image moving boundaries); 2b wires these into the partition remesh and lifts the refusals.
  - **Built:** `core/surface_remesh.py` (A6 (c2): split/collapse/flip/smooth after Botsch & Kobbelt 2004, vectorized
    in independent sets, every vertex on the old triangles with its provenance, the enclosed volume restored to
    round-off, per-operation orientation, quality and fold rules, named errors) and `core/surface_transfer.py` (A6's
    planar surface supermesh through libsupermesh, conservative to round-off, the area ratio and the local
    concentration reported).
  - **Measured:** about 5× the spike's remesher after the code review's fixes (4.0–4.3k vertices/s at 14k and 50k vertices; 6.6× before them; short of the 10× target); image membrane quality 0.23 → 0.69 (smallest angle 11.5° → 31°); the A6 groove
    (h = 0.5, t = 1.4) A − 1 = −0.53 %, max w/m 1.227 (spike 1.232); transfer totals ≤ 6e-16 everywhere, second
    order on the sphere and ellipsoid.
  - **The groove convergence study (for τ):** the local concentration converges but is pre-asymptotic at A6's
    levels: max|w/m − 1| 0.227, 0.181, 0.079, 0.022 at t = 1.4 (h = 0.5 … 0.0625) and 0.703, 0.503, 0.278, 0.110 at
    t = 4. τ is Jim's to set.
  - **Code review (2026-12-15):** eight findings fixed, the major one the transfer sending mass to a nested
    same-facing sheet within `gap` (half of it, in the reviewer's three-sphere case); now restricted to the same
    membrane and its nearest layer.
- **2026-12-14** — **ADR 030 built: a time-step guard for the moving cell** (branch `feat/030-step-guard`, not yet a
  PR; ADR 030's implementation notes hold the details).
  - **Built:** `backend/step_guard.py` (`ẑ`, the remembered `λ̂`, accept/shrink/reject, `StepGuardExhausted`); the
    stride's full restore and redo in `stride_moving_cell`; the runner guards every moving-cell run and records
    `dt_requested`, `z_target`, `z_max` (before the run), `strides_rejected`, `strides_shrunk`, `dt_effective`,
    `dt_smallest`, `lambda_hat`, `z_min` (on failed runs too), and logs each interval's strides; tangle stops on the
    other moving routes name the failing move's step ratio and suggest a `Δt` (decision 5).
  - **Measured:** E4-ZV through the CLI at its default `Δt` = 0.25 now completes to `t = 6` (one rejection, then 72
    strides of 0.0833), speed 0.9406 over [4, 6], variation 0.45 % (D131 met); at 0.05 identical to `main`.
  - **Decided (Jim, 2026-12-14):** direct solver calls run unguarded by default (`StepGuard.off`), the runner always
    guards; two ADR 024 CLI tests now assert the guarded stride counts (E3's front reads `ẑ = −1.85` at `Δt` 0.05).
    The floor's `λ̂` is read as the chain's first learned bound.
  - **Review fixes:** a non-finite front law stops at once by name; a stop names only its own move; each ratio carries
    its span (half-move or step).

- **2026-12-13** — **ADR 029 built: the fitted 3D normal; the 3D normal-law refusal removed** (branch
  `feat/029-fitted-normal`, not yet a PR; ADR 029's implementation notes hold the details).
  - **Built:** `backend/fitted_normal.py` (the 1-ring quadratic height-function fit, Jiao & Zha 2008, batched over the
    nodes; the 2-ring below valence 5; `n_area` on a rank-deficient or > 20° fit; the h·κ diagnostic), on rank 0
    through `_FrontSurface` (the partition) and `BoundaryNormal(fitted=True)` (the single-domain front), scattered
    back by global index. Only when the front reads `geom.normal`; 2D bit for bit.
  - **Measured:** the translating ellipsoid's ρ at orders 2.18 (max) / 2.03 (L2), the expanding sphere's 2.11 /
    2.02, both through a remesh; the per-node rate 1.1e-2 / 1.2e-3 / 5.4e-4 on the realized sphere (was 0.44 / 0.09 /
    0.34); totals to round-off; the fit 38 ms per evaluation at 10k nodes (was 0.55 s).
  - **The refusal removed** (decision 8): native and VCell (`normalX()/Y()/Z()`) 3D normal laws with membrane species
    run; the summary names the normal (`normal_3d`) and gives `normal_fit_h_kappa_max`, with a warning above 1.

- **2026-12-13** — **ADR 029 accepted: a membrane species on a 3D normal-law front** (Jim's choice to fix the cause;
  reviewed once).
  - **The defect:** a 3D front moving by `s · geom.normal` moved its nodes by the area-weighted vertex normal. That
    normal is O(h) wrong at valence-5/7 nodes, so the membrane species' per-node dilution was off by 9–44 %, not
    falling with h (found by ADR 028 increment 1's third-level convergence study).
  - **The fix:** `geom.normal` on a 3D moving membrane becomes a 1-ring quadratic-fit normal (O(h²) at any valence),
    for the species and the nodes alike (v = w), with structural fallbacks and an h·κ warning. Measured per-node rate
    error: sphere 1.1e-2 / 1.2e-3 / 5.4e-4 against today's 0.44 / 0.09 / 0.34.
  - **Until it lands:** VCell's 3D normal laws (`normalX/Y/Z`) with membrane species are refused like native ones.
  - **Verification:** a rigidly translating ellipsoid with a manufactured species (the non-spherical case).
- **2026-12-13** — **ADR 028 increment 1: the third-level study and Jim's three decisions** (branch
  `feat/028-increment-1`; ADR 028's implementation notes hold the numbers).
  - **Found:** the manufactured both-sides test's outside rate (1.27) is the realized meshes'. The CSG fill is graded:
    w's own interpolant converges at 1.39 and 1.56 on them, against 1.64 and 1.93 uniformly refined.
  - **Found:** the membrane species' max error stalled near 5e-3 at h = 0.1 and 0.05. The cause is the front
    `a * geom.normal`: the discrete vertex normal leaves each node's dilution rate wrong by up to 0.09–0.44 relative,
    not falling with h. With the same motion as an x-expression the per-node rate is exact and ρ converges at 2. The
    limitation predates increment 1.
  - **Decided and built** (Jim, 2026-12-13):
    - (b) a remesh keeps every compartment no moving surface bounds, bit for bit. Its nodes are held exactly in the
      mesh motion; they had drifted about 6e-14 a move under the iterative extension solve.
    - D (a) the manufactured test moves by a smooth non-uniform x-expression: u rate 2.08, ρ 2.02 (max) and 2.00
      (L2), w 1.27.
    - E (b) a 3D front reading `geom.normal` with species on its membrane is refused by name, native or VCell
      (`normalX()/Y()/Z()` import as `geom.normal[i]`; ADR 029 decision 7), until ADR 029's fitted normal lands.

- **2026-12-12** — **ADR 028 increment 1 built: the 3D moving partition refilled from its own skeleton** (Jim's go,
  2026-12-12; branch `feat/028-increment-1`, not yet a PR). An analytic 3D partition with species on both sides of the
  moving membrane and on it now remeshes its tetrahedra instead of stopping at its first tangle, on any number of
  processes; the moving membrane's own triangles are kept, so a front that degrades them stops by name.
  - **Built:** `backend/partition_remesh_3d.py` (the whole parent gathered to rank 0, the skeleton, A4's pre-checks
    as named stops, Netgen in a spawned child `backend/netgen_child.py` under `$TMPDIR`, the skeleton kept exactly,
    A3 (b)'s fresh-dihedral stop, `Transfer3D` without its sliver correction for the bulk, identity for the
    membranes, both gathered); `backend/partition_front_3d.py` (A3's membrane limits, the 3D contact stop, the
    baseline carried across remeshes); `moving_partition` (the relative dihedral trigger, A1's `PendingMove`);
    `runner` (`can_remesh` for 3D under MPI, the per-remesh log: trigger, sizes, times, rank 0's memory). The 2D
    partition gets A1 too; its remesh stays serial. Deviations: ADR 028's "Implementation notes".
  - **A7 1, the pending stride (A1):** the rotating sphere (ω = 3, Δt = 0.05) to t = 2, radius read at stride ends:
    **+2.53e-3 at h = 0.15** (8 remeshes, 4 pending) **and at h = 0.1** (9, 8 pending), exactly the midpoint rule's
    own `(√(1 + θ⁴/4))^40 − 1 = 2.53e-3`, no step at a pending remesh (spike S1: +4.8 % and +2.5 %). Totals over the
    run within 8.4e-14. One forced pending stride (h = 0.2): totals kept across the pending move (1e-12, asserted), the
    membrane where the stride with no remesh puts it to 2.2e-13 (ρ to 1.1e-12); the bulk residual is the outside's,
    relative L2 3.0e-3 (largest 2.7e-2 of its maximum), the inside's 5.1e-13 (a rigid rotation extends exactly). 2D,
    the rotating disk (ω = 5, h = 0.12, to t = 1.5, 5 pending remeshes): 4.88e-4 a stride, the midpoint rule's level;
    with forward Euler's pending half +1.6e-2 at each pending remesh (7.4e-2 by t = 1.2).
  - **A7 2, the grading (A2):** refills against the realization: the unmoved CSG ball 1,406 → 1,384 (h = 0.3) and
    4,334 → 4,351 (h = 0.2); the rotating sphere 7,393 → 7,289–7,430 (h = 0.15; spike 8.3–8.6k) and 24,954 →
    24,813–25,240 (h = 0.1; spike 43.6–48.0k); the furrow 188,282 → 187,940 at h = 0.45 (spike 457k; refill 8.6 s
    against 23.3 s, of which Netgen 7.0 s). S1 re-measured on the graded refills: a remesh every 0.15–0.25, 7 of 8
    (h = 0.15) and 8 of 9 (h = 0.1) by the dihedral trigger, the rest by the volume ratio, no loop; fresh smallest
    dihedrals 14.5° realized then 15.0–19.6° (h = 0.15), 14.8° then 14.5–19.8° (h = 0.1). Wall 146 s and 328 s (spike
    245 s and 480 s), peak RSS 0.88 and 1.32 GB.
  - **A7 3, memory (A5):** the furrow at h = 0.5 (137k tetrahedra) peaked at 2.76 GB on rank 0, the transfer adding
    1.36 GB (1.35 before the remesh, 1.40 after the refill), over A5's 2 GB at ≤ 150k. So the supermesh kernel now
    assembles blocks of 16,384 new cells (`core.supermesh.BLOCK_CELLS`): 1.82 GB there (transfer 4.9 → 5.2 s), and
    **1.96 GB at 188k** (h = 0.45; 4.25 GB before; per remesh: gather 0.1 s, skeleton 0.4 s, pre-checks 0.04 s, child
    7.2 s, tags and submeshes 0.5 s, transfer 7.3 s). The 500k case of decision 8 is not run.
  - **A7 4, MPI:** the rotating sphere at h = 0.2 to t = 0.6 on two ranks (two remeshes, each new parent split
    2,189 / 2,190 and 2,361 / 2,354 cells) against one, node by node: u 1.2e-11, w 9.8e-12, ρ 6.4e-12; totals to
    1e-12. The kinked skeleton forced past the pre-checks under `mpiexec -n 2`: Netgen's child died by signal 10
    (signal 6, after "more elements on face", in a serial run of the same skeleton; the spike saw 6, 10 and 11), both
    ranks raised `NetgenChildFailed` and exited 0.
  - **A7 5, a nested static compartment:** a nucleus inside a cell translating at 0.5 (h = 0.15): its membrane's
    coordinates and species bit for bit across the remesh; its bulk species' total to 1e-12, its values changed by up
    to 9.8e-5 (the nucleus is refilled too); the run stopped by name at t = 0.4 on contact with the nucleus.
  - **Also measured:** the manufactured solution on both sides of an expanding sphere (a space-varying Robin
    coefficient outside, one forced remesh, t = 0.5), h = 0.2 → 0.1 with 4 → 16 strides: u 9.8e-2 → 2.0e-2 (rate
    2.27), the outside's w 2.9e-2 → 1.2e-2 (1.27), ρ 2.0e-2 → 5.1e-3 (2.00). The furrow (h = 1) stops by name at
    **t = 3.45** by the quality test (0.447 < 0.45), after 3 remeshes, as A3 derived. An expanding sphere (R₀ = 0.3,
    h = 0.2) stops at t = 0.6, R/R₀ = 2.0, by the longest edge. A 3D image membrane (voxels h/2) as built: edges
    0.23 h–1.5 h, quality 0.375; no limit fires. The kink is refused first by the orientation check, its fold reads
    cos −1.000 with one orientation per surface.
  - **Not done:** the Apptainer `--containall` runs of the child (CI smoke (c) and (d) now run the 3D rotating sphere
    to its first remesh; not run locally); the 500k-tetrahedra case.

- **2026-12-12** — **ADR 028 Amendment 1 accepted: what spikes S1–S5 settled** (Jim's request; reviewed once;
  nothing changes until Jim accepts it). Evidence: branch `spike/028-3d-partition` (`d114fc0`, not for merge), its
  `spike/028/NOTE.md` and logs.
  - **Worked as accepted:** the 3D refill from the skeleton, Netgen in a spawned child, the exact transfers and the
    relative dihedral trigger carried the rotating sphere to t = 2 at h = 0.15 and 0.1 (it tangles at t = 0.3 on
    `main`): 8–9 remeshes, no remesh loop, totals to ≤ 1.1e-14, no surface point added.
  - **Proposed (A1–A7):**
    - A1: complete a pending stride by carrying its prepared membrane displacement across the remesh by node
      identity. Forward Euler's pending half drifted the radius about 2.5 % (h = 0.1) and 4.8 % (h = 0.15) by t = 2,
      failing decision 8's 1e-2; the fix is untested, its test reads the radius at stride ends.
    - A2: the refill fills as the realization did, capped at `maxh = 2h` (the CSG route fills without `maxh`; the
      refill's uniform `maxh = h` gave 2.4× the tetrahedra and a stride 2.6× slower).
    - A3: membrane factors longest > 2×, shortest < 0.5×, quality < 0.5× as built (floor 0.1), edge ratio dropped,
      and a named stop when a refill's fresh dihedral falls below a quarter of the as-realized one. The CSG furrow
      then stops at t = 3.45 (h = 1) and 2.2 (h = 0.5); image membranes do not stop at t = 0.
    - A4: pre-checks in the order orientation (divergence theorem), collapsed, fold with one orientation per surface.
    - A5: re-measure rank 0's peak after A2 (4.3–4.5 GB at 457k tetrahedra, from the transfer); reduce the supermesh
      kernel's memory if over a stated budget; then a size limit.
    - A6: increment 2 remeshes the membrane by local operations (c2), curvature-sized, the volume restored, with a
      per-old-triangle planar surface supermesh (totals to 6e-16, second order on smooth surfaces) and named stops on
      the global area change (1e-2) and the local area ratio, whose bound a convergence test at h = 0.5, 0.25, 0.125
      sets (the furrow's groove, narrower than h, is the open accuracy question).
    - A7: increment 1 measures first A1's drift and pending-move totals, the grading, memory, the MPI solver loop and
      nested-membrane clearance.
  - **Reviewed once** (3 major, 1 minor–major, 3 minor): one disputed in part (a pending move's totals are kept by the
    moment carry; the residual is local), the rest adopted.

  - **Decided** (Jim, 2026-12-12): A1–A7 as recommended.
  - **Next:** increment 1's implementation (A7's measurement order first).
- **2026-12-11** — **The MMS order gate runs only the solver each test checks** (Jim's request).
  - **Found:** `tests/test_mms_suite.py` called `mms/runner.py::run_case`, which sweeps every applicable fenics
    solver of a case, cached per worker. Each `[<case>-fenics-be]` test also paid for the method-of-lines sweep
    (most of a moving case's time), and when a case's `-be` and `-mol` tests landed on different xdist workers,
    both sweeps ran twice.
  - **Changed:** `run_case(path, solvers=None)` takes an optional filter (default all, so the command line is
    unchanged); the test passes its one solver and caches per (case, solver). The verdict (`order(L∞) ≥
    expected_order_h − 0.5`, same levels and dt rules) is untouched.
  - **Checked:** old (all solvers, one process) against new (one solver per fresh process).
    `box_static_diffusion` (BE) and `bulk_static_reaction_timedep_static_box` (BE, MOL): every L∞, L2, order
    and verdict bit-identical. `bulk_translation_diffusion_box`: BE bit-identical; MOL orders identical, one
    level's L∞/L2 differing at 3e-13 / 5e-13 relative (round-off; a process that ran BE first, not inspected
    further). Wall times on a shared, loaded machine: the moving case 2069 s for all solvers against 213 s
    (BE) and 1858 s (MOL); the static reaction case 43 s against 35 s (BE) and 7 s (MOL).

- **2026-12-11** — **ADR 028 accepted: the moving partition in 3D** (Jim's option (a); reviewed twice).
  - **Found:** an analytic 3D partition runs only to its first tangle (`can_remesh` is 2D and serial): a sphere
    rotating in a box, species on both sides and on the membrane, h = 0.15, stopped at t = 0.3 with "the moving
    partition failed … the motion has tangled the mesh". A 3D image partition is refused before realization here
    (`_refuse_a_3d_image_partition`) and in VCell (`FenicsSolver.threeDImageRefusal`).
  - **Probed:** a moved 3D partition's own skeleton (every membrane and box triangle) refilled by
    `realize._netgen_from_surfaces` keeps every triangle and every region's volume to 15–16 digits (47k → 43k
    tetrahedra in 1.6 s, 87k → 97k in 4.0 s), so libsupermesh's per-compartment projection keeps totals to 2e-16 and
    linear fields to 5e-13. Netgen refilled skeletons with membrane triangle quality down to 0.26, failed (caught) on
    a badly tangled one, and **aborted the process** ("more elements on face") on a kinked one.
  - **First draft** (superseded by the reviews below): a refill from the skeleton with a 3D slide, and the image
    refusal lifted once built.
  - **Reviewed independently** (7 major, 2 minor; none disputed). The central finding: the refill never renews the
    moving membrane's triangles, and the furrow front degrades them (quality 0.08 at h = 1 and 0.054 at h = 0.5 by
    t = 12, earlier at a finer h); a fixed-connectivity slide, probed here, does not hold them either. **Revised to
    two increments:** (1) the refill with exact transfers, a membrane shape-and-size stop, a dihedral trigger
    relative to the fresh mesh only, Netgen in a freshly spawned interpreter, the rank-0 gather; (2) a remesh of the
    moving membrane with a conservative surface transfer and the per-compartment sliver transfer. The 3D image
    refusal stays until increment 2 passes on an image skeleton. A manufactured outside solution replaces the
    "exact" uniform fields; the kink abort reproduced (its membrane folds back, cos −1, which the fold check catches).
  - **Reviewed a second time** (4 major, 4 minor; none disputed): increment 1's membrane size stop fires early (the
    furrow at t ≈ 2.4 of 12 at h = 1, an expanding sphere at 1.46 R₀), so it serves 3D analytic cells that move nearly
    rigidly; the membrane thresholds made relative to the as-built membrane (image membranes); a space-varying Robin
    coefficient for the manufactured outside solution; increment 2's surface transfer questions (measure, unprojected
    triangles, area kept) left to S5 explicitly; the Netgen child under `$TMPDIR` with `SOLVER-RELEASE.md` amended.
  - **Decided** (Jim, 2026-12-11): decisions 1–8 as recommended; order (a): the spikes S1–S5 first, then increment 1
    (shipped on its own: 3D analytic cells that move nearly rigidly), then increment 2 (the moving membrane remeshed;
    required before the 3D image refusal is lifted here and in VCell).
  - **Next:** the spikes S1–S5.

- **2026-12-11** — **E3's ZV area test compared where it has settled.** vcell-core D129 (#193, commit 61dc073)
  changed ZV's front law to `v₀a₀/a − k(a − a₀)` and its exact area at t = 1 to 4.3463. Its transient decays at
  ≈ 14.2 per unit time (26.7 before) and is still 2e-7 of the area at t = 1, so
  `test_vcell_cores_e3_reaches_its_exact_area_at_t1[zv]` failed on `Δt` error (1.45e-8 relative at h = 0.1,
  Δt = 0.01, against 1e-9); vcell-fenics was unchanged (the old document still matches to 1.8e-13). Jim chose to keep
  the test a check of space only: ZV is now compared at t = 2.5 against its equilibrium (the root of the law, from
  the document's `v₀`, `a₀`, `k`); ZS stays at t = 1. The test is renamed `test_vcell_cores_e3_reaches_its_exact_area`.

- **2026-12-11** — **A rejected method-of-lines step restarted from the wrong point (found by the 0.3.0 qualification).**
  - **Found:** the full integration suite on main failed three MMS method-of-lines cases with time-dependent data
    (`bulk_expansion_timedependent_static_box`, `bulk_static_reaction_timedep_box`,
    `bulk_static_reaction_timedep_static_box`) at order 0.52. Bisected to #265 (ADR 022's per-species tolerances),
    which exposed an older bug: `reaction_diffusion._run_time_stepper` handed TS `state`'s own vector as its
    solution while `_set_state` copies every stage iterate into it, so a rejected step restarted from the rejected
    iterate (an error ≈ |u̇|·dt₀ at every h). ADR 022's tighter tolerances made the first step's rejection routine.
  - **Fixed:** TS steps its own copy, copied back after the solve. `multi_compartment` and `interface_coupled`
    evaluate on separate per-species functions and are unaffected. New fast test
    (`tests/test_mol_rejected_step.py`): a forced first-step rejection on `u̇ = cos(ωt)` keeps the exact
    `sin(ωt)/ω` to 1e-6; it fails without the fix. The three MMS cases pass again.

- **2026-12-10** — **The front update damps its odd–even mode (ADR 026, built).**
  - **Built** (`backend/front_update.py`, `backend/moving_partition.py`):
    - **The front law's kind** (decision 2), classified once when the partition is built and logged: `s * geom.normal`,
      or `trace(v) + s * geom.normal` with `v` held at zero on the moving membrane by a Dirichlet-zero condition on
      it; `s` reads neither `geom.normal` nor a solved velocity. A held front asserts `|trace(v)| ≈ 0` at every move.
    - **The entropy corner rule** on normal-law fronts (decision 1), at compressing corners only, before the midpoint
      combination; the factor capped at 4, the capped node moves counted in the log and the summary
      (`front_corners_capped`). **The Akima slide** for them; other fronts keep the cubic-spline slide and no rule.
    - **The front's loop on rank 0** (decision 6): ordered once from every rank's owned edges, gathered at every move,
      the rule, the midpoint combination and the slide made there, and the displacement sent back to every rank's owned
      and ghost nodes; the contact check runs there too. The slide and the contact check now run under MPI for every
      partition front (amending ADR 025 decision 1 (a)).
  - **Measured:**
    - **E4-ZV without a tension**, Δt = 0.01, no remesh, to t = 2.5: the rear's sawtooth amplitude at most 0.00057,
      0.00079, 0.00058 at h = 0.1, 0.075, 0.05 (main: up to 0.011), at most 2 sign flips in a 13-node window; at
      t = 1.6 the area within 6.2e-4, 3.9e-4, 2.6e-4 and the centroid within 3.5e-4, 6.3e-4, 3.0e-4 of main's.
    - **E4-ZV through the CLI** with remeshing, h = 0.1, Δt = 0.005: completes to t = 6 (main: front contact at
      t = 4.42), 4 remeshes, no corner capped; speed 0.947 over t ≥ 1, peak `m` 13.5 at t = 6 (not compared with
      vcell-core's speed, a separate question).
    - **A seven-toothed cell under an outward normal front** (h = 0.05, Δt = 0.005): its area within 0.10 % of the
      exact entropy solution's to t = 1.2 (main tangles at t = 0.295).
    - **An L-shaped segmented cell** (ADR 025's moving_bleb stand-in): runs to t = 2 with one remesh and X + B kept to
      4.5e-14; without the rule and slide it stops by self-contact at t = 0.96.
    - **Akima against PCHIP** (decision 3): PCHIP puts the toothed front 3.1e-3 off the exact area at t = 1.2, past
      the 0.3 % bound, so Akima is kept.
    - **Under MPI**, two ranks against one, the disk with a rotation, a normal front and a trace-driven normal front
      (analytic and image): every field node by node to 3.7e-13–6.1e-12 and the area to ≤ 3.1e-12, asserted below
      1e-10 (before: the area to 1e-3, the
      parallel run not sliding).
    - **Regressions:** E4-ZV's transient order (area 3.18, 2.07), E4-ZS0's criteria, E3's time order, the moving
      partition's exact-solution and remesh tests unchanged.
  - **Found:**
    - The box's bounds were reduced with the object `allreduce` (`MPI.MIN` of numpy arrays), which hangs under MPI; a
      buffer `Allreduce` now.
    - **Pre-existing:** `test_moving_cell.py::test_vcell_cores_e3_reaches_its_exact_area_at_t1[zv]` fails on main
      too (the area 4.346293283 against the exact 4.346293346, 1.4e-8 relative, against a 1e-9 tolerance), with
      main's own `MovingPartition`; not caused by ADR 026.
  - **Not done:** E4-ZV under MPI (the moving cell is serial, ADR 023 decision 7); the mbsolver comparisons, whose
    fronts are vector velocities on the single-domain path, which ADR 026 does not change.

- **2026-12-11** — **ADR 027 implemented: a prescribed moving front, second order in time** (branch
  `feat/027-prescribed-front-order`).
  - **The single domain** (`discrete._MeshMotion.advance(front_time=…)`, `DiscreteProblem.step` / `advance_mesh` /
    `_move`): two half-moves by the explicit midpoint rule, the front read at `tⁿ` and `t^{n+½}`, each half slid and
    harmonically extended; the volume ratio, the effective dilution rate and the mesh velocity over the whole step; a
    tangle in either half undoes both, so the ALE driver remeshes and redoes the whole step. Backward Euler refreshes
    its Dirichlet values at `tⁿ⁺¹` on the moved mesh, solves with `sim.t = t^{n+½}` and restores `tⁿ⁺¹`.
  - **The partition** (`multi_compartment`, `moving_partition`): the first half read at `tⁿ`; `D₂ = (Δt/2)(2F₂ − F₁)`
    prepared on the midpoint mesh before the integration (a predictor over the first half when the front reads a
    species, `MovingPartition.reads_species`) and made after it; the forms read dedicated `w_stride`, `v_stride`,
    `w_membrane_stride`; a pending half by forward Euler at `t^{n+½}`.
  - **Measured:** the FRAP translation's centroid 0.0427 / 0.0104 / 0.0026 / 0.00065 at Δt = 0.1 … 0.0125 (order
    2.0; 0.27 / 0.13 / 0.062 / 0.031 before), Dex riding the cell under backward Euler; a uniform dilation and a
    rotation on the single domain order 1.92–2.00 (first order before); the partition's dilation, the rule's recursion
    to round-off, and a normal speed reading `sim.t`, order 2.03 / 2.07 (0.17 / 0.85 before); a species drifting
    with the dilation stays uniform to 2e-10. The summary names the scheme (`run.scheme`).
  - **Cost** (a backward-Euler step, the harmonic extension by LU): FRAP 2D, 21k cells, 0.157 → 0.255 s; the 3D
    furrow, 17.6k tetrahedra, 0.71 → 1.27 s. **Decided by Jim (2026-12-11): the extension by CG + GAMG**, the
    partition's settings, LU only as a fallback: 0.090 s and 0.275 s per step, CG agreeing with LU to 1.3e-10 / 1.4e-12.
  - **The predictor's order** on a species-reading front, 1.68 / 1.72 (first order, 1.01, without it), accepted by
    Jim 2026-12-11.
  - **Independent review** (no blocking defect): the MMS harness and the mb scripts set the step's end time after
    `step()` (fixed: before it; `step()` documents the precondition); the deforming-front fixture's quadratic front
    blows up inside t = 1 (replaced by a bounded shear); the 3D furrow's waist is remesh-driven (Δt = 0.05 gives 0.052
    / 0.055 / 0.187, not smooth in Δt), bound 0.35; a negative control for the predictor; one reads-species test; a
    step ratio recorded only for an applied move.
  - **Tests that pinned the old timing, rewritten:** the translation's shift (`k − ½`, backward Euler and the method
    of lines), the image cell's translation, `test_backend_bulk_motion`'s `1.1⁵` (now `1.105⁵`); the 3D furrow's
    waist at `h = 0.645` ends 0.30 off (0.25 before), its bound raised from 0.3 to 0.35.
  - **Cross-validation:** `mb_translation` unchanged; `mb_expansion`'s radius 0.14 % → 0.01 % off exact;
    `mb_swept` deform: our extent now the exact `[2.357, 9.253]` (was `[2.359, 9.237]`), so the gap to mbsolver's
    `[2.368, 9.103]` and the species' relL2 grow (2.70 → 2.79 %): mbsolver's own error. RacRho (`racrho_front.py`,
    h = 0.08) within 0.1 % of before at dt = 0.005 and 0.01 (area and mean `a` slightly closer to mbsolver,
    centroid and leading edge 0.001–0.002 further).
- **2026-12-10** — **ADR 027 accepted: a prescribed moving front, second order in time.**
  - **Found** (the FRAP comparison, branch `xval/frap-moving`): a disk translating at `(4, 5 sin 10t)` follows its
    exact path to first order on the single-domain route (y-centroid error 0.27, 0.024, 0.012 at Δt = 0.1, 0.01,
    0.005). The front's velocity is read once per step at the step's end; that right-endpoint sum reproduces the
    measured errors to every digit. The moving partition reads its halves at `t^{n+½}` and `tⁿ⁺¹` (first order too),
    and its species' mesh velocity is the first half's; only the T9 route has the explicit midpoint rule.
  - **Proposed:** the explicit midpoint rule on every route (`sim.t` at `tⁿ` and `t^{n+½}`; on the partition with
    no extra front evaluation, a predictor only for a front that reads a species); the species' `w` the stride's own
    displacement; backward Euler's forms at `t^{n+½}` on a moving mesh, so a species advected with the front still
    rides it; ADR 026's corner rule per evaluation; a pending half-move by forward Euler. The FRAP's error at Δt = 0.1
    would fall to 0.043 (the rule alone).
  - **Reviewed independently** (11 findings, 4 major): the membrane species' `v` and `w_Γ` given dedicated
    functions; the `w` test rebuilt with a drift; two runner tests that pin today's right-endpoint sum, rewritten
    with `k − ½`; the RacRho comparison (`racrho_front.py`) added; backward Euler's split time spelled out.
  - **Decided** (Jim, 2026-12-11): decisions 1–6 as recommended.
  - **Next:** the implementation.

- **2026-12-10** — **Moving boundaries on 3D image geometries (ADR 025, part 2): the single-domain path, a locally
  conservative 3D remesh transfer, and the 3D remesh under MPI.**
  - **Built:**
    - **Scope (decision 3 (b)):** a 3D image with its species inside the prescribed front runs on the single-domain
      ALE path; a 3D image on the moving partition (species outside the cell or on its membrane) is refused in the
      runner before anything is realized (`runner._refuse_a_3d_image_partition`).
    - **Thin features (decision 2 in 3D):** at `t = 0` the moving region's boundary is measured
      (`local_thickness`, as the remesh does) and a region thinner than the 3D remesh can carry (under `h`, twice its
      floor) is refused, naming the image's thin feature and the `h` that would carry it, instead of
      `PinchOffError`'s "neck closing" at the first remesh (`runner._check_thick_enough_to_remesh`; analytic and
      image, serial and MPI). An image feature thinner than `h` is usually smoothed away by the realization (ADR 012);
      one that survives (a 0.6-thick plate in a voxel-0.25 image, realized 0.41 thick at h = 1) is refused. The check
      applies to every 3D moving region, analytic ones and runs that may never remesh included: deliberately, since
      whether a run remeshes is not known at the start (ADR 025, amended).
    - **The transfer (decision 3.2; #181):** `core/supermesh_transfer_3d.py`, called by
      `bulk_remap_mesh.remap_bulk_function_3d` for every field the rebuild transfers (the current and the previous
      step's), with one supermesh per remesh (`supermesh_transfer_3d.Transfer3D`, built once and applied to every
      field and component, as ADR 016's transfer is per compartment). libsupermesh's projection over
      `Ω_old ∩ Ω_new`, per field by ADR 016 decision 3's rule: the **consistent** projection, or the lumped one
      (normalized by each node's covered mass: a convex combination of old values) for a non-negative field the
      consistent one would make negative below `-1e-12` of its maximum. A node outside the old region takes its nearest
      covered neighbour's value. The slivers' mass is **put back where it was lost** (Jim, 2026-12-10: local
      redistribution): each old node's mass outside the new region to the nearest new boundary nodes facing its way
      (normals agreeing) within two boundary edges, 8 by their lumped masses, widened to 16 or 32 if 8 would raise a
      node by over a quarter of the field around it; the lumped variant's extrapolated mass taken from each node's own
      neighbourhood by what each still holds, never more, the rest from the next ring (at most three). No factor;
      nodes away from the slivers untouched. Two paths: this, and the **layer factor** (one factor within [0.5, 2] on
      the new nodes not wholly covered or on the boundary, with its "layer added", "global scaled" and "global added"
      ways) as the fallback when the local correction cannot be made. Each remesh logs the slivers' share of the
      total, the path taken, the largest node change and where, and the largest increment. A failure building the
      transfer on rank 0 is raised on every rank too. A failure on rank
      0 (the remesh, the transfer, the thickness check) is shared as a message and raised on every rank. The old
      interpolation is kept as `interpolate_bulk_function_3d`.
    - **MPI (decision 3.1 (b)):** `remesh_region_3d` gathers the region to rank 0 in a canonical order (the nodes by
      their input index, the cells by their sorted nodes: `remesh_3d.gather_mesh`), remeshes it there and creates the
      new mesh from rank 0's arrays; a failure is raised on every rank; a gathered region over `_MAX_IMAGE_TETS` is
      refused. The serial path takes the same canonical arrays, so a parallel run builds the same mesh as a serial
      one. The transfer gathers both meshes' nodes and cells to rank 0 by global index and sends each rank its
      owned and ghost values. The ALE driver's sliver check now reduces over the ranks (a collective), so every rank
      takes the same remesh decision.
  - **#181:** item 1 (a tetrahedral supermesh) was done by ADR 016; items 2 (the domain mismatch: the boundary-layer
    correction, option (c)) and 3 (boundedness: ADR 016's per-field rule, consistent unless it would go negative)
    are built here. Its acceptance, by default: linear fields exact and the total kept to round-off with no correction
    on coinciding domains, the interior untouched and a non-negative field non-negative (to `1e-12`) on a remeshed
    ball (`test_backend_ale_3d.py`); the 3D furrow's correction confined to the boundary layer (below). It can close
    when this merges.
  - **Measured:**
    - **The slivers' mass** (the consistent projection's raw total is the overlap's mass exactly, so its uncorrected
      change is the old-only slivers' mass): forced every third step at h = 1, 1.55e-3, 4.7e-4, 1.06e-3 (analytic) and
      2.31e-3, 1.07e-3, 1.06e-3 (voxel-0.5 image), every total kept to 1e-12, every remesh by the local path. The
      largest node change: 2.8–5.2 % (analytic) and 3.5–7.3 % (image) of the field's maximum, at the slivers; the
      largest increment 3.1–9.3 % and 5.1–7.9 % of the field around the receiving node (asserted ≤ 25 %); the layer
      factor changed every layer node by 0.1–0.2 %. On a ball with its boundary moved in on one cap only, the
      local correction leaves every node away from the cap unchanged to round-off, the layer factor changes all of
      them (`test_backend_ale_3d.py`). (The interpolation it replaces changed
      the total by 4e-4 – 1.4e-3 with no account of where, #181.) The lumped variant fills the slivers by its
      normalization, so its uncorrected change is smaller (5e-6 – 1.4e-4) but not a sliver mass.
    - **Accuracy:** the consistent projection's error on a smooth Gaussian across a remesh is 3.6e-2 against the
      lumped one's 5.4e-2 relative L2 at h = 0.15 (the reviewer's measurement; `test_backend_ale_3d.py` asserts the
      consistent one smaller by 20 %).
    - **The layer:** 76–83 % of the nodes at h = 1, 60–66 % at h = 0.5–0.645. The 3D remesh multiplies the node count
      6.7–8.7× (1,347 → 9,907 at h = 0.645; 2,261 → 19,738 at h = 0.5), its surface coming from SurfaceNets at half
      the lattice spacing: boundary nodes are 58–74 % of the new nodes (the reviewer's measurement). That is why the
      layer would be most of the mesh had the layer factor been kept, and a cost of its own (recorded, not changed).
    - **Cost**, with one supermesh per remesh: building it 0.62 s for 4,874 → 41,031 tetrahedra at h = 0.645 (the
      remesh: 4.0 s) and 1.30 s for 8,732 → 89,213 at h = 0.5, of which the local correction's maps (the nearest
      boundary nodes, the neighbourhoods) 0.11 s and 0.27 s; then 0.02 s or less per field; peak memory up 223–243 MB.
    - **The 3D twin** (the furrow's ball off the lattice, voxels 2h, h, h/2 at h = 1, to t = 2 past a remesh): volume
      within 47 %, 10 %, 3.9 % against the analytic run's own 1.3 % from h to h/2 (the bound not met, recorded as in
      2D: the realization's smoothing at ≈ h); centroid 0.07, 0.03, 0.008 voxel, a half-voxel shift 0.52; Dex's L2
      0.23, 0.13, 0.13 (the analytic run at h/2: 0.12, so set by the mesh, not the image).
    - **MPI:** the 3D furrow, analytic and image (voxel 1), on two ranks through its rank-0 remesh: the region split
      across both ranks, the fields as on one rank to ≈ 2e-15 at every output, every total kept.
  - **Next:** VCell's side (I9).

- **2026-12-10** — **ADR 026 accepted: the front update damps its odd–even mode** (the rear-edge spike's remedy 3).
  - **Found** (spike, branch `spike/rear-edge`, not for merge): E4-ZV's rear sawtooth is the front discretization's.
    The centred facet normal cannot see an odd–even mode, the periodic cubic-spline slide overshoots at the corner the
    retracting rear forms and writes it back every step, and the myosin feedback through `trace(m)` does not drive it
    (frozen, it grows faster). An entropy-satisfying corner rule with an Akima slide removes it at h = 0.1, 0.075 and
    0.05 (amplitude ≤ 0.0008 against up to 0.011), the area and x-centroid within 6e-4 of main's before the onset; a seven-toothed
    prescribed outward front that main folds at t = 0.295 then runs to t = 1.2.
  - **Proposed:** the corner rule and the Akima slide on 2D **normal-law** fronts of the moving partition (prescribed
    `s * geom.normal`, and a growing front held at `v = 0`); material membranes, free fronts (E4-ZS, which the rule
    makes worse) and vector velocities keep today's update, as does the single-domain path for now; the front's loop
    gathered on rank 0 under MPI. The rule is `O(h²)`-consistent (not the identity), neutral at linear order on the
    sawtooth and damping at second order; a seven-toothed prescribed front follows the exact entropy solution to
    within 0.10 % to t = 1.2 where main tangles at t = 0.295.
  - **Reviewed independently** (14 findings, 2 blocking: the rule is not the identity on a smooth front, and it breaks
    rigid and material motion; both addressed by restricting it to normal-law fronts).
    A second review (6 findings) tightened the normal-law classifier (the speed reads neither the normal nor `v`;
    ZV's `v = 0` checked on the membrane), the tolerances, the Akima/PCHIP arbiter, and the MPI gather.
  - **Decided** (Jim, 2026-12-10): decisions 1–6 as recommended.
  - **Next:** built (the entry above).

- **2026-12-10** — **A moving front's step ratio, logged and summarized (rear-edge remedy 2, accepted by Jim).**
  - **Built** (`backend/front_step.py`): each mesh move records `r = max |d_i| / ds_i` over the front's nodes, the
    node's displacement over its shortest front edge, on the mesh before the move. **Per move:** a half-move on the
    moving partition (prescribed fronts with species and the moving cell, `MovingPartition.prepare`), a whole step
    (backward Euler) or stride (method of lines) on the single-domain route (`discrete._MeshMotion`), where the same
    front at the same Δt therefore reports about twice the ratio. Under MPI a node's spacing is its shortest front
    edge over every rank, and the maximum is reduced with its time and position. A failed run that moved its front
    writes a `summary.json` (status, error, the ratio). The runner logs the largest `r` of each output interval, puts the run's largest in the summary's
    `run` (`front_step_ratio_max`, `_t`, `_position`), and above 0.3 adds `front_step_ratio_note` and warns once
    ("a smaller Δt is advised"); on a failed run it logs the largest before the error. Δt stays the user's.
  - **Why 0.3:** the rear-edge spike (`spike/rear-edge`, NOTE item 2) measured E4-ZS's tangles at `r ≈ 0.39–0.44`
    and a completed run at `r ≈ 0.20`, per half-move: the threshold is calibrated for the partition's routes.
  - **Found:** the moving-boundary SimulationTask `SimID_274641196` (a rigid translation at unit speed) runs at
    `r ≈ 1.04` at its own `dt = 0.1`: its front moves about one node spacing per step. Harmless for a rigid
    translation; the advice is for fronts that fold.
  - **Not built:** the free edge's limit `2η/(β m_edge)` (E4-specific, a question for Jim); automatic sub-striding
    (remedy 2 (b), not chosen).

- **2026-12-10** — **Moving boundaries on 2D image geometries (ADR 025, part 1); prescribed fronts under MPI.**
  - **Built:**
    - `check_moving_boundary` no longer refuses an image geometry.
    - The runner checks the moving membrane on the realized mesh (`backend/membrane_shape.py`). It must be one
      closed curve (2D) or surface (3D). Other shapes are refused by name:
      - "encloses N holes (pockets of `<outside>` inside `<inside>`)";
      - "`<inside>` is in N pieces (areas …)";
      - "ends on the box (the image edge …)", or "ends … where `<inside>` meets another subvolume" at a
        junction of three regions;
      - "touches itself", at a vertex or ridge shared by more than two elements, or (3D) at a vertex whose
        triangles form more than one fan.
    - The check runs for analytic and image geometries and for all three loaders; the pair loader met no
      moving-boundary refusal before.
    - Under MPI each rank's owned facets are gathered to rank 0, which decides and broadcasts.
    - A prescribed motion (a membrane or a volume) on a 3D image is refused in the runner, before anything is
      realized, until part 2.
    - The T9 moving cell (ADRs 023, 024) is outside ADR 025. It keeps `moving_cell_scope`'s refusals, and on an
      image geometry, which `realize_multi_compartment` would otherwise take, it is refused by name.
  - **Found and fixed:**
    - **A static compartment's species was traced onto the moving membrane.** A species in a compartment that
      does not touch the moving membrane (a nucleus inside a moving cell) failed with "nodes have no coincident
      twin", for analytic geometries too. The front now traces only the species beside the moving membrane.
    - **Prescribed fronts under MPI, two pre-existing bugs, both analytic and image:**
      - The single-domain path read each move's cell volumes with the ghost cells' entries still 0, so the first
        move stopped with "non-positive cell volume (min=0)". The volumes are now sent forward to the ghosts.
      - The partition matched ghost front nodes to membrane nodes on the same rank, so one rank raised and the
        other hung in a collective. Now only owned nodes are matched, and the ghosts are filled from their
        owners.
      - The partition's traces and normal had the same rank-local matching, and its normal left out the
        membrane facets a rank holds as ghosts. A node copy (`moving_partition._NodeCopy`) now fills each
        node from whichever rank holds its twin, sums onto the owners and sends forward. A node no rank can
        fill is raised on every rank.
      - `tests/test_moving_mpi.py`: both paths, analytic and image, on two ranks against one, with every total
        kept to 1e-12 and the fields compared node by node. The partition case adds fronts driven by the
        normal and by a species' trace, and checks that the membrane is split across both ranks. In parallel
        the partition still neither slides, checks contact nor remeshes (ADR 016 decision 8).
      - Not fixed (not routed): `coupled.py` 451–457 and `interface_coupled.py` 299–307 read an unscattered
        `assemble_vector` with the same ghost entries; the runner no longer routes to either.
  - **Measured** (`tests/test_image_moving_boundary.py`; the image is VCell's vertex-centred lattice):
    - **Fast tests:** a translating image cell moves exactly as the analytic one (to 1e-12) and keeps every total.
      Membrane species ride an image partition, with C + B kept to 1e-12.
    - **Refusal tests:** pocket, pieces, an island about 1 across and a cell cut by the image edge, each refused
      by name, through the SimulationTask, `.vcml` and pair loaders. A one-voxel island under h vanishes in the
      realization with a warning, and the run goes on (ADR 025 amended).
    - **Rasterized twins** (integration). The disk is placed off the lattice in both the analytic document and
      its image: a lattice-centred disk with an integer-voxel radius is off by a pixel-count error of several per
      cent, which the first measurement had mistaken for smoothing. Cases: the furrow (single domain, h = 0.6) and
      the partition's disk with a membrane species (h = 0.5). Differences from the analytic run at h:

      | Case | | 2h | h | h/2 | Analytic run's own h → h/2 change | Half-voxel shift at h |
      |---|---|---|---|---|---|---|
      | Furrow | area | 4.4 % | 0.87 % | 0.42 % | 0.10 % | 0.86 % |
      | | total | 5.3 % | 2.2 % | 0.79 % | 0.50 % | 2.5 % |
      | | centroid (voxels) | 0.13 | 0.03 | 0.06 | — | 0.58 |
      | | field L2 | 2.2 % | 1.7 % | 1.5 % | 0.83 % | 3.0 % |
      | | raster's pixel area vs the disk | +1.3 % | +0.55 % | +0.31 % | | |
      | Partition | area | 19.7 % | 3.6 % | 1.4 % | 0.02 % | 3.6 % |
      | | C total / L2 | 19 % / 3.2 % | 3.1 % / 0.36 % | 1.4 % / 0.38 % | 0.01 % / 0.03 % | 0.2 % / 3.6 % |
      | | B total / L2 | 10 % / 3.8 % | 0.9 % / 1.1 % | 0.23 % / 0.78 % | 0.01 % / 0.02 % | 2.5 % / 3.4 % |
      | | centroid (voxels) | 0.09 | 0.06 | 0.03 | — | 0.40 |
      | | raster's pixel area vs the disk | −5.7 % | −0.21 % | +0.02 % | | |

      - **Asserted:**
        - the centroid within 0.2 voxel at every size; the half-voxel shift fails this, so the check
          discriminates;
        - the area and the totals fall ≥ 1.4× from 2h to h and do not grow from h to h/2;
        - the field L2 differences do not grow.
      - **Recorded, not asserted:** the ADR's bound (within the analytic run's own change at h/2) is not met. The
        raster's own area is within 0.3 % at h/2. The remaining 0.4–1.4 % is the label field's smoothing at ≈ h
        (ADR 012) biasing the realized shape, larger at a smaller radius/h.
    - **Image partition remesh** (ω = 5): three remeshes, every total to 6e-14.
    - **A static nucleus inside a moving cell**, analytic and image: carried through 2–3 remeshes, totals to
      ~1e-14. Shrinking the cell onto it fires the contact stop against `nm`: t = 0.825 analytic (0.835
      expected), 0.725 image.
    - **Shape-check verdicts** on realized image membranes agree on one and two processes.
    - **An L-shaped segmented cell** pushed out along its normal stops by self-contact at its inner corner at
      t = 0.96, with X + B kept to 1.3e-14 (measured, not asserted; moving_bleb's VCML is not in the
      repository).
  - **Next:** part 2 (I8), VCell's side (I9).

- **2026-12-10** — **ADR 025 accepted: moving boundaries on image geometries (#182).**
  - **Decided** (Jim, 2026-12-10): 1 (a), 2 (a), 4 and 5 as recommended; **3 (b)**, not the recommendation: a 3D
    image runs on the single-domain path (species inside the front), measured against a sphere twin, with decision
    2's check in its 3D form; a 3D image on the moving partition stays refused.
  - **Second review** of the amendments (2026-12-10, 8 findings, addressed): the 3D remesh is serial, so MPI is
    open (**decision 3.1, proposed**); libsupermesh already transfers tetrahedra, so a locally conservative 3D
    transfer is wiring plus a boundary-layer sliver correction (**decision 3.2, proposed**); the sphere twin
    replaced by the remeshing 3D furrow front; thin features refused at `t = 0`.
  - **Decided** (Jim, 2026-12-10): **3.1 (b)**, not the recommendation: under MPI the 3D single-domain remesh gathers
    to rank 0, remeshes and transfers there, and distributes (analytic geometries too); **3.2 (a)**: libsupermesh
    wired into the 3D remesh, the slivers corrected on the boundary layer, lumped by default.
  - **Proposed** (2026-11-29; decision 3 since changed): in 2D an image geometry runs wherever an analytic geometry of the same shape runs; the moving
    membrane must be one closed curve, checked on the realized mesh in the runner for every loader (holes, pieces
    and an open curve refused by name, under MPI too); 3D images stay refused, in the runner; diffusing membrane
    species with `Dilution` in scope; a rasterized twin, conservation, a nested static compartment, the refusals
    and moving_bleb (measured) as tests. Reviewed independently (11 findings, addressed).
  - **Found:** `load_pair` never applied the moving-boundary refusals (closed by decision 2).
  - **Next:** the implementation.

- **2026-12-09** — **Stage 5b: species on a moving cell (ADR 024).**
  - **Built:** one stride loop for a moving cell with or without species (`moving_cell.stride_moving_cell`, driven
    by `integrate_multi_compartment`; `integrate_moving_cell` a thin wrapper). The explicit midpoint rule with a
    predicted midpoint for the species; their mesh velocity the stride's own displacement, `(D₁ + D₂)/Δt`, with
    `MovingPartition.advance` split into `prepare` and `apply`; `sim.t` read at each half-move's start. A remesh
    before the second half-move leaves it pending, made on the new mesh by forward Euler. Scope: 2D, one process,
    one member, diffusing `bulk_radv_diff` species on it; medium species, membrane species, region variables and
    non-diffusing species refused by name, and a species condition at the moving membrane (ADR 021 decision 3's
    rule at a stationary front, kept). The summary records the scheme, the solves and the remeshes; its `run` keys
    changed for a moving cell (`motion` became `scheme`; `steps` only with species), which nothing reads: VCell
    reads the bundle's manifest (`FenicsBundle`), whose segment `motion` is unchanged.
  - **Measured** (`tests/test_moving_cell_species.py`): the species' total kept to 4e-15 over moves and 1e-14
    across a forced remesh; a uniform `m` on a uniformly expanding cell stays uniform to 4e-11, against 3e-3 with
    the first half-move's velocity (decision 3's negative control); E4-ZV's transient (h = 0.15, to t = 0.5,
    Δt = 0.05 … 0.00625): area orders 3.15, 2.19, centroid 1.66, 1.72, `max m` 0.51, 1.52. **E4-ZS0 meets
    vcell-core's criteria** to t = 30 (h = 0.1, Δt = 0.05, 600 strides, 1201 solves, 4291 steps): myosin kept to
    8.4e-13, peak 0.1375, `min m / mean` 0.81, the centroid travels 0.021 in all (< 0.05), roundness 0.19% (≤ 5%).
  - **Found:**
    - a moving partition stopped in its last stride with the second half-move pending could not restart (no
      stride ends left); the runner now passes `t_final`. The prescribed-front route had the same gap.
    - a stride's first integrator step could land a few ulps short of the stride's end: the step carried over is
      the previous stride's clipped last step, and stride ends `T·k/n` are not equally spaced in floating point
      (162 of E4's 600 are a few ulps longer than the stride before), so `min(dt, interval)` took a carried step
      just short of the interval. The integrator then took a ~1e-15 step whose BDF history gave NaN, and E4-ZS0
      stopped at t ≈ 8, at steady state. The first step is now the interval itself when the carried step is
      within 1e-9 of it (`_first_step`), on the fixed-skeleton strides too.
  - **Next:** the rear-edge instability of E4-ZV and E4-ZS (deferred to its own note), and reporting to vcell-core
    on Jim's word.

- **2026-11-28** — **A `.vcml` moving boundary no longer runs on its initial shape.**
  - **Found** (the #182 spike, on moving_bleb's `.vcml`): pyvcell's VCML reader drops a membrane's front
    `<Velocity>` (`app.front_velocity` stays `None`), and `cli.load_vcml` never read it, so a moving-boundary
    `.vcml` ran on a fixed mesh with no warning. The SimulationTask path, which VCell uses, was unaffected.
  - **Fixed:** `load_vcml` reads the front and `Dilution` from the application's `<MathDescription>`, as
    `read_simtask` does, and applies the same moving-boundary refusals (`simtask.check_moving_boundary`, shared);
    the provenance records the front. moving_bleb's `.vcml` is now refused for its image geometry (#182).
  - **Verified** (`tests/test_cli.py`): a translated disk's centroid moves by `0.2·t`; membrane species without
    `Dilution` are refused.

- **2026-11-28** — **ADR 024 accepted: stage 5b, species on a moving cell.**
  - **Decided** (Jim, 2026-11-29, all as recommended): one stride loop for a moving cell with or without species (`integrate_moving_cell` kept as a
    wrapper); the explicit midpoint rule for the motion and the species together, with a predicted midpoint;
    the species' mesh velocity is the stride's own displacement; scope as 4a's plus `bulk_radv_diff` species
    on the member; E4-ZS0 against vcell-core's criteria. Reviewed independently (17 findings, addressed).
  - **Found (spike, not for merge):** myosin conserved to 1e-14 – 5e-13; the predictor's area order 2.3–3.4
    against 0.8–1.3 lagged, at the same wall time; E4-ZS0 stays round. E4-ZS tangles at its rear edge even at
    the paper's `Δt = 0.025 h`; E4-ZV does not reach contact by `t = 3` there, where larger steps did. Deferred
    to its own note (Jim: no grid-scale smoothing). ZV's early speed is ≈ 0.94, a transient, not compared with
    vcell-core's steady 0.18.
  - **Next:** the implementation.

- **2026-11-19** — **Stage 4a: one cell moving in 2D (ADR 023).**
  - **What:** a T9 model whose one membrane moves (material, with a tension or a traction, or a growing front)
    runs on the moving partition with no species: `backend/moving_cell.py`, the explicit midpoint rule with `v`
    solved at each stride's start and midpoint; `trace(v)` drives the front; the tension's `Δt` is each
    half-move's length; `region_size` re-measured for the front and the force balance; the runner routes it and
    writes `v` by component, the coordinates and the centroid. Refused by name: species (5b), 3D, MPI, several
    members or membranes, a cell touching the box.
  - **Verified:** vcell-core's E3 second order in `Δt` over its transient (ZS 2.28, ZV 2.27); its areas at `t = 1`
    (ZV exact to 4e-13, ZS within 1.2e-4); a material disk with a tension on its exact area ODE, first order in
    `Δt`; a solve after moves equal to a fresh assembly; an ellipse under ZS rounds off and under ZV keeps its
    shape, to `t = 2`, with no remesh.
  - **Next:** stage 5b (species on the moving cell: E4's `e4_zv`, `e4_zs`, `e4_zs0`).

- **2026-11-19** — **ADR 023 accepted: stage 4a, one cell moving in 2D.**
  - **Decided** (Jim, all as recommended): the multi-compartment stride loop with no species; the front reads the solved `v` through
    `trace(v)` (a material membrane moves with it); the motion is the explicit midpoint rule, `v` solved at the
    stride's start and midpoint (second order, two solves per stride); the semi-implicit tension's `Δt` is each
    half-move's length; the force balance's `region_size` re-measured; reassembly only on a remesh; routing, MPI
    refusal and outputs for a species-free cell; E3 `zs`/`zv` (the transient for the time rate, the equilibrium at
    `t = 1` for the space rate) and a material disk with an area-dependent pressure.
  - **Found:** E3's ZV uses the ZS protrusion law, not UC-A's ZV law (to report to vcell-core); E3's areas settle
    by `t ≈ 0.2`, so `t = 1` measures the equilibrium only.
  - **Next:** the implementation.

- **2026-11-19** — **E4a meets vcell-core's criteria (ADR 021 decision 7; stage 5a, part 6). Stage 5a is done.**
  - **E4a** (`tests/test_e4a.py`): vcell-core's own document, through the CLI, h = 0.1, Δt = 0.05 to t = 10: the
    left-edge band holds 6.07 times its initial share of myosin (≥ 3), the peak is 13.3 (≤ 125), `min m / mean`
    0.048, `∫m` kept to 7e-15, at every output. The transient is first order in Δt (band share at t = 2: 2.72 →
    4.47 for Δt 0.1 → 0.0125); the state at t = 10 is not (6.070 at every Δt). Two MPI ranks match one to six
    digits with the same steps.
  - **The cut-off's kink**, driven by a converging `v`: the peak settles at `m_max,u` (1.500 at h = 0.05).
  - **Manufactured solutions** with a diffusion and a drift that read the species: order 1.75 on the member, 1.7
    on the fixed single mesh, 1.51 on a translating one; a frozen slot does not converge.
  - **Decision 4's check in a real failed solve** names the diffusion on both routes.
  - **Next:** stage 4a (the cell moves), then 5b; vcell-core's E4a result is ready to report on #255 when Jim says.

- **2026-11-19** — **The bundle carries a moving volume's centroid (ADR 021 decision 6; stage 5a, part 5).**
  - **What:** every moving volume domain records `∫x dx / |Ω|` at each row in `<prefix>centroid/<domain>`
    `(T_seg, gdim)`, named in its manifest entry (`centroid`); `Bundle.centroid(domain)` reads it across segments.
    Additive: still schema 1 (ADR 010 §3). `docs/results-bundle.schema.json` regenerated.
  - **Verified:** under an affine motion the centroid maps exactly, across a remesh too; a fixed domain records
    none; the prescribed translating cell's centroid moves by the front's displacement to 1e-12.

- **2026-11-19** — **A diffusion that loses its sign stops the run (ADR 021 decision 4; stage 5a, part 4).**
  - **What:** `backend/diffusion_check.py`. Every species' diffusion that reads a species is checked at the
    vertices after each accepted step, on the single mesh (fixed, moving, ALE strides) and in the
    multi-compartment solver (members, strides, the persistent integrator); a tensor by its least eigenvalue. A
    negative one stops the run with `DiffusionSignError`, naming the species, the time and the least value; a
    failed solve whose last iterate is negative is reported the same way.
  - **Verified** (`tests/test_diffusion_sign.py`, `tests/test_member_species.py`): `c = 1 + t` with `D = 1 − c/2`
    stops just past t = 1 on the single mesh and in a cell beside a medium; on a member just past t = 0.5;
    through a region variable and a parameter; a diffusion that stays positive, or reads no species, runs.
    Cost 3–8 % on the member with E4's cut-offs.

- **2026-11-18** — **The T9 driver's own species problem retires (ADR 021 decision 8; stage 5a, part 3).**
  - **What:** `backend/cell_force_balance_run.py` and `tests/test_backend_cell_force_balance_run.py` are deleted,
    with the agreement test that compared the two paths (ratios 0.58, 0.54, 0.52, recorded in decision 7). A cell's
    species run only through the multi-compartment solver. `assemble_cell_force_balance` and its checks stay in
    `cell_force_balance.py`.
  - **Next in 5a:** decision 4 (the diffusion check), decision 6 (the centroid), decision 7 (E4a against
    vcell-core's criteria, the kink, the measurements).

- **2026-11-18** — **ADR 022 implemented: per-species error tolerances on every method-of-lines path.**
  - **What:** `backend/tolerances.py`; every method-of-lines integrator (single mesh, multi-compartment,
    two-compartment, ALE with remeshing) takes `tolerance_scaling` and `tolerance_scales`; one `SpeciesScales`
    per run in the runner; the summary records each species' scale and `atol`. CLI: `--tolerance-scaling
    species|scalar` (default `species`) and `--tolerance-floor` (default machine epsilon).
  - **Cost, on the 193 runnable survey BioModels:** median step ratio 1.19, median wall-time ratio 1.00, total
    wall time +49 %, largest step ratio 9.5; BioModel 109232682 now exceeds 900 s (about 200 s under `scalar`).
    The worst cases are either simulations whose small species `scalar` under-resolved (`atol` 400 times looser
    than `rtol` on 100786955) or a trace species setting the step (165250864: 1,660 steps, 450 with
    `--tolerance-floor 1e-6`, 177 under `scalar`). ADR 022, "Implementation and measurement".
  - **Decided** (Jim): `species` stays the default; the floor is a solver option.

- **2026-11-18** — **ADR 022 accepted: error tolerances that mean the same thing for every species.**
  - **Decided** (Jim, all as recommended): each species' absolute tolerance from its own running maximum, capped
    by the user's `atol` with a round-off floor; balanced vector tolerances `√(n_s/n)` so the 2-norm weighs every
    species equally, mesh-independently; on every method-of-lines path (multi-compartment, single mesh,
    two-compartment); `--tolerance-scaling species|scalar`, `species` by default unless the implementation's cost
    measurement says otherwise.
  - **Next:** the implementation PR, with the cost measurement across the MMS suite, cross-validation, the
    integration tests and the runnable BioModels.

- **2026-11-18** — **The method of lines had its tolerances swapped (fixed).**
  - **What:** since the first method-of-lines integrator (2026-06-16, `1c75601`), all four `TS.setTolerances` calls
    passed `(atol, rtol)` positionally; petsc4py's order is `(rtol, atol)`. Every run used the absolute tolerance
    as the relative one and vice versa. Now passed by keyword (`multi_compartment.py`, `reaction_diffusion.py`,
    `interface_coupled.py` ×2).
  - **Effect:** small for O(1) species, where the two weights nearly coincide, which is why the MMS suite and
    cross-validation did not see it. For a species of size 1e-3 at `rtol = 1e-6`, `atol = 1e-12`: 2.2e-2 relative
    error swapped, 1.4e-4 fixed (`tests/test_ts_tolerances.py`, single mesh and multi-compartment). One test had
    asked for `atol = 1e-11` but always ran at 1e-8; with species starting at 0 against Dirichlet values the true
    1e-11 rejected every step, so it now asks for the 1e-8 it ran with.
  - **Next:** ADR 022, per-species tolerances for every method-of-lines path.

- **2026-11-18** — **One integrator across a force balance's strides, as a solver option (ADR 021 decision 1's notes).**
  - **What:** `--persistent-integrator` (`RunOptions.persistent_integrator`, `integrate_multi_compartment(...,
    persistent_integrator=True)`) keeps one PETSc TS across the strides, its BDF history carried over each new `v`.
    Off by default; refused with a moving membrane. The summary records `integrator`.
  - **Finding:** it saves no steps (except at rtol 1e-3) and up to 30 % of wall time, and its integration error is
    4–17× larger. The steps per stride come from the dynamics inside a stride, not from BDF restarting at order 1.
    On this O(1) model the stagger's error dominates, so a looser rtol saved more (2.9× less wall time at t = 4 for
    a 10 % larger total error). It is not a safe default: one scalar `atol` across badly scaled species (Jim,
    2026-11-18). Per-species tolerances, or an indicator of the stagger's error, go to decision 7.

- **2026-11-17** — **A cell's species run in the multi-compartment solver (ADR 021 decision 8; stage 5a, part 2).**
  - **What:** a T9 model with species goes to `integrate_multi_compartment`, which assembles the force balance on
    the member compartment's own mesh and strides on the fixed partition: `v` solved from the species before each
    stride, held over it, the species integrated by the method of lines (decision 1). The member's species ride `v`
    in `−∫ u (v + w)·∇q`, and their slots may read `v` and the species (E4's cut-offs). Species in the other
    compartments run beside them, coupled across a held membrane (decision 3). The runner routes T9 there; the
    summary gives `strides`, `rtol` and `atol`, and the bundle the membrane as a domain without species.
  - **Verified** (`tests/test_member_species.py`, `tests/test_runner_cell_force_balance.py`): step 3b's tests on
    the new path (conservation, the uniform state, the onset, the known steady state at second order, the
    stationary front); each output's `v` equal to a fresh solve from that output's species; a species in the
    medium exchanging with the cell's across the held membrane, the total kept to 1e-10; the cut-offs running
    with `∫m` kept; the refusals. The two paths agree to backward Euler's error, which halves with `Δt` (ratios
    0.58, 0.54, 0.52). `member_transport_carried` runs on the new path: order 1.83 (L∞).
  - **Next:** the T9 driver's own species problem retires; decisions 4 (the diffusion check), 6 (the centroid)
    and 7 (E4a against vcell-core's criteria).

- **2026-11-17** — **The marching path's membrane lies on the analytic shape (#249).**
  - **What:** after Netgen meshes a 2D or 3D analytic geometry strictly inside the box, every membrane vertex is
    moved onto its shape's exact `φ = 0` by Newton steps along `∇φ` (`realize._project_interfaces`). Left where Netgen
    put it: a vertex where the shape's radius of curvature is below `h` (detail finer than the mesh, which the marching
    already rounds off, ADR 016 decision 7), one more than `h/4` away, and one whose move would invert or crush a cell
    beside it, and one where Newton does not converge (a box's edges and corners); `GeometryProjectionWarning` is raised
    when that is most of a shape's membrane. Time zero only: a remesh of
    a moving front meshes the moved boundary and is not projected. Curvature-adaptive refinement, at time zero and in
    remeshes, is a separate issue.
  - **Measured** (unit disk in a 4×4 box; unit sphere in a 3×3×3 box): the membrane's max `|r − 1|` falls from
    4.4e-3 / 1.5e-3 / 7.9e-4 / 3.1e-4 (h = 0.2 … 0.025) to 1e-16. The disk's area error at h = 0.2 / 0.1 / 0.05 /
    0.025 goes from −9.4e-3 / −7.1e-3 / −2.8e-3 / −8.6e-4 to −4.3e-3 / −2.6e-3 / −1.3e-3 / −3.3e-4; in 3D the vertices
    sat 3.3e-3 off at every h (the grid's floor of 33 points per axis), and the volume error at h = 0.4 / 0.2 / 0.1
    goes from −0.318 / −0.102 / −0.046 (ratios 3.1, 2.2) to −0.291 / −0.075 / −0.019 (ratios 3.9, 4.0). vcell-core's
    E1 (#249's thread), spatial error by Richardson in `dt`: rates 1.50 / 1.92 / 1.96 for h = 0.1 … 0.0125, the same as
    with the boundary snapped by hand (1.66 / 1.75 / 1.35 before).
  - **The 3D remesh refuses a folded surface.** With the projected start, the 3D furrow's first remesh (h = 1) built
    a snapped surface with two triangles folded back on each other, and Netgen segfaulted on it. Netgen already met
    such folds on main (cos −0.995 at t = 2.9) and refused them or filled part of them, by luck. Now snapping is undone
    at the vertices of a fold, and a surface still folded is refused before Netgen sees it. The furrow's waist at h = 1
    then ends 0.52 off at t = 3 (0.27 unprojected): an under-resolved groove, sensitive to when the remeshes fall. At
    the model's h = 0.645 the two agree (0.25 / 0.17 at t = 3); that run is now an integration test.
  - **Tolerances re-pinned:** the slide on/off comparison on a moving partition (`test_moving_partition.py`) differs
    by 0.038 from the projected start, 0.029 from the marched one; its bound goes from 0.03 to 0.05.
  - **Verified:** `tests/test_realize_projection.py`; the T9 disk tests now run on the realizer's own geometry, without
    the snapping they used to work around this; the fold test in `tests/test_backend_ale_3d.py`.
- **2026-11-15** — **A cell force balance with species runs through the runner (ADR 020 decision 5).**
  - **What:** a T9 model in ADR 020 decision 4's scope (a fixed skeleton, one member, species on it, linear
    transport) goes to `cell_force_balance_run` by the staggered step, `dt` snapped per output interval. Each row
    holds the species and the velocity solved from them, the velocity as `v_x`, `v_y` tagged
    `vector{name, component}` (ADR 010 §3, "Vector fields"; additive, schema 1). Any other T9 model is refused by
    name before a bundle starts.
  - **Verified** (`tests/test_runner_cell_force_balance.py`): the bundle's variables and tags; `∫m` kept row after
    row; row 0's velocity equal to an independent solve; the refusals; the CLI; vcell-core's E2 through the CLI
    (from the sibling checkout). The transport's order: `mms/cases/member_transport_carried.yaml`, order 1.8 (L∞)
    for h 0.1 → 0.025; with the carrier's sign flipped the error stays at 2.0.
  - **VCell side, not done:** the Java reader shows `v_x` and `v_y` as two scalar fields today; drawing them as one
    vector (glyphs) needs the tag read there.

- **2026-11-11** — **The lumped fallback is for positivity only (ADR 016 decision 3, amended by Jim).**
  - **What:** a compartment species takes the lumped transfer at a remesh only if it had no negative values and
    the projection would make it negative (below `-1e-12` of its maximum); otherwise the projection, second order,
    is kept. Before, any new minimum more than `1e-8` of the maximum below the old one fell back, which the
    projection's ordinary interpolation error tripped for most smooth fields.
  - **Verified** (`tests/test_partition_remesh.py`): a smooth positive field that undershoots its old minimum
    keeps the projection; a step that the projection would make negative takes the lumped transfer and stays
    non-negative; a field already negative somewhere keeps the projection.

- **2026-11-11** — **A moving partition runs through remeshes (ADR 016 decisions 2, 4, 6).**
  - **What:** a move that would tangle the partition is undone bitwise and raises `MeshTangled`; a cell shrunk
    below a quarter of its as-built area triggers a remesh before the next half-move; the solver then returns with
    its fields, time, step size and any pending half-move, and the runner remeshes (`partition_remesh`), transfers
    every species, starts a bundle segment and continues. A fresh mesh that tangles on its first move stops the
    run (`FrontCannotAdvance`). 2D, one process; in 3D or under MPI a tangle stops the run, now reported as a
    run failure with the time instead of a crash.
  - **Verified** (`tests/test_moving_partition_remesh.py`): the undo restores every mesh bitwise; the trigger;
    the solver stops on an untangled mesh; a fresh mesh tangling at once raises `FrontCannotAdvance`; a disk
    rotating at 5 rad/s through the CLI remeshes twice by t = 0.75 (once between a stride's halves) in four bundle
    segments, with every total (two compartments, the membrane) kept to 1e-12 (2e-14 measured over three
    remeshes to t = 1).
  - **Open question (ADR 016 decision 3):** the lumped fallback's trigger, a new minimum more than `1e-8` of the
    maximum below the old one, catches smooth fields too: a projection's ordinary interpolation error undershoots
    by 1e-5–2e-3 of the maximum (measured), so most fields take the first-order lumped transfer at most remeshes.
    *Resolved 2026-11-11 (Jim):* positivity only, the entry above.

- **2026-11-11** — **Remeshing a moving partition: the remesh and the transfer (ADR 016 decisions 1, 3, 4).**
  - **What:** `backend/partition_remesh.py` meshes a (moved) partition afresh from its own skeleton (every
    region boundary and box facet, oriented geometrically) with the labelled-curve Netgen mesher, rebuilds its
    tags, submeshes and maps (`partition_geometry`, the realizer's tail), and transfers each compartment's
    species by libsupermesh's projection (lumped where it would undershoot) and each membrane's exactly; a
    total that changes stops the run. Not yet called by the solver: the undo, the trigger and the segments are
    next (decisions 2, 4, 6).
  - **Verified** (`tests/test_partition_remesh.py`): unmoved remeshes of nested loops, a membrane ending on the
    box and a three-region junction keep every area and length to 1e-12, reproduce linear fields (1e-10 in
    compartments, 1e-12 on membranes) and leave the new parent conforming; a partition stretched 2.5x, so Netgen
    adds points on its membrane, does the same; a step field takes the lumped transfer and stays non-negative.
  - **Found:** Netgen hangs, rather than failing, on a skeleton with its sides swapped; the remesh now checks each
    region's enclosed area against its cells first. Also: two tests used `np.cross` on 2D vectors, which NumPy 2.5
    (in the Linux lock) removed; replaced.

- **2026-11-11** — **libsupermesh and the conservative transfer kernel (ADR 016 decision 9).**
  - **What:** `libsupermesh` (LGPL-2.1, PyPI sdist only) is built into the environment with conda-forge's Fortran
    and C++ compilers; `core/supermesh.py` assembles the mixed mass matrix over the supermesh in 2D and 3D with a
    small C kernel, compiled with cffi at first use and cached like DOLFINx's forms, and projects (L2, or lumped
    and non-negative). Empty pairs store nothing. The image build compiles and checks it.
  - **Verified** (`tests/test_core_supermesh.py`): between unrelated Delaunay meshes of the unit square and cube the
    total is kept to 1e-12, a linear field reproduced to 1e-10, the pieces tile the region; it agrees with the
    pure-Python `bulk_remap` kernel in 2D to 1e-10; the lumped variant keeps the total and non-negativity.
  - **Toolchain:** adding the compilers moved osx-arm64's clang from 22 to 21 and linux-aarch64's gcc from 16.1
    to 15.3 (DOLFINx's JIT uses them too); the numerical stack is unchanged in the lock.
  - **Next (ADR 016 staging):** the skeleton remesh, the rebuilt geometry and the transfer in the solver
    (decisions 1, 3, 4).

- **2026-11-11** — **The contact stop on a moving partition (ADR 016 decision 5).**
  - **What:** after every move, the moving membrane's gap to itself (parts more than `h` apart along it), to the
    box and to every other membrane is measured exactly between the polylines; below `δ = min(h/4, g₀/2)`, with
    `g₀` the narrowest such gap as built, the run stops with `FrontContact` naming what it touched and when. 2D,
    one process. It is checked before the cells' orientation, so a front pressed into the box reports contact,
    not a tangle.
  - **Verified** (`tests/test_moving_partition.py`): a membrane swelling into the box stops at t ≈ 0.2 with the
    contact error; a fast rotation still stops on tangled cells; a slotted front closing to 0.02 at h = 0.1 is
    caught while its own corners are not; a membrane built 0.04 from another waits for half that gap. The
    moving-partition, exact-solution and CLI moving-boundary tests pass unchanged.
  - **Not verified here:** moving_bleb's image geometry, which ADR 016's spike saw reach contact at t ≈ 1.75; its
    simtask was lost with the spike's scratchpad.

- **2026-11-11** — **No traced membrane segment far below the mesh's resolution (ADR 016 decision 7).**
  - **What:** the analytic realizer (`realize._netgen_box_with_contours`) drops each traced contour vertex closer
    than `h/4` to the last one kept, after the Douglas–Peucker simplification. Shapes finer than the marching
    grid (a sharp tooth's crest or valley) had left segments of ~1e-3–1e-2 `h` and tiny cells beside them, which
    a moving membrane's first move inverts.
  - **Measured** on moving_bleb's 35-tooth analytic cell (realized directly, not from the simtask): at h = 0.04
    the shortest membrane segment 1.9e-3 → 8.5e-3 and the smallest cell 2.0e-6 → 4.1e-5 (20×); the cell's area
    +8.8e-6 → +1.8e-5 relative to the analytic one. At h = 0.1: smallest cell 2.4e-5 → 3.2e-4. ADR 016 quotes
    9.1e-4 and 4.8e-7 for the "before" from the spike's simtask recast.
  - **Verified:** `tests/test_realize.py` (the helper, and the 35-tooth cell at h = 0.1, which fails without the
    fix); the realization suites pass unchanged.
  - **Next (ADR 016 staging):** the contact stop (decision 5), then libsupermesh in the environment (decision 9).

- **2026-11-10** — **`region_size` on a moving partition.**
  - **What:** the multi-compartment solver's moving partition no longer refuses `region_size(...)` (VCell's
    `vcRegionVolume` / `vcRegionArea`, e.g. `Size_pm`). Each size is a Constant per mesh, re-measured after every
    half-stride move, so a stride reads the measures of the midpoint mesh it integrates on and the front's
    velocity reads those of the mesh it moves from. `geometry.sizes` follows the moved mesh.
  - **Verified:** each species fed `1/region_size(own subdomain)` (cytosol, outside, and the membrane through a
    `Size_pm` parameter) gains exactly 1 per unit time to 1e-9 while the membrane swells from R = 0.5 to 0.7;
    with the sizes frozen at t = 0 the cytosol's gain is 1.45 (`tests/test_moving_partition.py`).
  - **Still refused:** region variables on a moving partition; `region_size` on ADR 013's single moving mesh.

- **2026-11-10** — **Exact conservation on a moving partition (ADR 015).**
  - **What:** every mesh move of the multi-compartment solver's moving partition now carries each species' nodal
    moments exactly (`M⁺u⁺ = M⁻u⁻`), and each stride moves half, integrates on the midpoint mesh, and moves the
    other half. The swept-rate dilution terms are gone.
  - **Why:** the swept rate kept totals only to first order in the stride (−7e-4 on the exchange across a moving
    membrane at 10 strides).
  - **Verified:**
    - every total to round-off (about 1e-15) at any stride;
    - against an exact solution (an expanding circle, a bulk species at rest coupled to a diluting membrane
      species), second order in space, and second order in time for the membrane species;
    - about 3× more accurate than the swept-rate scheme at h = 0.05
      (`tests/test_moving_partition_exact.py`).
  - **Cost:** two half-moves per stride, so the moves were moved to iterative solvers (the extension by CG
    with multigrid, the mass matrices by CG, one mass matrix per mesh). In 3D at 136k cells a move costs about
    0.6 s plus 0.02 s per species, against 46 s plus 5 s per species with the direct solves.
  - **To track down:** a reused CG solver once returned a doubled membrane total in the spike (ADR 015, "Not
    decided here"); the code creates a fresh solver per solve.
  - **Not adopted:** relaxing the mesh (a stiffened extension, frozen or not) did not keep moving_bleb's analytic
    recast untangled at h = 0.04. Notches of the outside compartment close there, so cells must be removed: a
    local remesh, still open (ADR 014 decision 6).

- **2026-11-09** — **ADR 014 decision 7: the membrane-coupled solver refuses a prescribed moving membrane.** It
  read its `motion: none` bulks as co-moving with the mesh; the multi-compartment solver moves a membrane with its
  bulks at rest, so `assemble_membrane_coupled` / `integrate_membrane_coupled` now refuse a `velocity` (or a
  `MembraneCoupledMeshMotion`) and name `integrate_multi_compartment(..., motion_membrane=...)`. Their force-balance
  motion is unchanged. Eight prescribed-motion tests moved: five rederived on the multi-compartment solver with
  the bulk at rest (`tests/test_moving_partition.py`: total ligand under expansion and shrinkage, each field
  without binding, the first-order stride error (exact since ADR 015), stiff binding, a nonlinear bulk reaction's pool); the two
  backward-Euler ones and the one asserting the co-moving bulk dilution were dropped (the at-rest checks replace
  it). `MembraneCoupledMeshMotion` itself stays, as the force-balance tests' pre-deformation.

- **2026-11-09** — **Species on a moving membrane, and on both sides of it (ADR 014).**
  - **What:** a moving model with equations on more than one subdomain runs on the multi-compartment solver,
    which moves its partition stride by stride (`backend/moving_partition.py`); the SimulationTask import accepts
    diffusing species on the moving membrane when VCell's math states `Dilution` (virtualcell/vcell#2211;
    refused as math that predates it otherwise) and species outside the front; non-diffusing species where a
    front moves stay refused. That refusal had been lost on the single-mesh path with ADR 013 (a non-diffusing
    species in a membrane-driven volume assembled as pure advection); restored.
  - **Verified:** the exact and discriminating checks of `tests/test_moving_partition.py` (formalism
    implementation notes), the CLI runs of a binding membrane species (`tests/test_moving_boundary_run.py`), and
    the corpus: both applications of 294599465 / 294718710 named `moving_bleb` (species on the moving membrane
    and in the outside compartment) run; 294718710's "Copy of moving_bleb" stops in geometry realization
    (`atan2` in an analytic subvolume, not supported by the realizer).

- **2026-11-09** — **Tangential node motion on a membrane-driven volume; the method of lines on moving meshes.**
  - **Why:** ADR 013's RacRho front moves only normally, so the nodes of its retracting side gathered until a
    remesh stalled (Netgen) or a step tangled; and the moving runner was backward Euler only, so RacRho's own
    nonlinear kinetics could not run.
  - **What:** each step (2D) a driven volume's boundary nodes slide along the periodic spline through them back
    to their fractions of the boundary's length; rigid motions and uniform dilations slide nothing. This
    replaces ADR 013's merge of crowded vertices before a 2D remesh, so a remesh triangulates exactly the old
    polygon again. The moving runner honours `--time-integration method_of_lines` (strides ending on the output
    times) and names that flag when backward Euler meets nonlinear kinetics.
  - **Verified:** the swept cases match ADR 013's (translate identical; deform 2.68 % and remesh 7.36 % against
    2.70 % and 7.41 %). The RacRho linear variant runs to t = 5 at dt = 0.01 with no remesh (43 before, at dt = 0.005,
    and a tangle at dt = 0.01) and is converged in h to 0.2 % (h = 0.08 vs 0.04: leading edge 4.235 / 4.240,
    area 2.276 / 2.281, centroid 2.855 / 2.856 at t = 5), against mbsolver's extrapolated ≈ 4.25–4.26 /
    ≈ 2.27 / ≈ 2.89–2.91. RacRho's own nonlinear kinetics run under the method of lines to t = 5 (area within 0.1 % of
    mbsolver's on the document grid, centroid 2.8 % ahead, the way mbsolver's grid lags).
  - **Found:** sliding along the polygon's straight edges (the first version) cut corners every step and shrank
    the domain by 1.7 % by t = 2.5; it also made the swept errors look smaller (1.6 %, 5.8 %) by moving the area
    toward mbsolver's under-resolved one. The spline removed both.

- **2026-11-09** — **A moving front is the membrane's motion; the enclosed volume's material stays at rest
  (ADR 013).**
  - **Why:** the import put VCell's front on the enclosed volume as its `motion`, so a front that reads the
    surface normal (20 of the corpus' 43 front velocities) could not be stated: `normalX()` had no
    translation and `geom.normal` was bound only in a mechanics solve. The coupled backend also read a
    `none` bulk beside a moving membrane as co-moving, and dropped a bulk `source` silently.
  - **What:**
    - The import states the front on the membrane (`normalX()` → `geom.normal[0]`, bulk species traced);
      every volume keeps `motion: none`, and species velocities go in `relative_advection`.
    - The single-mesh path drives an enclosed volume's mesh from its membrane (`driving_surface`, kept
      across a remesh), binds `geom.normal` to the area-weighted outward facet normal
      (`backend/boundary_normal.py`), and assembles every T1 equation there in the lab frame relative to the
      mesh. `cross_validate` refuses a driven volume bounded by anything but its membrane (a box wall, a
      nucleus) and a volume with its own motion beside a moving membrane.
    - The coupled backend takes a `none` bulk at rest (conservative time term, transport relative to the
      mesh, the binding flux a total flux relative to the membrane), binds `geom.normal` (oriented by the
      sign of `∫ x·n`), and refuses a bulk `source` / `relative_advection` and a bulk with its own motion.
    - A 2D remesh merges boundary vertices closer than h/10: a normal-only front gathers a retracting
      stretch's nodes down to ~1e-4·h, and Netgen stalled grading the mesh down to them.
  - **Verified:**
    - mbsolver's normal points out of the inside compartment (`cross_validation/mb_normal_sign_fv.py`: a
      disk with `V_n = 0.5` grows as `R0 + 0.5 t`), so the translation needs no sign change.
    - `mb_swept.py` (translate, deform, remesh) reproduces the previous assembly's printed errors to every
      digit, swept and carried control alike; `test_moving_boundary_run.py` (2D and the 3D furrow) passes.
    - An expanding circle and sphere with `V_n = c` grow at `c` with exact species mass; a linear profile at
      rest stays put while a translating membrane moves the interior mesh; the refusals
      (`tests/test_backend_front_on_membrane.py`).
    - Coupled: receptor and total ligand conserved under expansion; with no binding the bulk keeps its
      ligand to 1e-10 and piles it up at the membrane; a ligand profile stays in place.
    - A RacRho front (`v = (a − 1)|a − 1| n`, linear-kinetics variant) against mbsolver
      (`cross_validation/racrho_front.py`, h = 0.08, dt = 0.005): the cell migrates up the gradient as
      mbsolver's does; area within 3.0 %, mean `a` within 3.8 %, trailing edge within 0.03, `∫(a + b)`
      constant to 6 digits across 43 remeshes. Our leading edge runs ahead, by 7 % at t = 5. A refinement
      study of both solvers (in that script) explains it as both solvers' discretization error, from opposite
      sides: under refinement the area converges to the same value (≈ 2.51 at t = 2.5) and the centroid to
      within 1.5 %, and the leading edge brackets, the gap shrinking from 0.37 through 0.18 to 0.11;
      mbsolver at the document's grid is the coarser of the two.
  - **Found:** a normal-only front without tangential redistribution remeshes ever more often where it
    retracts (43 remeshes to t = 5 on RacRho), and at dt = 0.01 a step tangles near t = 4.4. RacRho's own
    nonlinear kinetics fail at the first step on this backward-Euler path (`NonlinearTermError`).

- **2026-10-07** — **Membrane-to-volume point maps in the bundle (ADR 010 §3, "Membrane adjacency").**
  - **Why:** VCell's field viewer refused membrane functions of the adjacent volume values, such as a flux
    `P*(c_cyt - c_ec)` or `c_INSIDE`. The bundle had no way to find, at a membrane vertex, each side's value.
  - **What:**
    - Each membrane domain records, per segment, an int32 map from its points to each adjacent compartment's
      points.
    - The maps are an exact key join on the parent mesh's `input_global_indices`, which the canonical point
      order already uses. They are rank-count independent and pair bit-identical coordinates: checked in 2D,
      in 3D, and at n = 3.
    - Multi-compartment runs now also write membranes that have no species, as mesh-and-maps domains (a
      nuclear envelope carrying only a flux).
    - Domains are written compartments-first; the manifest is no longer key-sorted.
  - **Additive:** still schema 1, so older readers ignore the new key and arrays.
  - **VCell side:** virtualcell/vcell `fieldviewer/fenics-membrane-adjacent`. It reads the maps and evaluates
    those functions, and asks for a re-run on older bundles.

- **2026-10-01** — **Run phases in the status (ADR 011 §4).** A run sat at "0%" for a minute or two
  while it meshed and JIT-compiled. The solver now reports its phase — `loading model`, `meshing`,
  `compiling`, `solving`, `writing results` — as `[[[progress:<phase>:NN.N%]]]` locally and as
  `WorkerEvent_StatusMsg=WORKEREVENT_PROGRESS|<phase>` on PROGRESS events on the cluster. Both are
  read harmlessly by an older VCell (plain progress; the broker already deserializes that status
  message). The VCell side that shows "meshing" / "solving 37%" is virtualcell/vcell
  `fenics/phase-status`.
- **2026-09-28** — **The multi-compartment solver: any number of compartments and membranes.**
  - **Why:** about a fifth of the saved spatial BioModels have three or more subvolumes (nucleus, ER, two
    cells). The two-compartment paths refused them, or dropped a background subvolume to fit.
  - **What:** `backend/multi_compartment.py`.
    - **Geometry:** one parent partition with a submesh per compartment and membrane (`realize_multi_compartment`),
      and each box face split by compartment.
    - **Unknowns:** one scalar P1 block per species and a Real per region variable.
    - **Coupling:** each membrane couples only its own two sides, through side-masked traces.
    - **Newton:** matrix-free with membrane species, with the assembled Jacobian as preconditioner.
  - **Routing:** the runner sends every fixed-geometry model whose equations span two or more subdomains to it,
    replacing the two-compartment routing.
  - **Where it differs from VCell's semantics, the new path follows VCell.** A box-face value acts only on the
    compartment that touches that face. The old path applied an outer species' box values on its edge to a
    dropped background.
  - **Junctions:** an analytic geometry where three subvolumes meet (touching cells) is realized through its
    label field.
  - **Verified:**
    - conservation to round-off across two membranes;
    - the well-mixed three-pool limit;
    - parity with `integrate_membrane_coupled` on the receptor model (1e-6);
    - touching cells;
    - MPI (n = 1, 2);
    - **against fvsolver** on a nucleus | cytosol | outside cell with nuclear transport and a plasma-membrane
      receptor: L2 of 0.11 % (nucleus), 0.05 % (cytosol) and 0.001 % (outside) at N = 256, converging, with
      the substance total conserved to 1e-10 (`cross_validation/README.md`).
  - **Coverage survey** (the 600-application sample, fresh pass): **154 run (26 %)**, up from 101 before this
    solver and 51 in the first survey. No app that ran before fails now, except:
    - three the old solvers "ran" only because FastSystem and region equations were ignored at the time;
    - two 3D apps near the survey's 120 s limit (≈ 9 % slower, or faster, standalone).
  - **Performance:** with membrane species the matrix-free Newton assembles the residual once per Krylov
    iteration, so those species share one vector block per subdomain. Otherwise each species keeps its own
    scalar block, so the exact Jacobian stays sparse. The Jacobian matrices are preallocated once. On the apps
    the survey timed out on: 30 s vs 50 s against the old interface-coupled path, and 92 s vs 80 s against the
    old membrane-coupled path.

- **2026-09-27** — **Non-diffusing species (#186), and VCell's electrophysiology models run.**
  - **T4 `lumped_ode` on a spatial subdomain** is a field without transport: VCell's non-diffusing species
    (buffers, ER-bound states, channel gating variables). All three method-of-lines paths assemble it as a
    transport-free field block (`backend/equations.as_field_equation`).
  - **Latent bug fixed:** the membrane-coupled solver read only a membrane equation's `source`, so a
    membrane ODE's `rate` (a gating variable's kinetics) was silently ignored.
  - **`sim.t` is live** in both coupled solvers. It had crashed (`KeyError`), and parameters would have been
    frozen at t = 0.
  - **Reservoirs:** VCell's per-face Value BCs now work.
    - The same value on every box face is a reservoir on the outer wall.
    - An interior compartment's per-face BCs, which are boilerplate, are dropped.
  - **Validated against fvsolver:**
    - a Hodgkin–Huxley model (`120428417 / combined_spatial`) reproduces its repetitive firing: the same four
      action potentials, V to 0.1 mV between spikes, Na⁺ per spike to 1%;
    - a volt & calcium model's membrane potential matches to 0.002 mV over 10 s.
  - **FastSystem found, and now refused:** the same volt & calcium model's *calcium* was wrong, because its
    math has a `FastSystem` (rapid buffering) that pyvcell's reader drops. Both loaders now read it from the
    XML and refuse it. That covers 20 of the 22 region-variable models that otherwise run, 116 of 600
    sampled applications (19%), and 2 earlier survey "ran" results that were silently wrong.

- **2026-09-27** — **Region sizes (#199) and cross-membrane scoping (#189).**
  - **`region_size(<subdomain>)` (§1.8.4)** is a subdomain's realized measure. The bridge translates VCell's
    `vcRegionVolume('X')` / `vcRegionArea('X')` to it. Both coupled solvers and the single-mesh path bind it
    from their meshes; a moving mesh refuses it, because its sizes change in time (a follow-up).
  - **Scoping (#189):** a compartment-scoped parameter whose body uses only position, time, sizes and other
    parameters may be used on the adjacent membrane. Examples are VCell's clamped species and unit factors,
    which a membrane potential's current uses. Subdomain-relative geometry (curvature, normals) stays
    confined.
  - **Bridge fix:** parameters are now emitted in dependency order; VCell's function order is not.
  - **The 29 survey applications with region variables:**
    - 20 now validate and integrate, then stop at #186 (non-diffusing species);
    - 3 at per-face Dirichlet BCs in the membrane-coupled solver (#193);
    - 5 are refused for region variables on 3+ compartments;
    - 1 has one-sided membrane species (#185).

- **2026-09-27** — **Region variables on the membrane-coupled solver too (#196, part 2).**
  - **What runs:** a membrane potential (or a well-mixed species beside another species) now runs next to
    membrane species. That is the shape of 23 of the survey's 29 region-variable applications.
  - **Verified:**
    - V matches its exact relaxation;
    - V-gated receptor binding conserves total ligand to 1e-7;
    - a receptor-model CLI run writes V on the membrane domain.
  - **Guard:** the solvers count each subdomain's connected regions (MPI-safe vertex label propagation) and
    refuse a region variable on several disconnected regions until per-region instancing exists.
  - **Bridge fix:** functions used only by region equations were dropped as dead (e.g. `Size_membr` in a
    membrane potential's current); region equations are now roots of the live-function scan.
  - **What still blocks those 23 real models:**
    - #189: clamped volume species in the membrane potential's rate;
    - VCell's region-size built-ins, `vcRegionArea('…')` / `vcRegionVolume('…')`, which the formalism doesn't
      model yet.

- **2026-09-27** — **Region variables run on the two-compartment solver (#196, part 1).**
  - **What runs:** a well-mixed species (VolumeRegionVariable) on either compartment, and a membrane
    potential (MembraneRegionVariable) on the membrane between them. Each is a scifem Real block in
    `integrate_interface_coupled`'s method-of-lines system and is written to the bundle as a constant field;
    a potential gets a membrane domain.
  - **Verified:**
    - a well-mixed species matches its fast-diffusion (D = 1000) PDE twin to 5e-5;
    - mass is conserved to 1e-14;
    - C dV/dt = −g (V − E) matches its exact exponential, with an error that shrinks with the tolerance;
    - serial and 2-rank runs agree.
  - **Found and fixed on the way:** the interface-flux Jacobian was over-counted, because `membrane_trace`
    aliases submesh arguments (the known DOLFINx 0.10 limitation). Side-masked traces (a 0/1 compartment
    indicator per `dS` side) make it exact: Newton converges quadratically, and mass conservation tightened for
    all two-compartment models (1e-12 → 3e-15).
  - **Still refused:** region variables on the single-mesh and membrane-coupled paths.

- **2026-09-22** — **The VCell Java side works.** V0–V5 are merged in vcell (#2084–#2091), and
  vcell-fluxcd #56 (dev) awaits a dev deploy.
  - **Image:** `ARM64_RUNNER=ubuntu-24.04-arm` makes the image multi-arch (native on Apple silicon).
    The GHCR image and SIF were made public.
  - **Verified:** the field viewer in headless Chrome (2D disk and 3D two-domain bundles), and a
    real Docker Quick Run from the desktop.
  - **Found:** an image-based BioModel was offered FEniCSx and failed inside the container. VCell now
    refuses non-analytic geometries as issues before the run (#2091).
  - **Next phase:** moving boundaries (M1–M5, above).
  - The integration suite passed on merged `main`: 72 passed, 3h32m. MPICH's `MPI_Finalize` failed
    *after* the run (`OFI poll failed … en0`, a network blip on the Mac) and set the exit code to
    143; it wasn't a test failure.

- **2026-09-22** — **Merged.** PRs #147–#156 are on `main` (merge commits, in order); the gate passes
  there (725) and the whole `test-integration` suite passed on the stack (71, 3h34m). The push to
  `main` published `ghcr.io/virtualcell/vcell-fenics:{sha-d7bacaf,latest}` and
  `oras://ghcr.io/virtualcell/vcell-fenics_singularity:{sha-d7bacaf,latest}` — the pair VCell's
  cluster consumes (image for desktop Docker runs, SIF pre-pulled for Slurm).
  - **Merge-order trap, for the next stack:** deleting a merged PR's branch *closes* any PR stacked
    on it (#148 and #150 closed that way, and #149 then merged into its own base instead of `main`).
    Retarget the next PR to `main` **before** deleting a base branch, or merge without
    `--delete-branch` and clean up at the end. Recovered by restoring the two base branches,
    reopening both PRs and retargeting; every commit landed and `main` matches the verified stack
    top exactly.
  - **Still open:** set the repository variable `ARM64_RUNNER` if the organization's plan provides
    hosted arm64 runners for this private repo, so Apple-silicon desktops get a native image.
- **2026-09-22** — CI on #156 is green. The image builds, and a real VCell SimulationTask solves in
  Docker with markers-only stdout. The MPI (n=2) bundle matches serial. The Apptainer SIF runs under
  `--containall`, and a P2 run compiles fresh kernels into the redirected writable cache.
  - Getting there found four latent bugs, none reachable before, since the image had never built
    and nothing had been *solved* under MPI:
    - **#147:** the entrypoint's `set -u` aborted conda's activation (`ZSH_VERSION: unbound
      variable`). Fixed in #147, the stack restacked.
    - **#149:** method of lines used ILU, which PETSc can't run in parallel; it's now block
      Jacobi/ILU(0) on more than one rank.
    - **#149:** the coupled solvers never finalised assembled vectors (no reverse ghost scatter).
    - **#149:** the coupled MOL integrators never refreshed the ghosts of ċ.
  - Together the last two leaked ~9% of mass at n=2. Now n=2 and n=3 match serial to 8 digits;
    `tests/test_mpi_solve.py` pins it.
- **2026-09-22** — Step 10: the container and its CI.
  - **Entry point:** when `$XDG_CACHE_HOME` is read-only (a SIF under Apptainer), it moves FFCx to a
    writable per-uid cache seeded from the pre-warmed one (`$VCELL_FENICS_CACHE` overrides).
    Tested locally without Docker via `VCELL_FENICS_ACTIVATE`.
  - **Dockerfile:** ships the SimulationTask fixtures and warms up on the VCell path, checking the
    markers and running the reader and export.
  - **`.github/workflows/container.yml`:**
    - amd64 always; arm64 opt-in via the repository variable `ARM64_RUNNER`, because the repo is
      private;
    - smoke tests: the VCell task with markers only on stdout, the bundle reader, and MPI n=2
      against serial;
    - an Apptainer SIF from the Docker image, smoke-tested under `--containall`, including a P2 run
      that compiles forms the image never pre-warmed;
    - publishing to `ghcr.io/virtualcell/vcell-fenics:<tag>` and
      `oras://ghcr.io/virtualcell/vcell-fenics_singularity:<tag>` on main/tags only.
  - **Findings:**
    - The entry-point test found a real bug in #154: argparse %-formats help strings, so
      `--help` crashed on the `%` in the markers' help. Fixed on #154 (c3d1fa3), #155 rebased.
    - `actionlint` caught `! grep` under `set -e` in the workflow, which would never have failed.
- **2026-09-22** — PRs #147–#154 opened, stacked in order, covering the tracker through step 8.
- **2026-09-22** — Step 9: `vcell-fenics-export BUNDLE OUT [--format pvd|xdmf]`
  (`results/export.py`).
  - **PVD:** a VTU per domain per step with every variable as point data, plus a `<domain>.pvd`
    time collection. Each step is a whole mesh, so this also fits future segmented bundles.
  - **XDMF:** a meshio `TimeSeriesWriter`, fixed profile only.
  - **Finding:** meshio 5.3.5's `TimeSeriesWriter` opens its `.h5` relative to the *working
    directory*, not beside the `.xdmf`. The export writes from inside the output directory, and a
    test pins that nothing leaks out.
- **2026-09-22** — Step 8: the status protocol (`vcell_fenics.status`).
  - **Stdout:** `StdoutMarkers` writes `[[[progress:NN.N%]]]` / `[[[data:t]]]`. `isolate_stdout`
    points fd 1 and `sys.stdout` at stderr on every rank, since `mpiexec` merges their stdout. This
    matters because VCell's scanner stops for good at a stray `]]]`.
  - **REST:** `RestWorkerEvents` sends events with the Langevin query string, TTL/persistence,
    Basic auth, 5 s progress throttle and 2048-character sanitized messages; send failures are
    swallowed and logged once.
  - **CLI:** new `--vc-print-status`, `--vc-send-status-config=FILE` and `-tid N`. Events: STARTING,
    then PROGRESS (from the integrators) and DATA (per bundle row), then COMPLETED only after the
    bundle is finalized. Exit codes: 2 for model errors, 1 for crashes (`comm.Abort` under MPI), and
    143 for SIGTERM, which also marks the manifest failed.
  - **Tests:** stdout parses with a port of VCell's scanner and parser; the URLs equal the strings
    Langevin's own test asserts; a captive `http.server` broker sees
    STARTING…DATA…COMPLETED, or STARTING→FAILURE for a refused task; an unreachable broker still
    exits 0; SIGTERM mid-run exits 143.
  - **Race found by the SIGTERM test's poller:** zarr writes a placeholder `.zattrs` before the
    manifest, so a polling reader could briefly see a bundle with no manifest. `BundleWriter.open` now
    builds in a hidden staging directory and renames it into place, so the bundle appears complete
    or not at all.
- **2026-09-22** — Step 7: `--simtask`.
  - **`pyvcell_bridge/simtask.py`** reads `<SimulationTask>` by reusing pyvcell's
    `visit_MathDescription` / `visit_Geometry` on a stub `Application`. It parses the
    `<Simulation>` itself: TimeBound, TimeStep, ErrorTolerance, the uniform / explicit / KeepEvery
    output options, NumberProcessors, and a `FEniCSxSolverOptions` block as attributes or children.
    `check_supported` refuses moving-boundary, field-data, steady, `StartTime ≠ 0` and
    non-spatial tasks.
  - **`pyvcell_bridge/overrides.py`** ports VCell's MathOverrides: list and interval (linear/log)
    `ConstantArraySpec`, and the scan odometer (sorted names, first name slowest,
    `jobIndex % scanCount`).
  - **CLI precedence:** flag > FEniCSx options > task > defaults. Overridden settings are recorded
    as `solver.overrides`. The default integrator is MOL; the bundle is named
    `SimID_<key>_<job>_.fenics` and lands next to the task.
  - **Fixtures:** five real VCell tasks in `tests/fixtures/simtask/`. The fvsolver smoke task solves
    end to end in ~4 s: Ran and C totals are equal at every output, and the task identity is in the
    manifest. The moving-boundary, non-spatial (Runge–Kutta scan) and Langevin (particle) tasks exit 2
    with named reasons.
  - **Fixes:** `VcellImportError` was missing from the CLI's user errors, so `--vcml` inputs had the
    same traceback. `python -m vcell_fenics.results` is now the reader command, avoiding a runpy
    double-import warning.
- **2026-09-22** — Step 6: the run logic moved from `cli.py` into `vcell_fenics.runner`
  (`ModelInput`, `RunOptions`, the single-mesh and interface-coupled paths, coupling detection).
  - **Output:** every input kind writes the bundle `<out>/<prefix>.fenics/` (new `--output-prefix`);
    the XDMF output is gone. Provenance (`math.yaml`, `geometry.yaml`, `summary.json`) is under
    `provenance/`.
  - **Output times:** `RunOptions.output_times` replaces `output_dt`, so explicit schedules are
    possible. Backward Euler snaps dt per output interval.
  - **Method of lines:** now records every output time, where it used to record only t = 0 and
    t_final. The interface-coupled path does too, including the IC: `OutputMonitor` now emits an
    output at `t_start` from TS's step-0 monitor call.
- **2026-09-22** — Step 5: the `results/` package.
  - **Schema:** a manifest dataclass plus a pydantic `TypeAdapter`; it ignores unknown keys and
    refuses a newer schema. The published JSON Schema is `docs/results-bundle.schema.json`, kept
    current by a test.
  - **VTU:** written with the VTK writer and a strict `VtuGridParser` mirror to read it back.
  - **`P1Layout`:** a canonical point and cell order, with cells sorted and positively oriented.
  - **`BundleWriter`:** zarr v2, zlib, `(1, N)` chunks, xarray `_ARRAY_DIMENSIONS`, and an atomic
    manifest published after each row lands.
  - **`BundleRecorder`:** P1 interpolation and MPI-reduced statistics for any number of domains.
  - **`Bundle` reader:** with a `--require-status` CLI.
  - **Finding:** `tabulate_dof_coordinates` differs by an ulp between partitions (it pushes a
    reference point through whichever cell it meets last), so point coordinates come from
    `geometry.x` via the dof→node map. With that change, bundles written at n = 2 and 3 have
    byte-identical VTUs and equal fields.
- **2026-09-22** — Step 4: `backend/output_times.py` adds an `OutputMonitor`, a TS monitor that
  records each output time as it is crossed.
  - It uses `TSInterpolate`, or a plain copy when a step lands exactly on the time, into a separate
    snapshot, so the adaptive step sequence is untouched.
  - `integrate_discrete_problem` and `integrate_interface_coupled` take
    `output_times` / `on_output` / `on_progress`.
  - Tests: values match the analytic ODE at every output; the monitored run's steps and final state
    are bitwise identical to an unmonitored run's; the interface-coupled total mass is conserved at
    every recorded time.
- **2026-09-22** — Step 3: the body-fitted (Netgen) realization was **broken under MPI**, worse than
  suspected.
  - **(1) Crash.** Every rank passed its own full Netgen mesh to `create_mesh`, so under
    `mpiexec -n 2` the partition path crashed (`IndexError` realigning material tags). The earlier
    "`mpirun -n 3` matches serial" check had used the box example, which takes the MPI-safe
    `create_rectangle` path.
  - **(2) Lost membrane facets.** Membrane facets on a partition boundary were dropped: without
    ghost cells they have one local cell and looked exterior (a 3D sphere lost 1 of 120 at n=2).
  - **(3) Rank-local decisions.** The per-face majority vote, `face_regions`, and the
    "membrane empty?" checks guarding the collective `create_submesh` were decided per rank.
  - **Fix.** `_mesh_on_rank0` meshes on rank 0 only and broadcasts material tags (and Netgen errors,
    to avoid deadlock); meshes are ghosted with `GhostMode.shared_facet`, which interior-facet (`dS`)
    membrane terms need in parallel anyway; the votes and emptiness checks are global
    (Allreduce / allgather).
  - **Test.** `tests/test_realize_mpi.py` (`integration`) checks disk, sphere and nested
    interface-coupled (box- and background-bounded) at n = 2 and 3 against serial: identical counts
    and measures. It fails on the old code with the original `IndexError`.
  - `NonlinearTermError` is now a clean exit-2 user error naming the fix (MOL).
- **2026-09-22** — Step 2: the spike (`scripts/spike_results_bundle.py`) passes all 13 checks.
  - zarr-python 3.4 writes clean v2 arrays with a zlib compressor, which stdlib and pyvcell's
    zarr 2.18 both read.
  - The vtk writer's binary, uncompressed, UInt32-header VTU parses like `VtuGridParser`.
  - `TS.interpolate` at output times is as accurate as stepping exactly to each one and leaves the
    step sequence unchanged.
  - `input_global_indices` keys give identical points and cells at n = 1, 2, 3, for volume and
    submesh.

  Added `zarr >=3.1,<4` and `vtk 9.6.*`; mypy learned `numcodecs` and `vtkmodules`. Because zarr
  now ships types, `mms/runner_fv.py` needed a `cast` on pyvcell's `Group | Array` return.
- **2026-09-22** — Step 1: ADR 010 (VTU + zarr bundle, schema 1, segments reserved) and ADR 011
  (SimulationTask contract, status protocol verified against `entrypoint.sh` and `LangevinNoVis01`'s
  `VCellMessagingRest` tests, container contract, Java follow-up) written.
- **2026-09-22** — Discovery and design done (three codebase surveys, one design pass). Decisions
  confirmed with the user: VTU + zarr for fixed meshes, segments for moving/remeshed meshes, adapter
  parsing in vcell-fenics, scope = docs + vcell-fenics side. This document created (step 0).
