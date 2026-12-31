# Pipeline API

The pipeline layer composes tomography reconstruction work as an ordered list
of `Stage` objects. Stage ordering remains sequential; a run-scoped executor
dispatches each Stage's independent locality units without changing that order.

For a worked implementation, registration edits, and a runnable test, see
[Adding a Stage](adding-a-stage.md).

Each Stage declares a `StageContract` before it runs:

- shape consumed and produced, usually one of `ProjOrder`, `SinoOrder`, or
  `ReconOrder`
- whether it mutates the working array in place
- window axes, if the Stage iterates over a subset of the array
- required scan/recon metadata fields
- artifacts consumed and produced
- cooperative resource hints such as memory multiplier, CPU preference, and GPU
  requirement

`PipelineState` carries the working array, validated `Scan` and `Recon` config
models, an artifact registry, the selected compute backend, and the run's
storage allocator. The initial compute backends are
`NumpyBackend` and `DaskStubBackend`. The Dask stub proves the ABC can carry a
Dask-shaped array without introducing a scheduler dependency.

## Stage authoring and parameters

`Stage` owns construction: its nested `Params(StageParams)` model validates
configuration into immutable `stage.params`, then `contract_for(cls, params)`
resolves the instance contract. `StageParams` rejects extra keys. Scalar bounds
and choices declared with Pydantic fields appear in
`StageClass.Params.model_json_schema()`. `StageConfig` checks supplied values
against that model while allowing required inputs to remain unresolved in
pipeline templates; Stage construction requires all inputs. Serialized config
mappings remain at the input boundary. Runtime code reads the typed model.

Use a class-level `StageContract` for invariant facts. The default `contract_for`
returns it; parameter-dependent implementations return
`dataclasses.replace(cls.contract, ...)`. Runtime dependency preflight reads
class-level `runtime_requirements`; planning and execution read the resolved
instance contract. Parameters are not mirrored as individual Stage attributes.

`SinogramStage` supplies the assigned Y loop for `run_sinogram(sinogram, state)`;
`ProjectionStage` supplies the assigned Theta loop for
`run_projection(image, state)`. Both adapters pass a numerical row or image view
and accept in-place mutation or returned replacement values. The accompanying
state retains the full working buffer and held source window; its `work_range`
identifies the current invocation's assigned sample. Plain `Stage` remains
available for orchestration, managed output
handoffs, and external engines. There is no separate locality enum: bounded
planning uses the row-kernel capability and contract, while `STAGE_DISPATCH`
selects the executor.

`ProjectionStage.prepare_projections(state)` prepares shared inputs once in the
coordinator. Its `finish_projections(state)` hook checks or summarizes the held
window after every assigned projection has completed. The same hooks bracket
serial execution; process workers only execute `run_projection`. Keep shared
preparation and window-wide checks in these hooks, rather than overriding `run`.

`PipelineState.work_range` is a `DataRange` in packed buffer sample ordinals,
independent of source coordinates and storage layout. `None` assigns the full
buffer. Use `state.work_indices("Theta")` or `state.work_indices("Y")` for work
loops, and `state.work_index()` for vectorized operations over the assignment.
`state.work_index(other_shape)` expresses the same assignment in another
semantic layout. The full array's shape describes storage, not the work extent
of a dispatched invocation.

For source coordinates, collect `window.with_pad().int_iter(axis)` once before
the loop and index it with each assigned ordinal. Its samples correspond to
`window.internal.with_pad().int_iter(axis)`. Source Theta positions `[2, 5, 8]`,
for example, occupy packed buffer ordinals `[0, 1, 2]`.
`TomoWindow.internal` counts the samples held in the buffer, with step 1 even
on a thinned read. Padding on a thinned axis is rejected. See rule 3 of
[the window model](window-model.md). Row/image views at numerical boundaries do
not create child windows or change the held window's identity.

`normalize.beam_band_shift` accepts `device: cuda`; CPU process execution
remains the default. CUDA requires a GPU-capable backend and CuPy, and executes
in one coordinator as the head of a CUDA projection span, alone or with the
CUDA projection kernels that follow it. The span uploads and downloads the
projections. Full-detector calibration preparation and managed host artifacts
are unchanged. Each window uploads derived map/spline views once, and the Stage
normalizes each plane of the span's batches with row-block work. Float64
spline weights are computed by the existing host formula; interpolation and
float32 normalization share the CPU operation sequence. Device arrays are
numerical-library allocations, additional to managed storage; they are not
persistent calibration artifacts.

`normalize.weighted` also accepts `device: cuda` with the same backend and CuPy
requirements and one coordinator. It applies the CPU formula to the selected
run-managed `flat_fields` maps, uploaded once per Stage call, and returns the
same float32 output. A following CUDA projection kernel continues in the same
device span. See [GPU-resident development](gpu-resident-development.md#weighted-normalization).

## Calibrated Paganin material lines

`phase.paganin` and `phase.paganin_filter` accept an optional `slope` in metres
for the line `delta = material_alpha + slope * mu`. Their existing `alpha`
parameter remains the historical delta/beta filter coefficient; it is not the
material-line intercept. Omitting `slope` preserves the existing arithmetic,
FFT extent, and defaults exactly.

For the alpha filter, `phase.paganin_filter` accepts `device: cuda` with a
GPU-capable backend and a compatible CuPy installation; `device: cpu` is the
default. CUDA uses the same Fourier transfer and canonical read/write windows.
One engine invocation owns its transient device arrays and uploads the managed
host filter once per Stage call. CuPy owns FFT workspace and allocator caches;
these are additional to managed host storage. CUDA does not support the
slope/material path or the terminal `phase.paganin` variant.

`phase.paganin_filter` and `phase.paganin` accept `precision: float32`, the
default, or `precision: float64`; for `phase.paganin_filter` this holds on
either device. It selects the dtype of the managed `phase_filter` and which
transforms run.
`float64` keeps the full-spectrum float64 transfer and the complex transform
pair of earlier releases on each device, and reproduces their output bit for
bit. On CPU that pair is double precision. On CUDA it is what it was before:
CuPy transforms a float32 plane forward in single precision, and the product
with the float64 transfer and the inverse transform are double precision.
`float32` publishes the half spectrum of the same transfer, rounded once, and
uses single-precision real transforms in both directions: SciPy on CPU, cuFFT
through CuPy on CUDA. CPU and CUDA agree within float32 rounding when set the
same way, and the two precisions differ by the rounding of single-precision
transforms. On the slope path, `precision` selects the denominator's dtype, so
the transforms follow it. `phase.paganin_phase_absorption` keeps float64.

```yaml
- kind: phase
  algorithm: paganin
  params:
    slope: 1.0e-9
    material_alpha: 2.0e-8
    envelope_m: 0.0003
    fft_pad: true
```

Nonzero `material_alpha` requires both `slope` and `envelope_m`. The envelope is
total spatial thickness in metres, supplied as a scalar, detector Y/X array,
or Theta/Y/X array broadcastable over the full source. The canonical source
window selects its rows and projection indices, including strided selections.
Array envelopes are normalized once into a manager-owned window buffer before
dispatch. Numerical kernels receive views selected by their assignment; the
serialized envelope is removed from worker configuration carriers. Original configuration
remains unchanged for replay.
The affine operation performs one approximate defect-correction step; it does
not make the affine inversion exact. These plain values can be copied from the
mctutil calibration export without importing that package.

For the slope path, `fft_pad: true` (the default) edge-fills each numerical FFT
canvas to `next_fast_len(int(1.5 * dimension))`. `TomoWindow` owns this canvas,
including asymmetric padding and interior crops. This generated numerical
padding is separate from the source halo described in
[windowed-streaming.md](windowed-streaming.md). The FFT remains extent-sensitive;
arbitrary finite halos do not establish exact whole-volume equivalence.
`phase.paganin_filter` returns filtered transmission. `phase.paganin` applies
the terminal negative log with a slope-path default `epsilon: 1.0e-6`; an
explicit `epsilon` retains its existing clipping policy. The legacy path keeps
`epsilon: 1.0e-8`.

`lftomo.prep.phase.retrieve_single` exposes the same slope/affine calculation
for composite algorithms. Its default numerical dtype is float32, matching the
calibration reference. The shared phase filter/denominator is manager-owned
and prepared once before projection dispatch. FFT, edge-fill and gradient results are
temporary arrays created by the numerical libraries. SciPy FFT uses one worker
inside each projection task; the existing run executor owns parallelism.

## Managed working storage

Production runs enter `PipelineRunContext`, which owns one `SharedNPManager`
for the complete run. `SharedNPManager` implements `StorageBackend` directly,
and the handles it returns are `SharedNPArray` objects implementing
`ManagedBuffer` directly; there is no wrapper around the existing shared-memory
objects. All nonempty working buffers implement `TypedBuffer`, which owns their
semantic `DataShape`, dtype, and layout. `ManagedBuffer` adds the reopenable
storage contract. Borrowed NumPy or Dask inputs use `LocalArray(array, shape)`;
they remain local and execute serially. At a Stage or state boundary, the single access idiom for the
process-local NumPy view is `np.asarray(state.working_array)`. This is a
no-copy conversion for managed buffers and borrowed NumPy arrays; tests pin that
contract. Code that deliberately needs a private copy uses
`np.asarray(state.working_array).copy()` rather than
`np.array(state.working_array)`.

The Stage boundary uses the NumPy conversion protocol uniformly. Low-level
worker kernels and storage code that receive a
`ManagedBuffer` handle directly still use its `array()` method to open the
process-local mapping.

All production Stage allocations go through the manager. A handle sent to a
worker is a non-owning attachment and cannot unlink the segment. Normal and
exceptional context exit unlink all tracked segments. The manager also runs
outside an isolated trial's process group and watches its creating process
through `multiprocessing.parent_process().join()`. This follows the owner even
when the manager's OS parent is a forkserver. If the owner dies, including from
`SIGBUS` or `SIGKILL`, the manager unlinks its segments and exits. Pool workers
use the same owner watch to exit without waiting for tasks or shutdown messages
from the dead owner. Closing these helpers also releases inherited output pipes.
Because a process-tree reaper may target the detached manager directly, its
`SIGTERM` handler synchronously unlinks every tracked segment before exiting;
the owner-death watch and explicit termination therefore share the same cleanup
operation. After a fatal owner exit, Python's resource tracker may report and
remove abandoned pool semaphores whose owner-side finalizers could not run.
Normal context shutdown still closes the executor before the manager.

Out-of-place Stages use a two-phase handoff: allocate a prospective managed
output, fill it while the input remains live, publish it as the next
`PipelineState`, and only then retire the old logical role. A failed Stage
therefore leaves the input current. Retirement never unlinks storage; it makes
the physical segment eligible for an explicitly named alias later in the same
run.

The planner and allocator recognize explicit aliases. A windowed read can
reclaim its pinned raw buffer from the previous window. Once normalization
retires raw staging and no pin holds it, reconstruction may reuse it according
to the planner's liveness schedule. Projection-order normalized input may back TomoPy
output because the supported TomoPy boundary materializes that input before it
writes `init_recon`; the installed runtime is exercised by the test suite and
the hidden copy is outside the shared-memory allocation schedule. External
prefix/cache/trial pins prevent reuse while they are live. Set
`Recon.buffer_aliasing: false` to disable all aliases, or
`Recon.tomopy_input_aliasing: false` to disable only the engine-dependent pair.

A Stage declares managed storage through three hooks. Validation schedules
the requests and execution resolves them against the current typed buffer,
window and scan. The request descriptors stay at this boundary. A worker
receives the bound buffers and its assignment.

- `output_request` returns an `OutputRequest` or `None` for in-place work.
  The request supplies the published spec, optionally a larger physical spec,
  the output role, reuse candidates, alias policy and retirement role.
  Reconstruction uses the physical spec for lateral padding. `alias_input`
  supplies the proof for reusing the current input. `alias_retained` names the
  artifact carrying the preceding window's buffer. Preflight and execution
  give that buffer priority over `reuse_from` so the read can keep shared rows.
  The first read uses ordinary allocation. With aliasing disabled, each read
  allocates a new buffer and copies the shared rows across.
- `artifact_requests` returns persistent `ArtifactRequest` values. The phase
  filter, both BAC kernels and the beam-band-shift planes use `run_artifact`.
  The request supplies the build signature and an optional comparison function.
  Preflight and execution reuse a matching artifact by key. When the signature
  changes, both account for building the replacement before retiring the old
  buffer. The runner and prefix cache take persistent keys from these requests.
- `bounded_work_requests` covers temporary buffers, including normalization
  maps and 3-D mask copies, the phase envelope, dark frames for read noise,
  and DRHT patch assembly. They retire at the end of the operation.

The validated `PipelinePlan` exposes each Stage's input and output `BufferSpec`
and an allocation, alias and retirement schedule. `shared_memory_peak_bytes`
counts the physical allocations in that schedule. Retired segments remain
allocated until run-context shutdown. Worker-private memory, numerical library
temporaries and device memory are outside this estimate.
Each step's `materializations` list the full-volume copies the planner
recognizes: layout conversions, TomoPy's copy of projection-order input and a
Stage's padded sinograms for TomoPy. The last two are outside the schedule and
carry their size in `bytes`. TomoPy's copy of a sinogram-order view that is not
contiguous, such as columns trimmed by `edge_buffer_input`, is not listed. In a
CUDA span, only a CUDA normalizer's output and its flat-field scratch, a final
CUDA reconstruction and the members' persistent artifacts take shared memory;
the other members work in place on device planes.

Bounded segment and composite scratch is declared by `Stage.bounded_work_requests` and
resolved by `collect_bounded_work` before allocation. Per-worker requests
(`BoundedWorkRequest.per_worker`) get one slot per executor worker under one
shared role, which `validate_pipeline(..., workers=)` plans at the per-slot size
times the worker count. `BufferSpec` owns each
request's shape and dtype; same-key requests share one compatible allocation
for the complete segment. Runtime collection derives its input descriptor with
`BufferSpec.from_buffer` at this planning boundary and discards it after
allocation. Generic execution owns allocation, initialization,
assignment-based views and retirement through the existing storage backend.
The `bounded_work_allocations` artifact records each resolved role, shape,
dtype and byte count, with `indexing="buffer_sample_ordinals"`. Vo's former
`vo_scratch_allocations` report is replaced
by this algorithm-independent report; benchmark result fields keep their
existing meaning. Multimaterial planes, including the reconstruction-layout
previous-label buffer, use this same hook and lifecycle; their initialization
and memory plan derive from these requests. Direct NumPy composite execution
allocates only requests marked `required_for_fallback` and removes temporary
keys on completion or failure. Mixed-axis composites report no single unit
axis. The schedule counts compatible work once per bounded sinogram segment.

CUDA execution leases from the same backend outside the shared-memory
schedule. `StorageBackend.cuda_workspace` leases a device buffer for one
bounded coordinator operation. `StorageBackend.cuda_host_workspace` leases
page-locked host memory that stages asynchronous copies; the holder finishes
its copies before the lease ends, and CuPy's pinned pool keeps the pages
locked for later leases. A CUDA normalizer can upload directly from a
registered mapping of the shared raw window. The manager holds one such
mapping for the coordinator and unregisters it when replaced or during
`release_cuda_artifacts`. CUDA registration page-locks existing memory.
The separate `pin` and `unpin` operations control eligibility for buffer
reuse. `StorageBackend.cuda_artifact(key, signature, build)`
keeps one coordinator-local device object per key, such as the
`gridrec_plan` of `recon.gridrec_cuda` with its cuFFT plans and their work
area, and builds a new one only when the signature changes.
`StorageBackend.release_cuda_artifacts` drops those objects and unlocks the
cached pinned pages; `PipelineRunContext` calls it on
exit, also for a caller-owned backend. Neither the planned shared-memory peak
nor the allocation events count device leases, page-locked staging or device
artifacts. See [GPU-resident development](gpu-resident-development.md#managed-sinogram-execution).

Before starting a run's manager or reading projection pixels, the runner checks
the largest padded windows' planned shared-memory peak against available
`/dev/shm` space on Linux. It replays the allocation schedules across windows
and segments, including intermediate reloads, per-role reservation maxima, and
retirement between windows. The manager keeps each segment until the run ends,
so the peak is everything the replay allocates. The final segment is replayed as
the runner overlaps its windows, in every order the two threads can take,
which keeps an extra window's buffers live, and a sweep that reads each next
window ahead holds that window's raw buffer as well (see
[windowed streaming](windowed-streaming.md)). When `--intermediate-root`
is on the `/dev/shm` filesystem, the peak also includes the intermediate files
and those that earlier candidates retain. Planning and the manager share the
same alias-selection policy. Those same plans supply the run's buffer
reservations. See [windowed streaming](windowed-streaming.md) for direction
selection and intermediate storage lifecycle.
Insufficient capacity raises an error naming both byte counts and what made up
the peak (planned shared buffers, overlapping windows, intermediate files), and
suggesting smaller `--window-rows` or a larger `/dev/shm` (`--shm-size` in
Docker); when intermediate files count, which smaller windows do not reduce, it
suggests an `--intermediate-root` on another filesystem or a narrower
`y_start`/`y_stop` selection. This is a capacity snapshot, not a reservation against concurrent
allocations. Platforms without Linux's `/dev/shm` convention keep their existing
allocation behavior.

## Run-scoped dispatch

`PipelineRunContext` owns one persistent process pool as well as the storage
manager. `STAGE_DISPATCH` classifies every built-in `STAGE_REGISTRY` entry,
and the registry-completeness test checks those assignments. For an
[out-of-tree Stage](adding-a-stage.md#out-of-tree-stages), `register_stage`
resolves the class's `DispatchSpec` before publishing the key. Projection,
bounded-sinogram, affine-fill, and multimaterial workers receive full reopenable
`ManagedBuffer` handles, the held source window, and an assigned `DataRange`.
Projection kernels mutate only their
assigned views; bounded sinogram chains
gather projection-order row scratch inside the worker and scatter once; and
layout, fused-affine, helical, and super-resolution fills write manager-owned
prospective outputs before the parent commits the handoff.

I/O remains on I/O-oriented paths. TIFF output submits `(handle, index, path,
dtype)` tasks, while single-file HDF5 and Neuroglancer writers retain their
bounded chunk behavior. `read.tiff_stack` allocates each window's raw buffer in
the coordinator and submits contiguous shares of the window's files, at most
`workers` of them and one per worker by default: each worker reopens the buffer
by name, reads each file's rows with one positioned read (`os.preadv` where
the platform has it), and copies the detector edges into its projections'
generated rows and columns. Without a run executor, as on a storage backend
used outside `PipelineRunContext` or after it, the Stage reads the files in
order in its own process; it starts no pool or threads. A file that ends
before the rows read is an error. Rows are copied as stored, so a stack whose
multi-byte samples are in the other byte order has the rows read swapped in
place, before the edges are made from them. The HDF5 reader keeps `read_direct`. Engine-dispatched
Stages, including TomoPy, ASTRA and
Torch super-resolution, remain serial at the orchestration level and receive
an internal-core budget capped by the run's worker count. Plain ndarray-only
execution is deliberately serial so hermetic tests never depend on process
scheduling.

BAC runs in projection workers and declares
`ResourceHints(cpu_thread_pool="torch")`. When creating the pool, the executor
sets a per-worker native-thread ceiling of
`max(1, available_cpus // process_workers)`. Before an enabled BAC kernel runs,
the worker lowers Torch's intra-op thread count to that ceiling if necessary.
It preserves lower settings, including explicit `OMP_NUM_THREADS` or
`MKL_NUM_THREADS` limits, and keeps the cap for that worker's lifetime. Torch
loads only when a Stage declares that pool; disabled BAC declares none.
Parent/serial Torch settings and other native libraries are unaffected. This
limits each pipeline independently; concurrent experiment candidates retain
their separate worker budgets.

`Recon.process_workers` selects the pool size; the production default is at
most four workers. `Recon.worker_timeout_seconds` applies a per-task deadline,
counted while the coordinator waits for the task, so it includes time the task
waits behind earlier tasks on the pool. A task that raises `TimeoutError`
itself, such as an I/O timeout on a network mount, fails with that error.
A shared/canonical reconstruction YAML should normally leave both unset so it
stays portable across machines; the fields are per-run overrides until a
runner-level machine-profile interface is added.
A timeout kills the worker process tree, waits for mutation to stop, discards
the broken pool, and lazily creates a fresh pool for later work. Context exit
closes the executor before the manager unlinks its buffers.

The prefix cache's immutable path uses a separate `FileBackedNPArray`, which is
a first-class read-only `ManagedBuffer`. Workers reopen its `.npy` mapping by
path; mutating suffixes continue to receive an independent writable copy.
Serialized shape and dtype are consumed when restoring that typed buffer,
rather than retained as another runtime geometry record.

Read Stages also establish distinct geometry records on `PipelineState`:

- `dataset`: the full source `TomoDataSet`, including the complete angle vector;
- `source_window`: the immutable global source selection, position, stride, and
  padding; and
- `working_array.shape` and `working_array.dtype`: the current buffer's
  allocation geometry and dtype; the shape type supplies its layout.

Layout conversion and reconstruction publish a new typed buffer; they do not rewrite
source coordinates. Output slice numbering therefore uses the source window's
global Y position plus the buffer-local row. The invocation's `work_range`
records scheduling only and does not duplicate these geometry records.

Runner-level streaming is specified in [windowed-streaming.md](windowed-streaming.md).
It resolves Stage pad contracts before allocation, rejects unsatisfied full-axis
requirements, derives manifest window records from `TomoDataSet`, and treats a
full-volume run as the one-window case.

## Validation Rules

`Pipeline` validates the ordered Stage list before execution. The validator
checks:

- adjacent Stage shape compatibility through `accepts` and `produces`
- required `Scan` metadata fields
- artifact consumers only reference artifacts produced upstream
- GPU-requiring Stages do not run under CPU-only backends
- sweep/fork points do not reuse a shared prefix after an upstream Stage has
  mutated input state

Each failure mode raises a specific validation exception that includes the Stage
index/name and contract field that failed.

### Stages that change nothing

A configured Stage whose `run()` returns its input unchanged sets
`StageContract.no_op` in `contract_for`. Examples are a disabled
`filter.zinger`, `phase.paganin_filter` or `phase.negative_log`, skew at zero
degrees, and `geometry.detector_distortion` with zero coefficients. Validation
checks such a Stage like any other, and the plan keeps its `PlanStep`. The step
and `PipelinePlan.warnings` report that it "changes nothing as configured; it is
planned but not executed". The runner writes one `INFO` line named `Plan` for
each such Stage of each run while it plans, with the run and the Stage's index
in the authored pipeline.

Segments are planned as if the Stage were absent, and a segment may cover its
position. On a GPU backend, `filter.zinger` (CUDA), a zero
`geometry.detector_distortion`, `phase.paganin_filter` (CUDA) and
`phase.negative_log` plan one `CUDA_PROJECTION` segment `[0, 4)`. Its
`stage_names` list the three Stages that run, and it has one upload and one
download. Execution skips the Stage on every backend. It gets no Stage observer
events, no execution-span membership, no `TIME` line and no worker pass.
Span members keep their authored indices, and `member_start` and `member_stop`
bound the members that ran.

Because the plan is the plan without the Stage, a GPU run gives the output of
the pipeline without it. Where running the Stage would split a span, that
differs from running it in two ways:

- An enabled `phase.negative_log` separated from the last CUDA projection
  kernel only by Stages that change nothing ends the `CUDA_PROJECTION`
  segment, as it would directly after the kernel, so the logarithm runs on the
  device instead of the CPU. Turning off the only Paganin filter in
  `filter.zinger` (CUDA), `phase.paganin_filter` (CUDA), `phase.negative_log`
  is an example: the zinger and the logarithm run in one segment. The two
  float32 logarithms can differ in the last bit (5.96e-08 on the test data).
- A Stage that changes nothing between CUDA Vo Stages, `center.manual` and
  `recon.gridrec_cuda` does not split their `CUDA_SINOGRAM` segment, so the
  runner fuses the reconstruction as it does without the Stage: it starts the
  reconstruction phase at the segment's first Stage and keeps one more
  reconstruction window in memory while it is written (see
  [GPU-resident development](gpu-resident-development.md#managed-sinogram-execution)).

`no_op` is a promise about `run()`: the same buffer, values, dtype, layout,
domain and window, and no artifacts. `StageContract` rejects it together with
any declared effect: `mutates_input`, a layout or domain change,
`produces_artifacts`, `forks_pipeline`, `fused_transition`,
`resamples_detector`, `resources.requires_gpu`, or padding of its own (a
non-zero `required_pad` or a `PadRequirement` subclass). A disabled
`filter.bilateral` requests no context rows and is a no-op.

Window planning is unchanged: a Stage that changes nothing still takes part
through its `window_axes`, full-axis requirements and extent declarations, so
windows and padding are those it would have if it ran. Where its window
axis differs from its neighbours', the directional planner can still change
streaming direction at it, as before, and materialize an intermediate there.
