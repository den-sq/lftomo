# GPU branch integration and ownership

This is the working agreement for `experiment/gpu-resident` in
`den-sq/lftomo`. It supports development on multiple machines without formal
issues or pull requests at this stage. It does not replace [AGENTS.md](../AGENTS.md)
or the existing pipeline contracts, and does not imply that a GPU-resident
backend is already implemented.

## Branches and integration

The [AAA592 GPU experiment plan](aaa592-gpu-experiment-plan.md) gives the implementation order, proposed division of work and reconstruction comparisons.

- `experiment/gpu-resident` is the shared integration branch. The primary
  AAA592 reconstruction worker is its initial integrator and pushes coherent,
  checked milestones there.
- Each worker develops on a separate branch, for example
  `work/gpu-worker2-stripe-kernels`, based on the shared branch. Push task
  branches to GitHub so another machine can inspect or continue the work.
- Agree on the task, owner, affected interfaces and base commit before working
  concurrently on overlapping code. Hand over the branch name and commit hash
  when work is ready for integration; unfinished work remains explicitly
  identified on its task branch.
- The integrator fetches the task branch, reviews the diff and its verification,
  and integrates it using a fast-forward or merge. No PR is required.
- Preserve published shared history: do not rebase or force-push the integration
  branch. If a push is rejected because it advanced, fetch and reconcile those
  commits, then repeat checks affected by the reconciliation.
- The integrator also merges `origin/master` at suitable checkpoints, resolves
  conflicts and checks affected behavior before pushing. Other workers then
  merge the updated integration branch into their task branches.

For an existing clone, a second worker can start with:

```bash
git fetch origin
git switch -c work/gpu-worker2-stripe-kernels origin/experiment/gpu-resident
# Commit the agreed task's changes, then publish the task branch.
git push -u origin work/gpu-worker2-stripe-kernels
```

The branch name is an example, not an assignment of stripe work.

## Work ownership

| Area | Coordination responsibility |
| --- | --- |
| Shared branch, upstream merges and integration conflicts | Primary AAA592 worker initially; transfer this role explicitly in a handoff. |
| Storage, buffer lifecycle, planning and execution interfaces | Primary worker initially. Agree interface changes with the integrator before another worker changes their consumers. |
| Individual GPU stages and numerical kernels | Assign one owner per task. Suitable parallel work for the second machine once the buffer/execution interface it needs is agreed. |
| Verification on each machine | The author checks their change locally; the integrator checks the combined result where the change requires it. Record which hardware was actually tested. |

### Workers

| Machine | Hardware | Role |
| --- | --- | --- |
| CHENG-ALS | NVIDIA RTX A6000 (48 GiB), AMD Ryzen Threadripper 3960X (24 cores, 48 threads), 141 GiB RAM, WSL2 | AAA588 reconstruction worker. Owns the `work/aaa588-*` task branches and combines them on `work/aaa588-gpu` for handoff to the integrator. Does not push `experiment/gpu-resident`. |

A commit's author is the person or agent identity that wrote it, not the
machine: an agent identity may work on any worker. Record the machine and
hardware a change was tested on in its commit message or handoff.

Apart from the worker roles listed above, no second-machine implementation
task is assigned by this document. Update this ownership section if the
integration or core-interface responsibility changes. Avoid simultaneous
independent designs for the same storage or execution facility.

## Architectural ownership

GPU support extends the existing owners rather than creating a second runner
or independent device-state model:

- [The window model](window-model.md) remains authoritative for geometry,
  indexing, padding and stage extents. GPU chunking must preserve its support
  and edge rules.
- `TypedBuffer` owns bound shape, dtype and layout. `ManagedBuffer`,
  `StorageBackend` and `PipelineRunContext` own storage and lifetime. Extend
  these seams for device allocations; do not keep competing runtime metadata
  or allocation registries alongside them. See [the pipeline API](api-pipeline.md).
- Stage declarations and the existing execution/dispatch path continue to own
  stage requirements, workspaces and scheduling. See
  [order-aware execution](order-aware-layout.md) and
  [windowed streaming](windowed-streaming.md).

This agreement does not authorize new public window/state APIs or override
the repository's owner-approval requirements. Surface a concrete interface
decision before implementing it.

The initial backend direction is CuPy/CUDA with float32, reusing the supplied
Gridrec implementation where appropriate. Keep compatible consecutive stages
resident within a bounded memory budget, including calibration, halos and
external-library workspaces. Any required host staging must be explicit;
whole-volume residency and a single upload/download are not assumed.

## Initial CUDA stage checkpoint

The first code checkpoint exposes `device: cuda` on
`normalize.beam_band_shift` and the alpha-only `phase.paganin_filter`.
CPU remains the default. These are per-stage accelerators: working buffers and
calibration/filter artifacts remain managed host allocations, and projections
are uploaded and downloaded within each stage. Device adapters and numerical
workspaces last for the stage call; CuPy may retain allocator and FFT caches.
This checkpoint does not implement managed device buffers or residency across
stages, and does not integrate the separate Gridrec adapter or the experimental
AAA592 pre/post beam-model extension.

Configure the stages in an otherwise valid pipeline as follows, retaining the
existing calibration bundle for beam normalization:

```yaml
- kind: normalize
  algorithm: beam_band_shift
  params: {device: cuda, schedule_component: beam_schedule}
# Other selected preprocessing stages remain in their existing order.
- kind: phase
  algorithm: paganin_filter
  params: {device: cuda, alpha: 0.06}
```

Select the actual scientific parameters independently of the device. The
runner needs `--gpu` and a compatible CuPy installation. Programmatic callers
use the existing `Backend(name="numpy", supports_gpu=True)` declaration. CUDA
Paganin currently rejects slope/material retrieval and terminal phase variants.
The shared CPU formulas still own spline coefficients and the Fourier transfer.
The Paganin filter's `precision` selects the transfer dtype and the transforms
on both devices: `float64` keeps each device's earlier transform pair and
`float32` runs single-precision real transforms; see
[the pipeline API](api-pipeline.md).

Portable GPU checks can run on either worker's configured CUDA environment:

```bash
LFTOMO_RUN_INTEGRATION=1 python -m pytest --run-integration -q \
  tests/calibration/test_beam_band_shift.py \
  tests/pipeline/test_bac_stage.py \
  tests/pipeline/test_geometry_stages.py \
  tests/pipeline/test_normalize_stage.py \
  tests/pipeline/test_phase_chains.py -k cuda
```

Inspect the result for skips: numerical CUDA tests require CuPy and working
GPU access. Validation-only tests also run without CUDA hardware.

## Managed projection execution

The beam model accepts measured pre/post gains and darks. See the endpoint
contract in [calibration bundles](calibration-bundles.md). When an enabled
CUDA alpha Paganin filter precedes an enabled negative-log stage, the planner
selects one `CUDA_PROJECTION` segment. Only
[stages that change nothing](api-pipeline.md#stages-that-change-nothing), such
as a disabled negative log, may stand between them. The filter writes the
working dtype into the leased planes and negative log consumes that view. The
point operation honors the configured clipping and sign. Only the rows the
Stage after the span reads, which its last member writes, are downloaded. The
same leases back a standalone CUDA filter.
CuPy controls the temporary FFT allocations and its allocator cache.

The span reports projection upload and download bytes. Filter upload and FFT
workspace are separate costs. The segment's coordinator time includes the
completed downloads. Other stage boundaries retain their own storage and
dispatch behavior.

### Projection batches

The span processes runs of up to `K` consecutive assigned projections
together. `K` is as many projections as fit a 2 GiB device budget at 64 bytes
per read-canvas sample, at most half the free device memory (counting CuPy's
cached blocks, within `CUPY_GPU_MEMORY_LIMIT`), and at most the window's
assigned projections; for an AAA588 Theta window, whose read canvas
is 90 x 11,905 samples, it is 31. The span owns the upload, each batch's
kernel chain and the download, with a CUDA normalizer at its head as without
one. It takes the plane shapes and each batch's projections from the head
Stage's read window, and the downloaded region from its last member's write
window: the rows the next Stage reads. The held rows and columns outside it,
such as the padding only Paganin reads, stay on the device, and no later Stage
reads them on the host. The storage backend leases two `(K, Y, X)` upload
blocks in the source dtype, two blocks of the downloaded region in the working
dtype and, for a normalizer, one working block. Kernels and their temporaries
run on the current CuPy stream, so later spans and stages reuse the same pool
arena. The two non-blocking copy streams can upload and download batches
while the next batch is computed. The host waits before reusing a slot.

For a CUDA normalizer reading a complete, contiguous, native-endian
projection-order raw buffer, the shared-memory manager registers one mapping
of the existing pages with CUDA. Each upload uses a slice of that mapping.
Reclaiming the same segment with the same shape and dtype reuses the
registration. The manager unregisters before replacing the mapping and at
run exit. This locks the whole raw window in host memory and eliminates the
two host upload slots. It leaves the device upload and datatype conversion
unchanged. Layout conversion, byte swapping, partial canvases and unavailable
registration use the two pinned staging slots. Downloads still use pinned
staging when the rows do not stay resident. The run context releases the
cached staging pages on exit.

Every member applies to a `(K, Y, X)` block with the result each plane would
have alone: the zinger median is 1 x 3 x 3, distortion and skew remap each
plane, float32 Paganin transforms four planes at a time, float64 Paganin
transforms each plane with the earlier transform pair, and negative log is a
point operation. Edge rows and columns are generated per plane. A float32
Paganin remainder of fewer than four planes is padded with zero planes, so
one cuFFT plan pair per canvas serves every batch and window. CuPy's plan
cache keeps that pair, outside the batch budget. A cuFFT work area grows with
the transform's batch, most for a width with a large prime factor: on a
90 x 11,905 canvas (11,905 = 5 x 2,381) the four-plane pair holds 165 MiB
where a 31-plane pair holds 1.3 GiB. On the 88 x 11,760 canvas that Paganin
transforms in the AAA588 span it holds 32 MiB. Four planes transform within
7% of the time of 31 on the RTX A6000.

`precision: float64` reproduces the per-projection path bit for bit for every
`K`. At float32 the outputs were also bit-identical for every `K` on the RTX
A6000, but cuFFT does not promise that across GPUs or versions, so the tests
compare float32 batches within float32 rounding.

### Detector projection kernels

Set `filter.zinger.params.device` to `cuda` to run the transmission median
on device. If it follows CUDA beam-band normalization, both stages use the
same device planes through generated-edge handling. The host calibration bundle
and its prepared maps remain the run-owned calibration source.

For cubic skew about global detector row zero, set `detector_context: true`
and `device: cuda` on `geometry.affine_skew`. This mode plans the physical
neighbors required by the angle, global pivot, and downstream context, and
replicates the physical detector edge. Select the same context with CPU for a
reference. The CUDA kernel uses float32 detector data and binds cubic weights
using the installed OpenCV implementation once per window. Consecutive skew,
alpha Paganin and negative log operate in the same lease. The last stage's
write region, the rows the next Stage reads, is downloaded.

`geometry.detector_distortion` undoes a fixed horizontal detector (lens)
distortion. Each row is corrected independently:
`corrected(row, u) = measured(row, u + d(u))`, where
`d(u) = sum_k coefficients[k] * (u - center_px) ** k` in physical detector
columns. The stage plans the physical neighbor columns needed for its largest
displacement. Interpolation uses OpenCV's cubic kernel (`a = -0.75`) and
repeats the physical detector edge. Generated rows and columns in the write
region are copies of the corrected detector edge. Zero coefficients or
`enabled: false` leave the data unchanged on any backend. Such a stage, like
skew at zero degrees, requires no GPU even with `device: cuda`. It
[changes nothing](api-pipeline.md#stages-that-change-nothing), so it is
validated and planned but not executed. CUDA stages on either side of it form
one span with one upload and one download. The same holds for a disabled zinger,
skew or Paganin with `device: cuda`. Their CUDA kernels do not check `enabled`,
but the kernel of a stage that changes nothing is never bound.

The CPU stage remaps each written row with `cv2.remap` into a per-worker row
and copies it back in place. OpenCV's x map (the physical source column of
each read-canvas column) and its zero y map are published once per read canvas
as the `detector_distortion_map` artifact. With `device: cuda`, the stage binds
OpenCV's cubic weights to the x map once per window. It then shares the
projection lease with adjacent CUDA projection stages such as zinger, skew,
alpha Paganin and negative log. CUDA requires float32 data.

```yaml
- kind: geometry
  algorithm: detector_distortion
  params:
    center_px: 5903.7
    coefficients: [0, 0, 1.8e-7, 2.0e-10]
    device: cuda
```

### Weighted normalization

`normalize.weighted` also accepts `device: cuda`. Like CUDA beam-band
normalization, it starts the `CUDA_PROJECTION` segment when an enabled CUDA
projection kernel follows it. The planner admits a CUDA Stage with a
`_cuda_source` method at the head of the span, and the span calls that method
by the same rule. Once per window it returns the work-dtype output the span
downloads into, the kernel that fills a batch's planes from their raw upload,
and the call that checks the window after its batches and binds the output.
The span runs that kernel on each batch before the following members'
kernels. For example:

```yaml
- kind: normalize
  algorithm: weighted
  params: {device: cuda, pre_subtracted: true}
- kind: filter
  algorithm: zinger
  params: {device: cuda}
- kind: phase
  algorithm: paganin_filter
  params: {device: cuda, alpha: 0.06}
- kind: phase
  algorithm: negative_log
```

Each raw projection is uploaded once, in its source dtype, in a batch of
leased planes. A big-endian source, which HDF5 or TIFF input can supply, is
converted to native byte order on the host as it is staged, because CuPy has no
non-native dtypes. The Stage writes the normalized working dtype into a leased
working block, which the following kernels and negative log consume. The
rows the Stage after the span reads are downloaded once. The `flat_fields`
artifact stays the run-managed host calibration, and its selected maps are
uploaded once per window. Without a following CUDA kernel, the Stage runs as a
span of its own, which downloads the normalizer's whole write window. The
span's upload counts the raw projections and its download counts the
work-dtype output. Calibration upload is a separate cost.

Weighted normalization calls the CPU function through CuPy, on a batch and the window
over its projections. Each projection's position in the physical Theta range
is computed on the device from that window, as the same float64 division of
integers the host makes. The blended maps, subtraction and division are
float64 and rounded once to float32. A zero
gain takes the smallest nonzero gain magnitude of its projection. These are
correctly rounded IEEE operations, and the CUDA and CPU outputs were
bit-identical on the RTX A6000 where this was tested. The tests require
agreement within float32 tolerance. No batch synchronizes the host: weights,
blends and the zero-gain replacement stay on the device, and a projection whose
gain map is all zero is reported once the window's batches are done. The
float64 maps and intermediates of a batch are CuPy allocations, additional to
managed storage. `timing_source` is accepted, but neither path uses it: the
weights come from the projection's index in the physical Theta range.

### Beam-band normalization and BAC

CUDA beam-band normalization casts a raw batch to the working dtype on the
device. The bundle reads the measured shift and magnification for the batch
in one selection, using the dataset's acquisition indices. Missing slots
still fail. The same spline code computes the weights on the host for a
single CPU plane or an entire CUDA batch. The GPU leases two float64
accumulators and two float32 fields per plane for up to 64 rows at a time.
Calibration planes remain run artifacts. Generated edges use the same
physical window as the reader.

An enabled `phase.bac` with `device: cuda` can consume a CUDA projection
span. The span binds HoToPy's operator once to the window's published
`bac_hotopy_kernel`. Torch borrows the planes via DLPack and runs HoToPy on
the same CUDA stream in groups of up to four planes. Torch owns its complex
FFT intermediates and allocator cache separately from the CuPy pool. The
span counts nonfinite values on the device after writing each batch. Only
the counts return for the usual per-projection QC and failure checks.
Standalone HoToPy execution keeps its existing device and worker behavior.

In a streaming reconstruction that hands the projection span directly to a
fused CUDA stripe and Gridrec span, the corrected projections stay on the
device. The span telemetry then shows zero projection download bytes and zero
sinogram upload bytes. Other consumers receive the usual host output.

### Reading the next window

A TIFF stack is read by the run's worker processes, not by threads in the
coordinator, whose interpreter lock the span's kernel launches need: the
reader's Python work in coordinator threads had made each window's CUDA issue
several times slower. Each worker reads a share of the window's files with one
positioned read per file. When the read feeds a CUDA projection span, each
window's read Stage starts the next window's read before it waits for its
own, so the workers read window n + 1 while the coordinator issues window n's
span. One more raw window is held in shared memory, which the shared-memory
capacity check counts. See [windowed streaming](windowed-streaming.md) for
the sweeps that qualify and for errors.

On AAA588 rows 2400:2432, in Theta windows of 512 projections on 40 workers, a
window took 2.3 s with the coordinator threads and 1.25 s with the worker
processes, whose read takes 0.11 s from the page cache and 0.26 s from disk.
Read-ahead puts 95% of the next read inside the span, but the span is about
0.1 s slower while the workers read, with the same CUDA issue time: memory
traffic, not the interpreter lock. Per window it saves at most 2% from the
page cache (1.23 and 1.26 s against 1.25 s, in two sets of runs) and 11% from
disk (1.26 s against 1.41 s, the rows dropped from the page cache before each
run).

## Managed sinogram execution

The Vo dead, large, sorting and ordered-family stages and `stripe.fw` accept
`device: cuda`. Adjacent enabled CUDA stripe stages use a `CUDA_SINOGRAM` span; only
[stages that change nothing](api-pipeline.md#stages-that-change-nothing) may
stand between them. The coordinator
uploads each assigned detector row once, applies the authored sequence on
device, and downloads the corrected row. The same bounded-work declarations
used for the CPU path supply the logical work planes. Their CUDA leases are
sized for one all-angle row. Sorting, median filtering and interpolation can
also allocate native CuPy temporaries, about 12 rows' worth at the largest.
The span reports sinogram transfer bytes. GPU and CPU sorting may assign tied
ranks differently, and their floating-point reductions can differ. Validate
numerical and reconstructed image effects on the intended data.

`stripe.fw` defaults to CPU. Its CUDA path uses `gridrec_gpu.prep.fw` on
float32 rows with symmetric wavelet extension (`zero_pad: false`). The Stage
chooses the decomposition level from the original row. With `theta_mirror: true`
it reuses a single leased device canvas, reflects the angles, scales sigma by
the extended length ratio and keeps the original half, as on CPU. The engine's
own angle padding is disabled. Its wavelet coefficients and FFTs are temporary
device allocations. CUDA and PyWavelets use different floating-point operations,
so compare reconstruction differences on the intended scan.

The rows live in device row blocks leased from the storage backend. Two
blocks of two rows (one Gridrec slice pair) alternate, and a block is refilled
once its last row is finished; a window of one or two rows takes one block.
The blocks do not grow with the window, so a budget measured while the other
runner thread uses the device cannot hand the span a whole window. The budget
is the free device memory, counting CuPy's cached blocks and capped by CuPy's
pool limit (`CUPY_GPU_MEMORY_LIMIT`, in bytes or a percentage such as `40%`;
see below), less one row of margin and the largest temporary allocation
estimate among the stages in the span. Vo uses up to 12 rows, Fourier-wavelet
filtering estimates four times the size of its working row (including the
mirror extension if selected), and fused Gridrec counts the pair's Fourier
arrays and the cuFFT work area its plan does not hold yet (below). They run in
turn on the compute stream, so the pool returns one's temporaries before the
other allocates; the leases are already taken when the budget is read. When
it cannot hold the two blocks, blocks of one row hold what a kernel reads at
once: one row for stripe filtering alone, and two rows for a fused Gridrec pair.

Set the pool limit for CUDA runs under WSL, not only on a shared GPU. There
an allocation beyond the card does not fail: the driver moves device memory
into system memory, which stalled AAA588 windows for 50-700 s. Nothing frees
the pool's cached blocks between spans, so the limit is also what bounds
their fragmentation: at the limit CuPy frees its cached blocks, of any
stream, before it fails, and a run that needs more stops with
`OutOfMemoryError` instead of stalling. On the 48 GiB RTX A6000, Windows
showed spill once dedicated GPU memory reached about 50.5 GB, and dedicated
memory ran 1.0-1.4 GB above the pool's total; use
`CUPY_GPU_MEMORY_LIMIT=48000000000`.

Each row is gathered on the host into one of two page-locked staging rows
(`StorageBackend.cuda_host_workspace`) and copied on a non-blocking stream,
so the next rows cross PCIe while the current row computes. Downloads of
corrected rows use two more staging rows on the same stream. Each span owns
two staging threads, one for uploads and one for downloads. They only copy
between page-locked and host buffers (NumPy releases the GIL while copying),
queue copies and wait for events of work already queued, while the
coordinator keeps launching kernels. The kernels and their order are
unchanged, so the corrected rows are bitwise those of the previous per-row
loop. CuPy keeps the staging pages locked between windows;
the run context unlocks them on exit. Locking costs about 2 s per GB on WSL2,
once per run. Page-locked staging is outside managed storage, its allocation
events and the shared-memory capacity check: about 2 GB for a Vo span and 3 GB
for a fused span at 10,494 x 11,632. Each span logs its block plan and
page-locked bytes at `INFO`.

When `recon.gridrec_cuda` follows the CUDA stripe stages, the planner extends the
span through it; `center.manual` Stages between them only supply the center
artifact and run first, so they do not break it. The span reconstructs each
slice pair from the device rows: a device copy fills Gridrec's `(Theta, 2, X)`
band with the pair's input columns, and only the reconstructed planes return
to the host. Any other Stage between them, or a CPU stripe Stage, ends the span as
before; a Stage that changes nothing does not, so the span and its fused
reconstruction are the same as without it. The runner starts a window's
reconstruction phase (its background recon-and-write thread) at the first
Stage of such a span, so the next
window's gather overlaps the whole span. The gather's eight coordinator
threads (`distribute_npy_read`) slow the span: on 8-row AAA588 windows with
writes discarded, spans that overlap a gather took 9.75 s against 9.05 s
without one, and the Vo host loop 7.28 s against 6.92 s. A gather on the run's
worker processes was measured and not kept: it takes 0.8 s instead of 4.2 s
and leaves the Vo host loop at 6.87 s, but the span is as slow (9.83 s), and
its tasks would share the pool with the writer thread's slice writes, a
failure of either stopping the other. The next window's Vo no longer
overlaps this window's writer; instead the writer overlaps the next window's
span: the next span waits only for this window's reconstruction, and windows
are still written one at a time, in order. This keeps one more
reconstruction window in shared memory while it is written (8.7 GB for 16
slices of 11,632 columns), which the shared-memory capacity check counts. The
span reports the row upload as `sinogram_data` and the plane download as
`reconstruction_data`.

## CUDA Gridrec

With the optional CuPy-backed `gridrec_gpu` package installed, select
`recon.gridrec_cuda`. It needs version 0.13.0 or newer, whose plan owns its
cuFFT plans; with an older one the stage stops and names that version.
The stage inherits the Gridrec angle, center, filter, `lateral_pad` and
output-geometry contracts; see [reconstruction conventions](reconstruction-conventions.md#lateral-padding).
Its defaults select tensor gridding, a pruned inverse FFT and
`legacy_gain: true`. That setting reproduces the radial gain of stock
libtomo's gridrec, the build `environment-legacy.yml` installs. With
`legacy_gain: false` the engine deapodizes with the transform of the kernel it
actually uses, and the image has no radial gain. That matches the corrected
densq1 build that `environment.yml` installs. Compare with `recon.gridrec`
using the setting that matches the installed build. An empty `angular_ring`
sequence leaves the reconstruction uncorrected. To apply successive
angular-median radial corrections before host transfer:

```yaml
- kind: recon
  algorithm: gridrec_cuda
  params:
    mode: tensor
    ifft: pruned
    filter_name: butterworth
    filter_parameters: [0.2, 2]
    lateral_pad: 512
    angular_ring:
      - {binning: 4, radial_sigma: 30, angular_span_deg: 60}
      - {binning: 2, radial_sigma: 5, angular_span_deg: 60, precision: float32}
```

Outside a fused span, the coordinator gathers each slice pair's input rows
into a pair-sized contiguous host array and uploads them once, into a
`(Theta, 2, X)` projection-order band leased from the storage backend. A lone last row uses
the leading part of the same lease as a one-row band. The engine's
`pair_band_xy` copies each row's edge columns for `lateral_pad` as it fills
the Fourier sinogram. Neither the host nor the device holds a padded copy, and
a pad of 0 takes the same path. The rotation centers are shifted into the
padded columns, and the output keeps the unpadded frame. Gridrec writes each
pair into one of two sets of planes leased from the storage backend. Optional
masking and angular corrections operate on those planes before their single
download, which runs on a non-blocking stream into page-locked staging while
the next pair reconstructs into the other set; the host copies each pair into
the reconstruction buffer while the following pair computes. When both
operations are requested, the mask is restored after correction. Each pair
allocates the engine's gridded spectrum with the Fourier sinogram or, for the
pruned inverse, the frame's columns, whichever is larger, and more while a
new tensor plan builds its tile lists. The plan owns its cuFFT plans, which
share one work area as large as the largest plan's (`GridrecGPU.fft_bytes`;
on the RTX A6000 none up to a 16,384 grid with the pruned inverse and at
least 32 views and frame rows, 8 GiB at 32,768). It holds them from its first pair until it is released, so a span
reserves a new plan's work area once and a reused plan's not at all, since
that is already device memory in use. Before gridrec_gpu 0.13.0 they lived in
CuPy's per-thread plan cache, a set per reconstruction thread. With a run's
storage backend, the plan is the device artifact `gridrec_plan`
(`StorageBackend.cuda_artifact`), kept across windows and rebuilt only when
the angles, padded width, filter, filter parameters, `legacy_gain`, gridding
mode or inverse FFT change; the run context releases it on exit. The plan is
not read-only: it builds its tile lists and keeps its last grid on first use.
Nothing evicts it between windows, so its tile lists (about 1 GB at a 16,384
grid, 2 GB at 32,768) and its cuFFT work area stay allocated, and later spans
see them only as device memory in use. Reusing a plan does not change the
output bits. Angular corrections at `precision: float64`, the default, sample
their field with CuPy's float64 coordinates and weights. The run keeps each
coarse pixel's float64 angle for half the plane rows as the device artifact
`angular_ring_angles`, built when the stage sets up, before a fused span
measures its budget. That is 8 bytes per coarse pixel of half the rows, about
720 MB for an 11,632-column plane at binnings 8, 4, 2 and 1. It is rebuilt
when the plane shape, binnings, angular samples or precisions change.
`precision: float32` computes coordinates and weights in float32 and holds
nothing; on AAA588 the field moves by at most 2e-9. Each window logs its plan at `INFO` on standard error, which
keeps the runner's `--json-output` parseable: slices, columns, lateral pad,
views, the Fourier grid size (`pdim`), gridding mode, inverse FFT, gain and
whether the plan was
built or reused. The final
host buffer remains available to ordinary reconstruction writers. Tensor mode
requires tensor support in the installed GPU engine and device.

## Checkpoints and evidence

Keep residency/performance changes separate from changes to calibration,
filtering or other scientific semantics. Port existing experimental changes
in cohesive commits after inspecting their dependencies.

For an implementation handoff, use the commit message and accompanying user
update to record the change, relevant interface decisions, verification commands
and results, and remaining limitations. For GPU behavior or performance claims,
identify the tested commit, GPU and software environment, numerical reference,
elapsed time, peak memory and transfer measurements relevant to the claim.
Distinguish component timings from end-to-end timings and untested hardware
from tested hardware.

Use the smallest meaningful checks for the change, broadening them when shared
core behavior warrants it under the repository instructions. Establish
numerical behavior and managed ownership/lifecycle together; output similarity
alone does not demonstrate GPU residency. Documentation-only commits do not
require GPU runs.

Keep scan data, reconstructed images and run-specific benchmark artifacts out
of Git. Share their locations and concise results in the handoff. This page
records the collaboration agreement, not a second experiment log.
