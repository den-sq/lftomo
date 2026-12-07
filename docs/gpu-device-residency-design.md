# Device residency across stages: design note

Status: proposal for the `experiment/gpu-resident` integrator and branch owner,
revised after a code-accuracy review and an implementation-feasibility review.
It does not change the [collaboration agreement](gpu-resident-development.md)
or [AGENTS.md](../AGENTS.md); every new public name needs owner approval.
Measurements: AAA588 (RTX A6000 48 GB, 48 CPU threads, 141 GB RAM, WSL2
virtual disk; 10,494 angles x 4,284 rows x 11,632 columns, uint16).

## Problem

A CUDA span (`CUDA_PROJECTION`, or `CUDA_SINOGRAM`, which admits only
consecutive CUDA Vo stages) leases device memory for one projection or one
all-angle row and downloads every plane with a blocking copy
(execution.py `run_cuda_sinogram_segment`, `run_cuda_projection_segment`).
`CudaBuffer` is constructed only by `StorageBackend.cuda_workspace`; no
stage-to-stage handoff can be a device buffer. `recon.gridrec_cuda` is a
sequential stage with its own leases that re-uploads sinograms from host.
A Theta-first run joins its projection and sinogram phases through a
direction-change `FileBackedNPArray`. The runner already overlaps each
window's recon + write (background thread) with the next window's prefix.

AAA588, rows 2000-2031 (32 rows), same scientific chain (weighted normalize,
zinger, detector distortion, Paganin, negative log, Vo dead/large/sort,
Gridrec with 2 x 4096 lateral pad and four-scale angular ring correction):

| Configuration | Wall time |
| --- | --- |
| Theta-first, 4 workers (default), Theta batch 128, CPU normalize, disk intermediates (22 + 44 + 16 GB) | 1189 s |
| + 40 workers, Theta batch 512, 16 writer processes | 731 s |
| + CUDA `normalize.weighted` opening the projection span (contract allows Theta windows), single 15.6 GB intermediate on tmpfs | 238 s |

The last configuration is bit-identical to the second. Its time is now
dominated by the per-row Vo loop and per-pair Gridrec loop (~3.4 s per row
together), not by transfers. Y-first windows are not an option at this size:
with a 16-row bound each window reads 16 + 56 + 2 = 74 rows, ~4.8 TB of TIFF
reads for the volume.

## Goal

Keep data on the device between the upload of raw projections and the
download of reconstructed slices when the plan fits; otherwise stage in host
RAM; use disk intermediates only as the last tier. Both strategies still pay
some overhead (halo rows, or one extra PCIe round trip), quantified below.

Non-goals: whole-volume residency; a second runner or device-state registry;
changes to scientific semantics.

## Required elements

### 1. Device buffers as managed handoffs

- `StorageBackend` allocates device `ManagedBuffer`s for planned handoffs;
  `TypedBuffer` carries the location so execution reads it from the buffer.
- A new planner input: a VRAM budget. (There is no `/dev/shm` budget today:
  windows come from `WindowConfig`, and the shared-memory capacity check only
  refuses a run that does not fit.) The estimate must include the CUDA context,
  the WDDM reservation on WSL2, the cuFFT plan cache, pool fragmentation, halos,
  double buffers and external workspaces (below).
- A device buffer reaching a host-only stage is a planning error; staging is
  explicit in the plan.
- The same accounting is needed for host tmpfs. With `--intermediate-root`
  on `/dev/shm`, the intermediate shares the tmpfs with the run's
  `SharedNPArray` working buffers, but the intermediate-storage report counts
  only the intermediate. AAA588, 112 rows: a 54.7 GB intermediate plus ~42 GB
  of working buffers exceeded the 71 GB `/dev/shm` and the run died with
  SIGBUS part-way through the projection phase (the report had said 54.7 GB
  peak).
  The shared-memory capacity check now adds an intermediate on that tmpfs,
  and the windows the final sweep overlaps, to its peak and refuses such a run
  before it starts. Page-locked staging and device memory are left to the
  location-aware schedule of decision 5.

### 2. Device-in/device-out kernels and cross-kind fusion

- Stages declare device kernels per layout: projection (`cuda_kernel(state)`
  exists), sinogram (`run_sinogram(device_row, state)` exists for Vo), and a
  reconstruction kernel for `recon.gridrec_cuda`. The engine already accepts a
  device `(Theta, 2, X)` band (`GridrecGPU.pair_band_xy`); only the stage's
  host upload has to change.
- Artifact-only stages must not touch the working array: `center.manual`
  currently calls `np.asarray(state.working_array)` (center.py), which raises
  on a `CudaBuffer`.
- Fusing Vo -> `center.manual` -> Gridrec crosses the runner's recon split
  and loses its recon/write-versus-next-window overlap; the fused span must
  provide equivalent overlap (writer pool, element 5).
- Kernels check the dtype of the plane they receive, not
  `state.working_array.dtype` at bind time (done in the working tree for skew
  and distortion; zinger and Paganin check nothing).

### 3. The axis change: two strategies

Projection stages need all rows of a Theta batch; Vo and Gridrec need all
angles of a row block. The halo `H` comes from the declared pads (window-model
Rule 1), not a constant: for AAA588 Paganin needs `max(Fresnel, alpha term)` =
55 rows, rounded up by `next_fast_len` and split across both sides, plus one
row per side for the zinger; ~29-30 rows per side for any alpha up to ~58.

**A. Device-resident row blocks (large GPUs).** One `TomoWindow` per block of
`B` output rows; Theta batches iterate over it as `DataRange`s.

1. Upload raw uint16 rows `B + 2H` of each Theta batch; generate edge rows on
   the device (Rule 2, including the zinger refill).
2. Run the projection span per batch into a device buffer kept as
   `(Theta, B, X)` (no transpose: Vo makes its own per-row `(X, Theta)` copy
   and Gridrec reads `(Theta, rows, X)` bands).
3. Run Vo per row with persistent workspaces, then Gridrec pairs and ring
   correction from the same buffer; download reconstructed planes.

Budget per AAA588 row: 488 MB resident. Gridrec at the padded width 19,824
uses a 32,768 Fourier grid: ~15 GB per pair in flight (8.6 GB spectrum,
2.75 GB filled sinogram, ~2 GB tile lists, plan-cache workspace, 1.1 GB output
planes) and 8-10 GB transient while building tile lists. Vo needs ~4 GB per
row (transposed copy, int64 argsort output, index and work planes, thrust
scratch). Realistic `B` on 48 GB is about 30-40. Reads and projection compute
scale with `(B + 2H) / B`: ~2.2x at `B` = 48, ~2.5x at 40.

**B. Host RAM slab (smaller GPUs).** Keep two phases; replace the file
intermediate with a pageable `/dev/shm` slab of `R` rows plus a pinned staging
ring of two blocks:

1. the projection span writes its rows into the slab;
2. the sinogram phase copies row blocks through the pinned ring to the device
   with asynchronous copies on a non-blocking stream, double-buffered.

Use a block-major slab layout `(R/b, Theta, b, X)` so each block is one
contiguous copy (`ndarray.set` from a strided view makes a pageable copy;
alternatively `memcpy2DAsync`). Full-slab pinning is unrealistic on WSL2
(NVIDIA lists limited pinned memory as a WSL2 limitation) and would starve the
page cache that TIFF reads and writers use; probe `cudaHostRegister` on the
shm mapping at startup and use it only if it works, registered once per run.
Overheads: `(R + 2H) / R` re-read per slab (~1.24x at `R` = 250) and one
488 MB download + upload per row (~50 ms per row round trip on PCIe).

A 16 GB GPU cannot hold Gridrec at grid 32,768 under either strategy; a
lateral pad of at most 2,376 columns keeps the grid at 16,384 (2.1 GB
spectrum).

**Selection rule.** Cost-based, with a manual override:
`(B + 2H) / B x (measured read + projection time per row)` against
`R`-slab overhead plus PCIe time; choose A, else B if the slab fits RAM, else
the file intermediate. For AAA588 B currently wins even on the A6000 while RAM
holds the slab. Report the choice, `B`, `R`, `H` and budgets in the run summary
and `--json-output`. Tmpfs (`--intermediate-root /dev/shm/...`) is the
zero-code version of B and produced the 238 s row above.

### 4. Device-resident artifacts across windows

Today: Paganin and distortion host artifacts are built once per segment and
re-uploaded per span call (per window); calibration maps are uploaded once per
window; the Gridrec plan is rebuilt per window (~5 s and ~7 GB transient at
this width, and building it calls `free_all_blocks()` on the default pool).
`run_artifact` builds arrays of a given shape and dtype, so a `GridrecGPU` plan
needs either a stage-local cache keyed by a signature (angles, padded width,
filter and parameters, `legacy_gain`, mode, ifft) or a new artifact kind with
eviction under the VRAM budget. The CUDA sinogram span now keeps the plan,
with its cuFFT plans, across windows as a device artifact on the storage
backend (decision 5).

### 5. Loops, batching and asynchrony

- Gridrec: the engine launches at most two pairs at once (`pair2_xy`, mode
  `tiles` only; `tensor` is the lftomo default), so batching pairs is limited.
  The wins are plan reuse, reused output planes, asynchronous downloads and
  removing host syncs.
- Vo: CuPy `argsort` along an axis is a thrust merge sort with int64 indices;
  batching rows does not speed it and grows memory per row. Use a per-row loop
  with persistent workspaces, or a CUB segmented radix sort with int32 indices
  (RawModule); remove data-dependent host syncs (`if not bad.size`,
  `flatnonzero` sizes).
- Streams: use non-blocking streams (the legacy null stream serialises
  everything); CuPy's memory pool is per stream, so preallocate double buffers
  and order frees with events; `plane.get(out=pageable)` is synchronous, so
  issue copies first or use a copy thread; CuPy's pinned pool keeps blocks
  until `free_all_blocks()`, which the run context's retirement must call.
- Writer pool fed from pinned download buffers, so the filesystem cannot stall
  the device. (Measured: 0.7 s per 541 MB slice alone; ~10 s inside a run that
  also read a disk intermediate; 0.36 s with the intermediate on tmpfs.)
- One coordinator owns the device; CPU parallelism goes to reading, decoding
  and writing.

## Recovery

Disk intermediates are not restart points today: each run gets a fresh
directory removed on exit, and retention does not enable reuse
(storage.py). lftomo-gpu has no slab-level chunk runner; resume exists only as
`ResumePolicy` / `PersistedExperimentRunner` per trial. Options: treat each
slab's Y range as a trial, or add a slab completion record (an interface to
approve). A slab counts as complete only after the writer pool has flushed and
renamed its files.

## Window model

One `TomoWindow` per device block or host slab. The host slab replaces the
direction-change file and should reuse its existing `packed_index` call sites
(Rule 3 permits no new ones without approval). Paganin output depends on block
extent, so A, B and the current path agree within float32 tolerance, not
bitwise; record the block size.

## Interfaces and decisions for the owner

1. Device `ManagedBuffer` allocation and location on `TypedBuffer` (names,
   lifetime, retirement by `PipelineRunContext`).
2. Device-kernel declarations on `StageContract`; the reconstruction kernel
   signature; artifact-only stages not touching data.
3. Planner VRAM budget input, strategy selection (cost-based default vs a
   GPU-size rule) and the segment kind for a fused span.
4. Host slab backend: full-slab pinning vs pinned ring; `cudaHostRegister` on
   shm; taking over the `packed_index` sites.
5. Gridrec plan: stage-local cache vs managed device artifact; eviction.
   Interim (owner, 2026-12-03): the plan stays a device artifact on the
   storage backend (`StorageBackend.cuda_artifact`, key `gridrec_plan`),
   reused while its signature holds, released when the run context exits and
   never evicted. CuPy's implicit per-thread cuFFT plan cache was unmanaged
   device memory beside it: each reconstruction thread kept its own plans and
   work areas (14.4 GB per thread at grid 32,768 on AAA588; with the last
   window's writer thread still alive the pool reached 54-59 GB on the 48 GiB
   A6000). Since gridrec_gpu 0.13.0 the plan owns its cuFFT plans and one
   shared work area (8 GiB there), so they are inside the artifact and share
   its lifecycle (owner, 2026-12-07). For the moment a pool limit
   (`CUPY_GPU_MEMORY_LIMIT`, 48e9 bytes on that A6000 under WSL; see
   [GPU-resident development](gpu-resident-development.md#managed-sinogram-execution))
   in the run environment guards against silent spill; CuPy frees cached
   blocks at the limit, so it also bounds the pool's fragmentation, which
   nothing else frees between spans. CUDA Paganin's cuFFT plans
   (`cupyx.scipy.fft`) still sit in CuPy's cache of the thread that runs it:
   one plan pair per canvas for the run, outside any artifact. Longer
   term: a managed device artifact in a location-aware allocation schedule
   (shared memory, page-locked host memory, device) that reports a peak per
   location, so the plan, the CUDA spans' row blocks and Gridrec buffers, and
   page-locked staging are planned with interfaces 1 and 3 rather than sized
   only at run time.
6. Resume granularity and mechanism.
7. Tolerance policy across strategies and versus the CPU path (Vo sort ties
   differ between CPU and GPU; compare those steps with the current CUDA path).
8. Lateral pad versus Fourier grid size for 16 GB GPUs.

## Incremental plan

Each step keeps CPU defaults and scientific output unchanged.

1. Gridrec plan reuse across windows; Vo and Gridrec loop fixes (persistent
   workspaces, sync removal, reused output planes, asynchronous downloads).
   Targets the measured bottleneck; needs only leases plus interface 5.
2. Writer pool and slab recovery (interfaces 6), before any step that removes
   files from the disk.
3. Host slab strategy B with the pinned ring (interface 4).
4. Fusion of Vo -> `center.manual` -> Gridrec with overlap preserved
   (interfaces 2, 3).
5. Device row blocks, strategy A, with the selection rule (interfaces 1, 3).

Evidence per step (agreement, "Checkpoints and evidence"): equality with the
current CUDA path (bitwise where deterministic, float32 tolerance otherwise);
allocation traces through the handoff; transfer bytes; peak VRAM; component
and end-to-end elapsed times on the stated hardware.

## Appendix: AAA588 measurements

Coordinator wall time per instrumented call, rows 2000-2031.

| Component | 4 workers, batch 128 | 40 workers, batch 512, 16 writers | + CUDA normalize in span, tmpfs intermediate |
| --- | --- | --- | --- |
| total | 1189 s | 731 s | 238 s |
| `write.tiff_slices` (32 slices) | 221 s | 318 s | 11.5 s |
| `normalize.weighted` | ~126 s | 125 s | inside the projection span |
| Gridrec + 4-scale angular ring (2 windows) | 53 s | 52 s | 57 s |
| Vo sinogram spans (2 windows) | 42 s | 45 s | 51 s |
| projection spans | 39 s (82 calls) | 42 s (21 calls) | 77 s (21 calls, incl. normalize) |
| `read.tiff_stack` | 38 s | 23 s | 39 s |
| remainder (handoffs, transposes, setup) | 669 s | 126 s | 3 s |

Caveats: the remainder row is total minus instrumented top-level calls; window
n's write overlaps window n+1's gather and Vo, so component times are not
strictly additive. Span times include transfers and host gathers, so they are
upper bounds on device compute.

Extrapolation for the 4284-row volume with the third configuration: tmpfs
(71 GB) allows ~120-row slabs; ~1.3 s per row-equivalent for read and
projection work (including the halo) and ~3.8 s per row for Vo, Gridrec, ring
correction and writing give about 7 h, most of it in the Vo and Gridrec loops
(incremental step 1).
