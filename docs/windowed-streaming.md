# Windowed streaming contract

Windowing is runner/machine configuration, not candidate configuration. Use
`--window-rows`, `--window-theta`, and `--window-columns` on
the runner CLI, or pass `WindowConfig` to `run_reconstruction()`. Omitting all
three size limits produces one full-selection window through the same driver.

Programmatic callers may pass an already resolved `source_window=TomoWindow`
to `run_reconstruction` or either streaming planner. That window supplies the
selection, sampling, and realized padding instead of the read Stage's scalar
bounds; the planner combines its padding with the Stage context
requirements. Experiment execution passes each fidelity window's
`with_pad(["Y"])` extent, preserving the historical reconstructed halo rows
and the evaluator's interior slice offsets. Fidelity identities and records
retain the original canonical window document.
`validate_pipeline` can plan from that window without an acquisition dataset,
so experiment dry-runs keep their existing metadata-only preflight behavior.

`resolve_streaming_segments` groups adjacent Stages by iteration direction.
`StageContract.window_axes` declares allowed directions;
`required_window_axis` fixes the direction and `preferred_window_axis` supplies
a preference. Otherwise the planner uses `WindowConfig.axis` (CLI
`--window-axis`, default `Y`) when allowed, or another allowed direction that
does not split a required full axis. Required/preferred directions must be
among the Stage's allowed axes and cannot contradict `requires_full_axes`.
These directions describe source windows, independently of buffer layout.

No Stage in the package sets a preferred or required window direction. Thus
read → normalize → slope Paganin (or BAC) → stripe → recon runs as one Y sweep
by default, with no direction-change intermediate. Select `--window-axis Theta`
to start along Theta; Stages that require complete projection angles still
return to Y. Theta windows contain the complete selected detector height and
width plus the phase filter's source context.

`phase.paganin_filter`, `phase.paganin` and `phase.paganin_phase_absorption`
accept a positive, finite `pad_decay_lengths` in their Stage parameters.
The default is 4. For example, `params: {alpha: 1, pad_decay_lengths: 3.5}`
requests 3.5 decay lengths on each side of Y and X. For alpha or slope,
the Stage rounds the requested distance up to whole pixels per side,
then rounds the full padded length up with `next_fast_len`. Any odd extra
sample goes after the window. There is no geometric minimum.

BAC uses three decay lengths. Multimaterial supplies neither alpha nor
slope and keeps the geometric Fresnel count. Both retain FFT rounding.

A row selection is an output region of interest, so its context includes
neighboring detector rows. Emitted windows retain requested
Y/X padding. Reads copy the nearest detector row and column outside the scan,
including corners. Finite padding can change phase results near window
boundaries compared with a full-height transform. Internal numerical FFT
padding remains separate.


BAC checks the completed held window before downstream processing. A
non-finite result raises `BACNonFiniteError` with the affected source projection
and acquisition indices; no output pixels are replaced. The `bac_qc` artifact
contains counts for every projection in that window. The runner writes
`bac_qc.json` under the explicit output directory (beside volume-file outputs).
On failure it marks the report incomplete and includes the failing window's
counts; later windows have not run. Without an output destination the same QC
is available as `error.qc`. Borrowed-array callers that omit source geometry
receive explicitly labelled buffer ordinals, not inferred source coordinates.
The standalone [`filter.zinger` Stage](filtering-conventions.md#projection-zinger-replacement)
applies the chosen B10 3×3 median-ratio rule after normalization and before
BAC. It needs one real source pixel on each side of Y and X, resolved by the
canonical window model, and no neighbouring projections. BAC's existing
`clip_input` option retains its AAA523 behavior.

In a bounded run, the default Theta batch equals `rows` / `--window-rows`;
`theta` / `--window-theta` overrides it. When only columns are bounded, the
default Theta batch equals the selected detector height. Every batch is capped
by the available projection samples. Matching row and projection batch sizes
gives similar input-buffer sizes when the selected Y and Theta extents are
similar, and lets multiple projections share dispatch overhead. Window sizes
count samples, including when the read selection strides through projection indices.

For B10 slab and full runs, select Theta-first windows so reading and
normalization can share BAC's Theta segment. This avoids a separate full-height
normalized intermediate produced by Y-first execution. For example:

```sh
lftomo-run pipeline.yaml scan.yaml --output recon/ \
  --window-axis Theta --window-rows 16 \
  --intermediate-root /scratch/lftomo
```

The pointwise negative-log and beta-scale Stages also support X windows.
Whole-selection execution needs no direction transitions or intermediate files.
It uses the same real phase context as the Theta plan. The lower-level
`resolve_streaming_plan` remains an explicit single-direction API for existing
callers; it does not segment a run.

Two quantities remain separate in the resolved plan:

1. Each Stage declares an algorithm requirement with
   `StageContract.required_pad`. `PaganinPadRequirement` owns the Fresnel and
   alpha/slope decay calculation; `BacPadRequirement` owns BAC's decay count.
   Both request Y and X context, rounding the extent that the Stage writes
   plus its required context. Multimaterial uses the geometry-only Paganin
   request, multiplied by its retrieval passes. Bilateral filtering uses its
   kernel radius, and movement uses
   the ceiling of its maximum displacement. Detector distortion requests X
   context only: on each side, the ceiling of the largest displacement of any
   physical detector column toward that side, plus two columns of cubic
   support. Requirements use semantic
   `DataShape` values; `fixed` is symmetric unless `fixed_after` is supplied.
2. `WindowConfig.rows`, `theta`, and `columns` select core samples per window
   along their respective axes.

Before and after requirements compose independently by componentwise addition
through the streaming segment.
For example, filters requiring two and three Y rows require five rows when
chained; `max(2, 3)` is insufficient because the second filter consumes the
first filter's neighborhood-dependent output. The requested padding stored on
`TomoDataSet` is the componentwise maximum of each composed side and the
padding on a supplied source window. Emitted windows retain the requested
padding. The read fills Y rows and X columns outside the scan from the nearest
edge, filling Y before X; the resolver does not calculate or carry a
second "effective" value. The dataset's serialized document in
`recon_run.yaml` records the selection, sampling stride, window schedule, and
padding request as the single replayable streaming geometry for each segment.
Downstream halo coverage propagates backward: an earlier segment materializes
the complete source interval needed by the next segment, including real
neighbors outside the requested output selection. Those physical neighbors
must exist in the intermediate; only samples outside the detector are generated
when reading it. Parity comparisons must use the same resulting phase extent.

Source-context padding and generated output padding are distinct. Source
padding is carried as `TomoWindow.pad_before` / `pad_after`. Emitted windows
retain Y/X padding outside the scan; `full_window()` and `from_bounds()` still
describe only physical source coverage. The fused affine stage's
`pad_x` creates a wider published canvas instead; `with_output_padding()`
derives that canvas without pretending it can read pixels outside the source.

`TomoDataSet` is itself the reiterable window plan. Its global `pos`/`shape`
own the selected source bounds, `step` owns the directional window schedule, and
`sample_step` owns sampling within each emitted `TomoWindow`. There is no
parallel selection window or adapter iterator. Every iteration populates
`window.with_pad()` from the physical source or preceding intermediate, copies
the nearest edge into Y rows and X columns outside the scan, and runs the normal managed
Pipeline. TIFF
names use global detector Y; HDF5 and Neuroglancer writers place each interior
block at its output-row offset. Shared storage reserves the largest planned
window capacity and reuses the same named physical roles, so edge-window sizes
do not make memory grow with the window count when buffer reuse is enabled.
Fragment allocation plans include the bounded intermediate input. The runner
replays the segment allocation schedules, accounting for the largest
reservation of each shared role and reuse between windows and sweeps, before
starting the shared-memory manager. Disabling reuse counts each window's
allocations separately, including automatic-center prepasses.

At a direction change, the preceding sweep writes its complete output to an
NPY intermediate through `FileBackedNPArray`. `PipelineRunContext` owns these
files and their mappings; the next sweep copies only its current padded window
into managed shared storage. Both directions use positioned byte runs, not the
mapping: `lftomo.util.io.distribute_npy_write` publishes each window, starts
writeback of its pages and drops the previous window's, and
`distribute_npy_read` gathers each window and drops the runs it read. While a
window computes, the runner asks the kernel to read the next window's runs
(`advise_runs`). A selection that is not one run per projection falls back to
the mapped copy. Through the mapping, a strided window of a large intermediate
faults in one page at a time, and written pages stay dirty in the run's memory
cgroup.

In the final segment of a windowed run, a window's reconstruction and writers
run in a thread while the next window gathers and filters its sinograms. The
next reconstruction waits for the previous one, so at most one extra sinogram
window is live. When the reconstruction phase starts at a CUDA span that
reconstructs on the device, the next window has only its gather left, so the
writers of a window overlap the next window's span instead: the next
reconstruction waits only for this window's reconstruction, and windows are
still written one at a time, in order. One more reconstruction window is then
live while it is written. The shared-memory capacity check replays both
overlaps. The next window allocates while the previous one holds its
reconstruction input, its reconstruction and its per-window artifacts, which
the runner retires only after the next window's gather and filters; after a
fused span, one more window holds its reconstruction while it is written. The
two threads race, and the winner can change from window to window, so the
check follows every order of the two threads' allocations and retirements in
each window and takes the largest peak; orders that leave the same buffers
are followed once. A segment that publishes an intermediate does not overlap
reconstructions.

Preflight checks persistent artifacts in window order, including any center
prepass. Equal filter signatures need one buffer across windows. A shorter last
window can change the filter and require space for both versions during the
handoff. The checked peak can still exceed `measured_shared_memory_bytes`
because the check covers the largest allowed overlap and reserves each role
at its largest planned size. A run that would fit with a favorable thread
order can therefore fail the capacity check.

Every multi-window TIFF or HDF5 source sweep reads one window ahead on the run's
worker processes, including CPU sweeps and sweeps that reconstruct. An
automatic-center prepass takes the prefetched window. The main pass reuses
its rows and alone releases projections for the next window.

When the sweep keeps raw rows and the padded extent stays the same, the
workers move the overlap within each released projection and read just the
fresh rows. CPU normalization releases all projections when it finishes.
CUDA releases a batch after its completion event and any download, while
later batches may still be using the same raw buffer. The retention pin
protects that buffer from the reconstruction thread. With buffer reuse
disabled, the workers take the overlap from the previous allocation instead.

With no retained rows or a change of extent (including a short final
window), the current read starts a full read into a second raw buffer
before waiting for its own workers. The shared-memory check includes that
allocation in the coordinator's possible orders with reconstruction. If the
run fits only without the second buffer, the runner logs the fallback and
keeps reading ahead on transitions that reuse retained rows.

An error reading the next window surfaces in its own read Stage. If the
current window fails, the runner cancels queued shares and drains running
ones before releasing their buffers. Reads share the process pool with CPU
Stages. A task's `worker_timeout_seconds` deadline includes time spent
waiting behind other queued work.

Each HDF5 worker opens the source read-only for its share of projections.
Contiguous, uncompressed data in projection order goes straight to shared
storage. For other layouts or compressed data, workers divide the existing
32-projection scratch allowance. The consuming Stage checks calibration
and adds any seeded noise to newly read rows once, then repeats the noisy
edge samples into generated padding.

For full-width projection-order Y sweeps, the HDF5 reader sizes its data
sieve from the physical strip in one projection. Generated detector edges
do not contribute. On contiguous, uncompressed input with file-range advice,
the reader releases consumed pages and asks the filesystem to cache the next
window's strip during processing. It uses the next planned window, skips rows
that will be reused in shared memory, and includes the forward bytes HDF5
can read into its sieve. A short final window can require a full fresh strip.
The sweep joins the advice thread before issuing the next strip's advice
and on exit. These hints use reclaimable filesystem cache alongside the
managed read-ahead buffer.
Theta sweeps retain their frame-based advice.

`TomoWindow.packed_index` translates global source
coordinates into stored sample positions. Acquisition angles and indices stay
on the canonical datasets, including strided or missing projections. All
segments share the same run-owned process executor.

`WindowConfig.intermediate_root` / `--intermediate-root` selects the filesystem
location (system temporary storage by default). Each run, candidate, and rerun
creates a fresh unique subdirectory. Existing files are never overwritten or
used as implicit restart inputs. By default the context removes its directory
on success or failure. The shared-memory manager also removes non-retained
directories when the owner exits abruptly, including SIGKILL, through the same
owner-exit watch that reclaims shared memory. `retain_intermediates=True` /
`--retain-intermediates` keeps files after normal or abrupt exit; files from a
failed run may be incomplete and are not resumable.

Before each candidate starts, the run log reports the resolved root, each
boundary's estimated file bytes, and their coexisting peak. All boundary files
remain on disk until that candidate exits, so this peak is their sum, including
NPY headers and excluding filesystem overhead. Free space is sampled at that
point, including the effect of any retained earlier candidates. When the root
is on the `/dev/shm` filesystem (the nearest existing directory has the same
device), the files take the tmpfs that also holds the shared buffers, so the
shared-memory capacity check adds them, and the files earlier candidates
retain, to its peak and refuses a run that does not fit. Otherwise,
insufficient space produces only an advisory warning; it does not refuse the
run. Select a root with enough capacity for the reported files. The
`intermediate_storage` record in the resolved plan, result artifacts, and
`recon_run.yaml` preserves these estimates and the sampled available bytes.

The result artifacts and the [run record](library.md#run-record) start entry hold a
`shared_memory_check` object with the bytes the shared-memory capacity check
counted for that candidate: `planned`, the replayed shared buffers;
`overlap`, what overlapping windows and read-ahead keep live beyond them;
`intermediate`, the intermediate files counted on `/dev/shm`, including those
earlier candidates retain; `total`, their sum, which is the peak the check
compared with the free `/dev/shm` space; and `intermediate_on_shm`, true when
the run has intermediate files and their root is on the `/dev/shm` filesystem.

Successful `recon_run.yaml` manifests also record segment geometry,
intermediate paths, completion, layout, dtype, domain, and retention policy.

Direction boundaries currently require unchanged source geometry and no
window-specific artifacts consumed across the boundary. Plans that would
cross such a boundary fail in preflight. Geometry-changing Stages and center
finding still work within one segment; automatic centers after phase retrieval
replay from that segment's processed intermediate. `phase.multimaterial` keeps
its existing internal mixed-axis execution and is not decomposed into sweeps.
Its internal reconstruction requires the complete selected Theta axis, so the
planner keeps it in a Y sweep even when the default direction is Theta.

Automatic center finding uses the **replay** policy. For each window, the
driver first executes the actual read-through-center processed prefix in its
own managed buffers, detaches the center artifacts, retires those buffers, and
then replays the prefix for the main reconstruction while replacing the center
Stage with the saved artifact. It never runs center finding on raw input.
Manual centers remain ordinary metadata Stages and need no pre-pass.

A Stage may declare `requires_full_axes=("Y", ...)`. The planner chooses a
compatible direction or fails before allocation with the Stage and axis named.
Whole-volume mode remains valid.

FFT-extent-sensitive Stages warn only when the plan partitions a declared
sensitive axis. Phase stages in Y windows use fixed window and padding parity: first
`examples/b10_recon_current.py`, and then a frozen Tier-2 producer reference
when that producer used the same extent. Windowed-vs-whole FFT equivalence is
not claimed for that plan. Reference `metadata.yaml` should record window sizes, composed
and requested padding, and the global source/core interval that produced each
comparison.
