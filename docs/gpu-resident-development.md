# CUDA execution and storage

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

Every member applies to a `(K, Y, X)` block with the result each plane would
have alone: the zinger median is 1 x 3 x 3, distortion and skew remap each
plane, float32 Paganin transforms four planes at a time, float64 Paganin
transforms each plane with the earlier transform pair, and negative log is a
point operation. Edge rows and columns are generated per plane. A float32
Paganin remainder of fewer than four planes is padded with zero planes, so
one cuFFT plan pair per canvas serves every batch and window. CuPy caches
the pair outside the batch budget.

The float64 path preserves the per-projection transform. Tests allow for
float32 rounding across cuFFT versions and hardware.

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

## Managed sinogram execution

The Vo dead, large, sorting and ordered-family stages accept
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

The backend leases up to two device blocks of two rows each. The
coordinator accounts for cached CuPy allocations, the pool limit and
temporary work when choosing block sizes. A block can be reused once its
last consumer has finished.

Each row is gathered on the host into one of two page-locked staging rows
(`StorageBackend.cuda_host_workspace`) and copied on a non-blocking stream,
so the next rows cross PCIe while the current row computes. Downloads of
corrected rows use two more staging rows on the same stream. Each span owns
two staging threads, one for uploads and one for downloads. They only copy
between page-locked and host buffers (NumPy releases the GIL while copying),
queue copies and wait for events of work already queued, while the
coordinator keeps launching kernels. The run context releases cached pinned pages on exit.
The shared-memory estimate excludes page-locked staging. Each span logs
its device block plan and page-locked bytes at `INFO`.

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
