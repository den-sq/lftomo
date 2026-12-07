# TIFF read Stage benchmark

Issue #23 compares lftomo's current `read_window` / `byteread_helper` path with
the per-file dispatch used by `recon_minimal.distribute_read`.

## Tier-2 result

The benchmark used the mounted `striping_tiff` Tier-2 dataset, four explicitly
named projections (`proj_00000.tif` through `proj_00003.tif`), four full-width
rows at detector Y=1400, four reader threads, and five alternating runs. The
first run was discarded. Both readers produced identical `uint16` projection-
ordered arrays.

| Implementation | Median time |
| --- | ---: |
| `read_window` / `byteread_helper` | 1.599 s |
| `recon_minimal.distribute_read` strategy | 0.365 s |

The per-file strategy was 77% faster in this bounded comparison, well beyond
the project's 10% canonical-selection threshold. `read.tiff_stack` therefore
inspects TIFF metadata once, reads each projection's rows with one positioned
read per file, and supports bounded Y windows so large Tier-2 scans do not
require full-frame buffers. The run's worker processes read shares of a
window's files (see [the pipeline API](api-pipeline.md#run-scoped-dispatch)).

The Stage's earlier reads, `lftomo.util.io.distribute_tiff_read` and
`distribute_tiff_sinogram_read`, remain public for callers outside a run. They
read on up to `cpu_count() * 2` threads of the calling process, one `readinto`
per file or per row. Each call releases the interpreter lock only for the
system call itself, so the Python work around many small reads contends for
it: beside GPU work in the same process those threads starve the thread that
issues CUDA kernels. On AAA588 (512-projection windows with column padding,
about 46,000 calls per window) a window took 2.33 s with them against 1.25 s
with the worker-process read, and their read took 1.18 s where one process
reading the files in order took 0.56 s. Inside a run, use `read.tiff_stack`.

For sinogram-order working storage, the same read places each source row
directly at its strided destination in the manager-issued buffer.
The former contiguous projection read followed by a full-volume transpose copy
is no longer part of the Stage path, structurally eliminating that second
full-volume buffer. The removed strategy remains reproducible as the
`transition` arm of `benchmarks/order_layout.py`, alongside the `strided` arm,
so throughput and peak-memory comparisons can still be rerun without retaining
the transition in production. The producer-era
`sinogram_chunk_size`/`chunk_overlap` keys remain accepted as inert provenance
when loading older canonical configurations; window sizing belongs to the
runner-level streaming driver.

The benchmark intentionally names a tiny fixed subset rather than enumerating
all 77,000 projection paths. This keeps the check safe for WSL-mounted storage
while exercising the real Tier-2 file layout and filesystem.
