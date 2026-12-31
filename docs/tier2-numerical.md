# Tier-2 numerical regression policy

For each reproducible dataset and producer, Tier-2 loads the expanded
`reference/<producer>/pipeline.yaml` beside the frozen TIFFs. It checks the
dataset and producer against the archive metadata and the dataset against
`scan.yaml`. A missing or mismatched recipe stops the comparison. There is no
fallback from an R2.54 TIFF scan to the HDF5 pipeline.

The archive adapter translates historical input and layout settings before
current Stage validation. It preserves the archived processing order and
parameters, supplying omitted producer defaults such as the AAA523 BAC input
clipping and the AAA592 nonpositive BAC output floor. The archived writer
and `output_path` never control the destination. A temporary TIFF writer
produces the unified slices. The optional `generated_output_dir` argument
to `run_reference_archive` keeps copies as `unified_XXXXX.tif` outside the
archive and refuses to replace existing files.

The runner keeps the stock TomoPy runtime described by
`environment-legacy.yml`. The current `environment.yml` selects the corrected
gridrec fork and changes reconstruction values, so it is not the runtime for
these frozen producer comparisons. Both environments use a TomoPy version
compatible with NumPy 2.

The `legacy_gridrec` pytest marker gates the six stored producer comparisons
on the native build recorded in the active interpreter's `conda-meta`. The
`gridrec_fixed` marker gates the edge and spatial-gain regressions on the
`densq1` build. Both groups skip if that native record is unavailable; ordinary
tests still run. The actual B10 `b10_recon_current` oracle and frozen-output
acceptance mode also require the legacy environment. Its unit tests use injected
reconstructors and remain available in both environments.

Each reconstruction's `recon_run.yaml` records `runtime.libtomo.version`
and `runtime.libtomo.build` (or `libtomo: null` when unknown). Experiment
environment identities retain that same native identity, so corrected and stock
builds cannot share a numerical comparison identity merely because both report
TomoPy 1.15.3. Test gates, acceptance checks, and provenance all use
`lftomo.pipeline.runtime.collect_libtomo_identity`.

AAA523 and AAA592 use the normal `run_reconstruction` planner and executor.
A `TomoWindow` selects the rows and halo. The runner processes bounded Theta
batches, stores the intermediate at the direction change and reconstructs one
row at a time. The R2.54 striping comparison uses the archived gain and dark
maps and the unified Fourier-wavelet and Vo sorting stages. The harness caps
producer-era process and core settings at two workers. Hashing uses 8 MiB
blocks and comparison metrics use 256-row image tiles.

The helical R2.54 archive selects 8,000 raw projections in `[8350, 16350)`.
The output IDs `8350..8359` name ten positions within the frozen chunk.
The remapper uses the local rotation index to select detector rows from
the 3,056-row frames. A subset keeps its positions within the original chunk.
The TIFF reader reads only those rows and applies the selected calibration
to the same rows. The resulting managed transmission buffer retains the raw
acquisition indices and a local, endpoint-inclusive 0–360° angle sequence.
The unified pipeline then applies negative log and the archived geometry,
center and gridrec settings. The July executable copy took a negative log and
named no filter (`butts=False`), so TomoPy applied its default `shepp` filter.
Both are implicit in its expanded record.

The report identifies the expanded pipeline by absolute path. For ordinary
scans, `window` and `core_window` are detector-row intervals. For
`helical_projection`, they are the raw projection interval and the selected
output ID interval respectively. All intervals are half-open.

Each reference TIFF must first match its `recon.sha256` entry. Numerical output
then passes only when all of these scale-independent conditions hold:

- normalized RMSE (RMSE divided by reference dynamic range) is at most `0.15`;
- Pearson correlation is at least `0.95`;
- absolute mean bias divided by reference dynamic range is at most `0.05`.

These tolerances accommodate historical environment and FFT-library drift while
still rejecting changes in anatomy, orientation, center, scaling, or processing
order. The JSON report records every checksum and metric.

The AAA523 phase-contrast reference preserves the producer's 140-row window
with 30-row overlaps (80 retained rows). Rows 2000--2009 therefore execute in
the aligned `[1920, 2060)` window, whose retained core is `[1950, 2030)`. Gain
normalization, geometry, movement correction, BAC, and filtering stay in
projection order; Fourier-wavelet stripe removal is applied one sinogram at a
time without transposing the full array. Reconstruction receives only the ten
selected rows. The reference runner defaults to four projections per batch;
`LFTOMO_REFERENCE_THETA_BATCH` may tune that bounded batch size without changing
the result, and `LFTOMO_TIER2_SCRATCH` selects the filesystem for intermediate
arrays and generated TIFFs.

The 2026-07-14 mounted AAA523 validation used eight-projection batches and
passed all 10 selected slices. NRMSE ranged from `0.00456` to `0.00499`, Pearson
correlation from `0.96259` to `0.96363`, and normalized bias from `0.00117` to
`0.00127`. Peak observed host use remained approximately 4.4 GiB with no swap.

By default the recon-data workflow evaluates every selected reference slice.
For a diagnostic smoke run, `LFTOMO_TIER2_SLICES=N` limits each contiguous
selection to its first `N` rows. A reference is skipped, with its archival reason
reported, when metadata explicitly says that the exact producer or its input is
no longer available. This applies to both B10 references, whose surviving
scripts were modified after the historical runs, and to AAA592
`recon_minimal`, whose original input is unavailable. AAA592 R2.54 was
frozen against the recovered stack of 3,935 thresholded interiors and two
restored raw endpoints. Its 3,937-frame input is reproducible.

## B10 interior ROI comparison

`test_b10_bac_row_roi_matches_interior_scan` compares two current executions of
the accepted B10 beam-band → zinger → BAC → Vo-sort recipe. It compares rows
1748:1752 with the same rows reconstructed in a wider 1736:1764 selection,
keeping real scan context around the reference rows. Both runs use all 1,969
recorded angles and all 2,560 columns; Theta batches are 1,969 and 128. The
existing BAC ROI bound remains 1% of the reference reconstruction range, with
zero relative tolerance. Filenames, finiteness, and complete BAC QC are checked.
This current-run comparison does not require the legacy gridrec build.

Use the existing `LFTOMO_DATASET_PHASE_CONTRAST_HDF5` override for a dataset root
containing the accepted `p20_voi21` scan metadata (`b10` detector identity and
`exchange/theta` angle source) and its complete calibration bundle at
`bundle/calibration.yaml`. A writable directory can link to the read-only
projections and whole accepted bundle; keep the bundle's relative component
paths intact. No raw-data copy or calibration regeneration is needed.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
python -m pytest -q --run-tier2 --run-system \
  tests/test_tier2_numerical.py::test_b10_bac_row_roi_matches_interior_scan
```

Both flags are required; the current Tier-2 workflow does not enable system
tests. This case replaces the synthetic BAC ROI comparisons and stays outside
the default unit suite. The small zinger corner and BAC QC regressions remain.
