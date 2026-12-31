# Reconstruction conventions

## TomoPy dependency scope

Core configuration, orchestration, and non-TomoPy consumers support the
package's ordinary NumPy dependency. TomoPy reconstruction requires TomoPy
1.15.3 or newer because that release supports NumPy 2 copy semantics:

```shell
pip install -e ".[tomopy]"
```

For real reconstruction deployments, prefer `environment.yml`; it obtains the
compatible NumPy/TomoPy compiled stack from conda. Development environments
that run the reconstruction tests should install `.[dev,tomopy]` after creating
that conda environment.

## Physical voxel geometry

The reconstruction lattice uses detector-index coordinates. Its physical pixel
pitch is `Scan.pixel_size_um`: the supplied sample pitch for parallel scans, or
the detector pitch divided by the Fresnel magnification for native cone scans.
The same geometry supplies the effective distance and pixel pitch used for
phase filtering and its padding. Reconstruction algorithms and their amplitude
conventions are unchanged; see [cone-beam configuration](configuration.md#cone-beam-fresnel-geometry).

## Projection angles

When no explicit `angles` artifact is supplied, gridrec and center Stages use
`Acquisition.rotation_start_deg` through `Acquisition.rotation_end_deg`, both
inclusive, with one uniformly spaced angle per planned projection. In other
words, they use `numpy.linspace(start, end, n_projections)`: a 0–180° scan with
1,969 projections steps by 180/1968° and ends at 180°. A scan that does not
repeat the 180° view must give the angle it ends at. Continuous or irregular scans
can provide the exact one-dimensional radians array as the `angles` artifact.

## Gridrec defaults

`recon.gridrec` deliberately defaults to TomoPy's `shepp` filter and applies a
circle mask with `circle_mask_ratio=1.0`. The filter is explicit because a bare
`tomopy.recon()` default can differ by TomoPy version; comparisons must use the
same filter. Historical ad-hoc producers commonly used a mask ratio of `0.95`,
so parity configurations must record that value rather than relying on the
Stage default.

`recon.gridrec_cuda` defaults to `legacy_gain: true`, the radial gain of
stock libtomo's gridrec (`environment-legacy.yml`). `legacy_gain: false`
gives the engine's gain-free image, which is what the corrected densq1 build
of `environment.yml` produces. The radial gain changes the image away from
the rotation axis, so compare the two Stages only with the setting that
matches the installed build; `lftomo.pipeline.runtime.collect_libtomo_identity`
reports it.

## Lateral padding

`recon.gridrec` and `recon.gridrec_cuda` accept `lateral_pad`: the number of
columns added on each side of every reconstructed sinogram, each a copy of
the nearest edge column. The default is 0. Padding is for local tomography,
where the specimen extends past the detector. Without it, the truncated edges
of the sinogram produce a bright rim and cupping at the edge of the field of
view.

- The padding applies to the columns that are reconstructed, after
  `edge_buffer_input` has removed any edge buffers.
- `center` stays in unpadded detector columns. The Stage adds the padding to
  it.
- The output frame does not change. TomoPy is asked for the
  `num_gridx` x `num_gridy` frame of the unpadded width. That frame is exactly
  the middle of the padded frame. The CUDA engine reconstructs the same
  offsets from the rotation axis. `edge_buffer_left`, `edge_buffer_right` and
  `output_width` then crop as they do without padding.
- Padding enlarges Gridrec's Fourier grid. The grid is the smallest power of
  two, at least 16, that is no narrower than the padded sinogram. A pad that
  would more than double the grid of the unpadded width, or quadruple its
  memory, is rejected before anything is reconstructed. Runs that plan their
  buffers reject it during planning. The error gives the largest accepted
  pad. For example, 2,048 columns use a 2,048-point grid and accept pads up
  to 1,024.
- On CPU the padded sinograms are a new host array in sinogram order. It
  replaces the copy TomoPy makes of projection-order input, or of a
  sinogram-order view that is not contiguous, as when `edge_buffer_input`
  trims columns. For contiguous sinogram-order input it is one more copy
  than without padding. The plan lists it among the Stage's
  materializations, not hidden, with its size in `bytes`: rows x views x
  (columns + 2 x pad) x 4. For 32 rows of 10,494 views and 11,632 columns, a
  pad of 4,096 makes that 24.8 GiB. The CUDA Stage pads inside the engine
  and does not make a padded copy; it stages one slice pair of unpadded rows
  at a time.

With padding, the two Stages agree as closely as without it. TomoPy 1.15.3's
gridrec reconstructs two slices at a time with the first slice's center.
Per-slice centers therefore match the CUDA Stage, which gives each slice its
own center, only when TomoPy places each slice in its own chunk.
