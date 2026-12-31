# Detector optics table

`lftomo/calibration/detector_optics.yaml` holds the measured pixel size and radial lens distortion of the ALS
camera: a Vieworks VP-101MX (3.76 µm pixels, 11648 × 8742) behind the custom 6.2× objective, used on trips B4–B9.
Scan metadata give 0.5 µm, the nominal of the earlier VP-71MC camera, and the nominal 3.76 µm / 6.2 = 0.606 µm is
1.6 % high. The lens has pincushion distortion whose centre is not the same on every trip, and it moved within
B7. Use these values wherever pixel size or detector position matters: Paganin and slope filters, multimaterial,
lengths, μ.

## Model and coordinates

```
observed = c + (u - c) * (1 + k1 * r^2),   r = |u - c| / 1000 px
```

`u` is the ideal (undistorted) position and `observed` the position in the raw frame, both (y, x) in full-sensor
pixels of the frame files. A hardware-cropped frame adds its crop offset; `region_offsets` records where a scan
family's region sat when it is not in the acquisition metadata. `pixel_um` is the pixel at the distortion centre
`c`, which is the pixel of a frame resampled through the model. Raw frames have a position-dependent pixel within
about ±1 % of it.

## Setup windows

A record covers scans acquired from `valid_from` (inclusive) to `valid_until` (exclusive), in UTC. Look a scan up
by its acquisition time:

```python
from datetime import datetime, timezone
from lftomo.calibration import load_detector_optics

window = load_detector_optics().window_at(datetime(2023, 10, 6, 6, tzinfo=timezone.utc))
window.pixel_um, window.distortion.k1_per_1000px2, window.distortion.centre_yx
```

`window_at` raises `LookupError` outside every window. `status` says what a record holds: `measured` (pixel and
distortion), `pixel_only` (distortion not constrained, `reason` says why) or `unmeasured` (`reason`).

| Window | Status | Pixel (µm) | k1 (per (1000 px)²) | Centre (y, x) |
|---|---|---|---|---|
| B4, May 14–23 2022 | measured | 0.5983 | 4.59e-4 | (4080 ± 40, 5475 ± 41), weakly constrained |
| B5, Oct 19–26 2022 | pixel only | 0.5962 | — | — |
| B6, Dec 6 – Dec 8 20:59 UTC 2022 | unmeasured | — | — | — |
| B6, Dec 8 20:59 – Dec 9 05:04 | unmeasured | — | — | — |
| B6, Dec 9 05:04 on | pixel only | 0.599 | — | — |
| B7, Jun 20 – Jun 22 15:54 UTC 2023 (before the camera reseat) | measured | 0.5964 | 5.08e-4 | (3940 ± 13, 5667 ± 14) |
| B7, Jun 22 15:54 – Jun 25 04:43 (after the reseat) | measured | 0.5970 | 4.67e-4 | (4382 ± 14, 6664 ± 19) |
| B7, Jun 25 04:43 on (new scintillator, refocused) | measured | 0.5966 | 5.18e-4 | (4199 ± 11, 6069 ± 12) |
| B8, Oct 5–9 2023 | measured | 0.5964 | 5.06e-4 | (4265 ± 9, 5966 ± 10) |
| B9, May 1 16:07 UTC – May 5 2024 | measured | 0.5948 | 4.90e-4 | (3965 ± 23, 6309 ± 29) |

Pixel uncertainties are 0.2–0.3 %: the absolute scale anchor and the spread between model variants. Centre and
k1 errors are least-squares standard errors; changing the model (adding k2, or fixing the centre at the sensor
centre) moves k1 by up to about 0.6e-4. B8's model was validated on sample data: AAA523's 0/180 mismatch follows
the predicted pattern (0.90 ± 0.11 and 0.93 ± 0.12 of it).

## How the values were measured

Face-on frames of a QRM-70119 Bar Pattern NANO phantom from each trip's setup folder, gain-corrected. Siemens-star
centres by point symmetry; chip edges every 20 px; a plumb-line fit of the radial model straightens all chip edges
of all views together. The pixel at the centre is 1634.2 µm over the undistorted star spacing, a distance measured
on the chip's 100 µm point grid. Where a star is unusable the chip width gives the scale instead (it agrees within
0.03–0.17 % where both exist). Each record's `calibration` lists its frames on the lab share and its evidence:
fits, notes and the measurement scripts, which are on the lab workstation and not yet versioned
(den-sq/mctutil#232). The table is generated from those fits by `AAA523_work/scripts/pixel/make_optics_table.py`.

Notes:

- `chip_mirrored: true` means the phantom appears mirrored left-right relative to B8's frames (B4, and B7 before
  the reseat). That can be the chip mounted face down; it does not change the values.
- B6's frames show only parts of the chip (a cropped band, or an obscured star), so B6 has no distortion and its
  first two windows no values.
- B5, B6 and B9 phantoms were imaged at 14–26 keV; the optics do not depend on energy.

The radial distortion correction stage that will consume this table is den-sq/lftomo#489. The Tier-2 AAA523 pixel
(0.5945 µm, den-sq/lftomo#486) is the best single scale for B8's raw frames over that field; this table's 0.5964 µm
is the pixel at the distortion centre, after correction.
