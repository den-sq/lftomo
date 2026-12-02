# The window model

Written by the repository owner. Agents do not edit this page.

The pipeline works on a small region of the scan at a time. `TomoWindow`, built
on `DataRef`, is the region being worked on now. It holds the coordinates within
the original scan (for example Y = 1024 to 1048) and a padding amount, which is
the context some algorithms need to function (for example Y = 12).

`internal` gives the same region in the memory buffer (Y = 12 to 36).
`with_pad()` gives the padded range (Y = 1012 to 1060, or Y = 0 to 48 from
`internal`).

A `DataRange` gives iteration of every kind and can be made from the window, for
example one row to each worker.

So one object gives (a) the working window in the scan, (b) the padded area in
the scan, (c) both of these in the memory buffer, and (d) the source of
iteration over all of them. There is one window for a region, and nothing else
holds a copy of its numbers.

## The example as code

```python
win = TomoWindow(ProjOrder(Theta=1900, Y=24, X=2048), Y(12), Y(1024), Y(1), np.uint16, np.float32)
```

| You want | Call | Gives |
| --- | --- | --- |
| The rows in the scan | `win.index` | Y 1024:1048 |
| The same rows in the buffer | `win.internal.index` | Y 12:36 |
| The rows held, with padding | `win.with_pad().index` | Y 1012:1060 |
| The padded rows in the buffer | `win.internal.with_pad().index` | Y 0:48 |
| The shape of the buffer | `win.with_pad().shape` | (1900, 48, 2048) |
| The range, for iteration | `win.frange` | Y 1024 to 1048, step 1 |
| Each scan row | `win.int_iter()` | 1024, 1025, ... 1047 |
| Each buffer row | `win.internal.int_iter()` | 12, 13, ... 35 |
| A numpy index for each buffer row | `win.internal.slice_iter()` | `(:, 12, :)`, `(:, 13, :)`, ... |
| The same padded area with other padding | `win.rescope(pad=Y(1))` | Rows 1013:1059, padded 1012:1060 |
| Every window of a scan | `for win in dataset` | One `TomoWindow` per step. For 24 rows and padding 12: rows 24:48, padded 12:60, `internal` 12:36. The first and last windows of the scan keep their padding. Rule 2 says where those rows come from |

The owner's X = 2 is in rule 2.

## The rules

The rules come from the owner's answers of 28 to 30 November 2026. The quoted
sentences are the owner's. All five rules are built on master as of
2 December 2026.

### Rule 1. The rows a Stage writes

> Each stage declares the padding it needs so that can drive the rescope. The unpadded extent is the rows being output this round. The padded extent should only be processed by items that need that halo.

The example is a 32-row window at Y = 1024 with 21 rows of padding, so the
buffer holds rows 1003 to 1077. Zinger declares 1 row and Paganin 20. The number
passed is the padding used up so far. A Stage reads the rows the Stage before it
wrote, and writes those rows less its own padding. The owner confirmed both on
30 November 2026:

> Only the 72 rows.  If by "the padding used up so far", you mean the padding used up by previous steps to leave a smaller window that holds only the data being read by the next step, then yes.

| Stage | Rows it reads | Call for the rows it writes | Rows it writes | The same rows in the buffer |
| --- | --- | --- | --- | --- |
| read, normalize | the scan | `window.rescope(pad=Y(0))` | 1003:1077 | 0:74 |
| zinger | 1003:1077 | `window.rescope(pad=Y(1))` | 1004:1076 | 1:73 |
| Paganin | 1004:1076 | `window.rescope(pad=Y(21))`, which is `window` | 1024:1056 | 21:53 |
| every later Stage | 1024:1056 | `window` | 1024:1056 | 21:53 |

A Stage loops over `.internal` of the window for the rows it writes. The rows it
reads are the rows the Stage before it wrote, which is the call on the line
above: Paganin reads `window.rescope(pad=Y(1)).internal`, buffer rows 1:73, and
it does not read rows 0 and 73. The window is made where it is used and nothing
stores it.

### Rule 2. The edges of the scan, and X

> window is rows 0 to 24, internal is 12 to 36, padded is effectively "-12" to 36, internal padded 0 to 48, and the pipeline needs a way to handle that "negative" rows are generated from somewhere other than the source data.

> X is 0 to 2048, internal 2 to 2050, padded "-2" to 2050, internal padded 0 to 2052

|  | `window.index` | `window.internal.index` | `window.with_pad().index` | `window.internal.with_pad().index` |
| --- | --- | --- | --- | --- |
| Y, first window, padding 12 | 0:24 | 12:36 | -12:36 | 0:48 |
| X, padding 2 | 0:2048 | 2:2050 | -2:2050 | 0:2052 |

Rows and columns outside the scan are generated, not read. The owner's
decision: "One rule populated during read, unless tests show significant errors
here." The rule is the copy of the edge row, which the owner chose on
29 November 2026 after a test of the candidate rules on a real scan: a row or
column outside the scan is a copy of the nearest row or column of the scan.
Where a row and a column are both outside, both apply, and the result is the
corner pixel of the scan. A generated row comes out of normalize equal to the
edge row it copies. The owner confirmed that on 30 November 2026. The flat and
dark fields get their rows by the same rule, and `normalize.beam_band_shift`
gives a generated row the white value of its edge row. Index a buffer only with
`internal`. A scan row such as -12 is a legal numpy index, and it picks the
wrong rows without an error.

One Stage fills again after the read. The owner's decision of 1 December 2026:
"have zinger refill after its done." When zinger is done, its generated rows,
columns and corners are copies of the edge it has just corrected.

### Rule 3. A thinned read

> Internal should be (0, 1, 2) there.

For every third projection out of 9, `window.int_iter("Theta")` gives 0, 3, 6,
the projections in the scan, and `window.internal.int_iter("Theta")` gives
0, 1, 2, their places in the buffer.

> Yes, reject padding on a thinned axis for now.

A window refuses padding on an axis that the read thins. Today that is only
Theta, and no Stage asks for it.

> Keep packed_index in those 3 places: that explanation is clear, the calculation is correct, and it's from the correct object.

`full.packed_index(window)` answers one question: where this window's rows are
in an array that holds the whole selection of a run. It has four places: the
HDF5 writer, the write into the file a run keeps when it changes direction, the
read back out of that file, and the prefetch of the next window's rows in that
file, `incoming_window.packed_index(following.with_pad(), layout)`, which asks
the kernel to read them while the current window computes. The owner approved
the fourth place on #401. It does not index the window's own buffer. That is
`internal`.

The four places are on master, and there is no other call.

### Rule 4. After reconstruction

> the window should be able to generate a ReconShape giving the recon extent

That call is `window.recon_shape()`, and it is on master. `BufferSpec` never
says where rows are.

### Rule 5. A Stage always has a window

The owner's words on 30 November 2026: "Yes, the non-window paths should be
removed."

A `PipelineState` made without a data set or a window raises `TypeError`.

## Words

| Word in the issues and in AGENTS.md | The owner's member |
| --- | --- |
| core, logical window | `window.index`, `window.frange` |
| source extent, context | `window.with_pad()` |
| allocation shape | `window.with_pad().shape` |
| interior, buffer-local | `window.internal` |
| halo | `pad` |
| extent | `shape` |
| unit | one item of `int_iter()` or `slice_iter()` |
