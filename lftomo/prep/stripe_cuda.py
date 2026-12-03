"""Vo kernels for a leased detector row and its shared device work planes."""
from __future__ import annotations

import cupy as cp
from cupyx.scipy import ndimage as ndi

from .stripe import _detect_stripe

# CuPy temporaries of one row's sort-based corrections (the transposed copy,
# argsort's int64 indices and sort buffers, the gathered and filtered lines),
# in rows of the sinogram's size: 12 measured for float32 at 10494 x 11632.
_ROW_TRANSIENTS = 12


def _remove_dead_array(sino, snr, size, *, work):
	ndi.uniform_filter1d(sino, 10, axis=0, output=work)
	cp.subtract(sino, work, out=work)
	cp.abs(work, out=work)
	diff = work.sum(axis=0)
	median = ndi.median_filter(diff, size)
	factor = cp.where(median == 0, 1, diff / cp.where(median == 0, 1, median))
	mask = ndi.binary_dilation(_detect_stripe(factor, snr, xp=cp))
	mask[:2] = False
	mask[-2:] = False
	bad = cp.flatnonzero(mask)
	if not bad.size:
		return
	keep = cp.flatnonzero(~mask)
	hi = cp.searchsorted(keep, bad)
	left, right = keep[hi - 1], keep[hi]
	weight = (bad - left) / (right - left)
	sino[:, bad] = sino[:, left] + weight * (sino[:, right].astype(cp.float64) - sino[:, left])


def _remove_large_array(sino, snr, size, drop_ratio=0.1, norm=True, *, work, index_work, median_pad_work=None):
	# Sorting angular lines contiguously avoids strided GPU sort passes.
	order = index_work.reshape(sino.shape[1], sino.shape[0])
	order[:] = cp.argsort(cp.ascontiguousarray(sino.T), axis=1)
	work[:] = cp.take_along_axis(sino.T, order, axis=1).T
	drop = int(0.5 * min(max(drop_ratio, 0.), 0.8) * sino.shape[0])
	kept = slice(drop, -drop if drop else None)
	means = work[kept].mean(axis=0)
	work[:] = ndi.median_filter(work, size=(1, size), mode="constant", cval=0.)
	smoothed = work[kept].mean(axis=0)
	factor = cp.where(smoothed == 0, 1, means / cp.where(smoothed == 0, 1, smoothed))
	columns = cp.flatnonzero(ndi.binary_dilation(_detect_stripe(factor, snr, xp=cp)))
	if norm:
		sino /= factor
	sino[order[columns], columns[:, None]] = work.T[columns]


def _remove_sort_array(sino, size, dim, *, work, index_work, median_pad_work=None):
	order = index_work.reshape(sino.shape[1], sino.shape[0])
	order[:] = cp.argsort(cp.ascontiguousarray(sino.T), axis=1)
	work[:] = cp.take_along_axis(sino.T, order, axis=1).T
	kernel = (1 if dim == 1 else size, size)
	work[:] = ndi.median_filter(work, size=kernel, mode="constant", cval=0.)
	cp.put_along_axis(sino.T, order, work.T, axis=1)
