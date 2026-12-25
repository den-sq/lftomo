"""Stripe kernels for a leased detector row and its shared device work planes.

The large-stripe and sorting passes sort every column of the sinogram by value and filter the sorted values
along each row with a median. A column of at most ``_BLOCK_SORT_ROWS`` values is sorted inside one thread
block (``cub::BlockRadixSort``); a taller one goes through one radix sort of packed 64-bit keys, and a shape
whose keys need more than 64 bits through CuPy's argsort. All three give CuPy's stable argsort order: ties in
row order, a negative zero tied with zero. A median of width k along a row runs in registers. Each output
equals ``cupyx.scipy.ndimage.median_filter(..., mode="constant", cval=0.)``, except possibly the sign of a
zero.
"""
from __future__ import annotations

import cupy as cp
from cupyx.scipy import ndimage as ndi

from .stripe import _detect_stripe


def _row_transients(rows: int, columns: int) -> int:
	"""CuPy temporaries of one row's sort-based corrections, in rows of the sinogram's size.

	Measured for float32 at 10494 x 11632: 4 with the block sort (the transposed input, the sorted values and
	the median's output), 5.1 with the packed sort and 12 with CuPy's argsort.
	"""
	if rows <= _BLOCK_SORT_ROWS:
		return 4
	return 6 if _key_bits(rows, columns) is not None else 12


def _fw_filter(sino, level, wname, sigma, _zero_pad):
	"""Present a single leased row as (Theta, Y, X) without another copy or extra angle padding."""
	from gridrec_gpu.prep import fw

	# The Stage accepts only symmetric wavelet extension here. The engine's
	# pad option would independently add zero angles before the transform.
	fw(sino[:, None, :], wname=wname, sigma=sigma, level=level, pad=False, backend="cuda")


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
	order = _sorted_columns(sino, work, index_work)
	drop = int(0.5 * min(max(drop_ratio, 0.), 0.8) * sino.shape[0])
	kept = slice(drop, -drop if drop else None)
	means = work[kept].mean(axis=0)
	filtered = _median_along_rows(work, (1, size))
	smoothed = filtered[kept].mean(axis=0)
	factor = cp.where(smoothed == 0, 1, means / cp.where(smoothed == 0, 1, smoothed))
	columns = cp.flatnonzero(ndi.binary_dilation(_detect_stripe(factor, snr, xp=cp)))
	if norm:
		sino /= factor
	sino[order[columns], columns[:, None]] = filtered.T[columns]


def _remove_sort_array(sino, size, dim, *, work, index_work, median_pad_work=None):
	order = _sorted_columns(sino, work, index_work)
	filtered = _median_along_rows(work, (1 if dim == 1 else size, size))
	cp.put_along_axis(sino.T, order, filtered.T, axis=1)


def _sorted_columns(sino, work, index_work):
	"""Fill ``work`` with every column of ``sino`` sorted by value; return the row order (columns x rows)."""

	rows, columns = sino.shape
	order = index_work.reshape(columns, rows)
	if rows <= _BLOCK_SORT_ROWS and sino.flags.c_contiguous:
		values = cp.empty((columns, rows), dtype=cp.float32)
		_block_sort(rows)((columns,), (_BLOCK,), (cp.ascontiguousarray(sino.T), order, values, cp.int32(rows)))
		work[:] = values.T
		return order
	bits = _key_bits(rows, columns)
	if bits is not None and sino.flags.c_contiguous:
		row_bits, _ = bits
		value_shift = row_bits + 1
		keys = _PACK(
			sino, cp.arange(columns, dtype=cp.uint32)[None, :], cp.arange(rows, dtype=cp.uint32)[:, None],
			value_shift, value_shift + 32,
		).ravel()
		keys.sort()
		values = cp.empty((columns, rows), dtype=cp.float32)
		_UNPACK(keys.reshape(columns, rows), value_shift, cp.uint64((1 << row_bits) - 1), order, values)
		del keys
		work[:] = values.T
		return order
	order[:] = cp.argsort(cp.ascontiguousarray(sino.T), axis=1)
	work[:] = cp.take_along_axis(sino.T, order, axis=1).T
	return order


def _median_along_rows(values, size):
	"""The ``size`` median of ``values`` with zeros outside: (1, k) rows in registers, others through CuPy."""

	if size[0] == 1 and size[1] % 2 and values.dtype == cp.float32 and values.flags.c_contiguous:
		k = size[1]
		run = min((k + 1) // 2, max(1, k // 4))
		rows, columns = values.shape
		out = cp.empty_like(values)
		threads = rows * ((columns + run - 1) // run)
		_row_median(k, run)(((threads + 127) // 128,), (128,), (values, out, cp.int32(rows), cp.int32(columns)))
		return out
	return ndi.median_filter(values, size=size, mode="constant", cval=0.)


# One thread block sorts one column. cub::BlockRadixSort's TempStorage for 512 threads must fit the 48 KiB of
# static shared memory, which holds 22 floats a thread.
_BLOCK = 512
_BLOCK_SORT_ROWS = 22 * _BLOCK
_BLOCK_SORT_SOURCE = r'''
#include <cub/block/block_radix_sort.cuh>
extern "C" __global__ void NAME(const float* __restrict__ columns, unsigned int* __restrict__ order,
		float* __restrict__ values, const int rows) {
	typedef cub::BlockRadixSort<float, BLOCK, ITEMS, unsigned short, 5> Sort;
	__shared__ typename Sort::TempStorage storage;
	const long long base = (long long)blockIdx.x * rows;
	const float* column = columns + base;
	float key[ITEMS]; unsigned short row[ITEMS];
	#pragma unroll
	for (int j = 0; j < ITEMS; ++j) {
		const int i = threadIdx.x * ITEMS + j;
		float v = (i < rows) ? column[i] : __int_as_float(0x7f800000);
		if (__float_as_uint(v) == 0x80000000u) v = 0.f;  // a negative zero ties with zero, as comparisons see it
		key[j] = v; row[j] = (unsigned short)i;
	}
	Sort(storage).Sort(key, row);  // stable: equal values keep their row order
	#pragma unroll
	for (int j = 0; j < ITEMS; ++j) {
		const int i = threadIdx.x * ITEMS + j;
		if (i < rows) { order[base + i] = row[j]; values[base + i] = column[row[j]]; }
	}
}
'''
_block_sorts: dict[int, cp.RawKernel] = {}


def _block_sort(rows: int):
	items = -(-rows // _BLOCK)
	if items not in _block_sorts:
		name = f"vo_block_sort_{items}"
		source = f"#define BLOCK {_BLOCK}\n#define ITEMS {items}\n" + _BLOCK_SORT_SOURCE.replace("NAME", name)
		_block_sorts[items] = cp.RawModule(code=source, options=("-std=c++17",)).get_function(name)
	return _block_sorts[items]


def _key_bits(rows: int, columns: int) -> tuple[int, int] | None:
	"""Row and column bits of a packed key, or None if they do not fit beside the value and its zero flag."""

	row_bits, column_bits = max(1, (rows - 1).bit_length()), max(1, (columns - 1).bit_length())
	return (row_bits, column_bits) if row_bits + column_bits + 33 <= 64 else None


# A packed key holds, from the high bits down, the column, an order-preserving encoding of the value, the row
# and whether the value is a negative zero, so one sort orders each column by value with ties in row order.
_PACK = cp.ElementwiseKernel(
	"float32 v, uint32 col, uint32 row, int32 value_shift, int32 col_shift", "uint64 key", """
	unsigned int b = __float_as_uint(v);
	const unsigned long long negative_zero = (b == 0x80000000u);
	if (negative_zero) b = 0u;
	b = (b & 0x80000000u) ? ~b : (b | 0x80000000u);
	key = ((unsigned long long)col << col_shift) | ((unsigned long long)b << value_shift)
		| ((unsigned long long)row << 1) | negative_zero;
""", "vo_pack_key")
_UNPACK = cp.ElementwiseKernel(
	"uint64 key, int32 value_shift, uint64 row_mask", "uint32 row, float32 value", """
	row = (unsigned int)((key >> 1) & row_mask);
	unsigned int b = (unsigned int)(key >> value_shift);
	b = (b & 0x80000000u) ? (b & 0x7fffffffu) : ~b;
	if (key & 1ull) b = 0x80000000u;
	value = __uint_as_float(b);
""", "vo_unpack_key")


# A thread computes R adjacent outputs of width K. Their windows share K - R + 1 values, which it sorts once
# with a bitonic network padded to P. Output j is the rank R - 1 value of S[H - R + 1 .. H] and the window's
# R - 1 own values: each own value goes into the sorted R values and the largest drops out, and the largest left
# is the median. Indices are compile-time, so the values stay in registers; R <= (K + 1) / 2 keeps them in range.
_ROW_MEDIAN_SOURCE = r'''
extern "C" __global__ void NAME(const float* __restrict__ in, float* __restrict__ out, const int rows, const int cols) {
	const int H = K / 2, M = R - 1, C = K - R + 1;
	const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
	const int chunks = (cols + R - 1) / R;
	if (t >= (long long)rows * chunks) return;
	const int r = (int)(t / chunks), x0 = (int)(t % chunks) * R;
	const float* line = in + (long long)r * cols;
	#define AT(x) (((x) >= 0 && (x) < cols) ? line[(x)] : 0.f)
	float s[P];
	#pragma unroll
	for (int i = 0; i < P; ++i) s[i] = (i < C) ? AT(x0 + M - H + i) : __int_as_float(0x7f800000);
	#pragma unroll
	for (int k = 2; k <= P; k <<= 1) {
		#pragma unroll
		for (int j = k >> 1; j > 0; j >>= 1) {
			#pragma unroll
			for (int i = 0; i < P; ++i) {
				const int l = i ^ j;
				if (l > i) {
					const float lo = fminf(s[i], s[l]), hi = fmaxf(s[i], s[l]);
					if ((i & k) == 0) { s[i] = lo; s[l] = hi; } else { s[i] = hi; s[l] = lo; }
				}
			}
		}
	}
	float left[M > 0 ? M : 1], right[M > 0 ? M : 1];
	#pragma unroll
	for (int i = 0; i < M; ++i) { left[i] = AT(x0 - H + i); right[i] = AT(x0 + H + 1 + i); }
	#pragma unroll
	for (int j = 0; j < R; ++j) {
		if (x0 + j >= cols) break;
		float a[M + 1];
		#pragma unroll
		for (int i = 0; i <= M; ++i) a[i] = s[H - M + i];
		#pragma unroll
		for (int e = 0; e < M; ++e) {
			const float v = (e < M - j) ? left[j + e] : right[e - (M - j)];
			#pragma unroll
			for (int i = M; i > 0; --i) a[i] = fminf(a[i], fmaxf(a[i - 1], v));
			a[0] = fminf(a[0], v);
		}
		out[(long long)r * cols + x0 + j] = a[M];
	}
}
'''
_row_medians: dict[tuple[int, int], cp.RawKernel] = {}


def _row_median(k: int, run: int):
	if (k, run) not in _row_medians:
		padded = 1 << max(0, (k - run).bit_length())
		name = f"vo_row_median_{k}_{run}"
		source = f"#define K {k}\n#define R {run}\n#define P {padded}\n" + _ROW_MEDIAN_SOURCE.replace("NAME", name)
		_row_medians[k, run] = cp.RawKernel(source, name, options=("-std=c++14",))
	return _row_medians[k, run]
