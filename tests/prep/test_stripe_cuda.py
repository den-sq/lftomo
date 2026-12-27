"""The CUDA Vo kernels' column sorts and row medians against CuPy's argsort and median_filter, bit for bit."""

import numpy as np
import pytest

pytestmark = pytest.mark.integration


def _sinogram(rows, columns, seed=0):
	"""Values with repeats, zeros of both signs and a constant column, so ties decide the order."""
	rng = np.random.default_rng(seed)
	values = rng.integers(-40, 40, size=(rows, columns)).astype(np.float32) / 8
	values[rng.random((rows, columns)) < 0.05] = 0.0
	values[rng.random((rows, columns)) < 0.05] = -0.0
	values[:, 1] = 0.5
	return values


def _reference(cp, sino):
	order = cp.argsort(cp.ascontiguousarray(sino.T), axis=1)
	return order.astype(cp.uint32), cp.take_along_axis(sino.T, order, axis=1).T


@pytest.mark.parametrize("rows, columns, path", [
	(300, 64, "block"),
	(11_264, 8, "block"),
	(11_265, 8, "packed"),
	(300, 64, "argsort"),
])
def test_column_sorts_give_stable_argsort_order_and_values(rows, columns, path, monkeypatch):
	cp = pytest.importorskip("cupy")
	from lftomo.prep import stripe_cuda

	if path == "argsort":
		monkeypatch.setattr(stripe_cuda, "_BLOCK_SORT_ROWS", 0)
		monkeypatch.setattr(stripe_cuda, "_key_bits", lambda rows, columns: None)
	sino = cp.asarray(_sinogram(rows, columns))
	work = cp.empty_like(sino)
	index_work = cp.empty(sino.size, cp.uint32)
	order = stripe_cuda._sorted_columns(sino, work, index_work)
	expected_order, expected_values = _reference(cp, sino)
	assert cp.array_equal(order, expected_order)
	# The values keep their own bits, a negative zero included.
	assert cp.array_equal(work.view(cp.uint32), expected_values.view(cp.uint32))


def test_shapes_whose_keys_do_not_fit_sort_with_argsort():
	from lftomo.prep import stripe_cuda

	assert stripe_cuda._key_bits(10_494, 11_632) == (14, 14)
	assert stripe_cuda._key_bits(1 << 16, 1 << 16) is None
	assert stripe_cuda._row_transients(10_494, 11_632) == 4
	assert stripe_cuda._row_transients(20_000, 11_632) == 6
	assert stripe_cuda._row_transients(1 << 16, 1 << 16) == 12


@pytest.mark.parametrize("k, columns", [(51, 200), (21, 200), (3, 50), (1, 20), (51, 30), (21, 7)])
def test_row_median_equals_cupyx_with_zeros_outside(k, columns):
	cp = pytest.importorskip("cupy")
	from cupyx.scipy import ndimage as ndi

	from lftomo.prep import stripe_cuda

	values = cp.asarray(_sinogram(40, columns, seed=k))
	filtered = stripe_cuda._median_along_rows(values, (1, k))
	expected = ndi.median_filter(values, size=(1, k), mode="constant", cval=0.)
	# Equal as numbers: only the sign of a zero may differ.
	assert cp.array_equal(filtered, expected)


def test_a_square_median_footprint_stays_with_cupyx():
	cp = pytest.importorskip("cupy")
	from cupyx.scipy import ndimage as ndi

	from lftomo.prep import stripe_cuda

	values = cp.asarray(_sinogram(30, 40))
	filtered = stripe_cuda._median_along_rows(values, (5, 5))
	assert cp.array_equal(filtered, ndi.median_filter(values, size=(5, 5), mode="constant", cval=0.))
