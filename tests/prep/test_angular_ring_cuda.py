"""The angular ring correction's CUDA kernels against the CuPy steps they replace, bit for bit."""

import numpy as np
import pytest

pytestmark = pytest.mark.integration


def _reference(plane, params):
	"""correct_angular_cuda as CuPy steps (lftomo before the kernels)."""
	import cupy as cp
	from cupyx.scipy import ndimage as ndi

	def polar_estimate(coarse, coordinates):
		polar = ndi.map_coordinates(coarse, coordinates, order=1, mode='nearest')
		residual = polar - ndi.gaussian_filter1d(polar, params.radial_sigma, axis=1, mode='reflect')
		width = 2 * int(params.angular_span_deg / 360 * params.angular_samples / 2) + 1
		estimate = ndi.median_filter(residual, size=(width, 1), mode='wrap')
		estimate = ndi.gaussian_filter1d(estimate, width / 6, axis=0, mode='wrap')
		return ndi.gaussian_filter1d(estimate, 1., axis=1, mode='nearest')

	def cartesian_coordinates(shape, rows):
		center = (np.asarray(shape) - 1) / 2
		yy = cp.arange(rows.start, rows.stop)[:, None]
		xx = cp.arange(shape[1])[None, :]
		rr = cp.sqrt((yy - center[0]) ** 2 + (xx - center[1]) ** 2).astype(cp.float32)
		tt = (cp.arctan2(yy - center[0], xx - center[1]) * params.angular_samples / (2 * cp.pi)) % params.angular_samples
		last = np.float32(min(shape) // 2 - 1)
		start, stop = params.edge_taper_start * last, params.edge_taper_stop * last
		taper = cp.clip((stop - rr) / (stop - start), 0, 1)
		taper = (.5 - .5 * cp.cos(cp.pi * taper)).astype(cp.float32)
		return cp.stack((tt, cp.minimum(rr, last))), taper

	from lftomo.prep.angular_ring import _polar_coordinates

	factor = params.binning
	coarse = plane[::factor, ::factor].copy()
	for xoffset in range(factor):
		for yoffset in range(factor):
			if xoffset or yoffset:
				coarse += plane[yoffset::factor, xoffset::factor]
	coarse *= np.float32(1 / (factor * factor))
	estimate = polar_estimate(coarse, _polar_coordinates(coarse.shape, params, cp))
	for start in range(0, coarse.shape[0], 128):
		rows = slice(start, min(start + 128, coarse.shape[0]))
		coords, taper = cartesian_coordinates(coarse.shape, rows)
		coarse[rows] = ndi.map_coordinates(estimate, coords, order=1, mode='grid-wrap') * taper
	cp.ElementwiseKernel(
		'raw float32 field, int32 h, int32 w, int32 binning, float32 value', 'float32 result',
		"""
		float fy = fminf(fmaxf(((i / (w*binning))+.5f) / binning-.5f, 0.f), h-1.f);
		float fx = fminf(fmaxf(((i % (w*binning))+.5f) / binning-.5f, 0.f), w-1.f);
		int y=(int)fy, x=(int)fx, yn=min(y+1,h-1), xn=min(x+1,w-1);
		float u=fx-x, v=fy-y;
		float a=field[y*w+x]+u*(field[y*w+xn]-field[y*w+x]);
		float b=field[yn*w+x]+u*(field[yn*w+xn]-field[yn*w+x]);
		result=value-(a+v*(b-a));
		""", 'lftomo_subtract_linear_ring_field_reference')(coarse, *coarse.shape, factor, plane, plane)
	return plane


@pytest.mark.parametrize("shape, binning, samples, span, sigma", [
	((600, 600), 1, 720, 60, 3),  # production estimator settings
	((600, 600), 2, 720, 60, 5),
	((640, 640), 8, 720, 60, 100),
	((600, 600), 3, 60, 60, 2),
	((603, 597), 1, 90, 200, 2),  # an odd row count: the middle row is its own mirror
	((256, 256), 1, 1100, 60, 3),  # more angles than one block sorts: CuPy's median
])
def test_ring_kernels_give_the_cupy_steps_values(shape, binning, samples, span, sigma):
	cp = pytest.importorskip("cupy")
	from lftomo.pipeline.stages.gridrec_cuda import AngularRingParams
	from lftomo.prep.angular_ring import correct_angular_cuda

	params = AngularRingParams(binning=binning, radial_sigma=sigma, angular_span_deg=span, angular_samples=samples)
	yy, xx = np.mgrid[:shape[0], :shape[1]]
	radius = np.hypot(yy - shape[0] / 2, xx - shape[1] / 2)
	rings = np.sin(radius / 3) * (1 + 0.5 * np.cos(np.arctan2(yy, xx)))
	plane = cp.asarray((rings + np.random.default_rng(0).normal(size=shape)).astype(np.float32))
	expected = _reference(plane.copy(), params)
	corrected = correct_angular_cuda(plane.copy(), params)
	assert float(cp.abs(expected - plane).max()) > 0.01
	assert cp.array_equal(corrected.view(cp.uint32), expected.view(cp.uint32))


@pytest.mark.parametrize("binning", [1, 2])
def test_float32_ring_field_stays_within_rounding_of_the_float64_field(binning):
	cp = pytest.importorskip("cupy")
	from lftomo.pipeline.stages.gridrec_cuda import AngularRingParams
	from lftomo.prep.angular_ring import correct_angular_cuda

	params = AngularRingParams(binning=binning, radial_sigma=3, angular_span_deg=60)
	shape = (600, 600)
	yy, xx = np.mgrid[:shape[0], :shape[1]]
	rings = np.sin(np.hypot(yy - 300, xx - 300) / 3)
	plane = cp.asarray((rings + np.random.default_rng(0).normal(size=shape)).astype(np.float32))
	expected = correct_angular_cuda(plane.copy(), params)
	corrected = correct_angular_cuda(plane.copy(), params.model_copy(update={"precision": "float32"}))
	field = float(cp.abs(expected - plane).max())
	difference = float(cp.abs(corrected - expected).max())
	assert 0 < difference < 1e-4 * field
