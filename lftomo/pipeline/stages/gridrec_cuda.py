"""CUDA Gridrec using the external engine's paired device-output interface."""
from contextlib import ExitStack
from dataclasses import replace
import sys
from typing import Literal

import numpy as np
from pydantic import Field, model_validator

from lftomo.pipeline.core import ResourceHints, RuntimeRequirement, StageParams, allocate_output, commit_output
from lftomo.storage import StorageBackend
from lftomo.util.log import LOG, log
from lftomo.util.shapes import ProjOrder, ReconOrder
from .recon import GridrecStage


class AngularRingParams(StageParams):
	binning: int = Field(default=4, gt=0)
	radial_sigma: float = Field(default=30.0, gt=0)
	angular_span_deg: float = Field(default=60.0, gt=0, lt=360)
	angular_samples: int = Field(default=720, ge=4)
	edge_taper_start: float = Field(default=.88, ge=0, lt=1)
	edge_taper_stop: float = Field(default=.93, gt=0, le=1)
	precision: Literal["float32", "float64"] = "float64"
	"""float64 samples the field with CuPy's float64 coordinates and weights; the run holds each plane pixel's
	angle on the device (8 bytes per coarse pixel of half the rows). float32 computes them in float32 and holds none."""

	@model_validator(mode="after")
	def validate_taper(self):
		if self.edge_taper_start >= self.edge_taper_stop:
			raise ValueError("ring field taper must begin before its stop")
		return self


def _circle_mask(plane, ratio, value):
	import cupy

	mask = cupy.ElementwiseKernel(
		"float32 pixel, int32 h, int32 w, float64 ratio, float32 fill", "float32 result",
		"""
		double y=i/w+0.5-h/2.0, x=i%w+0.5-w/2.0, rad=min(h,w)/2.0;
		result=x*x+y*y < ratio*ratio*rad*rad ? pixel : fill;
		""", "lftomo_gridrec_circle_mask",
	)
	mask(plane, *plane.shape, ratio, value, plane)


class _PairReconstruction:
	"""One window's Gridrec plan, pair band, output planes and their downloads.

	The caller fills ``band(rows)`` with the input rows of the slices from
	``start`` before ``reconstruct(start, band)``. A pair's planes cross to the
	host on the copy stream through pinned memory while the next pair
	reconstructs into the other set of planes, and the staging worker copies
	them into the reconstruction buffer.
	"""

	def __init__(self, stage, state, leases, transfers, worker):
		import cupy
		from lftomo.pipeline.execution import _PinnedDownloads

		self.stage = stage
		input_spec = stage._input(state)
		self.request = stage.output_request(input_spec)
		allocation, _, self.input_x, self.output_x = input_spec._geometry
		input_y = state.source_window.internal.axis_slice("Y")
		angles = stage._angles(state, state.working_array.shape.Theta)
		self.pad = pad = stage.params.lateral_pad
		self.slices = allocation.Y
		# The engine's rotation centers are in padded columns; float64 keeps each shifted center exact.
		self.centers = np.broadcast_to(stage._center(state, allocation.Y, input_y), (allocation.Y,)).astype(np.float64) + pad
		self.plan, self.built = stage._plan(state, angles, allocation.X + 2 * pad)
		plan = self.plan
		log.write(stage.name, f"{allocation.Y} slices of {allocation.X} columns + 2 x {pad} lateral pad, "
			f"{len(angles)} views: Fourier grid {plan.pdim}, mode {plan.mode}, ifft {plan.ifft}, "
			f"legacy_gain {plan.legacy}{', plan built' if self.built else ', plan reused'}", log_level=LOG.INFO, out=sys.stderr)
		# The frame offsets live on the device, so no pair waits on their upload.
		self.xs, self.ys = (cupy.asarray(offsets) for offsets in plan.tomopy_xy(allocation.Z, allocation.X))
		self.output, self.target = allocate_output(state, self.request)
		storage = state.storage if state.storage is not None else StorageBackend
		# One pair's input rows as the engine's (Theta, rows, X) band; it pads their edges as it reads them.
		self.pair = ProjOrder(Theta=len(angles), Y=min(2, allocation.Y), X=allocation.X)
		self.leased = leases.enter_context(storage.cuda_workspace(self.pair, np.float32)).array()
		planes = replace(allocation, Y=self.pair.Y)
		self.planes = [leases.enter_context(storage.cuda_workspace(planes, np.float32)).array() for _ in range(2)]
		# Built before the span measures its device budget, so they count as memory in use.
		self.ring_angles = stage._ring_angles(state, self.planes[0].shape[1:])
		self.read = [None, None]
		self.downloads = _PinnedDownloads([
			leases.enter_context(storage.cuda_host_workspace(planes, np.float32)).array() for _ in range(2)
		], transfers, cupy.cuda.get_current_stream(), worker)

	def device_bytes(self) -> int:
		"""Device memory the engine allocates beyond the leases, at its peak within one pair.

		The gridded spectrum with the Fourier sinogram or, for the pruned
		inverse, the frame's columns, whichever is larger; a newly built tensor
		plan first builds its tile lists. The plan holds its cuFFT work area
		from its first pair until the run releases it, so only what it does not
		hold yet counts: a reused plan's is already device memory in use.
		"""
		from gridrec_gpu.core import gather_table_bytes, tensor_tiles_bytes

		plan = self.plan
		rows = max(plan.nv, len(self.ys)) if plan.ifft == "pruned" else plan.nv
		peak = (plan.pdim + rows) * plan.pdim * np.dtype(np.complex64).itemsize
		if self.built and plan.mode in ("tensor", "tiles"):
			tiles = tensor_tiles_bytes(plan.nv, plan.pdim)
			peak = max(peak, tiles["build"]) + tiles["lists"]
		elif self.built and plan.mode == "gather":
			table = gather_table_bytes(plan.nv, plan.pdim)
			peak = max(peak, table["build"]) + table["table"]
		fft = plan.fft_bytes(len(self.ys))
		return peak + max(0, fft["work"] - fft["held"])

	def band(self, rows: int):
		"""The lease as a contiguous ``(Theta, rows, X)`` band; a lone last row is its leading memory."""
		shape = replace(self.pair, Y=rows)
		return self.leased.reshape(-1)[:shape.prod()].reshape(shape.as_tuple())

	def reconstruct(self, start: int, band) -> None:
		from lftomo.prep.angular_ring import correct_angular_cuda

		params = self.stage.params
		rows = band.shape[1]
		two = rows == 2
		index = self.downloads.count % 2
		planes = self.planes[index]
		if self.read[index] is not None:
			# This set's previous download must finish reading it.
			self.downloads.compute.wait_event(self.read[index])
		self.plan.pair_band_xy(band, 0, self.pad, self.centers[start], self.centers[start + 1] if two else None,
			self.xs, self.ys, two=two, ore=planes[0], oim=planes[1] if two else None)
		for plane in planes[:rows]:
			if params.circle_mask:
				_circle_mask(plane, params.circle_mask_ratio, params.circle_mask_value)
			for correction, angles in zip(params.angular_ring, self.ring_angles):
				correct_angular_cuda(plane, correction, angles)
			if params.circle_mask and params.angular_ring:
				_circle_mask(plane, params.circle_mask_ratio, params.circle_mask_value)
		self.read[index] = self.downloads.put(planes[:rows], self.target[start:start + rows])

	def finish(self, state):
		self.downloads.drain()
		return commit_output(state, self.output[ReconOrder.point_index(X=self.output_x)], self.request)


_GRIDREC_GPU_ACTION = "install gridrec_gpu 0.13.0 or newer with its CuPy CUDA backend"


class GridrecCudaStage(GridrecStage):
	"""Reconstruct a slice pair, optionally correct its radial residual, then download."""

	name = "recon.gridrec_cuda"
	contract = replace(GridrecStage.contract, tomopy_input_materialization=False,
		resources=ResourceHints(preferred_cpus=1, requires_gpu=True),
		runtime_requirements=(RuntimeRequirement(
			capability="gridrec_gpu", package="gridrec_gpu", module="gridrec_gpu",
			# fft_work_bytes came with 0.13.0, whose plans own their cuFFT plans.
			probe_attributes=("GridrecGPU", "fft_work_bytes"),
			corrective_action=_GRIDREC_GPU_ACTION,
		),))

	class Params(GridrecStage.Params):
		mode: Literal["tensor", "float"] = "tensor"
		ifft: Literal["full", "pruned"] = "pruned"
		angular_ring: tuple[AngularRingParams, ...] = ()
		legacy_gain: bool = True
		"""True reproduces the radial gain of stock libtomo's gridrec (``environment-legacy.yml``). False deapodizes
		for the kernel actually used, without that gain, as the corrected densq1 build (``environment.yml``) does."""

	@classmethod
	def contract_for(cls, params):
		return replace(super().contract_for(params), resources=cls.contract.resources)

	def _plan(self, state, angles, width):
		"""The engine plan for these angles and padded width, and whether it was built now.

		A run's storage keeps it as the device artifact ``gridrec_plan`` across
		windows; any change in angles, width, filter, gain, gridding mode or
		inverse FFT builds a new one. The plan holds its cuFFT plans and their
		work area, so they share its lifetime.
		"""
		import gridrec_gpu
		from gridrec_gpu import GridrecGPU

		if not hasattr(gridrec_gpu, "fft_work_bytes"):
			# Before 0.13.0 cuFFT plans lived in CuPy's per-thread cache, one set per reconstruction thread.
			raise RuntimeError(f"recon.gridrec_cuda needs a plan that owns its cuFFT plans; found gridrec_gpu "
				f"{getattr(gridrec_gpu, '__version__', 'unknown')}: {_GRIDREC_GPU_ACTION}")
		params = self.params
		built = []

		def build():
			plan = GridrecGPU(angles, width, filter_name=params.filter_name, filter_par=params.filter_parameters,
				legacy_gain=params.legacy_gain, mode=params.mode)
			plan.set_ifft(params.ifft)
			built.append(True)
			return plan

		if state.storage is None:
			return build(), True
		signature = (
			angles.dtype.str, angles.tobytes(), width, params.filter_name,
			None if params.filter_parameters is None else tuple(params.filter_parameters),
			params.legacy_gain, params.mode, params.ifft,
		)
		return state.storage.cuda_artifact("gridrec_plan", signature, build), bool(built)

	def _ring_angles(self, state, shape):
		"""Each float64 angular correction's pixel angles for planes of ``shape`` (None for float32).

		A run's storage keeps them as the device artifact ``angular_ring_angles``
		across windows, as it keeps the plan; a change in plane shape, binning,
		angular samples or precision builds new ones.
		"""
		from lftomo.prep.angular_ring import _ring_angles

		corrections = self.params.angular_ring

		def build():
			return [_ring_angles(shape, c) if c.precision == "float64" else None for c in corrections]

		if state.storage is None:
			return build()
		signature = (tuple(shape), tuple((c.binning, c.angular_samples, c.precision) for c in corrections))
		return state.storage.cuda_artifact("angular_ring_angles", signature, build)

	def run(self, state):
		if state.backend.name != "numpy" or not state.backend.supports_gpu:
			raise TypeError("CUDA Gridrec requires the coordinator's GPU-capable NumPy backend")
		import cupy
		from lftomo.pipeline.execution import _staging_worker

		with ExitStack() as leases:
			transfers = cupy.cuda.Stream(non_blocking=True)
			worker = _staging_worker()
			leases.callback(worker.shutdown)
			pairs = _PairReconstruction(self, state, leases, transfers, worker)
			# Staging tasks, then pending copies, finish before their pinned and device leases end.
			leases.callback(transfers.synchronize)
			leases.callback(worker.shutdown)
			data, _ = self._input_view(state, np.asarray(state.working_array), state.layout, pairs.input_x)
			projections = state.working_array.shape.transposed_view(data, ProjOrder)
			for start in range(0, pairs.slices, 2):
				band = pairs.band(min(2, pairs.slices - start))
				band.set(np.ascontiguousarray(projections[:, start:start + band.shape[1]], dtype=np.float32))
				pairs.reconstruct(start, band)
			return pairs.finish(state)
