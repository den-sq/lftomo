"""CUDA Gridrec using the external engine's paired device-output interface."""
from contextlib import ExitStack
from dataclasses import replace
import sys
from typing import Literal

import numpy as np
from pydantic import Field, model_validator

from lftomo.pipeline.core import ResourceHints, RuntimeRequirement, StageParams, commit_output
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


class GridrecCudaStage(GridrecStage):
	"""Reconstruct a slice pair, optionally correct its radial residual, then download."""

	name = "recon.gridrec_cuda"
	contract = replace(GridrecStage.contract, tomopy_input_materialization=False,
		resources=ResourceHints(preferred_cpus=1, requires_gpu=True),
		runtime_requirements=(RuntimeRequirement(
			capability="gridrec_gpu", package="gridrec_gpu", module="gridrec_gpu",
			probe_attributes=("GridrecGPU",),
			corrective_action="install GridrecGPU with its CuPy CUDA backend",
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

	def run(self, state):
		if state.backend.name != "numpy" or not state.backend.supports_gpu:
			raise TypeError("CUDA Gridrec requires the coordinator's GPU-capable NumPy backend")
		from gridrec_gpu import GridrecGPU
		from lftomo.prep.angular_ring import correct_angular_cuda

		allocation, _, input_x, output_x = self.output_geometry(state.working_array.shape, state.source_window)
		data, input_y = self._input_view(state, np.asarray(state.working_array), state.layout, input_x)
		projections = state.working_array.shape.transposed_view(data, ProjOrder)
		angles = self._angles(state, projections.shape[0])
		pad = self.params.lateral_pad
		# The engine's rotation centers are in padded columns; float64 keeps each shifted center exact.
		centers = np.broadcast_to(self._center(state, allocation.Y, input_y), (allocation.Y,)).astype(np.float64) + pad
		plan = GridrecGPU(angles, allocation.X + 2 * pad, filter_name=self.params.filter_name,
			filter_par=self.params.filter_parameters, legacy_gain=self.params.legacy_gain, mode=self.params.mode)
		plan.set_ifft(self.params.ifft)
		log.write(self.name, f"{allocation.Y} slices of {allocation.X} columns + 2 x {pad} lateral pad, "
			f"{len(angles)} views: Fourier grid {plan.pdim}, mode {plan.mode}, ifft {plan.ifft}, "
			f"legacy_gain {plan.legacy}", log_level=LOG.INFO, out=sys.stderr)
		xs, ys = plan.tomopy_xy(allocation.Z, allocation.X)
		output, target = self._allocate_reconstruction(state, allocation)
		storage = state.storage if state.storage is not None else StorageBackend
		# One pair's input rows as the engine's (Theta, rows, X) band; it pads their edges as it reads them.
		pair = ProjOrder(Theta=len(angles), Y=min(2, allocation.Y), X=allocation.X)
		with ExitStack() as stack:
			leased = stack.enter_context(storage.cuda_workspace(pair, np.float32)).array()
			planes = [stack.enter_context(storage.cuda_workspace(
				replace(allocation, Y=1), np.float32,
			)).array()[0] for _ in range(pair.Y)]
			for start in range(0, allocation.Y, 2):
				rows = replace(pair, Y=min(2, allocation.Y - start))
				two = rows.Y == 2
				# A lone last row is the lease's leading memory, viewed as a contiguous one-row band.
				band = leased.reshape(-1)[:rows.prod()].reshape(rows.as_tuple())
				band.set(np.ascontiguousarray(projections[:, start:start + rows.Y], dtype=np.float32))
				plan.pair_band_xy(band, 0, pad, centers[start], centers[start + 1] if two else None,
					xs, ys, two=two, ore=planes[0], oim=planes[1] if two else None)
				for slot in range(rows.Y):
					plane = planes[slot]
					if self.params.circle_mask:
						_circle_mask(plane, self.params.circle_mask_ratio, self.params.circle_mask_value)
					for correction in self.params.angular_ring:
						correct_angular_cuda(plane, correction)
					if self.params.circle_mask and self.params.angular_ring:
						_circle_mask(plane, self.params.circle_mask_ratio, self.params.circle_mask_value)
					plane.get(out=target[start + slot])
		return commit_output(state, output[ReconOrder.point_index(X=output_x)], retire_as=None)
