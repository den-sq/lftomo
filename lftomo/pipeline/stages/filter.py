"""Projection-domain image filtering stages."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from pydantic import Field

from lftomo.pipeline.core import (
	BoundedWorkRequest, BufferSpec, PadRequirement, PipelineState,
	ProjectionStage, StageContract, StageParams,
)
from lftomo.pipeline.domains import DataDomain, PRESERVE
from lftomo.util.shapes import Proj, ProjOrder, YSlice


class ZingerFilterStage(ProjectionStage):
	"""Replace transmission pixels above 1.5 times their original 3x3 median.

	The median includes the centre pixel, uses only the current projection,
	and repeats physical edge samples. Real ROI neighbors come from the
	canonical source window's one-pixel halo.
	"""

	name = "filter.zinger"
	contract = replace(
		ProjectionStage.contract,
		mutates_input=True,
		accepts_domain=(DataDomain.TRANSMISSION,),
		produces_domain=PRESERVE,
		window_axes=("Y", "Theta"),
		required_pad=PadRequirement(fixed=Proj(Y=1, X=1)),
	)

	class Params(StageParams):
		enabled: bool = True

	@classmethod
	def contract_for(cls, params: Params) -> StageContract:
		return replace(
			cls.contract, mutates_input=params.enabled,
			required_pad=cls.contract.required_pad if params.enabled else PadRequirement(),
		)

	def bounded_work_requests(self, input_spec: BufferSpec) -> tuple[BoundedWorkRequest, ...]:
		if not self.params.enabled:
			return ()
		return tuple(BoundedWorkRequest(
			f"_zinger_{name}", BufferSpec(shape, dtype), f"zinger_{name}",
			required_for_fallback=True,
		) for name, shape, dtype in (
			("threshold", input_spec.shape.extract(YSlice), input_spec.dtype),
			("mask", input_spec.shape.extract(YSlice), np.dtype(bool)),
		)) + (BoundedWorkRequest(
			"_zinger_median", BufferSpec(replace(input_spec.shape.to(ProjOrder), Theta=1), input_spec.dtype),
			"zinger_median", required_for_fallback=True, per_worker=True,
		),)

	def run_projection(self, image: np.ndarray, state: PipelineState) -> None:
		if not self.params.enabled:
			return
		import cv2

		work = tuple(
			handle[state.work_index(handle.shape)]
			for handle in (state.artifacts[f"_zinger_{name}"]
				for name in ("threshold", "mask"))
		)
		# The executor hands each worker its own per-worker median plane.
		median_work = state.artifacts["_zinger_median"]
		# Retain sliced handles while NumPy views use their shared mappings.
		threshold, mask, median = (handle.array()[0] for handle in (*work, median_work))
		# Compute from the unchanged projection so replacements cannot influence
		# their neighbors. OpenCV's 3x3 median replicates edge samples, matching
		# SciPy's nearest mode bit for bit at about 1/50 of the cost, and writes
		# into this worker's declared median plane.
		cv2.medianBlur(image, 3, dst=median)
		window = state.source_window
		future = self.contract.required_pad.future_pad
		zero = ProjOrder(0, 0, 0)
		writes = window.rescope(
			pad=ProjOrder.param_max(window.pad_before - future[0], zero),
			pad_after=ProjOrder.param_max(window.pad_after - future[1], zero),
		)
		own = self.contract.required_pad.resolve(
			state.scan, state.dataset.step_shape, physical_shape=state.dataset.physical_shape,
		)
		reads = writes.rescope(
			pad=ProjOrder.param_max(writes.pad_before - own[0], zero),
			pad_after=ProjOrder.param_max(writes.pad_after - own[1], zero),
		)
		selected = writes.internal.rescope(pos=writes.internal.pos - reads.internal.pos)
		selection = tuple(selected.axis_slice(axis) for axis in ("Y", "X"))
		threshold, mask = threshold[selection[1]], mask[selection[1]]
		for row, local_median in zip(image[selection], median[selection]):
			np.multiply(local_median, 1.5, out=threshold)
			np.greater(row, threshold, out=mask)
			np.copyto(row, local_median, where=mask)


class BilateralFilterStage(ProjectionStage):
	"""Apply OpenCV edge-preserving bilateral filtering per projection.

	OpenCV's bilateral implementation consumes the canonical float32 work buffer
	selected by the source window.
	"""

	name = "filter.bilateral"
	contract = replace(
		ProjectionStage.contract,
		mutates_input=True,
		accepts_domain=(DataDomain.TRANSMISSION, DataDomain.ATTENUATION),
		produces_domain=PRESERVE,
		window_axes=("Y", "Theta"),
	)

	class Params(StageParams):
		diameter: int = Field(default=3, ge=1)
		sigma_color: float = Field(default=1, gt=0)
		sigma_space: float = Field(default=1, gt=0)
		enabled: bool = True
		border_type: int = 4  # OpenCV BORDER_DEFAULT; keep schema imports lightweight.

	@classmethod
	def contract_for(cls, params: Params) -> StageContract:
		return replace(
			cls.contract,
			mutates_input=params.enabled,
			required_pad=PadRequirement(
				fixed=Proj(Y=params.diameter // 2, X=params.diameter // 2),
			),
		)

	def run_projection(self, image: np.ndarray, state: PipelineState) -> np.ndarray | None:
		if not self.params.enabled:
			return None
		if image.dtype != np.dtype(np.float32):
			raise TypeError("filter.bilateral requires the canonical float32 work dtype")
		import cv2

		return cv2.bilateralFilter(
			image,
			self.params.diameter,
			self.params.sigma_color,
			self.params.sigma_space,
			borderType=self.params.border_type,
		)
