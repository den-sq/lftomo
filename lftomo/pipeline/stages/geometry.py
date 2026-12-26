"""Projection-domain geometry correction stages."""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import chain
from typing import Literal

from pydantic import Field, FiniteFloat, TypeAdapter, model_validator

import numpy as np
from scipy.ndimage import shift

from lftomo.pipeline.core import (
	ArtifactRequest, BoundedWorkRequest, BufferSpec, OutputRequest, PadRequirement, PipelineState, ProjectionStage,
	ResourceHints, RuntimeRequirement, Stage, StageContract, StageParams, allocate_output, commit_output,
	run_artifact,
)
from lftomo.pipeline.domains import DataDomain, PRESERVE
from lftomo.pipeline.dispatch import DispatchKind, DispatchSpec
from lftomo.storage import buffer_view
from lftomo.util.shapes import ImgSlice, Proj, ProjOrder, SinoOrder, X
from lftomo.util.window import TomoWindow
from .read import _fill_generated_edges, _projection_write_region, _read_window


def _contract(*, resamples_detector: bool = False, mutates_input: bool = True,
		required_pad: PadRequirement = PadRequirement()) -> StageContract:
	return StageContract(
		produces=PRESERVE,
		accepts=(ProjOrder, SinoOrder),
		prefers=ProjOrder,
		accepts_domain=(DataDomain.TRANSMISSION, DataDomain.ATTENUATION),
		produces_domain=PRESERVE,
		resamples_detector=resamples_detector,
		mutates_input=mutates_input,
		window_axes=("Y", "Theta"),
		required_pad=required_pad,
	)


def _array(state: PipelineState, name: str) -> np.ndarray:
	if state.backend.name != "numpy":
		raise TypeError(f"{name} currently requires the NumPy backend")
	data = np.asarray(state.working_array)
	if data.ndim != 3:
		raise ValueError(f"{name} expects a (Y, Theta, X) sinogram array")
	return data


_INTERPOLATION = {
	"nearest": "INTER_NEAREST",
	"linear": "INTER_LINEAR",
	"cubic": "INTER_CUBIC",
	"lanczos": "INTER_LANCZOS4",
}

_BORDER_MODE = {
	"constant": "BORDER_CONSTANT",
	"edge": "BORDER_REPLICATE",
	"reflect": "BORDER_REFLECT_101",
	"symmetric": "BORDER_REFLECT",
}


def transform_affine_projection(
	stage: "AffineSkewMovementStage",
	image: np.ndarray,
	state: PipelineState,
	local_projection: int,
	target: np.ndarray | None = None,
) -> np.ndarray:
	"""Transform the Stage's read canvas and publish only its write extent."""

	import cv2

	writes = stage._window(state)
	reads = stage._window(state, read=True)
	source = image
	destination = target
	border = getattr(cv2, _BORDER_MODE[stage.params.pad_mode])
	if target is not None:
		target = target[reads.internal.axis_slice("Y"), stage.output_window(reads).internal.axis_slice("X")]
	image = image[reads.internal.axis_slice("Y"), reads.internal.axis_slice("X")]
	row_count = reads.internal.shape.Y
	if stage.params.movement_enabled and (stage.params.movement_y != 0 or stage.params.movement_x != 0):
		held = state.source_window.with_pad().int_iter("Theta")
		fraction = held[local_projection] / state.dataset.physical_shape.Theta
		image = shift(
			image,
			(stage.params.movement_y * fraction, stage.params.movement_x * fraction),
			order=3, mode="constant", cval=0.0,
		)
	target = cv2.copyMakeBorder(
		image, 0, 0, stage.params.pad_x, stage.params.pad_x,
		border, dst=target, value=0,
	)
	if stage.params.skew_degrees != 0:
		width = target.shape[1]
		left_padding = (target.shape[1] - image.shape[1]) // 2
		center = (
			(image.shape[1] / 2 if stage.params.center_px is None else stage.params.center_px)
			+ left_padding,
			-reads.pos.Y,
		)
		matrix = cv2.getRotationMatrix2D(center, stage.params.skew_degrees, 1.0)
		try:
			interpolation = getattr(cv2, _INTERPOLATION[stage.params.interpolation])
		except KeyError as error:
			raise ValueError(
				f"unknown skew interpolation {stage.params.interpolation!r}"
			) from error
		# OpenCV does not support an affine transform whose source and destination
		# are the same array. Its result is the one unavoidable library temporary;
		# the canonical output allocation still owns the published buffer.
		target[...] = cv2.warpAffine(
			target, matrix, (width, row_count), flags=interpolation,
		)
	if destination is None:
		return target
	# Restore off-write rows and columns from the original output-border canvas.
	for rows in (
		slice(None, writes.internal.axis_slice("Y").start),
		slice(writes.internal.axis_slice("Y").stop, None),
	):
		if source[rows].size:
			cv2.copyMakeBorder(
				source[rows], 0, 0, stage.params.pad_x, stage.params.pad_x,
				border, dst=destination[rows], value=0,
			)
	rows = writes.internal.axis_slice("Y")
	columns = stage.output_window(writes).internal.axis_slice("X")
	for column in chain(range(columns.start), range(
		columns.stop, stage.output_window(state.source_window).internal.with_pad().shape.X,
	)):
		source_column = cv2.borderInterpolate(column - stage.params.pad_x, source.shape[1], border)
		destination[rows, column] = source[rows, source_column] if source_column >= 0 else 0
	return destination


@dataclass(frozen=True, kw_only=True)
class SkewPadRequirement(PadRequirement):
	"""Bound inverse-affine source displacement over the detector canvas.

	Downstream context extends the canvas this stage must publish. Extrema of
	an affine displacement occur at its corners, so those four evaluations
	cover every window without retaining a parallel source range. The shared
	parameter object owns the angle, pivot and interpolation choice.
	"""

	params: SkewCorrectStage.Params

	def resolve(self, scan, input_shape, *, physical_shape=None):
		import cv2

		before, after = super().resolve(scan, input_shape, physical_shape=physical_shape)
		if not self.params.enabled or self.params.degrees == 0:
			return before, after
		if physical_shape is None:
			if scan.detector.rows is None or scan.detector.columns is None:
				raise ValueError("Detector-context skew planning requires physical detector rows and columns")
			physical_shape = ProjOrder(scan.n_projections, scan.detector.rows, scan.detector.columns)
		center = physical_shape.X / 2 if self.params.center_px is None else self.params.center_px
		inverse = cv2.invertAffineTransform(cv2.getRotationMatrix2D((center, 0), self.params.degrees, 1.0))
		corners = np.asarray([
			(x, y)
			for x in (-self.future_pad[0].X, physical_shape.X - 1 + self.future_pad[1].X)
			for y in (-self.future_pad[0].Y, physical_shape.Y - 1 + self.future_pad[1].Y)
		], dtype=np.float64)
		displacement = corners @ inverse[:, :2].T + inverse[:, 2] - corners
		radius = {"nearest": 0, "linear": 1, "cubic": 2, "lanczos": 4}[self.params.interpolation]
		leading = np.ceil(np.maximum(-displacement.min(axis=0), 0)).astype(int) + radius
		trailing = np.ceil(np.maximum(displacement.max(axis=0), 0)).astype(int) + radius
		return (
			before + ProjOrder(0, int(leading[1]), int(leading[0])),
			after + ProjOrder(0, int(trailing[1]), int(trailing[0])),
		)


class SkewCorrectStage(ProjectionStage):
	"""Rotate each projection image around the configured detector center."""

	name = "skew_correct.cv2_affine"
	contract = _contract()

	class Params(StageParams):
		degrees: float = 0.0
		center_px: float | None = None
		interpolation: Literal["nearest", "linear", "cubic", "lanczos"] = "cubic"
		enabled: bool = True

		detector_context: bool = False
		device: Literal["cpu", "cuda"] = "cpu"

		@model_validator(mode="after")
		def cuda_interpolant(self):
			if self.device == "cuda" and (not self.detector_context or self.interpolation != "cubic"):
				raise ValueError("CUDA affine skew requires detector_context and cubic interpolation")
			return self

		@model_validator(mode="before")
		@classmethod
		def normalize_degrees(cls, value):
			if isinstance(value, dict) and "skew_degrees" in value:
				value = dict(value)
				alias = value.pop("skew_degrees")
				if alias is not None:
					if value.get("degrees", 0) != 0:
						raise ValueError("provide degrees or skew_degrees, not both")
					value["degrees"] = alias
			return value

	@classmethod
	def contract_for(cls, params: Params) -> StageContract:
		active = params.enabled and params.degrees != 0
		contract = replace(cls.contract, resamples_detector=active, mutates_input=active, no_op=not active)
		if params.detector_context and active:
			contract = replace(contract, required_pad=SkewPadRequirement(params=params),
				window_axes=("Y", "Theta"))
		if params.device == "cuda" and active:
			contract = replace(contract, resources=ResourceHints(preferred_cpus=1, requires_gpu=True),
				runtime_requirements=(RuntimeRequirement(capability="cupy-cuda", package="cupy",
					module="cupy", probe_attributes=("asarray",),
					corrective_action="install a CuPy build compatible with the CUDA runtime"),))
		return contract

	def __init__(self, **params):
		super().__init__(**params)
		if self.contract.resources.requires_gpu:
			self.dispatch = DispatchSpec(DispatchKind.ENGINE, "internal_core_budget",
				reason="the coordinator resamples leased CUDA projections")

	def run(self, state):
		if self.contract.resources.requires_gpu:
			from lftomo.pipeline.execution import run_cuda_projection_segment
			return run_cuda_projection_segment(state, (self,))
		return super().run(state)

	def _matrix(self, state):
		import cv2
		reads = self._window(state, read=True)
		if self.params.detector_context:
			pivot = state.dataset.physical_shape.X / 2 if self.params.center_px is None else self.params.center_px
			center = pivot - reads.pos.X
		else:
			center = reads.internal.shape.X / 2 if self.params.center_px is None else self.params.center_px
		return cv2.getRotationMatrix2D((center, -reads.pos.Y), self.params.degrees, 1.)

	def run_projection(self, image, state):
		if not self.params.enabled or self.params.degrees == 0:
			return None
		import cv2
		reads = self._window(state, read=True)
		border = cv2.BORDER_REPLICATE if self.params.detector_context else cv2.BORDER_CONSTANT
		return cv2.warpAffine(image, self._matrix(state), (reads.internal.shape.X, reads.internal.shape.Y),
			flags=getattr(cv2, _INTERPOLATION[self.params.interpolation]), borderMode=border)

	def cuda_kernel(self, state):
		"""Resample a ``(K, Y, X)`` block of planes, each on its own."""
		from lftomo.prep.affine_cuda import bind_cubic_warp
		reads = self._window(state, read=True)
		warp = bind_cubic_warp(self._matrix(state), reads.internal.shape.extract(Proj))

		# Check the planes this kernel receives: a CUDA normalizer at the head of the span
		# hands float32 device planes on while the host working array is still raw.
		def apply(planes):
			if planes.dtype != np.dtype(np.float32):
				raise TypeError("CUDA affine skew requires float32 projection data")
			return warp(planes)

		return apply


_DISTORTION_MAP = "detector_distortion_map"
_DISTORTION_ROW = "_detector_distortion_row"


def _distortion_active(params) -> bool:
	return params.enabled and any(value != 0 for value in params.coefficients)


def _column_displacement(params, columns: np.ndarray) -> np.ndarray:
	"""Evaluate ``sum_k coefficients[k] * (u - center_px) ** k`` at detector columns ``u``."""

	return np.polynomial.polynomial.polyval(
		np.asarray(columns, dtype=np.float64) - params.center_px, params.coefficients,
	)


@dataclass(frozen=True, kw_only=True)
class DistortionPadRequirement(PadRequirement):
	"""Bound the horizontal source displacement over the physical detector.

	Columns outside the detector are generated, so only physical columns need
	real neighbors. Their largest displacements and the cubic support size the
	read canvas for any detector interval.
	"""

	params: DetectorDistortionStage.Params

	def resolve(self, scan, input_shape, *, physical_shape=None):
		before, after = super().resolve(scan, input_shape, physical_shape=physical_shape)
		if not _distortion_active(self.params):
			return before, after
		if physical_shape is None:
			if scan.detector.columns is None:
				raise ValueError("Detector distortion planning requires physical detector columns")
			width = scan.detector.columns
		else:
			width = physical_shape.X
		displacement = _column_displacement(self.params, np.arange(width))
		leading = int(np.ceil(max(-displacement.min(), 0))) + 2
		trailing = int(np.ceil(max(displacement.max(), 0))) + 2
		return before + ProjOrder(0, 0, leading), after + ProjOrder(0, 0, trailing)


class DetectorDistortionStage(ProjectionStage):
	"""Undo a fixed horizontal detector distortion in physical detector columns.

	``corrected(row, u) = measured(row, u + d(u))`` with
	``d(u) = sum_k coefficients[k] * (u - center_px) ** k``. OpenCV's cubic
	remap reads each detector row on its own and replicates the physical
	detector edge. Generated rows and columns of the write extent copy the
	corrected detector edge.
	"""

	name = "geometry.detector_distortion"
	contract = replace(
		_contract(), extent_sensitive_axes=(),
		produces_artifacts=(_DISTORTION_MAP,),
	)

	class Params(StageParams):
		center_px: FiniteFloat
		coefficients: tuple[FiniteFloat, ...]
		interpolation: Literal["cubic"] = "cubic"
		enabled: bool = True
		device: Literal["cpu", "cuda"] = "cpu"

	@classmethod
	def contract_for(cls, params: Params) -> StageContract:
		if not _distortion_active(params):
			return replace(cls.contract, mutates_input=False, produces_artifacts=(), no_op=True)
		contract = replace(cls.contract, resamples_detector=True,
			required_pad=DistortionPadRequirement(params=params))
		if params.device == "cuda":
			contract = replace(contract, resources=ResourceHints(preferred_cpus=1, requires_gpu=True),
				runtime_requirements=(RuntimeRequirement(capability="cupy-cuda", package="cupy",
					module="cupy", probe_attributes=("asarray",),
					corrective_action="install a CuPy build compatible with the CUDA runtime"),))
		return contract

	def __init__(self, **params):
		super().__init__(**params)
		if self.contract.resources.requires_gpu:
			self.dispatch = DispatchSpec(DispatchKind.ENGINE, "internal_core_budget",
				reason="the coordinator remaps leased CUDA projections")

	def run(self, state):
		if self.contract.resources.requires_gpu:
			from lftomo.pipeline.execution import run_cuda_projection_segment
			return run_cuda_projection_segment(state, (self,))
		return super().run(state)

	def bounded_work_requests(self, input_spec: BufferSpec) -> tuple[BoundedWorkRequest, ...]:
		if not _distortion_active(self.params) or self.params.device == "cuda":
			return ()
		return (BoundedWorkRequest(
			_DISTORTION_ROW, BufferSpec(replace(input_spec.shape.to(ProjOrder), Theta=1, Y=1), input_spec.dtype),
			"detector_distortion_row", required_for_fallback=True, per_worker=True,
		),)

	def _physical(self, state):
		"""Return the physical detector samples of the read window, in the plane it holds."""

		reads = self._window(state, read=True)
		physical = _read_window(state, reads).internal
		return physical.rescope(pos=physical.pos - reads.internal.pos)

	def artifact_requests(self, input_spec) -> tuple[ArtifactRequest, ...]:
		"""OpenCV's x and y maps for one read-canvas row, kept while the canvas columns stay the same."""

		if not _distortion_active(self.params):
			return ()
		reads = self._window(input_spec, read=True)
		canvas = reads.interval("X")
		physical = _read_window(input_spec, reads).interval("X")
		signature = (
			"detector_distortion", self.params.center_px, self.params.coefficients,
			canvas.start.X, canvas.stop.X, physical.start.X, physical.stop.X,
		)
		return (ArtifactRequest(
			_DISTORTION_MAP, BufferSpec(ImgSlice(2, reads.internal.shape.X), np.float32), _DISTORTION_MAP, signature,
		),)

	def prepare_projections(self, state: PipelineState) -> None:
		"""Publish OpenCV's x and y maps for one read-canvas row once per canvas.

		Row 0 holds the physical source column of every canvas column; row 1 is
		zero because each detector row is remapped on its own.
		"""

		requests = self.artifact_requests(self._input(state))
		if not requests:
			return
		request, = requests
		_, _, _, canvas_start, canvas_stop, physical_start, _ = request.signature

		def build(out):
			columns = np.arange(canvas_start, canvas_stop, dtype=np.float64)
			out[0] = columns + _column_displacement(self.params, columns) - physical_start
			out[1] = 0

		run_artifact(state, request, build)

	def run_projection(self, image: np.ndarray, state: PipelineState) -> None:
		if not _distortion_active(self.params):
			return
		import cv2

		columns = self._physical(state).axis_slice("X")
		selection, local = _projection_write_region(state, self)
		maps = buffer_view(state.artifacts[_DISTORTION_MAP])[:, selection[1]]
		# The executor hands each worker its own row, as wide as the read canvas.
		work = state.artifacts[_DISTORTION_ROW]
		written = buffer_view(work)[0][:, selection[1]]
		# Each row is remapped alone so rows never exchange samples, as on CUDA.
		# OpenCV cannot remap a row onto itself, so each row passes through the worker's row.
		for row in image[selection[0]]:
			cv2.remap(row[None, columns], maps[:1], maps[1:], cv2.INTER_CUBIC,
				dst=written, borderMode=cv2.BORDER_REPLICATE)
			row[selection[1]] = written[0]
		_fill_generated_edges(image[selection], local, Proj)

	def cuda_kernel(self, state):
		"""Remap the rows of a ``(K, Y, X)`` block of planes."""
		from lftomo.prep.affine_cuda import bind_cubic_column_remap

		self.prepare_projections(state)
		physical = self._physical(state)
		columns = physical.axis_slice("X")
		selection, local = _projection_write_region(state, self)
		# Every row of the read window passes through the physical columns.
		remap = bind_cubic_column_remap(
			buffer_view(state.artifacts[_DISTORTION_MAP])[0],
			replace(self._window(state, read=True).internal.shape.extract(Proj), X=physical.shape.X),
		)

		def apply(planes):
			# Checked per call: a CUDA normalizer at the span head supplies float32 planes
			# while the host working array still holds the raw input.
			if planes.dtype != np.dtype(np.float32):
				raise TypeError("CUDA detector distortion requires float32 projection data")
			result = remap(planes[..., columns])
			_fill_generated_edges(result[(slice(None), *selection)], local, ProjOrder)
			return result

		return apply


class MovementCorrectStage(Stage):
	"""Apply a linearly increasing detector shift across projection angle."""

	name = "movement_correct.linear_shift"
	contract = _contract()

	class Params(StageParams):
		y: float = 0.0
		x: float = 0.0
		enabled: bool = True
		order: int = Field(default=3, ge=0, le=5)
		mode: Literal[
			"reflect", "grid-mirror", "constant", "grid-constant", "nearest",
			"mirror", "grid-wrap", "wrap",
		] = "constant"
		cval: float = 0.0

		@model_validator(mode="before")
		@classmethod
		def normalize_movement(cls, value):
			if isinstance(value, dict):
				value = dict(value)
				for alias, canonical in (("movement_y", "y"), ("movement_x", "x")):
					if alias in value:
						amount = value.pop(alias)
						if amount is not None:
							value[canonical] = amount
			return value

	@classmethod
	def contract_for(cls, params: Params) -> StageContract:
		active = params.enabled and (params.y != 0 or params.x != 0)
		return replace(
			cls.contract, resamples_detector=active, mutates_input=active, no_op=not active,
			required_pad=PadRequirement(fixed=Proj(
				Y=int(np.ceil(abs(params.y))) if active else 0,
				X=int(np.ceil(abs(params.x))) if active else 0,
			)),
		)

	def run(self, state: PipelineState) -> PipelineState:
		data = _array(state, self.name)
		layout = state.layout
		if not self.params.enabled or (self.params.y == 0 and self.params.x == 0):
			return state
		writes = self._window(state)
		reads = self._window(state, read=True)
		selected = writes.internal.rescope(pos=writes.internal.pos - reads.internal.pos)
		held = state.source_window.with_pad().int_iter("Theta")
		for projection in state.work_indices("Theta"):
			fraction = held[projection] / state.dataset.physical_shape.Theta
			image = data[layout.point_index(
				Theta=projection, Y=reads.internal.axis_slice("Y"), X=reads.internal.axis_slice("X"),
			)]
			result = shift(
				image,
				(self.params.y * fraction, self.params.x * fraction),
				order=self.params.order,
				mode=self.params.mode,
				cval=self.params.cval,
			)
			data[layout.point_index(
				Theta=projection, Y=writes.internal.axis_slice("Y"), X=writes.internal.axis_slice("X"),
			)] = result[selected.axis_slice("Y"), selected.axis_slice("X")]
		return state


class AffineSkewMovementStage(Stage):
	"""Legacy affine correction with an optional fused layout rewrite."""

	name = "geometry.affine_skew_movement"
	contract = _contract()

	class Params(StageParams):
		skew_degrees: float = 0.0
		movement_enabled: bool = False
		movement_y: float = 0.0
		movement_x: float = 0.0
		center_px: float | None = None
		interpolation: Literal["nearest", "linear", "cubic", "lanczos"] = "cubic"
		transition_to: Literal["projection", "sinogram"] | None = None
		pad_x: int = Field(default=0, ge=0)
		pad_mode: Literal["edge", "constant", "reflect", "symmetric"] = "edge"

		@model_validator(mode="before")
		@classmethod
		def normalize_tilt(cls, value):
			if isinstance(value, dict) and "tilt_radians" in value:
				value = dict(value)
				tilt = value.pop("tilt_radians")
				if tilt is not None:
					if value.get("skew_degrees", 0) != 0:
						raise ValueError("provide skew_degrees or tilt_radians, not both")
					# recon_minimal's rotate_xy corrects the recorded detector tilt.
					value["skew_degrees"] = float(np.degrees(-TypeAdapter(float).validate_python(tilt)))
			return value

	@classmethod
	def contract_for(cls, params: Params) -> StageContract:
		active = params.skew_degrees != 0 or (
			params.movement_enabled and (params.movement_y != 0 or params.movement_x != 0)
		)
		pad = PadRequirement(fixed=Proj(
			Y=int(np.ceil(abs(params.movement_y))) if params.movement_enabled else 0,
			X=int(np.ceil(abs(params.movement_x))) if params.movement_enabled else 0,
		))
		if params.transition_to is None:
			return replace(
				cls.contract, resamples_detector=active, mutates_input=active,
				required_pad=pad, no_op=not active and params.pad_x == 0,
			)
		target = ProjOrder if params.transition_to == "projection" else SinoOrder
		source = SinoOrder if target is ProjOrder else ProjOrder
		return replace(
			cls.contract, accepts=(source,), prefers=source, produces=target,
			fused_transition=True, resamples_detector=active, mutates_input=False,
			window_axes=(), required_pad=pad,
		)

	@property
	def target_layout(self):
		return self.contract.produces if self.contract.fused_transition else None

	def output_window(self, source: TomoWindow) -> TomoWindow:
		"""Return the published output canvas for the fused affine transition."""

		return source.with_output_padding(X(self.params.pad_x))

	def output_shape(self, source_shape) -> ProjOrder | SinoOrder:
		"""Return the one canonical target-layout affine allocation shape."""

		expanded = source_shape + X(self.params.pad_x) + X(self.params.pad_x)
		return expanded.to(self.target_layout)

	def output_request(self, input_spec):
		if self.target_layout is None:
			return None
		if input_spec.layout not in (ProjOrder, SinoOrder):
			raise ValueError("fused affine transition requires a known tomography layout")
		if input_spec.layout is self.target_layout:
			raise ValueError("fused affine transition must change layout")
		return OutputRequest(
			buffer_spec=BufferSpec(self.output_shape(input_spec.shape), input_spec.dtype), role="fused_geometry",
		)

	def _transition(self, state):
		return {"fused_layout_transition": {
			"from": state.layout.__name__, "to": self.target_layout.__name__,
			"pad_x": self.params.pad_x, "skew_degrees": self.params.skew_degrees,
		}}

	def _fill_output(self, state, output, executor, input_spec):
		from lftomo.pipeline.execution import _payload, _work_ranges, run_affine_fill_kernel

		executor.submit_all(run_affine_fill_kernel, (
			(state.working_array, output, self, _payload(state), work_range)
			for work_range in _work_ranges(state, "Theta")
		))
		return self._transition(state)

	def run(self, state: PipelineState) -> PipelineState:
		if self.target_layout is None:
			movement = MovementCorrectStage(
				enabled=self.params.movement_enabled,
				y=self.params.movement_y, x=self.params.movement_x,
			)
			skew = SkewCorrectStage(
				degrees=self.params.skew_degrees, center_px=self.params.center_px,
				interpolation=self.params.interpolation,
			)
			for stage in (movement, skew):
				stage.contract = replace(stage.contract, required_pad=replace(
					stage.contract.required_pad, future_pad=self.contract.required_pad.future_pad,
				))
			return skew.run(movement.run(state))
		if state.backend.name != "numpy":
			raise TypeError("geometry.affine_skew_movement currently requires the NumPy backend")
		data = np.asarray(state.working_array)
		if data.ndim != 3:
			raise ValueError("geometry.affine_skew_movement expects a three-dimensional array")
		input_layout = state.layout
		request = self.output_request(self._input(state))
		output_buffer, output = allocate_output(state, request)
		for projection in state.work_indices("Theta"):
			image = data[input_layout.point_index(Theta=projection)]
			transform_affine_projection(
				self, image, state, projection,
				target=output[self.target_layout.point_index(Theta=projection)],
			)
		result = commit_output(state, output_buffer, request)
		result.source_window = self.output_window(state.source_window)
		result.artifacts.update(self._transition(state))
		return result
