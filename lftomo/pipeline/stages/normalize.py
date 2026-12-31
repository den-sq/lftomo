"""Flat- and dark-field normalization stages."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, replace
from typing import Literal

from pydantic import Field, field_validator, model_validator

import numpy as np
from scipy.ndimage import gaussian_filter

from lftomo.calibration import (
	BeamSchedule,
	CalibrationBundle,
	CalibrationBundleRef,
	calibrate_schedule,
	diagnose_beam_change,
	fit_projection_beam,
	optimal_transport_interp,
)
from lftomo.pipeline.core import (
	BoundedWorkRequest, BufferSpec, OutputRequest, PipelineState,
	ResourceHints,
	RuntimeRequirement,
	Stage,
	StageParams,
	StageContract,
	allocate_output,
	commit_output,
)
from lftomo.pipeline.dispatch import DispatchKind, DispatchSpec
from lftomo.pipeline.domains import DataDomain, PRESERVE
from lftomo.storage import LocalArray, buffer_view
from lftomo.util.shapes import FlatFieldOrder, Proj, ProjOrder, SinoOrder, Theta
from lftomo.util.window import TomoWindow
from .read import _fill_generated_edges, _read_window, _release_raw


def _calibration_indices(state: PipelineState, window: TomoWindow, axis: str) -> np.ndarray:
	"""Map window samples to the nearest existing detector calibration samples."""

	return np.clip(
		np.fromiter(window.int_iter(axis), dtype=np.intp), 0, getattr(state.dataset.physical_shape, axis) - 1,
	)


def _prepare_flat_fields(state: PipelineState) -> None:
	"""Fill the declared window scratch from the resolved detector maps."""

	fields = np.asarray(state.scan.metadata["flat_fields"])
	field_buffer = LocalArray(fields, FlatFieldOrder(*fields.shape))
	# Legacy flat_fields carries values but no source geometry. Until its
	# detector interval is explicit, infer one of the historical origins
	# from Y extent so this consumer can derive the current padded-window view.
	# Binding the array to a DataRef would remove this inference and offset code.
	rows = _calibration_indices(state, state.source_window.with_pad(["Y"]), "Y")
	selection = state.dataset.full_window().with_pad(["Y"]).interval("Y")
	if field_buffer.shape.Y == selection.length.Y:
		first = selection.start.Y
	elif field_buffer.shape.Y == state.dataset.physical_shape.Y:
		first = 0
	else:
		raise ValueError(
			"resolved flat_fields do not cover the canonical padded source window"
		)
	if rows[0] < first or rows[-1] >= first + field_buffer.shape.Y:
		raise ValueError(
			"selected flat_fields do not cover the canonical padded source window"
		)
	if field_buffer.shape.X != state.dataset.physical_shape.X:
		raise ValueError("flat_fields must have shape (4, Y, X) matching the working array")
	source = _read_window(state)
	data = buffer_view(state.artifacts["flat_fields"])
	data[:, source.internal.axis_slice("Y"), source.internal.axis_slice("X")] = field_buffer.array()[
		:, source.rescope(pos=replace(source.pos, Y=source.pos.Y - first)).axis_slice("Y"), source.axis_slice("X"),
	]
	_fill_generated_edges(data, source.internal, FlatFieldOrder)


class _NormalizeStage(Stage):
	"""Own one raw-to-working handoff for both serial and process execution."""

	def output_request(self, input_spec):
		return OutputRequest(
			buffer_spec=BufferSpec(input_spec.shape, input_spec.source_window.internal.dtype),
			role="normalized", reuse_from=("normalized", "reconstruction"), retire_input_as="raw_staging",
		)

	def run(self, state):
		return self._run(state, None)

	def _run(self, state, executor):
		from lftomo.pipeline.execution import _prepare_bounded_work, _release_bounded_work

		request = self.output_request(self._input(state))
		working = state
		if state.storage is not None or state.working_array.dtype != request.buffer_spec.dtype:
			output, data = allocate_output(state, request)
			data[...] = np.asarray(state.working_array)
			working = state.with_array(output)
		requests = _prepare_bounded_work(working, (self,), "Theta")
		mask_key = None
		try:
			if any(item.artifact_key == "flat_fields" for item in requests):
				_prepare_flat_fields(working)
			if any(item.artifact_key == "_air_mask" for item in requests):
				mask_key = self.params.air_mask_artifact
				working.artifacts[mask_key] = working.artifacts.pop("_air_mask")
				working.artifacts[mask_key].array()[...] = state.artifacts[mask_key]
			prepare_normalization_dispatch(self, working)
			if executor is None:
				self._normalize(working)
			else:
				results = executor._dispatch_projections(working, self)
				merge_normalization_dispatch(self, working, results)
		finally:
			finish_normalization_dispatch(self, working)
			if mask_key is not None:
				working.artifacts["_air_mask"] = working.artifacts[mask_key]
				working.artifacts[mask_key] = state.artifacts[mask_key]
			_release_bounded_work(working, requests)
		result = commit_output(state, working.working_array, request)
		result.artifacts = working.artifacts
		_release_raw(state)
		return result


class _FlatFieldNormalizeStage(_NormalizeStage):
	def bounded_work_requests(self, input_spec):
		if "flat_fields" not in input_spec.scan.metadata:
			return ()
		fields = np.asarray(input_spec.scan.metadata["flat_fields"])
		shape = input_spec.source_window.internal.with_pad().shape
		return (BoundedWorkRequest(
			"flat_fields", BufferSpec(FlatFieldOrder(fields.shape[0], shape.Y, shape.X), fields.dtype),
			"flat_fields", required_for_fallback=True,
		),)


class WeightedNormalizeStage(_FlatFieldNormalizeStage):
	"""Blend pre/post flat fields into a float32 managed output.

	The working array is in ``ProjOrder`` or ``SinoOrder``. The four flat fields are
	provided through ``Scan.metadata["flat_fields"]`` in pre-gain, post-gain,
	pre-dark, post-dark order.
	"""

	name = "normalize.weighted"
	contract = StageContract(
		produces=PRESERVE,
		accepts_domain=(DataDomain.RAW,),
		produces_domain=DataDomain.TRANSMISSION,
		accepts=(ProjOrder, SinoOrder),
		prefers=ProjOrder,
		mutates_input=False,
		cacheable_prefix=True,
		window_axes=("Y", "Theta"),
		required_metadata=("metadata.flat_fields",),
	)

	class Params(StageParams):
		pre_sub: bool = False
		timing_source: str | None = None
		device: Literal["cpu", "cuda"] = "cpu"

		@model_validator(mode="before")
		@classmethod
		def normalize_pre_subtracted(cls, value):
			if isinstance(value, dict) and "pre_subtracted" in value:
				value = dict(value)
				alias = value.pop("pre_subtracted")
				if alias is not None:
					value["pre_sub"] = alias
			return value

	@classmethod
	def contract_for(cls, params: Params) -> StageContract:
		if params.device == "cpu":
			return cls.contract
		return replace(
			cls.contract,
			resources=ResourceHints(preferred_cpus=1, requires_gpu=True),
			runtime_requirements=(RuntimeRequirement(
				capability="cupy-cuda", package="cupy", module="cupy",
				probe_attributes=("asarray", "asnumpy", "average"),
				corrective_action="install a CuPy build compatible with the CUDA runtime",
			),),
		)

	def __init__(self, **params):
		super().__init__(**params)
		if self.params.device == "cuda":
			self.dispatch = DispatchSpec(
				DispatchKind.ENGINE, "internal_core_budget",
				reason="one coordinator owns the CUDA projection planes and calibration maps",
			)

	def run(self, state: PipelineState) -> PipelineState:
		"""Normalize the assigned projections; on CUDA, as a projection span of its own."""

		if state.backend.name != "numpy":
			raise TypeError("WeightedNormalizeStage currently requires the NumPy backend")
		if self.params.device == "cuda":
			if not state.backend.supports_gpu:
				raise TypeError("CUDA weighted normalization requires a GPU-capable backend")
			from lftomo.pipeline.execution import run_cuda_projection_segment

			return run_cuda_projection_segment(state, (self,))
		return super().run(state)

	def _cuda_source(self, state: PipelineState):
		"""Bind this window's normalization for the CUDA projection span that starts with it.

		Returns the work-dtype host array the span downloads into, the kernel
		``normalize(raw, planes, projections)`` that fills a batch's planes from
		its raw upload, and ``finish()``, which checks the window once its
		batches are done and returns the next state. The output and the
		window's flat-field scratch are the ones ``output_request`` and
		``bounded_work_requests`` declare; the scratch is released once its
		maps are on the device.
		"""
		try:
			import cupy
		except ImportError as error:
			raise RuntimeError("CUDA weighted normalization requires a compatible CuPy build") from error
		from lftomo.pipeline.execution import _prepare_bounded_work, _release_bounded_work
		from lftomo.prep.flat import _ZERO_GAIN_MESSAGE, _weighted_normalize_projection

		layout = state.layout
		writes = self._window(state)
		request = self.output_request(self._input(state))
		output, working = allocate_output(state, request)
		# The span writes the rows the next Stage reads from the raw upload, and
		# no later Stage reads the window's other rows. Only a held margin
		# outside the window keeps the host copy of the raw input.
		if writes.shape != writes.with_pad().shape:
			working[...] = np.asarray(state.working_array)
		requests = _prepare_bounded_work(state, (self,), "Theta")
		try:
			_prepare_flat_fields(state)
			# The window's maps go up once.
			flats = cupy.asarray(_flat_fields(state, working, layout)[FlatFieldOrder.point_index(
				Y=writes.internal.axis_slice("Y"), X=writes.internal.axis_slice("X"),
			)])
		finally:
			_release_bounded_work(state, requests)
		scope = TomoWindow.from_bounds(
			state.dataset.physical_shape, dtype=state.dataset.dtype,
			work_dtype=state.dataset.work_dtype,
		)
		invalid = cupy.zeros((), dtype=bool)

		def normalize(source, target, projections):
			cupy.logical_or(invalid, _weighted_normalize_projection(
				target, source, flats, projections, scope, self.params.pre_sub, array_namespace=cupy,
			), out=invalid)

		def finish():
			# One check per window, after the batches have finished.
			if invalid:
				raise ValueError(_ZERO_GAIN_MESSAGE)
			return commit_output(state, output, request)

		return working, normalize, finish

	def _normalize(self, state: PipelineState) -> PipelineState:
		from lftomo.prep.flat import _weighted_normalize_projection

		if state.backend.name != "numpy":
			raise TypeError("WeightedNormalizeStage currently requires the NumPy backend")

		working = np.asarray(state.working_array)
		layout = state.layout
		writes = self._window(state)
		if working.ndim != 3:
			raise ValueError("weighted-normalize expects a three-dimensional working array")
		flats = _flat_fields(state, working, layout)[FlatFieldOrder.point_index(
			Y=writes.internal.axis_slice("Y"), X=writes.internal.axis_slice("X"),
		)]
		working = working[layout.point_index(Y=writes.internal.axis_slice("Y"), X=writes.internal.axis_slice("X"))]

		scope = TomoWindow.from_bounds(
			state.dataset.physical_shape, dtype=state.dataset.dtype,
			work_dtype=state.dataset.work_dtype,
		)
		held = state.source_window.with_pad().int_iter("Theta")
		for local_index in state.work_indices("Theta"):
			image = working[layout.point_index(Theta=local_index)]
			_weighted_normalize_projection(
				image,
				image,
				flats,
				writes.rescope(
					pos=Theta(held[local_index]),
					shape=Theta(1),
				),
				scope,
				self.params.pre_sub,
			)
		return state


def _flat_fields(state: PipelineState, data: np.ndarray, layout: type) -> np.ndarray:
	flats = buffer_view(state.artifacts["flat_fields"])
	y_size = state.source_window.with_pad().shape.Y
	if flats.shape != (4, y_size, data.shape[layout.axis_of("X")]):
		raise ValueError("flat_fields must have shape (4, Y, X) matching the working array")
	return flats


def _normalize_with_maps(projection: np.ndarray, gain: np.ndarray, dark: np.ndarray,
				pre_subtracted: bool, floor_nonpositive: bool = False,
				floor_value: float = 1.0) -> np.ndarray:
	denominator = gain if pre_subtracted else gain - dark
	denominator = denominator.copy()
	numerator = projection - dark
	if floor_nonpositive:
		numerator = numerator.copy()
		numerator[numerator <= 0] = floor_value
		denominator[denominator <= 0] = floor_value
	zero = denominator == 0
	if zero.any():
		nonzero = np.abs(denominator[~zero])
		if nonzero.size == 0:
			raise ValueError("normalization gain map contains only zeros")
		denominator[zero] = nonzero.min()
	return np.divide(numerator, denominator)


def _tracking_fields(
	state: PipelineState, y_size: int, component_names: dict[str, str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
	source = _read_window(state)
	if source.shape.Y != y_size:
		raise ValueError("calibration rows do not match the canonical source window")
	ref = state.artifacts.get("calibration_bundle")
	if isinstance(ref, CalibrationBundleRef):
		bundle = CalibrationBundle.open(ref.manifest_path)
		return tuple(
			bundle.read_component(
				component_names[name], y_start=source.pos.Y, y_stop=source.interval("Y").stop.Y,
			)[:, source.axis_slice("X")].astype(np.float32)
			for name in ("pre_gain", "post_gain", "pre_dark", "post_dark")
		)
	if "flat_fields" in state.artifacts:
		fields = buffer_view(state.artifacts["flat_fields"])[:, source.internal.axis_slice("Y"), source.internal.axis_slice("X")]
	else:
		raise ValueError("normalize.beam_tracking requires a calibration bundle or legacy flat_fields")
	if fields.shape != (4, y_size, source.shape.X):
		raise ValueError("legacy flat_fields must have shape (4, Y, X) for beam tracking")
	return tuple(fields)


class BeamTrackingNormalizeStage(_FlatFieldNormalizeStage):
	"""Evaluate a calibrated two-flat beam model one projection at a time."""

	name = "normalize.beam_tracking"
	contract = StageContract(
		produces=PRESERVE, accepts=(ProjOrder, SinoOrder), prefers=ProjOrder,
		accepts_domain=(DataDomain.RAW,), produces_domain=DataDomain.TRANSMISSION,
		mutates_input=False, window_axes=("Y", "Theta"),
		cacheable_prefix=True,
		produces_artifacts=("beam_tracking_qc",),
	)

	class Params(StageParams):
		transport_sigma: float = Field(default=12, gt=0)
		schedule: BeamSchedule = Field(default_factory=BeamSchedule)
		fit_schedule: bool = False
		schedule_sample_count: int = Field(default=8, ge=2)
		component_names: dict[str, str] = Field(default_factory=dict, validate_default=True)
		pre_subtracted: bool = False

		@field_validator("schedule", mode="before")
		@classmethod
		def default_schedule(cls, value):
			return BeamSchedule() if value is None else value

		@field_validator("component_names", mode="before")
		@classmethod
		def merge_component_names(cls, value):
			if value is not None and not isinstance(value, Mapping):
				return value
			return {
				"pre_gain": "pre_gain", "post_gain": "post_gain",
				"pre_dark": "pre_dark", "post_dark": "post_dark",
				**(value or {}),
			}

	def bounded_work_requests(self, input_spec):
		if isinstance(input_spec.artifacts.get("calibration_bundle"), CalibrationBundleRef):
			return ()
		return super().bounded_work_requests(input_spec)

	def _normalize(self, state: PipelineState) -> PipelineState:
		if state.backend.name != "numpy":
			raise TypeError("BeamTrackingNormalizeStage currently requires the NumPy backend")
		data = np.asarray(state.working_array)
		layout = state.layout
		if data.ndim != 3:
			raise ValueError("normalize.beam_tracking expects a three-dimensional array")
		writes = self._window(state)
		read_window = _read_window(state)
		source = _read_window(state, writes)
		rows = _calibration_indices(state, writes, "Y") - source.pos.Y
		columns = _calibration_indices(state, writes, "X") - source.pos.X
		selection = source.internal.rescope(pos=source.internal.pos - read_window.internal.pos)
		pre_gain, post_gain, pre_dark, post_dark = (
			field[selection.axis_slice("Y"), selection.axis_slice("X")] for field in _tracking_fields(
				state, read_window.shape.Y, self.params.component_names,
			)
		)
		projection_count = state.dataset.physical_shape.Theta
		held = state.source_window.with_pad().int_iter("Theta")
		fit = getattr(self, "_dispatch_schedule_fit", None)
		schedule = self.params.schedule if fit is None else fit.schedule
		gain_at = optimal_transport_interp(
			pre_gain, post_gain, transport_sigma=self.params.transport_sigma, schedule=schedule,
		)
		data = data[layout.point_index(Y=writes.internal.axis_slice("Y"), X=writes.internal.axis_slice("X"))]
		for local_index in state.work_indices("Theta"):
			global_index = held[local_index]
			fraction = global_index / max(projection_count - 1, 1)
			beam_time = float(schedule(fraction))
			gain = gain_at(fraction)[rows[:, None], columns]
			# Schedules may legitimately extrapolate beam structure. Dark fields do
			# not carry that motion model, so keep them within measured endpoints.
			dark_time = float(np.clip(beam_time, 0, 1))
			dark = ((1 - dark_time) * pre_dark + dark_time * post_dark)[rows[:, None], columns]
			image = data[layout.point_index(Theta=local_index)]
			image[:] = _normalize_with_maps(
				image, gain, dark, self.params.pre_subtracted, floor_nonpositive=True,
			)
		state.artifacts["beam_tracking_qc"] = {
			"diagnostics": diagnose_beam_change(pre_gain, post_gain),
			"schedule": schedule.__dict__,
			"fit": None if fit is None else {
				"residual_std": fit.residual_std, "air_pixel_count": fit.air_pixel_count,
				"air_fraction": fit.air_fraction, "beam_times": fit.beam_times,
			},
		}
		return state


class BeamKeyframesNormalizeStage(_NormalizeStage):
	"""Normalize from the two physical-time keyframes bracketing each projection."""

	name = "normalize.beam_keyframes"
	contract = StageContract(
		produces=PRESERVE, accepts=(ProjOrder, SinoOrder), prefers=ProjOrder,
		accepts_domain=(DataDomain.RAW,), produces_domain=DataDomain.TRANSMISSION,
		mutates_input=False, window_axes=("Y", "Theta"),
		cacheable_prefix=True,
		produces_artifacts=("beam_keyframe_qc",),
	)

	class Params(StageParams):
		component: str = "beam_keyframes"
		dark_component: str | None = None
		transport_sigma: float = 12
		maximum_gap: float | None = None

	def _normalize(self, state: PipelineState) -> PipelineState:
		data = np.asarray(state.working_array)
		layout = state.layout
		writes = self._window(state)
		rows = _calibration_indices(state, writes, "Y")
		columns = _calibration_indices(state, writes, "X")
		data = data[layout.point_index(Y=writes.internal.axis_slice("Y"), X=writes.internal.axis_slice("X"))]
		ref = state.artifacts.get("calibration_bundle")
		if not isinstance(ref, CalibrationBundleRef):
			raise ValueError("normalize.beam_keyframes requires a selected calibration bundle")
		bundle = CalibrationBundle.open(ref.manifest_path)
		component = bundle.component(self.params.component)
		if component.time_axis is None:
			raise ValueError("beam keyframes require an explicit time axis")
		if component.time_axis.kind == "timestamp_seconds":
			times = state.artifacts.get("projection_times")
			if times is None:
				raise ValueError("physical-time keyframes require projection_times artifacts")
			times = np.asarray(times, dtype=float)
			if len(times) != data.shape[layout.axis_of("Theta")]:
				raise ValueError("projection_times must match the current Theta window")
		else:
			times = None
		dark = 0.0 if self.params.dark_component is None else bundle.read_component(
			self.params.dark_component, y_start=rows[0], y_stop=rows[-1] + 1,
		)[rows[:, None] - rows[0], columns]
		maximum_seen_gap = 0.0
		held = state.source_window.with_pad().int_iter("Theta")
		for local_index in state.work_indices("Theta"):
			time = (
				float(held[local_index])
				if times is None else times[local_index]
			)
			bracket = bundle.read_time_bracket(
				self.params.component, float(time), y_start=rows[0], y_stop=rows[-1] + 1,
			)
			gap = bracket.after_time - bracket.before_time
			maximum_seen_gap = max(maximum_seen_gap, gap)
			if self.params.maximum_gap is not None and gap > self.params.maximum_gap:
				raise ValueError(
					f"projection time {time} lies in keyframe gap {gap}, exceeding {self.params.maximum_gap}"
				)
			average = 0.5 * (np.log(np.clip(bracket.before, 1e-6, None))
				+ np.log(np.clip(bracket.after, 1e-6, None)))
			transport = gaussian_filter(
				np.log(np.clip(bracket.after, 1e-6, None))
				- np.log(np.clip(bracket.before, 1e-6, None)), self.params.transport_sigma,
			)
			gain = np.exp(average + (bracket.weight - 0.5) * transport)[rows[:, None] - rows[0], columns]
			image = data[layout.point_index(Theta=local_index)]
			image[:] = _normalize_with_maps(image, gain, dark, False, floor_nonpositive=True)
		state.artifacts["beam_keyframe_qc"] = {
			"component": self.params.component, "maximum_gap_seen": maximum_seen_gap,
			"observability": "events wholly inside a keyframe gap cannot be recovered",
		}
		return state


class BeamBasisFitNormalizeStage(_NormalizeStage):
	"""Fit a low-dimensional external beam library from air in each projection."""

	name = "normalize.beam_basis_fit"
	contract = StageContract(
		produces=PRESERVE, accepts=(ProjOrder, SinoOrder), prefers=ProjOrder,
		accepts_domain=(DataDomain.RAW,), produces_domain=DataDomain.TRANSMISSION,
		mutates_input=False, window_axes=("Y", "Theta"),
		cacheable_prefix=True,
		consumes_artifacts=("calibration_bundle",), produces_artifacts=("beam_basis_qc",),
	)

	class Params(StageParams):
		component: str = "beam_basis"
		detector_component: str | None = None
		air_mask_artifact: str = "air_mask"
		air_threshold: float = Field(default=0.95, gt=0, le=1)
		minimum_air_pixels: int = Field(default=100, gt=0)
		minimum_air_fraction: float = Field(default=0.005, gt=0, le=1)
		trim_sigma: float = Field(default=4.0, gt=0)
		erode: int = Field(default=1, ge=0)
		iterations: int = Field(default=4, ge=1)
		exposure_quantile: float = Field(default=0.2, ge=0, le=1)
		edge_quantile: float = Field(default=0.85, ge=0, le=1)
		maximum_fit_residual: float = Field(default=0.08, gt=0)
		maximum_out_of_basis: float = Field(default=0.75, gt=0)
		maximum_basis_condition: float = Field(default=1e6, gt=0)
		maximum_contamination_fraction: float = Field(default=0.5, gt=0)
		maximum_coefficient_extrapolation: float = Field(default=1.0, gt=0)
		fail_on_qc: bool = True

	def bounded_work_requests(self, input_spec):
		mask = input_spec.artifacts.get(self.params.air_mask_artifact)
		if not isinstance(mask, np.ndarray) or mask.ndim != 3:
			return ()
		return (BoundedWorkRequest(
			"_air_mask", BufferSpec(input_spec.source_window.internal.with_pad().shape.to(input_spec.layout),
				mask.dtype), "air_mask",
		),)

	def _mask(self, state: PipelineState, layout: type, index: int, shape: tuple[int, int]):
		value = state.artifacts.get(self.params.air_mask_artifact)
		if value is None:
			return None
		value = np.asarray(buffer_view(value), dtype=bool)
		if value.ndim == 2:
			mask = value
		elif value.ndim == 3:
			mask = value[layout.point_index(Theta=index)]
		else:
			raise ValueError(f"{self.params.air_mask_artifact} must be a 2-D or 3-D mask")
		if mask.shape != shape:
			raise ValueError(f"{self.params.air_mask_artifact} does not match the active detector window")
		return mask

	def _normalize(self, state: PipelineState) -> PipelineState:
		if state.backend.name != "numpy":
			raise TypeError("BeamBasisFitNormalizeStage currently requires the NumPy backend")
		data = np.asarray(state.working_array)
		layout = state.layout
		if data.ndim != 3:
			raise ValueError("normalize.beam_basis_fit expects a three-dimensional array")
		ref = state.artifacts.get("calibration_bundle")
		if not isinstance(ref, CalibrationBundleRef):
			raise ValueError("normalize.beam_basis_fit requires a selected calibration bundle")
		bundle = CalibrationBundle.open(ref.manifest_path)
		descriptor = bundle.component(self.params.component)
		if descriptor.kind != "beam_basis" or descriptor.coordinate_frame != "beam":
			raise ValueError("beam-basis component must have kind='beam_basis' in beam coordinates")
		writes = self._window(state)
		rows = _calibration_indices(state, writes, "Y")
		columns = _calibration_indices(state, writes, "X")
		data = data[layout.point_index(Y=writes.internal.axis_slice("Y"), X=writes.internal.axis_slice("X"))]
		basis = bundle.read_component(
			self.params.component, y_start=rows[0], y_stop=rows[-1] + 1,
		)
		if basis.shape[2] != state.dataset.physical_shape.X:
			raise ValueError("beam-basis X extent is incompatible with the active detector window")
		basis = basis[:, rows[:, None] - rows[0], columns]
		detector = None if self.params.detector_component is None else bundle.read_component(
			self.params.detector_component, y_start=rows[0], y_stop=rows[-1] + 1,
		)[rows[:, None] - rows[0], columns]
		if self.params.detector_component is not None:
			detector_descriptor = bundle.component(self.params.detector_component)
			if (detector_descriptor.kind != "detector_static"
					or detector_descriptor.coordinate_frame != "detector"):
				raise ValueError(
					"detector component must have kind='detector_static' in detector coordinates"
				)
		metadata = descriptor.metadata
		training_min = np.asarray(metadata.get("training_coefficient_min", []), dtype=float)
		training_max = np.asarray(metadata.get("training_coefficient_max", []), dtype=float)
		qcs, coefficients, violations = [], [], []
		for index in state.work_indices("Theta"):
			image = data[layout.point_index(Theta=index)]
			mask = self._mask(state, layout, index, state.source_window.with_pad().shape.extract(Proj).as_tuple())
			fit = fit_projection_beam(
				image, basis, detector=detector,
				air_mask=None if mask is None else mask[writes.internal.axis_slice("Y"), writes.internal.axis_slice("X")],
				air_threshold=self.params.air_threshold,
				minimum_air_pixels=self.params.minimum_air_pixels,
				minimum_air_fraction=self.params.minimum_air_fraction,
				trim_sigma=self.params.trim_sigma, erode=self.params.erode, n_iter=self.params.iterations,
				exposure_quantile=self.params.exposure_quantile,
				edge_quantile=self.params.edge_quantile,
			)
			coefficient_extrapolation = 0.0
			if training_min.shape == fit.coefficients.shape == training_max.shape:
				span = np.maximum(training_max - training_min, 1e-12)
				outside = np.maximum(training_min - fit.coefficients, fit.coefficients - training_max)
				coefficient_extrapolation = float(np.max(np.maximum(outside, 0) / span))
			contamination = max(fit.qc.rejected_fraction, fit.qc.edge_overlap_fraction)
			projection_violations = []
			for failed, label in (
				(fit.qc.fit_residual > self.params.maximum_fit_residual, "fit_residual"),
				(fit.qc.out_of_basis > self.params.maximum_out_of_basis, "out_of_basis"),
				(fit.qc.basis_condition > self.params.maximum_basis_condition, "basis_condition"),
				(contamination > self.params.maximum_contamination_fraction, "mask_contamination"),
				(coefficient_extrapolation > self.params.maximum_coefficient_extrapolation,
					"coefficient_extrapolation"),
			):
				if failed:
					projection_violations.append(label)
			if projection_violations and self.params.fail_on_qc:
				raise ValueError(
					f"beam-basis fit failed QC for projection {index}: "
					+ ", ".join(projection_violations)
				)
			image[:] = fit.transmission
			coefficients.append(fit.coefficients)
			violations.append(projection_violations)
			qcs.append({
				**asdict(fit.qc), "coefficient_extrapolation": coefficient_extrapolation,
				"mask_source": "auto" if self.params.air_mask_artifact not in state.artifacts else "supplied",
				"violations": projection_violations,
			})
		coefficient_array = np.asarray(coefficients)
		state.artifacts["beam_basis_qc"] = {
			"component": self.params.component,
			"training_coverage": descriptor.compatibility.training_coverage,
			"training_relative_residual": metadata.get("training_relative_residual"),
			"projections": qcs,
			"coefficient_std": coefficient_array.std(axis=0).tolist(),
			"maximum_coefficient_step": float(np.max(np.linalg.norm(
				np.diff(coefficient_array, axis=0), axis=1,
			))) if len(coefficient_array) > 1 else 0.0,
			"violating_projection_count": sum(bool(value) for value in violations),
			"basis_scope": "only beam states represented by training_coverage are supported",
			"mask_assumption": (
				"robust trimming assumes candidate-mask air pixels are the majority; "
				"fit and coefficient QC guard gross contamination"
			),
		}
		state.artifacts["_beam_basis_coefficients"] = coefficient_array
		state.artifacts["_beam_basis_violations"] = violations
		return state


class ThetaSwitchNormalizeStage(_FlatFieldNormalizeStage):
	"""Use pre/post calibration fields with midpoint switching or linear blending."""

	name = "normalize.theta_switch"
	contract = StageContract(
		produces=PRESERVE,
		accepts=(ProjOrder, SinoOrder),
		prefers=ProjOrder,
		accepts_domain=(DataDomain.RAW,),
		produces_domain=DataDomain.TRANSMISSION,
		mutates_input=False,
		cacheable_prefix=True,
		window_axes=("Y", "Theta"),
		required_metadata=("metadata.flat_fields",),
	)

	class Params(StageParams):
		gain_averaging: bool = False
		pre_subtracted: bool = False
		pre_gain: str | None = None
		post_gain: str | None = None
		pre_dark: str | None = None
		post_dark: str | None = None
		floor_nonpositive: bool = False
		floor_value: float = 1.0

	def _normalize(self, state: PipelineState) -> PipelineState:
		if state.backend.name != "numpy":
			raise TypeError("ThetaSwitchNormalizeStage currently requires the NumPy backend")
		data = np.asarray(state.working_array)
		layout = state.layout
		if data.ndim != 3:
			raise ValueError("normalize.theta_switch expects a three-dimensional tomography array")
		writes = self._window(state)
		flats = _flat_fields(state, data, layout)[
			FlatFieldOrder.point_index(Y=writes.internal.axis_slice("Y"), X=writes.internal.axis_slice("X"))
		]
		pre_gain, post_gain, pre_dark, post_dark = flats
		data = data[layout.point_index(Y=writes.internal.axis_slice("Y"), X=writes.internal.axis_slice("X"))]
		total_count = state.dataset.physical_shape.Theta
		held = state.source_window.with_pad().int_iter("Theta")
		for local_projection in state.work_indices("Theta"):
			projection = held[local_projection]
			if self.params.gain_averaging:
				weight = projection / total_count
				gain = pre_gain * (1 - weight) + post_gain * weight
				dark = pre_dark * (1 - weight) + post_dark * weight
			elif projection > total_count / 2:
				gain, dark = post_gain, post_dark
			else:
				gain, dark = pre_gain, pre_dark
			image = data[layout.point_index(Theta=local_projection)]
			image[:] = _normalize_with_maps(
				image, gain, dark, self.params.pre_subtracted,
				self.params.floor_nonpositive, self.params.floor_value,
			)
		return state


class TaperBlendedNormalizeStage(ThetaSwitchNormalizeStage):
	"""Phase-contrast lineage's linear pre/post gain and dark blending."""

	name = "normalize.taper_blended"

	class Params(ThetaSwitchNormalizeStage.Params):
		pre_weight: Literal["linear"] = "linear"
		post_weight: Literal["linear"] = "linear"
		gain_averaging: Literal[True] = True
		gain_movement_enabled: Literal[False] = False




def prepare_normalization_dispatch(stage: Stage, state: PipelineState) -> None:
	"""Perform normalization work that requires the complete projection window."""

	from .beam_band_shift import BeamBandShiftNormalizeStage

	if isinstance(stage, BeamBandShiftNormalizeStage):
		stage.prepare(state)
		return
	if not isinstance(stage, BeamTrackingNormalizeStage) or not stage.params.fit_schedule:
		return
	data = np.asarray(state.working_array)
	layout = state.layout
	read_window = _read_window(state)
	source = _read_window(state, stage._window(state))
	selection = source.internal.rescope(pos=source.internal.pos - read_window.internal.pos)
	pre_gain, post_gain, _pre_dark, _post_dark = (
		field[selection.axis_slice("Y"), selection.axis_slice("X")] for field in _tracking_fields(
			state, read_window.shape.Y, stage.params.component_names,
		)
	)
	data = data[layout.point_index(Y=source.internal.axis_slice("Y"), X=source.internal.axis_slice("X"))]
	projection_count = state.dataset.physical_shape.Theta
	held = state.source_window.with_pad().int_iter("Theta")
	assigned = np.fromiter(state.work_indices("Theta"), dtype=np.intp)
	indices = assigned[np.unique(
		np.linspace(0, len(assigned) - 1, stage.params.schedule_sample_count).astype(int),
	)]
	fractions = np.asarray([held[int(index)] for index in indices]) / max(projection_count - 1, 1)
	stage._dispatch_schedule_fit = calibrate_schedule(
		np.stack([data[layout.point_index(Theta=int(index))] for index in indices]),
		fractions, pre_gain, post_gain,
	)


def finish_normalization_dispatch(stage: Stage, state: PipelineState) -> None:
	"""Retire temporary calibration preparation after success or failure."""

	from .beam_band_shift import BeamBandShiftNormalizeStage

	if isinstance(stage, BeamBandShiftNormalizeStage):
		stage.finish(state)
	if hasattr(stage, "_dispatch_schedule_fit"):
		del stage._dispatch_schedule_fit


def merge_normalization_dispatch(
	stage: Stage, state: PipelineState, results: list[dict],
) -> None:
	"""Merge ordered per-projection artifacts into the serial Stage contract."""

	if isinstance(stage, BeamBasisFitNormalizeStage) and results:
		qcs = [item["beam_basis_qc"] for item in results]
		coefficients = np.concatenate([
			np.asarray(item["_beam_basis_coefficients"]) for item in results
		], axis=0)
		violations = [
			value for item in results
			for value in item["_beam_basis_violations"]
		]
		merged = dict(qcs[0])
		merged["projections"] = [
			projection for qc in qcs for projection in qc["projections"]
		]
		merged["coefficient_std"] = coefficients.std(axis=0).tolist()
		merged["maximum_coefficient_step"] = (
			float(np.max(np.linalg.norm(np.diff(coefficients, axis=0), axis=1)))
			if len(coefficients) > 1 else 0.0
		)
		merged["violating_projection_count"] = sum(bool(value) for value in violations)
		state.artifacts["beam_basis_qc"] = merged
		return
	if isinstance(stage, BeamKeyframesNormalizeStage) and results:
		qcs = [item["beam_keyframe_qc"] for item in results]
		merged = dict(qcs[0])
		merged["maximum_gap_seen"] = max(item["maximum_gap_seen"] for item in qcs)
		state.artifacts["beam_keyframe_qc"] = merged
		return
	if isinstance(stage, BeamTrackingNormalizeStage) and results:
		merged = dict(results[0]["beam_tracking_qc"])
		state.artifacts["beam_tracking_qc"] = merged
		return
	for artifacts in results:
		state.artifacts.update(artifacts)
