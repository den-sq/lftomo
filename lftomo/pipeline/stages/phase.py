"""Propagation-based phase-retrieval stages."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable, Literal

import numpy as np
from pydantic import Field, model_validator
from scipy.fft import next_fast_len

from lftomo.pipeline.core import (
	ArtifactRequest, BoundedWorkRequest, BufferSpec,
	PadRequirement,
	PipelineState,
	ProjectionStage,
	ResourceHints,
	RuntimeRequirement,
	Stage,
	StageContract,
	StageParams,
	run_artifact,
)
from lftomo.pipeline.domains import DataDomain, PRESERVE
from lftomo.pipeline.dispatch import DispatchKind, DispatchSpec
from lftomo.prep.phase import (
	_wavelength,
	negative_log as _negative_log,
	phase_fft_window,
	phase_frequency_squared,
	single_material_filter,
	slope_denominator,
)
from lftomo.storage import buffer_view
from lftomo.util.shapes import ImgSlice, IntIter, ProjOrder, Y
from .read import _fill_generated_edges, _read_window


@dataclass(frozen=True)
class PaganinPadRequirement(PadRequirement):
	"""Four decay lengths per side by default, or Fresnel padding without alpha or slope."""

	alpha: float | None = None
	slope: float | None = None
	phase_fft_passes: int = 1
	pad_decay_lengths: float = 4.0

	def __post_init__(self):
		super().__post_init__()
		if self.phase_fft_passes < 1:
			raise ValueError("phase FFT passes must be positive")
		if not 0 < self.pad_decay_lengths < np.inf:
			raise ValueError("pad_decay_lengths must be positive and finite")

	def resolve(self, scan, input_shape, *, physical_shape=None):
		before, after = super().resolve(scan, input_shape, physical_shape=physical_shape)
		wavelength = _wavelength(float(scan.energy_keV))
		fresnel = np.pi * wavelength * float(scan.ssd_cm) / (float(scan.pixel_size_um) * 1e-4) ** 2
		alpha = self.alpha if self.slope is None else 4 * np.pi * self.slope / (wavelength * 1e-2)
		needed = int(np.ceil(fresnel)) if alpha is None else 2 * int(
			np.ceil(self.pad_decay_lengths * np.sqrt(alpha * fresnel) / (2 * np.pi))
		)
		length = input_shape + self.future_pad[0] + self.future_pad[1]
		added = ProjOrder(0, *(
			next_fast_len(getattr(length, axis) + needed) - getattr(length, axis)
			for axis in ("Y", "X")
		))
		leading = added // added.make_with(2)
		passes = added.make_with(self.phase_fft_passes)
		return before + leading * passes, after + (added - leading) * passes


@dataclass(frozen=True, kw_only=True)
class BacPadRequirement(PadRequirement):
	"""Three BAC decay lengths on each side, rounded to the FFT extent."""

	alpha: float

	def resolve(self, scan, input_shape, *, physical_shape=None):
		before, after = super().resolve(scan, input_shape, physical_shape=physical_shape)
		needed = 2 * int(np.ceil(3 / np.sqrt(self.alpha)))
		length = input_shape + self.future_pad[0] + self.future_pad[1]
		added = ProjOrder(0, *(
			next_fast_len(getattr(length, axis) + needed) - getattr(length, axis)
			for axis in ("Y", "X")
		))
		leading = added // added.make_with(2)
		return before + leading, after + added - leading


def _managed_phase_filter(
	state: PipelineState, request: ArtifactRequest, values: Callable[[], np.ndarray],
) -> np.ndarray:
	"""Publish the read canvas's Fourier filter as a shared run artifact."""

	def build(out):
		out[...] = values()

	return run_artifact(state, request, build)


# Planes per float32 Paganin transform on CUDA. A cuFFT plan's work area grows
# with its batch, and CuPy's plan cache keeps it after the span: about 20
# bytes per sample and direction for a width with a large prime factor, such
# as 11,905 = 5 x 2,381, and 4 for a smooth one. Four planes ran within 7% of
# a 31-plane transform on an RTX A6000; their plan pair holds 165 MiB on a
# 90 x 11,905 canvas and 32 MiB on the 88 x 11,760 one of an AAA588 span.
_CUDA_FFT_PLANES = 4


def _phase_precision(params) -> str:
	"""Fourier filter precision; Stages without the parameter keep float64."""

	return getattr(params, "precision", "float64")


def _paganin_filter_shape(shape, precision: str) -> ImgSlice:
	"""Allocation of the alpha transfer for a read canvas.

	float64 keeps the full complex spectrum of the original transform pair;
	float32 holds the half spectrum of single-precision real transforms.
	"""
	return ImgSlice(shape.Y, shape.X if precision == "float64" else shape.X // 2 + 1)


def _resolved_phase_filter(state: PipelineState, request: ArtifactRequest) -> np.ndarray:
	_, shape, alpha, energy_kev, pixel_size_um, ssd_cm, _precision = request.signature
	columns = request.buffer_spec.shape.X
	return _managed_phase_filter(
		state, request,
		# The float32 half spectrum is the float64 transfer rounded once.
		lambda: _paganin_transfer(
			shape, alpha=alpha, energy_kev=energy_kev, pixel_size_um=pixel_size_um, ssd_cm=ssd_cm,
		)[:, :columns],
	)


def prepare_phase_filter(stage: Stage, state: PipelineState) -> None:
	"""Create one shared filter before projection workers are dispatched."""

	input_spec = stage._input(state)
	requests = stage.artifact_requests(input_spec)
	if not requests:
		return
	request, = requests
	if getattr(stage.params, "slope", None) is None:
		_resolved_phase_filter(state, request)
	else:
		_resolved_slope_filter(state, request)
		if "phase_envelope" in state.artifacts:
			_prepare_material_envelope(stage, state)


def _slope_geometry(shape, pad):
	window = phase_fft_window((shape.Y, shape.X), pad)
	canvas = window.with_pad().shape
	return window, ImgSlice(canvas.Y, canvas.X // 2 + 1)


def slope_filter_shape(shape, pad: bool) -> ImgSlice:
	"""Derive the shared real-frequency allocation from its canonical canvas."""
	return _slope_geometry(shape, pad)[1]


def _slope_matches(previous, signature):
	return (
		previous[0] == "slope" and previous[2:] == signature[2:]
		and previous[1].shape == signature[1].shape
		and previous[1].pad_before == signature[1].pad_before
		and previous[1].pad_after == signature[1].pad_after
	)


def _slope_filter_request(input_spec, slope, precision: str = "float64"):
	window, shape = input_spec._geometry
	scan = input_spec.scan
	return ArtifactRequest(
		"phase_filter", BufferSpec(shape, np.dtype(precision)), "phase_filter",
		("slope", window, scan.pixel_size_um * 1e-6, scan.ssd_cm * 1e-2, slope, precision),
		matches=_slope_matches,
	)


def _resolved_slope_filter(state: PipelineState, request: ArtifactRequest) -> np.ndarray:
	_, window, pixel_m, distance_m, slope, _precision = request.signature
	return _managed_phase_filter(
		state, request, lambda: slope_denominator(window, pixel_m, distance_m, slope),
	)


def _prepare_material_envelope(stage: Stage, state: PipelineState) -> None:
	"""Normalize the config boundary once into the window's owned envelope."""

	value = np.asarray(stage.params.envelope_m)
	physical = state.dataset.physical_shape
	exist = _read_window(state)
	full = np.broadcast_to(value, physical.as_tuple())
	selected = full[tuple(exist.axis_slice(axis) for axis in ("Theta", "Y", "X"))]
	selected = selected.transpose(tuple(ProjOrder.axis_of(axis) for axis in state.working_array.shape.names))
	target = buffer_view(state.artifacts["phase_envelope"])
	target[tuple(exist.internal.axis_slice(axis) for axis in state.working_array.shape.names)] = selected
	_fill_generated_edges(target, exist.internal, state.layout)


def _material_envelope(stage, state: PipelineState):
	value = state.artifacts.get("phase_envelope")
	if value is None:
		return stage.params.envelope_m if stage.params.material_alpha else None
	return buffer_view(value)[state.layout.point_index(Theta=0)]


def _slope_filtered(stage: Stage, state: PipelineState, image: np.ndarray) -> np.ndarray:
	return single_material_filter(
		image, state.scan.pixel_size_um * 1e-6, state.scan.ssd_cm * 1e-2,
		stage.params.slope, material_alpha=stage.params.material_alpha,
		envelope=_material_envelope(stage, state), pad=stage.params.fft_pad,
		denominator=buffer_view(state.artifacts["phase_filter"]), workers=1,
	)


_BAC_RUNTIME_REQUIREMENT = RuntimeRequirement(
	capability="bac",
	package="hotopy",
	module="hotopy.holo",
	probe_attributes=("BronnikovAidedCorrection",),
	corrective_action="install lftomo with the bac extra in this interpreter",
)


PLANCK_CONSTANT = 6.58211928e-19  # keV s
SPEED_OF_LIGHT = 299792458e2  # cm / s


def _wavelength_cm(energy_kev: float) -> float:
	return 2 * np.pi * PLANCK_CONSTANT * SPEED_OF_LIGHT / energy_kev


def _angular_frequency_squared(shape: tuple[int, int], pixel_size_cm: float) -> np.ndarray:
	"""Return the intentional DFT-bin angular grid documented in issue #199."""

	return phase_frequency_squared(
		phase_fft_window(shape, pad=False), pixel_size_cm, real=False, angular=True,
	)


def _paganin_transfer(
	shape: tuple[int, int],
	*,
	alpha: float,
	energy_kev: float,
	pixel_size_um: float,
	ssd_cm: float,
) -> np.ndarray:
	"""Return the Paganin Fourier transfer array for one projection shape."""

	pixel_size_cm = pixel_size_um / 10_000
	wavelength = _wavelength_cm(energy_kev)
	w2 = _angular_frequency_squared(shape, pixel_size_cm)
	return 1 / (1 + ssd_cm * alpha * wavelength * w2 / (4 * np.pi))


def _paganin_filter(image, transfer, *, array_namespace=np):
	"""Return the transmission-like result of the Paganin Fourier filter.

	A float64 ``transfer`` is the full spectrum of one ``(Y, X)`` image: the
	complex transform pair runs as it always has, so ``precision: float64``
	reproduces earlier outputs. A float32 ``transfer`` is the half spectrum of
	real transforms over the last two axes, which keep single precision for a
	float32 image and accept a ``(K, Y, X)`` batch.
	"""

	xp = array_namespace
	if transfer.dtype == np.float64:
		return xp.real(xp.fft.ifft2(xp.fft.fft2(image) * transfer))
	if xp is np:
		import scipy.fft as fft
	else:
		import cupyx.scipy.fft as fft
	spectrum = fft.rfft2(image)
	spectrum *= transfer
	return fft.irfft2(spectrum, s=image.shape[-2:], overwrite_x=True)


def _bac_filter_kernel(shape: tuple[int, int], alpha: float) -> np.ndarray:
	"""Return HoToPy BAC's dimensionless regularized Laplace kernel."""

	qy = 2 * np.pi * np.fft.fftfreq(shape[0])
	qx = 2 * np.pi * np.fft.fftfreq(shape[1])
	w2 = np.add.outer(np.square(qy), np.square(qx))
	return w2 / (w2 + alpha)


_QC_ROWS = 128


def _resolved_bac_kernel(state, request) -> np.ndarray:
	"""Publish BAC's half-spectrum kernel once per shape and ``alpha``.

	The kernel is real and even, so the real-input transform's half spectrum
	carries the complete filter.
	"""

	_, shape, alpha = request.signature

	def build(out):
		out[...] = _bac_filter_kernel(shape, alpha)[:, :shape[1] // 2 + 1]

	return run_artifact(state, request, build)


def _bac_corrected_transmission(
	image: np.ndarray,
	*,
	kernel: np.ndarray,
	gamma: float,
) -> np.ndarray:
	"""Return BAC's corrected transmission before HoToPy's terminal ``-log``.

	``kernel`` is the half-spectrum filter from ``_resolved_bac_kernel``.
	"""

	import scipy.fft

	# The offset is subtracted in the input precision, as HoToPy and the previous
	# full-spectrum path do, before the double-precision transform.
	spectrum = scipy.fft.rfft2((image - 1).astype(np.float64, copy=False))
	spectrum *= kernel
	correction = scipy.fft.irfft2(spectrum, s=image.shape)
	del spectrum
	# 1 - gamma * (-c), computed in place: (gamma * c) + 1 is the same IEEE value.
	correction *= gamma
	correction += 1
	# Finiteness is checked for the completed write rows by the Stage, which
	# can report every projection's count. Preserve the existing positive-
	# transmission requirement before the split negative-log consumer.
	with np.errstate(divide="ignore", invalid="ignore"):
		corrected = np.divide(image, correction, out=correction)
	if np.any(np.isfinite(corrected) & (corrected <= 0)):
		raise ValueError(
			"phase.bac_correction produced non-positive or non-finite transmission; "
			"adjust alpha/gamma or the input-clipping policy"
		)
	return corrected


def _phase_filter_request(shape, scan, alpha, precision: str = "float64"):
	"""The alpha transfer for a read canvas of ``shape``, at the filter's precision (``_paganin_filter_shape``)."""
	return ArtifactRequest(
		"phase_filter", BufferSpec(_paganin_filter_shape(shape, precision), np.dtype(precision)), "phase_filter",
		("paganin", shape.as_tuple(), float(alpha), float(scan.energy_keV),
			float(scan.pixel_size_um), float(scan.ssd_cm), precision),
	)


class _PaganinParams(StageParams):
	alpha: float = Field(default=0.06, gt=0)
	pad_decay_lengths: float = Field(default=PaganinPadRequirement.pad_decay_lengths, gt=0, allow_inf_nan=False)


class PaganinFilterStage(ProjectionStage):
	"""Apply only Paganin's transmission-preserving Fourier filter."""

	name = "phase.paganin_filter"
	contract = replace(
		ProjectionStage.contract,
		extent_sensitive_axes=("Y", "X"),
		mutates_input=True,
		cacheable_prefix=True,
		window_axes=("Y", "Theta"),
		required_metadata=("energy_keV", "pixel_size_um", "ssd_cm"),
		accepts_domain=(DataDomain.TRANSMISSION,),
		produces_domain=PRESERVE,
		produces_artifacts=("phase_filter",),
		required_pad=PaganinPadRequirement(),
	)

	class Params(_PaganinParams):
		enabled: bool = True
		device: Literal["cpu", "cuda"] = "cpu"
		slope: float | None = Field(default=None, gt=0)
		material_alpha: float = 0.0
		envelope_m: float | list | None = None
		fft_pad: bool = True
		precision: Literal["float32", "float64"] = "float32"

		@model_validator(mode="after")
		def validate_material_line(self):
			if self.device == "cuda" and (
				self.slope is not None or self.material_alpha != 0 or self.envelope_m is not None
			):
				raise ValueError(
					"CUDA Paganin supports the alpha filter only; "
					"slope/material retrieval requires device='cpu'"
				)
			if self.material_alpha != 0 and (self.slope is None or self.envelope_m is None):
				raise ValueError("nonzero material_alpha requires slope and envelope_m")
			if self.envelope_m is not None and self.slope is None:
				raise ValueError("envelope_m requires slope")
			return self

	@classmethod
	def contract_for(cls, params: Params) -> StageContract:
		contract = cls.contract
		if params.device == "cuda":
			if cls.name != "phase.paganin_filter":
				raise ValueError("CUDA execution is supported only by phase.paganin_filter")
			if params.enabled:
				contract = replace(
					contract, resources=ResourceHints(preferred_cpus=1, requires_gpu=True),
					runtime_requirements=(RuntimeRequirement(
						capability="cupy-cuda", package="cupy", module="cupy",
						probe_attributes=("asarray", "asnumpy", "fft"),
						corrective_action="install a CuPy build compatible with the CUDA runtime",
					),),
				)
		if params.enabled:
			return replace(contract, required_pad=PaganinPadRequirement(
				alpha=params.alpha if params.slope is None else None, slope=params.slope,
				pad_decay_lengths=params.pad_decay_lengths,
			))
		return replace(
			cls.contract,
			mutates_input=False,
			required_metadata=(),
			accepts_domain=(DataDomain.TRANSMISSION, DataDomain.ATTENUATION),
			produces_domain=PRESERVE,
			produces_artifacts=(),
			required_pad=PadRequirement(),
			no_op=True,
		)

	def __init__(self, **params):
		super().__init__(**params)
		if self.params.enabled and self.params.device == "cuda":
			self.dispatch = DispatchSpec(
				DispatchKind.ENGINE, "internal_core_budget",
				reason="one coordinator owns transient CUDA arrays and cuFFT work",
			)

	def run(self, state: PipelineState) -> PipelineState:
		if not self.params.enabled or self.params.device == "cpu":
			return super().run(state)
		from lftomo.pipeline.execution import run_cuda_projection_segment

		return run_cuda_projection_segment(state, (self,))

	def cuda_kernel(self, state: PipelineState):
		"""Bind the canonical filter to the device for a batch of ``(K, Y, X)`` planes.

		float32 transforms ``_CUDA_FFT_PLANES`` planes at a time and pads a
		shorter remainder with zero planes, so one cuFFT plan pair per canvas
		serves every batch. float64 keeps the original single-plane transform
		pair, so each plane matches earlier outputs.
		"""
		import cupy

		self.prepare_projections(state)
		transfer = cupy.asarray(buffer_view(state.artifacts["phase_filter"]))
		single = transfer.dtype == np.float64
		chunk = 1 if single else _CUDA_FFT_PLANES

		def apply(planes):
			result = cupy.empty_like(planes)
			for start in range(0, len(planes), chunk):
				block = planes[start:start + chunk]
				count = len(block)
				if single:
					block = block[0]
				elif count < chunk:
					block = cupy.concatenate((block, cupy.zeros((chunk - count, *block.shape[1:]), block.dtype)))
				filtered = _paganin_filter(block, transfer, array_namespace=cupy)
				result[start:start + count] = filtered if single else filtered[:count]
			return result

		return apply

	def prepare_projections(self, state: PipelineState) -> None:
		prepare_phase_filter(self, state)

	def _filter_geometry(self, shape):
		if self.params.slope is None:
			return None, ImgSlice(shape.Y, shape.X)
		return _slope_geometry(shape, self.params.fft_pad)

	def _geometry(self, input_spec):
		return self._filter_geometry(self._window(input_spec, read=True).internal.shape)

	def artifact_requests(self, input_spec):
		if not self.params.enabled:
			return ()
		if self.params.slope is not None:
			return (_slope_filter_request(input_spec, self.params.slope, self.params.precision),)
		_, shape = input_spec._geometry
		return (_phase_filter_request(shape, input_spec.scan, self.params.alpha, self.params.precision),)

	def bounded_work_requests(self, input_spec):
		if not (self.params.enabled and self.params.material_alpha and isinstance(self.params.envelope_m, list)):
			return ()
		shape = input_spec.source_window.internal.with_pad().shape.to(input_spec.layout)
		return (BoundedWorkRequest(
			"phase_envelope", BufferSpec(shape, np.float32), "phase_envelope", required_for_fallback=True,
		),)

	def phase_filter_shape(self, shape) -> ImgSlice:
		if self.params.slope is None:
			return _paganin_filter_shape(shape, self.params.precision)
		return self._filter_geometry(shape)[1]

	def run_projection(self, image: np.ndarray, state: PipelineState) -> np.ndarray | None:
		if not self.params.enabled:
			return None
		if self.params.slope is not None:
			return _slope_filtered(self, state, image)
		transfer = buffer_view(state.artifacts["phase_filter"])
		return _paganin_filter(image, transfer)


class NegativeLogStage(ProjectionStage):
	"""Perform the single terminal conversion from transmission to attenuation."""

	name = "phase.negative_log"
	contract = replace(
		ProjectionStage.contract,
		extent_sensitive_axes=(),
		mutates_input=True,
		cacheable_prefix=True,
		window_axes=("Y", "Theta", "X"),
		accepts_domain=(DataDomain.TRANSMISSION,),
		produces_domain=DataDomain.ATTENUATION,
	)

	class Params(StageParams):
		epsilon: float | None = Field(default=1e-8, gt=0)
		maximum: float | None = Field(default=None, gt=0)
		enabled: bool = True
		invert: bool = False

		@model_validator(mode="after")
		def validate_bounds(self):
			if self.epsilon is not None and self.maximum is not None and self.maximum < self.epsilon:
				raise ValueError("negative-log maximum must not be smaller than epsilon")
			return self

	@classmethod
	def contract_for(cls, params: Params) -> StageContract:
		if params.enabled:
			return cls.contract
		return replace(
			cls.contract,
			mutates_input=False,
			accepts_domain=(DataDomain.TRANSMISSION, DataDomain.ATTENUATION),
			produces_domain=PRESERVE,
			no_op=True,
		)

	def run_projection(self, image: np.ndarray, state: PipelineState) -> np.ndarray | None:
		if not self.params.enabled:
			return None
		return _negative_log(
			image, epsilon=self.params.epsilon, maximum=self.params.maximum,
			invert=self.params.invert,
		)


class BetaScaleStage(Stage):
	"""Apply the wavelength-dependent scale used by coupled phase/absorption."""

	name = "phase.beta_scale"
	contract = replace(
		ProjectionStage.contract,
		extent_sensitive_axes=(),
		mutates_input=True,
		cacheable_prefix=True,
		window_axes=("Y", "Theta", "X"),
		required_metadata=("energy_keV",),
		accepts_domain=(DataDomain.ATTENUATION,),
		produces_domain=PRESERVE,
	)

	class Params(StageParams):
		enabled: bool = True

	@classmethod
	def contract_for(cls, params: Params) -> StageContract:
		if params.enabled:
			return cls.contract
		return replace(
			cls.contract,
			mutates_input=False,
			required_metadata=(),
			accepts_domain=(DataDomain.TRANSMISSION, DataDomain.ATTENUATION),
			no_op=True,
		)

	def run(self, state: PipelineState) -> PipelineState:
		if state.backend.name != "numpy":
			raise TypeError("BetaScaleStage currently requires the NumPy backend")
		data = np.asarray(state.working_array)
		if data.ndim != 3:
			raise ValueError("phase.beta_scale expects a three-dimensional tomography array")
		if not self.params.enabled:
			return state
		writes = self._window(state)
		data[state.work_index()][state.layout.point_index(
			Y=writes.internal.axis_slice("Y"), X=writes.internal.axis_slice("X"),
		)] /= 4 * np.pi / _wavelength_cm(state.scan.energy_keV)
		return state


class PaganinStage(PaganinFilterStage):
	"""Standard single-distance Paganin phase-only retrieval."""

	name = "phase.paganin"
	contract = replace(
		PaganinFilterStage.contract, produces_domain=DataDomain.ATTENUATION,
	)

	class Params(PaganinFilterStage.Params):
		epsilon: float | None = 1e-8
		pad_y: bool = False

		@model_validator(mode="before")
		@classmethod
		def material_line_epsilon(cls, values):
			if values.get("slope") is not None and "epsilon" not in values:
				values = {**values, "epsilon": 1e-6}
			return values

	def run_projection(self, image: np.ndarray, state: PipelineState) -> np.ndarray | None:
		if not self.params.enabled:
			return None
		filtered = super().run_projection(image, state)
		return _negative_log(filtered, epsilon=self.params.epsilon, maximum=None)


class PaganinPhaseAbsorptionStage(ProjectionStage):
	"""Sorotassu's one-shot coupled phase/absorption Paganin retrieval."""

	name = "phase.paganin_phase_absorption"
	contract = replace(
		PaganinFilterStage.contract, produces_domain=DataDomain.ATTENUATION,
	)

	class Params(_PaganinParams):
		epsilon: float | None = 1e-8

	@classmethod
	def contract_for(cls, params: Params) -> StageContract:
		return replace(cls.contract, required_pad=PaganinPadRequirement(
			alpha=params.alpha, pad_decay_lengths=params.pad_decay_lengths,
		))

	def artifact_requests(self, input_spec):
		shape = self._window(input_spec, read=True).internal.shape
		return (_phase_filter_request(ImgSlice(shape.Y, shape.X), input_spec.scan, self.params.alpha),)

	def prepare_projections(self, state: PipelineState) -> None:
		prepare_phase_filter(self, state)

	def run_projection(self, image: np.ndarray, state: PipelineState) -> np.ndarray:
		wavelength = _wavelength_cm(state.scan.energy_keV)
		beta_scale = 4 * np.pi / wavelength
		transfer = buffer_view(state.artifacts["phase_filter"])
		# Corrected-paper branch from dan_scripts/prep/phase.py:22-144.
		transmission = _paganin_filter(image, transfer)
		absorption = _negative_log(
			transmission, epsilon=self.params.epsilon, maximum=0.99999999,
		)
		return absorption / beta_scale


class BACNonFiniteError(ValueError):
	"""BAC failed without replacing output; ``qc`` retains the window's counts."""

	def __init__(self, stage_name: str, qc: dict):
		self.stage_name = stage_name
		self.qc = qc
		failed = [item for item in qc["projections"] if item["nonfinite_count"]]
		super().__init__(
			f"{stage_name} produced non-finite output: "
			+ ", ".join(
				f"projection {item['projection_index']} "
				f"(acquisition {item['acquisition_index']}): {item['nonfinite_count']} pixels"
				for item in failed
			)
		)

	def __reduce__(self):
		return type(self), (self.stage_name, self.qc)


class BronnikovAidedCorrectionFilterStage(ProjectionStage):
	"""Apply BAC while preserving its corrected transmission intermediate."""

	name = "phase.bac_correction"
	contract = replace(
		ProjectionStage.contract,
		extent_sensitive_axes=("Y", "X"),
		mutates_input=True,
		cacheable_prefix=True,
		accepts_domain=(DataDomain.TRANSMISSION,),
		produces_domain=PRESERVE,
		window_axes=("Y", "Theta"),
		produces_artifacts=("bac_qc", "bac_kernel"),
	)

	class Params(StageParams):
		alpha: float = Field(gt=0)
		gamma: float = Field(default=1.0, gt=0)
		enabled: bool = True
		processes: int = Field(default=1, ge=1)
		clip_input: bool = False
		clip_minimum: float = 1e-9
		clip_threshold: float = 2.0
		clip_high_value: float = 1.0

	@classmethod
	def contract_for(cls, params: Params) -> StageContract:
		if params.enabled:
			return replace(
				cls.contract,
				required_pad=BacPadRequirement(alpha=params.alpha),
			)
		return replace(
			cls.contract,
			mutates_input=False,
			accepts_domain=(DataDomain.TRANSMISSION, DataDomain.ATTENUATION),
			produces_domain=PRESERVE,
			produces_artifacts=(),
			no_op=True,
		)

	def finish_projections(self, state: PipelineState) -> PipelineState:
		if not self.params.enabled:
			return state
		data = np.asarray(state.working_array)
		writes = self._window(state)
		counts = []
		for local_index in state.work_indices("Theta"):
			image = data[state.layout.point_index(
				Theta=local_index, Y=writes.internal.axis_slice("Y"), X=writes.internal.axis_slice("X"),
			)]
			# Count in row blocks: QC needs no detector-sized mask, and one
			# call per row made this serial step cost more than the counting.
			finite = sum(
				int(np.count_nonzero(np.isfinite(image[start:start + _QC_ROWS])))
				for start in Y.drange(0, writes.internal.shape.Y, _QC_ROWS).get_iter(IntIter)
			)
			counts.append(writes.internal.shape.Y * writes.internal.shape.X - finite)
		self._publish_qc(state, counts)
		return state

	def _publish_qc(self, state, counts):
		held = state.source_window.with_pad().int_iter("Theta")
		projections = []
		for local_index, count in zip(state.work_indices("Theta"), counts, strict=True):
			source_index = held[local_index]
			projections.append({
				"projection_index": source_index,
				"acquisition_index": int(state.dataset.acquisition_indices[source_index]),
				"nonfinite_count": int(count),
			})
		qc = {
			"stage": self.name, "projections": projections,
			"index_space": "source",
		}
		state.artifacts["bac_qc"] = qc
		if any(item["nonfinite_count"] for item in projections):
			raise BACNonFiniteError(self.name, qc)

	def prepare_projections(self, state: PipelineState) -> None:
		if not self.params.enabled:
			return
		request, = self.artifact_requests(self._input(state))
		_resolved_bac_kernel(state, request)

	def artifact_requests(self, input_spec):
		if not self.params.enabled:
			return ()
		shape = self._window(input_spec, read=True).internal.shape
		return (ArtifactRequest(
			"bac_kernel", BufferSpec(ImgSlice(shape.Y, shape.X // 2 + 1), np.float64), "bac_kernel",
			("bac", (shape.Y, shape.X), float(self.params.alpha)),
		),)

	def _correct(self, image: np.ndarray, state: PipelineState) -> np.ndarray:
		return _bac_corrected_transmission(
			image, kernel=buffer_view(state.artifacts["bac_kernel"]), gamma=self.params.gamma,
		)

	def run_projection(self, image: np.ndarray, state: PipelineState) -> np.ndarray | None:
		if not self.params.enabled:
			return None
		return self._correct(self._clipped(image, np), state)

	def _clipped(self, image, xp):
		if self.params.clip_input:
			image = image.copy()
			image[~xp.isfinite(image)] = self.params.clip_minimum
			image[image <= 0] = self.params.clip_minimum
			image[image >= self.params.clip_threshold] = self.params.clip_high_value
		return image


class BronnikovAidedCorrectionStage(BronnikovAidedCorrectionFilterStage):
	"""Apply hotopy Bronnikov-aided correction to each projection image."""

	name = "phase.bac"
	contract = replace(
		BronnikovAidedCorrectionFilterStage.contract,
		produces_domain=DataDomain.ATTENUATION,
		resources=ResourceHints(cpu_thread_pool="torch"),
		runtime_requirements=(_BAC_RUNTIME_REQUIREMENT,),
		produces_artifacts=("bac_qc", "bac_hotopy_kernel"),
	)

	class Params(BronnikovAidedCorrectionFilterStage.Params):
		invert: bool = False
		device: str | None = None
		floor_output_nonpositive: bool = False
		output_floor_value: float = Field(default=1e-9, gt=0)

	@classmethod
	def contract_for(cls, params: Params) -> StageContract:
		contract = super().contract_for(params)
		if params.enabled:
			return contract
		return replace(
			contract, resources=replace(contract.resources, cpu_thread_pool=None),
		)

	def prepare_projections(self, state: PipelineState) -> None:
		if not self.params.enabled:
			return
		request, = self.artifact_requests(self._input(state))
		_, shape, alpha = request.signature

		def build(out):
			# HoToPy's BronnikovAidedCorrection constructor expression, evaluated
			# in the same order so the published kernel is bit-identical to it.
			qx = np.fft.fftfreq(shape[0], 1 / (2 * np.pi))[:, None]
			qy = np.fft.fftfreq(shape[1], 1 / (2 * np.pi))[None, :]
			laplace_kernel = -(qx**2 + qy**2)
			out[...] = -laplace_kernel / (-laplace_kernel + alpha)

		run_artifact(state, request, build)

	def artifact_requests(self, input_spec):
		if not self.params.enabled:
			return ()
		shape = self._window(input_spec, read=True).internal.shape
		return (ArtifactRequest(
			"bac_hotopy_kernel", BufferSpec(ImgSlice(shape.Y, shape.X), np.float64), "bac_hotopy_kernel",
			("bac_hotopy", (shape.Y, shape.X), float(self.params.alpha)),
		),)

	def _operator(self, state: PipelineState):
		try:
			from hotopy.holo import BronnikovAidedCorrection
		except ImportError as error:
			raise RuntimeError(
				"phase.bac requires the optional hotopy dependency; "
				"install lftomo with the 'bac' extra"
			) from error

		# Wrap the run's published kernel instead of calling the constructor,
		# which would rebuild it. On CPU the kernel setter's torch.as_tensor
		# shares the mapped array. A CUDA span binds it once for the window.
		operator = BronnikovAidedCorrection.__new__(BronnikovAidedCorrection)
		operator.gamma = self.params.gamma
		operator.device = self.params.device
		operator.kernel = buffer_view(state.artifacts["bac_hotopy_kernel"])
		return operator

	def _correct(self, image: np.ndarray, state: PipelineState) -> np.ndarray:
		corrected = np.asarray(self._operator(state)(image), dtype=np.float32)
		return self._finish_bac(corrected, np)

	def _finish_bac(self, corrected, xp):
		if self.params.floor_output_nonpositive:
			corrected[(corrected <= 0) | ~xp.isfinite(corrected)] = self.params.output_floor_value
		if self.params.invert:
			xp.negative(corrected, out=corrected)
		return corrected

	def cuda_kernel(self, state: PipelineState):
		self.prepare_projections(state)
		return _CudaBAC(self, state)


class _CudaBAC:
	"""Run HoToPy on the projection span's device planes, keeping only its QC counts."""

	def __init__(self, stage, state):
		self.stage = stage
		self.operator = stage._operator(state)
		self.counts = []

	def __call__(self, planes):
		import cupy
		import torch

		# DLPack borrows strided views. Keep Torch allocations, the FFTs and
		# their consumers on the span's stream, including on a non-default stream.
		ptr = cupy.cuda.get_current_stream().ptr
		stream = torch.cuda.ExternalStream(ptr) if ptr else torch.cuda.default_stream()
		result = cupy.empty(planes.shape, dtype=cupy.float32)
		with torch.cuda.stream(stream):
			source = torch.from_dlpack(self.stage._clipped(planes, cupy))
			target = torch.from_dlpack(result)
			# Bound Torch's complex FFT temporaries independently of the raw upload.
			for start in range(0, len(planes), _CUDA_FFT_PLANES):
				block = slice(start, start + _CUDA_FFT_PLANES)
				target[block].copy_(self.operator(source[block]))
		return self.stage._finish_bac(result, cupy)

	def observe(self, written):
		"""Count only the samples the span actually wrote, after the working-dtype cast."""
		import cupy

		self.counts.append(cupy.count_nonzero(~cupy.isfinite(written), axis=(1, 2)))

	def finish(self, state):
		import cupy

		counts = cupy.concatenate(self.counts).get() if self.counts else ()
		self.stage._publish_qc(state, counts)
