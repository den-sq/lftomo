"""Calibration-driven vertical beam texture normalization."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

import numpy as np
from scipy.ndimage import gaussian_filter1d, spline_filter

from lftomo.calibration import CalibrationBundle, CalibrationBundleRef
from lftomo.pipeline.core import (
	ArtifactRequest, BoundedWorkRequest, BufferSpec, PipelineState, ResourceHints, RuntimeRequirement,
	StageContract, StageParams, allocate_output, commit_output, run_artifact,
)
from lftomo.pipeline.dispatch import DispatchKind, DispatchSpec
from lftomo.pipeline.domains import DataDomain, PRESERVE
from lftomo.storage import buffer_view
from lftomo.util.shapes import Proj, ProjOrder, SinoOrder
from lftomo.util.window import TomoWindow
from .normalize import _NormalizeStage
from .read import _read_window


_ROW_BLOCK = 64


class _RowSpline:
	"""Evaluate SciPy's nearest-mode cubic spline at rows ``i * scale + offset``.

	``columns`` holds spline coefficients already evaluated at the output
	columns. The four-tap row pass reproduces ``affine_transform(order=3,
	mode="nearest", prefilter=False)`` exactly, in float64 row blocks
	accumulated in the caller's ``acc`` and ``tap`` work.
	"""

	def __init__(self, columns: np.ndarray, scale: float, offset: float, rows: int,
			acc: np.ndarray, tap: np.ndarray, *, array_namespace=np):
		self.columns = columns
		self.xp = array_namespace
		# Keep the existing float64 coordinate/weight arithmetic on the host;
		# a device receives those exact coefficients, not another model evaluation.
		y = np.arange(rows) * scale + offset
		base = np.floor(y)
		t = y - base
		self.start = base.astype(np.intp) - 1
		self.weights = (
			(1 - t) ** 3 / 6, (3 * t**3 - 6 * t**2 + 4) / 6,
			(-3 * t**3 + 3 * t**2 + 3 * t + 1) / 6, t**3 / 6,
		)
		if array_namespace is not np:
			self.start = array_namespace.asarray(self.start)
			self.weights = tuple(array_namespace.asarray(weight) for weight in self.weights)
		self.acc, self.tap = acc, tap

	def __call__(self, lo: int, hi: int, out: np.ndarray) -> None:
		"""Write output rows ``lo:hi`` into ``out``."""

		rows = self.columns.shape[0]
		xp = self.xp
		a, b = self.acc[:hi - lo], self.tap[:hi - lo]
		for j, weight in enumerate(self.weights):
			target = a if j == 0 else b
			xp.take(self.columns, xp.clip(self.start[lo:hi] + j, 0, rows - 1), axis=0, out=target)
			target *= weight[lo:hi, None]
			if j:
				a += b
		out[...] = a


_PREPARED = "_beam_band_shift_prepared"
_WORK = "_beam_band_shift_work"
_ENDPOINT = ("dark", "gain", "texture", "spline")
_PLANES = tuple(f"beam_band_shift_{key}" for key in (
	*_ENDPOINT, "residual", *(f"post_{key}" for key in _ENDPOINT),
))


@dataclass
class _Prepared:
	"""Temporary derived fields; the bundle still owns all measured facts."""

	bundle: CalibrationBundle
	spline_window: TomoWindow


class BeamBandShiftNormalizeStage(_NormalizeStage):
	"""Apply the measured dy/m schedule to an X-smoothed log white field.

	Full detector calibration planes preserve cubic spline boundary conditions
	across row selections. Projection reads need no additional context. SciPy
	filters write into managed buffers; their internal line work is library-owned.
	A measured post-flat endpoint adds its own planes and is blended in
	chronologically.
	"""

	name = "normalize.beam_band_shift"
	contract = StageContract(
		produces=PRESERVE, accepts=(ProjOrder, SinoOrder), prefers=ProjOrder,
		accepts_domain=(DataDomain.RAW,), produces_domain=DataDomain.TRANSMISSION,
		mutates_input=False, window_axes=("Y", "Theta"), cacheable_prefix=True,
		consumes_artifacts=("calibration_bundle",),
		# Calibration planes, persistent across windows; the residual and the
		# post-flat endpoint exist only when the bundle has them.
		produces_artifacts=_PLANES,
	)

	class Params(StageParams):
		schedule_component: str = "beam_schedule"
		device: Literal["cpu", "cuda"] = "cpu"

	@classmethod
	def contract_for(cls, params: Params) -> StageContract:
		if params.device == "cpu":
			return cls.contract
		return replace(
			cls.contract,
			resources=ResourceHints(preferred_cpus=1, requires_gpu=True),
			runtime_requirements=(RuntimeRequirement(
				capability="cupy-cuda", package="cupy", module="cupy",
				probe_attributes=("asarray", "asnumpy", "take", "exp"),
				corrective_action="install a CuPy build compatible with the CUDA runtime",
			),),
		)

	def __init__(self, **params):
		super().__init__(**params)
		if self.params.device == "cuda":
			self.dispatch = DispatchSpec(
				DispatchKind.ENGINE, "internal_core_budget",
				reason="one coordinator owns transient CUDA calibration and projection arrays",
			)

	def _geometry(self, input_spec):
		plane = input_spec.dataset.physical_shape.extract(Proj)
		window = TomoWindow(plane, plane.make_with(0), plane.make_with(0), plane.make_with(1), np.float32)
		ref = input_spec.artifacts.get("calibration_bundle")
		if not isinstance(ref, CalibrationBundleRef):
			# Structural validation accepts artifact names without their values.
			return window, None, None
		bundle = CalibrationBundle.open(ref.manifest_path)
		model = bundle.component(self.params.schedule_component).band_shift
		if model is None:
			raise ValueError("beam schedule requires a typed band_shift model")
		return window, bundle, model

	def artifact_requests(self, input_spec):
		window, bundle, model = input_spec._geometry
		signature = None if model is None else (
			"beam_band_shift", str(bundle.ref.manifest_path), self.params.schedule_component,
			model.white_component, model.dark_component, model.residual_component,
			float(model.sigma_x), window.shape.as_tuple(),
			None if model.post is None else model.post.model_dump_json(),
		)
		plane = BufferSpec(window.shape, np.float32)
		spline = BufferSpec(window.with_output_padding(Proj(12, 0)).shape, np.float64)
		keys = _PLANES if model is not None and model.post is not None else _PLANES[:len(_ENDPOINT) + 1]
		return tuple(
			ArtifactRequest(key, spline if key.endswith("spline") else plane, key, signature)
			for key in keys
		)

	def bounded_work_requests(self, input_spec: BufferSpec) -> tuple[BoundedWorkRequest, ...]:
		if self.params.device == "cuda":
			# Device blocks are numerical-library temporaries, not CPU worker work.
			return ()
		# Each projection is warped and applied in row blocks, so a worker needs
		# one block, not a detector-sized warp plane per projection. One float64
		# request holds the two spline accumulators and, as float32, the warp and
		# line blocks.
		shape = input_spec.shape.to(ProjOrder)
		block = replace(shape, Theta=1, Y=3 * min(_ROW_BLOCK, shape.Y))
		return (BoundedWorkRequest(
			_WORK, BufferSpec(block, np.float64), "beam_band_shift_work",
			required_for_fallback=True, per_worker=True,
		),)

	def prepare(self, state: PipelineState) -> None:
		if state.backend.name != "numpy":
			raise TypeError(f"{self.name} requires the NumPy backend")
		input_spec = self._input(state)
		window, bundle, model = input_spec._geometry
		if bundle is None:
			raise ValueError(f"{self.name} requires a selected calibration bundle")
		requests = {item.artifact_key: item for item in self.artifact_requests(input_spec)}
		plane = window.shape
		# scipy.ndimage prefilters nearest-mode cubic interpolation after a
		# twelve-sample edge extension. Prepare the same coefficients once.
		spline_window = window.with_output_padding(Proj(12, 12))
		state.artifacts[_PREPARED] = _Prepared(bundle, spline_window)
		try:
			def publish(key, build):
				request = requests[f"beam_band_shift_{key}"]
				return run_artifact(state, request, build)

			def read_map(name, kind, target):
				component = bundle.component(name)
				if component.kind != kind or component.payload.axes != ("Y", "X"):
					raise ValueError(f"{name!r} must be a {kind} (Y, X) component")
				region = bundle.compatibility(name).region
				if region is not None and (region.x_start != 0 or region.width != plane.X):
					raise ValueError("band-shift calibration must cover the detector columns")
				if component.payload.shape != plane.as_tuple():
					raise ValueError(f"{name!r} must be a finite full-detector field")
				# The bundle's HDF5 adapter materializes each selection. Read at
				# most 64 rows so loading never creates another full detector plane.
				stop = window.interval("Y").stop.Y
				for start in range(window.pos.Y, stop, 64):
					chunk = window.rescope(pos=Proj(start, window.pos.X),
						shape=Proj(min(64, stop - start), plane.X))
					values = bundle.read_component(name,
						y_start=chunk.pos.Y, y_stop=chunk.interval("Y").stop.Y)
					if not np.isfinite(values).all():
						raise ValueError(f"{name!r} must be a finite full-detector field")
					target[chunk.index] = values

			def prepare_endpoint(white_name, dark_name, prefix=""):
				dark = publish(prefix + "dark", lambda out: read_map(dark_name, "dark", out))

				def build_gain(out):
					read_map(white_name, "detector_static", out)
					np.subtract(out, dark, out=out)
					np.maximum(out, 1, out=out)

				gain = publish(prefix + "gain", build_gain)

				def build_texture(out):
					np.log(gain, out=out)
					gaussian_filter1d(out, model.sigma_x, axis=1, output=out, mode="nearest")

				texture = publish(prefix + "texture", build_texture)

				def build_spline(coefficients):
					# The edge-extended spline canvas is a temporary of this build.
					padded = np.empty(spline_window.shape.as_tuple())
					inner = window.rescope(pos=window.pos - spline_window.pos).index
					padded[inner] = texture
					y_slice, x_slice = inner
					padded[:y_slice.start, x_slice] = texture[:1]
					padded[y_slice.stop:, x_slice] = texture[-1:]
					padded[:, :x_slice.start] = padded[:, x_slice.start:x_slice.start + 1]
					padded[:, x_slice.stop:] = padded[:, x_slice.stop - 1:x_slice.stop]
					spline_filter(padded, order=3, output=padded, mode="nearest")
					# Every projection samples the spline at integer columns, where the
					# cubic B-spline reduces to the fixed (1, 4, 1) / 6 stencil. Apply
					# the column pass once; projections then only interpolate rows.
					x0 = x_slice.start
					np.multiply(padded[:, x0:x0 + plane.X], 4, out=coefficients)
					np.add(padded[:, x0 - 1:x0 - 1 + plane.X], coefficients, out=coefficients)
					coefficients += padded[:, x0 + 1:x0 + 1 + plane.X]
					coefficients /= 6

				# Rows keep the spline window's edge extension; columns are already
				# evaluated at the detector's integer columns.
				publish(prefix + "spline", build_spline)

			prepare_endpoint(model.white_component, model.dark_component)
			if model.post is not None:
				prepare_endpoint(model.post.white_component, model.post.dark_component, "post_")
			if model.residual_component is not None:
				publish("residual", lambda out: read_map(model.residual_component, "beam_residual", out))
		except BaseException:
			self.finish(state)
			raise

	def finish(self, state: PipelineState) -> None:
		# The prepared planes are run artifacts; their owner retires them.
		state.artifacts.pop(_PREPARED, None)

	def run(self, state: PipelineState) -> PipelineState:
		"""Normalize each prepared plane; on CUDA, as a projection span of its own."""

		if self.params.device == "cuda":
			if not state.backend.supports_gpu:
				raise TypeError("CUDA beam normalization requires a GPU-capable backend")
			from lftomo.pipeline.execution import run_cuda_projection_segment

			return run_cuda_projection_segment(state, (self,))
		return super().run(state)

	def _cuda_source(self, state: PipelineState):
		"""Bind this window's normalization for the CUDA projection span that starts with it.

		Returns the work-dtype host array the span downloads into, the kernel
		``normalize(raw, planes, projections)`` that fills a batch's planes from
		its raw upload, and ``finish()``, which returns the next state once the
		batches are done. The output is the one ``output_request`` declares.
		"""
		try:
			import cupy
		except ImportError as error:
			raise RuntimeError("CUDA beam normalization requires a compatible CuPy build") from error
		owned_preparation = _PREPARED not in state.artifacts
		if owned_preparation:
			self.prepare(state)
		try:
			writes = self._window(state)
			request = self.output_request(self._input(state))
			output, working = allocate_output(state, request)
			# The span writes the rows the next Stage reads from the raw upload, and
			# no later Stage reads the window's other rows. Only a held margin
			# outside the window keeps the host copy of the raw input.
			if writes.shape != writes.with_pad().shape:
				working[...] = np.asarray(state.working_array)
			rows = min(_ROW_BLOCK, writes.shape.Y)
			# A call-local device block, selected map adapters and the full spline
			# adapter; the span owns the projection planes. Host calibration
			# artifacts remain authoritative and reusable.
			normalize = self._bind(state, cupy, cupy.empty((3 * rows, writes.shape.X), dtype=cupy.float64))
		except BaseException:
			if owned_preparation:
				self.finish(state)
			raise

		def kernel(raw, planes, projections):
			if planes is not raw:
				planes[...] = raw
			for image, source_index in zip(planes, projections.int_iter("Theta")):
				normalize(image, source_index)

		def finish():
			if owned_preparation:
				self.finish(state)
			return commit_output(state, output, request)

		return working, kernel, finish

	def _normalize(self, state: PipelineState) -> PipelineState:
		data = np.asarray(state.working_array)
		writes = self._window(state)
		data = data[state.layout.point_index(Y=writes.internal.axis_slice("Y"), X=writes.internal.axis_slice("X"))]
		# The executor hands each worker its own per-worker blocks.
		normalize = self._bind(state, np, buffer_view(state.artifacts[_WORK])[0])
		held = state.source_window.with_pad().int_iter("Theta")
		for index in state.work_indices("Theta"):
			normalize(data[state.layout.point_index(Theta=index)], held[index])
		return state

	def _bind(self, state: PipelineState, xp, work):
		"""Return ``normalize(image, source_index)`` for a plane of the write window, on ``xp`` arrays.

		``image`` holds the raw counts of projection ``source_index`` of the scan
		and receives its transmission in place. ``work`` holds the two float64
		spline accumulators and, as float32, the warp and line blocks.
		"""

		prepared = state.artifacts[_PREPARED]
		model = prepared.bundle.component(self.params.schedule_component).band_shift
		writes = self._window(state)
		source = _read_window(state, writes)
		rows = min(_ROW_BLOCK, writes.shape.Y)
		acc, tap = work[:rows, :source.shape.X], work[rows:2 * rows, :source.shape.X]
		warped, lines = work[2 * rows:].view(np.float32).reshape(2, rows, writes.shape.X)[:, :, :source.shape.X]
		selection = source.axis_slice("Y"), source.axis_slice("X")

		def plane(key):
			return buffer_view(state.artifacts[f"beam_band_shift_{key}"])

		gain, dark, texture = (xp.asarray(plane(key)[selection]) for key in ("gain", "dark", "texture"))
		# np.take on a strided view copies the whole plane per row block.
		columns = xp.ascontiguousarray(xp.asarray(plane("spline")[:, selection[1]]))
		residual = None if model.residual_component is None else xp.asarray(plane("residual")[selection])
		if model.post is not None:
			post_dark, post_gain, post_texture = (
				xp.asarray(plane(key)[selection]) for key in ("post_dark", "post_gain", "post_texture")
			)
			post_columns = xp.ascontiguousarray(xp.asarray(plane("post_spline")[:, selection[1]]))
			# Call-local logarithm of the selected post gain; calibration facts
			# and full detector spline planes remain managed run artifacts.
			post_log_gain = xp.log(post_gain)
		kept = source.internal.rescope(pos=source.internal.pos - writes.internal.pos)

		def normalize(image, source_index):
			projection = int(state.dataset.acquisition_indices[source_index])
			bracket = prepared.bundle.read_time_bracket(self.params.schedule_component, projection)
			if bracket.before_time != projection and bracket.after_time != projection:
				raise ValueError(f"beam schedule has no measurement for projection {projection}")
			dy, magnification = bracket.before if bracket.before_time == projection else bracket.after
			if not np.isfinite((dy, magnification)).all() or magnification <= 0:
				raise ValueError(f"invalid beam shift/stretch for projection {projection}")
			spline = _RowSpline(
				columns, 1 / magnification,
				model.source_y(source.pos.Y, dy, magnification) - prepared.spline_window.pos.Y,
				source.shape.Y, acc, tap, array_namespace=xp,
			)
			scale = None if residual is None else float(np.clip(dy / model.dy_end, 0, model.s_max))
			if model.post is not None:
				# Compose current -> pre-reference -> measured post-flat pose.
				post_spline = _RowSpline(
					post_columns, model.post.magnification / magnification,
					model.yc + model.post.dy + model.post.magnification * (
						model.source_y(source.pos.Y, dy, magnification) - model.yc
					) - prepared.spline_window.pos.Y,
					source.shape.Y, acc, tap, array_namespace=xp,
				)
				# Motion is measured independently at every acquisition slot.
				# Only unexplained amplitude/static drift and dark offset use
				# chronological endpoint blending, with no air-pixel fit.
				fraction = source_index / max(state.dataset.physical_shape.Theta - 1, 1)
			for lo in range(0, source.shape.Y, _ROW_BLOCK):
				hi = min(source.shape.Y, lo + _ROW_BLOCK)
				block = warped[:hi - lo]
				spline(lo, hi, block)
				xp.subtract(block, texture[lo:hi], out=block)
				xp.exp(block, out=block)
				if residual is not None:
					line = lines[:hi - lo]
					xp.multiply(residual[lo:hi], scale, out=line)
					xp.exp(line, out=line)
					xp.multiply(block, line, out=block)
				xp.multiply(block, gain[lo:hi], out=block)
				rows = image[kept.axis_slice("Y"), kept.axis_slice("X")][lo:hi]
				if model.post is not None:
					line = lines[:hi - lo]
					post_spline(lo, hi, line)
					line -= post_texture[lo:hi]
					line += post_log_gain[lo:hi]
					xp.log(block, out=block)
					block *= 1 - fraction
					line *= fraction
					block += line
					xp.exp(block, out=block)
					xp.subtract(post_dark[lo:hi], dark[lo:hi], out=line)
					line *= fraction
					line += dark[lo:hi]
					xp.subtract(rows, line, out=rows)
				else:
					xp.subtract(rows, dark[lo:hi], out=rows)
				xp.divide(rows, block, out=rows)
			rows = kept.axis_slice("Y")
			image[:rows.start] = image[rows.start]
			image[rows.stop:] = image[rows.stop - 1]
			kept_columns = kept.axis_slice("X")
			image[:, :kept_columns.start] = image[:, kept_columns.start:kept_columns.start + 1]
			image[:, kept_columns.stop:] = image[:, kept_columns.stop - 1:kept_columns.stop]

		return normalize
