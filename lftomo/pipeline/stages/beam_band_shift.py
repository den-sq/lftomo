"""Calibration-driven vertical beam texture normalization."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Literal

import numpy as np
from scipy.ndimage import gaussian_filter1d, spline_filter

from lftomo.calibration import CalibrationBundle, CalibrationBundleRef
from lftomo.pipeline.core import BoundedWorkRequest, BufferSpec, PipelineState, ResourceHints, RuntimeRequirement, Stage, StageContract, StageParams, run_artifact
from lftomo.pipeline.dispatch import DispatchKind, DispatchSpec
from lftomo.pipeline.domains import DataDomain, PRESERVE
from lftomo.storage import TypedBuffer, buffer_view
from lftomo.util.shapes import Proj, ProjOrder, SinoOrder
from lftomo.util.window import TomoWindow
from .normalize import _finish_normalization, _normalization_output
from .read import _fill_generated_edges, _read_window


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
_PLANES = tuple(f"beam_band_shift_{key}" for key in (
	"dark", "gain", "texture", "spline", "residual",
	"post_dark", "post_gain", "post_texture", "post_spline",
))


@dataclass
class _Prepared:
	"""Temporary derived fields; the bundle still owns all measured facts."""

	bundle: CalibrationBundle
	window: TomoWindow
	spline_window: TomoWindow
	buffers: dict[str, TypedBuffer] = field(default_factory=dict)


class BeamBandShiftNormalizeStage(Stage):
	"""Apply the measured dy/m schedule to an X-smoothed log white field.

	Full detector calibration planes preserve cubic spline boundary conditions
	across row selections. Projection reads need no additional context. SciPy
	filters write into managed buffers; their internal line work is library-owned.
	"""

	name = "normalize.beam_band_shift"
	contract = StageContract(
		produces=PRESERVE, accepts=(ProjOrder, SinoOrder), prefers=ProjOrder,
		accepts_domain=(DataDomain.RAW,), produces_domain=DataDomain.TRANSMISSION,
		mutates_input=False, window_axes=("Y", "Theta"), cacheable_prefix=True,
		consumes_artifacts=("calibration_bundle",),
		# Calibration planes, persistent across windows; the residual exists
		# only when the bundle has one.
		produces_artifacts=_PLANES,
		managed_artifacts=_PLANES,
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
		ref = state.artifacts.get("calibration_bundle")
		if not isinstance(ref, CalibrationBundleRef):
			raise ValueError(f"{self.name} requires a selected calibration bundle")
		bundle = CalibrationBundle.open(ref.manifest_path)
		descriptor = bundle.component(self.params.schedule_component)
		model = descriptor.band_shift
		if model is None:
			raise ValueError("beam schedule requires a typed band_shift model")
		plane = state.dataset.physical_shape.extract(Proj)
		window = TomoWindow(plane, plane.make_with(0), plane.make_with(0), plane.make_with(1), np.float32)
		# scipy.ndimage prefilters nearest-mode cubic interpolation after a
		# twelve-sample edge extension. Prepare the same coefficients once.
		spline_window = window.with_output_padding(Proj(12, 12))
		prepared = _Prepared(bundle, window, spline_window)
		state.artifacts[_PREPARED] = prepared
		# Every plane depends only on the calibration and the detector plane, so
		# a windowed run builds them once and later windows reuse them.
		signature = (
			"beam_band_shift", str(ref.manifest_path), self.params.schedule_component,
			model.white_component, model.dark_component, model.residual_component,
			float(model.sigma_x), plane.as_tuple(),
			None if model.post is None else model.post.model_dump_json(),
		)
		try:
			def publish(key, build, geometry=window, dtype=np.float32):
				values = run_artifact(
					state, f"beam_band_shift_{key}", signature, geometry.shape, dtype, build,
				)
				prepared.buffers[key] = state.artifacts[f"beam_band_shift_{key}"]
				return values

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
				publish(prefix + "spline", build_spline, window.with_output_padding(Proj(12, 0)), np.float64)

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
		return self._normalize(state, np)

	def _cuda_source(self, state: PipelineState):
		"""Bind this window's normalization for the CUDA projection span that starts with it.

		Returns the work-dtype host array the span downloads into, the kernel
		``normalize(raw, planes, projections)`` that fills a batch's planes from
		its raw upload, and ``finish()``, which returns the next state once the
		batches are done.
		"""
		try:
			import cupy
		except ImportError as error:
			raise RuntimeError("CUDA beam normalization requires a compatible CuPy build") from error
		return self._normalize(state, cupy)

	def _normalize(self, state: PipelineState, xp):
		"""Normalize each assigned projection on the host, or bind its normalization for the CUDA span.

		With NumPy, return the next state; with CuPy, what ``_cuda_source`` returns.
		"""
		from lftomo.pipeline.execution import _prepare_bounded_work, _release_bounded_work

		owned_preparation = _PREPARED not in state.artifacts
		if owned_preparation:
			self.prepare(state)
		requests = ()
		try:
			if xp is np and _WORK not in state.artifacts:
				requests = _prepare_bounded_work(state, (self,), "Theta")
			writes = self._window(state)
			# On CUDA the span writes the rows the next Stage reads from the raw
			# upload, and no later Stage reads the window's other rows. Only a held
			# margin outside the window keeps the host copy of the raw input.
			output, working = _normalization_output(
				state, fill=xp is np or writes.shape != writes.with_pad().shape,
			)
			prepared = state.artifacts[_PREPARED]
			model = prepared.bundle.component(self.params.schedule_component).band_shift
			source = _read_window(state, writes)
			rows = min(_ROW_BLOCK, writes.shape.Y)
			# CPU workers receive managed blocks. CUDA owns one call-local block,
			# selected map adapters, and the full spline adapter; the span owns
			# the projection planes. Host calibration artifacts remain
			# authoritative and reusable.
			work = (
				buffer_view(state.artifacts[_WORK])[0] if xp is np
				else xp.empty((3 * rows, writes.shape.X), dtype=xp.float64)
			)
			acc, tap = work[:rows, :source.shape.X], work[rows:2 * rows, :source.shape.X]
			warped, lines = work[2 * rows:].view(np.float32).reshape(2, rows, writes.shape.X)[:, :, :source.shape.X]
			selection = source.axis_slice("Y"), source.axis_slice("X")
			gain, dark, texture = (xp.asarray(buffer_view(prepared.buffers[key])[selection]) for key in ("gain", "dark", "texture"))
			# np.take on a strided view copies the whole plane per row block.
			columns = xp.ascontiguousarray(xp.asarray(buffer_view(prepared.buffers["spline"])[:, selection[1]]))
			residual = None if "residual" not in prepared.buffers else xp.asarray(buffer_view(prepared.buffers["residual"])[selection])
			if model.post is not None:
				post_dark, post_gain, post_texture = (
					xp.asarray(buffer_view(prepared.buffers[key])[selection])
					for key in ("post_dark", "post_gain", "post_texture")
				)
				post_columns = xp.ascontiguousarray(xp.asarray(buffer_view(prepared.buffers["post_spline"])[:, selection[1]]))
				# Call-local logarithm of the selected post gain; calibration facts
				# and full detector spline planes remain managed run artifacts.
				post_log_gain = xp.log(post_gain)
			kept = source.internal.rescope(pos=source.internal.pos - writes.internal.pos)

			def normalize(image, source_index):
				"""Normalize ``image``, a plane of the write window, as projection ``source_index`` of the scan."""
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
				_fill_generated_edges(image, kept, Proj)

			if xp is not np:
				def kernel(raw, planes, projections):
					if planes is not raw:
						planes[...] = raw
					for image, source_index in zip(planes, projections.int_iter("Theta")):
						normalize(image, source_index)

				# The kernel holds the selected maps; the prepared planes stay run artifacts.
				return working, kernel, lambda: _finish_normalization(state, output)
			data = working[state.layout.point_index(Y=writes.internal.axis_slice("Y"), X=writes.internal.axis_slice("X"))]
			held = state.source_window.with_pad().int_iter("Theta")
			for index in state.work_indices("Theta"):
				normalize(data[state.layout.point_index(Theta=index)], held[index])
		finally:
			_release_bounded_work(state, requests)
			if owned_preparation:
				self.finish(state)
		return _finish_normalization(state, output)
