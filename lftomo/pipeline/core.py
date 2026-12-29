"""Stage and Pipeline ABCs for lftomo reconstruction workflows."""

from __future__ import annotations

from abc import ABC, abstractmethod
from copy import copy
from dataclasses import dataclass, field, replace
from functools import cached_property, partial
import time
from typing import TYPE_CHECKING, Any, Callable, Iterator, Literal, Sequence
import uuid

import numpy as np
from pydantic import BaseModel, ConfigDict

from lftomo.config import Recon, Scan
from lftomo.pipeline.dispatch import _MULTI_STEP_DISPATCH
from lftomo.pipeline.domains import ContractEffect, DataDomain, PRESERVE
from lftomo.storage import CudaBuffer, LocalArray, ManagedBuffer, StorageBackend, TypedBuffer, _RETENTION_PIN, buffer_view
from lftomo.util.shapes import DataRange, DataShape, IntIter, ProjOrder, ReconOrder, SinoOrder

if TYPE_CHECKING:
	from lftomo.pipeline.execution import PipelineExecutor
	from lftomo.pipeline.telemetry import ExecutionSpanObserver
	from lftomo.util.window import TomoDataSet, TomoWindow


@dataclass(frozen=True)
class ResourceHints:
	"""Cooperative resource hints declared by a Stage."""

	preferred_cpus: int | None = None
	requires_gpu: bool = False
	# Native CPU pool used inside a process-dispatched Stage. The executor
	# owns its thread ceiling; the Stage declares only which pool it uses.
	cpu_thread_pool: Literal["torch"] | None = None


@dataclass(frozen=True)
class RuntimeRequirement:
	"""Optional runtime capability required by a Stage implementation.

	The declaration lives with the Stage contract so experiment preflight can
	discover dependencies from the authoritative registry instead of maintaining
	a parallel algorithm-key table.
	"""

	capability: str
	package: str
	module: str
	probe_attributes: tuple[str, ...] = ()
	corrective_action: str = ""


def _canonical_pad(value: DataShape) -> ProjOrder:
	"""Normalize semantic tomography-axis padding without owning its geometry."""

	if not set(value.as_dict()).issubset({"Theta", "Y", "X"}):
		raise ValueError("padding may use only Theta, Y, and X axes")
	if any(component < 0 for component in value.as_dict().values()):
		raise ValueError("axis padding cannot be negative")
	return ProjOrder(Theta=0, Y=0, X=0) + value


@dataclass(frozen=True)
class PadRequirement:
	"""Stage source-context rule resolved to semantic before/after shapes.

	``fixed`` remains the symmetric input. Supplying ``fixed_after`` makes
	``fixed`` the before-side requirement and sets the after side explicitly.
	``future_pad`` holds the context required by later Stages in this segment.
	"""

	fixed: DataShape = field(default_factory=lambda: ProjOrder(0, 0, 0))
	fixed_after: DataShape | None = None
	future_pad: tuple[ProjOrder, ProjOrder] = field(default_factory=lambda: (
		ProjOrder(0, 0, 0), ProjOrder(0, 0, 0),
	))

	def __post_init__(self):
		_canonical_pad(self.fixed)
		if self.fixed_after is not None:
			_canonical_pad(self.fixed_after)

	def resolve(
		self, scan: Any, input_shape: Any, *, physical_shape: DataShape | None = None,
	) -> tuple[ProjOrder, ProjOrder]:
		before = _canonical_pad(self.fixed)
		after = before if self.fixed_after is None else _canonical_pad(self.fixed_after)
		return before, after


@dataclass(frozen=True)
class StageContract:
	"""Behavioral contract advertised by a Stage before it runs.

	``accepts`` declares the input layout capabilities and ``produces`` declares
	the output layout or ``PRESERVE`` effect consumed by the Pipeline validator.
	Layout classes usually come from ``lftomo.util.shapes``, such as
	``ProjOrder``, ``SinoOrder``, or ``ReconOrder``. ``runtime_requirements``
	declares invariant optional dependencies and bounded post-import API probes
	for preflight.
	"""

	mutates_input: bool = False
	# Prefix caching is fail-closed: a Stage must explicitly promise that its
	# output is deterministic and fully represented by its config, contract,
	# backend, PipelineState inputs, and declared artifacts before reuse.
	cacheable_prefix: bool = False
	window_axes: tuple[str, ...] = ()
	required_window_axis: Literal["Theta", "Y", "X"] | None = None
	preferred_window_axis: Literal["Theta", "Y", "X"] | None = None
	required_metadata: tuple[str, ...] = ()
	consumes_artifacts: tuple[str, ...] = ()
	produces_artifacts: tuple[str, ...] = ()
	forks_pipeline: bool = False
	tomopy_input_materialization: bool | None = None
	resources: ResourceHints = field(default_factory=ResourceHints)
	accepts: tuple[type[Any], ...] | None = None
	prefers: type[Any] | None = None
	produces: type[Any] | ContractEffect | None = None
	bounded_views_from: tuple[type[Any], ...] = ()
	fused_transition: bool = False
	accepts_domain: tuple[DataDomain, ...] | None = None
	produces_domain: DataDomain | ContractEffect | None = None
	resamples_detector: bool = False
	requires_row_identity: bool = False
	required_pad: PadRequirement = PadRequirement()
	requires_full_axes: tuple[str, ...] = ()
	runtime_requirements: tuple[RuntimeRequirement, ...] = ()
	# Axes whose extent affects this algorithm's numerical result. An empty
	# tuple explicitly declares no sensitivity; None means undeclared so
	# registry tests can catch missing declarations. This describes the
	# algorithm, including when a configured instance is disabled.
	extent_sensitive_axes: tuple[str, ...] | None = None
	# This configured instance returns its input unchanged: same values, dtype,
	# layout, domain and window, no artifacts and no other effect. Validation
	# and the plan keep it; execution skips it and spans form around it.
	no_op: bool = False

	def __post_init__(self):
		if self.no_op and (
			self.mutates_input or self.produces is not PRESERVE
			or self.produces_domain not in (None, PRESERVE)
			or self.produces_artifacts
			or self.forks_pipeline or self.fused_transition
			or self.resamples_detector or self.resources.requires_gpu
			or type(self.required_pad) is not PadRequirement
			or any(any(side.as_tuple()) for side in self.required_pad.resolve(None, None))
		):
			raise ValueError("a no_op contract cannot declare an effect or its own padding")
		for name in ("required_window_axis", "preferred_window_axis"):
			axis = getattr(self, name)
			if axis is None:
				continue
			if axis not in ("Theta", "Y", "X"):
				raise ValueError(f"{name} must be Theta, Y, or X")
			if axis not in self.window_axes:
				raise ValueError(f"{name}={axis} must be declared in window_axes")
			if axis in self.requires_full_axes:
				raise ValueError(f"{name}={axis} conflicts with requires_full_axes")
		if self.required_window_axis is not None and self.preferred_window_axis not in (
			None, self.required_window_axis,
		):
			raise ValueError("required_window_axis and preferred_window_axis disagree")

	@property
	def accepted_layouts(self) -> tuple[type[Any], ...] | None:
		"""Return the explicitly declared input layout capabilities."""

		return self.accepts

	@property
	def preferred_layout(self) -> type[Any] | None:
		"""Return the planner preference derived from accepted layouts."""

		if self.prefers is not None:
			return self.prefers
		accepted = self.accepted_layouts
		return None if not accepted else accepted[0]

	def output_layout(self, input_layout: type[Any] | None) -> type[Any] | None:
		"""Resolve the concrete output layout for ``input_layout``."""

		effect = self.produces
		if effect is PRESERVE:
			return input_layout
		return effect

	def output_domain(self, input_domain: DataDomain | None) -> DataDomain | None:
		"""Resolve the concrete output domain for ``input_domain``."""

		effect = PRESERVE if self.produces_domain is None else self.produces_domain
		if effect is PRESERVE:
			return input_domain
		return effect


@dataclass(frozen=True)
class Backend:
	"""Array-backend selector used by Pipeline and validation."""

	name: str
	supports_gpu: bool = False

	def wrap_array(self, array: Any) -> Any:
		"""Return ``array`` in this backend's preferred wrapper type."""

		return array


class NumpyBackend(Backend):
	"""Production Phase-1 backend for raw NumPy and SharedNPArray storage."""

	def __init__(self):
		super().__init__(name="numpy", supports_gpu=False)


@dataclass(frozen=True)
class DaskArrayStub:
	"""Tiny wrapper used when dask.array is unavailable in test environments."""

	array: np.ndarray

	@property
	def shape(self):
		return self.array.shape

	@property
	def dtype(self):
		return self.array.dtype

	def __array__(self, dtype=None, copy=None):
		if copy is False and dtype is not None and np.dtype(dtype) != self.dtype:
			raise ValueError("dtype conversion cannot be honored with copy=False")
		result = np.asarray(self.array, dtype=dtype)
		return result.copy() if copy else result

	def __getitem__(self, view):
		return type(self)(self.array[view])

	def compute(self) -> np.ndarray:
		"""Return the wrapped NumPy array, mirroring dask.array's method name."""

		return self.array


class DaskStubBackend(Backend):
	"""No-op Dask backend proving the ABC does not pin the array type.

	The backend uses ``dask.array.from_array`` when the lightweight dask package
	is installed. It never imports ``dask.distributed``. If dask is absent, it
	falls back to ``DaskArrayStub`` so core contract tests remain hermetic.
	"""

	def __init__(self):
		super().__init__(name="dask-stub", supports_gpu=False)

	def wrap_array(self, array: Any) -> Any:
		try:
			import dask.array as da
		except Exception:
			return DaskArrayStub(np.asarray(array))
		return da.from_array(array)


@dataclass(frozen=True)
class BufferSpec:
	"""Shape and dtype descriptor for planning and serialized boundaries."""

	shape: DataShape
	dtype: np.dtype

	def __post_init__(self):
		if not isinstance(self.shape, DataShape):
			raise TypeError("BufferSpec.shape must be a DataShape")
		object.__setattr__(self, "dtype", np.dtype(self.dtype))

	@property
	def layout(self) -> type[DataShape]:
		return type(self.shape)

	@classmethod
	def from_buffer(cls, buffer: TypedBuffer) -> "BufferSpec":
		"""Describe a live buffer at a planning or serialization boundary."""

		return cls(buffer.shape, buffer.dtype)


@dataclass(frozen=True)
class _NamedRequest:
	"""Scratch and persistent buffers can reuse storage retired under their own role."""

	artifact_key: str
	buffer_spec: BufferSpec
	role: str

	@property
	def _reuse_from(self):
		return (self.role,)


@dataclass(frozen=True)
class ArtifactRequest(_NamedRequest):
	"""A read-only buffer retained across windows under its build signature."""

	signature: Any
	matches: Callable[[Any, Any], bool] | None = None

	def _matches(self, previous: Any) -> bool:
		if previous is None:
			return False
		if self.matches is not None:
			return self.matches(previous, self.signature)
		return previous == self.signature


@dataclass(frozen=True, kw_only=True)
class OutputRequest:
	"""A prospective handoff. Only a published view needs a separate allocation.

	``alias_retained`` names the artifact carrying the previous window's buffer.
	When present its contents take precedence over retired storage.
	"""

	buffer_spec: BufferSpec
	allocation_spec: BufferSpec | None = None
	role: str
	reuse_from: tuple[str, ...] = ()
	alias_input: str | None = None
	alias_retained: str | None = None
	retire_input_as: str | None = None

	@property
	def _physical_spec(self):
		return self.allocation_spec or self.buffer_spec

	def _retained(self, state: PipelineState):
		return None if self.alias_retained is None else state.artifacts.get(self.alias_retained)


@dataclass(frozen=True)
class _StageInput:
	"""Unbound input to a declaration, never retained on a Stage or a worker.

	The planner supplies the current descriptor and live role. Execution derives
	them from the bound buffer. Source Stages have no incoming buffer.
	"""

	buffer_spec: BufferSpec | None
	role: str | None
	scan: Scan
	dataset: TomoDataSet
	source_window: TomoWindow
	artifacts: dict[str, Any]
	stage: Stage

	@cached_property
	def _geometry(self):
		"""Resolve numerical views and allocation geometry in one call for this handoff."""
		return self.stage._geometry(self)

	@property
	def shape(self):
		return self.buffer_spec.shape

	@property
	def dtype(self):
		return self.buffer_spec.dtype

	@property
	def layout(self):
		return self.buffer_spec.layout

	def _work(self, *, read: bool):
		window = self.stage._window(self, read=read)
		return replace(self, buffer_spec=BufferSpec(window.internal.shape.to(self.layout), self.dtype))


@dataclass(frozen=True)
class BoundedWorkRequest(_NamedRequest):
	"""One segment-owned workspace, shared by its artifact key.

	``buffer_spec`` is the minimum capacity. Only ``grow_axes`` may grow when
	other members request the same key; other extents, dtype and initialization
	must agree. A request describes temporary work, not a published artifact.
	``required_for_fallback`` retains algorithm-required work when execution
	has no managed input/storage pair; optional work uses the numerical fallback.
	``per_worker`` work is one unit on the dispatched axis; the segment
	allocates one such slot per executor worker, and the executor hands each
	worker process its own slot instead of its assigned sample. A Stage reads
	the first unit of the buffer it is given.
	"""

	fill_value: float | int | None = None
	grow_axes: tuple[str, ...] = ()
	required_for_fallback: bool = False
	per_worker: bool = False

	def _for_dispatch(self, axis: str | None, workers: int) -> BoundedWorkRequest:
		"""Workers share a single reusable role, with one slot per process."""

		if not self.per_worker:
			return self
		if axis is None or getattr(self.buffer_spec.shape, axis) != 1:
			raise ValueError("per-worker bounded work must be one unit on a dispatched axis")
		shape = replace(self.buffer_spec.shape, **{axis: workers})
		return replace(self, role="per_worker_scratch", buffer_spec=replace(self.buffer_spec, shape=shape))


def collect_bounded_work(
	stages: Sequence[Stage], input_spec: _StageInput | BufferSpec,
) -> tuple[BoundedWorkRequest, ...]:
	"""Resolve shared capacities from Stage-owned requirements without allocating."""

	requests: dict[str, BoundedWorkRequest] = {}
	for stage in stages:
		if stage.contract.no_op:
			continue
		declared = stage.bounded_work_requests(input_spec)
		if isinstance(stage, MultiStepStage):
			declared = stage._work_requests(tuple(declared))
		for request in declared:
			previous = requests.get(request.artifact_key)
			if previous is None:
				requests[request.artifact_key] = request
				continue
			before, after = previous.buffer_spec, request.buffer_spec
			if (
				before.layout is not after.layout or before.dtype != after.dtype
				or previous.role != request.role or previous.fill_value != request.fill_value
				or previous.grow_axes != request.grow_axes
				or previous.required_for_fallback != request.required_for_fallback
				or previous.per_worker != request.per_worker
			):
				raise ValueError(f"incompatible bounded work requests for {request.artifact_key!r}")
			extents = {}
			for axis in before.shape.names:
				first, second = getattr(before.shape, axis), getattr(after.shape, axis)
				if axis not in request.grow_axes and first != second:
					raise ValueError(f"bounded work {request.artifact_key!r} cannot grow along {axis}")
				extents[axis] = max(first, second)
			requests[request.artifact_key] = replace(
				previous, buffer_spec=BufferSpec(before.layout(**extents), before.dtype),
			)
	return tuple(requests.values())


@dataclass
class PipelineState:
	"""Mutable state object passed from Stage to Stage."""

	working_array: TypedBuffer | np.ndarray
	scan: Scan
	recon: Recon
	artifacts: dict[str, Any] = field(default_factory=dict)
	backend: Backend = field(default_factory=NumpyBackend)
	storage: StorageBackend | None = None
	executor: PipelineExecutor | None = None
	dataset: TomoDataSet = None
	source_window: TomoWindow = None
	domain: DataDomain | None = None
	work_range: DataRange | None = None

	def __post_init__(self):
		if self.dataset is None or self.source_window is None:
			raise TypeError("PipelineState requires dataset and source_window")
		if not isinstance(self.working_array, TypedBuffer):
			if np.asarray(self.working_array).size:
				raise TypeError("non-empty working arrays require a TypedBuffer; wrap borrowed arrays in LocalArray")
			return
		shape = self.working_array.shape
		if not isinstance(shape, DataShape):
			raise TypeError("TypedBuffer.shape must be a DataShape")
		if self.work_range is not None:
			if len(self.work_range.step.names) != 1:
				raise ValueError("work_range must assign exactly one buffer axis")
			axis = self.work_range.step.names[0]
			shape.axis_of(axis)
			start = int(getattr(self.work_range.start, axis))
			stop = int(getattr(self.work_range.stop, axis))
			step = int(getattr(self.work_range.step, axis))
			if not 0 <= start <= stop <= getattr(shape, axis) or step < 1:
				raise ValueError("work_range must stay within its buffer axis with a positive step")

	@property
	def layout(self) -> type[DataShape] | None:
		"""Return the stage-contract layout derived from the canonical shape."""

		return type(self.working_array.shape) if isinstance(self.working_array, TypedBuffer) else None

	def assigned_range(self, axis: str) -> DataRange:
		"""Return assigned packed positions, or the full unassigned buffer axis."""

		if not isinstance(self.working_array, TypedBuffer):
			raise ValueError("assigned work requires a bound TypedBuffer")
		self.working_array.shape.axis_of(axis)
		if self.work_range is not None and axis in self.work_range.step.names:
			return self.work_range
		axis_type = next(
			shape_type for shape_type in DataShape.__subclasses__()
			if shape_type.names == (axis,)
		)
		return axis_type.drange(0, getattr(self.working_array.shape, axis), 1)

	def work_indices(self, axis: str) -> Iterator[int]:
		"""Iterate the packed buffer positions assigned on a semantic axis."""

		return self.assigned_range(axis).get_iter(IntIter)

	def work_index(self, shape: type[DataShape] | DataShape | None = None) -> tuple[slice, ...]:
		"""Express the assignment for the working buffer or another layout."""

		if shape is None:
			if not isinstance(self.working_array, TypedBuffer):
				raise ValueError("assigned work requires a bound TypedBuffer")
			shape = self.working_array.shape
		if self.work_range is None:
			return DataShape._shape_type(shape).point_index()
		return self.work_range.slice_index(shape)

	def with_array(
		self,
		working_array: TypedBuffer,
		*,
		domain: DataDomain | None = None,
	) -> "PipelineState":
		"""Return a shallow-copy state with a newly bound typed buffer."""

		if not isinstance(working_array, TypedBuffer):
			raise TypeError("with_array requires a TypedBuffer")
		return PipelineState(
			working_array=working_array,
			scan=self.scan,
			recon=self.recon,
			artifacts=dict(self.artifacts),
			backend=self.backend,
			storage=self.storage,
			executor=self.executor,
			dataset=self.dataset,
			source_window=self.source_window,
			domain=self.domain if domain is None else domain,
			work_range=self.work_range,
		)


def _allocate_buffer(
	state: PipelineState, spec: BufferSpec, *, role: str, reuse_from: tuple[str, ...],
	alias_from: ManagedBuffer | None = None, proof: str | None = None,
) -> tuple[TypedBuffer, np.ndarray]:
	if state.storage is None:
		array = np.empty(spec.shape.as_tuple(), dtype=spec.dtype)
		return LocalArray(array, spec.shape), array
	buffer = state.storage.allocate(
		spec.shape, spec.dtype, role=role, reuse_from=reuse_from,
		alias_from=alias_from, proof=proof,
	)
	return buffer, buffer_view(buffer)


def allocate_output(state: PipelineState, request: OutputRequest) -> tuple[TypedBuffer, np.ndarray]:
	"""Allocate a prospective output without changing or retiring current state."""

	alias_from = state.working_array if request.alias_input else None
	proof = request.alias_input
	retained = request._retained(state)
	if retained is not None:
		alias_from, proof = retained.buffer, _RETENTION_PIN
	return _allocate_buffer(
		state, request._physical_spec, role=request.role,
		reuse_from=request.reuse_from, alias_from=alias_from, proof=proof,
	)


def run_artifact(
	state: PipelineState,
	request: ArtifactRequest,
	build: Callable[[np.ndarray], None],
) -> np.ndarray:
	"""Create a declared persistent read-only artifact, or return the current one.

	A Stage declares this buffer in ``artifact_requests``. The array
	depends only on ``request.signature``, so ``build`` fills it only when the signature
	changes and the previous array is then retired. Every worker reads it; none
	writes it. The streaming runner carries declared artifacts that have a
	signature into the next window and retires them when the segment ends.
	"""

	key = request.artifact_key
	if key in state.artifacts and request._matches(state.artifacts.get(f"{key}_signature")):
		return buffer_view(state.artifacts[key])
	previous = state.artifacts.get(key)
	buffer, values = _allocate_buffer(
		state, request.buffer_spec, role=request.role, reuse_from=request._reuse_from,
	)
	build(values)
	state.artifacts[key] = values if state.storage is None else buffer
	state.artifacts[f"{key}_signature"] = request.signature
	if state.storage is not None and isinstance(previous, ManagedBuffer):
		state.storage.retire(previous, role=getattr(previous, "role", None))
	return values


def commit_output(
	state: PipelineState,
	output: TypedBuffer,
	request: OutputRequest,
	*,
	domain: DataDomain | None = None,
) -> PipelineState:
	"""Publish a filled output, then retire its predecessor after the handoff."""

	return _publish_output(state, output, domain=domain, retire_as=request.retire_input_as)


def _publish_output(state: PipelineState, output: TypedBuffer, *, domain=None, retire_as=None) -> PipelineState:
	"""Replace working storage, including a change of residency within a Stage's output."""
	result = state.with_array(output, domain=domain)
	previous = state.working_array
	if previous is not output:
		if isinstance(previous, CudaBuffer):
			previous.close()
		elif state.storage is not None and isinstance(previous, ManagedBuffer):
			state.storage.retire(previous, role=retire_as)
	return result


class StageParams(BaseModel):
	"""Validated parameters owned by a constructed Stage.

	Config dictionaries are input boundaries; runtime consumers use this model.
	Models stay immutable so a resolved contract cannot become stale.
	"""

	model_config = ConfigDict(extra="forbid", frozen=True)


class Stage(ABC):
	"""Base class for sequential reconstruction pipeline Stages."""

	name: str = "stage"
	contract: StageContract = StageContract()
	Params = StageParams

	def __init__(self, **params):
		self.params = self.Params.model_validate(params)
		self.contract = type(self).contract_for(self.params)

	@property
	def materializes_tomopy_input(self) -> bool:
		"""Resolve the declared engine boundary, preserving the original recon.* convention."""
		declared = self.contract.tomopy_input_materialization
		return self.name.startswith("recon.") if declared is None else declared

	@classmethod
	def contract_for(cls, params: StageParams) -> StageContract:
		"""Resolve parameter-dependent facts from the class declaration."""

		return cls.contract

	@abstractmethod
	def run(self, state: PipelineState) -> PipelineState:
		"""Execute the Stage and return the next PipelineState."""

	def output_window(self, source: TomoWindow) -> TomoWindow:
		"""Return the source-coordinate window published after this Stage."""

		return source

	def _window(self, state: PipelineState, *, read: bool = False) -> TomoWindow:
		"""Derive this Stage's write extent, or its read extent including own padding."""

		return _stage_window(state, self.contract, read=read)

	def _write_rows(self, state: PipelineState) -> range:
		"""Buffer rows written by this Stage, with constant-time membership checks."""

		rows = self._window(state).internal.axis_slice("Y")
		return range(rows.start, rows.stop, rows.step)

	def _input(self, state: PipelineState) -> _StageInput:
		"""Describe this invocation at the allocation boundary only."""

		buffer = state.working_array
		return _StageInput(
			BufferSpec.from_buffer(buffer) if isinstance(buffer, TypedBuffer) else None,
			getattr(buffer, "role", None), state.scan, state.dataset, state.source_window, state.artifacts, self,
		)

	def output_request(self, input_spec: _StageInput) -> OutputRequest | None:
		"""Declare the output handoff, or None for in-place work."""

		return None

	def artifact_requests(self, input_spec: _StageInput) -> tuple[ArtifactRequest, ...]:
		"""Declare persistent buffers and the signatures that govern their reuse."""

		return ()

	def bounded_work_requests(self, input_spec: _StageInput | BufferSpec) -> tuple[BoundedWorkRequest, ...]:
		"""Declare reusable segment work from the current window's buffer geometry."""

		return ()


def _stage_window(state, contract, *, read=False):
	window = state.source_window
	before, after = contract.required_pad.future_pad
	if read:
		own = contract.required_pad.resolve(
			state.scan, state.dataset.step_shape, physical_shape=state.dataset.physical_shape,
		)
		before, after = before + own[0], after + own[1]
	return window.rescope(
		pad=ProjOrder.param_max(window.pad_before - before, ProjOrder(0, 0, 0)),
		pad_after=ProjOrder.param_max(window.pad_after - after, ProjOrder(0, 0, 0)),
	)


def _within(window, reads):
	"""Express a computed window in a buffer that starts at its read origin."""
	return replace(window, pad_before=window.pad_before - reads.pad_before,
		pad_after=window.pad_after - reads.pad_after)


def _buffer_index(window, layout):
	if layout is ReconOrder:
		return layout.point_index(Y=window.internal.axis_slice("Y"))
	return tuple(window.internal.axis_slice(axis) for axis in layout.names)


@dataclass(frozen=True)
class StepReduction:
	"""Combine partials in assignment order and publish one scalar for this step."""

	artifact_key: str
	combine: Callable[[Any, Any], Any]
	finalize: Callable[[Any], Any]


@dataclass(frozen=True)
class StageStep:
	"""One operation of a MultiStepStage, executed once per assigned sample."""

	name: str
	kernel: Callable[[PipelineState], dict[str, Any] | None]
	contract: StageContract
	reads: tuple[str, ...]
	writes: tuple[str, ...]
	reductions: tuple[StepReduction, ...] = ()

	def __post_init__(self):
		if self.contract.required_window_axis is None:
			raise ValueError(f"{self.name} needs a required_window_axis")
		if len({item.artifact_key for item in self.reductions}) != len(self.reductions):
			raise ValueError(f"{self.name} has duplicate reduction keys")


class MultiStepStage(Stage):
	"""A single authored Stage with a static sequence of directional operations."""

	dispatch = _MULTI_STEP_DISPATCH
	# Only the coordinator's segment view binds these run-local resources.
	_load_work = _save_work = _partials = None

	@abstractmethod
	def steps(self) -> tuple[StageStep, ...]:
		"""Declare the ordered operations from the configured parameters."""

	@cached_property
	def _steps(self):
		# Like Stage.contract, the planner binds downstream padding on each
		# declaration. Segment views share the resolved declarations.
		steps = list(self.steps())
		if not steps:
			raise ValueError(f"{self.name} must declare at least one step")
		return steps

	@cached_property
	def _indices(self):
		return range(len(self._steps))

	def _part(self, start, stop):
		indices = self._indices[start:stop]
		part = copy(self)
		part._indices = indices
		if stop is not None:
			# The parent publishes its domain and artifacts only at completion.
			part.contract = replace(self.contract, produces_domain=PRESERVE, produces_artifacts=())
		return part

	def _window(self, state, *, read=False):
		index = self._indices[0 if read else -1]
		return _stage_window(state, self._steps[index].contract, read=read)

	def _work_requests(self, requests):
		"""Bind only work used in this segment. Check dependencies before allocation."""
		by_key = {item.artifact_key: item for item in requests}
		reserved = {"working_array", *(r.artifact_key for step in self._steps for r in step.reductions)}
		if conflict := reserved.intersection(by_key):
			raise ValueError(f"{self.name} cannot use published keys for scratch {sorted(conflict)}")
		defined = {"working_array", *(key for key, item in by_key.items() if item.fill_value is not None)}
		used = set()
		for index, step in enumerate(self._steps):
			missing = set(step.reads) - defined
			if missing:
				raise ValueError(f"{self.name}.{step.name} reads uninitialized work {sorted(missing)}")
			defined.update(step.writes)
			if index in self._indices:
				used.update((*step.reads, *step.writes))
		undeclared = used - by_key.keys() - {"working_array"}
		if undeclared:
			raise ValueError(f"{self.name} has undeclared work {sorted(undeclared)}")
		return tuple(item for item in requests if item.artifact_key in used)

	def _dependencies(self):
		"""Read before first write, and write at least once, in this part."""
		written, needed = set(), set()
		for index in self._indices:
			step = self._steps[index]
			needed.update(set(step.reads) - written)
			written.update(step.writes)
		if self._indices.stop == len(self._steps) and "working_array" not in written:
			needed.add("working_array")
		return needed, written

	def _finalize(self, partials, artifacts):
		values = {}
		for index, step in enumerate(self._steps):
			for reduction in step.reductions:
				key = reduction.artifact_key
				value = reduction.finalize(partials[index, key])
				values.setdefault(key, []).append(value)
		artifacts.update(values)

	def run(self, state: PipelineState) -> PipelineState:
		from lftomo.pipeline.execution import _run_stage_steps

		return _run_stage_steps(self, state)


class SinogramStage(Stage):
	"""Stage with one kernel per detector row and canonical bounded views."""

	contract = StageContract(
		accepts=(SinoOrder,), prefers=SinoOrder, produces=PRESERVE,
		produces_domain=PRESERVE, bounded_views_from=(ProjOrder,),
		mutates_input=True, window_axes=("Y",),
	)

	def run(self, state: PipelineState) -> PipelineState:
		from lftomo.pipeline.execution import run_sinogram_stage

		return run_sinogram_stage(self, state)

	@abstractmethod
	def run_sinogram(self, sinogram: np.ndarray, state: PipelineState) -> Any:
		"""Mutate a row view or return replacement values for that row."""


class ProjectionStage(Stage):
	"""Stage with one kernel per projection in its assigned buffer range."""

	contract = StageContract(
		accepts=(ProjOrder, SinoOrder), prefers=ProjOrder, produces=PRESERVE,
	)

	def run(self, state: PipelineState) -> PipelineState:
		from lftomo.pipeline.execution import run_projection_stage

		return run_projection_stage(self, state)

	def prepare_projections(self, state: PipelineState) -> None:
		"""Prepare shared inputs once before serial or process projection work."""

	def finish_projections(self, state: PipelineState) -> PipelineState:
		"""Validate or summarize the completed held window in the coordinator."""

		return state

	@abstractmethod
	def run_projection(self, image: np.ndarray, state: PipelineState) -> Any:
		"""Mutate a projection view or return replacement values for it."""


StageObserver = Callable[
	[
		Literal["started", "completed", "failed"],
		int,
		Stage,
		BaseException | None,
		"TomoWindow | None",
	],
	None,
]


def _allocation_cursor(storage: StorageBackend | None) -> int | None:
	events = getattr(storage, "allocation_events", None)
	return None if events is None else len(events)


def _allocation_changes(storage: StorageBackend | None, cursor: int | None):
	from lftomo.pipeline.telemetry import ManagedAllocationChange

	if cursor is None:
		return ()
	events = getattr(storage, "allocation_events", ())
	return tuple(ManagedAllocationChange(
		action=str(event["action"]),
		role=None if event.get("role") is None else str(event["role"]),
		name=str(event["name"]),
		bytes=int(event["bytes"]),
		alias=None if event.get("alias") is None else str(event["alias"]),
	) for event in events[cursor:])


def _log_time(step: str, window: TomoWindow, statement: str) -> None:
	"""Write one operator TIME line for work on ``window``, with the coordinator's RSS.

	The line is for the operator only: a write that fails does not stop the run.
	"""

	from lftomo.util.log import LOG, log

	index = dict(zip(window.shape.names, window.index))
	extent = " ".join(
		f"{axis} {index[axis].start}:{index[axis].stop}" + (f":{index[axis].step}" if index[axis].step != 1 else "")
		for axis in window.pos.as_dict()
	)
	try:
		log.write(step, f"{extent} {statement}", LOG.TIME)
	except OSError:
		pass


class Pipeline:
	"""Sequential Pipeline over an ordered list of Stages."""

	def __init__(self, stages: list[Stage], backend: Backend | None = None,
			validate: bool = True,
			validation_mode: str = "fragment",
			initial_layout: type[Any] | None = None,
			initial_domain: DataDomain | None = None,
			bounded_workers: int = 1, observer: StageObserver | None = None,
			execution_observer: ExecutionSpanObserver | None = None,
			stage_indices: tuple[int, ...] | None = None,
			checkpoint: Callable[[], None] | None = None):
		if bounded_workers < 1:
			raise ValueError("bounded_workers must be positive")
		self.stages = tuple(stages)
		self.stage_indices = (
			tuple(range(len(self.stages))) if stage_indices is None else tuple(stage_indices)
		)
		if len(self.stage_indices) != len(self.stages):
			raise ValueError("stage_indices must identify every authored Stage occurrence")
		if any(index < 0 for index in self.stage_indices):
			raise ValueError("authored Stage indices cannot be negative")
		if any(right <= left for left, right in zip(
			self.stage_indices, self.stage_indices[1:],
		)):
			raise ValueError("authored Stage indices must be strictly increasing")
		self.backend = backend or NumpyBackend()
		self.validate = validate
		self.validation_mode = validation_mode
		self.initial_layout = initial_layout
		self.initial_domain = initial_domain
		self.bounded_workers = bounded_workers
		self.observer = observer
		self.execution_observer = execution_observer
		self.checkpoint = checkpoint
		self.plan = None
		self._resident_output = False

	def run(self, state: PipelineState) -> PipelineState:
		"""Run each Stage sequentially; individual Stages own concurrency."""

		state.backend = self.backend
		if self.validate and self.plan is None:
			from lftomo.pipeline.execution import _worker_slots
			from lftomo.pipeline.validation import validate_pipeline

			self.plan = validate_pipeline(
				self.stages,
				state.scan,
				self.backend,
				available_artifacts=state.artifacts,
				mode=self.validation_mode,
				initial_layout=self.initial_layout,
				initial_domain=self.initial_domain,
				initial_buffer=(
					BufferSpec.from_buffer(state.working_array)
					if isinstance(state.working_array, TypedBuffer) and self.validation_mode != "complete"
					else None
				),
				workers=_worker_slots(state),
				enable_aliasing=state.recon.buffer_aliasing,
				enable_engine_aliasing=state.recon.tomopy_input_aliasing,
				dataset=state.dataset,
				source_window=state.source_window,
			)
		segments = () if self.plan is None else self.plan.segments
		executor = state.executor or getattr(state.storage, "pipeline_executor", None)
		if not segments:
			from lftomo.pipeline.planning import ExecutionKind, PlanSegment

			segments = tuple(PlanSegment(
				index, index + 1, ExecutionKind.SEQUENTIAL, (stage.name,),
			) for index, stage in enumerate(self.stages))
		# A segment may cover no-op Stages; only its other members run.
		segments = tuple((segment, positions) for segment in segments if (positions := tuple(
			index for index in range(segment.start, segment.stop) if not self.stages[index].contract.no_op
		)))
		from lftomo.pipeline.planning import ExecutionKind
		if self.execution_observer is not None:
			from lftomo.pipeline.dispatch import dispatch_for_stage
			from lftomo.pipeline.telemetry import (
				ExecutionSpan,
				ExecutionSpanEvent,
				ExecutionSpanPhase,
				LogicalStageMember,
				MemberTiming,
			)
			run_id = uuid.uuid4().hex
		for ordinal, (segment, positions) in enumerate(segments):
			segment_stages = tuple(self.stages[index] for index in positions)
			if self.execution_observer is not None:
				members = tuple(LogicalStageMember(
					index=self.stage_indices[index],
					stage_name=stage.name,
					stage_type=f"{type(stage).__module__}.{type(stage).__qualname__}",
					dispatch_kind=dispatch_for_stage(stage).kind,
				) for index, stage in zip(positions, segment_stages))
				span = ExecutionSpan(
					run_id=run_id,
					span_id=f"{run_id}:{ordinal}",
					ordinal=ordinal,
					total=len(segments),
					kind=segment.kind,
					member_start=members[0].index,
					member_stop=members[-1].index + 1,
					members=members,
				)
				allocation_cursor = _allocation_cursor(state.storage)
				unavailable = []
				if allocation_cursor is None:
					unavailable.append("managed_allocation_ledger")
				unavailable.append("process_private_memory")
				self.execution_observer(ExecutionSpanEvent(
					phase=ExecutionSpanPhase.STARTED,
					span=span,
					source_window=state.source_window,
					unavailable_observations=tuple(unavailable),
				))
			if segment.kind in (ExecutionKind.BOUNDED_SINOGRAM, ExecutionKind.CUDA_PROJECTION, ExecutionKind.CUDA_SINOGRAM):
				from lftomo.pipeline.execution import run_bounded_sinogram_segment, run_cuda_projection_segment, run_cuda_sinogram_segment
				from lftomo.pipeline.telemetry import WorkerTimingAggregate

				expected_layout = state.layout
				expected_domain = state.domain
				stage_indices = {
					id(stage): offset
					for offset, stage in zip(positions, segment_stages)
				}
				if self.observer is not None:
					for offset, stage in zip(positions, segment_stages):
						self.observer("started", offset, stage, None, state.source_window)
				member_samples: tuple[tuple[float, ...], ...] = ()
				# Whether another window's CUDA span shared the stream during this one.
				device_shared = False

				def capture_timings(samples: tuple[tuple[float, ...], ...], shared: bool = False) -> None:
					nonlocal member_samples, device_shared
					member_samples, device_shared = samples, shared

				span_started = time.perf_counter()
				try:
					def report_failure(stage, error):
						if self.observer is not None:
							self.observer("failed", stage_indices[id(stage)], stage, error, state.source_window)

					resources = ()
					if segment.kind in (ExecutionKind.CUDA_PROJECTION, ExecutionKind.CUDA_SINOGRAM):
						def report_transfers(uploaded, downloaded):
							from lftomo.pipeline.telemetry import ObservationAttribution, ResourceObservation
							nonlocal resources
							scope = "projection_data" if segment.kind is ExecutionKind.CUDA_PROJECTION else "sinogram_data"
							# A span ending in a reconstruction downloads only the reconstructed planes.
							returned = (
								"reconstruction_data" if segment_stages[-1].contract.produces_domain is DataDomain.RECON
								else scope
							)
							resources = tuple(ResourceObservation(
								name, count, "bytes", data, ObservationAttribution.OBSERVED,
							) for name, count, data in (
								("host_to_device", uploaded, scope), ("device_to_host", downloaded, returned),
							))

						run_device_segment = run_cuda_sinogram_segment
						if segment.kind is ExecutionKind.CUDA_PROJECTION:
							run_device_segment = run_cuda_projection_segment
							if self._resident_output and ordinal == len(segments) - 1:
								run_device_segment = partial(run_cuda_projection_segment, _resident=True)
						member_samples = tuple(() for _ in segment_stages)
						state = run_device_segment(
							state, segment_stages, checkpoint=self.checkpoint, failure_observer=report_failure,
							transfer_observer=report_transfers, timing_observer=capture_timings,
						)
					else:
						state = run_bounded_sinogram_segment(
							state, segment_stages, max_workers=self.bounded_workers,
							failure_observer=report_failure if self.observer is not None else None,
							timing_observer=capture_timings,
							checkpoint=self.checkpoint, executor=executor,
						)
					wall_seconds = time.perf_counter() - span_started
				except BaseException as error:
					if self.execution_observer is not None:
						phase = (
							ExecutionSpanPhase.INTERRUPTED
							if isinstance(error, (KeyboardInterrupt, InterruptedError)) else
							ExecutionSpanPhase.FAILED
						)
						self.execution_observer(ExecutionSpanEvent(
							phase=phase,
							span=span,
							source_window=state.source_window,
							coordinator_wall_seconds=time.perf_counter() - span_started,
							managed_allocation_changes=_allocation_changes(
								state.storage, allocation_cursor,
							),
							unavailable_observations=tuple(unavailable),
							error_type=f"{type(error).__module__}.{type(error).__qualname__}",
							error_message=str(error),
						))
					raise
				if self.observer is not None:
					for offset, stage in zip(positions, segment_stages):
						self.observer("completed", offset, stage, None, state.source_window)
				for stage in segment_stages:
					expected_layout = stage.contract.output_layout(expected_layout)
					expected_domain = stage.contract.output_domain(expected_domain)
				if expected_layout is not None and state.layout is not expected_layout:
					raise ValueError(
						"Stage output buffer disagrees with its declared layout contract"
					)
				state.domain = expected_domain
				worker = segment.kind is ExecutionKind.BOUNDED_SINOGRAM
				aggregates = tuple(
					WorkerTimingAggregate.from_samples(samples) if samples else None
					for samples in member_samples
				)
				if self.execution_observer is not None:
					device_basis = (
						"CUDA event time per batch or row on the launching stream"
						+ (", including another window's span sharing the stream" if device_shared else "")
					)
					member_timings = tuple(MemberTiming(
						member=member,
						worker=aggregate if worker or aggregate is None else replace(aggregate, basis=device_basis),
						unavailable=(() if aggregate else (
							"bounded_worker_timing" if worker else "cuda_kernel_timing",
						)),
					) for member, aggregate in zip(members, aggregates))
					self.execution_observer(ExecutionSpanEvent(
						phase=ExecutionSpanPhase.COMPLETED,
						span=span,
						source_window=state.source_window,
						coordinator_wall_seconds=wall_seconds,
						member_timings=member_timings,
						resource_observations=resources,
						managed_allocation_changes=_allocation_changes(
							state.storage, allocation_cursor,
						),
						unavailable_observations=tuple(unavailable),
					))
				unit = "worker_seconds" if worker else "gpu_seconds"
				timed_members = [
					{"step": stage.name, unit: round(aggregate.sum_seconds, 3) if aggregate else None}
					for stage, aggregate in zip(segment_stages, aggregates)
				]
				durations = ", ".join(
					f"{item['step']} {item[unit]:.3f} s" for item in timed_members if item[unit] is not None
				)
				if worker:
					detail = durations + " worker time"
				else:
					processed = (
						f"{len(segment_stages[0]._write_rows(state))} rows"
						if segment.kind is ExecutionKind.CUDA_SINOGRAM else
						f"{state.source_window.internal.with_pad().shape.Theta} projections"
					)
					detail = "; ".join(filter(None, (
						", ".join(stage.name for stage in segment_stages), processed,
						", ".join(f"{item.metric} {item.value / 2 ** 20:.1f} MiB" for item in resources),
						durations and f"GPU {durations}" + (" (shared with another window's span)" if device_shared else ""),
					)))
				wall_seconds = round(wall_seconds, 3)
				if "timings" in state.artifacts:
					state.artifacts["timings"].append({
						"step": segment.kind.name, "wall_seconds": wall_seconds, "members": timed_members,
						**({"shared_stream": device_shared} if not worker else {}),
					})
				_log_time(segment.kind.name, state.source_window, f"{wall_seconds:.3f} s; {detail}")
				continue
			for index, stage in zip(positions, segment_stages):
				input_layout = state.layout
				input_domain = state.domain
				if self.observer is not None:
					self.observer("started", index, stage, None, state.source_window)
				span_started = time.perf_counter()
				try:
					if self.checkpoint is not None:
						self.checkpoint()
					state = (
						executor.run_stage(state, stage)
						if executor is not None else stage.run(state)
					)
					wall_seconds = time.perf_counter() - span_started
				except BaseException as error:
					if self.observer is not None:
						self.observer("failed", index, stage, error, state.source_window)
					if self.execution_observer is not None:
						phase = (
							ExecutionSpanPhase.INTERRUPTED
							if isinstance(error, (KeyboardInterrupt, InterruptedError)) else
							ExecutionSpanPhase.FAILED
						)
						self.execution_observer(ExecutionSpanEvent(
							phase=phase,
							span=span,
							source_window=state.source_window,
							coordinator_wall_seconds=time.perf_counter() - span_started,
							managed_allocation_changes=_allocation_changes(
								state.storage, allocation_cursor,
							),
							unavailable_observations=tuple(unavailable),
							error_type=f"{type(error).__module__}.{type(error).__qualname__}",
							error_message=str(error),
						))
					raise
				if self.observer is not None:
					self.observer("completed", index, stage, None, state.source_window)
				output_layout = stage.contract.output_layout(input_layout)
				output_domain = stage.contract.output_domain(input_domain)
				if output_layout is not None and state.layout is not output_layout:
					raise ValueError(
						"Stage output buffer disagrees with its declared layout contract"
					)
				if output_domain is not None:
					state.domain = output_domain
				if self.execution_observer is not None:
					member = members[0]
					member_unavailable = (
						("external_engine_internal_timing",)
						if member.dispatch_kind.name == "ENGINE" else ()
					)
					self.execution_observer(ExecutionSpanEvent(
						phase=ExecutionSpanPhase.COMPLETED,
						span=span,
						source_window=state.source_window,
						coordinator_wall_seconds=wall_seconds,
						member_timings=(MemberTiming(
							member=member,
							coordinator_wall_seconds=wall_seconds,
							unavailable=member_unavailable,
						),),
						managed_allocation_changes=_allocation_changes(
							state.storage, allocation_cursor,
						),
						unavailable_observations=tuple(unavailable),
					))
				wall_seconds = round(wall_seconds, 3)
				if "timings" in state.artifacts and not isinstance(stage, MultiStepStage):
					state.artifacts["timings"].append({"step": stage.name, "wall_seconds": wall_seconds})
				_log_time(stage.name, state.source_window, f"{wall_seconds:.3f} s")
		return state
