"""Serializable records describing validated pipeline execution."""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass
from enum import Enum, auto
from typing import Any

import numpy as np

from lftomo.pipeline.core import BufferSpec, Stage, collect_bounded_work
from lftomo.pipeline.dispatch import dispatch_for_stage
from lftomo.pipeline.domains import DataDomain
from lftomo.storage import select_buffer_alias
from lftomo.util.shapes import ImgSlice, ProjOrder, ReconOrder, SinoOrder
from lftomo.util.window import TomoDataSet, TomoWindow


class MaterializationKind(Enum):
	"""Kinds of full-volume materialization visible in a plan."""

	LAYOUT_CONVERSION = auto()
	TOMOPY_BOUNDARY = auto()


class ExecutionKind(Enum):
	"""Execution strategy selected for a contiguous Stage segment."""

	SEQUENTIAL = auto()
	BOUNDED_SINOGRAM = auto()
	CUDA_PROJECTION = auto()
	CUDA_SINOGRAM = auto()


class BufferAction(Enum):
	"""Lifecycle actions in the run-owned shared allocation schedule."""

	ALLOCATE = auto()
	ALIAS = auto()
	RETIRE = auto()
	PIN = auto()


@dataclass(frozen=True)
class Materialization:
	"""One explicit or library-boundary full-volume copy.

	``bytes`` sizes a copy outside the allocation schedule when the plan knows its buffers; a layout
	conversion's copy is its scheduled output buffer.
	"""

	kind: MaterializationKind
	reason: str
	hidden: bool = False
	bytes: int | None = None


@dataclass(frozen=True)
class PlanStep:
	"""Resolved axes and copy behavior for one Stage."""

	index: int
	stage_name: str
	input_layout: type[Any] | None
	output_layout: type[Any] | None
	input_domain: DataDomain | None
	output_domain: DataDomain | None
	materializations: tuple[Materialization, ...] = ()
	warnings: tuple[str, ...] = ()
	input_buffer: BufferSpec | None = None
	output_buffer: BufferSpec | None = None
	allocation_buffer: BufferSpec | None = None
	output_role: str | None = None
	retires_role: str | None = None


@dataclass(frozen=True)
class PlanSegment:
	"""Adjacent Stages sharing one execution strategy.

	``start`` and ``stop`` may cover Stages whose contract is ``no_op``; they
	do not run, and ``stage_names`` lists only the Stages that do.
	"""

	start: int
	stop: int
	kind: ExecutionKind
	stage_names: tuple[str, ...]


@dataclass(frozen=True)
class BufferScheduleEvent:
	"""One logical transition and its selected physical allocation."""

	stage_index: int
	action: BufferAction
	role: str
	bytes: int
	physical_role: str
	proof: str | None = None
	live_roles: tuple[str, ...] = ()
	reuse_from: tuple[str, ...] = ()
	alias_from: str | None = None
	external_pins: tuple[str, ...] = ()


@dataclass(frozen=True)
class PipelinePlan:
	"""Validated ordered Stage plan with concrete execution segments."""

	steps: tuple[PlanStep, ...]
	segments: tuple[PlanSegment, ...] = ()
	warnings: tuple[str, ...] = ()
	allocation_schedule: tuple[BufferScheduleEvent, ...] = ()

	@property
	def full_volume_materializations(self) -> tuple[Materialization, ...]:
		return tuple(item for step in self.steps for item in step.materializations)

	@property
	def shared_memory_peak_bytes(self) -> int:
		"""Physical bytes in the schedule, retained until run-context shutdown."""

		return sum(
			event.bytes for event in self.allocation_schedule
			if event.action is BufferAction.ALLOCATE
		)


def reserve_streaming_buffers(
	plans: tuple[PipelinePlan, ...] | list[PipelinePlan], storage: Any = None,
	*, window_counts: tuple[int, ...] | None = None,
	prepass_stops: tuple[int | None, ...] | None = None,
) -> int:
	"""Reserve shared roles and replay their schedules across directional sweeps.

	The run reserves each role at its largest scheduled size before executing
	any segment. Replay the canonical allocation policies with those capacities
	and the manager's alias selector, retiring the published window between
	executions just as the runner does. Optional exclusive prefix stops describe
	center prepasses. Counts matter when reuse is disabled.
	"""

	if window_counts is None:
		window_counts = (1,) * len(plans)
	if len(window_counts) != len(plans) or any(count < 1 for count in window_counts):
		raise ValueError("window_counts must contain one positive count per plan")
	if prepass_stops is None:
		prepass_stops = (None,) * len(plans)
	if len(prepass_stops) != len(plans):
		raise ValueError("prepass_stops must contain one optional stop per plan")
	replay = _ScheduleReplay(plans)
	reserve = getattr(storage, "reserve", None)
	if reserve is not None:
		for role, capacity in replay.capacities.items():
			reserve(role, capacity)
	for plan, count, stop in zip(plans, window_counts, prepass_stops, strict=True):
		replay.sweep(plan.allocation_schedule, _prepass(plan, stop), count)
	return replay.total


def _prepass(plan: PipelinePlan, stop: int | None) -> tuple[BufferScheduleEvent, ...]:
	return tuple(
		event for event in plan.allocation_schedule
		if stop is not None and event.stage_index < stop
	)


class _ScheduleReplay:
	"""Physical shared segments that replaying allocation schedules creates.

	The manager keeps every segment until the run ends and reuses retired ones
	through ``select_buffer_alias``. Each window in flight holds its live roles
	in a named slot, so a replay can hold several windows at once, as the
	runner does, and be copied to follow each order of two threads. A segment
	retired from a role that no event reuses only adds to ``spent``.
	"""

	def __init__(self, plans: tuple[PipelinePlan, ...] | list[PipelinePlan]):
		events = [event for plan in plans for event in plan.allocation_schedule]
		self.capacities: dict[str, int] = {}
		for event in events:
			self.capacities[event.role] = max(self.capacities.get(event.role, 0), event.bytes)
		self.reusable = {role for event in events for role in event.reuse_from}
		self.pins = {name for event in events for name in event.external_pins}
		self.physical: dict[str, int] = {}
		self.created: dict[str, int] = {}
		self.retired: dict[str, list[str]] = {}
		self.windows: dict[str, dict[str, str]] = {}
		self.spent = 0

	@property
	def total(self) -> int:
		return self.spent + sum(self.physical.values())

	def key(self) -> tuple:
		"""What later events depend on: states with equal keys gain the same bytes.

		Segments are labelled in order of use, as their names do not matter
		unless they are pinned.
		"""

		labels: dict[str, Any] = {}

		def label(name):
			return labels.setdefault(name, name if name in self.pins else len(labels))

		return (
			tuple(
				(slot, tuple((role, label(name)) for role, name in self.windows[slot].items()))
				for slot in sorted(self.windows)
			),
			tuple(
				(role, tuple(label(name) for name in self.retired[role]))
				for role in sorted(self.retired) if self.retired[role]
			),
			tuple(self.physical[name] for name in labels),
			tuple(sorted(size for name, size in self.physical.items() if name not in labels)),
		)

	def copy(self) -> _ScheduleReplay:
		replay = copy(self)
		replay.physical, replay.created = dict(self.physical), dict(self.created)
		replay.retired = {role: list(names) for role, names in self.retired.items()}
		replay.windows = {slot: dict(live) for slot, live in self.windows.items()}
		return replay

	def retire(self, live: dict[str, str], role: str) -> None:
		selected = live.pop(role, None)
		if selected is None or any(selected in window.values() for window in self.windows.values()):
			return
		if role not in self.reusable:
			self.spent += self.physical.pop(selected)
			return
		candidates = self.retired.setdefault(role, [])
		if selected not in candidates:
			candidates.append(selected)

	def apply(self, slot: str, events: tuple[BufferScheduleEvent, ...]) -> None:
		live = self.windows.setdefault(slot, {})
		for event in events:
			if event.action is BufferAction.RETIRE:
				self.retire(live, event.role)
				continue
			if event.action not in (BufferAction.ALLOCATE, BufferAction.ALIAS):
				continue
			selected, _proof = select_buffer_alias(
				event.bytes, self.retired, event.reuse_from,
				capacity=self.physical.__getitem__,
				pinned=lambda key: key in event.external_pins,
				alias_from=live.get(event.alias_from), proof=event.proof,
			)
			if selected is None:
				created = self.created[event.role] = self.created.get(event.role, 0) + 1
				selected = event.role if created == 1 else f"{event.role}:{created}"
				self.physical[selected] = max(event.bytes, self.capacities[event.role])
			else:
				for candidates in self.retired.values():
					while selected in candidates:
						candidates.remove(selected)
			# Producer artifacts replace their previous handle only after the
			# new allocation succeeds, so both must fit during the handoff.
			self.retire(live, event.role)
			live[event.role] = selected

	def close(self, slot: str) -> None:
		live = self.windows.get(slot, {})
		for role in tuple(live):
			self.retire(live, role)
		self.windows.pop(slot, None)

	def sweep(self, schedule, prepass, count: int, *, ahead: bool = False) -> None:
		"""Replay windows one at a time, retiring each before the next starts.

		With ``ahead``, the runner reads each next window before this one
		allocates anything after its read, as ``_reads_ahead`` sweeps do.
		"""

		if ahead:
			if prepass:
				raise ValueError("a sweep with a center prepass does not read ahead")
			read = tuple(event for event in schedule if event.stage_index < 1)
			rest = tuple(event for event in schedule if event.stage_index >= 1)
			self.apply("window", read)
			for index in range(count):
				if index + 1 < count:
					self.apply("ahead", read)
				self.apply("window", rest)
				self.close("window")
				self.windows["window"] = self.windows.pop("ahead", {})
			self.windows.pop("window")
			return
		for _ in range(count):
			for events in (prepass, schedule) if prepass else (schedule,):
				self.apply("window", events)
				self.close("window")


def _keep(states: dict[tuple, _ScheduleReplay], state: _ScheduleReplay) -> None:
	# Of states that gain alike from here on, the largest sets the peak.
	key = state.key()
	if key not in states or states[key].total < state.total:
		states[key] = state


def _advance(states: dict[tuple, _ScheduleReplay], step) -> dict[tuple, _ScheduleReplay]:
	"""Apply one event (``(slot, event)``), or retire a window (``(slot, None)``), to each state."""

	slot, event = step
	advanced: dict[tuple, _ScheduleReplay] = {}
	for state in states.values():
		state = state.copy()
		if event is None:
			state.close(slot)
		else:
			state.apply(slot, (event,))
		_keep(advanced, state)
	return advanced


def _interleavings(states, first: list, second: list) -> dict[tuple, _ScheduleReplay]:
	"""States after two threads run their steps in every possible order."""

	# column[k]: the states after the steps of ``first`` so far and k of ``second``.
	column = [states]
	for step in second:
		column.append(_advance(column[-1], step))
	for step in first:
		previous, column = column, [_advance(column[0], step)]
		for index, other in enumerate(second):
			merged = _advance(previous[index + 1], step)
			for state in _advance(column[index], other).values():
				_keep(merged, state)
			column.append(merged)
	return column[-1]


def _overlapped_streaming_peak(
	plans: tuple[PipelinePlan, ...] | list[PipelinePlan], *, window_counts: tuple[int, ...],
	prepass_stops: tuple[int | None, ...], phase: tuple[int, bool] | None, reads_ahead: tuple[bool, ...],
) -> int:
	"""Shared-memory peak of directional sweeps whose windows overlap.

	Replay the sweeps as ``reserve_streaming_buffers`` does, except that a
	sweep in ``reads_ahead`` reads each next window before the current one
	allocates anything after its read, and that the final one, with a
	``phase``, overlaps its windows as ``_run_streaming_pipeline`` does: window
	N's events from ``phase[0]``, its reconstruction phase, run in a thread
	while window N+1 runs its prepass and earlier events. The runner retires
	window N after both, or, after a fused CUDA span (``phase[1]``), keeps it
	while it is written and retires it after window N+2's earlier events. The
	threads may take turns after any event, and differently in each window, so
	follow every order and take the largest peak. A sweep with a reconstruction
	phase does not read ahead.
	"""

	replay = _ScheduleReplay(plans)
	sequential = len(plans) - (phase is not None)
	for plan, count, stop, ahead in zip(
		plans[:sequential], window_counts, prepass_stops, reads_ahead[:sequential],
	):
		replay.sweep(plan.allocation_schedule, _prepass(plan, stop), count, ahead=ahead)
	if phase is None:
		return replay.total
	start, fused = phase
	schedule = plans[-1].allocation_schedule
	main = [
		*(("held", event) for event in _prepass(plans[-1], prepass_stops[-1])), ("held", None),
		*(("window", event) for event in schedule if event.stage_index < start),
	]
	thread = [("running", event) for event in schedule if event.stage_index >= start]
	moves = {"running": "writing", "window": "running"} if fused else {"window": "running"}
	states = {replay.key(): replay}
	count, index, seen = window_counts[-1], 0, {}
	while index < count:
		if index >= 2:
			# From the third window on, each window maps the states alike. Once
			# they repeat, each gaining the same bytes, skip whole repeats.
			totals = {key: state.total for key, state in states.items()}
			earlier, seen[frozenset(totals)] = seen.get(frozenset(totals)), (index, totals)
			gains = earlier and {totals[key] - earlier[1][key] for key in totals}
			if gains and len(gains) == 1:
				period, gain = index - earlier[0], gains.pop()
				repeats = (count - index) // period
				index += repeats * period
				for state in states.values():
					state.spent += repeats * gain
				if index == count:
					break
		# Window N's gather and filters race window N-1's reconstruction thread;
		# after them, the runner retires N-2 while N-1 may still reconstruct
		# (fused), or N-1 once its thread has ended.
		steps = main + ([("writing", None)] if fused and index >= 2 else [])
		states = _interleavings(states, steps, thread if index else [])
		if not fused and index:
			states = _advance(states, ("running", None))
		moved: dict[tuple, _ScheduleReplay] = {}
		for state in states.values():
			state.windows = {moves.get(slot, slot): live for slot, live in state.windows.items()}
			_keep(moved, state)
		states = moved
		index += 1
	# The last reconstruction, while the window before it may still be written.
	states = _interleavings(states, [("writing", None)] if fused and count >= 2 else [], thread)
	return max(state.total for state in _advance(states, ("running", None)).values())


def _nbytes(spec: BufferSpec | None) -> int:
	if spec is None:
		return 0
	return spec.shape.nbytes(spec.dtype)


def _read_spec(
	stage: Stage,
	scan: Any,
	dataset: TomoDataSet,
	source_window: TomoWindow,
) -> BufferSpec | None:
	window = source_window.with_pad()
	layout = stage.contract.output_layout(ProjOrder)
	shape = window.frange.length.to(layout)
	from lftomo.pipeline.stages.read import read_output_dtype

	return BufferSpec(shape, read_output_dtype(stage, window))


def stage_output_spec(
	stage: Stage,
	input_spec: BufferSpec | None,
	scan: Any,
	*,
	dataset: TomoDataSet,
	source_window: TomoWindow,
) -> BufferSpec | None:
	"""Resolve the concrete BufferSpec transition for one known Stage."""

	if stage.name.startswith("read."):
		return _read_spec(stage, scan, dataset, source_window)
	if input_spec is None:
		return None
	shape = input_spec.shape
	layout = stage.contract.output_layout(input_spec.layout)
	dtype = input_spec.dtype
	if stage.name.startswith("normalize.") or stage.name == "weighted-normalize":
		dtype = np.dtype(source_window.internal.dtype)
	elif stage.name == "layout.convert":
		shape = shape.to(layout)
	elif stage.name == "geometry.affine_skew_movement" and getattr(stage, "target_layout", None) is not None:
		shape = stage.output_shape(shape)
	elif stage.name == "helical_correct.index_remap" and getattr(stage.params, "enabled", True):
		pitch = stage.params.pitch_px_per_projection
		if pitch is None and scan.helical.pitch_um_per_projection is not None:
			pitch = scan.helical.pitch_um_per_projection / scan.pixel_size_um
		if pitch is not None:
			shape, _shifts, _start, _stop = stage.output_geometry(
				shape, pitch, source_window,
			)
	elif stage.name.startswith("recon."):
		geometry = getattr(stage, "output_geometry", None)
		shape = (
			ReconOrder.of(shape) if geometry is None
			else geometry(shape, source_window)[1]
		)
		dtype = np.dtype(np.float32)
	elif stage.name.startswith("super_resolve."):
		dtype = np.dtype(np.float32)
	return BufferSpec(shape, dtype)


def stage_allocation_spec(
	stage: Stage, input_spec: BufferSpec | None, output_spec: BufferSpec | None,
	*, source_window: TomoWindow,
) -> BufferSpec | None:
	"""Return the physical allocation spec when the published output is a view."""

	if input_spec is None or output_spec is None or not stage.name.startswith("recon."):
		return output_spec
	geometry = getattr(stage, "output_geometry", None)
	shape = (
		ReconOrder.of(input_spec.shape) if geometry is None
		else geometry(input_spec.shape, source_window)[0]
	)
	return BufferSpec(shape, np.dtype(np.float32))


def _transition_role(stage: Stage) -> tuple[str | None, str | None]:
	if stage.name.startswith("read."):
		return "raw_staging", None
	if stage.name.startswith("normalize.") or stage.name == "weighted-normalize":
		return "normalized", "raw_staging"
	if stage.name == "layout.convert":
		return "layout_converted", "current"
	if stage.name == "geometry.affine_skew_movement" and getattr(stage, "target_layout", None) is not None:
		return "fused_geometry", "current"
	if stage.name == "helical_correct.index_remap" and getattr(stage.params, "enabled", True):
		return "helical_remap", "current"
	if stage.name.startswith("recon."):
		return "reconstruction", "current"
	if stage.name.startswith("super_resolve."):
		return "super_resolution", "current"
	return None, None


def build_allocation_schedule(
	steps: tuple[PlanStep, ...], stages: tuple[Stage, ...] | list[Stage], scan: Any, *,
	enable_aliasing: bool = True, enable_engine_aliasing: bool = True,
	external_pins: tuple[str, ...] = (),
	segments: tuple[PlanSegment, ...] = (),
	initial_buffer: BufferSpec | None = None,
	workers: int = 1,
) -> tuple[BufferScheduleEvent, ...]:
	"""Build the named physical-buffer schedule required for execution.

	Per-worker bounded work is one slot per worker under one shared role, so
	the role is planned at its largest per-slot size times ``workers``.
	"""

	from lftomo.pipeline.execution import _PER_WORKER_ROLE

	events: list[BufferScheduleEvent] = []
	physical: dict[str, int] = {}
	live: dict[str, str] = {}
	retired: dict[str, list[str]] = {}
	current_role: str | None = None
	bounded_segments = {
		segment.start: segment for segment in segments
		if segment.kind is ExecutionKind.BOUNDED_SINOGRAM
	}
	bounded_steps = {
		index for segment in bounded_segments.values()
		for index in range(segment.start, segment.stop)
	}
	device_steps = {
		index for segment in segments if segment.kind is ExecutionKind.CUDA_SINOGRAM
		for index in range(segment.start, segment.stop)
	}
	requests = ()
	work_stop = 0

	def publish(index: int, action: BufferAction, role: str, size: int,
			physical_role: str, proof: str | None = None, *,
			reuse_from: tuple[str, ...] = (), alias_from: str | None = None):
		events.append(BufferScheduleEvent(
			stage_index=index, action=action, role=role, bytes=size,
			physical_role=physical_role, proof=proof,
			live_roles=tuple(sorted(live)),
			reuse_from=reuse_from if enable_aliasing else (),
			alias_from=alias_from if enable_aliasing else None,
			external_pins=external_pins,
		))

	def prepare_work(index, work_requests):
		for request in work_requests:
			role = _PER_WORKER_ROLE if request.per_worker else request.role
			size = _nbytes(request.buffer_spec) * (workers if request.per_worker else 1)
			selected, _alias = select_buffer_alias(
				size, retired, (role,) if enable_aliasing else (),
				capacity=physical.__getitem__, pinned=lambda key: key in external_pins,
			)
			if selected is None:
				selected = role
				suffix = 1
				while selected in physical:
					suffix += 1
					selected = f"{role}:{suffix}"
				physical[selected] = size
				action = BufferAction.ALLOCATE
			else:
				action = BufferAction.ALIAS
			live[role] = selected
			publish(index, action, role, size, selected, "bounded_work_requests", reuse_from=(role,))

	def retire_work(index, work_requests):
		for request in work_requests:
			role = _PER_WORKER_ROLE if request.per_worker else request.role
			selected = live.pop(role)
			retired.setdefault(role, []).append(selected)
			publish(index, BufferAction.RETIRE, role, physical[selected], selected)

	if initial_buffer is not None:
		physical["raw_staging"] = _nbytes(initial_buffer)
		live["raw_staging"] = "raw_staging"
		current_role = "raw_staging"
		publish(
			-1, BufferAction.ALLOCATE, "raw_staging", _nbytes(initial_buffer), "raw_staging",
			reuse_from=("raw_staging", "normalized", "reconstruction"),
		)

	from lftomo.pipeline.stages.phase import _phase_precision

	for step, stage in zip(steps, stages):
		artifact_specs: list[tuple[str, int]] = []
		if "flat_fields" in stage.contract.produces_artifacts and step.output_buffer is not None:
			rows, width = step.output_buffer.shape.Y, step.output_buffer.shape.X
			artifact_specs.append(("flat_fields", 4 * rows * width * np.dtype(np.float32).itemsize))
		if "phase_filter" in stage.contract.produces_artifacts and step.output_buffer is not None:
			shape = step.output_buffer.shape
			resolve_shape = getattr(stage, "phase_filter_shape", None)
			filter_shape = resolve_shape(shape) if resolve_shape is not None else ImgSlice(shape.Y, shape.X)
			precision = _phase_precision(getattr(stage, "params", None))
			artifact_specs.append(("phase_filter", filter_shape.nbytes(precision)))
		if "phase_envelope" in stage.contract.managed_artifacts and step.output_buffer is not None:
			artifact_specs.append(("phase_envelope", step.output_buffer.shape.nbytes(np.float32)))
		for artifact_role, artifact_bytes in artifact_specs:
			physical_role = artifact_role
			suffix = 1
			while physical_role in physical:
				suffix += 1
				physical_role = f"{artifact_role}:{suffix}"
			physical[physical_role] = artifact_bytes
			live[artifact_role] = physical_role
			publish(step.index, BufferAction.ALLOCATE, artifact_role,
				artifact_bytes, physical_role, "producer_contract", reuse_from=(artifact_role,))
		# Bounded members share the collector's maximum capacities. Sequential
		# sinogram dispatch retains its numerical fallback without managed work.
		if (
			step.input_buffer is not None and step.index not in device_steps
			and not stage.name.startswith("read.")
			and (
				step.index in bounded_segments or (
					step.index not in bounded_steps
					and dispatch_for_stage(stage).kernel != "run_sinogram_chain_kernel"
				)
			)
		):
			segment = bounded_segments.get(step.index)
			work_stop = segment.stop if segment is not None else step.index + 1
			requests = collect_bounded_work(stages[step.index:work_stop], step.input_buffer)
			prepare_work(step.index, requests)
		# Scratch stays live until the complete bounded segment has finished.
		if step.index + 1 == work_stop:
			retire_work(step.index, requests)
		role = step.output_role
		if role is None or step.output_buffer is None:
			continue
		size = _nbytes(step.allocation_buffer or step.output_buffer)
		selected = None
		proof = None
		alias_from = None
		if enable_aliasing and role == "reconstruction":
			if (
				enable_engine_aliasing
				and any(m.kind is MaterializationKind.TOMOPY_BOUNDARY for m in step.materializations)
				and current_role == "normalized" and step.input_layout is ProjOrder
				and current_role not in external_pins
			):
				alias_from = current_role
			selected, alias = select_buffer_alias(
				size, retired, ("raw_staging",),
				capacity=physical.__getitem__, pinned=lambda key: key in external_pins,
				alias_from=live.get(alias_from), proof="tomopy_input_materialization",
			)
			if selected is not None:
				proof = "internal_liveness" if alias.startswith("retired:") else alias
		if selected is None:
			selected = role
			suffix = 1
			while selected in physical:
				suffix += 1
				selected = f"{role}:{suffix}"
			physical[selected] = size
			action = BufferAction.ALLOCATE
		else:
			action = BufferAction.ALIAS
		live[role] = selected
		reuse_from = {
			"raw_staging": ("raw_staging", "reconstruction"),
			"normalized": ("normalized", "reconstruction"),
			"reconstruction": ("raw_staging", "reconstruction"),
		}.get(role, ())
		publish(step.index, action, role, size, selected, proof,
			reuse_from=reuse_from, alias_from=alias_from)
		if current_role is not None and step.retires_role is not None:
			old_physical = live.pop(current_role)
			retired.setdefault(current_role, []).append(old_physical)
			publish(step.index, BufferAction.RETIRE, current_role,
				physical[old_physical], old_physical)
		current_role = role
		if stage.name.startswith("read."):
			# Source Stages prepare their work after the output buffer exists.
			read_work = collect_bounded_work((stage,), step.output_buffer)
			prepare_work(step.index, read_work)
			retire_work(step.index, read_work)

	return tuple(events)
