"""Serializable records describing validated pipeline execution."""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass, field, replace
from enum import Enum, auto
from itertools import groupby
from typing import Any

from lftomo.pipeline.core import (
	ArtifactRequest, BoundedWorkRequest, BufferSpec, OutputRequest, Stage, _StageInput, collect_bounded_work,
)
from lftomo.pipeline.dispatch import dispatch_for_stage
from lftomo.pipeline.domains import DataDomain
from lftomo.storage import _RETENTION_PIN, select_buffer_alias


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


class _ReadMode(Enum):
	"""How the source sweep starts the following window's read."""

	RETAINED = auto()
	SECOND = auto()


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
	output_request: OutputRequest | None = None
	artifact_requests: tuple[ArtifactRequest, ...] = ()
	# Directional I/O and the allocation schedule use the same resolved work.
	_step_work: tuple[BoundedWorkRequest, ...] | None = field(default=None, repr=False)

	@property
	def output_buffer(self):
		return self.input_buffer if self.output_request is None else self.output_request.buffer_spec

	@property
	def allocation_buffer(self):
		return self.output_buffer if self.output_request is None else self.output_request._physical_spec

	@property
	def output_role(self):
		return None if self.output_request is None else self.output_request.role

	@property
	def retires_role(self):
		if self.output_request is None or self.input_buffer is None:
			return None
		return self.output_request.retire_input_as or "current"


def _artifact_keys(steps):
	return tuple(dict.fromkeys(
		request.artifact_key for step in steps for request in step.artifact_requests
	))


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
	_retire_as: str | None = None
	_artifact_key: str | None = None
	# A sweep that keeps the read's rows (#180) holds this allocation's segment
	# between windows under this key, and the next read takes it back.
	_kept: str | None = None


@dataclass(frozen=True)
class PipelinePlan:
	"""Validated ordered Stage plan with concrete execution segments."""

	steps: tuple[PlanStep, ...]
	segments: tuple[PlanSegment, ...] = ()
	warnings: tuple[str, ...] = ()
	allocation_schedule: tuple[BufferScheduleEvent, ...] = ()
	_read_ahead: tuple[_ReadMode | None, ...] = ()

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
	sweeps = (
		_window_runs(plan, count, stop)
		for plan, count, stop in zip(plans, window_counts, prepass_stops, strict=True)
	)
	return _replay_sweeps(plans, sweeps, storage)


def _replay_sweeps(plans, sweeps, storage=None):
	replay = _ScheduleReplay(plans)
	reserve = getattr(storage, "reserve", None)
	if reserve is not None:
		for role, capacity in replay.capacities.items():
			reserve(role, capacity)
	for runs in sweeps:
		replay.sweep(runs)
	return replay.total


def _window_runs(plan, count, stop, declarations=None):
	"""Group consecutive windows with the same build events for overlap replay.

	A center prepass hands its artifacts to the main pipeline, which in turn
	hands them to the next window. Only a changed signature needs a new buffer.
	In a sweep that keeps the read's rows (#180), each read's raw buffer stays
	live until the next read takes it.
	"""
	schedule = plan.allocation_schedule
	prefix = tuple(e for e in schedule if stop is not None and e.stage_index < stop)
	if declarations is None:
		return ((count, prefix, schedule),)

	signatures = {}

	def builds(events, requests):
		for event in events:
			if event._artifact_key is not None:
				key = event._artifact_key
				request = requests[event.stage_index, key]
				if request._matches(signatures.get(key)):
					continue
				signatures[key] = request.signature
			yield event

	def windows():
		for requests in declarations:
			yield tuple(builds(prefix, requests)), tuple(builds(schedule, requests))

	return tuple(
		(sum(1 for _ in group), prepass, main)
		for (prepass, main), group in groupby(windows())
	)


def _sweep_steps(runs, ahead=(), *, phase=None):
	"""Group identical coordinator and reconstruction steps, including early raw allocations.

	The first read (prepass if present) takes any outstanding buffer. The main
	read starts the next one before its own scratch or subsequent Stages.
	In-place readers use the ordinary retention schedule, with no extra allocation.
	"""

	def windows():
		modes = iter(ahead)
		for count, prepass, schedule in runs:
			for _ in range(count):
				yield prepass, schedule, next(modes, None) is _ReadMode.SECOND

	for (prepass, schedule, second), group in groupby(windows()):
		main = [("held", event) for event in prepass]
		if prepass:
			main.append(("held", None))
		thread = []
		for event in schedule:
			if phase is not None and event.stage_index >= phase:
				thread.append(("running", event))
			else:
				main.append(("window", event))
				if second and event is schedule[0]:
					# Only the raw allocation moves. Any read workspace is
					# still owned by the window consuming the result.
					main.append(("ahead", replace(event, _kept=None)))
		yield sum(1 for _ in group), main, thread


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

	def retire(self, live: dict[str, str], role: str, retire_as: str | None = None) -> None:
		selected = live.pop(role, None)
		if selected is None or any(selected in window.values() for window in self.windows.values()):
			return
		role = retire_as or role
		if role not in self.reusable:
			self.spent += self.physical.pop(selected)
			return
		candidates = self.retired.setdefault(role, [])
		if selected not in candidates:
			candidates.append(selected)

	def _allocate(self, live, role, size, reuse_from, alias_from, proof, pins, artifact_key=None, kept=None):
		held = None if kept is None else self.windows.get(f"kept:{kept}", {}).pop(role, None)
		selected, alias = select_buffer_alias(
			size, self.retired, reuse_from,
			capacity=self.physical.__getitem__, pinned=lambda key: key in pins,
			alias_from=held if held is not None else live.get(alias_from),
			proof=_RETENTION_PIN if held is not None else proof,
		)
		if selected is None:
			created = self.created[role] = self.created.get(role, 0) + 1
			selected = role if created == 1 else f"{role}:{created}"
			self.physical[selected] = max(size, self.capacities.get(role, 0))
		else:
			for candidates in self.retired.values():
				if selected in candidates:
					candidates.remove(selected)
		if artifact_key is not None:
			# run_artifact replaces by key, even when several keys share a
			# reuse role. A replacement is built before its predecessor retires.
			live = self.windows.setdefault(f"artifact:{artifact_key}", {})
			for previous in tuple(live):
				self.retire(live, previous)
		else:
			self.retire(live, role)
		live[role] = selected
		if kept is not None:
			# Held in its own slot, the segment outlives the window and no other role reuses it.
			self.windows.setdefault(f"kept:{kept}", {})[role] = selected
		return selected, alias

	def apply(self, slot: str, events: tuple[BufferScheduleEvent, ...]) -> None:
		window = self.windows.setdefault(slot, {})
		for event in events:
			if event.action is BufferAction.RETIRE:
				self.retire(window, event.role, event._retire_as)
				continue
			if event.action not in (BufferAction.ALLOCATE, BufferAction.ALIAS):
				continue
			if slot in ("held", "window") and event.stage_index == 0 and event.role in self.windows.get("ahead", {}):
				# The first read claims the early allocation and replaces the
				# previous window's retention pin before starting another read.
				window[event.role] = self.windows.pop("ahead")[event.role]
				if event._kept is not None:
					key = f"kept:{event._kept}"
					self.close(key)
					self.windows[key] = {event.role: window[event.role]}
				continue
			self._allocate(
				window, event.role, event.bytes, event.reuse_from, event.alias_from,
				event.proof, event.external_pins, event._artifact_key, event._kept,
			)

	def close(self, slot: str) -> None:
		live = self.windows.get(slot, {})
		for role in tuple(live):
			self.retire(live, role)
		self.windows.pop(slot, None)

	def sweep(self, runs, *, ahead=()) -> None:
		"""Replay the coordinator's steps, retiring each window before the next starts."""

		for count, main, _ in _sweep_steps(runs, ahead):
			for _ in range(count):
				for slot, event in main:
					if event is None:
						self.close(slot)
					else:
						self.apply(slot, (event,))
				self.close("window")
		# Only the segment's persistent artifacts and kept rows remain after the final window.
		for slot in tuple(self.windows):
			self.close(slot)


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
	plans, sweeps, *, phase: tuple[int, bool] | None,
) -> int:
	"""Shared-memory peak of directional sweeps whose windows overlap.

	Replay the sweeps as ``reserve_streaming_buffers`` does, except that a
	sweep with read-ahead reads each next window before the current one
	allocates anything after its read, and that the final one, with a
	``phase``, overlaps its windows as ``_run_streaming_pipeline`` does: window
	N's events from ``phase[0]``, its reconstruction phase, run in a thread
	while window N+1 runs its prepass and earlier events. The runner retires
	window N after both, or, after a fused CUDA span (``phase[1]``), keeps it
	while it is written and retires it after window N+2's earlier events. The
	threads may take turns after any event, and differently in each window, so
	follow every order and take the largest peak.
	"""

	sequential = len(sweeps) - (phase is not None)
	replay = _ScheduleReplay(plans)
	for runs, plan in zip(sweeps[:sequential], plans[:sequential], strict=True):
		replay.sweep(runs, ahead=plan._read_ahead)
	if phase is None:
		return replay.total
	start, fused = phase
	states = {replay.key(): replay}
	thread, done = None, 0
	for count, main, current in _sweep_steps(sweeps[-1], plans[-1]._read_ahead, phase=start):
		states = _overlap_run(states, count, main, thread, current, fused=fused, done=done)
		thread, done = current, done + count
	# The last reconstruction, while the window before it may still be written.
	states = _interleavings(states, [("writing", None)] if fused and done >= 2 else [], thread)
	return max(state.total for state in _advance(states, ("running", None)).values())


def _overlap_run(states, count, main, thread, current, *, fused=False, done=0):
	"""Skip repeated states only while the same allocations are requested.

	``done`` windows of the sweep ran before this run. After a fused span the
	previous window moves from ``running`` to ``writing`` and is retired after
	the main thread's events of the window after next.
	"""
	moves = {"running": "writing", "window": "running"} if fused else {"window": "running"}
	index, seen = 0, {}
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
		steps = main + ([("writing", None)] if fused and done + index >= 2 else [])
		states = _interleavings(states, steps, thread or [])
		if thread is not None and not fused:
			states = _advance(states, ("running", None))
		thread = current
		moved: dict[tuple, _ScheduleReplay] = {}
		for state in states.values():
			state.windows = {moves.get(slot, slot): live for slot, live in state.windows.items()}
			_keep(moved, state)
		states = moved
		index += 1
	return states


def _intermediate_request(spec: BufferSpec) -> OutputRequest:
	"""The runner reloads a directional intermediate as the next sweep's input."""

	return OutputRequest(
		buffer_spec=spec, role="raw_staging", reuse_from=("raw_staging", "normalized", "reconstruction"),
	)


def build_allocation_schedule(
	steps: tuple[PlanStep, ...], stages: tuple[Stage, ...] | list[Stage],
	inputs: list[_StageInput | None], *,
	enable_aliasing: bool = True, enable_engine_aliasing: bool = True,
	external_pins: tuple[str, ...] = (),
	segments: tuple[PlanSegment, ...] = (),
	initial_buffer: BufferSpec | None = None,
	workers: int = 1,
) -> tuple[BufferScheduleEvent, ...]:
	"""Schedule Stage declarations with the same physical selection as streaming replay."""

	events: list[BufferScheduleEvent] = []
	replay = _ScheduleReplay(())
	live = replay.windows.setdefault("window", {})
	current_role = None

	def live_roles():
		# The window and its retention slot can hold the same segment.
		bindings = {item for slot in replay.windows.values() for item in slot.items()}
		return tuple(sorted(role for role, _ in bindings))

	def allocate(index, role, spec, reuse_from, *, alias_input=None, alias_retained=None,
			proof=None, artifact_key=None):
		size = spec.shape.nbytes(spec.dtype)
		if not enable_aliasing:
			reuse_from = ()
			alias_retained = None
		alias_from = current_role if enable_aliasing and enable_engine_aliasing and alias_input else None
		# Retain all candidates while constructing the schedule. The streaming
		# replay can then discard roles no later event will reuse.
		replay.reusable.add(role)
		selected, alias = replay._allocate(
			live, role, size, reuse_from, alias_from, alias_input, external_pins, artifact_key, alias_retained,
		)
		if alias is not None:
			proof = "internal_liveness" if alias.startswith("retired:") else alias
		events.append(BufferScheduleEvent(
			index, BufferAction.ALLOCATE if alias is None else BufferAction.ALIAS,
			role, size, selected, proof, live_roles(), reuse_from, alias_from,
			external_pins, _artifact_key=artifact_key, _kept=alias_retained,
		))

	def retire(index, role, retire_as=None):
		selected = live[role]
		size = replay.physical[selected]
		replay.retire(live, role, retire_as)
		events.append(BufferScheduleEvent(
			index, BufferAction.RETIRE, role, size, selected, live_roles=live_roles(),
			_retire_as=retire_as,
		))

	def publish(index, request):
		nonlocal current_role
		allocate(
			index, request.role, request._physical_spec,
			request.reuse_from, alias_input=request.alias_input, alias_retained=request.alias_retained,
		)
		if current_role is not None and current_role != request.role:
			retire(index, current_role, request.retire_input_as)
		current_role = request.role

	def device_span(start, stop):
		"""Schedule a CUDA span, whose members work in place on device planes.

		Each member binds its persistent artifacts. A CUDA normalizer at the
		head allocates its output and stages its flat-field scratch while the
		raw input is live; a CUDA Gridrec at the end allocates its
		reconstruction. Device workspaces and page-locked staging are outside
		shared memory.
		"""
		from lftomo.pipeline.stages.gridrec_cuda import GridrecCudaStage
		from lftomo.pipeline.validation import _cuda_projection_source

		members = [position for position in range(start, stop) if not stages[position].contract.no_op]
		for position in members:
			for artifact in steps[position].artifact_requests:
				allocate(
					position, artifact.role, artifact.buffer_spec, artifact._reuse_from,
					proof="artifact_requests", artifact_key=artifact.artifact_key,
				)
		head, tail = members[0], members[-1]
		request = steps[head].output_request
		if _cuda_projection_source(stages[head]) and request is not None:
			context = inputs[head]
			work = () if context is None or steps[head].input_buffer is None else tuple(
				collect_bounded_work((stages[head],), context._work(read=True))
			)
			for item in work:
				allocate(head, item.role, item.buffer_spec, item._reuse_from, proof="bounded_work_requests")
			publish(head, request)
			for item in work:
				retire(head, item.role)
		request = steps[tail].output_request
		if isinstance(stages[tail], GridrecCudaStage) and request is not None:
			publish(tail, request)

	if initial_buffer is not None:
		publish(-1, _intermediate_request(initial_buffer))

	for segment in segments:
		index, stop = segment.start, segment.stop
		if segment.kind in (ExecutionKind.CUDA_PROJECTION, ExecutionKind.CUDA_SINOGRAM):
			device_span(index, stop)
			continue
		stage, step = stages[index], steps[index]
		bounded = segment.kind is ExecutionKind.BOUNDED_SINOGRAM
		# A source has no input until its output exists. Other out-of-place
		# Stages keep their input live while filling the prospective output.
		request = step.output_request
		source = request is not None and step.input_buffer is None
		if source:
			publish(index, request)
		for artifact in step.artifact_requests:
			allocate(
				index, artifact.role, artifact.buffer_spec, artifact._reuse_from,
				proof="artifact_requests", artifact_key=artifact.artifact_key,
			)
		work = ()
		context = inputs[index]
		spec = step.output_buffer if source else step.input_buffer
		if step._step_work is not None:
			work = step._step_work
		elif context is not None and spec is not None and (bounded or (
			type(stage).bounded_work_requests is not Stage.bounded_work_requests
			and dispatch_for_stage(stage).kernel != "run_sinogram_chain_kernel"
		)):
			if source:
				context = replace(context, buffer_spec=spec, role=request.role)
			work_input = context._work(read=not bounded)
			work = tuple(
				item._for_dispatch("Y" if bounded else "Theta", workers)
				for item in collect_bounded_work(stages[index:stop], work_input)
			)
		for item in work:
			allocate(index, item.role, item.buffer_spec, item._reuse_from, proof="bounded_work_requests")
		if request is not None and not source:
			publish(index, request)
		for item in work:
			retire(stop - 1, item.role)
	return tuple(events)
