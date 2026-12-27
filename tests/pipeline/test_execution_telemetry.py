import builtins
import json

import numpy as np
import pytest

from lftomo.config import Acquisition, Detector, Recon, Scan, StageConfig, TIFFStackProjections
from lftomo.pipeline import (
	LocalArray,
	DataDomain,
	ExecutionKind,
	ExecutionSpanPhase,
	NumpyBackend,
	PRESERVE,
	Pipeline,
	PipelineRunContext,
	Stage,
	StageContract,
)
from lftomo.storage import TypedBuffer
from lftomo.util.shapes import ProjOrder, SinoOrder, X
from lftomo.util.window import TomoWindow
from tests.sample_data import attach_source_geometry


def _scan(theta=6, rows=3, columns=8):
	return Scan(
		energy_keV=20,
		pixel_size_um=1,
		ssd_cm=10,
		n_projections=theta,
		degrees_per_fov=180,
		detector=Detector(pixel_size_um=1, rows=rows, columns=columns),
		acquisition=Acquisition(n_projections=theta, rotation_end_deg=180),
		projections=TIFFStackProjections(format="tiff_stack", path="projections"),
	)


def _recon():
	return Recon(pipeline=[StageConfig(kind="test")], process_workers=2)


def _state(array, *, storage=None, executor=None):
	shape = np.asarray(array).shape
	return attach_source_geometry(
		array if isinstance(array, TypedBuffer) else LocalArray(array, ProjOrder(*shape)),
		_scan(theta=shape[0], rows=shape[1], columns=shape[2]),
		_recon(),
		backend=NumpyBackend(),
		storage=storage,
		executor=executor,
		domain=DataDomain.ATTENUATION,
	)


class _PassStage(Stage):
	name = "test.pass"
	contract = StageContract()

	def run(self, state):
		return state


class _FailStage(_PassStage):
	name = "test.fail"

	def run(self, state):
		raise ValueError("bad stage")


class _InterruptStage(_PassStage):
	name = "test.interrupt"

	def run(self, state):
		raise InterruptedError("stop")


class _AddSinogramStage(Stage):
	def __init__(self, name, amount):
		self.name = name
		self.amount = amount
		self.contract = StageContract(
			accepts=(SinoOrder,),
			prefers=SinoOrder,
			produces=PRESERVE,
			accepts_domain=(DataDomain.ATTENUATION,),
			produces_domain=PRESERVE,
			bounded_views_from=(ProjOrder,),
			mutates_input=True,
		)

	def run(self, state):
		raise AssertionError("the bounded dispatcher owns this Stage")

	def run_sinogram(self, sinogram, _state):
		sinogram += self.amount


class _AllocatingStage(_PassStage):
	name = "test.allocate"

	def run(self, state):
		buffer = state.storage.allocate(X(1), np.uint8, role="telemetry_probe")
		state.storage.retire(buffer, role="telemetry_probe")
		return state


def test_unobserved_pipeline_does_not_load_optional_stage_registry(monkeypatch):
	"""Telemetry opt-out must preserve the lightweight core dependency boundary."""

	original_import = builtins.__import__

	def guarded_import(name, *args, **kwargs):
		if name == "lftomo.pipeline.stages" or name.startswith("lftomo.pipeline.stages."):
			raise AssertionError("unobserved Pipeline loaded the built-in Stage registry")
		return original_import(name, *args, **kwargs)

	monkeypatch.setattr(builtins, "__import__", guarded_import)
	Pipeline([_PassStage()], validate=False).run(
		_state(np.zeros((6, 3, 8), dtype=np.float32))
	)


def test_sequential_span_reports_truthful_single_member_wall_time():
	events = []
	stage_events = []
	state = _state(np.zeros((6, 3, 8), dtype=np.float32))
	state.source_window = TomoWindow.from_bounds(
		ProjOrder(Theta=6, Y=3, X=8), y=(0, 3), dtype=np.float32,
	)
	Pipeline(
		[_PassStage()], validate=False, execution_observer=events.append,
		observer=lambda *event: stage_events.append(event), stage_indices=(7,),
	).run(state)

	assert [event.phase for event in events] == [
		ExecutionSpanPhase.STARTED, ExecutionSpanPhase.COMPLETED,
	]
	completed = events[-1]
	assert completed.span.kind is ExecutionKind.SEQUENTIAL
	assert completed.span.ordinal == 0
	assert completed.span.total == 1
	assert completed.span.member_start == 7
	assert completed.span.member_stop == 8
	assert completed.span.members[0].index == 7
	assert completed.span.members[0].stage_name == "test.pass"
	assert completed.coordinator_wall_seconds is not None
	assert completed.member_timings[0].coordinator_wall_seconds == (
		completed.coordinator_wall_seconds
	)
	assert all(event.source_window is state.source_window for event in events)
	assert all(event[-1] is state.source_window for event in stage_events)


def test_fused_process_span_returns_bounded_member_aggregates_once(capsys):
	events = []
	shape = ProjOrder(Theta=6, Y=3, X=8)
	with PipelineRunContext(max_workers=2) as context:
		working = context.storage.allocate(shape, np.float32, role="telemetry_input")
		working.array().fill(0)
		state = _state(working, storage=context.storage, executor=context.executor)
		state.artifacts["timings"] = []
		pipeline = Pipeline(
			[_AddSinogramStage("test.first", 1), _AddSinogramStage("test.second", 2)],
			initial_layout=ProjOrder,
			initial_domain=DataDomain.ATTENUATION,
			execution_observer=events.append,
		)
		pipeline.run(state)

	assert len(events) == 2
	completed = events[-1]
	assert completed.span.kind is ExecutionKind.BOUNDED_SINOGRAM
	assert [member.stage_name for member in completed.span.members] == [
		"test.first", "test.second",
	]
	assert completed.coordinator_wall_seconds is not None
	assert all(timing.coordinator_wall_seconds is None for timing in completed.member_timings)
	assert [timing.worker.invocation_count for timing in completed.member_timings] == [3, 3]
	assert all(timing.worker.sum_seconds >= timing.worker.maximum_seconds
		for timing in completed.member_timings)
	span, = state.artifacts["timings"]
	_, statement = _time_lines(capsys.readouterr().out)[0]
	for member, timing in zip(span["members"], completed.member_timings, strict=True):
		assert member["worker_seconds"] == round(timing.worker.sum_seconds, 3)
		assert f"{member['step']} {member['worker_seconds']:.3f} s" in statement
	assert completed.managed_allocation_changes == ()


def test_managed_allocation_changes_are_attached_to_the_owning_span():
	events = []
	with PipelineRunContext(max_workers=1) as context:
		state = _state(
			np.zeros((6, 3, 8), dtype=np.float32),
			storage=context.storage,
			executor=context.executor,
		)
		Pipeline(
			[_AllocatingStage()], validate=False, execution_observer=events.append,
		).run(state)

	changes = events[-1].managed_allocation_changes
	assert [(change.action, change.role) for change in changes] == [
		("allocate", "telemetry_probe"), ("retire", "telemetry_probe"),
	]
	assert all(change.scope == "execution_span" for change in changes)


@pytest.mark.parametrize(("stage", "phase", "error_type"), (
	(_FailStage(), ExecutionSpanPhase.FAILED, "builtins.ValueError"),
	(_InterruptStage(), ExecutionSpanPhase.INTERRUPTED, "builtins.InterruptedError"),
))
def test_failure_and_interruption_retain_span_context(stage, phase, error_type):
	events = []
	with pytest.raises((ValueError, InterruptedError)):
		Pipeline(
			[stage], validate=False, execution_observer=events.append,
		).run(_state(np.zeros((6, 3, 8), dtype=np.float32)))

	assert [event.phase for event in events] == [ExecutionSpanPhase.STARTED, phase]
	terminal = events[-1]
	assert terminal.span.members[0].stage_name == stage.name
	assert terminal.error_type == error_type
	assert terminal.coordinator_wall_seconds is not None


def _time_lines(output):
	"""(step, statement) of each operator TIME line written by the canonical Logger."""

	return [
		(fields[1].strip(), json.loads(fields[6]))
		for fields in (line.split("|", 6) for line in output.splitlines())
		if len(fields) == 7 and fields[0].strip() == "TIME"
	]


class _AfterStage(_PassStage):
	name = "test.after_the_fused_span"


def test_operator_log_has_one_time_line_per_stage_and_fused_span_per_window(capsys):
	stages = [
		_AddSinogramStage("test.first", 1), _AddSinogramStage("test.second", 2), _PassStage(), _AfterStage(),
	]
	pipeline = Pipeline(stages, initial_layout=ProjOrder, initial_domain=DataDomain.ATTENUATION)
	with PipelineRunContext(max_workers=2) as context:
		for y_start in (0, 3):
			working = context.storage.allocate(ProjOrder(6, 3, 8), np.float32, role="telemetry_input")
			working.array().fill(0)
			pipeline.run(attach_source_geometry(
				working, _scan(theta=6, rows=6, columns=8), _recon(), y_start=y_start, physical_y=6,
				backend=NumpyBackend(), storage=context.storage, executor=context.executor,
				domain=DataDomain.ATTENUATION,
			))
			context.storage.retire(working, role="telemetry_input")

	lines = _time_lines(capsys.readouterr().out)
	for rows in ("Y 0:3", "Y 3:6"):
		window = [(step, statement) for step, statement in lines if f" {rows} " in f" {statement}"]
		assert [step for step, _statement in window] == ["BOUNDED_SINOGRAM", "test.pass", _AfterStage.name]
		assert window[2][1].startswith(f"Theta 0:6 {rows} X 0:8 ")
		assert all(" s" in statement for _step, statement in window)
		fused = window[0][1]
		assert "test.first" in fused and "test.second" in fused and "worker time" in fused
		for stage in stages:
			assert sum(stage.name in f"{step} {statement}" for step, statement in window) == 1
	assert len(lines) == 6


class _BrokenStream:
	def write(self, _text):
		raise BrokenPipeError(32, "Broken pipe")

	def flush(self):
		raise BrokenPipeError(32, "Broken pipe")


def test_broken_operator_stream_neither_stops_the_run_nor_leaves_a_span_open(monkeypatch):
	events = []
	monkeypatch.setattr("sys.stdout", _BrokenStream())
	Pipeline([_PassStage(), _AfterStage()], validate=False, execution_observer=events.append).run(
		_state(np.zeros((6, 3, 8), dtype=np.float32))
	)

	assert [event.phase for event in events] == [
		ExecutionSpanPhase.STARTED, ExecutionSpanPhase.COMPLETED,
	] * 2


@pytest.mark.integration
def test_operator_log_has_one_time_line_per_cuda_span(capsys):
	pytest.importorskip("cupy")
	from lftomo.pipeline import Backend
	from lftomo.pipeline.stages import (
		NegativeLogStage, PaganinFilterStage, VoDeadStripeStage, VoLargeStripeStage, VoSortStripeStage,
	)

	gpu = Backend(name="numpy", supports_gpu=True)
	vo = [
		VoDeadStripeStage(size=5, norm=False, device="cuda"), VoLargeStripeStage(size=5, device="cuda"),
		VoSortStripeStage(size=5, device="cuda"),
	]
	attenuation = 1 + 0.02 * np.random.default_rng(588).standard_normal((32, 6, 32), dtype=np.float32)
	Pipeline(vo, backend=gpu, initial_layout=ProjOrder, initial_domain=DataDomain.ATTENUATION).run(
		attach_source_geometry(
			LocalArray(attenuation, ProjOrder(32, 6, 32)), _scan(theta=32, rows=6, columns=32), _recon(),
			domain=DataDomain.ATTENUATION,
		),
	)
	phase = [PaganinFilterStage(alpha=2, device="cuda"), NegativeLogStage(epsilon=.4, maximum=.9, invert=True)]
	# Every third projection of 9: projections 0, 3 and 6 of the scan, 3 in the buffer.
	transmission = np.full((3, 16, 16), .8, dtype=np.float32)
	Pipeline(phase, backend=gpu, initial_layout=ProjOrder, initial_domain=DataDomain.TRANSMISSION).run(
		attach_source_geometry(
			LocalArray(transmission, ProjOrder(3, 16, 16)), _scan(theta=9, rows=16, columns=16), _recon(),
			theta_stride=3, domain=DataDomain.TRANSMISSION,
		),
	)

	lines = _time_lines(capsys.readouterr().out)
	assert [step for step, _statement in lines] == ["CUDA_SINOGRAM", "CUDA_PROJECTION"]
	(_, sinogram), (_, projection) = lines
	assert all(stage.name in sinogram for stage in vo) and "; 6 rows;" in sinogram
	assert all(stage.name in projection for stage in phase) and "; 3 projections;" in projection
	assert projection.startswith("Theta 0:7:3 Y 0:16 X 0:16 ")
	assert all("host_to_device" in statement and "device_to_host" in statement for _step, statement in lines)
