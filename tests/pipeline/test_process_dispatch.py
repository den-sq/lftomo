import os
import sys
import time
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from lftomo.config import Acquisition, Detector, Recon, Scan, StageConfig, TIFFStackProjections
from lftomo.pipeline import LocalArray, DataDomain, Pipeline, PipelineRunContext
from lftomo.pipeline.core import ProjectionStage, Stage, StageContract
from lftomo.pipeline.dispatch import DispatchKind, DispatchSpec
from lftomo.pipeline.execution import (
	PipelineExecutor, WorkerTimeoutError, run_bounded_sinogram_segment,
)
from lftomo.pipeline.stages import (
	AffineSkewMovementStage,
	BeamTrackingNormalizeStage,
	BetaScaleStage,
	BronnikovAidedCorrectionFilterStage,
	BronnikovAidedCorrectionStage,
	HelicalIndexRemapStage,
	LayoutConvertStage,
	NegativeLogStage,
	PaganinFilterStage,
	PaganinStage,
	STAGE_DISPATCH,
	STAGE_REGISTRY,
	TIFFSlicesWriteStage,
	VoCenterStage,
	WeightedNormalizeStage,
	_build_stage_dispatch,
)
from lftomo.storage import ManagedBuffer
from lftomo.util.shapes import Proj, ProjOrder, ReconOrder, SinoOrder, Theta, X, Y
from tests.sample_data import attach_source_geometry


def _scan(theta=6, rows=2, columns=8):
	return Scan(
		energy_keV=20,
		pixel_size_um=1,
		ssd_cm=10,
		n_projections=theta,
		degrees_per_fov=180,
		detector=Detector(pixel_size_um=1, rows=rows, columns=columns),
		acquisition=Acquisition(n_projections=theta, rotation_end_deg=180),
		projections=TIFFStackProjections(format="tiff_stack", path="projections"),
		metadata={"flat_fields": np.stack([
			np.full((rows, columns), 20, np.float32),
			np.full((rows, columns), 40, np.float32),
			np.zeros((rows, columns), np.float32),
			np.zeros((rows, columns), np.float32),
		])},
	)


def _recon(output_path=None):
	return Recon(
		pipeline=[StageConfig(kind="test")], output_path=output_path,
		process_workers=2,
	)


def _write_forever(buffer):
	values = buffer.array()
	while True:
		values[0] += 1
		time.sleep(0.01)


def _set_value(buffer, value):
	buffer.array()[0] = value


def _worker_pid():
	return os.getpid()


def _worker_torch_threads():
	import torch

	return os.getpid(), torch.get_num_threads()


def _raise_deterministic_error():
	raise ValueError("deterministic kernel failure")


class _ObservedBACStage(BronnikovAidedCorrectionStage):
	def run_projection(self, image, state):
		import torch

		index = state.source_window.source_index("Theta", next(state.work_indices("Theta")))
		state.artifacts[f"bac_worker_{index}"] = (
			os.getpid(), torch.get_num_threads(),
		)
		return super().run_projection(image, state)


class _PreparedProjectionStage(ProjectionStage):
	dispatch = DispatchSpec(DispatchKind.PROCESS, "run_projection_kernel", per_projection=True)

	def prepare_projections(self, state):
		state.artifacts["prepared_by"] = os.getpid()
		state.artifacts["preparations"] = state.artifacts.get("preparations", 0) + 1
		state.artifacts["offset"] = float(np.asarray(state.working_array).mean())

	def run_projection(self, image, state):
		image += state.artifacts["offset"]

	def finish_projections(self, state):
		state.artifacts["completed_by"] = os.getpid()
		state.artifacts["completed_sum"] = float(np.asarray(state.working_array).sum())
		return state


@pytest.mark.system
@pytest.mark.parametrize("managed", [False, True])
def test_projection_lifecycle_prepares_and_summarizes_the_whole_assignment(managed):
	values = np.arange(48, dtype=np.float32).reshape(3, 2, 8)
	with PipelineRunContext(max_workers=2) if managed else nullcontext() as context:
		buffer = LocalArray(values.copy(), ProjOrder(*values.shape))
		if managed:
			buffer = context.storage.allocate(ProjOrder(*values.shape), np.float32)
			buffer.array()[...] = values
		state = attach_source_geometry(buffer, _scan(theta=3), _recon())
		stage = _PreparedProjectionStage()
		result = context.executor.run_stage(state, stage) if managed else stage.run(state)
		np.testing.assert_array_equal(np.asarray(result.working_array), values + values.mean())
		assert result.artifacts["preparations"] == 1
		assert result.artifacts["prepared_by"] == result.artifacts["completed_by"] == os.getpid()
		assert result.artifacts["completed_sum"] == float((values + values.mean()).sum())


class _AddSinogramStage(Stage):
	name = "test.add_sinogram"
	contract = StageContract()

	def run(self, state):
		return state

	def run_sinogram(self, sinogram, state):
		sinogram += 3


def test_registry_dispatch_is_mechanically_complete():
	assert set(STAGE_DISPATCH) == set(STAGE_REGISTRY)
	assert all(
		spec.kind is not DispatchKind.EXEMPT or spec.reason
		for spec in STAGE_DISPATCH.values()
	)
	assert STAGE_DISPATCH["normalize.taper_blended"].kind is DispatchKind.PROCESS
	assert STAGE_DISPATCH["recon.gridrec"].kind is DispatchKind.ENGINE
	assert STAGE_DISPATCH["read.hdf5_dxchange"].kind is DispatchKind.THREAD
	with pytest.raises(ValueError, match="requires an explicit dispatch classification"):
		_build_stage_dispatch({**STAGE_REGISTRY, "test.unclassified": _AddSinogramStage})


def _worker_slot():
	from lftomo.pipeline import execution

	# Hold each task long enough that the pool starts every worker.
	time.sleep(0.2)
	return execution._WORKER_SLOT


@pytest.mark.system
def test_pool_workers_hold_distinct_per_worker_slots():
	executor = PipelineExecutor(2, context="spawn")
	try:
		assert sorted(set(executor.submit_all(_worker_slot, [()] * 4))) == [0, 1]
	finally:
		executor.close()


@pytest.mark.system
def test_pool_is_persistent_across_stage_submissions():
	executor = PipelineExecutor(1, context="spawn")
	try:
		first = executor.submit_all(_worker_pid, [()])
		second = executor.submit_all(_worker_pid, [()])
		assert first == second
	finally:
		executor.close()


@pytest.mark.system
def test_completed_kernel_error_does_not_discard_healthy_pool():
	executor = PipelineExecutor(1, context="spawn")
	try:
		before = executor.submit_all(_worker_pid, [()])
		with pytest.raises(ValueError, match="deterministic kernel failure"):
			executor.submit_all(_raise_deterministic_error, [()])
		after = executor.submit_all(_worker_pid, [()])
		assert after == before
	finally:
		executor.close()


def test_ndarray_bounded_segment_checks_cancellation_before_each_kernel():
	state = attach_source_geometry(
		LocalArray(np.ones((2, 3, 4), dtype=np.float32), ProjOrder(2, 3, 4)),
		_scan(theta=2, rows=3, columns=4), _recon(),
		domain=DataDomain.ATTENUATION,
	)
	checkpoints = []
	run_bounded_sinogram_segment(
		state,
		[_AddSinogramStage(), _AddSinogramStage()],
		checkpoint=lambda: checkpoints.append(None),
	)
	assert len(checkpoints) == 6


def test_engine_internal_core_budget_is_scoped_to_the_call(monkeypatch):
	stage = VoCenterStage(ncore=7)
	stage.contract = replace(stage.contract, required_pad=replace(
		stage.contract.required_pad, future_pad=(ProjOrder(0, 1, 0), ProjOrder(0, 2, 0)),
	))
	original_params = stage.params
	original_contract = stage.contract
	seen = []

	def capture(state):
		seen.append((stage.params.ncore, stage.contract.required_pad))
		return state

	monkeypatch.setattr(stage, "run", capture)
	state = attach_source_geometry(
		LocalArray(np.ones((4, 2, 8), dtype=np.float32), ProjOrder(4, 2, 8)), _scan(theta=4), _recon(),
		domain=DataDomain.TRANSMISSION,
	)
	PipelineExecutor(2).run_stage(state, stage)
	assert len(seen) == 1
	assert seen[0][0] == 2
	assert seen[0][1] is original_contract.required_pad
	assert stage.params is original_params
	assert stage.contract is original_contract
	assert stage.params.ncore == 7


@pytest.mark.system
@pytest.mark.parametrize("assignment", [None, Theta.drange(1, 5, 2)])
def test_process_normalization_receives_only_handles_and_matches_serial(monkeypatch, assignment):
	scan = _scan()
	shape = ProjOrder(Theta=6, Y=2, X=8)
	with PipelineRunContext(max_workers=2) as context:
		raw = context.storage.allocate(shape, np.uint16, role="raw_staging")
		raw.array()[...] = 10
		state = attach_source_geometry(
			raw, scan, _recon(), storage=context.storage, executor=context.executor,
			domain=DataDomain.RAW, work_range=assignment,
		theta_start=1, theta_stride=2, physical_theta=12)
		captured = []
		original = context.executor.submit_all

		def inspect(function, arguments):
			items = list(arguments)
			captured.extend(items)
			return original(function, items)

		monkeypatch.setattr(context.executor, "submit_all", inspect)
		result = context.executor.run_stage(
			state, WeightedNormalizeStage(),
		)

		assert all(isinstance(task[0], ManagedBuffer) for task in captured)
		assert all(isinstance(task[2].artifacts["flat_fields"], ManagedBuffer) for task in captured)
		assert all("flat_fields" not in task[2].scan.metadata for task in captured)
		assert "projection_start" not in result.artifacts
		assert "projection_count" not in result.artifacts
		expected = np.full((6, 2, 8), 10, dtype=np.float32)
		for index in range(6) if assignment is None else (1, 3):
			global_index = 1 + 2 * index
			expected[index] = 10 / (
				20 * (1 - global_index / 12) + 40 * (global_index / 12)
			)
		np.testing.assert_allclose(np.asarray(result.working_array), expected)


@pytest.mark.system
@pytest.mark.parametrize("layout", [ProjOrder, SinoOrder])
@pytest.mark.parametrize("managed", [False, True])
def test_beta_scale_processes_only_assigned_projections_once(layout, managed):
	shape = ProjOrder(4, 3, 5).to(layout)
	values = np.arange(1, 61, dtype=np.float32).reshape(4, 3, 5)
	if layout is SinoOrder:
		values = values.transpose(1, 0, 2).copy()
	scan = _scan(theta=4, rows=3, columns=5)
	scaled = values.copy()
	BetaScaleStage().run(attach_source_geometry(
		LocalArray(scaled, shape), scan, _recon(),
		domain=DataDomain.ATTENUATION,
	))
	expected = values.copy()
	index = layout.point_index(Theta=slice(1, 4, 2), Y=slice(1, 2))
	expected[index] = scaled[index]
	with PipelineRunContext(max_workers=2) if managed else nullcontext() as context:
		working = (
			context.storage.allocate(shape, values.dtype, role="normalized")
			if managed else LocalArray(values.copy(), shape)
		)
		if managed:
			working.array()[...] = values
		state = attach_source_geometry(
			working, scan, _recon(),
			storage=context.storage if managed else None,
			executor=context.executor if managed else None,
			domain=DataDomain.ATTENUATION, work_range=Theta.drange(1, 4, 2),
		)
		state.source_window = state.source_window.rescope(pad=ProjOrder(0, 1, 0))
		result = (
			context.executor.run_stage(state, BetaScaleStage())
			if managed else BetaScaleStage().run(state)
		)
		np.testing.assert_array_equal(np.asarray(result.working_array), expected)


@pytest.mark.system
def test_process_phase_chain_matches_intentionally_coupled_stage():
	values = np.full((4, 2, 8), 0.8, dtype=np.float32)
	values[:, :, 3:5] = 0.4
	scan = _scan(theta=4)
	expected = values.copy()
	PaganinStage(alpha=0.06).run(attach_source_geometry(
		LocalArray(expected, ProjOrder(*expected.shape)), scan, _recon(),
		domain=DataDomain.TRANSMISSION,
	))
	with PipelineRunContext(max_workers=2) as context:
		working = context.storage.allocate(
			ProjOrder(Theta=4, Y=2, X=8), np.float32, role="normalized",
		)
		working.array()[...] = values
		state = attach_source_geometry(
			working, scan, _recon(), storage=context.storage, executor=context.executor,
			domain=DataDomain.TRANSMISSION,
		)
		state = context.executor.run_stage(state, PaganinFilterStage(alpha=0.06))
		state = context.executor.run_stage(state, NegativeLogStage())
		np.testing.assert_allclose(np.asarray(state.working_array), expected, rtol=1e-5, atol=1e-6)


@pytest.mark.system
@pytest.mark.parametrize("worker_threads", [4, 1])
def test_real_bac_process_threads_follow_worker_budget_without_raising_user_limit(
	monkeypatch, worker_threads,
):
	torch = pytest.importorskip("torch")
	pytest.importorskip("hotopy.holo")
	parent_threads = torch.get_num_threads()
	monkeypatch.setenv("OMP_NUM_THREADS", str(worker_threads))
	monkeypatch.setenv("MKL_NUM_THREADS", str(worker_threads))
	monkeypatch.setattr(os, "process_cpu_count", lambda: 4, raising=False)
	values = np.full((4, 8, 8), 0.8, dtype=np.float32)
	values[:, 2:6, 2:6] = 0.4
	scan = _scan(theta=4, rows=8, columns=8)
	expected = values.copy()
	BronnikovAidedCorrectionStage(alpha=2, gamma=1.25, device="cpu").run(
		attach_source_geometry(
			LocalArray(expected, ProjOrder(*expected.shape)), scan, _recon(),
			domain=DataDomain.TRANSMISSION,
		),
	)
	assert torch.get_num_threads() == parent_threads

	with PipelineRunContext(max_workers=2) as context:
		before = context.executor.submit_all(_worker_torch_threads, [(), ()])
		assert all(threads == worker_threads for _pid, threads in before)
		pool = context.executor._pool
		worker_pids = set(pool._processes)
		working = context.storage.allocate(ProjOrder(4, 8, 8), np.float32, role="normalized")
		for _repeat in range(2):
			working.array()[...] = values
			state = attach_source_geometry(
				working, scan, _recon(), storage=context.storage, executor=context.executor,
				domain=DataDomain.TRANSMISSION,
			)
			result = context.executor.run_stage(
				state, _ObservedBACStage(alpha=2, gamma=1.25, device="cpu"),
			)
			observations = [result.artifacts[f"bac_worker_{index}"] for index in range(4)]
			assert all(pid in worker_pids and pid != os.getpid() for pid, _threads in observations)
			assert all(threads == min(worker_threads, 2) for _pid, threads in observations)
			assert context.executor._pool is pool
			assert set(pool._processes) == worker_pids
			np.testing.assert_allclose(
				np.asarray(result.working_array), expected, rtol=2e-6, atol=2e-7,
			)
	assert torch.get_num_threads() == parent_threads


@pytest.mark.system
def test_process_bac_filter_then_negative_log_matches_coupled_stage(
	tmp_path, monkeypatch,
):
	package = tmp_path / "hotopy"
	package.mkdir()
	(package / "__init__.py").write_text("", encoding="utf-8")
	(package / "holo.py").write_text(
		"""import numpy as np

class BronnikovAidedCorrection:
	# The Stage sets gamma, device and the published kernel, as on HoToPy's filter.
	def __call__(self, image):
		correction = -np.fft.ifft2(np.fft.fft2(image - 1) * self.kernel).real
		return -np.log(image / (1 - self.gamma * correction))
""",
		encoding="utf-8",
	)
	monkeypatch.syspath_prepend(str(tmp_path))
	monkeypatch.delitem(sys.modules, "hotopy.holo", raising=False)
	monkeypatch.delitem(sys.modules, "hotopy", raising=False)
	values = np.full((4, 8, 8), 0.8, dtype=np.float32)
	values[:, 2:6, 2:6] = 0.4
	scan = _scan(theta=4, rows=8, columns=8)
	expected = values.copy()
	BronnikovAidedCorrectionStage(alpha=2, gamma=1.25).run(attach_source_geometry(
		LocalArray(expected, ProjOrder(*expected.shape)), scan, _recon(),
		domain=DataDomain.TRANSMISSION,
	))
	with PipelineRunContext(max_workers=2) as context:
		working = context.storage.allocate(ProjOrder(4, 8, 8), np.float32, role="normalized")
		working.array()[...] = values
		state = attach_source_geometry(
			working, scan, _recon(), storage=context.storage, executor=context.executor,
			domain=DataDomain.TRANSMISSION,
		)
		state = context.executor.run_stage(
			state, BronnikovAidedCorrectionFilterStage(alpha=2, gamma=1.25),
		)
		state = context.executor.run_stage(state, NegativeLogStage(epsilon=None))
		np.testing.assert_allclose(np.asarray(state.working_array), expected, rtol=2e-6, atol=2e-7)


@pytest.mark.system
def test_process_beam_tracking_matches_serial_and_merges_qc():
	scan = _scan(theta=6, rows=64, columns=64)
	gradient = np.linspace(0, 1, 64, dtype=np.float32)[None, :]
	scan.metadata["flat_fields"][0] += gradient
	scan.metadata["flat_fields"][1] += 2 * gradient
	values = np.full((6, 64, 64), 10, dtype=np.uint16)
	params = {"schedule": {"kind": "linear", "alpha": 0, "beta": 1}}
	expected = values.copy()
	expected_input = attach_source_geometry(
		LocalArray(expected, ProjOrder(*expected.shape)), scan, _recon(),
		domain=DataDomain.RAW,
	)
	expected_state = BeamTrackingNormalizeStage(**params).run(expected_input)
	with PipelineRunContext(max_workers=2) as context:
		working = context.storage.allocate(ProjOrder(6, 64, 64), np.uint16, role="raw_staging")
		working.array()[...] = values
		state = attach_source_geometry(
			working, scan, _recon(), storage=context.storage, executor=context.executor,
			domain=DataDomain.RAW,
		)
		result = context.executor.run_stage(state, BeamTrackingNormalizeStage(**params))
		np.testing.assert_allclose(
			np.asarray(result.working_array), np.asarray(expected_state.working_array),
		)
		assert "projection_count" not in result.artifacts["beam_tracking_qc"]


@pytest.mark.parametrize("stage, scoped", [
	(LayoutConvertStage(target="sinogram", reason="dispatch parity"), False),
	(AffineSkewMovementStage(
		transition_to="sinogram", pad_x=1, skew_degrees=1.5,
		movement_enabled=True, movement_x=0.25,
	), False),
	(AffineSkewMovementStage(
		transition_to="sinogram", skew_degrees=1.5,
		movement_enabled=True, movement_y=0.75, movement_x=0.25,
	), True),
	(HelicalIndexRemapStage(
		pitch_px_per_projection=0.25, crop_valid=True,
	), False),
])
@pytest.mark.system
def test_out_of_place_process_fills_match_serial_and_use_handles(stage, scoped, monkeypatch):
	values = np.arange(4 * 6 * 8, dtype=np.float32).reshape(4, 6, 8)
	scan = _scan(theta=4, rows=6, columns=8)
	if scoped:
		# Exact Fresnel propagation of translated Gaussian thickness maps.
		with np.load(Path(__file__).parents[1] / "fixtures" / "phase_affine_reference.npz") as record:
			values = record["transmission"].copy()
		scan = _scan(theta=11, rows=200, columns=12)
	expected_values = values.copy()
	expected_input = attach_source_geometry(
		LocalArray(expected_values, ProjOrder(*expected_values.shape)), scan, _recon(),
		domain=DataDomain.TRANSMISSION,
		theta_start=2 if scoped else 0, y_start=100 if scoped else 0,
		physical_y=200 if scoped else 6,
	)
	if scoped:
		import cv2
		from scipy.ndimage import shift

		window = expected_input.source_window.rescope(
			pad=ProjOrder(0, 3, 0), pad_after=ProjOrder(0, 4, 0),
		)
		expected_input.source_window = window
		future = (ProjOrder(0, 1, 0), ProjOrder(0, 2, 0))
		stage.contract = replace(stage.contract, required_pad=replace(
			stage.contract.required_pad, future_pad=future,
		))
		own = stage.contract.required_pad.resolve(
			scan, expected_input.dataset.step_shape,
			physical_shape=expected_input.dataset.physical_shape,
		)
		zero = ProjOrder(0, 0, 0)
		writes = window.rescope(
			pad=ProjOrder.param_max(window.pad_before - future[0], zero),
			pad_after=ProjOrder.param_max(window.pad_after - future[1], zero),
		)
		reads = writes.rescope(
			pad=ProjOrder.param_max(writes.pad_before - own[0], zero),
			pad_after=ProjOrder.param_max(writes.pad_after - own[1], zero),
		)
		# The reference transforms only the declared input, then publishes only
		# its output rows; a serial/process parity check alone misses a shared bug.
		reference = values.transpose(1, 0, 2).copy()
		for projection, source_projection in enumerate(window.with_pad().int_iter("Theta")):
			image = values[projection, reads.internal.axis_slice("Y"), :]
			fraction = source_projection / expected_input.dataset.physical_shape.Theta
			image = shift(image, (0.75 * fraction, 0.25 * fraction),
				order=3, mode="constant", cval=0.0)
			matrix = cv2.getRotationMatrix2D((reads.shape.X / 2, reads.shape.Y / 2), 1.5, 1.0)
			image = cv2.warpAffine(image, matrix, (reads.shape.X, reads.shape.Y), flags=cv2.INTER_CUBIC)
			reference[writes.internal.axis_slice("Y"), projection] = image[
				writes.pos.Y - reads.pos.Y:writes.pos.Y - reads.pos.Y + writes.shape.Y,
			]
	expected = stage.run(expected_input)
	if scoped:
		np.testing.assert_array_equal(np.asarray(expected.working_array), reference)
	with PipelineRunContext(max_workers=2) as context:
		working = context.storage.allocate(ProjOrder(*values.shape), np.float32, role="normalized")
		working.array()[...] = values
		state = attach_source_geometry(
			working, scan, _recon(), storage=context.storage, executor=context.executor,
			domain=DataDomain.TRANSMISSION,
		)
		if scoped:
			state.dataset = expected_input.dataset
			state.source_window = window
		captured = []
		original = context.executor.submit_all

		def inspect(function, arguments):
			items = list(arguments)
			captured.extend(items)
			return original(function, items)

		monkeypatch.setattr(context.executor, "submit_all", inspect)
		result = context.executor.run_stage(state, stage)
		assert isinstance(result.working_array, ManagedBuffer)
		assert captured
		assert all(isinstance(task[0], ManagedBuffer) for task in captured)
		assert all(isinstance(task[1], ManagedBuffer) for task in captured)
		if isinstance(stage, (LayoutConvertStage, HelicalIndexRemapStage)):
			assert all(type(task[0].shape) is Proj for task in captured)
			assert all(type(task[1].shape) is Proj for task in captured)
		np.testing.assert_allclose(
			np.asarray(result.working_array), np.asarray(expected.working_array),
		)
		if scoped:
			np.testing.assert_array_equal(np.asarray(result.working_array), reference)
		assert result.source_window.pos == expected.source_window.pos
		assert result.source_window.shape == expected.source_window.shape


@pytest.mark.system
@pytest.mark.parametrize("assignment", [None, Y.drange(1, 3, 2)])
def test_bounded_process_child_mutation_is_visible_in_parent(assignment):
	with PipelineRunContext(max_workers=2) as context:
		working = context.storage.allocate(ProjOrder(4, 3, 5), np.float32, role="normalized")
		working.array().fill(2)
		state = attach_source_geometry(
			working, _scan(theta=4, rows=3, columns=5), _recon(),
			storage=context.storage, executor=context.executor,
			domain=DataDomain.TRANSMISSION, work_range=assignment,
		)
		run_bounded_sinogram_segment(
			state, [_AddSinogramStage()], executor=context.executor,
		)
		expected = np.full((4, 3, 5), 2, dtype=np.float32)
		expected[:, slice(None) if assignment is None else slice(1, 3, 2), :] += 3
		np.testing.assert_array_equal(working.array(), expected)


def test_tiff_process_dispatch_passes_handles_not_slices(tmp_path, monkeypatch):
	with PipelineRunContext(max_workers=2) as context:
		working = context.storage.allocate(
			ReconOrder(Y=2, Z=4, X=4), np.float32, role="reconstruction",
		)
		working.array()[...] = 1
		state = attach_source_geometry(
			working, _scan(theta=2, rows=2, columns=4), _recon(tmp_path),
			storage=context.storage, executor=context.executor,
			domain=DataDomain.RECON,
		)
		captured = []

		def serial_capture(function, arguments):
			items = list(arguments)
			captured.extend(items)
			for args in items:
				function(*args)
			return [None] * len(items)

		monkeypatch.setattr(context.executor, "submit_all", serial_capture)
		TIFFSlicesWriteStage(processes=2).run(state)

		assert captured
		assert all(isinstance(task[0], ManagedBuffer) for task in captured)
		assert not any(isinstance(item, np.ndarray) for task in captured for item in task)


@pytest.mark.system
def test_timeout_kills_writer_and_recreates_pool():
	with PipelineRunContext(max_workers=1) as context:
		working = context.storage.allocate(X(1), np.int64, role="test")
		executor = PipelineExecutor(1, timeout_seconds=0.2, context="spawn")
		try:
			with pytest.raises(WorkerTimeoutError):
				executor.submit_all(_write_forever, [(working,)])
			stopped = int(working.array()[0])
			time.sleep(0.15)
			assert int(working.array()[0]) == stopped

			# Pool recreation includes a fresh interpreter startup; the short
			# deadline above exists only to exercise forced termination.
			executor.timeout_seconds = 2
			executor.submit_all(_set_value, [(working, 99)])
			assert working.array()[0] == 99
		finally:
			executor.close()
