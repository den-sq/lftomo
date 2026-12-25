"""CUDA stripe chains on device row blocks and their fusion with CUDA Gridrec."""

import gc
import threading
import weakref

import numpy as np
import pytest

from lftomo.config import Acquisition, Detector, Recon, Scan, StageConfig, TIFFStackProjections
from lftomo.pipeline import DataDomain, ExecutionKind, LocalArray, Pipeline, PipelineRunContext, PipelineState
from lftomo.pipeline import WindowConfig, validate_pipeline
from lftomo.pipeline.core import Backend
from lftomo.pipeline.execution import _BLOCK_ROWS, _device_block_rows
from lftomo.pipeline.stages import create_stage
from lftomo.pipeline.validation import _fused_reconstruction_start
from lftomo.util.shapes import ProjOrder, SinoOrder, Y
from lftomo.util.window import CTFov, TomoDataSet, TomoWindow
from tests.pipeline.test_directional_streaming import directional_scan  # noqa: F401
from tests.pipeline.test_streaming import _write_yaml

GPU = Backend(name="numpy", supports_gpu=True)


def _stages(vo=("cuda", "cuda", "cuda"), recon="gridrec_cuda", **recon_params):
	dead, large, sort = vo
	recon_params = {"circle_mask": False, "lateral_pad": 9, **recon_params}
	if recon == "gridrec":
		recon_params = {"circle_mask": False, "ncore": 1}
	return [create_stage(config) for config in (
		StageConfig(kind="stripe", algorithm="vo_dead", params={"size": 5, "device": dead}),
		StageConfig(kind="stripe", algorithm="vo_large", params={"size": 5, "device": large}),
		StageConfig(kind="stripe", algorithm="vo_sort", params={"size": 5, "device": sort}),
		StageConfig(kind="center", algorithm="manual", params={"value_px": 15.25, "tilt": .05}),
		StageConfig(kind="recon", algorithm=recon, params=recon_params),
	)]


def _rings():
	return [
		{"binning": 4, "radial_sigma": 4, "angular_span_deg": 60, "angular_samples": 90},
		{"binning": 2, "radial_sigma": 2, "angular_span_deg": 60, "angular_samples": 90},
	]


def _geometry(theta=48, rows=5, columns=32):
	physical = ProjOrder(theta, rows, columns)
	scan = Scan(
		energy_keV=20, pixel_size_um=1, n_projections=theta, degrees_per_fov=180,
		detector=Detector(pixel_size_um=1, rows=rows, columns=columns),
		acquisition=Acquisition(n_projections=theta, rotation_end_deg=180),
		projections=TIFFStackProjections(format="tiff_stack", path="projections"),
	)
	dataset = TomoDataSet.from_range(
		CTFov(theta, 180, 1), physical, Y(rows), dtype=np.float32,
		angles=np.linspace(0, np.pi, theta, endpoint=False),
	)
	return physical, scan, dataset


def _sinograms(theta=48, rows=5, columns=32, seed=588):
	"""Attenuation sinograms of a disk with dead, bright and partial stripes."""
	rng = np.random.default_rng(seed)
	angles = np.linspace(0, np.pi, theta, endpoint=False)
	offsets = np.arange(columns)[None, :] - (columns / 2 - .75)
	disk = 2 * .02 * np.sqrt(np.clip(10 ** 2 - (offsets - 4 * np.cos(angles)[:, None]) ** 2, 0, None))
	data = disk[None] + .01 * rng.standard_normal((rows, theta, columns))
	data[:, :, 5] = 0
	data[:, :, 11] += .3
	data[:, theta // 3:, 20] *= 1.5
	return data.astype(np.float32)


def _state(sinograms, layout, *, rows=None, storage=None):
	physical, scan, dataset = _geometry(sinograms.shape[1], sinograms.shape[0], sinograms.shape[2])
	rows = (0, sinograms.shape[0]) if rows is None else rows
	held = sinograms[rows[0]:rows[1]]
	array = held.copy() if layout is SinoOrder else np.ascontiguousarray(held.transpose(1, 0, 2))
	return PipelineState(
		LocalArray(array, layout(*array.shape)), scan, Recon(pipeline=[StageConfig(kind="test")]),
		backend=GPU, storage=storage, domain=DataDomain.ATTENUATION, dataset=dataset,
		source_window=TomoWindow.from_bounds(physical, y=rows, dtype=np.float32),
	)


def _run(stages, state, layout, events=None):
	pipeline = Pipeline(stages, backend=GPU, initial_layout=layout, initial_domain=DataDomain.ATTENUATION,
		execution_observer=None if events is None else events.append)
	return pipeline.run(state), pipeline.plan


def _segments(stages, layout=ProjOrder):
	physical, scan, dataset = _geometry()
	plan = validate_pipeline(stages, scan, GPU, mode="fragment", initial_layout=layout,
		initial_domain=DataDomain.ATTENUATION, dataset=dataset,
		source_window=TomoWindow.from_bounds(physical, dtype=np.float32))
	return [(segment.kind, segment.start, segment.stop) for segment in plan.segments]


@pytest.mark.parametrize("vo, recon, expected", [
	# A manual center supplies only its artifact, so Gridrec joins the Vo span.
	(("cuda", "cuda", "cuda"), "gridrec_cuda", [(ExecutionKind.CUDA_SINOGRAM, 0, 5)]),
	# A CPU Stage in the middle splits the span; the tail still fuses.
	(("cuda", "cpu", "cuda"), "gridrec_cuda", [
		(ExecutionKind.CUDA_SINOGRAM, 0, 1), (ExecutionKind.BOUNDED_SINOGRAM, 1, 2),
		(ExecutionKind.CUDA_SINOGRAM, 2, 5),
	]),
	(("cuda", "cuda", "cpu"), "gridrec_cuda", [
		(ExecutionKind.CUDA_SINOGRAM, 0, 2), (ExecutionKind.BOUNDED_SINOGRAM, 2, 3),
		(ExecutionKind.SEQUENTIAL, 3, 4), (ExecutionKind.SEQUENTIAL, 4, 5),
	]),
	# A CPU reconstruction keeps the Vo span as before.
	(("cuda", "cuda", "cuda"), "gridrec", [
		(ExecutionKind.CUDA_SINOGRAM, 0, 3), (ExecutionKind.SEQUENTIAL, 3, 4), (ExecutionKind.SEQUENTIAL, 4, 5),
	]),
])
def test_cuda_gridrec_joins_the_vo_span_through_a_manual_center(vo, recon, expected):
	stages = _stages(vo, recon)
	segments = _segments(stages)
	assert segments == expected
	# The runner starts its reconstruction phase where the span holding the reconstruction starts.
	assert _fused_reconstruction_start(stages, 4) == next(start for _kind, start, stop in segments if start <= 4 < stop)


def _fw(device, **params):
	return create_stage(StageConfig(kind="stripe", algorithm="fw", params={
		"device": device, "wname": "sym20", "sigma": 2, **params,
	}))


def test_cuda_fw_begins_a_device_span_after_cpu_stripes():
	*_, center, gridrec = _stages()
	stages = [_fw("cpu"), _fw("cuda", theta_mirror=True), center, gridrec]
	assert _segments(stages) == [
		(ExecutionKind.BOUNDED_SINOGRAM, 0, 1), (ExecutionKind.CUDA_SINOGRAM, 1, 4),
	]
	assert _fused_reconstruction_start(stages, 3) == 1


def test_cuda_fw_rejects_zero_extension():
	with pytest.raises(ValueError, match="zero_pad"):
		_fw("cuda", zero_pad=True)


def test_cuda_fw_rejects_silent_float64_downcast():
	from lftomo.pipeline import BufferSpec

	with pytest.raises(TypeError, match="float32"):
		_fw("cuda").bounded_work_requests(BufferSpec(SinoOrder(1, 49, 32), np.float64))


@pytest.mark.integration
@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("layout", [ProjOrder, SinoOrder])
def test_cuda_fw_matches_engine_with_explicit_extension_and_original_level(layout, mirror):
	cp = pytest.importorskip("cupy")
	prep = pytest.importorskip("gridrec_gpu.prep")
	# The original 49 angles give level 6. Resolving after mirroring would give 7.
	rows = _sinograms(theta=49)
	expected = []
	for row in rows:
		canvas = cp.asarray(np.concatenate((row, row[::-1])) if mirror else row.copy())
		prep.fw(canvas[:, None, :], wname="sym20", sigma=4 if mirror else 2, level=6, pad=False)
		expected.append(canvas[:len(row)].get())
	actual, _ = _run([_fw("cuda", theta_mirror=mirror)], _state(rows, layout), layout)
	result = np.asarray(actual.working_array)
	np.testing.assert_array_equal(result if layout is SinoOrder else result.swapaxes(0, 1), expected)


def _forced_blocks(monkeypatch, block_rows):
	"""Force the device block plan: ``"window"`` for one block, rows per block for two, None for the budget's plan."""
	from lftomo.pipeline import execution

	def blocks(budget, row_bytes, rows, reserved, *, together):
		return (rows, 1) if block_rows == "window" else (min(rows, block_rows), 2)
	monkeypatch.setattr(execution, "_device_block_rows", _device_block_rows if block_rows is None else blocks)


@pytest.mark.integration
@pytest.mark.parametrize("layout", [ProjOrder, SinoOrder])
# One block for the window, the budget's plan, and two alternating blocks whose edges fall inside and between
# slice pairs. Nine rows refill each block of up to three rows at least once.
@pytest.mark.parametrize("block_rows", ["window", None, 1, 2, 3])
def test_fused_gridrec_matches_the_unfused_spans(layout, block_rows, monkeypatch):
	pytest.importorskip("cupy")
	pytest.importorskip("gridrec_gpu")
	sinograms = _sinograms(rows=9)
	_forced_blocks(monkeypatch, "window")
	params = {"angular_ring": _rings(), "legacy_gain": False}
	# The runner used to start the reconstruction phase at Gridrec: a Vo span, then the center and Gridrec.
	vo_state, vo_plan = _run(_stages(**params)[:3], _state(sinograms, layout), layout)
	expected, recon_plan = _run(_stages(**params)[3:], vo_state, layout)
	assert [segment.kind for segment in vo_plan.segments + recon_plan.segments] == [
		ExecutionKind.CUDA_SINOGRAM, ExecutionKind.SEQUENTIAL, ExecutionKind.SEQUENTIAL,
	]

	_forced_blocks(monkeypatch, block_rows)
	events = []
	fused, plan = _run(_stages(**params), _state(sinograms, layout), layout, events)
	assert [segment.kind for segment in plan.segments] == [ExecutionKind.CUDA_SINOGRAM]
	np.testing.assert_array_equal(np.asarray(fused.working_array), np.asarray(expected.working_array))
	assert fused.domain is DataDomain.RECON and fused.artifacts["center"].shape == (9,)
	rows, theta, columns = sinograms.shape
	completed, = (event for event in events if event.phase.value == "completed")
	# Rows go up once; only the reconstructed planes come back.
	assert {(o.metric, o.scope): o.value for o in completed.resource_observations} == {
		("host_to_device", "sinogram_data"): rows * theta * columns * 4,
		("device_to_host", "reconstruction_data"): rows * columns * columns * 4,
	}
	# Each GPU member's time comes from CUDA event pairs: one per row for each Vo
	# Stage, one per slice pair for Gridrec. The manual center runs no kernels.
	timings = {timing.member.stage_name: timing for timing in completed.member_timings}
	for name, pairs in (("stripe.vo_dead", rows), ("stripe.vo_sort", rows), ("recon.gridrec_cuda", (rows + 1) // 2)):
		assert timings[name].worker.invocation_count == pairs
		assert timings[name].worker.basis.startswith("CUDA event time")
		assert timings[name].worker.sum_seconds > 0
	assert timings["center.manual"].worker is None
	assert timings["center.manual"].unavailable == ("cuda_kernel_timing",)

	# The Vo-only span gives the same rows in alternating blocks as in one.
	corrected, _plan = _run(_stages()[:3], _state(sinograms, layout), layout)
	np.testing.assert_array_equal(np.asarray(corrected.working_array), np.asarray(vo_state.working_array))


@pytest.mark.integration
@pytest.mark.parametrize("layout", [ProjOrder, SinoOrder])
@pytest.mark.parametrize("block_rows", ["window", 2])
def test_stages_that_change_nothing_leave_the_fused_span_whole(layout, block_rows, monkeypatch):
	pytest.importorskip("cupy")
	pytest.importorskip("gridrec_gpu")
	sinograms = _sinograms(rows=9)
	_forced_blocks(monkeypatch, block_rows)
	expected, _plan = _run(_stages(), _state(sinograms, layout), layout)

	def changes_nothing(kind, algorithm, **params):
		return create_stage(StageConfig(kind=kind, algorithm=algorithm, params=params))

	vo_dead, vo_large, vo_sort, center, gridrec = _stages()
	# Between Vo Stages, before the manual center and before Gridrec.
	stages = [
		vo_dead, changes_nothing("geometry", "movement", y=0, x=0), vo_large, vo_sort,
		changes_nothing("phase", "beta_scale", enabled=False), center,
		changes_nothing("phase", "negative_log", enabled=False), gridrec,
	]
	events = []
	actual, plan = _run(stages, _state(sinograms, layout), layout, events)

	assert [(segment.kind, segment.start, segment.stop) for segment in plan.segments] == [
		(ExecutionKind.CUDA_SINOGRAM, 0, 8),
	]
	np.testing.assert_array_equal(np.asarray(actual.working_array), np.asarray(expected.working_array))
	assert actual.domain is DataDomain.RECON and actual.artifacts["center"].shape == (9,)
	rows, theta, columns = sinograms.shape
	completed, = (event for event in events if event.phase.value == "completed")
	assert tuple(member.index for member in completed.span.members) == (0, 2, 3, 5, 7)
	assert {(o.metric, o.scope): o.value for o in completed.resource_observations} == {
		("host_to_device", "sinogram_data"): rows * theta * columns * 4,
		("device_to_host", "reconstruction_data"): rows * columns * columns * 4,
	}


@pytest.mark.integration
@pytest.mark.parametrize("edge_buffer_input", [False, True])
def test_fused_gridrec_reads_its_cropped_input_columns(edge_buffer_input, monkeypatch):
	pytest.importorskip("cupy")
	pytest.importorskip("gridrec_gpu")
	sinograms = _sinograms(rows=4)
	params = {"edge_buffer_left": 3, "edge_buffer_right": 2, "edge_buffer_input": edge_buffer_input}
	vo_state, _plan = _run(_stages(**params)[:3], _state(sinograms, SinoOrder), SinoOrder)
	expected, _plan = _run(_stages(**params)[3:], vo_state, SinoOrder)
	fused, plan = _run(_stages(**params), _state(sinograms, SinoOrder), SinoOrder)
	assert [segment.kind for segment in plan.segments] == [ExecutionKind.CUDA_SINOGRAM]
	assert np.asarray(fused.working_array).shape[-1] == sinograms.shape[-1] - 5
	np.testing.assert_array_equal(np.asarray(fused.working_array), np.asarray(expected.working_array))


@pytest.mark.integration
def test_gridrec_plan_is_one_device_artifact_across_windows(monkeypatch):
	pytest.importorskip("cupy")
	engine = pytest.importorskip("gridrec_gpu")
	plans = []

	class CountingPlan(engine.GridrecGPU):
		def __init__(self, *args, **kwargs):
			plans.append(weakref.ref(self))
			super().__init__(*args, **kwargs)

	sinograms = _sinograms(rows=6)
	windows = ((0, 3), (3, 6))
	fresh = [np.asarray(_run(_stages(), _state(sinograms, SinoOrder, rows=rows), SinoOrder)[0].working_array)
		for rows in windows]
	monkeypatch.setattr(engine, "GridrecGPU", CountingPlan)
	with PipelineRunContext(max_workers=1) as context:
		for rows, expected in zip(windows, fresh):
			state = _state(sinograms, SinoOrder, rows=rows, storage=context.storage)
			result, _plan = _run(_stages(), state, SinoOrder)
			np.testing.assert_array_equal(np.asarray(result.working_array), expected)
		assert len(plans) == 1
		# Each plan input is in the signature: changing one builds one plan, which the next window reuses.
		params = {}
		changes = ({"filter_name": "hann"}, {"lateral_pad": 4}, {"ifft": "full"}, {"legacy_gain": False},
			{"mode": "float"})
		for built, change in enumerate(changes, start=2):
			params.update(change)
			for rows in windows:
				_run(_stages(**params), _state(sinograms, SinoOrder, rows=rows, storage=context.storage), SinoOrder)
			assert len(plans) == built
		# The angles too: fewer views of the same rows.
		views = _sinograms(theta=40, rows=6)
		for rows in windows:
			_run(_stages(**params), _state(views, SinoOrder, rows=rows, storage=context.storage), SinoOrder)
		assert len(plans) == len(changes) + 2
		gc.collect()
		assert [plan() is None for plan in plans] == [True] * (len(plans) - 1) + [False]
	gc.collect()
	assert plans[-1]() is None


def test_device_blocks_alternate_two_pairs_and_shrink_to_the_rows_read_together():
	row = 100
	# A window of at most one block's rows is one block.
	assert _device_block_rows(10 ** 6, row, 1, 0, together=2) == (1, 1)
	assert _device_block_rows(10 ** 6, row, _BLOCK_ROWS, 0, together=1) == (_BLOCK_ROWS, 1)
	# A larger window alternates two blocks, however much the budget holds.
	assert _device_block_rows(10 ** 9, row, 4284, 0, together=1) == (_BLOCK_ROWS, 2)
	# The budget holds both blocks, the reserve and one row of margin.
	fits = (2 * _BLOCK_ROWS + 1) * row + 500
	assert _device_block_rows(fits, row, 16, 500, together=2) == (_BLOCK_ROWS, 2)
	# Short of that, rows go one per block: two for a Gridrec pair, one for a Vo-only span.
	assert _device_block_rows(fits - 1, row, 16, 500, together=2) == (1, 2)
	assert _device_block_rows(fits - 1, row, 16, 500, together=1) == (1, 1)
	assert _device_block_rows(0, row, 1, 500, together=2) == (1, 1)


@pytest.mark.integration
def test_device_budget_is_capped_by_the_pool_limit():
	cupy = pytest.importorskip("cupy")
	from lftomo.pipeline.execution import _device_budget

	pool = cupy.get_default_memory_pool()
	limit = pool.get_limit()
	held = cupy.empty(2 ** 20, dtype=np.uint8)
	try:
		pool.set_limit(size=pool.used_bytes() + 2 ** 24)
		assert _device_budget() == 2 ** 24
	finally:
		pool.set_limit(size=limit)
		del held


def _staging_threads():
	return [thread.name for thread in threading.enumerate() if thread.name.startswith("lftomo-cuda-staging")]


@pytest.mark.integration
@pytest.mark.parametrize("layout", [ProjOrder, SinoOrder])
@pytest.mark.parametrize("block_rows", [1, 2])
@pytest.mark.parametrize("reconstruct", [False, True])
def test_a_failing_row_ends_the_span_and_its_staging(layout, block_rows, reconstruct, monkeypatch):
	pytest.importorskip("cupy")
	pytest.importorskip("gridrec_gpu")
	from lftomo.pipeline.execution import run_cuda_sinogram_segment
	from lftomo.pipeline.stages import stripe

	sinograms = _sinograms(rows=9)
	stages = _stages() if reconstruct else _stages()[:3]
	_forced_blocks(monkeypatch, block_rows)
	expected = np.asarray(run_cuda_sinogram_segment(_state(sinograms, layout), stages).working_array)
	original = stripe.VoSortStripeStage.run_sinogram
	calls = []

	def failing(self, sinogram, state):
		calls.append(state.work_range.start.Y)
		if len(calls) == 4:
			raise RuntimeError("injected Vo failure")
		return original(self, sinogram, state)

	monkeypatch.setattr(stripe.VoSortStripeStage, "run_sinogram", failing)
	failures = []
	with pytest.raises(RuntimeError, match="injected Vo failure"):
		run_cuda_sinogram_segment(_state(sinograms, layout), stages,
			failure_observer=lambda stage, error: failures.append(stage.name))
	assert failures == ["stripe.vo_sort"] and not _staging_threads()
	# The failure leaves nothing behind: the next span gives the same result.
	monkeypatch.setattr(stripe.VoSortStripeStage, "run_sinogram", original)
	result = run_cuda_sinogram_segment(_state(sinograms, layout), stages)
	np.testing.assert_array_equal(np.asarray(result.working_array), expected)


def _fused_pipeline(tmp_path):
	pipeline = tmp_path / "pipeline.yaml"
	_write_yaml(pipeline, {"process_workers": 1, "pipeline": [
		{"kind": "read", "algorithm": "hdf5_dxchange", "params": {"order": "projection", "calibration_policy": "required"}},
		{"kind": "normalize", "algorithm": "weighted"},
		{"kind": "phase", "algorithm": "negative_log"},
		{"kind": "stripe", "algorithm": "vo_dead", "params": {"size": 5, "device": "cuda"}},
		{"kind": "stripe", "algorithm": "vo_sort", "params": {"size": 3, "device": "cuda"}},
		{"kind": "center", "algorithm": "manual", "params": {"value_px": 7.25, "tilt": .02}},
		{"kind": "recon", "algorithm": "gridrec_cuda", "params": {
			"circle_mask": False, "lateral_pad": 5, "legacy_gain": False,
			"angular_ring": [{"binning": 3, "radial_sigma": 2, "angular_samples": 60}],
		}},
		{"kind": "write", "algorithm": "tiff_slices", "params": {"naming_template": "slice_{slice:03d}.tif"}},
	]})
	return pipeline


@pytest.mark.integration
@pytest.mark.parametrize("axis", ["Y", "Theta"])
def test_runner_reconstructs_in_the_fused_span(tmp_path, directional_scan, axis, monkeypatch):  # noqa: F811
	pytest.importorskip("cupy")
	engine = pytest.importorskip("gridrec_gpu")
	import tifffile as tf
	import lftomo.runner as runner_module
	from lftomo.runner import run_reconstruction

	plans = []

	class CountingPlan(engine.GridrecGPU):
		def __init__(self, *args, **kwargs):
			plans.append(args[1])
			super().__init__(*args, **kwargs)

	monkeypatch.setattr(engine, "GridrecGPU", CountingPlan)
	pipeline = _fused_pipeline(tmp_path)
	config = WindowConfig(rows=6) if axis == "Y" else WindowConfig(rows=6, theta=4, axis="Theta")

	def run(output):
		events = []
		run_reconstruction(pipeline, directional_scan, output, GPU, window_config=config,
			execution_observer=events.append)
		spans = {
			(event.span.kind, tuple(member.stage_name for member in event.span.members))
			for event in events if event.phase.value == "completed" and event.span.kind is ExecutionKind.CUDA_SINOGRAM
		}
		paths = sorted(output.glob("slice_*.tif"))
		return [path.name for path in paths], np.stack([tf.memmap(path, mode="r") for path in paths]), spans

	vo = ("stripe.vo_dead", "stripe.vo_sort")
	fused = run(tmp_path / "fused")
	assert fused[2] == {(ExecutionKind.CUDA_SINOGRAM, vo + ("center.manual", "recon.gridrec_cuda"))}
	# Three windows share one plan.
	assert len(plans) == 1
	# Starting the reconstruction phase at Gridrec runs the Vo span and Gridrec separately.
	monkeypatch.setattr(runner_module, "_fused_reconstruction_start", lambda stages, index: index)
	split = run(tmp_path / "split")
	assert split[2] == {(ExecutionKind.CUDA_SINOGRAM, vo)}
	assert fused[0] == split[0] == [f"slice_{row:03d}.tif" for row in range(16)]
	np.testing.assert_array_equal(fused[1], split[1])
	assert np.ptp(fused[1]) > 0




@pytest.mark.integration
@pytest.mark.parametrize("axis", ["Y", "Theta"])
def test_capacity_check_covers_the_window_written_during_the_next_fused_span(
	tmp_path, directional_scan, axis, monkeypatch,  # noqa: F811
):
	pytest.importorskip("cupy")
	pytest.importorskip("gridrec_gpu")
	from lftomo.runner import run_reconstruction
	from tests.test_runner import _peak_parts, _shm_preflight

	peaks, room = _shm_preflight(monkeypatch)
	config = WindowConfig(rows=6) if axis == "Y" else WindowConfig(rows=6, theta=4, axis="Theta")
	pipeline = _fused_pipeline(tmp_path)
	result, = run_reconstruction(pipeline, directional_scan, tmp_path / "out", GPU, window_config=config)
	peak, = peaks
	measured = result.artifacts["measured_shared_memory_bytes"]
	assert measured <= peak
	room["available"] = peak - 1
	with pytest.raises(MemoryError) as error:
		run_reconstruction(pipeline, directional_scan, tmp_path / "again", GPU, window_config=config)
	# The run allocated more than its window plans alone.
	assert _peak_parts(str(error.value))["planned"] < measured


@pytest.mark.integration
@pytest.mark.parametrize("failing", ["write", "reconstruction"])
def test_runner_raises_a_failure_of_a_window_written_after_its_fused_span(
	tmp_path, directional_scan, failing, monkeypatch,  # noqa: F811
):
	pytest.importorskip("cupy")
	pytest.importorskip("gridrec_gpu")
	from lftomo.pipeline.stages.gridrec_cuda import _PairReconstruction
	from lftomo.pipeline.stages.write import TIFFSlicesWriteStage
	from lftomo.runner import run_reconstruction

	# The second of three windows fails while the third may already be reconstructing.
	owner, method = (TIFFSlicesWriteStage, "run") if failing == "write" else (_PairReconstruction, "finish")
	original = getattr(owner, method)
	calls = []

	def fail_second(self, state):
		calls.append(None)
		if len(calls) == 2:
			raise RuntimeError(f"injected {failing} failure")
		return original(self, state)

	monkeypatch.setattr(owner, method, fail_second)
	output = tmp_path / "out"
	with pytest.raises(RuntimeError, match=f"injected {failing} failure"):
		run_reconstruction(_fused_pipeline(tmp_path), directional_scan, output, GPU, window_config=WindowConfig(rows=6))
	assert not [thread for thread in threading.enumerate() if thread.name == "lftomo-reconstruct" and thread.is_alive()]
	# Windows are written in order: the first completely, the third not at all.
	written = sorted(path.name for path in output.glob("slice_*.tif"))
	assert written[:6] == [f"slice_{row:03d}.tif" for row in range(6)]
	assert not [name for name in written if int(name[6:9]) >= 12]
