from dataclasses import replace
from uuid import uuid4

import numpy as np
import pytest

from lftomo.config import Acquisition, Detector, Recon, Scan, StageConfig, TIFFStackProjections
from lftomo.pipeline import (
	Backend,
	DataDomain,
	LocalArray,
	NumpyBackend,
	Pipeline,
	PipelineRunContext,
	PipelineState,
	Stage,
	StageContract,
	WindowConfig,
	resolve_streaming_plan,
	validate_pipeline,
)
from lftomo.pipeline.planning import ExecutionKind
from lftomo.pipeline.stages import (
	DetectorDistortionStage, NegativeLogStage, PaganinFilterStage, SkewCorrectStage, TIFFStackReadStage,
	ZingerFilterStage,
)
from lftomo.pipeline.stages import create_stage
from lftomo.pipeline.stages.normalize import TaperBlendedNormalizeStage, ThetaSwitchNormalizeStage, WeightedNormalizeStage
from lftomo.prep.flat import weighted_normalize
from lftomo.util.mem import SharedNPArray
from lftomo.util.shapes import GenericOrder, ProjOrder, SinoOrder, Y
from lftomo.util.window import CTFov, TomoDataSet, TomoWindow
from tests.sample_data import attach_source_geometry


class PassThroughStage(Stage):
	contract = StageContract(accepts=(SinoOrder,), produces=SinoOrder)

	def __init__(self, name):
		self.name = name

	def run(self, state):
		return state


def _scan(flat_fields, *, rows=2, columns=2, projections=3):
	return Scan(
		energy_keV=20,
		pixel_size_um=1.0,
		ssd_cm=10.0,
		n_projections=projections,
		degrees_per_fov=180,
		detector=Detector(pixel_size_um=1.0, rows=rows, columns=columns),
		acquisition=Acquisition(n_projections=projections, rotation_end_deg=180),
		projections=TIFFStackProjections(format="tiff_stack", path="projections"),
		metadata={"flat_fields": flat_fields},
	)


def _classic(source, flats):
	shape = SinoOrder(Y=2, Theta=3, X=2)
	output_memory = SharedNPArray(f"normalize-output-{uuid4().hex}", shape, np.float32, allocate=True)
	source_memory = SharedNPArray(f"normalize-source-{uuid4().hex}", shape, np.float32, allocate=True)
	flat_memory = SharedNPArray(
		f"normalize-flats-{uuid4().hex}", GenericOrder(*flats.shape), np.float32, allocate=True
	)
	try:
		with source_memory as values:
			values[:] = source
		with flat_memory as values:
			values[:] = flats
		window = TomoWindow(shape, Y(0), Y(0), Y(1), np.float32, np.float32)
		for projection in range(shape.Theta):
			weighted_normalize(output_memory, flat_memory, source_memory, window, projection)
		with output_memory as values:
			return values.copy()
	finally:
		output_memory.shutdown()
		source_memory.shutdown()
		flat_memory.shutdown()


def test_weighted_normalize_stage_matches_classic_function_in_pipeline():
	source = np.arange(12, dtype=np.float32).reshape(2, 3, 2) + 10
	flats = np.array([
		[[6, 8], [10, 12]],
		[[10, 12], [14, 16]],
		[[1, 2], [3, 4]],
		[[2, 3], [4, 5]],
	], dtype=np.float32)
	expected = _classic(source, flats)
	working = source.copy()
	state = attach_source_geometry(
		working_array=LocalArray(working, SinoOrder(*working.shape)),
		scan=_scan(flats),
		recon=Recon(pipeline=[StageConfig(kind="normalize")]),
	)

	result = Pipeline([
		PassThroughStage("read"),
		WeightedNormalizeStage(),
		PassThroughStage("noop"),
	], backend=NumpyBackend()).run(state)

	assert np.asarray(result.working_array) is working
	assert WeightedNormalizeStage.contract.mutates_input is False
	assert WeightedNormalizeStage.contract.window_axes == ("Y", "Theta")
	assert WeightedNormalizeStage.contract.consumes_artifacts == ()
	assert "flat_fields" not in result.artifacts
	np.testing.assert_allclose(result.working_array, expected, rtol=1e-6)


@pytest.mark.parametrize("layout,flat_origin", [(ProjOrder, "selected"), (SinoOrder, "physical")])
@pytest.mark.parametrize("stage", [WeightedNormalizeStage(), ThetaSwitchNormalizeStage(gain_averaging=True), TaperBlendedNormalizeStage()])
@pytest.mark.parametrize("future,active", [((Y(1), Y(2)), slice(0, 5)), ((Y(0), Y(1)), slice(1, 4))])
def test_legacy_flat_fields_are_sliced_from_the_canonical_source_window(layout, flat_origin, stage, future, active):
	physical = ProjOrder(Theta=8, Y=8, X=2)
	detector_rows = np.arange(physical.Y, dtype=np.float32)
	if flat_origin == "selected":
		detector_rows = detector_rows[1:7]
	gain = np.broadcast_to(20 + 10 * detector_rows[:, None], (len(detector_rows), 2))
	flats = np.stack([gain, gain + 16, np.zeros_like(gain), np.zeros_like(gain)])
	dataset = TomoDataSet.from_range(
		CTFov(8, 180, 1), physical, Y.drange(1, 7, 2), dtype=np.uint16,
		angles=np.linspace(0, np.pi, 8, endpoint=False),
	)
	window = TomoWindow.from_bounds(
		physical, y=(3, 5), theta=(1, 8, 3), halo=(Y(1), Y(2)), dtype=np.uint16,
	)
	working = np.full(layout(Y=5, Theta=3, X=2).as_tuple(), 10, dtype=np.uint16)
	state = PipelineState(
		LocalArray(working, layout(*working.shape)), _scan(flats, rows=8, projections=8),
		Recon(pipeline=[StageConfig(kind="normalize")]),
		dataset=dataset, source_window=window,
	)
	stage.contract = replace(stage.contract, required_pad=replace(stage.contract.required_pad, future_pad=future))
	result = stage.run(state)

	assert result.working_array.dtype == np.float32
	np.testing.assert_array_equal(working, 10)
	for index, projection in enumerate((1, 4, 7)):
		expected_gain = 20 + 10 * np.arange(2, 7)[:, None] + 2 * projection
		expected = np.full((5, 2), 10, dtype=np.float32)
		expected[active] = (10 / expected_gain)[active]
		np.testing.assert_allclose(np.asarray(result.working_array)[layout.point_index(Theta=index)], expected)
	assert result.source_window is window
	assert "flat_fields" not in result.artifacts
	assert state.scan.metadata["flat_fields"].shape == (4, len(detector_rows), 2)


def test_float32_normalization_replaces_raw_handle_after_successful_handoff():
	flats = np.stack([
		np.full((2, 2), 20), np.full((2, 2), 20),
		np.zeros((2, 2)), np.zeros((2, 2)),
	]).astype(np.float32)
	with PipelineRunContext() as context:
		buffer = context.storage.allocate(SinoOrder(Y=2, Theta=3, X=2), np.float32)
		buffer.array()[...] = 10
		state = attach_source_geometry(
			working_array=buffer,
			scan=_scan(flats),
			recon=Recon(pipeline=[StageConfig(kind="normalize")]),
			storage=context.storage,
		)

		result = WeightedNormalizeStage().run(state)

		assert isinstance(result.working_array, SharedNPArray)
		assert result.working_array is not buffer
		assert result.working_array.name != buffer.name
		np.testing.assert_allclose(np.asarray(result.working_array), 0.5)
		assert any(
			event["action"] == "retire" and event["name"] == buffer.name
			for event in context.storage.allocation_events
		)


def test_taper_normalize_projection_batch_uses_global_theta_weights():
	working = np.full((2, 2, 2), 10, dtype=np.uint16)
	flats = np.stack([
		np.full((2, 2), 20), np.full((2, 2), 40),
		np.zeros((2, 2)), np.zeros((2, 2)),
	]).astype(np.float32)
	scan = _scan(flats)
	scan.n_projections = 4
	state = attach_source_geometry(
		working_array=LocalArray(working, ProjOrder(*working.shape)),
		scan=scan,
		recon=Recon(pipeline=[StageConfig(kind="normalize")]),
	theta_start=2, physical_theta=4)
	stage = TaperBlendedNormalizeStage()

	result = stage.run(state)

	assert stage.contract.accepted_layouts == (ProjOrder, SinoOrder)
	np.testing.assert_allclose(np.asarray(result.working_array)[0], 10 / 30)
	np.testing.assert_allclose(np.asarray(result.working_array)[1], 10 / 35)
	assert "projection_start" not in result.artifacts
	assert "projection_count" not in result.artifacts


def _detector_counts(rng, physical):
	"""Return pre/post gain and dark maps, with one zero gain, and raw counts."""

	dark = rng.uniform(80, 120, (2, physical.Y, physical.X))
	gain = dark + rng.uniform(1500, 3000, (2, physical.Y, physical.X))
	flats = np.stack([gain[0], gain[1], dark[0], dark[1]]).astype(np.float32)
	transmission = rng.uniform(0.3, 0.9, physical.as_tuple())
	raw = np.rint(dark[0] + transmission * (gain[0] - dark[0])).astype(np.uint16)
	raw[physical.Theta // 2, physical.Y // 2, physical.X // 2] = 60000
	# A zero gain takes the smallest nonzero magnitude for either subtraction mode.
	flats[:, 3, 2] = 0
	return flats, raw


def test_cuda_weighted_rejects_cpu_backend_before_preparation():
	flats, raw = _detector_counts(np.random.default_rng(588), ProjOrder(Theta=3, Y=4, X=5))
	state = attach_source_geometry(
		LocalArray(raw, ProjOrder(*raw.shape)), _scan(flats, rows=4, columns=5),
		Recon(pipeline=[StageConfig(kind="normalize")]), domain=DataDomain.RAW,
	)
	with pytest.raises(TypeError, match="GPU-capable backend"):
		WeightedNormalizeStage(device="cuda").run(state)
	assert "flat_fields" not in state.artifacts


@pytest.mark.parametrize("normalize,zinger,expected", [
	("cuda", "cuda", [(0, 1, ExecutionKind.SEQUENTIAL), (1, 5, ExecutionKind.CUDA_PROJECTION)]),
	("cpu", "cuda", [
		(0, 1, ExecutionKind.SEQUENTIAL), (1, 2, ExecutionKind.SEQUENTIAL),
		(2, 5, ExecutionKind.CUDA_PROJECTION),
	]),
	# Without a following CUDA kernel the CUDA normalizer downloads by itself.
	("cuda", "cpu", [
		(0, 1, ExecutionKind.SEQUENTIAL), (1, 2, ExecutionKind.SEQUENTIAL),
		(2, 3, ExecutionKind.SEQUENTIAL), (3, 5, ExecutionKind.CUDA_PROJECTION),
	]),
])
def test_cuda_weighted_normalization_starts_the_projection_span(normalize, zinger, expected):
	flats, _raw = _detector_counts(np.random.default_rng(588), ProjOrder(Theta=4, Y=6, X=8))
	scan = _scan(flats, rows=6, columns=8, projections=4)
	dataset = resolve_streaming_plan([], scan)
	plan = validate_pipeline([
		TIFFStackReadStage(order="projection"), WeightedNormalizeStage(device=normalize),
		ZingerFilterStage(device=zinger), PaganinFilterStage(alpha=0.5, device="cuda"), NegativeLogStage(),
	], scan, Backend(name="numpy", supports_gpu=True), mode="complete",
		dataset=dataset, source_window=dataset.full_window())

	assert [(segment.start, segment.stop, segment.kind) for segment in plan.segments] == expected


@pytest.mark.integration
@pytest.mark.parametrize("layout", [ProjOrder, SinoOrder])
@pytest.mark.parametrize("params", [
	{}, {"pre_sub": True},
	{"pre_subtracted": True, "timing_source": "/measurement/instrument/time_stamp"},
])
@pytest.mark.parametrize("future", [(Y(1), Y(2)), (Y(0), Y(1))])
@pytest.mark.parametrize("batch", [None, 2])
def test_cuda_weighted_normalization_matches_cpu(layout, params, future, batch, monkeypatch):
	pytest.importorskip("cupy")
	if batch is not None:
		_limit_batches(monkeypatch, batch)
	physical = ProjOrder(Theta=8, Y=8, X=6)
	flats, counts = _detector_counts(np.random.default_rng(588), physical)
	# The held window keeps rows 2:7 of projections 1, 4 and 7; the second
	# downstream context leaves held rows outside the normalizer's writes.
	raw = counts[1::3, 2:7] if layout is ProjOrder else counts[1::3, 2:7].transpose(1, 0, 2).copy()
	dataset = TomoDataSet.from_range(
		CTFov(8, 180, 1), physical, Y.drange(1, 7, 2), dtype=np.uint16,
		angles=np.linspace(0, np.pi, 8, endpoint=False),
	)
	window = TomoWindow.from_bounds(
		physical, y=(3, 5), theta=(1, 8, 3), halo=(Y(1), Y(2)), dtype=np.uint16,
	)

	def run(device, working, **state):
		stage = WeightedNormalizeStage(device=device, **params)
		stage.contract = replace(stage.contract, required_pad=replace(stage.contract.required_pad, future_pad=future))
		return stage.run(PipelineState(
			working, _scan(flats, rows=8, columns=6, projections=8),
			Recon(pipeline=[StageConfig(kind="normalize")]),
			dataset=dataset, source_window=window, domain=DataDomain.RAW, **state,
		))

	expected = np.asarray(run("cpu", LocalArray(raw.copy(), layout(*raw.shape))).working_array)
	with PipelineRunContext() as context:
		buffer = context.storage.allocate(layout(*raw.shape), raw.dtype)
		buffer.array()[...] = raw
		result = run(
			"cuda", buffer, storage=context.storage,
			backend=Backend(name="numpy", supports_gpu=True),
		)
		actual = np.asarray(result.working_array).copy()

	assert actual.dtype == expected.dtype == np.float32
	np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=0)


def _limit_batches(monkeypatch, projections):
	"""Make CUDA projection spans upload at most ``projections`` planes per batch."""
	from lftomo.pipeline import execution

	stream = execution._stream_cuda_projections

	def limited(state, source, target, reads, returns, **options):
		plane = reads.internal.shape.Y * reads.internal.shape.X
		monkeypatch.setattr(execution, "_CUDA_BATCH_BYTES", projections * plane * execution._CUDA_SAMPLE_BYTES)
		return stream(state, source, target, reads, returns, **options)

	monkeypatch.setattr(execution, "_stream_cuda_projections", limited)


@pytest.mark.integration
@pytest.mark.parametrize("registration", [True, False])
def test_cuda_raw_upload_reuses_registered_pages_or_stages_when_unavailable(monkeypatch, registration):
	runtime = pytest.importorskip("cupy").cuda.runtime
	if not runtime.deviceGetAttribute(runtime.cudaDevAttrHostRegisterSupported, runtime.getDevice()):
		pytest.skip("CUDA host registration unavailable")
	from lftomo.storage import StorageBackend

	shape = ProjOrder(5, 8, 6)
	flats, counts = _detector_counts(np.random.default_rng(588), shape)
	scan = _scan(flats, rows=shape.Y, columns=shape.X, projections=shape.Theta)
	recon = Recon(pipeline=[StageConfig(kind="normalize")])
	_limit_batches(monkeypatch, 2)
	register, unregister = runtime.hostRegister, runtime.hostUnregister
	workspace = StorageBackend.cuda_host_workspace
	registered, released, slots = [], [], []

	def capture(ptr, size, flags):
		if not registration:
			raise runtime.CUDARuntimeError(2)  # cudaErrorMemoryAllocation
		register(ptr, size, flags)
		registered.append((ptr, size))

	def release(ptr):
		unregister(ptr)
		released.append(ptr)

	def lease(planes, dtype):
		if dtype == counts.dtype:
			slots.append(planes)
		return workspace(planes, dtype)

	monkeypatch.setattr(runtime, "hostRegister", capture)
	monkeypatch.setattr(runtime, "hostUnregister", release)
	monkeypatch.setattr(StorageBackend, "cuda_host_workspace", staticmethod(lease))
	with PipelineRunContext() as context:
		for values in (counts, counts[::-1]):
			raw = context.storage.allocate(shape, counts.dtype, role="raw_staging", reuse_from=("raw_staging",))
			raw.array()[...] = values
			cpu = attach_source_geometry(LocalArray(values.copy(), shape), scan, recon, domain=DataDomain.RAW)
			gpu = attach_source_geometry(raw, scan, recon, domain=DataDomain.RAW,
				storage=context.storage, backend=Backend(name="numpy", supports_gpu=True))
			expected = WeightedNormalizeStage().run(cpu)
			result = WeightedNormalizeStage(device="cuda").run(gpu)
			np.testing.assert_allclose(result.working_array, expected.working_array, rtol=1e-6, atol=0)
			assert not released
	if registration:
		(ptr, size), = registered
		assert size == counts.nbytes and released == [ptr] and not slots
	else:
		assert not registered and not released and len(slots) == 4


@pytest.mark.integration
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_weighted_normalization_rejects_an_all_zero_gain_map(device):
	if device == "cuda":
		pytest.importorskip("cupy")
	physical = ProjOrder(Theta=3, Y=4, X=5)
	flats, raw = _detector_counts(np.random.default_rng(588), physical)
	# Without pre-subtraction every blended gain minus dark is zero.
	flats[0:2] = flats[2:4]
	state = attach_source_geometry(
		LocalArray(raw.copy(), ProjOrder(*raw.shape)), _scan(flats, rows=4, columns=5),
		Recon(pipeline=[StageConfig(kind="normalize")]), domain=DataDomain.RAW,
		backend=Backend(name="numpy", supports_gpu=device == "cuda"),
	)
	with pytest.raises(ValueError, match="gain map contains only zeros"):
		WeightedNormalizeStage(device=device).run(state)


@pytest.mark.integration
@pytest.mark.parametrize("dtype", [np.dtype(">u2"), np.dtype(np.float32)])
def test_cuda_weighted_normalization_without_managed_storage_matches_cpu(dtype):
	"""Big-endian counts upload in native order; float32 counts normalize in place."""

	pytest.importorskip("cupy")
	physical = ProjOrder(Theta=8, Y=8, X=6)
	flats, counts = _detector_counts(np.random.default_rng(588), physical)
	raw = counts[1::3, 2:7].astype(dtype)
	dataset = TomoDataSet.from_range(
		CTFov(8, 180, 1), physical, Y.drange(1, 7, 2), dtype=dtype,
		angles=np.linspace(0, np.pi, 8, endpoint=False),
	)
	window = TomoWindow.from_bounds(physical, y=(3, 5), theta=(1, 8, 3), halo=(Y(1), Y(2)), dtype=dtype)

	def run(device, backend):
		return np.asarray(WeightedNormalizeStage(device=device).run(PipelineState(
			LocalArray(raw.copy(), ProjOrder(*raw.shape)), _scan(flats, rows=8, columns=6, projections=8),
			Recon(pipeline=[StageConfig(kind="normalize")]),
			dataset=dataset, source_window=window, domain=DataDomain.RAW, backend=backend,
		)).working_array)

	expected = run("cpu", Backend(name="numpy"))
	actual = run("cuda", Backend(name="numpy", supports_gpu=True))

	assert actual.dtype == expected.dtype == np.float32
	np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=0)


@pytest.mark.integration
@pytest.mark.parametrize("layout", [ProjOrder, SinoOrder])
@pytest.mark.parametrize("tail", ["cuda", "cpu"])
def test_cuda_weighted_zinger_phase_log_chain_matches_cpu(layout, tail):
	pytest.importorskip("cupy")
	physical = ProjOrder(Theta=5, Y=36, X=30)
	flats, raw = _detector_counts(np.random.default_rng(805), physical)
	scan = _scan(flats, rows=physical.Y, columns=physical.X, projections=physical.Theta)

	def stages(head, tail):
		return [
			WeightedNormalizeStage(device=head), ZingerFilterStage(device=tail),
			PaganinFilterStage(alpha=0.5, device=tail), NegativeLogStage(),
		]

	cpu, cuda = stages("cpu", "cpu"), stages("cuda", tail)
	dataset = resolve_streaming_plan(cpu, scan, WindowConfig(rows=12))
	resolve_streaming_plan(cuda, scan, WindowConfig(rows=12))
	outputs = {}
	for members, backend in (
		(cpu, Backend(name="numpy")), (cuda, Backend(name="numpy", supports_gpu=True)),
	):
		with PipelineRunContext(max_workers=2) as context:
			# Top-edge, interior and bottom-edge windows with phase context.
			for window in dataset:
				# Rows and columns outside the detector repeat its nearest edge.
				held = [
					np.clip(np.fromiter(window.with_pad().int_iter(axis), dtype=np.intp), 0, getattr(physical, axis) - 1)
					for axis in ("Y", "X")
				]
				values = raw[:, held[0][:, None], held[1]]
				values = values if layout is ProjOrder else values.transpose(1, 0, 2)
				buffer = context.storage.allocate(layout(*values.shape), values.dtype, role="raw_staging")
				buffer.array()[...] = values
				events = []
				result = Pipeline(
					members, backend=backend, initial_layout=layout, initial_domain=DataDomain.RAW,
					execution_observer=events.append,
				).run(PipelineState(
					buffer, scan, Recon(pipeline=[StageConfig(kind="normalize")]),
					dataset=dataset, source_window=window, domain=DataDomain.RAW,
					storage=context.storage, executor=context.executor,
				))
				assert result.domain is DataDomain.ATTENUATION
				# The chain's output: the window's rows and columns, which a following Stage would read.
				written = layout.point_index(Y=window.internal.axis_slice("Y"), X=window.internal.axis_slice("X"))
				outputs.setdefault(members is cuda, []).append(np.asarray(result.working_array)[written].copy())
				if members is cuda:
					spans = [event for event in events if event.phase.name == "COMPLETED"]
					kinds = [(span.span.kind, [member.stage_name for member in span.span.members]) for span in spans]
					if tail == "cpu":
						# The normalizer downloads its own output for the CPU process tail.
						assert kinds == [(ExecutionKind.SEQUENTIAL, [stage.name]) for stage in cuda]
						continue
					assert kinds == [(ExecutionKind.CUDA_PROJECTION, [stage.name for stage in cuda])]
					# Raw counts go up once; only the work-dtype output rows come down, once.
					assert {r.metric: r.value for r in spans[0].resource_observations} == {
						"host_to_device": values.nbytes, "device_to_host": window.internal.shape.nbytes(np.float32),
					}

	assert len(outputs[True]) == len(outputs[False]) == 3
	for actual, expected in zip(outputs[True], outputs[False]):
		np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=2e-7)


@pytest.mark.integration
@pytest.mark.parametrize("layout", [ProjOrder, SinoOrder])
@pytest.mark.parametrize("geometry", ["distortion", "skew"])
@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_cuda_projection_batches_give_each_plane_its_own_result(layout, geometry, precision, monkeypatch):
	"""Batching changes nothing: every member treats each plane of a block as alone.

	Top, interior and bottom windows generate edge rows and columns per plane.
	CPU and CUDA agree within float32 rounding when set to the same precision.
	float64 Paganin transforms each plane alone, so its batches agree bit for
	bit. cuFFT promises no bitwise result across float32 batch sizes: the
	attenuation is of order one, and a few float32 roundings (eps 1.2e-7) bound
	the difference.
	"""
	pytest.importorskip("cupy")
	physical = ProjOrder(Theta=5, Y=36, X=30)
	flats, raw = _detector_counts(np.random.default_rng(805), physical)
	scan = _scan(flats, rows=physical.Y, columns=physical.X, projections=physical.Theta)

	def stages(device):
		shift = (
			DetectorDistortionStage(center_px=14.6, coefficients=(0.4, 0.02, 0.003), device=device)
			if geometry == "distortion" else
			SkewCorrectStage(degrees=0.5, detector_context=True, **({"device": "cuda"} if device == "cuda" else {}))
		)
		return [
			WeightedNormalizeStage(device=device), ZingerFilterStage(device=device), shift,
			PaganinFilterStage(alpha=0.5, device=device, precision=precision), NegativeLogStage(),
		]

	# Planning gives each Stage object its downstream context.
	planned = {device: stages(device) for device in ("cpu", "cuda")}
	dataset = resolve_streaming_plan(planned["cpu"], scan, WindowConfig(rows=12))
	resolve_streaming_plan(planned["cuda"], scan, WindowConfig(rows=12))

	def run(device, batch=None):
		monkeypatch.undo()
		if batch is not None:
			_limit_batches(monkeypatch, batch)
		members = planned[device]
		backend = Backend(name="numpy", supports_gpu=device == "cuda")
		outputs = []
		with PipelineRunContext(max_workers=2) as context:
			for window in dataset:
				held = [
					np.clip(np.fromiter(window.with_pad().int_iter(axis), dtype=np.intp), 0, getattr(physical, axis) - 1)
					for axis in ("Y", "X")
				]
				values = raw[:, held[0][:, None], held[1]]
				values = values if layout is ProjOrder else values.transpose(1, 0, 2)
				buffer = context.storage.allocate(layout(*values.shape), values.dtype, role="raw_staging")
				buffer.array()[...] = values
				events = []
				result = Pipeline(
					members, backend=backend, initial_layout=layout, initial_domain=DataDomain.RAW,
					execution_observer=events.append,
				).run(PipelineState(
					buffer, scan, Recon(pipeline=[StageConfig(kind="normalize")]),
					dataset=dataset, source_window=window, domain=DataDomain.RAW,
					storage=context.storage, executor=context.executor,
				))
				if device == "cuda":
					spans = [event.span.kind for event in events if event.phase.name == "COMPLETED"]
					assert spans == [ExecutionKind.CUDA_PROJECTION]
				# The window's rows and columns: those a following Stage would read.
				written = layout.point_index(Y=window.internal.axis_slice("Y"), X=window.internal.axis_slice("X"))
				outputs.append(np.asarray(result.working_array)[written].copy())
		return outputs

	whole = run("cuda")
	for batch in (1, 2):
		for actual, expected in zip(run("cuda", batch), whole, strict=True):
			if precision == "float64":
				np.testing.assert_array_equal(actual, expected)
			else:
				np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-6)
	for actual, expected in zip(whole, run("cpu"), strict=True):
		np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=2e-7)


# Stages that change nothing; the zinger and Paganin CUDA kernels would change the data if they ran.
_CHANGES_NOTHING = {
	"disabled-zinger": lambda: ZingerFilterStage(enabled=False, device="cuda"),
	"zero-distortion": lambda: create_stage(StageConfig(kind="geometry", algorithm="detector_distortion", params={
		"center_px": 14.5, "coefficients": [0, 0, 0], "device": "cuda",
	})),
	"disabled-paganin": lambda: PaganinFilterStage(alpha=0.5, enabled=False, device="cuda"),
}


@pytest.mark.integration
@pytest.mark.parametrize("layout", [ProjOrder, SinoOrder])
@pytest.mark.parametrize("changes_nothing", _CHANGES_NOTHING.values(), ids=_CHANGES_NOTHING.keys())
def test_a_stage_that_changes_nothing_after_a_cuda_normalizer_stays_in_its_span(layout, changes_nothing):
	pytest.importorskip("cupy")
	physical = ProjOrder(Theta=5, Y=36, X=30)
	flats, raw = _detector_counts(np.random.default_rng(805), physical)
	scan = _scan(flats, rows=physical.Y, columns=physical.X, projections=physical.Theta)

	def stages(*middle):
		return [
			WeightedNormalizeStage(device="cuda"), *middle, ZingerFilterStage(device="cuda"),
			PaganinFilterStage(alpha=0.5, device="cuda"), NegativeLogStage(),
		]

	without, actual = stages(), stages(changes_nothing())
	dataset = resolve_streaming_plan(without, scan, WindowConfig(rows=12))
	resolve_streaming_plan(actual, scan, WindowConfig(rows=12))
	outputs = {}
	with PipelineRunContext(max_workers=2) as context:
		# Top-edge, interior and bottom-edge windows with phase context.
		for window in dataset:
			held = [
				np.clip(np.fromiter(window.with_pad().int_iter(axis), dtype=np.intp), 0, getattr(physical, axis) - 1)
				for axis in ("Y", "X")
			]
			values = raw[:, held[0][:, None], held[1]]
			values = values if layout is ProjOrder else values.transpose(1, 0, 2)
			for members in (without, actual):
				buffer = context.storage.allocate(layout(*values.shape), values.dtype, role="raw_staging")
				buffer.array()[...] = values
				events = []
				result = Pipeline(
					members, backend=Backend(name="numpy", supports_gpu=True), initial_layout=layout,
					initial_domain=DataDomain.RAW, execution_observer=events.append,
				).run(PipelineState(
					buffer, scan, Recon(pipeline=[StageConfig(kind="normalize")]),
					dataset=dataset, source_window=window, domain=DataDomain.RAW,
					storage=context.storage, executor=context.executor,
				))
				written = layout.point_index(Y=window.internal.axis_slice("Y"), X=window.internal.axis_slice("X"))
				outputs.setdefault(members is actual, []).append(np.asarray(result.working_array)[written].copy())
				spans = [event for event in events if event.phase.name == "COMPLETED"]
				assert [(span.span.kind, tuple(member.index for member in span.span.members)) for span in spans] == [
					(ExecutionKind.CUDA_PROJECTION, (0, 1, 2, 3) if members is without else (0, 2, 3, 4)),
				]
				# Raw counts go up once; only the work-dtype output rows come down, once.
				assert {r.metric: r.value for r in spans[0].resource_observations} == {
					"host_to_device": values.nbytes, "device_to_host": window.internal.shape.nbytes(np.float32),
				}

	assert len(outputs[True]) == len(outputs[False]) == 3
	for actual_output, expected in zip(outputs[True], outputs[False]):
		np.testing.assert_array_equal(actual_output, expected)
