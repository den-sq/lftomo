import numpy as np
import pytest

from lftomo.config import Acquisition, Detector, Recon, Scan, StageConfig, TIFFStackProjections
from lftomo.pipeline import Backend, LocalArray, DataDomain, Pipeline, PipelineRunContext
from lftomo.pipeline.stages import (
	AffineSkewMovementStage,
	DetectorDistortionStage,
	MovementCorrectStage,
	STAGE_REGISTRY,
	SkewCorrectStage,
	create_stage,
)
from lftomo.util.shapes import ProjOrder, SinoOrder, X
from lftomo.util.window import TomoWindow
from tests.sample_data import attach_source_geometry


def _state(array, config, layout=SinoOrder):
	shape = layout(*array.shape)
	return attach_source_geometry(
		working_array=LocalArray(array, shape),
		scan=Scan(
			energy_keV=20,
			pixel_size_um=1,
			n_projections=shape.Theta,
			degrees_per_fov=180,
			detector=Detector(pixel_size_um=1),
			acquisition=Acquisition(n_projections=shape.Theta, rotation_end_deg=180),
			projections=TIFFStackProjections(format="tiff_stack", path="projections"),
		),
		recon=Recon(pipeline=[config]),
	)


def test_skew_stage_rotates_each_projection(monkeypatch):
	config = StageConfig(
		kind="geometry",
		algorithm="affine_skew",
		params={"degrees": 0.25, "center_px": 3, "interpolation": "linear"},
	)
	working = np.ones((4, 3, 6), dtype=np.float32)
	calls = []
	monkeypatch.setattr("cv2.getRotationMatrix2D", lambda center, degrees, scale: (center, degrees, scale))

	def warp(image, matrix, size, flags, **_kwargs):
		calls.append((matrix, size, flags))
		return image + 1

	monkeypatch.setattr("cv2.warpAffine", warp)
	result = Pipeline([create_stage(config)]).run(_state(working, config))

	assert STAGE_REGISTRY["geometry.affine_skew"] is SkewCorrectStage
	assert len(calls) == 3
	assert calls[0][0] == ((3, 0), 0.25, 1.0)
	assert calls[0][1] == (6, 4)
	np.testing.assert_array_equal(result.working_array, 2)


@pytest.mark.integration
def test_cuda_detector_cubic_matches_installed_opencv_on_strided_input():
	cv2 = pytest.importorskip("cv2")
	cupy = pytest.importorskip("cupy")
	from lftomo.prep.affine_cuda import bind_cubic_warp
	from lftomo.util.shapes import Proj

	# Fractional coordinates, physical edges and a noncontiguous device view
	# exercise both interpolation-table and pointer-stride mistakes.
	plane = np.random.default_rng(805).uniform(.2, 1.2, (35, 137)).astype(np.float32)[:, 1:-1]
	matrix = cv2.getRotationMatrix2D((80.5, -18), 1.25, 1.)
	expected = cv2.warpAffine(plane, matrix, plane.shape[::-1],
		flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
	device = cupy.asarray(np.pad(plane, ((0, 0), (1, 1))))[:, 1:-1]
	actual = bind_cubic_warp(matrix, Proj(*plane.shape))(device)
	np.testing.assert_allclose(cupy.asnumpy(actual), expected, atol=1e-6, rtol=1e-6)


def test_movement_stage_interpolates_shift_across_projections(monkeypatch):
	config = StageConfig(
		kind="geometry",
		algorithm="movement",
		params={"enabled": True, "y": 4, "x": -2, "order": 1},
	)
	working = np.ones((4, 4, 6), dtype=np.float32)
	calls = []

	def fake_shift(image, offsets, **kwargs):
		calls.append((offsets, kwargs))
		return image

	monkeypatch.setattr("lftomo.pipeline.stages.geometry.shift", fake_shift)
	Pipeline([create_stage(config)]).run(_state(working, config))

	assert STAGE_REGISTRY["geometry.movement"] is MovementCorrectStage
	assert [call[0] for call in calls] == [(0, 0), (1, -0.5), (2, -1), (3, -1.5)]
	assert all(call[1]["order"] == 1 for call in calls)


def test_combined_r254_alias_runs_movement_then_skew(monkeypatch):
	config = StageConfig(
		kind="geometry",
		algorithm="affine_skew_movement",
		params={"skew_degrees": 0.2, "movement_enabled": True, "movement_y": 1},
	)
	working = np.ones((4, 2, 6), dtype=np.float32)
	order = []
	monkeypatch.setattr(
		"lftomo.pipeline.stages.geometry.shift",
		lambda image, *_args, **_kwargs: order.append("movement") or image,
	)
	monkeypatch.setattr("cv2.getRotationMatrix2D", lambda *_args: np.eye(2, 3))
	monkeypatch.setattr(
		"cv2.warpAffine",
		lambda image, *_args, **_kwargs: order.append("skew") or image,
	)
	stage = create_stage(config)
	Pipeline([stage]).run(_state(working, config))

	assert isinstance(stage, AffineSkewMovementStage)
	assert order == ["movement", "movement", "skew", "skew"]


def test_zero_skew_fused_transition_transposes_and_pads_without_interpolation(monkeypatch):
	config = StageConfig(
		kind="geometry", algorithm="affine_skew_movement",
		params={"transition_to": "projection", "pad_x": 1, "skew_degrees": 0},
	)
	working = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
	state = _state(working, config)
	state.domain = DataDomain.ATTENUATION
	state.source_window = TomoWindow(
		ProjOrder(Theta=3, Y=2, X=4), ProjOrder(0, 0, 0),
		ProjOrder(0, 0, 0), ProjOrder(1, 1, 1), np.float32, np.float32,
	)
	monkeypatch.setattr("cv2.warpAffine", lambda *_args, **_kwargs:
		(_ for _ in ()).throw(AssertionError("zero skew must not interpolate")))

	stage = create_stage(config)
	result = stage.run(state)

	assert stage.contract.fused_transition is True
	assert result.layout is ProjOrder
	assert np.asarray(result.working_array).flags.c_contiguous
	expected = np.pad(working.transpose(1, 0, 2), ((0, 0), (0, 0), (1, 1)), mode="edge")
	np.testing.assert_array_equal(result.working_array, expected)
	assert result.source_window.pos == ProjOrder(Theta=0, Y=0, X=-1)
	assert result.source_window.shape == ProjOrder(Theta=3, Y=2, X=6)
	assert result.working_array.shape == result.source_window.shape
	assert result.layout is ProjOrder


def test_fused_transition_is_direction_parametric():
	config = StageConfig(
		kind="geometry", algorithm="affine_skew_movement",
		params={"transition_to": "sinogram", "pad_x": 0},
	)
	working = np.arange(24, dtype=np.float32).reshape(3, 2, 4)
	state = _state(working, config, ProjOrder)
	state.domain = DataDomain.ATTENUATION

	result = create_stage(config).run(state)

	assert result.layout is SinoOrder
	np.testing.assert_array_equal(result.working_array, working.transpose(1, 0, 2))


def test_nonzero_fused_transition_resamples_once_per_projection(monkeypatch):
	config = StageConfig(
		kind="geometry", algorithm="affine_skew_movement",
		params={"transition_to": "projection", "skew_degrees": 0.2, "pad_x": 1},
	)
	working = np.ones((2, 3, 4), dtype=np.float32)
	state = _state(working, config)
	calls = []
	monkeypatch.setattr("cv2.getRotationMatrix2D", lambda center, degrees, scale:
		(center, degrees, scale))
	def warp(image, matrix, size, flags, **_kwargs):
		calls.append((image.shape, matrix, size, flags))
		return image
	monkeypatch.setattr("cv2.warpAffine", warp)

	stage = create_stage(config)
	result = stage.run(state)

	assert stage.contract.resamples_detector is True
	assert len(calls) == 3
	assert calls[0][0] == (2, 6)
	assert calls[0][2] == (6, 2)
	assert result.layout is ProjOrder


def test_recon_minimal_tilt_radians_is_converted_to_corrective_degrees():
	stage = AffineSkewMovementStage(
		transition_to="projection", tilt_radians=-0.003134796238244514,
	)
	assert stage.params.skew_degrees == pytest.approx(0.17961059408489755)


def test_nontransition_affine_preserves_aaa523_style_projection_layout():
	config = StageConfig(
		kind="geometry", algorithm="affine_skew_movement",
		params={"skew_degrees": 0, "movement_enabled": False},
	)
	working = np.ones((3, 2, 4), dtype=np.float32)
	state = _state(working, config, ProjOrder)

	stage = create_stage(config)
	result = stage.run(state)

	assert stage.contract.fused_transition is False
	assert result.layout is ProjOrder
	assert np.asarray(result.working_array) is working


@pytest.mark.parametrize("pad_x", [0, 1, 2])
@pytest.mark.parametrize("transition_to", ["projection", "sinogram"])
def test_affine_output_shape_matches_output_window(pad_x, transition_to):
	stage = create_stage(StageConfig(kind="geometry", algorithm="affine_skew_movement", params={
		"transition_to": transition_to, "pad_x": pad_x,
	}))
	window = TomoWindow.from_bounds(ProjOrder(3, 6, 4), y=(2, 4), halo=1, dtype=np.float32)
	assert stage.output_window(window).with_pad().shape.to(stage.target_layout) == stage.output_shape(window.with_pad().shape)


_DISTORTION = {"center_px": 30.3, "coefficients": [-0.5, 0.06, 1e-3, -4e-5]}


def _distortion_config(**params):
	return StageConfig(kind="geometry", algorithm="detector_distortion", params={**_DISTORTION, **params})


@pytest.mark.parametrize("config", [
	_distortion_config(coefficients=[0, 0, 0]),
	_distortion_config(enabled=False),
	# Asking for CUDA work that changes nothing needs no GPU.
	_distortion_config(coefficients=[0, 0, 0, 0], device="cuda"),
	_distortion_config(enabled=False, device="cuda"),
	StageConfig(kind="geometry", algorithm="affine_skew", params={"detector_context": True, "device": "cuda"}),
], ids=["zero", "disabled", "zero-cuda", "disabled-cuda", "zero-skew-cuda"])
@pytest.mark.parametrize("run_context", [False, True], ids=["direct", "executor"])
def test_zero_or_disabled_detector_geometry_is_identity_on_a_cpu_backend(config, run_context):
	from lftomo.pipeline import validate_pipeline

	working = np.random.default_rng(588).uniform(.2, 1.2, (2, 3, 64)).astype(np.float32)
	expected = working.copy()
	stage = create_stage(config)
	state = _state(working, config, ProjOrder)
	plan = validate_pipeline([stage], state.scan, Backend(name="numpy"), initial_layout=ProjOrder)
	observed = []

	def run():
		return Pipeline([stage], initial_layout=ProjOrder, observer=lambda *event: observed.append(event)).run(state)

	assert STAGE_REGISTRY["geometry.detector_distortion"] is DetectorDistortionStage
	assert stage.contract.mutates_input is False
	# The Stage is validated and planned, and the plan says it will not run.
	assert plan.segments == ()
	assert [step.stage_name for step in plan.steps] == [stage.name]
	assert plan.steps[0].warnings == plan.warnings == (
		f"0:{stage.name} changes nothing as configured; it is planned but not executed",
	)
	if not run_context:
		buffer = state.working_array
		result = run()
		assert result.working_array is buffer
		np.testing.assert_array_equal(result.working_array, expected)
		assert observed == []
		return
	with PipelineRunContext(max_workers=2) as context:
		buffer = context.storage.allocate(ProjOrder(*working.shape), working.dtype)
		buffer.array()[...] = working
		state.working_array, state.storage, state.executor = buffer, context.storage, context.executor
		result = run()

		assert result.working_array is buffer
		np.testing.assert_array_equal(buffer.array(), expected)
		assert observed == []


def _keys_cubic(values, coordinates, a=-0.75):
	"""Interpolate the last axis of ``values`` at ``coordinates`` with Keys' cubic, repeating edge samples."""

	start = np.floor(coordinates)
	result = 0
	for tap in range(-1, 3):
		distance = np.abs(coordinates - start - tap)
		weight = np.where(
			distance <= 1, ((a + 2) * distance - (a + 3)) * distance ** 2 + 1,
			((a * distance - 5 * a) * distance + 8 * a) * distance - 4 * a,
		)
		result = result + values[..., np.clip(start.astype(int) + tap, 0, values.shape[-1] - 1)] * weight
	return result


@pytest.mark.parametrize("layout", [ProjOrder, SinoOrder])
def test_detector_distortion_matches_analytic_remap_of_smooth_signal(layout):
	cv2 = pytest.importorskip("cv2")
	params = {"center_px": 70.4, "coefficients": [0.75, 0.02, 4e-4, -3e-6]}
	config = StageConfig(kind="geometry", algorithm="detector_distortion", params=params)
	columns = np.arange(160, dtype=np.float64)
	rows = np.array([1.0, 0.5, 0.25])[:, None]

	def signal(u):
		return rows * np.exp(-((u - 82) / 25) ** 2)

	projections = np.stack([signal(columns), 0.8 * signal(columns)]).astype(np.float32)
	projections[1, 1, 40] = np.inf
	working = (projections if layout is ProjOrder else projections.transpose(1, 0, 2)).copy()

	result = Pipeline([create_stage(config)]).run(_state(working, config, layout))

	values = np.asarray(result.working_array)
	values = values if layout is ProjOrder else values.transpose(1, 0, 2)
	source = columns + np.polynomial.polynomial.polyval(columns - 70.4, params["coefficients"])
	interior = (source >= 2) & (source <= columns[-1] - 2)
	# The signal fixes the sign and centre of the displacement; the cubic kernel's own error is about 1.4e-3.
	np.testing.assert_allclose(values[0][:, interior], signal(source)[:, interior], atol=2e-3)
	# OpenCV 4 rounds remap coordinates to 1/32 px; OpenCV 5 interpolates at the float32 map coordinate.
	coordinates = source.astype(np.float32).astype(np.float64)
	if int(cv2.__version__.split(".")[0]) < 5:
		coordinates = np.round(coordinates * 32) / 32
	# Rows are remapped alone, so the non-finite sample stays in its own row.
	others = np.ones(values.shape[:2], bool)
	others[1, 1] = False
	np.testing.assert_allclose(
		values[others], _keys_cubic(projections.astype(np.float64), coordinates)[others], rtol=0, atol=1e-5,
	)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.integration)])
def test_windowed_detector_distortion_matches_whole_detector_and_copies_its_edges(device):
	pytest.importorskip("cv2")
	if device == "cuda":
		pytest.importorskip("cupy")
	import lftomo.pipeline as pipeline
	from lftomo.pipeline.stages import PaganinFilterStage
	from tests.pipeline.test_streaming import _scan

	scan = _scan(rows=40, columns=64, theta=2)
	source = np.random.default_rng(592).uniform(.2, 1.2, (2, 40, 64)).astype(np.float32)
	reference = source.copy()
	stage = create_stage(_distortion_config())
	stage.run(attach_source_geometry(LocalArray(reference, ProjOrder(*reference.shape)), scan, Recon(pipeline=[])))

	# Downstream Paganin context makes the distortion write generated rows and columns.
	stage = create_stage(_distortion_config(device=device))
	dataset = pipeline.resolve_streaming_plan([stage, PaganinFilterStage(alpha=2)], scan, pipeline.WindowConfig(rows=8))
	window = next(window for window in dataset if window.pos.Y == 0)
	held = window.with_pad()
	rows = np.clip(np.arange(held.pos.Y, held.pos.Y + held.shape.Y), 0, 39)
	columns = np.clip(np.arange(held.pos.X, held.pos.X + held.shape.X), 0, 63)
	values = source[:, rows][:, :, columns].copy()
	before = values.copy()
	state = attach_source_geometry(LocalArray(values, ProjOrder(*values.shape)), scan, Recon(pipeline=[]),
		backend=Backend(name="numpy", supports_gpu=True))
	state.dataset, state.source_window = dataset, window

	stage.run(state)

	writes = stage._window(state)
	assert writes.pos.Y < 0 and writes.pos.X < 0 and writes.pos.X + writes.shape.X > 64
	rows = np.clip(np.arange(writes.pos.Y, writes.pos.Y + writes.shape.Y), 0, 39)
	columns = np.clip(np.arange(writes.pos.X, writes.pos.X + writes.shape.X), 0, 63)
	inside = writes.internal
	np.testing.assert_allclose(
		values[:, inside.axis_slice("Y"), inside.axis_slice("X")], reference[:, rows][:, :, columns],
		rtol=0 if device == "cpu" else 1e-6, atol=0 if device == "cpu" else 1e-6,
	)
	outside = np.ones(values.shape, bool)
	outside[:, inside.axis_slice("Y"), inside.axis_slice("X")] = False
	np.testing.assert_array_equal(values[outside], before[outside])


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.integration)])
@pytest.mark.parametrize("columns", [(16, 40), (0, 24), (40, 64)])
def test_detector_distortion_of_a_column_selection_matches_the_whole_detector(device, columns):
	pytest.importorskip("cv2")
	if device == "cuda":
		pytest.importorskip("cupy")
	import lftomo.pipeline as pipeline
	from tests.pipeline.test_streaming import _scan

	scan = _scan(rows=8, columns=64, theta=2)
	source = np.random.default_rng(593).uniform(.2, 1.2, (2, 8, 64)).astype(np.float32)
	reference = source.copy()
	create_stage(_distortion_config()).run(
		attach_source_geometry(LocalArray(reference, ProjOrder(*reference.shape)), scan, Recon(pipeline=[])),
	)

	# The selected columns are corrected from planned neighbors beyond the selection.
	stage = create_stage(_distortion_config(device=device))
	whole = TomoWindow.from_bounds(scan.projection_shape(), dtype=np.float32)
	selection = whole.with_crop(X(columns[0]), X(64 - columns[1]))
	dataset = pipeline.resolve_streaming_plan([stage], scan, pipeline.WindowConfig(), source_window=selection)
	(window,) = dataset
	held = window.with_pad()
	values = source[:, :, np.clip(np.arange(held.pos.X, held.pos.X + held.shape.X), 0, 63)].copy()
	state = attach_source_geometry(LocalArray(values, ProjOrder(*values.shape)), scan, Recon(pipeline=[]),
		backend=Backend(name="numpy", supports_gpu=True))
	state.dataset, state.source_window = dataset, window

	stage.run(state)

	# The float32 map depends slightly on where the held columns start.
	np.testing.assert_allclose(
		values[:, :, window.internal.axis_slice("X")], reference[:, :, slice(*columns)], rtol=0, atol=1e-5,
	)


@pytest.mark.integration
@pytest.mark.parametrize("layout", [ProjOrder, SinoOrder])
def test_cuda_detector_distortion_matches_cpu(layout):
	pytest.importorskip("cupy")
	pytest.importorskip("cv2")
	projections = np.random.default_rng(588).uniform(.2, 1.2, (3, 6, 64)).astype(np.float32)
	working = projections if layout is ProjOrder else projections.transpose(1, 0, 2).copy()
	expected = working.copy()
	Pipeline([create_stage(_distortion_config())]).run(_state(expected, _distortion_config(), layout))
	config = _distortion_config(device="cuda")
	with PipelineRunContext(max_workers=2) as context:
		buffer = context.storage.allocate(layout(*working.shape), working.dtype)
		buffer.array()[...] = working
		state = _state(working, config, layout)
		state.working_array, state.storage, state.executor = buffer, context.storage, context.executor
		result = Pipeline(
			[create_stage(config)], backend=Backend(name="numpy", supports_gpu=True), initial_layout=layout,
		).run(state)

		assert result.working_array is buffer
		assert not np.array_equal(buffer.array(), working)
		np.testing.assert_allclose(buffer.array(), expected, rtol=1e-6, atol=1e-6)


def _detector_chain(device, **params):
	return _cuda_chain(create_stage(_distortion_config(device=device, **params)))


def _cuda_chain(middle):
	from lftomo.pipeline.stages import NegativeLogStage, PaganinFilterStage, ZingerFilterStage

	return [ZingerFilterStage(device="cuda"), middle, PaganinFilterStage(alpha=2, device="cuda"), NegativeLogStage()]


def _cuda_plan(stages):
	from lftomo.pipeline import validate_pipeline
	from tests.pipeline.test_phase_chains import _scan

	return validate_pipeline(
		stages, _scan(), Backend(name="numpy", supports_gpu=True),
		initial_layout=ProjOrder, initial_domain=DataDomain.TRANSMISSION,
	)


@pytest.mark.parametrize("device,segments", [
	("cuda", [(0, 4, "CUDA_PROJECTION")]),
	("cpu", [(0, 1, "CUDA_PROJECTION"), (1, 2, "SEQUENTIAL"), (2, 4, "CUDA_PROJECTION")]),
])
def test_cuda_detector_distortion_joins_adjacent_cuda_projection_kernels(device, segments):
	plan = _cuda_plan(_detector_chain(device))

	assert [(item.start, item.stop, item.kind.name) for item in plan.segments] == segments


def _no_op_stage(algorithm, **params):
	kind = "filter" if algorithm == "zinger" else "phase" if algorithm == "paganin_filter" else "geometry"
	return lambda: create_stage(StageConfig(kind=kind, algorithm=algorithm, params=params))


# Stages that change nothing as configured. The CUDA kernels of the disabled
# zinger, skew and Paganin would still change the data if they ran.
_NO_OP_MIDDLES = {
	"zero-distortion": _no_op_stage(
		"detector_distortion", **{**_DISTORTION, "coefficients": [0, 0, 0, 0], "device": "cuda"},
	),
	"disabled-distortion": _no_op_stage("detector_distortion", **{**_DISTORTION, "enabled": False, "device": "cuda"}),
	"zero-skew": _no_op_stage("affine_skew", degrees=0, detector_context=True, device="cuda"),
	"disabled-skew": _no_op_stage("affine_skew", degrees=1.5, enabled=False, detector_context=True, device="cuda"),
	"disabled-zinger": _no_op_stage("zinger", enabled=False, device="cuda"),
	"disabled-paganin": _no_op_stage("paganin_filter", alpha=2, enabled=False, device="cuda"),
	"zero-movement": _no_op_stage("movement", y=0, x=0),
}


@pytest.mark.parametrize("middle", _NO_OP_MIDDLES.values(), ids=_NO_OP_MIDDLES.keys())
def test_a_stage_that_changes_nothing_does_not_split_a_cuda_projection_span(middle):
	stage = middle()
	plan = _cuda_plan(_cuda_chain(stage))

	assert [(item.start, item.stop, item.kind.name, item.stage_names) for item in plan.segments] == [
		(0, 4, "CUDA_PROJECTION", ("filter.zinger", "phase.paganin_filter", "phase.negative_log")),
	]
	# The Stage keeps its validated step, which reports that it will not run.
	assert [step.index for step in plan.steps] == [0, 1, 2, 3]
	message = f"1:{stage.name} changes nothing as configured; it is planned but not executed"
	assert plan.steps[1].warnings == (message,)
	assert message in plan.warnings


def test_a_disabled_negative_log_lets_the_next_one_end_a_cuda_projection_span():
	from lftomo.pipeline.stages import NegativeLogStage, PaganinFilterStage, ZingerFilterStage

	plan = _cuda_plan([
		ZingerFilterStage(device="cuda"), PaganinFilterStage(alpha=2, device="cuda"),
		NegativeLogStage(enabled=False), NegativeLogStage(),
	])

	assert [(item.start, item.stop, item.kind.name, item.stage_names) for item in plan.segments] == [
		(0, 4, "CUDA_PROJECTION", ("filter.zinger", "phase.paganin_filter", "phase.negative_log")),
	]


@pytest.mark.integration
def test_cuda_detector_chain_matches_cpu_in_one_projection_span():
	pytest.importorskip("cupy")
	pytest.importorskip("cv2")
	from lftomo.pipeline.planning import ExecutionKind
	from lftomo.pipeline.stages import NegativeLogStage, PaganinFilterStage, ZingerFilterStage
	from tests.pipeline.test_phase_chains import _scan

	rng = np.random.default_rng(588)
	working = rng.uniform(.6, .9, (3, 16, 64)).astype(np.float32)
	working[:, 5, 20] = 3
	expected = working.copy()
	config = StageConfig(kind="phase", algorithm="negative_log")

	def state(values, **kwargs):
		return attach_source_geometry(values, _scan(), Recon(pipeline=[config]),
			domain=DataDomain.TRANSMISSION, **kwargs)

	Pipeline(
		[ZingerFilterStage(), create_stage(_distortion_config()), PaganinFilterStage(alpha=2), NegativeLogStage()],
		initial_layout=ProjOrder, initial_domain=DataDomain.TRANSMISSION,
	).run(state(LocalArray(expected, ProjOrder(*expected.shape))))
	events = []
	with PipelineRunContext() as context:
		handle = context.storage.allocate(ProjOrder(*working.shape), working.dtype)
		handle.array()[...] = working
		result = Pipeline(
			_detector_chain("cuda"), backend=Backend(name="numpy", supports_gpu=True),
			initial_layout=ProjOrder, initial_domain=DataDomain.TRANSMISSION, execution_observer=events.append,
		).run(state(handle, storage=context.storage, executor=context.executor))
		np.testing.assert_allclose(handle.array(), expected, rtol=2e-6, atol=2e-6)

	assert result.domain is DataDomain.ATTENUATION
	assert len(events) == 2 and events[-1].span.kind is ExecutionKind.CUDA_PROJECTION
	assert {r.metric: r.value for r in events[-1].resource_observations} == {
		"host_to_device": working.nbytes, "device_to_host": working.nbytes,
	}


def _run_cuda_chain(stages, events, observed):
	from tests.pipeline.test_phase_chains import _scan

	rng = np.random.default_rng(588)
	working = rng.uniform(.6, .9, (3, 16, 64)).astype(np.float32)
	working[:, 5, 20] = 3
	config = StageConfig(kind="phase", algorithm="negative_log")
	with PipelineRunContext() as context:
		handle = context.storage.allocate(ProjOrder(*working.shape), working.dtype)
		handle.array()[...] = working
		Pipeline(
			stages, backend=Backend(name="numpy", supports_gpu=True), initial_layout=ProjOrder,
			initial_domain=DataDomain.TRANSMISSION, execution_observer=events.append,
			observer=lambda phase, index, *_: observed.append((phase, index)),
		).run(attach_source_geometry(handle, _scan(), Recon(pipeline=[config]), domain=DataDomain.TRANSMISSION,
			storage=context.storage, executor=context.executor))
		return handle.array().copy()


@pytest.mark.integration
@pytest.mark.parametrize("middle", _NO_OP_MIDDLES.values(), ids=_NO_OP_MIDDLES.keys())
def test_a_stage_that_changes_nothing_leaves_a_cuda_chain_unchanged_in_one_span(middle):
	pytest.importorskip("cupy")
	from lftomo.pipeline.stages import NegativeLogStage, PaganinFilterStage, ZingerFilterStage
	from lftomo.pipeline.telemetry import ExecutionSpanPhase

	without = _run_cuda_chain(
		[ZingerFilterStage(device="cuda"), PaganinFilterStage(alpha=2, device="cuda"), NegativeLogStage()], [], [],
	)
	events, observed = [], []
	actual = _run_cuda_chain(_cuda_chain(middle()), events, observed)

	np.testing.assert_array_equal(actual, without)
	completed = [event for event in events if event.phase is ExecutionSpanPhase.COMPLETED]
	assert [(
		event.span.kind.name, tuple(member.index for member in event.span.members),
		event.span.member_start, event.span.member_stop,
	) for event in completed] == [("CUDA_PROJECTION", (0, 2, 3), 0, 4)]
	# One upload and one download of the projections.
	assert {item.metric: item.value for item in completed[0].resource_observations} == {
		"host_to_device": actual.nbytes, "device_to_host": actual.nbytes,
	}
	assert observed == [(phase, index) for phase in ("started", "completed") for index in (0, 2, 3)]


def _cuda_kernels_then(*after, paganin=True):
	"""A CUDA zinger, and Paganin unless ``paganin`` is false, followed by the ``after`` Stages."""

	from lftomo.pipeline.stages import PaganinFilterStage, ZingerFilterStage

	def stages():
		kernels = [ZingerFilterStage(device="cuda")]
		if paganin:
			kernels.append(PaganinFilterStage(alpha=2, device="cuda"))
		return [*kernels, *(stage() for stage in after)]
	return stages


def _disabled_negative_log():
	from lftomo.pipeline.stages import NegativeLogStage

	return NegativeLogStage(enabled=False)


# CUDA kernels, then Stages that change nothing, before an enabled negative log.
_BEFORE_A_LOG = {
	"disabled-log": _cuda_kernels_then(_disabled_negative_log),
	"zero-movement": _cuda_kernels_then(_NO_OP_MIDDLES["zero-movement"]),
	"zero-distortion": _cuda_kernels_then(_NO_OP_MIDDLES["zero-distortion"]),
	"zero-skew": _cuda_kernels_then(_NO_OP_MIDDLES["zero-skew"]),
	# Turning off the only Paganin filter of a CUDA chain.
	"disabled-paganin": _cuda_kernels_then(_NO_OP_MIDDLES["disabled-paganin"], paganin=False),
}


@pytest.mark.integration
@pytest.mark.parametrize("head", _BEFORE_A_LOG.values(), ids=_BEFORE_A_LOG.keys())
def test_a_negative_log_after_stages_that_change_nothing_ends_the_cuda_span(head):
	pytest.importorskip("cupy")
	from lftomo.pipeline.stages import NegativeLogStage
	from lftomo.pipeline.telemetry import ExecutionSpanPhase

	stages = [*head(), NegativeLogStage()]
	kept = tuple(index for index, stage in enumerate(stages) if not stage.contract.no_op)
	without = _run_cuda_chain([stage for stage in [*head(), NegativeLogStage()] if not stage.contract.no_op], [], [])
	events = []
	actual = _run_cuda_chain(stages, events, [])

	# The log runs on the device in the span, as it does without the Stages that change nothing. Before they
	# were skipped it ran on the CPU, which can differ in the last bit.
	np.testing.assert_array_equal(actual, without)
	assert len(kept) < len(stages)
	assert [(
		event.span.kind.name, tuple(member.index for member in event.span.members),
	) for event in events if event.phase is ExecutionSpanPhase.COMPLETED] == [("CUDA_PROJECTION", kept)]
