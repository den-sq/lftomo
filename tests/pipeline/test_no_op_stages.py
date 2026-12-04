"""Stages that change nothing as configured are validated and planned, but not run."""

from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np
import pytest
import tifffile as tf
import yaml

from lftomo.config import Acquisition, Detector, Recon, Scan, StageConfig, TIFFStackProjections
from lftomo.pipeline import (
	Backend,
	BufferSpec,
	DataDomain,
	LocalArray,
	PadRequirement,
	Pipeline,
	PipelineRunContext,
	PipelineState,
	PRESERVE,
	ResourceHints,
	StageContract,
	validate_pipeline,
)
from lftomo.pipeline.stages import NegativeLogStage, PaganinFilterStage, ZingerFilterStage, create_stage
from lftomo.pipeline.stages.phase import PaganinPadRequirement
from lftomo.pipeline.telemetry import ExecutionSpanPhase
from lftomo.pipeline.validation import _fused_reconstruction_start
from lftomo.util.shapes import ImgSlice, ProjOrder, SinoOrder, Y
from lftomo.util.window import CTFov, TomoDataSet, TomoWindow
from tests.sample_data import attach_source_geometry

CPU = Backend(name="numpy")
GPU = Backend(name="numpy", supports_gpu=True)
PHYSICAL = ProjOrder(3, 16, 64)


def _stage(kind, algorithm, **params):
	return create_stage(StageConfig(kind=kind, algorithm=algorithm, params=params))


# Every configuration whose contract says it changes nothing.
_CHANGES_NOTHING = {
	"zero-distortion": ("geometry", "detector_distortion", {"center_px": 31.5, "coefficients": [0, 0, 0]}),
	"no-distortion-coefficients": ("geometry", "detector_distortion", {"center_px": 31.5, "coefficients": []}),
	"zero-cuda-distortion": ("geometry", "detector_distortion", {
		"center_px": 31.5, "coefficients": [0, 0, 0, 0], "device": "cuda",
	}),
	"disabled-cuda-distortion": ("geometry", "detector_distortion", {
		"center_px": 31.5, "coefficients": [.5, 1e-2, 1e-4], "enabled": False, "device": "cuda",
	}),
	"zero-skew": ("geometry", "affine_skew", {"degrees": 0.0}),
	"negative-zero-cuda-skew": ("geometry", "affine_skew", {"degrees": -0.0, "detector_context": True, "device": "cuda"}),
	"disabled-cuda-skew": ("skew_correct", "cv2_affine", {
		"degrees": 1.5, "enabled": False, "detector_context": True, "device": "cuda",
	}),
	"disabled-zinger": ("filter", "zinger", {"enabled": False}),
	"disabled-bilateral": ("filter", "bilateral", {"enabled": False, "diameter": 5}),
	"disabled-cuda-zinger": ("filter", "zinger", {"enabled": False, "device": "cuda"}),
	"disabled-paganin-filter": ("phase", "paganin_filter", {"enabled": False, "alpha": 2}),
	"disabled-cuda-paganin-filter": ("phase", "paganin_filter", {"enabled": False, "alpha": 2, "device": "cuda"}),
	"disabled-paganin": ("phase", "paganin", {"enabled": False, "alpha": 2}),
	"disabled-negative-log": ("phase", "negative_log", {"enabled": False}),
	"disabled-beta-scale": ("phase", "beta_scale", {"enabled": False}),
	"disabled-bac-correction": ("phase", "bac_correction", {"enabled": False, "alpha": .1}),
	"disabled-bac": ("phase", "bac", {"enabled": False, "alpha": .1}),
	"disabled-bronnikov-aided": ("phase", "bronnikov_aided", {"enabled": False, "alpha": .1}),
	"zero-movement": ("geometry", "movement", {"y": 0, "x": 0}),
	"disabled-movement": ("movement_correct", "linear_shift", {"y": 1.5, "x": -2, "enabled": False}),
	"zero-affine-skew-movement": ("geometry", "affine_skew_movement", {"movement_enabled": True}),
	"disabled-helical": ("helical_correct", "index_remap", {"enabled": False, "pitch_px_per_projection": 1.0}),
	"disabled-helical-pitch": ("geometry", "helical_pitch", {"enabled": False, "pitch_px_per_projection": 1.0}),
}

# Configurations that look inactive but still change the data, the window or the artifacts.
_CHANGES_SOMETHING = {
	# It reallocates its output and publishes helical_row_shifts.
	"zero-pitch-helical": ("helical_correct", "index_remap", {"pitch_px_per_projection": 0.0}),
	# It pads the planned output window.
	"padded-affine-skew-movement": ("geometry", "affine_skew_movement", {"pad_x": 3}),
	"affine-skew-movement-transition": ("geometry", "affine_skew_movement", {"transition_to": "sinogram"}),
	"movement": ("geometry", "movement", {"y": .5, "x": 0}),
	"zinger": ("filter", "zinger", {}),
	"bilateral": ("filter", "bilateral", {"diameter": 5}),
	"negative-log": ("phase", "negative_log", {}),
}


def _scan(shape=PHYSICAL):
	return Scan(
		energy_keV=20, pixel_size_um=1.0, ssd_cm=10.0, n_projections=shape.Theta, degrees_per_fov=180,
		detector=Detector(pixel_size_um=1.0, rows=shape.Y, columns=shape.X),
		acquisition=Acquisition(n_projections=shape.Theta, rotation_end_deg=180),
		projections=TIFFStackProjections(format="tiff_stack", path="projections"),
	)


def _padded_state(buffer, **kwargs):
	"""A transmission window of detector rows 4:12 holding 3 rows of context before and 2 after."""

	dataset = TomoDataSet.from_range(
		CTFov(PHYSICAL.Theta, 180, 1), PHYSICAL, Y(PHYSICAL.Y), dtype=np.float32,
		angles=np.linspace(0, np.pi, PHYSICAL.Theta, endpoint=False),
	)
	window = TomoWindow.from_bounds(
		PHYSICAL, y=(4, 12), halo=(ImgSlice(Y=3, X=0), ImgSlice(Y=2, X=0)), dtype=np.float32,
	)
	return PipelineState(
		buffer, _scan(), Recon(pipeline=[StageConfig(kind="test")]), dataset=dataset, source_window=window,
		domain=DataDomain.TRANSMISSION, artifacts={"existing": 1}, **kwargs,
	)


@pytest.fixture(scope="module")
def run_context():
	with PipelineRunContext(max_workers=2) as context:
		yield context


@pytest.mark.parametrize("layout", [ProjOrder, SinoOrder])
@pytest.mark.parametrize("executor", [False, True], ids=["direct", "executor"])
@pytest.mark.parametrize("kind, algorithm, params", _CHANGES_NOTHING.values(), ids=_CHANGES_NOTHING.keys())
def test_a_stage_that_changes_nothing_returns_its_input_unchanged_when_run(
	kind, algorithm, params, executor, layout, run_context,
):
	stage = _stage(kind, algorithm, **params)
	values = np.random.default_rng(588).uniform(.2, 1.2, (3, 13, 64)).astype(np.float32)
	values[:, 6, 20] = 3
	if layout is SinoOrder:
		values = values.transpose(1, 0, 2).copy()
	if executor:
		buffer = run_context.storage.allocate(layout(*values.shape), values.dtype)
		buffer.array()[...] = values
		state = _padded_state(buffer, storage=run_context.storage, executor=run_context.executor)
	else:
		buffer = LocalArray(values.copy(), layout(*values.shape))
		state = _padded_state(buffer)
	window = state.source_window

	assert stage.contract.no_op is True
	# What execution did before it skipped the Stage.
	result = run_context.executor.run_stage(state, stage) if executor else stage.run(state)

	assert result.working_array is buffer
	assert result.layout is layout
	assert result.domain is DataDomain.TRANSMISSION
	assert result.source_window is window
	assert result.artifacts == {"existing": 1}
	held = buffer.array() if executor else np.asarray(buffer)
	assert held.dtype == np.float32
	np.testing.assert_array_equal(held, values)


@pytest.mark.parametrize("kind, algorithm, params", _CHANGES_SOMETHING.values(), ids=_CHANGES_SOMETHING.keys())
def test_a_stage_that_changes_something_is_planned_and_run(kind, algorithm, params):
	stage = _stage(kind, algorithm, **params)
	plan = validate_pipeline([stage], _scan(), CPU, initial_layout=ProjOrder, initial_domain=DataDomain.TRANSMISSION)
	observed = []

	assert stage.contract.no_op is False
	assert [(item.start, item.stop, item.kind.name) for item in plan.segments] == [(0, 1, "SEQUENTIAL")]
	assert plan.warnings == ()
	if stage.contract.fused_transition:
		return
	values = np.random.default_rng(588).uniform(.6, .9, PHYSICAL.as_tuple()).astype(np.float32)
	state = attach_source_geometry(
		LocalArray(values, PHYSICAL), _scan(), Recon(pipeline=[StageConfig(kind="test")]),
		domain=DataDomain.TRANSMISSION,
	)
	Pipeline(
		[stage], initial_layout=ProjOrder, initial_domain=DataDomain.TRANSMISSION,
		observer=lambda phase, index, *_: observed.append((phase, index)),
	).run(state)

	assert observed == [("started", 0), ("completed", 0)]


@pytest.mark.parametrize("effect", [
	{"mutates_input": True},
	{"produces": ProjOrder},
	{"produces_domain": DataDomain.ATTENUATION},
	{"produces_artifacts": ("artifact",)},
	{"managed_artifacts": ("artifact",)},
	{"forks_pipeline": True},
	{"fused_transition": True},
	{"resamples_detector": True},
	{"resources": ResourceHints(requires_gpu=True)},
	{"required_pad": PadRequirement(fixed=ProjOrder(0, 1, 0))},
	{"required_pad": PadRequirement(fixed_after=ProjOrder(0, 0, 1))},
	{"required_pad": PaganinPadRequirement(alpha=2)},
], ids=lambda effect: next(iter(effect)))
def test_a_contract_that_changes_nothing_cannot_declare_an_effect(effect):
	contract = StageContract(produces=PRESERVE, produces_domain=PRESERVE)

	assert replace(contract, no_op=True).no_op
	# Padding the Stages after it asks for is not its own.
	assert replace(contract, no_op=True, required_pad=PadRequirement(
		future_pad=(ProjOrder(0, 2, 0), ProjOrder(0, 2, 0)),
	)).no_op
	with pytest.raises(ValueError, match="no_op"):
		replace(contract, no_op=True, **effect)


def _transmission():
	working = np.random.default_rng(588).uniform(.6, .9, PHYSICAL.as_tuple()).astype(np.float32)
	working[:, 5, 20] = 3
	return working


def _run(stages, working, *, domain=DataDomain.TRANSMISSION, executor=False, offset=0, backend=CPU):
	"""Run ``stages`` on a copy of ``working``; return the output, plan, completed spans and Stage events."""

	events, observed = [], []
	pipeline = Pipeline(
		stages, backend=backend, initial_layout=ProjOrder, initial_domain=domain,
		execution_observer=events.append, observer=lambda phase, index, *_: observed.append((phase, index)),
		stage_indices=tuple(range(offset, offset + len(stages))),
	)
	recon, scan = Recon(pipeline=[StageConfig(kind="test")]), _scan(ProjOrder(*working.shape))
	if executor:
		with PipelineRunContext(max_workers=2) as context:
			buffer = context.storage.allocate(ProjOrder(*working.shape), working.dtype)
			buffer.array()[...] = working
			result = pipeline.run(attach_source_geometry(
				buffer, scan, recon, domain=domain, storage=context.storage, executor=context.executor,
			))
			assert result.working_array is buffer
			output = buffer.array().copy()
	else:
		buffer = LocalArray(working.copy(), ProjOrder(*working.shape))
		result = pipeline.run(attach_source_geometry(buffer, scan, recon, domain=domain))
		output = np.asarray(result.working_array).copy()
	spans = [(
		event.span.kind.name, tuple(member.index for member in event.span.members),
		event.span.member_start, event.span.member_stop,
	) for event in events if event.phase is ExecutionSpanPhase.COMPLETED]
	return output, pipeline.plan, spans, observed


@pytest.mark.parametrize("executor", [False, True], ids=["direct", "executor"])
def test_a_cpu_chain_runs_as_if_a_stage_that_changes_nothing_were_absent(executor):
	working = _transmission()

	def chain(*middle):
		return [ZingerFilterStage(), *middle, PaganinFilterStage(alpha=2), NegativeLogStage()]

	without, _plan, _spans, _observed = _run(chain(), working, executor=executor)
	distortion = _stage("geometry", "detector_distortion", center_px=31.5, coefficients=[0, 0])
	actual, plan, spans, observed = _run(chain(distortion), working, executor=executor, offset=10)

	np.testing.assert_array_equal(actual, without)
	assert [(item.start, item.stop, item.kind.name) for item in plan.segments] == [
		(0, 1, "SEQUENTIAL"), (2, 3, "SEQUENTIAL"), (3, 4, "SEQUENTIAL"),
	]
	# Telemetry keeps the authored indices; Stage observers get the positions.
	assert spans == [("SEQUENTIAL", (10,), 10, 11), ("SEQUENTIAL", (12,), 12, 13), ("SEQUENTIAL", (13,), 13, 14)]
	assert observed == [(phase, index) for index in (0, 2, 3) for phase in ("started", "completed")]


def test_a_stage_that_changes_nothing_leaves_the_allocation_schedule_unchanged():
	def plan(stages):
		state = attach_source_geometry(
			LocalArray(_transmission(), PHYSICAL), _scan(), Recon(pipeline=[StageConfig(kind="test")]),
		)
		return validate_pipeline(
			stages, state.scan, CPU, initial_layout=ProjOrder, initial_domain=DataDomain.TRANSMISSION,
			initial_buffer=BufferSpec(PHYSICAL, np.dtype(np.float32)), dataset=state.dataset,
			source_window=state.source_window, workers=2,
		)

	without = plan([ZingerFilterStage(), PaganinFilterStage(alpha=2), NegativeLogStage()])
	actual = plan([
		ZingerFilterStage(), _stage("geometry", "detector_distortion", center_px=31.5, coefficients=[0, 0]),
		PaganinFilterStage(alpha=2), NegativeLogStage(),
	])
	authored = {-1: -1, 0: 0, 1: 2, 2: 3}

	assert without.allocation_schedule
	assert actual.allocation_schedule == tuple(
		replace(event, stage_index=authored[event.stage_index]) for event in without.allocation_schedule
	)


def _attenuation():
	rng = np.random.default_rng(588)
	working = rng.uniform(.1, .5, (12, 6, 32)).astype(np.float32)
	working[:, :, 9] += .2
	working[4:, :, 20] *= 1.5
	return working


@pytest.mark.parametrize("executor", [False, True], ids=["direct", "executor"])
def test_a_bounded_sinogram_segment_spans_a_stage_that_changes_nothing(executor):
	def chain(*middle):
		return [_stage("stripe", "vo_sort", size=5), *middle, _stage("stripe", "fw", level=2)]

	working = _attenuation()
	without, _plan, _spans, _observed = _run(chain(), working, domain=DataDomain.ATTENUATION, executor=executor)
	actual, plan, spans, observed = _run(
		chain(_stage("geometry", "movement", y=0, x=0)), working, domain=DataDomain.ATTENUATION, executor=executor,
	)

	assert not np.array_equal(actual, working)
	np.testing.assert_array_equal(actual, without)
	assert [(item.start, item.stop, item.kind.name, item.stage_names) for item in plan.segments] == [
		(0, 3, "BOUNDED_SINOGRAM", ("stripe.vo_sort", "stripe.fw")),
	]
	assert spans == [("BOUNDED_SINOGRAM", (0, 2), 0, 3)]
	assert observed == [(phase, index) for phase in ("started", "completed") for index in (0, 2)]


def test_a_pipeline_of_stages_that_change_nothing_runs_nothing():
	stages = [
		_stage("geometry", "affine_skew", degrees=0), _stage("geometry", "movement", y=0, x=0),
		NegativeLogStage(enabled=False),
	]
	working = _transmission()
	events, observed = [], []
	buffer = LocalArray(working.copy(), PHYSICAL)
	pipeline = Pipeline(
		stages, initial_layout=ProjOrder, initial_domain=DataDomain.TRANSMISSION,
		execution_observer=events.append, observer=lambda *event: observed.append(event),
	)
	result = pipeline.run(attach_source_geometry(
		buffer, _scan(), Recon(pipeline=[StageConfig(kind="test")]), domain=DataDomain.TRANSMISSION,
	))

	assert pipeline.plan.segments == ()
	assert len(pipeline.plan.steps) == len(pipeline.plan.warnings) == 3
	assert result.working_array is buffer
	assert result.domain is DataDomain.TRANSMISSION
	np.testing.assert_array_equal(np.asarray(buffer), working)
	assert events == observed == []


def _vo_chain(*inserted):
	"""CUDA Vo Stages, a manual center and CUDA Gridrec, with Stages inserted at the given positions."""

	from tests.pipeline.test_cuda_sinogram_span import _stages

	stages = _stages()
	for position, stage in sorted(inserted, key=lambda item: -item[0]):
		stages.insert(position, stage)
	return stages


def _zero_movement():
	return _stage("geometry", "movement", y=0, x=0)


def _disabled_beta_scale():
	return _stage("phase", "beta_scale", enabled=False)


_CHAINS = {
	"cuda-projection": (lambda: [
		ZingerFilterStage(device="cuda"), _stage("filter", "zinger", enabled=False, device="cuda"),
		PaganinFilterStage(alpha=2, device="cuda"), NegativeLogStage(enabled=False), NegativeLogStage(),
		_zero_movement(),
	], DataDomain.TRANSMISSION),
	"cuda-projection-leading": (lambda: [
		_zero_movement(), ZingerFilterStage(device="cuda"), _stage("geometry", "affine_skew", degrees=0),
		PaganinFilterStage(alpha=2, device="cuda"),
	], DataDomain.TRANSMISSION),
	"cpu-projection": (lambda: [
		ZingerFilterStage(), _stage("filter", "zinger", enabled=False), PaganinFilterStage(alpha=2),
		NegativeLogStage(enabled=False), NegativeLogStage(),
	], DataDomain.TRANSMISSION),
	"bounded": (lambda: [
		_stage("stripe", "vo_sort"), _zero_movement(), _disabled_beta_scale(), _stage("stripe", "vo_large"),
		_zero_movement(), _stage("stripe", "fw"),
	], DataDomain.ATTENUATION),
	"cuda-sinogram": (lambda: _vo_chain(
		(1, _zero_movement()), (3, _disabled_beta_scale()), (4, _zero_movement()),
	), DataDomain.ATTENUATION),
	"cuda-sinogram-before-gridrec": (lambda: _vo_chain(
		(4, _zero_movement()), (4, NegativeLogStage(enabled=False)), (4, _disabled_beta_scale()),
	), DataDomain.ATTENUATION),
}


@pytest.mark.parametrize("chain, domain", _CHAINS.values(), ids=_CHAINS.keys())
def test_a_plan_is_the_plan_without_the_stages_that_change_nothing(chain, domain):
	physical = ProjOrder(48, 5, 32)
	scan = _scan(physical)
	dataset = TomoDataSet.from_range(
		CTFov(physical.Theta, 180, 1), physical, Y(physical.Y), dtype=np.float32,
		angles=np.linspace(0, np.pi, physical.Theta, endpoint=False),
	)
	stages = chain()
	kept = [index for index, stage in enumerate(stages) if not stage.contract.no_op]

	def plan(selected):
		return validate_pipeline(
			selected, scan, GPU, mode="fragment", initial_layout=ProjOrder, initial_domain=domain,
			dataset=dataset, source_window=TomoWindow.from_bounds(physical, dtype=np.float32),
		)

	without = plan([stages[index] for index in kept])
	actual = plan(stages)

	assert len(kept) < len(stages)
	assert [(item.start, item.stop, item.kind, item.stage_names) for item in actual.segments] == [
		(kept[item.start], kept[item.stop - 1] + 1, item.kind, item.stage_names) for item in without.segments
	]
	reconstruction = next((index for index, stage in enumerate(stages) if stage.name.startswith("recon.")), None)
	if reconstruction is not None:
		assert _fused_reconstruction_start(stages, reconstruction) == kept[
			_fused_reconstruction_start([stages[index] for index in kept], kept.index(reconstruction))
		]


def _write_yaml(path: Path, value):
	path.write_text(yaml.safe_dump(value, sort_keys=False), encoding="utf-8")


@pytest.mark.system
def test_a_windowed_run_with_stages_that_change_nothing_matches_the_run_without_them(tmp_path, monkeypatch):
	import tomopy
	from lftomo.pipeline import WindowConfig
	from lftomo.runner import run_reconstruction
	from tests.fixtures.tier1 import projection_stack

	monkeypatch.setattr(tomopy, "find_center_pc", lambda *args, **kwargs: 7.5)

	def reconstruct(data, *args, **kwargs):
		# A deterministic stand-in: TomoPy's gridrec is not bitwise reproducible from run to run.
		kwargs["init_recon"][...] = np.repeat(np.asarray(data).mean(axis=0)[:, None, :], data.shape[2], axis=1)
		return kwargs["init_recon"]

	monkeypatch.setattr(tomopy, "recon", reconstruct)
	rows, theta, columns = 6, 12, 16
	data_path = tmp_path / "scan.h5"
	with h5py.File(data_path, "w") as handle:
		handle.create_dataset(
			"exchange/data", data=20 + 20 * projection_stack(size=columns, n_projections=theta)[:, :rows, :],
		)
		handle.create_dataset("exchange/data_white", data=np.full((2, rows, columns), 100))
		handle.create_dataset("exchange/data_dark", data=np.zeros((2, rows, columns)))
	scan_path = tmp_path / "scan.yaml"
	_write_yaml(scan_path, {
		"energy_keV": 20, "pixel_size_um": 1, "ssd_cm": 10, "n_projections": theta, "degrees_per_fov": 180,
		"detector": {"pixel_size_um": 1, "rows": rows, "columns": columns},
		"acquisition": {"n_projections": theta, "rotation_end_deg": 180},
		"projections": {
			"format": "hdf5_dxchange", "path": str(data_path), "data_path": "exchange/data",
			"white_path": "exchange/data_white", "dark_path": "exchange/data_dark",
		},
	})
	no_op = {
		2: {"kind": "filter", "algorithm": "zinger", "params": {"enabled": False}},
		4: {"kind": "geometry", "algorithm": "detector_distortion", "params": {"center_px": 7.5, "coefficients": [0, 0]}},
		5: {"kind": "phase", "algorithm": "paganin_filter", "params": {"alpha": 2, "enabled": False}},
		7: {"kind": "geometry", "algorithm": "affine_skew", "params": {"degrees": 0.0}},
		9: {"kind": "phase", "algorithm": "beta_scale", "params": {"enabled": False}},
		12: {"kind": "geometry", "algorithm": "movement", "params": {"y": 0, "x": 0}},
	}
	pipeline = [
		{"kind": "read", "algorithm": "hdf5_dxchange", "params": {"order": "projection", "calibration_policy": "required"}},
		{"kind": "normalize", "algorithm": "weighted"},
		no_op[2],
		{"kind": "filter", "algorithm": "zinger"},
		no_op[4],
		no_op[5],
		{"kind": "phase", "algorithm": "negative_log"},
		no_op[7],
		{"kind": "stripe", "algorithm": "vo_sort"},
		no_op[9],
		{"kind": "stripe", "algorithm": "fw", "params": {"level": 1}},
		{"kind": "center", "algorithm": "pc"},
		no_op[12],
		{"kind": "recon", "algorithm": "gridrec", "params": {"circle_mask": False}},
		{"kind": "write", "algorithm": "tiff_slices", "params": {"naming_template": "slice_{slice:03d}.tif"}},
	]
	runs = {}
	for label, stages in (("with", pipeline), ("without", [item for item in pipeline if item not in no_op.values()])):
		pipeline_path = tmp_path / f"{label}.yaml"
		_write_yaml(pipeline_path, {"pipeline": stages})
		for windows, config in (("whole", None), ("windowed", WindowConfig(rows=2))):
			output = tmp_path / label / windows
			result = run_reconstruction(pipeline_path, scan_path, output, window_config=config)[0]
			slices = np.stack([tf.imread(output / f"slice_{row:03d}.tif") for row in range(rows)])
			runs[label, windows] = slices, result.artifacts.get("window_results")

	for windows in ("whole", "windowed"):
		np.testing.assert_array_equal(runs["with", windows][0], runs["without", windows][0])
	records = runs["with", "windowed"][1]
	assert len(records) == 3
	assert [item["center_artifacts"]["center"] for item in records] == [7.5] * 3
	assert [item["center_artifacts"]["center"] for item in runs["without", "windowed"][1]] == [7.5] * 3
