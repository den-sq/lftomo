"""Scientific model and source-coordinate tests for the band-shift normalizer."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.ndimage import affine_transform, gaussian_filter

from lftomo.calibration import (
	BeamBandShiftModel, CalibrationBuildSession, CalibrationBundle, CalibrationManifest, stream_sha256,
)
from lftomo.config import Recon, Scan, StageConfig
from lftomo.pipeline import Backend, LocalArray, Pipeline, PipelineRunContext
from lftomo.pipeline.domains import DataDomain
from lftomo.pipeline.stages import BeamBandShiftNormalizeStage, create_stage
from lftomo.util.shapes import ProjOrder, SinoOrder, Y
from tests.sample_data import attach_source_geometry


def _fixture(tmp_path, *, stretch=True, residual=True, acquisition_indices=None, height=64, post=False):
	count, width = 7, 48
	y, x = np.indices((height, width))
	dark = (8 + 0.02 * x).astype(np.float32)
	white = (dark + 1000 * (1 + 0.15 * np.sin(y / 3) + 0.025 * np.cos(x / 5))).astype(np.float32)
	schedule = np.column_stack((np.linspace(-3, 9, count), np.linspace(1, 0.96, count) if stretch else np.ones(count)))
	change = (0.025 * np.sin(y / 9) * np.cos(x / 31)).astype(np.float32)
	model = BeamBandShiftModel(yc=32, dy_end=9, sigma_x=3, residual_component="residual" if residual else None)
	if post:
		# A stationary detector defect must not follow the moving beam texture.
		white[18:20, 20:24] *= 0.7
		model = BeamBandShiftModel.model_validate({**model.model_dump(), "post": {
			"white_component": "post_gain", "dark_component": "post_dark",
			"dy": 9, "magnification": 0.96,
		}})
	# The measured B10 harness smooths only X with nearest edge extension.
	base = gaussian_filter(np.log(np.maximum(white - dark, 1)), (0, model.sigma_x), mode="nearest")
	if post:
		post_dark = dark + 2.4
		post_white = post_dark + 1.08 * (white - dark) * np.exp(affine_transform(
			base, ((1 / 0.96, 0), (0, 1)), offset=(32 + (-32 - 9) / 0.96, 0),
			order=3, mode="nearest") - base)
		post_base = gaussian_filter(np.log(post_white - post_dark), (0, model.sigma_x), mode="nearest")
	transmission = (0.7 + 0.08 * np.sin(y / 7) * np.cos(x / 4)).astype(np.float32)
	projections = []
	for index, (dy, magnification) in enumerate(schedule):
		shifted = affine_transform(base, ((1 / magnification, 0), (0, 1)),
			offset=(model.yc + (-model.yc - dy) / magnification, 0), order=3, mode="nearest")
		ratio = np.exp(shifted - base)
		if residual:
			ratio *= np.exp(np.clip(dy / model.dy_end, 0, model.s_max) * change)
		gain = np.maximum(white - dark, 1) * ratio
		offset_dark = dark
		if post:
			fraction = index / (count - 1)
			post_shifted = affine_transform(post_base, ((0.96 / magnification, 0), (0, 1)),
				offset=(32 + 9 + 0.96 * (-32 - dy) / magnification, 0), order=3, mode="nearest")
			post_gain = (post_white - post_dark) * np.exp(post_shifted - post_base)
			gain = np.exp((1 - fraction) * np.log(gain) + fraction * np.log(post_gain))
			offset_dark = (1 - fraction) * dark + fraction * post_dark
		projections.append(transmission * gain + offset_dark)
	build = CalibrationBuildSession(
		tmp_path / "bundle", calibration_id="band-shift", producer={"package": "test", "version": "1"},
		compatibility={"detector_id": "test", "region": {"height": height, "width": width}},
	)
	for name, values, kind in (("pre_gain", white, "detector_static"), ("pre_dark", dark, "dark"), ("residual", change, "beam_residual")):
		build.write_array_component(name, [values], shape=values.shape, dtype="float32", axes=("Y", "X"),
			kind=kind, coordinate_frame="beam" if kind == "beam_residual" else "detector")
	if post:
		for name, values, kind in (("post_gain", post_white, "detector_static"), ("post_dark", post_dark, "dark")):
			build.write_array_component(name, [values], shape=values.shape, dtype="float32", axes=("Y", "X"),
				kind=kind, coordinate_frame="detector")
	build.write_array_component("beam_schedule", [schedule], shape=schedule.shape, dtype="float64", axes=("Theta", "Parameter"),
		kind="beam_schedule", coordinate_frame="beam",
		time_axis={"kind": "projection_index", "values": acquisition_indices}, band_shift=model)
	ref = build.finalize()
	scan = Scan.model_validate({
		"energy_keV": 20, "pixel_size_um": 1, "ssd_cm": 10,
		"n_projections": count, "degrees_per_fov": 180,
		"detector": {"pixel_size_um": 1, "rows": height, "columns": width, "name": "test"},
		"acquisition": {"n_projections": count, "rotation_end_deg": 180},
		"projections": {"format": "tiff_stack", "path": ".", "pattern": "*.tif"},
	})
	return np.asarray(projections, dtype=np.float32), transmission, scan, ref


def _assert_only_calibration_run_artifacts(artifacts):
	"""Band shift leaves only the bundle and its declared calibration planes with their signatures."""

	planes = [key for key in BeamBandShiftNormalizeStage.contract.produces_artifacts if key in artifacts]
	assert planes
	assert set(artifacts) == {"calibration_bundle", *planes, *(f"{key}_signature" for key in planes)}


def _state(data, scan, ref, layout=ProjOrder, **geometry):
	values = data.copy() if layout is ProjOrder else data.transpose(1, 0, 2).copy()
	return attach_source_geometry(
		LocalArray(values, layout(*values.shape)), scan, Recon(pipeline=[]),
		artifacts={"calibration_bundle": ref}, domain=DataDomain.RAW,
	physical_y=scan.detector.rows, **geometry)


@pytest.mark.parametrize("layout", [ProjOrder, SinoOrder])
@pytest.mark.parametrize("stretch,residual", [(True, True), (True, False), (False, False)])
def test_shift_stretch_and_residual_recover_object_transmission(tmp_path, layout, stretch, residual):
	data, transmission, scan, ref = _fixture(tmp_path, stretch=stretch, residual=residual)
	state = _state(data, scan, ref, layout)
	result = BeamBandShiftNormalizeStage().run(state)
	expected = np.broadcast_to(transmission, data.shape)
	if layout is SinoOrder:
		expected = expected.transpose(1, 0, 2)
	np.testing.assert_allclose(np.asarray(result.working_array), expected, rtol=5e-7, atol=1e-7)
	_assert_only_calibration_run_artifacts(result.artifacts)


def test_row_roi_and_strided_theta_use_full_calibration_context(tmp_path):
	data, _transmission, scan, ref = _fixture(tmp_path)
	full = BeamBandShiftNormalizeStage().run(_state(data, scan, ref))
	state = _state(data[1:7:2, 19:27], scan, ref, theta_start=1, theta_stride=2, y_start=19)
	state.source_window = state.source_window.rescope(pad=Y(2), pad_after=Y(1))
	stage = BeamBandShiftNormalizeStage()
	stage.contract = replace(stage.contract, required_pad=replace(
		stage.contract.required_pad, future_pad=(Y(1), Y(0)),
	))
	selected = stage.run(state)
	expected = data[1:7:2, 19:27].copy()
	expected[:, 1:7] = np.asarray(full.working_array)[1:7:2, 20:26]
	np.testing.assert_array_equal(np.asarray(selected.working_array), expected)


@pytest.mark.parametrize("layout", [ProjOrder, SinoOrder])
def test_two_flat_transport_recovers_covered_object_and_selected_rows(tmp_path, layout):
	data, transmission, scan, ref = _fixture(tmp_path, residual=False, post=True)
	full = BeamBandShiftNormalizeStage().run(_state(data, scan, ref, layout))
	expected = np.broadcast_to(transmission, data.shape)
	if layout is SinoOrder:
		expected = expected.transpose(1, 0, 2)
	np.testing.assert_allclose(np.asarray(full.working_array), expected, rtol=1e-6, atol=1e-7)
	selected = BeamBandShiftNormalizeStage().run(_state(
		data[1:7:2, 19:27], scan, ref, layout, theta_start=1, theta_stride=2, y_start=19,
	))
	expected = np.asarray(full.working_array)[layout.point_index(Theta=slice(1,7,2), Y=slice(19,27))]
	np.testing.assert_array_equal(np.asarray(selected.working_array), expected)
	_assert_only_calibration_run_artifacts(selected.artifacts)


def test_hdf5_maps_are_loaded_in_bounded_rows_and_preserve_normalization(tmp_path, monkeypatch):
	import h5py

	data, transmission, scan, ref = _fixture(tmp_path, height=145)
	bundle = CalibrationBundle.open(ref.manifest_path)
	path = ref.root / "maps.h5"
	names = ("pre_gain", "pre_dark", "residual")
	with h5py.File(path, "w") as handle:
		for name in names:
			handle.create_dataset(name, data=bundle.read_component(name))
	document = bundle.manifest.model_dump(mode="json")
	for name in names:
		document["components"][name]["payload"].update(
			path=path.name, format="hdf5", dataset=name, sha256=stream_sha256(path),
		)
	ref.manifest_path.write_text(CalibrationManifest.model_validate(document).to_yaml())
	reads = []
	read = h5py.Dataset.__getitem__

	def bounded_read(dataset, selection, *args, **kwargs):
		if dataset.name.removeprefix("/") in names:
			rows = selection[0]
			reads.append(rows.stop - rows.start)
		return read(dataset, selection, *args, **kwargs)

	monkeypatch.setattr(h5py.Dataset, "__getitem__", bounded_read)
	result = BeamBandShiftNormalizeStage().run(_state(data, scan, ref))
	np.testing.assert_allclose(np.asarray(result.working_array),
		np.broadcast_to(transmission, data.shape), rtol=5e-7, atol=1e-7)
	assert reads == [64, 64, 17] * len(names)


def test_band_shift_model_roundtrips_as_component_authority(tmp_path):
	_data, _expected, _scan, ref = _fixture(tmp_path)
	bundle = CalibrationBundle.open(ref.manifest_path)
	model = bundle.component("beam_schedule").band_shift
	assert model.yc == 32
	assert model.residual_component == "residual"
	stage = create_stage(StageConfig(kind="normalize", algorithm="beam_band_shift"))
	assert stage.params.model_dump() == {"schedule_component": "beam_schedule", "device": "cpu"}
	assert stage.contract.accepts_domain == (DataDomain.RAW,)
	assert stage.contract.produces_domain is DataDomain.TRANSMISSION
	with pytest.raises(ValueError, match="nonzero dy_end"):
		BeamBandShiftModel(yc=32, residual_component="residual")


def test_cuda_band_shift_rejects_cpu_backend_before_preparation(tmp_path):
	data, _transmission, scan, ref = _fixture(tmp_path)
	stage = create_stage(StageConfig(
		kind="normalize", algorithm="beam_band_shift", params={"device": "cuda"},
	))
	state = _state(data, scan, ref)
	with pytest.raises(TypeError, match="GPU-capable backend"):
		stage.run(state)
	assert set(state.artifacts) == {"calibration_bundle"}


@pytest.mark.integration
@pytest.mark.parametrize("layout", [ProjOrder, SinoOrder])
@pytest.mark.parametrize("post", [False, True])
def test_cuda_band_shift_recovers_object_transmission(tmp_path, layout, post):
	pytest.importorskip("cupy")
	data, transmission, scan, ref = _fixture(tmp_path, post=post, residual=not post)
	state = _state(data, scan, ref, layout)
	expected = np.broadcast_to(transmission, data.shape)
	if layout is SinoOrder:
		expected = expected.transpose(1, 0, 2)
	config = StageConfig(
		kind="normalize", algorithm="beam_band_shift", params={"device": "cuda"},
	)
	with PipelineRunContext(max_workers=2) as context:
		buffer = context.storage.allocate(state.working_array.shape, state.working_array.dtype)
		buffer.array()[...] = np.asarray(state.working_array)
		state.working_array, state.storage, state.executor = buffer, context.storage, context.executor
		result = Pipeline(
			[create_stage(config)], backend=Backend(name="numpy", supports_gpu=True),
			initial_layout=layout, initial_domain=DataDomain.RAW,
		).run(state)

		np.testing.assert_allclose(np.asarray(result.working_array), expected, rtol=2e-6, atol=2e-7)
		assert result.domain is DataDomain.TRANSMISSION


def test_schedule_queries_acquisition_slots_after_dropped_and_selected_frames(tmp_path):
	acquisition_indices = [0, 2, 3, 6, 7, 9, 12]
	data, transmission, scan, ref = _fixture(tmp_path, acquisition_indices=acquisition_indices)
	state = _state(data[1:7:2, 19:27], scan, ref, theta_start=1, theta_stride=2, y_start=19)
	state.dataset = replace(state.dataset, acquisition_indices=np.asarray(acquisition_indices))
	result = BeamBandShiftNormalizeStage().run(state)
	np.testing.assert_allclose(np.asarray(result.working_array),
		np.broadcast_to(transmission[19:27], data[1:7:2, 19:27].shape), rtol=5e-7, atol=1e-7)


@pytest.mark.integration
def test_cuda_band_shift_batches_query_each_plane_s_acquisition_slot(tmp_path, monkeypatch):
	"""Each plane of a CUDA projection batch takes the beam pose of its own projection of a thinned read."""
	pytest.importorskip("cupy")
	from lftomo.pipeline import execution

	acquisition_indices = [0, 2, 3, 6, 7, 9, 12]
	data, transmission, scan, ref = _fixture(tmp_path, acquisition_indices=acquisition_indices)
	state = _state(data[1:7:2, 19:27], scan, ref, theta_start=1, theta_stride=2, y_start=19,
		backend=Backend(name="numpy", supports_gpu=True))
	state.dataset = replace(state.dataset, acquisition_indices=np.asarray(acquisition_indices))
	# Batches of two planes of 8 x 48 samples: projections 1 and 3, then 5.
	monkeypatch.setattr(execution, "_CUDA_BATCH_BYTES", 2 * 8 * 48 * execution._CUDA_SAMPLE_BYTES)
	result = BeamBandShiftNormalizeStage(device="cuda").run(state)
	np.testing.assert_allclose(np.asarray(result.working_array),
		np.broadcast_to(transmission[19:27], data[1:7:2, 19:27].shape), rtol=2e-6, atol=2e-7)


@pytest.mark.integration
def test_cuda_band_shift_hdf5_schedule_restores_acquisition_order_and_requires_exact_times(tmp_path):
	pytest.importorskip("cupy")
	import h5py

	slots = np.array([0, 2, 3, 6, 7, 9, 12])
	data, transmission, scan, ref = _fixture(tmp_path, acquisition_indices=slots.tolist(), height=72)
	bundle = CalibrationBundle.open(ref.manifest_path)
	document = bundle.manifest.model_dump(mode="json")
	payload = document["components"]["beam_schedule"]["payload"]
	path = ref.root / "schedule.h5"
	with h5py.File(path, "w") as handle:
		handle["measured"] = np.load(ref.root / payload["path"])
	payload.update(path=path.name, dataset="measured", format="hdf5", sha256=stream_sha256(path))
	ref.manifest_path.write_text(CalibrationManifest.model_validate(document).to_yaml())
	order = [6, 3, 3, 1, 0, 4, 2]
	state = _state(data[order], scan, ref, backend=Backend(name="numpy", supports_gpu=True))
	state.dataset = replace(state.dataset, acquisition_indices=slots[order])
	stage = BeamBandShiftNormalizeStage(device="cuda")
	result = stage.run(state)
	np.testing.assert_allclose(np.asarray(result.working_array),
		np.broadcast_to(transmission, data.shape), rtol=2e-6, atol=2e-7)
	state.dataset = replace(state.dataset, acquisition_indices=np.array([0, 1, 3, 6, 7, 9, 12]))
	with pytest.raises(ValueError, match="no measurement for projection 1"):
		stage.run(state)


@pytest.mark.system
def test_process_dispatch_matches_serial(tmp_path):
	data, _transmission, scan, ref = _fixture(tmp_path)
	stage = BeamBandShiftNormalizeStage()
	serial = _state(data, scan, ref)
	serial.source_window = serial.source_window.rescope(pad=Y(3), pad_after=Y(4))
	stage.contract = replace(stage.contract, required_pad=replace(
		stage.contract.required_pad, future_pad=(Y(1), Y(2)),
	))
	expected = np.asarray(stage.run(serial).working_array)
	np.testing.assert_array_equal(expected[:, :2], data[:, :2])
	np.testing.assert_array_equal(expected[:, -2:], data[:, -2:])
	with PipelineRunContext(max_workers=2) as context:
		buffer = context.storage.allocate(ProjOrder(*data.shape), np.float32, role="raw_staging")
		buffer.array()[...] = data
		state = _state(data, scan, ref)
		state.source_window = serial.source_window
		state.working_array, state.storage, state.executor = buffer, context.storage, context.executor
		result = context.executor.run_stage(state, stage)
		np.testing.assert_array_equal(np.asarray(result.working_array), expected)
		assert not any(key.startswith("_beam_band_shift") for key in state.artifacts)


def test_invalid_magnification_fails_with_projection_identity(tmp_path):
	data, _transmission, scan, ref = _fixture(tmp_path)
	bundle = CalibrationBundle.open(ref.manifest_path)
	schedule_path = ref.root / bundle.component("beam_schedule").payload.path
	schedule = np.load(schedule_path)
	schedule[3, 1] = 0
	np.save(schedule_path, schedule)
	state = _state(data, scan, ref)
	with pytest.raises(ValueError, match="projection 3"):
		BeamBandShiftNormalizeStage().run(state)
	_assert_only_calibration_run_artifacts(state.artifacts)
