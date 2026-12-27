import mmap
import os

import h5py
import numpy as np
import pytest

from lftomo.config import (
	Acquisition,
	Detector,
	ExplicitAngleSource,
	HDF5AngleSource,
	HDF5DxchangeProjections,
	Recon,
	Scan,
	StageConfig,
)
from lftomo.pipeline import (
	NumpyBackend, Pipeline, PipelineRunContext, PipelineState, WindowConfig,
	resolve_streaming_plan,
)
from lftomo.pipeline import validate_pipeline
from lftomo.storage import LocalArray
from lftomo.pipeline.stages import BilateralFilterStage, STAGE_REGISTRY, create_stage
from lftomo.util.mem import SharedNPArray
from lftomo.util.shapes import ProjOrder, SinoOrder, Y


def _state(path, count, size, config, *, acquisition=None):
	scan = Scan(
		energy_keV=20,
		pixel_size_um=1.0,
		n_projections=count,
		degrees_per_fov=180,
		detector=Detector(pixel_size_um=1.0, rows=size, columns=size),
		acquisition=acquisition or Acquisition(n_projections=count, rotation_end_deg=180),
		projections=HDF5DxchangeProjections(format="hdf5_dxchange", path=path),
	)
	dataset = resolve_streaming_plan([create_stage(config)], scan)
	return PipelineState(
		working_array=np.empty(0), scan=scan,
		recon=Recon(pipeline=[config]),
		dataset=dataset, source_window=next(iter(dataset)),
	)


def _write(path, data, calibration=True, **dataset_kwargs):
	with h5py.File(path, "w") as handle:
		handle.create_dataset("exchange/data", data=data, **dataset_kwargs)
		if calibration:
			handle.create_dataset("exchange/data_white", data=np.full((2, *data.shape[1:]), 8))
			handle.create_dataset("exchange/data_dark", data=np.full((2, *data.shape[1:]), 1))


def _run(state, *stages):
	with PipelineRunContext() as context:
		state.storage = context.storage
		result = Pipeline(list(stages), backend=NumpyBackend()).run(state)
		assert isinstance(result.working_array, SharedNPArray)
		return result.with_array(
			LocalArray(np.asarray(result.working_array).copy(), result.working_array.shape),
		)


@pytest.mark.skipif(not hasattr(os, "posix_fadvise"), reason="requires file-range advice")
def test_y_sweep_prefetches_only_the_following_physical_strip(tmp_path, monkeypatch):
	from lftomo.pipeline.stages.read import _KEPT_ROWS
	from lftomo.util import io

	size = 512
	data = np.arange(5 * size * size, dtype=np.uint16).reshape(5, size, size)
	path = tmp_path / "scan.h5"
	_write(path, data)
	config = StageConfig(kind="read", algorithm="hdf5_dxchange", params={
		"theta_start": 1, "theta_stride": 2, "y_stop": 129,
	})
	stage = create_stage(config)
	state = _state(path, 5, size, config)
	state.dataset = resolve_streaming_plan(
		[stage, BilateralFilterStage(diameter=17)], state.scan, WindowConfig(rows=64),
	)
	state.artifacts[_KEPT_ROWS] = None
	with h5py.File(path) as handle:
		offset = handle["exchange/data"].id.get_offset()
	reads, advice = [], []
	direct = h5py.Dataset.read_direct

	def observe(dataset, target, source_sel, dest_sel):
		reads.append((source_sel[1], dataset.file.id.get_access_plist().get_sieve_buf_size()))
		return direct(dataset, target, source_sel, dest_sel)

	def advise(source, runs, flag, *, background=False):
		assert source == path
		if runs:
			advice.append((flag, runs, background))

	monkeypatch.setattr(h5py.Dataset, "read_direct", observe)
	monkeypatch.setattr(io, "advise_runs", advise)
	windows = list(state.dataset)
	with PipelineRunContext() as context:
		state.storage = context.storage
		for window, following in zip(windows, windows[1:] + [None]):
			state.source_window = window
			stage._following = following
			result = stage.run(state)
			np.testing.assert_array_equal(
				np.asarray(result.working_array)[window.internal.index], data[window.index],
			)
			state.artifacts = result.artifacts
			context.storage.retire(result.working_array)
	# A clipped first halo, sixteen retained rows, then a shorter final
	# window whose layout requires its entire strip to be read again.
	row = data.strides[1]
	assert reads == [(slice(0, 72, 1), 72 * row), (slice(72, 136, 1), 80 * row),
		(slice(120, 137, 1), 17 * row)]
	assert [flag for flag, _, _ in advice] == ["dontneed", "willneed"] * 2 + ["dontneed"]
	for i, (first, height) in enumerate(((72, 80), (120, 17))):
		_, dropped, _ = advice[2 * i]
		_, prefetched, background = advice[2 * i + 1]
		assert background
		assert prefetched == [(offset + angle * data.strides[0] + first * row, height * row)
			for angle in (1, 3)]
		for future, length in prefetched:
			assert any(start + size == future // mmap.PAGESIZE * mmap.PAGESIZE for start, size in dropped)
			assert all(start + size <= future or start >= future + length for start, size in dropped)
			if i == 1:
				# The second sieve read up to row 152. Its tail past the last
				# strip must also go, preserving the shared boundary page.
				tail = (future + length + mmap.PAGESIZE - 1) // mmap.PAGESIZE * mmap.PAGESIZE
				assert any(start == tail and start + size >= future + 32 * row for start, size in dropped)


@pytest.mark.parametrize("other_pin", [False, True])
def test_retained_read_preserves_rows_ahead_of_retired_storage(tmp_path, other_pin):
	from lftomo.pipeline.stages.read import _KEPT_ROWS

	count, size = 4, 6
	data = np.arange(count * size * size, dtype=np.uint16).reshape(count, size, size)
	path = tmp_path / "scan.h5"
	_write(path, data)
	config = StageConfig(kind="read", algorithm="hdf5_dxchange")
	stage = create_stage(config)
	state = _state(path, count, size, config)
	state.artifacts[_KEPT_ROWS] = None
	with PipelineRunContext() as context:
		state.storage = storage = context.storage
		first = stage.run(state)
		kept = first.working_array
		# A center prepass repeats the read. Another retired segment fits,
		# but only the retained one has the rows the next read needs.
		spare = storage.allocate(kept.shape, kept.dtype, role=kept.role)
		spare.array().fill(0)
		storage.retire(spare)
		storage.retire(kept)
		if other_pin:
			storage.pin(kept, owner="other")
		state.artifacts = first.artifacts
		second = stage.run(state).working_array
		if other_pin:
			assert second.name != kept.name
		else:
			assert second.name == kept.name
		np.testing.assert_array_equal(second, data)


def test_registered_hdf5_stage_reads_bounded_sinogram_without_publishing_calibration(tmp_path):
	count, size = 4, 6
	data = np.arange(count * size * size, dtype=np.uint16).reshape(count, size, size)
	path = tmp_path / "scan.h5"
	_write(path, data)
	config = StageConfig(kind="read", algorithm="hdf5_dxchange", params={
		"order": "sinogram", "theta_start": 1, "theta_stop": 3,
		"y_start": 2, "y_stop": 5,
	})

	stage = create_stage(config)
	result = _run(_state(path, count, size, config), stage)
	planned = validate_pipeline(
		[stage], result.scan, dataset=result.dataset, source_window=result.source_window,
	).steps[0].output_buffer
	assert planned.shape == result.working_array.shape
	assert planned.dtype == result.working_array.dtype

	assert "read.hdf5_dxchange" in STAGE_REGISTRY
	assert stage.contract.produces is SinoOrder
	np.testing.assert_array_equal(result.working_array, np.transpose(data[1:3, 2:5, :], (1, 0, 2)))
	assert "white_fields" not in result.artifacts
	assert "dark_fields" not in result.artifacts
	assert result.artifacts["hdf5_read_strategy"] == "bounded_scratch"
	assert result.dataset.physical_shape == ProjOrder(Theta=count, Y=size, X=size)
	assert result.source_window.pos == ProjOrder(Theta=1, Y=2, X=0)
	assert result.source_window.shape == ProjOrder(Theta=2, Y=3, X=size)
	assert result.layout is SinoOrder


@pytest.mark.system
@pytest.mark.parametrize("order", ["projection", "sinogram"])
@pytest.mark.parametrize("compressed", [False, True])
def test_raw_noise_is_identical_across_padded_windows_and_theta_selection(tmp_path, order, compressed):
	count, size = 7, 9
	data = np.arange(count * size * size, dtype=np.uint16).reshape(count, size, size)
	path = tmp_path / "scan.h5"
	_write(path, data, **({"compression": "gzip"} if compressed else {}))
	config = StageConfig(kind="read", algorithm="hdf5_dxchange", params={"noise": {"seed": 135}})
	whole = _run(_state(path, count, size, config), create_stage(config))
	baseline = np.asarray(whole.working_array)
	selected = StageConfig(kind="read", algorithm="hdf5_dxchange", params={
		"noise": {"seed": 135}, "order": order,
		"theta_start": 1, "theta_stop": 7, "theta_stride": 2, "y_start": 0, "y_stop": 9,
	})
	stage = create_stage(selected)
	state = _state(path, count, size, selected)
	state.dataset = resolve_streaming_plan(
		[stage, BilateralFilterStage(diameter=3)], state.scan, WindowConfig(rows=3),
	)
	for window in state.dataset:
		state.source_window = window
		result = _run(state, stage)
		planned = validate_pipeline(
			[stage], state.scan, dataset=state.dataset, source_window=window,
		).steps[0].output_buffer
		assert planned.shape == result.working_array.shape
		assert planned.dtype == result.working_array.dtype
		expected = baseline[window.axis_slice("Theta")]
		for axis in ("Y", "X"):
			expected = np.take(expected, np.clip(
				np.fromiter(window.with_pad().int_iter(axis), dtype=np.intp), 0, size - 1,
			), axis=ProjOrder.axis_of(axis))
		if order == "sinogram":
			expected = expected.transpose(1, 0, 2)
		np.testing.assert_array_equal(result.working_array, expected)
		assert result.dataset is state.dataset
		assert result.source_window is window
	assert baseline.dtype == np.float32
	assert whole.dataset.dtype == data.dtype
	assert not np.array_equal(baseline, data)
	changed = config.model_copy(update={"params": {"noise": {"seed": 136}}})
	other = _run(_state(path, count, size, changed), create_stage(changed))
	assert not np.array_equal(other.working_array, baseline)


def test_raw_noise_uses_acquisition_slots_after_dropped_projections(tmp_path):
	count, size = 6, 5
	data = np.arange(count * size * size, dtype=np.uint16).reshape(count, size, size)
	full_path, dropped_path = tmp_path / "full.h5", tmp_path / "dropped.h5"
	indices = [0, 2, 3, 5]
	_write(full_path, data)
	_write(dropped_path, data[indices])
	config = StageConfig(kind="read", algorithm="hdf5_dxchange", params={"noise": {"seed": 48}})
	full = _run(_state(full_path, count, size, config), create_stage(config))
	state = _state(dropped_path, len(indices), size, config, acquisition=Acquisition(
		n_projections=count, rotation_end_deg=180,
		angle_source=ExplicitAngleSource(acquisition_indices=indices),
	))
	dropped = _run(state, create_stage(config))
	np.testing.assert_array_equal(dropped.working_array, np.asarray(full.working_array)[indices])


def test_raw_noise_matches_gain_read_variance_and_median_dark(tmp_path):
	count, size = 256, 32
	data = np.full((count, size, size), 100, dtype=np.uint16)
	data[:, :, :size // 2] = 3
	path = tmp_path / "scan.h5"
	_write(path, data)
	with h5py.File(path, "a") as handle:
		del handle["exchange/data_dark"]
		handle.create_dataset("exchange/data_dark", data=np.stack([
			np.full((size, size), value, dtype=np.uint16) for value in (0, 10, 1000)
		]))
	config = StageConfig(kind="read", algorithm="hdf5_dxchange", params={"noise": {"seed": 97}})
	result = _run(_state(path, count, size, config), create_stage(config))
	residual = np.asarray(result.working_array) - data
	for region, variance in ((residual[:, :, :16], 66), (residual[:, :, 16:], 2.05 * 90 + 66)):
		assert abs(region.mean()) < 0.03 * np.sqrt(variance)
		assert region.var() == pytest.approx(variance, rel=0.02)
		assert (region > 0).mean() == pytest.approx(0.5, abs=0.01)


@pytest.mark.parametrize("policy", ["optional", "ignore"])
def test_raw_noise_reads_dark_without_publishing_ignored_calibration(tmp_path, policy):
	data = np.full((4, 5, 5), 30, dtype=np.uint16)
	path = tmp_path / "scan.h5"
	_write(path, data, calibration=False)
	with h5py.File(path, "a") as handle:
		handle.create_dataset("exchange/data_dark", data=np.ones((2, 5, 5), dtype=np.uint16))
	config = StageConfig(kind="read", algorithm="hdf5_dxchange", params={
		"noise": {}, "calibration_policy": policy,
	})
	result = _run(_state(path, 4, 5, config), create_stage(config))
	assert "dark_fields" not in result.artifacts
	assert "white_fields" not in result.artifacts
	assert not np.array_equal(result.working_array, data)


def test_raw_noise_requires_dark_frames(tmp_path):
	path = tmp_path / "scan.h5"
	_write(path, np.ones((2, 3, 3), dtype=np.uint16), calibration=False)
	config = StageConfig(kind="read", algorithm="hdf5_dxchange", params={"noise": {}})
	with pytest.raises(ValueError, match="raw noise requires dark dataset"):
		_run(_state(path, 2, 3, config), create_stage(config))


@pytest.mark.parametrize("noise", [{"gain": -1}, {"read": -1}, {"gain": float("inf")}, {"seed": -1}, {"seed": 0.5}])
def test_raw_noise_rejects_invalid_variance_or_seed(noise):
	with pytest.raises(ValueError):
		create_stage(StageConfig(kind="read", algorithm="hdf5_dxchange", params={"noise": noise}))


def test_read_state_retains_the_planned_canonical_window(tmp_path):
	count, size = 4, 10
	data = np.arange(count * size * size, dtype=np.uint16).reshape(count, size, size)
	path = tmp_path / "scan.h5"
	_write(path, data)
	config = StageConfig(kind="read", algorithm="hdf5_dxchange", params={
		"theta_start": 3, "theta_stop": 4, "y_start": 7, "y_stop": 9,
	})
	state = _state(path, count, size, config)
	selection = create_stage(StageConfig(
		kind="read", algorithm="hdf5_dxchange", params={"y_start": 2, "y_stop": 8},
	))
	state.dataset = resolve_streaming_plan(
		[selection, BilateralFilterStage(diameter=5)], state.scan, WindowConfig(rows=4),
	)
	state.source_window = next(iter(state.dataset))
	dataset = state.dataset

	result = _run(state, create_stage(config))

	assert result.dataset is dataset
	assert result.dataset.physical_shape == ProjOrder(count, size, size)
	assert result.dataset.interval("Y") == Y.interval(2, 8)
	assert result.dataset.step == Y(4)
	assert result.source_window.pos == ProjOrder(0, 2, 0)
	assert result.source_window.shape == ProjOrder(count, 4, size)
	assert result.source_window.pad_before == ProjOrder(0, 2, 2)
	assert result.source_window.pad_after == ProjOrder(0, 2, 2)
	assert result.source_window.with_pad(["Y"]).index[1] == slice(0, 8, 1)
	assert result.source_window.internal.index[1] == slice(2, 6, 1)
	np.testing.assert_array_equal(result.working_array, np.pad(data[:, :8, :], ((0, 0), (0, 0), (2, 2)), mode="edge"))


def test_hdf5_stage_allows_absent_optional_calibration(tmp_path):
	data = np.ones((2, 3, 3), dtype=np.uint16)
	path = tmp_path / "scan.h5"
	_write(path, data, calibration=False)
	config = StageConfig(kind="read", algorithm="hdf5_dxchange")

	result = _run(_state(path, 2, 3, config), create_stage(config))

	assert "white_fields" not in result.artifacts
	assert "dark_fields" not in result.artifacts
	assert result.artifacts["hdf5_read_strategy"] == "direct"


def test_hdf5_stage_reports_missing_projection_dataset(tmp_path):
	path = tmp_path / "bad.h5"
	with h5py.File(path, "w"):
		pass
	config = StageConfig(kind="read", algorithm="hdf5_dxchange")

	with pytest.raises(ValueError, match="exchange/data.*missing"):
		_run(_state(path, 2, 3, config), create_stage(config))


def test_plan_time_probe_rejects_detector_header_mismatch(tmp_path):
	path = tmp_path / "mismatched.h5"
	_write(path, np.ones((2, 4, 4), dtype=np.uint16))
	config = StageConfig(kind="read", algorithm="hdf5_dxchange")

	with pytest.raises(ValueError, match="declares projection shape.*source header"):
		_state(path, 2, 3, config)


def test_plan_time_probe_opens_the_source_once(tmp_path, monkeypatch):
	path = tmp_path / "scan.h5"
	_write(path, np.ones((2, 3, 3), dtype=np.uint16))
	config = StageConfig(kind="read", algorithm="hdf5_dxchange")
	original_file = h5py.File
	opens = []

	def counted_file(*args, **kwargs):
		opens.append(args[0])
		return original_file(*args, **kwargs)

	monkeypatch.setattr(h5py, "File", counted_file)
	dataset = _state(path, 2, 3, config).dataset

	assert len(opens) == 1
	assert dataset.dtype == np.dtype(np.uint16)


def test_hdf5_stage_can_require_calibration(tmp_path):
	data = np.ones((2, 3, 3), dtype=np.uint16)
	path = tmp_path / "scan.h5"
	_write(path, data, calibration=False)
	config = StageConfig(
		kind="read", algorithm="hdf5_dxchange", params={"calibration_policy": "required"}
	)

	with pytest.raises(ValueError, match="data_white.*data_dark"):
		_run(_state(path, 2, 3, config), create_stage(config))


def test_hdf5_stage_reads_strided_theta_window_with_matching_angles(tmp_path):
	count, size = 6, 4
	data = np.arange(count * size * size, dtype=np.uint16).reshape(count, size, size)
	path = tmp_path / "scan.h5"
	_write(path, data)
	config = StageConfig(
		kind="read", algorithm="hdf5_dxchange",
		params={"theta_start": 1, "theta_stop": 6, "theta_stride": 2},
	)

	result = _run(_state(path, count, size, config), create_stage(config))

	np.testing.assert_array_equal(result.working_array, data[1:6:2])
	np.testing.assert_allclose(
		result.dataset.angles[result.source_window.axis_slice("Theta")],
		np.deg2rad([30, 90, 150]),
	)
	assert result.source_window.shape.Theta == 5
	assert result.working_array.shape.Theta == 3
	assert result.source_window.step == ProjOrder(Theta=2, Y=1, X=1)


def test_hdf5_stage_imports_explicit_angles_and_derives_indices(tmp_path):
	count, size = 4, 3
	data = np.ones((count, size, size), dtype=np.uint16)
	path = tmp_path / "scan.h5"
	_write(path, data)
	with h5py.File(path, "a") as handle:
		handle.create_dataset("exchange/theta", data=[0, 36, 108, 144])
	config = StageConfig(kind="read", algorithm="hdf5_dxchange")
	state = _state(path, count, size, config, acquisition=Acquisition(
		n_projections=5,
		rotation_end_deg=180,
		angle_source=HDF5AngleSource(),
	))

	result = _run(state, create_stage(config))

	np.testing.assert_allclose(np.rad2deg(result.dataset.angles), [0, 36, 108, 144])


@pytest.mark.parametrize("units", ["degrees", "radians"])
def test_hdf5_endpoint_inclusive_angles_explain_rotation_end(tmp_path, units):
	count, size = 1969, 1
	angles_degrees = np.linspace(0, 180, count)
	angles = angles_degrees if units == "degrees" else np.deg2rad(angles_degrees)
	path = tmp_path / "endpoint-inclusive.h5"
	_write(path, np.ones((count, size, size), dtype=np.uint16), calibration=False)
	with h5py.File(path, "a") as handle:
		handle.create_dataset("exchange/theta", data=angles)
	config = StageConfig(kind="read", algorithm="hdf5_dxchange")
	state = _state(path, count, size, config)
	state.scan.acquisition.angle_source = HDF5AngleSource(units=units)
	stage = create_stage(config)

	with pytest.raises(ValueError) as error:
		resolve_streaming_plan([stage], state.scan)
	message = str(error.value)
	assert f"acquisition index {count} is outside {count} planned slots" in message
	assert "last imported angle matches acquisition.rotation_end_deg=180" in message
	assert "endpoint-exclusive" in message
	assert "acquisition.rotation_end_deg=180.09146341463415" in message
	assert state.scan.acquisition.rotation_end_deg == 180

	state.scan.acquisition.rotation_end_deg = 180 + 180 / (count - 1)
	dataset = resolve_streaming_plan([stage], state.scan)
	np.testing.assert_array_equal(dataset.acquisition_indices, np.arange(count))
	np.testing.assert_array_equal(dataset.angles, np.deg2rad(angles_degrees).astype(np.float32))


def test_hdf5_stage_uses_bounded_fallback_for_chunked_compressed_source(tmp_path):
	count, size = 5, 6
	data = np.arange(count * size * size, dtype=np.uint16).reshape(count, size, size)
	path = tmp_path / "compressed.h5"
	_write(path, data, chunks=(2, 3, size), compression="gzip")
	config = StageConfig(kind="read", algorithm="hdf5_dxchange")

	result = _run(_state(path, count, size, config), create_stage(config))

	np.testing.assert_array_equal(result.working_array, data)
	assert result.artifacts["hdf5_read_strategy"] == "bounded_scratch"
