"""Numerical and lifecycle contracts for changes of streaming direction."""

import h5py
import json
import numpy as np
import pytest
import tifffile as tf

from lftomo.pipeline import WindowConfig, WindowPlanError, resolve_streaming_segments
from lftomo.pipeline.stages import (
	BronnikovAidedCorrectionFilterStage, PaganinFilterStage, create_stage,
)
from lftomo.runner import load_recon, load_scan, run_reconstruction
from lftomo.util.shapes import Y
from tests.fixtures.tier1 import flat_dark_frames, projection_stack, shepp_logan
from tests.pipeline.test_streaming import _prefer_theta, _write_yaml


@pytest.fixture
def directional_scan(tmp_path):
	pytest.importorskip("tomopy")
	size, theta = 16, 13
	flats, darks = flat_dark_frames(size=size, n_flats=2, gain=10000, dark_level=20)
	# Form detector counts from positive transmission and measured-field units.
	# The existing phantom varies in Y, X and angle, exposing misplaced chunks.
	transmission = np.exp(-0.7 * projection_stack(size=size, n_projections=theta))
	projections = darks[0] + transmission * (flats[0] - darks[0])
	# TomoPy 1.15.3 gridrec reads past its correction table at power-of-two
	# output widths. Keep the same phantom and physical center while excluding
	# its last detector column, so these checks isolate streaming behavior.
	columns = size - 1
	projections, flats, darks = (
		values[..., :columns] for values in (projections, flats, darks)
	)
	data_path = tmp_path / "scan.h5"
	with h5py.File(data_path, "w") as handle:
		handle.create_dataset("exchange/data", data=np.rint(projections).astype(np.uint16))
		handle.create_dataset("exchange/data_white", data=flats)
		handle.create_dataset("exchange/data_dark", data=darks)
	scan_path = tmp_path / "scan.yaml"
	_write_yaml(scan_path, {
		"energy_keV": 20, "pixel_size_um": 1, "ssd_cm": 10,
		"n_projections": theta, "degrees_per_fov": 180,
		"detector": {"pixel_size_um": 1, "rows": size, "columns": columns},
		"acquisition": {"n_projections": theta, "rotation_end_deg": 180},
		"projections": {
			"format": "hdf5_dxchange", "path": str(data_path),
			"data_path": "exchange/data", "white_path": "exchange/data_white",
			"dark_path": "exchange/data_dark",
		},
	})
	return scan_path


def _pipeline(tmp_path, phase="slope", *, read_params=None, before_phase=(), after_phase=(), process_workers=1):
	if phase == "slope":
		phase_stage = {
			"kind": "phase", "algorithm": "paganin",
			"params": {"slope": 1e-10, "fft_pad": True},
		}
	elif phase == "bac":
		phase_stage = {
			"kind": "phase", "algorithm": "bac",
			"params": {"alpha": 2.0, "gamma": 1.25, "device": "cpu"},
		}
	else:
		phase_stage = {"kind": "phase", "algorithm": "negative_log"}
	path = tmp_path / "pipeline.yaml"
	_write_yaml(path, {"process_workers": process_workers, "pipeline": [
		{"kind": "read", "algorithm": "hdf5_dxchange", "params": {
			"order": "projection", "calibration_policy": "required", **(read_params or {}),
		}},
		{"kind": "normalize", "algorithm": "weighted"},
		*before_phase,
		phase_stage,
		*after_phase,
		{"kind": "stripe", "algorithm": "vo_sort", "params": {"size": 3}},
		{"kind": "recon", "algorithm": "gridrec", "params": {
			"center": 8.0, "ncore": 1,
		}},
		{"kind": "write", "algorithm": "tiff_slices", "params": {
			"naming_template": "slice_{slice:03d}.tif",
		}},
	]})
	return path


def _run(pipeline, scan, output, config):
	run_reconstruction(pipeline, scan, output, window_config=config)
	paths = sorted(output.glob("slice_*.tif"))
	return [path.name for path in paths], np.stack([tf.memmap(path, mode="r") for path in paths])


def _assert_same_reconstruction(actual, expected, rows):
	assert actual[0] == expected[0] == [f"slice_{row:03d}.tif" for row in rows]
	assert np.isfinite(actual[1]).all()
	assert np.ptp(expected[1]) > 0
	np.testing.assert_allclose(actual[1], expected[1], rtol=1e-6, atol=1e-6)


@pytest.mark.system
@pytest.mark.parametrize("phase", ["slope", "bac"])
def test_phase_direction_changes_match_whole_reconstruction(tmp_path, directional_scan, phase, monkeypatch):
	_prefer_theta(monkeypatch,
		PaganinFilterStage if phase == "slope" else BronnikovAidedCorrectionFilterStage,
	)
	if phase == "bac":
		pytest.importorskip("hotopy.holo")
	pipeline = _pipeline(tmp_path, phase)
	whole = _run(pipeline, directional_scan, tmp_path / "whole", WindowConfig())
	windowed = _run(
		pipeline, directional_scan, tmp_path / "windowed", WindowConfig(rows=6, theta=4),
	)

	_assert_same_reconstruction(windowed, whole, range(16))


@pytest.mark.parametrize("phase", ["slope", "bac"])
def test_phase_with_rows_defaults_to_one_y_sweep(tmp_path, directional_scan, phase):
	recon, _ = load_recon(_pipeline(tmp_path, phase))
	scan, _ = load_scan(directional_scan)
	stages = [create_stage(config) for config in recon.pipeline]
	segment, = resolve_streaming_segments(stages, scan, WindowConfig(rows=6))
	assert (segment.start, segment.stop, segment.axis) == (0, len(stages), "Y")
	assert segment.dataset.step == Y(6)
	assert len(tuple(segment.dataset)) == 3


@pytest.mark.system
@pytest.mark.parametrize("phase", ["slope", "bac"])
def test_explicit_theta_phase_matches_whole_reconstruction(tmp_path, directional_scan, phase):
	if phase == "bac":
		pytest.importorskip("hotopy.holo")
	pipeline = _pipeline(tmp_path, phase)
	whole = _run(pipeline, directional_scan, tmp_path / "whole", WindowConfig())
	windowed = _run(
		pipeline, directional_scan, tmp_path / "theta",
		WindowConfig(rows=6, theta=4, axis="Theta"),
	)

	_assert_same_reconstruction(windowed, whole, range(16))


@pytest.mark.system
def test_zinger_then_actual_bac_matches_whole_and_theta(tmp_path, directional_scan):
	pytest.importorskip("hotopy.holo")
	import yaml

	scan = yaml.safe_load(directional_scan.read_text())
	with h5py.File(scan["projections"]["path"], "r+") as handle:
		# Include physical detector corners, interior rows, and
		# projections on each side of a Theta-chunk boundary.
		for index in [(3, 5, 0), (4, 10, 14), (8, 7, 6), (12, 0, 0), (0, 15, 14)]:
			handle["exchange/data"][index] = 65000
	zinger = [{"kind": "filter", "algorithm": "zinger"}]
	pipeline = _pipeline(tmp_path, "bac", before_phase=zinger)
	full = _run(pipeline, directional_scan, tmp_path / "full", WindowConfig())
	assert np.isfinite(full[1]).all()
	pipeline = _pipeline(tmp_path, "bac", before_phase=zinger, process_workers=2)
	output = tmp_path / "theta"
	actual = _run(pipeline, directional_scan, output, WindowConfig(rows=4, theta=4, axis="Theta"))
	_assert_same_reconstruction(actual, full, range(16))
	qc = json.loads((output / "bac_qc.json").read_text())
	assert qc["complete"] is True
	counts = [item for window in qc["windows"] for item in window["projections"]]
	assert [item["projection_index"] for item in counts] == list(range(13))
	assert all(item["nonfinite_count"] == 0 for item in counts)


@pytest.mark.system
def test_zinger_reads_real_neighbors_at_y_chunk_and_roi_boundaries(tmp_path, directional_scan, monkeypatch):
	import yaml

	tomopy = pytest.importorskip("tomopy")
	captured = []
	original_recon = tomopy.recon
	def capture_filter_output(data, angles, **kwargs):
		values = data if kwargs["sinogram_order"] else data.transpose(1, 0, 2)
		captured.append(values.copy())
		return original_recon(data, angles, **kwargs)
	monkeypatch.setattr(tomopy, "recon", capture_filter_output)
	scan = yaml.safe_load(directional_scan.read_text())
	with h5py.File(scan["projections"]["path"], "r+") as handle:
		white = handle["exchange/data_white"][0]
		dark = handle["exchange/data_dark"][0]
		transmission = np.array([
			[0.2, 0.2, 0.2], [0.2, 3.0, 0.2], [1.0, 1.0, 1.0],
		], dtype=np.float32)
		patch = np.rint(dark[4:7, 6:9] + transmission * (white[4:7, 6:9] - dark[4:7, 6:9]))
		handle["exchange/data"][:, 4:7, 6:9] = patch[None]
	# At detector row 5, the central zinger's true median is 0.2. Treating
	# that ROI boundary as a detector edge would repeat row 5 and yield 1.0.
	results = []
	projection_inputs = []
	for label, selection, config in (
		("full", {}, WindowConfig()),
		("y-chunks", {}, WindowConfig(rows=5)),
		("roi-y-chunks", {"y_start": 5, "y_stop": 11}, WindowConfig(rows=3)),
	):
		pipeline = _pipeline(
			tmp_path, "negative_log", read_params=selection,
			before_phase=[{"kind": "filter", "algorithm": "zinger"}],
		)
		document = yaml.safe_load(pipeline.read_text())
		# Observe the local-filter result without a later stripe filter that
		# could suppress this deliberately angle-persistent boundary feature.
		document["pipeline"] = [stage for stage in document["pipeline"] if stage["kind"] != "stripe"]
		_write_yaml(pipeline, document)
		captured.clear()
		results.append(_run(pipeline, directional_scan, tmp_path / label, config))
		projection_inputs.append(np.concatenate(captured, axis=0))
	# Compare the local-filter result exactly at the reconstruction boundary.
	# Legacy gridrec results can differ slightly across batch boundaries
	# even when those projection inputs are identical.
	assert np.ptp(projection_inputs[0]) > 0
	assert np.isfinite(results[0][1]).all()
	for index, rows in ((1, range(16)), (2, range(5, 11))):
		assert results[index][0] == results[0][0][rows.start:rows.stop] == [
			f"slice_{row:03d}.tif" for row in rows
		]
		assert np.isfinite(results[index][1]).all()
		np.testing.assert_array_equal(
			projection_inputs[index], projection_inputs[0][rows.start:rows.stop],
		)


@pytest.mark.system
def test_bac_nonfinite_runner_failure_persists_qc_before_reconstruction(tmp_path, directional_scan, monkeypatch):
	_prefer_theta(monkeypatch, BronnikovAidedCorrectionFilterStage)
	import yaml
	from lftomo.pipeline.stages.phase import BACNonFiniteError

	scan = yaml.safe_load(directional_scan.read_text())
	with h5py.File(scan["projections"]["path"], "r+") as handle:
		values = handle["exchange/data"][...].astype(np.float32)
		values[2, 4, 5] = np.nan
		del handle["exchange/data"]
		handle.create_dataset("exchange/data", data=values)
	pipeline = _pipeline(tmp_path, "bac")
	document = yaml.safe_load(pipeline.read_text())
	document["pipeline"][2] = {
		"kind": "phase", "algorithm": "bac_correction", "params": {"alpha": 1.6, "gamma": 1.2},
	}
	document["pipeline"].insert(3, {"kind": "phase", "algorithm": "negative_log"})
	_write_yaml(pipeline, document)
	output = tmp_path / "failed"
	with pytest.raises(BACNonFiniteError, match="projection 2"):
		_run(pipeline, directional_scan, output, WindowConfig(rows=3, theta=4))
	qc = json.loads((output / "bac_qc.json").read_text())
	assert qc["complete"] is False
	counts = qc["windows"][0]["projections"]
	assert [item["projection_index"] for item in counts] == [0, 1, 2, 3]
	assert [item["nonfinite_count"] for item in counts] == [0, 0, 16 * 15, 0]
	assert list(output.glob("slice_*.tif")) == []


@pytest.mark.system
def test_x_windows_match_whole_pointwise_phase_reconstruction(tmp_path, directional_scan):
	pipeline = _pipeline(tmp_path, "negative_log")
	whole = _run(pipeline, directional_scan, tmp_path / "whole", WindowConfig())
	windowed = _run(
		pipeline, directional_scan, tmp_path / "windowed",
		WindowConfig(rows=6, columns=6, axis="X"),
	)

	_assert_same_reconstruction(windowed, whole, range(16))


@pytest.mark.system
def test_direction_changes_preserve_strided_angles_and_selected_row_offsets(tmp_path, directional_scan, monkeypatch):
	_prefer_theta(monkeypatch, PaganinFilterStage)
	pipeline = _pipeline(tmp_path, read_params={
		"y_start": 2, "y_stop": 11, "theta_start": 1, "theta_stop": 12, "theta_stride": 2,
	})
	whole = _run(pipeline, directional_scan, tmp_path / "whole", WindowConfig())
	windowed = _run(
		pipeline, directional_scan, tmp_path / "windowed", WindowConfig(rows=4, theta=4),
	)

	_assert_same_reconstruction(windowed, whole, range(2, 11))


@pytest.mark.system
@pytest.mark.parametrize("affine", [False, True])
@pytest.mark.parametrize("rows, columns, y_start, y_stop, slope", [
	(192, 96, 48, 144, 1e-9),
	(96, 31, 32, 64, 1e-12),
])
def test_phase_row_roi_uses_detector_context_in_whole_and_theta_runs(
	tmp_path, monkeypatch, affine, rows, columns, y_start, y_stop, slope,
):
	"""A requested row interval is an output ROI, not a new detector edge."""
	_prefer_theta(monkeypatch, PaganinFilterStage)
	tomopy = pytest.importorskip("tomopy")
	theta_count = 7
	y = np.linspace(-1, 1, rows, dtype=np.float32)[:, None, None]
	volume = (0.4 + 0.5 * np.exp(-((y - 0.35) / 0.2) ** 2)) * shepp_logan(columns)
	angles = np.linspace(0, np.pi, theta_count, dtype=np.float32)
	line_integrals = tomopy.project(volume, angles, pad=False, emission=True, ncore=1)
	transmission = np.exp(-0.04 * line_integrals)
	flat = 10000 * np.linspace(0.9, 1.1, rows, dtype=np.float32)[:, None] * np.ones((1, columns))
	dark = np.full((rows, columns), 20, dtype=np.float32)
	counts = np.rint(dark + transmission * (flat - dark)).astype(np.uint16)
	data_path = tmp_path / "roi.h5"
	with h5py.File(data_path, "w") as handle:
		handle.create_dataset("exchange/data", data=counts)
		handle.create_dataset("exchange/data_white", data=np.stack([flat, flat]))
		handle.create_dataset("exchange/data_dark", data=np.stack([dark, dark]))
	scan_path = tmp_path / "roi-scan.yaml"
	_write_yaml(scan_path, {
		"energy_keV": 20, "pixel_size_um": 1, "ssd_cm": 10,
		"n_projections": theta_count, "degrees_per_fov": 180,
		"detector": {"pixel_size_um": 1, "rows": rows, "columns": columns},
		"acquisition": {"n_projections": theta_count, "rotation_end_deg": 180},
		"projections": {"format": "hdf5_dxchange", "path": str(data_path)},
	})
	phase_params = {"slope": slope, "fft_pad": True}
	if affine:
		envelope = 40e-6 * (
			1 + 0.15 * np.cos(np.linspace(-np.pi, np.pi, rows))[:, None]
			+ 0.1 * np.sin(np.linspace(-np.pi, np.pi, columns))[None, :]
		)
		phase_params.update(material_alpha=5e-8, envelope_m=envelope.tolist())
	captured = []
	original_recon = tomopy.recon
	def capture_phase_input(data, angles, **kwargs):
		values = data if kwargs["sinogram_order"] else data.transpose(1, 0, 2)
		captured.append(values.copy())
		return original_recon(data, angles, **kwargs)
	monkeypatch.setattr(tomopy, "recon", capture_phase_input)
	results = []
	for name, selection, config in (
		("full", {}, WindowConfig()),
		("roi-whole", {"y_start": y_start, "y_stop": y_stop}, WindowConfig()),
		("roi-theta", {"y_start": y_start, "y_stop": y_stop}, WindowConfig(
			rows=4, theta=3, intermediate_root=tmp_path / "intermediates",
		)),
	):
		pipeline = tmp_path / f"{name}.yaml"
		_write_yaml(pipeline, {"process_workers": 1, "pipeline": [
			{"kind": "read", "algorithm": "hdf5_dxchange", "params": selection},
			{"kind": "normalize", "algorithm": "weighted"},
			{"kind": "phase", "algorithm": "paganin", "params": phase_params},
			{"kind": "recon", "algorithm": "gridrec", "params": {"center": columns / 2, "ncore": 1}},
			{"kind": "write", "algorithm": "tiff_slices", "params": {
				"naming_template": "slice_{slice:03d}.tif",
			}},
		]})
		captured.clear()
		_run(pipeline, scan_path, tmp_path / name, config)
		results.append(np.concatenate(captured, axis=0))
	assert np.ptp(results[0][y_start:y_stop]) > 0.01
	if slope == 1e-9:
		# Compare every pixel when the two runs use the same detector context.
		np.testing.assert_allclose(results[1], results[2], rtol=1e-6, atol=1e-6)
		interior = np.s_[33:-33, :, 33:-33]
	else:
		# Keep the same ten central rows for the full-detector comparison.
		interior = np.s_[11:21, :, :]
	expected = results[0][y_start:y_stop][interior]
	assert expected.size > 0
	# At the weak slope, 4L gives only two context rows per side.
	atol = 2e-5 if slope == 1e-12 else 1e-6
	for result in results[1:]:
		np.testing.assert_allclose(
			result[interior], expected, rtol=1e-6, atol=atol,
		)


@pytest.mark.system
def test_downstream_bilateral_completes_after_direction_change(tmp_path, directional_scan, monkeypatch):
	_prefer_theta(monkeypatch, PaganinFilterStage)
	pipeline = _pipeline(
		tmp_path,
		after_phase=[{"kind": "filter", "algorithm": "bilateral", "params": {"diameter": 5}}],
	)
	whole = _run(pipeline, directional_scan, tmp_path / "whole", WindowConfig())
	windowed = _run(
		pipeline, directional_scan, tmp_path / "windowed", WindowConfig(rows=4, theta=4),
	)

	# The physical-only handoff regenerates context; its edge difference is accepted.
	assert windowed[0] == whole[0] == [f"slice_{row:03d}.tif" for row in range(16)]
	assert windowed[1].shape == whole[1].shape
	assert np.isfinite(windowed[1]).all() and np.isfinite(whole[1]).all()


@pytest.mark.system
def test_automatic_center_replay_reloads_processed_phase_input(tmp_path, directional_scan, monkeypatch):
	_prefer_theta(monkeypatch, PaganinFilterStage)
	monkeypatch.setattr("tomopy.find_center_pc", lambda *_args, **_kwargs: 8.0)
	pipeline = _pipeline(
		tmp_path, after_phase=[{"kind": "center", "algorithm": "pc"}],
	)
	whole = _run(pipeline, directional_scan, tmp_path / "whole", WindowConfig())
	windowed = _run(
		pipeline, directional_scan, tmp_path / "windowed", WindowConfig(rows=6, theta=4),
	)

	_assert_same_reconstruction(windowed, whole, range(16))


def test_direction_boundary_rejects_geometry_that_changes_after_first_theta_window(
	tmp_path, directional_scan, monkeypatch,
):
	import lftomo.runner as runner_module

	pipeline = _pipeline(tmp_path, "negative_log", after_phase=[{
		"kind": "helical_correct", "algorithm": "index_remap",
		"params": {"pitch_px_per_projection": 0.1, "crop_valid": True},
	}])
	def unexpected_manager(_context):
		raise AssertionError("invalid geometry reached storage allocation")
	monkeypatch.setattr(runner_module.PipelineRunContext, "__enter__", unexpected_manager)
	with pytest.raises(WindowPlanError, match="changes the materialized shape"):
		run_reconstruction(
			pipeline, directional_scan, window_config=WindowConfig(rows=4, theta=1),
		)


@pytest.mark.system
def test_intermediates_clean_up_by_default_and_retained_runs_start_fresh(tmp_path, directional_scan, monkeypatch):
	_prefer_theta(monkeypatch, PaganinFilterStage)
	pipeline = _pipeline(tmp_path)
	intermediate_root = tmp_path / "intermediates"
	clean = _run(
		pipeline, directional_scan, tmp_path / "clean",
		WindowConfig(rows=6, theta=4, intermediate_root=intermediate_root),
	)
	assert not list(intermediate_root.iterdir())
	retained_config = WindowConfig(
		rows=6, theta=4, intermediate_root=intermediate_root, retain_intermediates=True,
	)
	retained = _run(pipeline, directional_scan, tmp_path / "retained", retained_config)
	first_directories = set(intermediate_root.iterdir())
	assert first_directories
	retained_arrays = list(intermediate_root.rglob("*.npy"))
	assert retained_arrays
	_assert_same_reconstruction(retained, clean, range(16))
	# Retention is inspectable output, not an implicit restart input. Poison the
	# previous run's arrays so any stale reuse corrupts the next reconstruction.
	for path in retained_arrays:
		values = np.load(path, mmap_mode="r+")
		values[...] = np.nan
		values.flush()
		del values
	rerun = _run(pipeline, directional_scan, tmp_path / "rerun", retained_config)
	assert first_directories < set(intermediate_root.iterdir())
	_assert_same_reconstruction(rerun, clean, range(16))


@pytest.mark.system
@pytest.mark.integration
@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_cuda_projection_theta_windows_match_one_theta_window(tmp_path, directional_scan, precision):
	"""Batched CUDA projection spans give each Theta window's projections the result of one window."""

	pytest.importorskip("cupy")
	from lftomo.pipeline import Backend

	pipeline = tmp_path / "pipeline.yaml"
	_write_yaml(pipeline, {"process_workers": 1, "pipeline": [
		{"kind": "read", "algorithm": "hdf5_dxchange", "params": {
			"order": "projection", "calibration_policy": "required",
		}},
		{"kind": "normalize", "algorithm": "weighted", "params": {"device": "cuda"}},
		{"kind": "filter", "algorithm": "zinger", "params": {"device": "cuda"}},
		{"kind": "phase", "algorithm": "paganin_filter", "params": {
			"alpha": 0.5, "device": "cuda", "precision": precision,
		}},
		{"kind": "phase", "algorithm": "negative_log"},
		{"kind": "stripe", "algorithm": "vo_sort", "params": {"size": 3}},
		{"kind": "recon", "algorithm": "gridrec", "params": {"center": 8.0, "ncore": 1}},
		{"kind": "write", "algorithm": "tiff_slices", "params": {"naming_template": "slice_{slice:03d}.tif"}},
	]})

	def run(output, theta):
		run_reconstruction(
			pipeline, directional_scan, output, Backend(name="numpy", supports_gpu=True),
			window_config=WindowConfig(rows=6, theta=theta, axis="Theta"),
		)
		paths = sorted(output.glob("slice_*.tif"))
		return [path.name for path in paths], np.stack([tf.memmap(path, mode="r") for path in paths])

	# All 13 projections in one Theta window, then four Theta windows.
	whole = run(tmp_path / "whole", 13)
	windowed = run(tmp_path / "windowed", 4)
	assert windowed[0] == whole[0] == [f"slice_{row:03d}.tif" for row in range(16)]
	assert np.ptp(whole[1]) > 0
	if precision == "float64":
		np.testing.assert_array_equal(windowed[1], whole[1])
	else:
		# cuFFT promises no bitwise result across batch sizes; float32
		# rounding of order-one attenuation reaches the slices through Gridrec.
		np.testing.assert_allclose(windowed[1], whole[1], rtol=1e-5, atol=1e-5 * np.abs(whole[1]).max())


def _kept_rows_against_rereading(tmp_path, scan, pipeline, config, monkeypatch):
	"""Run a Y sweep that keeps its read's rows, then the same sweep re-reading every window.

	Returns both runs' slices and the projections they handed to reconstruction.
	"""

	import lftomo.pipeline.stages.read as read_module

	tomopy = pytest.importorskip("tomopy")
	captured = []
	original_recon = tomopy.recon

	def capture(data, angles, **kwargs):
		captured.append((data if kwargs["sinogram_order"] else data.transpose(1, 0, 2)).copy())
		return original_recon(data, angles, **kwargs)

	monkeypatch.setattr(tomopy, "recon", capture)
	runs = []
	for label in ("kept", "reread"):
		with monkeypatch.context() as patch:
			if label == "reread":
				patch.setattr(read_module, "_retains_rows", lambda *args, **kwargs: False)
			captured.clear()
			result = _run(pipeline, scan, tmp_path / label, config)
			runs.append((result, np.concatenate(captured, axis=0)))
	return runs


def _assert_kept_rows_match_rereading(runs):
	(kept, kept_input), (reread, reread_input) = runs
	assert kept[0] == reread[0] == [f"slice_{row:03d}.tif" for row in range(16)]
	assert np.ptp(reread_input) > 0
	np.testing.assert_array_equal(kept_input, reread_input)
	np.testing.assert_array_equal(kept[1], reread[1])


@pytest.mark.system
@pytest.mark.parametrize("order", ["projection", "sinogram"])
@pytest.mark.parametrize("rows", [3, 4])
def test_y_sweep_keeping_read_rows_matches_rereading_each_window(tmp_path, directional_scan, monkeypatch, order, rows):
	# Paganin's padding is wider than the window, so each read keeps more rows than it moves past;
	# 16 rows in windows of 3 end with a shorter window, which reads all its rows again.
	pipeline = _pipeline(tmp_path, read_params={"order": order})
	_assert_kept_rows_match_rereading(_kept_rows_against_rereading(
		tmp_path, directional_scan, pipeline, WindowConfig(rows=rows), monkeypatch,
	))


@pytest.mark.system
def test_kept_rows_carry_their_raw_noise(tmp_path, directional_scan, monkeypatch):
	pipeline = _pipeline(tmp_path, read_params={"noise": {"seed": 7}})
	_assert_kept_rows_match_rereading(_kept_rows_against_rereading(
		tmp_path, directional_scan, pipeline, WindowConfig(rows=4), monkeypatch,
	))


@pytest.mark.system
def test_tiff_y_sweep_keeping_read_rows_matches_rereading_each_window(tmp_path, directional_scan, monkeypatch):
	import yaml

	scan = yaml.safe_load(directional_scan.read_text())
	stack = tmp_path / "projections"
	stack.mkdir()
	with h5py.File(scan["projections"]["path"], "r") as handle:
		for index, projection in enumerate(handle["exchange/data"][...]):
			tf.imwrite(stack / f"proj_{index:05d}.tif", projection)
		white, dark = handle["exchange/data_white"][...], handle["exchange/data_dark"][...]
	fields = []
	for name, values in (("pre_gain", white[0]), ("post_gain", white[1]), ("pre_dark", dark[0]), ("post_dark", dark[1])):
		fields.append(str(tmp_path / f"{name}.tif"))
		tf.imwrite(fields[-1], values.astype(np.float32))
	scan["projections"] = {"format": "tiff_stack", "path": str(stack), "pattern": "proj_*.tif"}
	scan["metadata"] = {"flat_fields": fields}
	tiff_scan = tmp_path / "tiff_scan.yaml"
	_write_yaml(tiff_scan, scan)
	pipeline = _pipeline(tmp_path)
	document = yaml.safe_load(pipeline.read_text())
	document["pipeline"][0] = {"kind": "read", "algorithm": "tiff_stack", "params": {"order": "projection"}}
	_write_yaml(pipeline, document)
	_assert_kept_rows_match_rereading(_kept_rows_against_rereading(
		tmp_path, tiff_scan, pipeline, WindowConfig(rows=3), monkeypatch,
	))


@pytest.mark.system
def test_y_windows_sharing_no_rows_keep_only_the_prepass_rows(tmp_path, directional_scan, monkeypatch):
	# No Stage pads rows, so consecutive 3-row windows share none and each window reads all its rows.
	# The automatic center's prepass still keeps the sweep's rows: the main read takes every row the
	# prepass read, and the next window's read finds none of the kept rows and reads in full.
	import yaml

	tomopy = pytest.importorskip("tomopy")
	monkeypatch.setattr(tomopy, "find_center_pc", lambda *args, **kwargs: 7.0)
	pipeline = _pipeline(tmp_path, "negative_log")
	document = yaml.safe_load(pipeline.read_text())
	recon = next(index for index, stage in enumerate(document["pipeline"]) if stage["kind"] == "recon")
	document["pipeline"][recon]["params"].pop("center")
	document["pipeline"].insert(recon, {"kind": "center", "algorithm": "pc"})
	_write_yaml(pipeline, document)
	_assert_kept_rows_match_rereading(_kept_rows_against_rereading(
		tmp_path, directional_scan, pipeline, WindowConfig(rows=3), monkeypatch,
	))


def _cuda_handoff_stages(order):
	return [
		{"kind": "read", "algorithm": "hdf5_dxchange", "params": {
			"order": order, "calibration_policy": "required",
		}},
		{"kind": "normalize", "algorithm": "weighted", "params": {"device": "cuda"}},
		{"kind": "filter", "algorithm": "zinger", "params": {"device": "cuda"}},
		{"kind": "phase", "algorithm": "paganin_filter", "params": {"alpha": 0.5, "device": "cuda"}},
		{"kind": "phase", "algorithm": "negative_log"},
		{"kind": "stripe", "algorithm": "vo_sort", "params": {"size": 3, "device": "cuda"}},
		{"kind": "center", "algorithm": "manual", "params": {"value_px": 7.5, "tilt": 0.01}},
		{"kind": "recon", "algorithm": "gridrec_cuda", "params": {"circle_mask": False, "lateral_pad": 4}},
		{"kind": "write", "algorithm": "tiff_slices", "params": {"naming_template": "slice_{slice:03d}.tif"}},
	]


@pytest.mark.system
@pytest.mark.integration
@pytest.mark.parametrize("order", ["projection", "sinogram"])
def test_y_windows_hand_cuda_projection_rows_to_the_sinogram_span_on_the_device(tmp_path, directional_scan, monkeypatch, order):
	"""The CUDA sinogram span reads the projection span's rows on the device: same slices, no round trip."""

	pytest.importorskip("cupy")
	pytest.importorskip("gridrec_gpu")
	from lftomo.pipeline import Backend, execution
	from lftomo.pipeline.planning import ExecutionKind
	from lftomo.storage import CudaBuffer

	pipeline = tmp_path / "pipeline.yaml"
	stages = _cuda_handoff_stages(order)
	fused = execution.run_cuda_sinogram_segment
	inputs = []

	def observe_input(state, *args, **kwargs):
		buffer = state.working_array
		inputs.append(buffer)
		if isinstance(buffer, CudaBuffer):
			with pytest.raises(TypeError, match="explicit device-to-host transfer"):
				np.asarray(buffer)
			assert buffer.shape == state.source_window.internal.shape.to(state.layout)
			assert all(not isinstance(value, CudaBuffer) for value in state.artifacts.values())
		else:
			region = state.source_window.internal
			index = state.layout.point_index(Y=region.axis_slice("Y"), X=region.axis_slice("X"))
			assert np.isfinite(np.asarray(buffer)[index]).all()
		return fused(state, *args, **kwargs)

	monkeypatch.setattr(execution, "run_cuda_sinogram_segment", observe_input)

	def run(output):
		_write_yaml(pipeline, {"process_workers": 1, "pipeline": stages})
		events = []
		result, = run_reconstruction(
			pipeline, directional_scan, output, Backend(name="numpy", supports_gpu=True),
			execution_observer=events.append, window_config=WindowConfig(rows=4),
		)
		artifacts = result.artifacts
		assert artifacts["measured_shared_memory_bytes"] <= artifacts["shared_memory_check"]["total"]
		normalized = [event for event in artifacts["allocation_events"] if event["role"] == "normalized"]
		assert sum(event["action"] == "retire" for event in normalized) == 4
		if isinstance(inputs[0], CudaBuffer):
			# Every planned host output is reusable before the next projection window.
			assert [event["action"] for event in normalized] == ["allocate", "retire"] + ["alias", "retire"] * 3
			assert len({event["name"] for event in normalized}) == 1
		transfers = {kind: [] for kind in (ExecutionKind.CUDA_PROJECTION, ExecutionKind.CUDA_SINOGRAM)}
		for event in events:
			if event.phase.value == "completed" and event.span.kind in transfers:
				transfers[event.span.kind].append({o.metric: o.value for o in event.resource_observations})
		paths = sorted(output.glob("slice_*.tif"))
		return [path.name for path in paths], np.stack([tf.imread(path) for path in paths]), transfers

	names, resident, handed = run(tmp_path / "resident")
	assert len(inputs) == 4 and all(isinstance(buffer, CudaBuffer) for buffer in inputs)
	assert all(buffer.array() is None for buffer in inputs)
	inputs.clear()
	# A manual center before the stripes ends the projection prefix on the host.
	# It uses only the scan coordinates, so the reconstruction is the same.
	stages.insert(5, stages.pop(6))
	host_names, through_host, copied = run(tmp_path / "host")
	assert len(inputs) == 4 and all(not isinstance(buffer, CudaBuffer) for buffer in inputs)
	assert names == host_names == [f"slice_{row:03d}.tif" for row in range(16)]
	assert np.ptp(resident) > 0
	np.testing.assert_array_equal(resident, through_host)
	# Four windows: the projection span downloads nothing and the sinogram span uploads nothing.
	assert len(handed[ExecutionKind.CUDA_PROJECTION]) == len(handed[ExecutionKind.CUDA_SINOGRAM]) == 4
	assert all(item["device_to_host"] == 0 for item in handed[ExecutionKind.CUDA_PROJECTION])
	assert all(item["host_to_device"] == 0 for item in handed[ExecutionKind.CUDA_SINOGRAM])
	assert all(item["device_to_host"] > 0 for item in copied[ExecutionKind.CUDA_PROJECTION])
	assert all(item["host_to_device"] > 0 for item in copied[ExecutionKind.CUDA_SINOGRAM])


@pytest.mark.system
@pytest.mark.integration
def test_cuda_handoff_releases_the_window_on_stripe_failure(tmp_path, directional_scan, monkeypatch):
	pytest.importorskip("cupy")
	pytest.importorskip("gridrec_gpu")
	from lftomo.pipeline import Backend
	from lftomo.pipeline.stages.stripe import VoSortStripeStage

	pipeline = tmp_path / "pipeline.yaml"
	_write_yaml(pipeline, {"process_workers": 1, "pipeline": _cuda_handoff_stages("projection")})
	inputs = []

	def fail(self, row, state):
		inputs.append(state.working_array)
		raise RuntimeError("injected stripe failure")

	monkeypatch.setattr(VoSortStripeStage, "run_sinogram", fail)
	with pytest.raises(RuntimeError, match="injected stripe failure"):
		run_reconstruction(
			pipeline, directional_scan, tmp_path / "failed", Backend(name="numpy", supports_gpu=True),
			window_config=WindowConfig(rows=4),
		)
	assert len(inputs) == 1 and inputs[0].array() is None
