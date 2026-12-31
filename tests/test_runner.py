from pathlib import Path
from types import SimpleNamespace
import json
import os
import shutil
import tempfile
import threading

import h5py
import numpy as np
import pytest
import tifffile as tf
import yaml
from click.testing import CliRunner

from lftomo.calibration import (
	ArrayPayload,
	CalibrationBundleRef,
	CalibrationComponent,
	CalibrationCompatibilityError,
	CalibrationManifest,
	CompatibilityMetadata,
	DetectorRegion,
	ProducerInfo,
	load_manifest,
	stream_sha256,
)
from lftomo.config import Recon, Scan, StageConfig
from lftomo.pipeline.stages import (
	BronnikovAidedCorrectionFilterStage, PaganinFilterStage, create_stage,
)
from lftomo.runner import (
	_center_artifacts,
	_detector_shape,
	_read_run_record,
	load_recon,
	load_scan,
	main,
	resolve_calibration,
	resolve_scan,
	run_reconstruction,
)
from lftomo.util.window import TomoWindow
from tests.support import time_lines as _time_lines
from tests.support import prefer_theta as _prefer_theta
from tests.support import shm_preflight as _shm_preflight, peak_parts as _peak_parts, write_yaml


def test_center_prepass_retains_durable_diagnostic_outputs():
	state = type("State", (), {"artifacts": {
		"center": 4.0,
		"center_entropy": {"termination": "converged"},
		"output_files": [Path("center-diagnostics/candidate.tif")],
		"unrelated": "discarded",
	}})()

	assert _center_artifacts(state) == {
		"center": 4.0,
		"center_entropy": {"termination": "converged"},
		"output_files": [Path("center-diagnostics/candidate.tif")],
	}


def test_load_scan_resolves_hardware_timestamp_source_relative_to_scan(tmp_path):
	scan_path = tmp_path / "scan.yaml"
	document = scan_document("projections")
	document["n_projections"] = 2
	document["acquisition"] = {
		"n_projections": 3,
		"rotation_end_deg": 180,
		"angle_source": {
			"kind": "hardware_timestamps",
			"path": "scanlog.txt",
		},
	}
	document["projections"] = {
		"format": "tiff_stack",
		"path": "projections",
	}
	write_yaml(scan_path, document)

	scan, _ = load_scan(scan_path)

	assert scan.projections.path == (tmp_path / "projections").resolve()
	assert scan.acquisition.angle_source.path == (tmp_path / "scanlog.txt").resolve()


def scan_document(data_path):
	return {
		"energy_keV": 20,
		"pixel_size_um": 1,
		"ssd_cm": 10,
		"n_projections": 3,
		"degrees_per_fov": 180,
		"detector": {"name": "camera-a", "pixel_size_um": 1, "rows": 2, "columns": 4},
		"acquisition": {"n_projections": 3, "rotation_end_deg": 180},
		"projections": {
			"format": "hdf5_dxchange",
			"path": data_path,
			"data_path": "exchange/data",
			"white_path": "exchange/data_white",
			"dark_path": "exchange/data_dark",
		},
	}


def calibration_manifest(tmp_path, *, detector_id="camera-a", corrupt_hash=False):
	components = {}
	for index, name in enumerate(("pre_gain", "post_gain", "pre_dark", "post_dark")):
		path = tmp_path / f"{name}.npy"
		np.save(path, np.full((4, 4), index + 10, dtype=np.float32))
		payload_hash = "0" * 64 if corrupt_hash and name == "pre_gain" else stream_sha256(path)
		components[name] = CalibrationComponent(
			kind="dark" if "dark" in name else "detector_static",
			coordinate_frame="detector",
			payload=ArrayPayload(
				path=path.name, format="npy", sha256=payload_hash,
				shape=(4, 4), dtype="float32", axes=("Y", "X"),
			),
		)
	manifest = CalibrationManifest(
		calibration_id="test-calibration",
		producer=ProducerInfo(package="lftomo", version="test"),
		compatibility=CompatibilityMetadata(
			detector_id=detector_id,
			region=DetectorRegion(y_start=0, x_start=0, height=4, width=4),
			static_artifact_epoch="epoch-a",
		),
		components=components,
	)
	path = tmp_path / "calibration.yaml"
	path.write_text(manifest.to_yaml(), encoding="utf-8")
	return path


def normalization_recon(**params):
	return Recon.model_validate({
		"pipeline": [
			{"kind": "read", "algorithm": "hdf5_dxchange", "params": {
				"order": "projection", "y_start": 1, "y_stop": 3,
				"calibration_policy": "required",
			}},
			{"kind": "normalize", "algorithm": "weighted", "params": params},
		],
	})


def resolve_test_calibration(scan, recon, **kwargs):
	read = next((stage for stage in recon.pipeline if stage.kind == "read"), None)
	rows = scan.projection_shape().Y
	window = TomoWindow.from_bounds(
		scan.projection_shape(),
		y=(
			0 if read is None else int(read.params.get("y_start", 0)),
			rows if read is None or read.params.get("y_stop") is None
			else int(read.params["y_stop"]),
		),
	)
	return resolve_calibration(scan, recon, source_window=window, **kwargs)


def hdf5_scan(tmp_path, *, detector_id="camera-a"):
	data_path = tmp_path / "scan.h5"
	with h5py.File(data_path, "w") as handle:
		handle.create_dataset("exchange/data", data=np.ones((3, 4, 4), dtype=np.float32))
		handle.create_dataset("exchange/data_white", data=np.full((5, 4, 4), 100, dtype=np.float32))
		handle.create_dataset("exchange/data_dark", data=np.full((5, 4, 4), 2, dtype=np.float32))
	document = scan_document(data_path)
	document["detector"]["rows"] = 4
	document["metadata"] = {
		"detector_id": detector_id,
		"static_artifact_epoch": "epoch-a",
	}
	return Scan.model_validate(document)


def test_hdf5_probe_resolves_detector_before_canonical_shape_bridge(tmp_path):
	data_path = tmp_path / "shape-only.h5"
	with h5py.File(data_path, "w") as handle:
		handle.create_dataset("exchange/data", shape=(3, 5, 7), dtype=np.uint16)
	document = scan_document(data_path)
	document["detector"].pop("rows")
	document["detector"].pop("columns")

	assert _detector_shape(Scan.model_validate(document)) == (5, 7)


def test_all_bundled_canonical_templates_instantiate():
	root = Path(__file__).parents[1] / "lftomo" / "pipelines"
	for path in root.glob("*.yaml"):
		recon, _ = load_recon(path)
		stages = [create_stage(config) for config in recon.pipeline]
		assert stages, path.name


def test_empty_pipeline_reports_complete_pipeline_contract(tmp_path):
	from lftomo.pipeline import CompletePipelineError

	scan_path = tmp_path / "scan.yaml"
	write_yaml(scan_path, scan_document("scan.h5"))
	pipeline_path = tmp_path / "pipeline.yaml"
	write_yaml(pipeline_path, {"pipeline": []})
	with pytest.raises(CompletePipelineError, match="must begin"):
		run_reconstruction(pipeline_path, scan_path)


@pytest.mark.system
def test_runner_executes_hdf5_to_tiff_and_resolves_relative_scan_path(
	tmp_path, monkeypatch,
):
	import lftomo.runner as runner_module
	from lftomo.pipeline.runtime import LibTomoIdentity

	native = LibTomoIdentity(version="1.15.3", build="cuda12.9h1234567_densq1_103")
	monkeypatch.setattr(runner_module, "collect_libtomo_identity", lambda: native)

	checked_peaks, loaded_scans, planned_scans = [], [], []
	planned_stages, ran_stages = [], {}
	validate = runner_module.validate_pipeline
	resolve_segments = runner_module.resolve_streaming_segments
	check_capacity = runner_module.SharedNPManager.check_capacity
	def record_scan(path):
		loaded = load_scan(path)
		loaded_scans.append(loaded[0])
		return loaded
	def record_plan(*args, **kwargs):
		plan = validate(*args, **kwargs)
		planned_scans.append(args[1])
		return plan
	def record_capacity(peak):
		checked_peaks.append(peak)
		check_capacity(peak)
	def record_segments(stages, *args, **kwargs):
		planned_stages.extend(stages)
		return resolve_segments(stages, *args, **kwargs)
	def record_stage(event, index, stage, _error, _window):
		ran_stages.setdefault(index, stage)
	monkeypatch.setattr(runner_module, "validate_pipeline", record_plan)
	monkeypatch.setattr(runner_module, "load_scan", record_scan)
	monkeypatch.setattr(runner_module, "resolve_streaming_segments", record_segments)
	monkeypatch.setattr(runner_module.SharedNPManager, "check_capacity", staticmethod(record_capacity))
	data_path = tmp_path / "scan.h5"
	with h5py.File(data_path, "w") as handle:
		handle.create_dataset("exchange/data", data=np.arange(24, dtype=np.float32).reshape(3, 2, 4))
		handle.create_dataset("exchange/data_white", data=np.ones((2, 2, 4), dtype=np.float32))
		handle.create_dataset("exchange/data_dark", data=np.zeros((2, 2, 4), dtype=np.float32))
	scan_path = tmp_path / "scan.yaml"
	write_yaml(scan_path, scan_document("scan.h5"))
	pipeline_path = tmp_path / "pipeline.yaml"
	write_yaml(pipeline_path, {
		"pipeline": [
			{"kind": "read", "algorithm": "hdf5_dxchange", "params": {"order": "sinogram", "calibration_policy": "required"}},
			{"kind": "normalize", "algorithm": "weighted"},
			{"kind": "phase", "algorithm": "paganin"},
			{"kind": "center", "algorithm": "manual", "params": {"value_px": 2}},
			{"kind": "recon", "algorithm": "gridrec", "params": {"circle_mask": False}},
			{"kind": "write", "algorithm": "tiff_slices", "params": {"naming_template": "slice_{slice:03d}.tif"}},
		],
	})

	import tomopy
	monkeypatch.setattr(tomopy, "recon", lambda data, *args, **kwargs:
		np.repeat(np.asarray(data).mean(axis=1)[:, None, :], data.shape[2], axis=1))
	output = tmp_path / "output"
	scan_input = resolve_scan(scan_path)
	assert resolve_scan(scan_input) is scan_input
	scan_path.unlink()
	results = run_reconstruction(pipeline_path, scan_input, output, stage_observer=record_stage)

	assert len(loaded_scans) == 1
	assert planned_scans[0].detector is loaded_scans[0].detector
	assert planned_scans[0].metadata is not loaded_scans[0].metadata
	assert "flat_fields" not in loaded_scans[0].metadata
	assert len(results) == 1
	assert results[0].output_path == output
	assert [path.name for path in results[0].artifacts["output_files"]] == ["slice_000.tif", "slice_001.tif"]
	assert tf.imread(output / "slice_000.tif").shape == (4, 4)
	manifest = yaml.safe_load((output / "recon_run.yaml").read_text())
	assert manifest["runtime"]["libtomo"] == {
		"version": "1.15.3", "build": "cuda12.9h1234567_densq1_103",
	}
	assert results[0].artifacts["calibration_resolution"]["source"] == "embedded_hdf5"
	assert "white_fields" not in results[0].artifacts
	assert "dark_fields" not in results[0].artifacts
	peak, = checked_peaks
	assert 0 < results[0].artifacts["measured_shared_memory_bytes"] <= peak
	# Each Stage that ran carries the padding the plan gave the Stage it was planned as.
	planned = [stage.contract.required_pad.future_pad for stage in planned_stages]
	assert any(before.Y or after.Y for before, after in planned)
	assert {index: stage.contract.required_pad.future_pad for index, stage in ran_stages.items()} == {
		index: planned[index] for index in ran_stages
	}


@pytest.mark.system
def test_windowed_run_logs_each_stage_once_per_window_and_each_window_completion(
	tmp_path, monkeypatch, capsys,
):
	from lftomo.pipeline import WindowConfig

	data_path = tmp_path / "scan.h5"
	with h5py.File(data_path, "w") as handle:
		handle.create_dataset("exchange/data", data=np.ones((3, 4, 4), dtype=np.float32))
		handle.create_dataset("exchange/data_white", data=np.full((2, 4, 4), 2, dtype=np.float32))
		handle.create_dataset("exchange/data_dark", data=np.zeros((2, 4, 4), dtype=np.float32))
	scan_path = tmp_path / "scan.yaml"
	document = scan_document(str(data_path))
	document["detector"]["rows"] = 4
	write_yaml(scan_path, document)
	pipeline_path = tmp_path / "pipeline.yaml"
	write_yaml(pipeline_path, {"pipeline": [
		{"kind": "read", "algorithm": "hdf5_dxchange", "params": {
			"order": "projection", "calibration_policy": "required",
		}},
		{"kind": "normalize", "algorithm": "weighted"},
		{"kind": "phase", "algorithm": "negative_log"},
		{"kind": "stripe", "algorithm": "vo_sort", "params": {"size": 3}},
		{"kind": "center", "algorithm": "manual", "params": {"value_px": 2}},
		{"kind": "recon", "algorithm": "gridrec", "params": {"circle_mask": False}},
		{"kind": "write", "algorithm": "tiff_slices", "params": {"naming_template": "slice_{slice:03d}.tif"}},
	]})

	import tomopy

	def reconstruct(data, *args, **kwargs):
		kwargs["init_recon"][...] = np.repeat(np.asarray(data).mean(axis=0)[:, None, :], data.shape[2], axis=1)
		return kwargs["init_recon"]

	monkeypatch.setattr(tomopy, "recon", reconstruct)
	result, = run_reconstruction(pipeline_path, scan_path, tmp_path / "output", window_config=WindowConfig(rows=2))

	lines = _time_lines(capsys.readouterr().out)
	start, first, second, complete = _read_run_record(result.artifacts["run_record"])
	assert start == {
		"event": "start", "index": 0, "candidate_key": result.candidate_key, "parameters": {},
		"output_path": str(result.output_path), "calibration_source": "embedded_hdf5",
		"shared_memory_check": result.artifacts["shared_memory_check"],
		"recon_run": str(result.artifacts["recon_run"]),
	}
	assert complete["event"] == "complete"
	names = [create_stage(config).name for config in load_recon(pipeline_path)[0].pipeline]
	for done, rows in enumerate(("Y 0:2", "Y 2:4"), start=1):
		window = [(step, statement) for step, statement in lines if f" {rows} " in f" {statement}"]
		entry = (first, second)[done - 1]
		assert entry["extent"]["Y"] == [2 * (done - 1), 2 * done, 1]
		assert entry["center"] == 2
		assert [Path(path) for path in entry["output_files"]] == result.artifacts["output_files"][2 * (done - 1):2 * done]
		assert entry["timings"] == result.artifacts["window_results"][done - 1]["artifacts"]["timings"]
		for timing, (step, statement) in zip(entry["timings"], window[:-1], strict=True):
			assert timing["step"] == step
			assert f"X 0:4 {timing['wall_seconds']:.3f} s" in statement
			if step == "BOUNDED_SINOGRAM":
				member, = timing["members"]
				assert f"{member['step']} {member['worker_seconds']:.3f} s worker time" in statement
		for name in names:
			assert sum(name in f"{step} {statement}" for step, statement in window) == 1
		completed = [statement for step, statement in window if step.startswith("window")]
		assert [step for step, _statement in window if step.startswith("window")] == [f"window {done}/2"]
		assert "elapsed" in completed[0] and "ETA" in completed[0]
	assert len(lines) == 2 * (len(names) + 1)


def test_windowed_run_without_an_engine_logs_each_stage_and_window_completion(tmp_path, capsys):
	from lftomo.pipeline import WindowConfig

	data_path = tmp_path / "scan.h5"
	with h5py.File(data_path, "w") as handle:
		handle.create_dataset("exchange/data", data=np.ones((3, 4, 4), dtype=np.float32))
		handle.create_dataset("exchange/data_white", data=np.full((2, 4, 4), 2, dtype=np.float32))
		handle.create_dataset("exchange/data_dark", data=np.zeros((2, 4, 4), dtype=np.float32))
	scan_path = tmp_path / "scan.yaml"
	document = scan_document(str(data_path))
	document["detector"]["rows"] = 4
	write_yaml(scan_path, document)
	pipeline_path = tmp_path / "pipeline.yaml"
	write_yaml(pipeline_path, {"pipeline": [
		{"kind": "read", "algorithm": "hdf5_dxchange", "params": {
			"order": "projection", "calibration_policy": "required",
		}},
		{"kind": "normalize", "algorithm": "weighted"},
		{"kind": "phase", "algorithm": "negative_log"},
	]})

	run_reconstruction(pipeline_path, scan_path, tmp_path / "output", window_config=WindowConfig(rows=2))

	lines = _time_lines(capsys.readouterr().out)
	names = [create_stage(config).name for config in load_recon(pipeline_path)[0].pipeline]
	for done, rows in enumerate(("Y 0:2", "Y 2:4"), start=1):
		window = [(step, statement) for step, statement in lines if f" {rows} " in f" {statement}"]
		assert [step for step, _statement in window] == [*names, f"window {done}/2"]
		assert "elapsed" in window[-1][1] and "ETA" in window[-1][1]
	assert len(lines) == 2 * (len(names) + 1)


def test_a_stage_that_changes_nothing_has_one_plan_line_and_no_time_lines(tmp_path, capsys):
	from lftomo.pipeline import WindowConfig

	data_path = tmp_path / "scan.h5"
	with h5py.File(data_path, "w") as handle:
		handle.create_dataset("exchange/data", data=np.ones((3, 4, 4), dtype=np.float32))
		handle.create_dataset("exchange/data_white", data=np.full((2, 4, 4), 2, dtype=np.float32))
		handle.create_dataset("exchange/data_dark", data=np.zeros((2, 4, 4), dtype=np.float32))
	scan_path = tmp_path / "scan.yaml"
	document = scan_document(str(data_path))
	document["detector"]["rows"] = 4
	write_yaml(scan_path, document)
	pipeline_path = tmp_path / "pipeline.yaml"
	write_yaml(pipeline_path, {"pipeline": [
		{"kind": "read", "algorithm": "hdf5_dxchange", "params": {
			"order": "projection", "calibration_policy": "required",
		}},
		{"kind": "normalize", "algorithm": "weighted"},
		{"kind": "filter", "algorithm": "zinger", "params": {"enabled": False}},
		{"kind": "phase", "algorithm": "negative_log"},
	]})

	run_reconstruction(pipeline_path, scan_path, tmp_path / "output", window_config=WindowConfig(rows=2))

	out = capsys.readouterr().out
	plans = [
		json.loads(fields[6]) for fields in (line.split("|", 6) for line in out.splitlines())
		if len(fields) == 7 and fields[0].strip() == "INFO" and fields[1].strip() == "Plan"
	]
	assert plans == ["run 0: 2:filter.zinger changes nothing as configured; it is not executed"]
	lines = _time_lines(out)
	for done, rows in enumerate(("Y 0:2", "Y 2:4"), start=1):
		window = [step for step, statement in lines if f" {rows} " in f" {statement}"]
		assert window == ["read.hdf5_dxchange", "normalize.weighted", "phase.negative_log", f"window {done}/2"]


@pytest.mark.system
def test_intermediate_capacity_is_advisory_and_report_matches_coexisting_files(
	tmp_path, monkeypatch,
):
	_prefer_theta(monkeypatch, PaganinFilterStage)
	import lftomo.runner as runner_module
	from tests.fixtures.tier1 import flat_dark_frames, projection_stack

	pytest.importorskip("tomopy")
	size, theta = 8, 7
	flats, darks = flat_dark_frames(size=size, n_flats=2, gain=10000, dark_level=20)
	transmission = np.exp(-0.7 * projection_stack(size=size, n_projections=theta))
	counts = np.rint(darks[0] + transmission * (flats[0] - darks[0])).astype(np.uint16)
	# Avoid the upstream gridrec correction-table overread at power-of-two widths.
	columns = size - 1
	counts, flats, darks = (values[..., :columns] for values in (counts, flats, darks))
	data_path = tmp_path / "scan.h5"
	with h5py.File(data_path, "w") as handle:
		handle.create_dataset("exchange/data", data=counts)
		handle.create_dataset("exchange/data_white", data=flats)
		handle.create_dataset("exchange/data_dark", data=darks)
	document = scan_document(str(data_path))
	document["n_projections"] = document["acquisition"]["n_projections"] = theta
	document["detector"].update(rows=size, columns=columns)
	scan_path = tmp_path / "scan.yaml"
	write_yaml(scan_path, document)
	pipeline_path = tmp_path / "pipeline.yaml"
	write_yaml(pipeline_path, {"process_workers": 1, "pipeline": [
		{"kind": "read", "algorithm": "hdf5_dxchange"},
		{"kind": "normalize", "algorithm": "weighted"},
		{"kind": "phase", "algorithm": "paganin", "sweep": {
			"kind": "list", "params": {"slope": [1e-10, 2e-10]},
		}},
		{"kind": "recon", "algorithm": "gridrec", "params": {"center": columns / 2, "ncore": 1}},
		{"kind": "write", "algorithm": "tiff_slices"},
	]})
	checked = []
	def low_space(path):
		checked.append((path, tuple(root.rglob("*.npy")) if root.exists() else ()))
		return SimpleNamespace(free=0)
	monkeypatch.setattr(runner_module.shutil, "disk_usage", low_space)
	read = h5py.Dataset.__getitem__
	def check_before_read(dataset, *args, **kwargs):
		if dataset.name == "/exchange/data":
			assert checked, "intermediate storage was not reported before reading projections"
		return read(dataset, *args, **kwargs)
	monkeypatch.setattr(h5py.Dataset, "__getitem__", check_before_read)
	root = tmp_path / "intermediates" / "nested"
	output = tmp_path / "output"
	cli_result = CliRunner().invoke(main, [
		str(pipeline_path), str(scan_path), "--output", str(output),
		"--window-rows", "4", "--window-theta", "3", "--intermediate-root", str(root),
		"--retain-intermediates", "--json-output", str(tmp_path / "sweep.jsonl"),
	])
	assert cli_result.exit_code == 0, cli_result.output
	entries = list(_read_run_record(tmp_path / "sweep.jsonl"))
	starts = [item for item in entries if item["event"] == "start"]
	assert len(starts) == len(checked) == 2
	records = [Path(start["output_path"]) / "recon_run.jsonl" for start in starts]
	assert b"".join(record.read_bytes() for record in records) == (tmp_path / "sweep.jsonl").read_bytes()
	results = [yaml.safe_load(Path(start["recon_run"]).read_text()) for start in starts]
	assert checked[0] == (tmp_path, ())
	assert checked[1][0] == root
	assert set(checked[1][1]) == {
		Path(item["path"]) for item in results[0]["intermediates"]
	}
	for manifest, record in zip(results, records, strict=True):
		operator_log, = record.parent.glob("imaging_log_*.txt")
		lines = operator_log.read_text().splitlines()
		assert any(line.startswith("TIME  |") for line in lines)
		assert any("advisory only, proceeding" in line for line in lines)
		summary, = [line for line in lines if line.startswith("STATUS|Run ")]
		assert str(record) in summary
		report = manifest["intermediate_storage"]
		assert report["root"] == str(root.resolve())
		assert report["available_bytes"] == 0
		files = [Path(item["path"]) for item in manifest["intermediates"]]
		assert len(files) == len(report["boundaries"]) == 2
		for boundary, path in zip(report["boundaries"], files, strict=True):
			assert boundary["estimated_file_bytes"] == path.stat().st_size
			assert boundary["payload_bytes"] == np.load(path, mmap_mode="r").nbytes
		assert report["estimated_peak_bytes"] == sum(path.stat().st_size for path in files)
		assert manifest["resolved_recon"]["metadata"]["intermediate_storage"] == report
		output_files = [path for entry in _read_run_record(record) if entry["event"] == "window"
			for path in entry["output_files"]]
		assert len(output_files) == size
		assert np.isfinite(tf.memmap(output_files[0], mode="r")).all()
	message = cli_result.stdout
	assert not list(tmp_path.glob("imaging_log_*.txt"))
	assert "advisory only, proceeding" in message
	assert str(root.resolve()) in message
	assert f"peak coexisting bytes={report['estimated_peak_bytes']}" in message


@pytest.mark.parametrize("window_rows, vo_chain, available_mib, fits", [
	(None, False, 64, False),
	(1, False, 32, False),
	# The same BAC kernel serves all Theta windows.
	(1, False, 64, True),
	(1, False, 128, True),
	(2, True, 64, False),
])
@pytest.mark.system
def test_shared_memory_preflight_uses_window_plan_before_read_or_manager(
	tmp_path, monkeypatch, window_rows, vo_chain, available_mib, fits,
):
	_prefer_theta(monkeypatch, BronnikovAidedCorrectionFilterStage)
	import lftomo.runner as runner_module
	import lftomo.util.mem as mem_module
	from lftomo.pipeline import WindowConfig

	# Reproduce the reported source dimensions without materializing its 22 GB
	# projection payload. Preflight needs the real HDF5 header, not pixel values.
	data_path = tmp_path / "b10.h5"
	with h5py.File(data_path, "w") as handle:
		handle.create_dataset("exchange/data", shape=(1969, 2160, 2560), dtype=np.uint16)
		handle.create_dataset("exchange/data_white", shape=(2, 2160, 2560), dtype=np.uint16, fillvalue=100)
		handle.create_dataset("exchange/data_dark", shape=(2, 2160, 2560), dtype=np.uint16)
	document = scan_document(str(data_path))
	document["n_projections"] = document["acquisition"]["n_projections"] = 1969
	document["detector"].update(rows=2160, columns=2560)
	scan_path = tmp_path / "scan.yaml"
	write_yaml(scan_path, document)
	recon, _ = load_recon("b10-recon-canonical")
	recon.pipeline[0].params.update(y_start=1076, y_stop=1086)
	if vo_chain:
		recon.pipeline[0].params.update(y_stop=1084, theta_stride=5)
		recon.pipeline[3:4] = [
			StageConfig(kind="stripe", algorithm="vo_sort", params={"size": 21}),
			StageConfig(kind="stripe", algorithm="vo_large", params={"snr": 3, "size": 51}),
		]
		recon.process_workers = 4
	pipeline_path = tmp_path / "pipeline.yaml"
	write_yaml(pipeline_path, recon.model_dump(mode="json"))

	available = available_mib * 1024**2
	monkeypatch.setattr(mem_module, "platform", "linux")
	statvfs = mem_module.os.statvfs
	def space(path):
		if path != "/dev/shm":
			return statvfs(path)
		return SimpleNamespace(f_bavail=available // 4096, f_frsize=4096)
	monkeypatch.setattr(mem_module.os, "statvfs", space)
	checked_peaks = []
	check_capacity = runner_module.SharedNPManager.check_capacity
	def record_capacity(peak):
		checked_peaks.append(peak)
		check_capacity(peak)
	monkeypatch.setattr(runner_module.SharedNPManager, "check_capacity", staticmethod(record_capacity))
	read = h5py.Dataset.__getitem__
	def no_projection_read(dataset, *args, **kwargs):
		assert dataset.name != "/exchange/data", "projection data read before capacity check"
		return read(dataset, *args, **kwargs)
	monkeypatch.setattr(h5py.Dataset, "__getitem__", no_projection_read)
	class ReachedManager(Exception):
		pass
	def stop_before_manager(_context):
		raise ReachedManager
	monkeypatch.setattr(runner_module.PipelineRunContext, "__enter__", stop_before_manager)

	window_config = WindowConfig(rows=window_rows) if window_rows is not None else None
	# A failed first check may retry without the second raw buffer.
	if not fits:
		with pytest.raises(MemoryError) as error:
			run_reconstruction(pipeline_path, scan_path, window_config=window_config)
		peak = checked_peaks[-1]
		assert peak > available
		message = str(error.value)
		assert f"planned peak {peak} bytes" in message
		assert f"available /dev/shm space {available} bytes" in message
		assert "shared memory" in message
		assert "--window-rows" in message and "--shm-size" in message
	else:
		with pytest.raises(ReachedManager):
			run_reconstruction(pipeline_path, scan_path, window_config=window_config)
		peak = checked_peaks[-1]
		assert 0 < peak < available
	if len(checked_peaks) > 1:
		assert checked_peaks[0] > available and checked_peaks[0] > peak


def test_shared_memory_preflight_does_not_assume_linux_mount_on_other_platforms(monkeypatch):
	import lftomo.util.mem as mem_module

	monkeypatch.setattr(mem_module, "platform", "darwin")
	def unexpected_probe(_path):
		raise AssertionError("/dev/shm is Linux-specific")
	monkeypatch.setattr(mem_module.os, "statvfs", unexpected_probe)
	mem_module.SharedNPManager.check_capacity(1)


def _skip_if_tmp_path_shares_dev_shm(tmp_path):
	if not Path("/dev/shm").is_dir():
		pytest.skip("intermediates share capacity only with a Linux /dev/shm")
	if os.stat(tmp_path).st_dev == os.stat("/dev/shm").st_dev:
		pytest.skip("the comparison root under tmp_path must not be on the /dev/shm filesystem")


class _SequencedThread:
	"""A reconstruction thread that runs when started, or only when joined, as ``order`` says."""

	def __init__(self, order, *, target, **_options):
		self.order, self.target, self.pending = order, target, True

	def start(self):
		if self.order and self.order.pop(0) == "start":
			self.join()

	def join(self, timeout=None):
		if self.pending:
			self.pending = False
			self.target()


_NEGATIVE_LOG = {"kind": "phase", "algorithm": "negative_log"}
# Slope Paganin pads rows, so a sweep of 4-row windows keeps the read's rows between windows (#180).
_SLOPE_PAGANIN = {"kind": "phase", "algorithm": "paganin", "params": {"slope": 1e-10, "fft_pad": True}}
_PAGANIN_SWEEP = {"kind": "phase", "algorithm": "paganin", "sweep": {
	"kind": "list", "params": {"slope": [1e-10, 2e-10]},
}}


def _reconstruct_and_write(path, phase):
	write_yaml(path, {"process_workers": 1, "pipeline": [
		{"kind": "read", "algorithm": "hdf5_dxchange", "params": {
			"order": "projection", "calibration_policy": "required",
		}},
		{"kind": "normalize", "algorithm": "weighted"},
		phase,
		{"kind": "recon", "algorithm": "gridrec", "params": {"center": 7.5, "ncore": 1}},
		{"kind": "write", "algorithm": "tiff_slices"},
	]})
	return path


def test_shared_memory_preflight_names_overlapping_windows_and_intermediates_on_dev_shm(
	tmp_path, monkeypatch, directional_scan,  # noqa: F811
):
	_skip_if_tmp_path_shares_dev_shm(tmp_path)
	_prefer_theta(monkeypatch, PaganinFilterStage)
	import lftomo.runner as runner_module
	from lftomo.pipeline import WindowConfig

	peaks, room = _shm_preflight(monkeypatch)

	class ReachedManager(Exception):
		pass

	def stop_before_manager(_context):
		raise ReachedManager

	monkeypatch.setattr(runner_module.PipelineRunContext, "__enter__", stop_before_manager)

	def preflight(phase, root, available):
		room["available"] = available
		peaks.clear()
		with pytest.raises((MemoryError, ReachedManager)) as raised:
			run_reconstruction(
				_reconstruct_and_write(tmp_path / "pipeline.yaml", phase), directional_scan,
				window_config=WindowConfig(
					rows=4, theta=4, intermediate_root=root, retain_intermediates=True,
				),
			)
		return tuple(peaks), raised.value

	# One sweep of row windows: the next window allocates while one reconstructs.
	(peak,), _ = preflight(_NEGATIVE_LOG, tmp_path, 2**62)
	(first, minimum), outcome = preflight(_NEGATIVE_LOG, tmp_path, peak - 1)
	assert isinstance(outcome, ReachedManager)
	assert first == peak and minimum < peak
	_, error = preflight(_NEGATIVE_LOG, tmp_path, minimum - 1)
	assert isinstance(error, MemoryError)
	parts = _peak_parts(str(error))
	assert parts.keys() == {"planned", "overlap"}
	assert parts["planned"] + parts["overlap"] == minimum

	# Isolate the intermediate cost from the optional extra buffer.
	monkeypatch.setattr(runner_module, "_reads_ahead", lambda *args: ())
	# Two candidates whose phase sweep publishes intermediates, both retained.
	# The root on /dev/shm is never created: planning stops before the manager.
	elsewhere = tmp_path / "intermediates"
	on_shm = Path("/dev/shm") / f"lftomo-test-{tmp_path.name}" / "intermediates"
	planned, _ = preflight(_PAGANIN_SWEEP, elsewhere, 2**62)
	shared, _ = preflight(_PAGANIN_SWEEP, on_shm, 2**62)
	files = shared[0] - planned[0]
	assert files > 0
	# The second candidate's files coexist with the first candidate's.
	assert shared[1] - planned[1] == 2 * files
	_, error = preflight(_PAGANIN_SWEEP, on_shm, shared[0] - 1)
	assert isinstance(error, MemoryError)
	assert _peak_parts(str(error)) == {"planned": planned[0], "intermediate": files}
	assert str(on_shm) in str(error)
	_, error = preflight(_PAGANIN_SWEEP, on_shm, shared[0])
	assert isinstance(error, MemoryError)
	assert _peak_parts(str(error)) == {
		"planned": planned[1], "intermediate": 2 * files, "retained": files,
	}
	# Elsewhere, the same free /dev/shm space fits both candidates.
	assert isinstance(preflight(_PAGANIN_SWEEP, elsewhere, planned[1])[1], ReachedManager)
	assert isinstance(preflight(_PAGANIN_SWEEP, on_shm, planned[1])[1], MemoryError)


@pytest.mark.system
def test_run_report_records_the_bytes_the_shared_memory_check_counted(
	tmp_path, monkeypatch, directional_scan,  # noqa: F811
):
	_skip_if_tmp_path_shares_dev_shm(tmp_path)
	_prefer_theta(monkeypatch, PaganinFilterStage)
	peaks, _room = _shm_preflight(monkeypatch)
	pipeline = _reconstruct_and_write(tmp_path / "pipeline.yaml", {
		"kind": "phase", "algorithm": "paganin", "params": {"slope": 1e-10},
	})
	shm = Path(tempfile.mkdtemp(prefix=f"lftomo-test-{tmp_path.name}-", dir="/dev/shm"))
	reports = {}
	try:
		# The phase sweep publishes an intermediate for the row sweep.
		for name, root in (("on_shm", shm / "intermediates"), ("elsewhere", tmp_path / "intermediates")):
			peaks.clear()
			cli_result = CliRunner().invoke(main, [
				str(pipeline), str(directional_scan), "--output", str(tmp_path / name),
				"--window-rows", "4", "--window-theta", "4", "--intermediate-root", str(root),
			])
			assert cli_result.exit_code == 0, cli_result.output
			start = next(_read_run_record(tmp_path / name / "recon_run.jsonl"))
			manifest = yaml.safe_load(Path(start["recon_run"]).read_text())
			reports[name] = (start, peaks[0], manifest["intermediate_storage"]["estimated_peak_bytes"])
	finally:
		shutil.rmtree(shm, ignore_errors=True)

	for name, (artifacts, peak, files) in reports.items():
		check = artifacts["shared_memory_check"]
		assert check.keys() == {"planned", "overlap", "intermediate", "total", "intermediate_on_shm"}
		# The report holds the peak the check compared with free /dev/shm space, part by part.
		assert check["total"] == check["planned"] + check["overlap"] + check["intermediate"] == peak
		assert check["planned"] > 0
		assert files > 0
		assert check["intermediate_on_shm"] is (name == "on_shm")
		assert check["intermediate"] == (files if name == "on_shm" else 0)
	assert reports["on_shm"][0]["shared_memory_check"]["planned"] == reports["elsewhere"][0]["shared_memory_check"]["planned"]


@pytest.mark.system
def test_shared_memory_preflight_counts_a_custom_executor_plan_once(
	tmp_path, monkeypatch, directional_scan,  # noqa: F811
):
	import tomopy
	from lftomo.pipeline import Pipeline

	# This checks the number of center passes, independent of the center fit.
	monkeypatch.setattr(tomopy, "find_center_vo", lambda *args, **kwargs: 7.5)
	peaks, _room = _shm_preflight(monkeypatch)

	def executor(state, stages, _configs, plan):
		pipeline = Pipeline(list(stages), validate=False)
		pipeline.plan = plan
		return pipeline.run(state)

	# Without buffer reuse, a replayed center prepass would add its buffers again.
	write_yaml(tmp_path / "pipeline.yaml", {"process_workers": 1, "buffer_aliasing": False, "pipeline": [
		{"kind": "read", "algorithm": "hdf5_dxchange", "params": {
			"order": "projection", "calibration_policy": "required",
		}},
		{"kind": "normalize", "algorithm": "weighted"},
		_NEGATIVE_LOG,
		{"kind": "center", "algorithm": "vo", "params": {"smin": -2, "smax": 2}},
		{"kind": "recon", "algorithm": "gridrec", "params": {"ncore": 1}},
	]})
	result, = run_reconstruction(tmp_path / "pipeline.yaml", directional_scan, state_executor=executor)
	# A custom executor runs the whole selection once, with no center prepass.
	assert peaks == [result.artifacts["measured_shared_memory_bytes"]]


@pytest.mark.system
@pytest.mark.parametrize("phase, params, role", [
	("bac_correction", {"alpha": 2.0}, "bac_kernel"),
	("bac", {"alpha": 2.0, "device": "cpu"}, "bac_hotopy_kernel"),
	("paganin", {"slope": 1e-10, "material_alpha": 2e-8, "envelope_m": [[3e-4]]}, "phase_envelope"),
])
def test_shared_memory_covers_noisy_read_and_phase_work(
	tmp_path, monkeypatch, directional_scan, phase, params, role,  # noqa: F811
):
	from lftomo.pipeline import WindowConfig

	if phase == "bac":
		pytest.importorskip("hotopy.holo")
	peaks, _ = _shm_preflight(monkeypatch)
	path = tmp_path / "pipeline.yaml"
	write_yaml(path, {"process_workers": 1, "pipeline": [
		{"kind": "read", "algorithm": "hdf5_dxchange", "params": {"noise": {"seed": 135}}},
		{"kind": "normalize", "algorithm": "weighted"},
		{"kind": "phase", "algorithm": phase, "params": params},
	]})
	result, = run_reconstruction(path, directional_scan, window_config=WindowConfig(rows=6))
	peak, = peaks
	assert 0 < result.artifacts["measured_shared_memory_bytes"] <= peak
	allocations = {event["role"] for event in result.artifacts["allocation_events"] if event["action"] == "allocate"}
	assert {"dark_fields", "flat_fields", role} <= allocations
	assert "white_fields" not in allocations


@pytest.mark.system
@pytest.mark.parametrize("order", ["projection", "sinogram"])
@pytest.mark.parametrize("aliasing", [False, True])
def test_separate_vo_dispatches_account_only_managed_work(
	tmp_path, monkeypatch, directional_scan, order, aliasing,  # noqa: F811
):
	peaks, _ = _shm_preflight(monkeypatch)
	path = tmp_path / "pipeline.yaml"
	write_yaml(path, {"process_workers": 1, "buffer_aliasing": aliasing, "pipeline": [
		{"kind": "read", "algorithm": "hdf5_dxchange", "params": {"order": order}},
		{"kind": "normalize", "algorithm": "weighted"},
		_NEGATIVE_LOG,
		{"kind": "stripe", "algorithm": "vo_sort", "params": {"size": 7}},
		{"kind": "center", "algorithm": "manual", "params": {"value_px": 7.5}},
		{"kind": "stripe", "algorithm": "vo_large", "params": {"size": 3}},
	]})
	result, = run_reconstruction(path, directional_scan)
	assert peaks == [result.artifacts["measured_shared_memory_bytes"]]
	allocations = [
		event for event in result.artifacts["allocation_events"]
		if event["action"] == "allocate" and event["role"] == "vo_median_pad_work"
	]
	# A sinogram input uses the direct numerical fallback. Bounded projection
	# segments can reuse the first, larger canvas when aliasing is enabled.
	assert len(allocations) == (0 if order == "sinogram" else 1 if aliasing else 2)


@pytest.mark.system
@pytest.mark.parametrize("axis, size, params, builds, aliasing", [
	("Y", 4, {}, 1, True),
	("Y", 6, {"slope": 1e-10}, 2, True),
	("Theta", 4, {"slope": 1e-10}, 1, True),
	# The filter persists, but each read needs new storage for its retained rows.
	("Y", 4, {"slope": 1e-10}, 1, False),
])
def test_windowed_peak_counts_filter_replacements_only_when_needed(
	tmp_path, monkeypatch, directional_scan, axis, size, params, builds, aliasing,  # noqa: F811
):
	from lftomo.pipeline import WindowConfig

	peaks, _ = _shm_preflight(monkeypatch)
	path = tmp_path / "pipeline.yaml"
	write_yaml(path, {"process_workers": 1, "buffer_aliasing": aliasing, "pipeline": [
		{"kind": "read", "algorithm": "hdf5_dxchange"},
		{"kind": "normalize", "algorithm": "weighted"},
		{"kind": "phase", "algorithm": "paganin_filter", "params": params},
	]})
	config = WindowConfig(rows=size) if axis == "Y" else WindowConfig(theta=size, axis=axis)
	result, = run_reconstruction(path, directional_scan, window_config=config)
	events = result.artifacts["allocation_events"]
	assert sum(event["role"] == "phase_filter" and event["action"] == "allocate" for event in events) == builds
	assert peaks == [result.artifacts["measured_shared_memory_bytes"]]


@pytest.mark.system
def test_shared_memory_covers_multimaterial_filter_and_work(tmp_path, monkeypatch):
	from tests.fixtures.phase_multimaterial import compact_multimaterial_case

	case = compact_multimaterial_case(n_rows=4, row_varying=True, noncollinear=True)
	count, rows, columns = case["projections"].shape
	data_path = tmp_path / "scan.h5"
	with h5py.File(data_path, "w") as handle:
		handle["exchange/data"] = case["projections"]
		handle["exchange/data_white"] = np.ones((2, rows, columns), np.float32)
		handle["exchange/data_dark"] = np.zeros((2, rows, columns), np.float32)
	scan = scan_document(str(data_path))
	scan["n_projections"] = scan["acquisition"]["n_projections"] = count
	scan["detector"].update(rows=rows, columns=columns)
	scan["ssd_cm"] = case["distance_m"] * 100
	write_yaml(tmp_path / "scan.yaml", scan)
	path = tmp_path / "pipeline.yaml"
	write_yaml(path, {"process_workers": 1, "pipeline": [
		{"kind": "read", "algorithm": "hdf5_dxchange"},
		{"kind": "normalize", "algorithm": "weighted"},
		{"kind": "phase", "algorithm": "multimaterial", "params": {
			"mu_table": case["mu_table"].tolist(), "delta_table": case["delta_table"].tolist(),
		}},
	]})
	peaks, _ = _shm_preflight(monkeypatch)
	result, = run_reconstruction(path, tmp_path / "scan.yaml")
	assert peaks == [result.artifacts["measured_shared_memory_bytes"]]


@pytest.mark.system
def test_shared_memory_covers_tiff_and_persistent_band_shift_planes(tmp_path, monkeypatch):
	from lftomo.pipeline import WindowConfig
	from tests.support import band_shift_fixture as _fixture

	projections, _, scan, bundle = _fixture(tmp_path)
	for index, image in enumerate(projections):
		tf.imwrite(tmp_path / f"projection_{index}.tif", image)
	scan.projections.path = tmp_path
	write_yaml(tmp_path / "scan.yaml", scan.model_dump(mode="json"))
	path = tmp_path / "pipeline.yaml"
	write_yaml(path, {"process_workers": 1, "pipeline": [
		{"kind": "read", "algorithm": "tiff_stack"},
		{"kind": "normalize", "algorithm": "beam_band_shift"},
	]})
	peaks, _ = _shm_preflight(monkeypatch)
	result, = run_reconstruction(
		path, tmp_path / "scan.yaml", calibration_bundle=bundle, window_config=WindowConfig(rows=17),
	)
	assert peaks == [result.artifacts["measured_shared_memory_bytes"]]
	events = result.artifacts["allocation_events"]
	for name in ("dark", "gain", "texture", "spline", "residual"):
		assert [event["action"] for event in events if event["role"] == f"beam_band_shift_{name}"] == [
			"allocate", "retire",
		]


@pytest.mark.system
def test_shared_memory_covers_layout_geometry_and_drht_patch_assembly(
	tmp_path, monkeypatch, directional_scan,  # noqa: F811
):
	from lftomo.pipeline.stages import DRHTStage

	pytest.importorskip("torch")
	# Exercise patch assembly and attention maps without external model weights.
	monkeypatch.setattr(DRHTStage, "_issues", lambda self: [])
	monkeypatch.setattr(DRHTStage, "_load_model", lambda *args: lambda tensor: (tensor,) * 4)
	peaks, _ = _shm_preflight(monkeypatch)
	path = tmp_path / "pipeline.yaml"
	write_yaml(path, {"process_workers": 1, "pipeline": [
		{"kind": "read", "algorithm": "hdf5_dxchange"},
		{"kind": "normalize", "algorithm": "weighted"},
		{"kind": "helical_correct", "algorithm": "index_remap", "params": {"pitch_px_per_projection": 0}},
		{"kind": "layout", "algorithm": "convert", "params": {"target": "sinogram", "reason": "DRHT"}},
		{"kind": "super_resolve", "algorithm": "drht", "params": {"patch_size": 8, "device": "cpu"}},
		{"kind": "geometry", "algorithm": "affine_skew_movement", "params": {"transition_to": "projection"}},
		_NEGATIVE_LOG,
		{"kind": "recon", "algorithm": "gridrec", "params": {"center": 7.5, "ncore": 1, "output_width": 11}},
	]})
	result, = run_reconstruction(path, directional_scan)
	assert result.artifacts["super_resolution"]["method"] == "drht"
	assert peaks == [result.artifacts["measured_shared_memory_bytes"]]


@pytest.mark.system
@pytest.mark.parametrize("phase", [_NEGATIVE_LOG, _SLOPE_PAGANIN], ids=["negative_log", "kept_rows"])
@pytest.mark.parametrize("order", [None, ("start", "join", "join", "join")])
def test_shared_memory_preflight_covers_the_buffers_of_overlapping_windows(
	tmp_path, monkeypatch, directional_scan, order, phase,  # noqa: F811
):
	import lftomo.runner as runner_module
	from lftomo.pipeline import WindowConfig

	if order is not None:
		# Window 0 reconstructs before window 1 gathers; each later window only
		# after the next one has gathered and filtered. The two threads race,
		# so the check must cover every order, not one taken by all windows.
		pending = list(order)
		monkeypatch.setattr(runner_module, "threading", SimpleNamespace(
			Thread=lambda **options: _SequencedThread(pending, **options), Event=threading.Event,
		))
	peaks, room = _shm_preflight(monkeypatch)
	pipeline = _reconstruct_and_write(tmp_path / "pipeline.yaml", phase)
	result, = run_reconstruction(
		pipeline, directional_scan, tmp_path / "out", window_config=WindowConfig(rows=4),
	)
	peak, = peaks
	measured = result.artifacts["measured_shared_memory_bytes"]
	assert measured <= peak
	# Below even the sequential plan neither the full nor the fallback sweep can run.
	room["available"] = result.artifacts["shared_memory_check"]["planned"] - 1
	with pytest.raises(MemoryError) as error:
		run_reconstruction(
			pipeline, directional_scan, tmp_path / "again", window_config=WindowConfig(rows=4),
		)
	# Only the forced order guarantees contention for the retired buffers.
	if order is not None:
		assert _peak_parts(str(error.value))["planned"] < measured


@pytest.mark.system
def test_shared_memory_preflight_counts_the_intermediate_files_on_dev_shm(
	tmp_path, monkeypatch, directional_scan,  # noqa: F811
):
	_skip_if_tmp_path_shares_dev_shm(tmp_path)
	_prefer_theta(monkeypatch, PaganinFilterStage)
	import lftomo.runner as runner_module
	from lftomo.pipeline import WindowConfig

	peaks, _room = _shm_preflight(monkeypatch)
	pipeline = _reconstruct_and_write(tmp_path / "pipeline.yaml", _PAGANIN_SWEEP)
	directory = Path(tempfile.mkdtemp(prefix="lftomo-test-", dir="/dev/shm"))
	try:
		results = run_reconstruction(
			pipeline, directional_scan, tmp_path / "out", window_config=WindowConfig(
				rows=4, theta=4, intermediate_root=directory / "nested", retain_intermediates=True,
			),
		)
		files = [
			sum(Path(item["path"]).stat().st_size for item in result.artifacts["intermediates"])
			for result in results
		]
	finally:
		shutil.rmtree(directory, ignore_errors=True)
	on_shm = list(peaks)
	peaks.clear()

	def stop_before_manager(_context):
		raise RuntimeError("planned")

	monkeypatch.setattr(runner_module.PipelineRunContext, "__enter__", stop_before_manager)
	with pytest.raises(RuntimeError, match="planned"):
		run_reconstruction(pipeline, directional_scan, window_config=WindowConfig(
			rows=4, theta=4, intermediate_root=tmp_path / "nested", retain_intermediates=True,
		))
	assert len(files) == len(on_shm) == len(peaks) == 2 and files[0] > 0
	assert on_shm[0] - peaks[0] == files[0]
	assert on_shm[1] - peaks[1] == files[0] + files[1]
	for result, peak in zip(results, peaks, strict=True):
		assert result.artifacts["measured_shared_memory_bytes"] <= peak


def test_external_bundle_overrides_hdf5_and_reads_only_y_window(tmp_path):
	manifest_path = calibration_manifest(tmp_path)
	scan = hdf5_scan(tmp_path)
	recon = normalization_recon(calibration_manifest=manifest_path.name)

	resolution = resolve_test_calibration(
		scan, recon, pipeline_root=tmp_path, scan_root=tmp_path,
	)

	assert resolution.source == "external_bundle"
	assert resolution.bundle_ref.calibration_id == "test-calibration"
	assert resolution.compatibility.compatible
	assert scan.metadata["flat_fields"].shape == (4, 2, 4)
	np.testing.assert_array_equal(scan.metadata["flat_fields"][:, 0, 0], [10, 11, 12, 13])
	read = next(stage for stage in recon.pipeline if stage.kind == "read")
	assert read.params["calibration_policy"] == "ignore"
	normalize = next(stage for stage in recon.pipeline if stage.kind == "normalize")
	assert "calibration_manifest" not in normalize.params


def test_direct_bundle_ref_and_yaml_must_identify_same_calibration(tmp_path):
	manifest_path = calibration_manifest(tmp_path)
	_, ref = load_manifest(manifest_path)
	scan = hdf5_scan(tmp_path)
	recon = normalization_recon(calibration_manifest=manifest_path)
	resolution = resolve_test_calibration(
		scan, recon, pipeline_root=tmp_path, scan_root=tmp_path, seeded_bundle=ref,
	)
	assert resolution.bundle_ref == ref

	other = CalibrationBundleRef(
		manifest_path=tmp_path / "other.yaml", calibration_id=ref.calibration_id,
	)
	with pytest.raises(ValueError, match="conflicts"):
		resolve_test_calibration(
			hdf5_scan(tmp_path), normalization_recon(calibration_manifest=manifest_path),
			pipeline_root=tmp_path, scan_root=tmp_path, seeded_bundle=other,
		)


def test_compatibility_mismatch_defaults_to_error_and_override_is_provenance(tmp_path):
	manifest_path = calibration_manifest(tmp_path)
	with pytest.raises(CalibrationCompatibilityError, match="detector_id"):
		resolve_test_calibration(
			hdf5_scan(tmp_path, detector_id="camera-b"),
			normalization_recon(calibration_manifest=manifest_path),
			pipeline_root=tmp_path, scan_root=tmp_path,
		)

	resolution = resolve_test_calibration(
		hdf5_scan(tmp_path, detector_id="camera-b"),
		normalization_recon(
			calibration_manifest=manifest_path,
			compatibility_policy="override",
			compatibility_override_reason="validated camera replacement",
		),
		pipeline_root=tmp_path, scan_root=tmp_path,
	)
	provenance = resolution.provenance()
	assert provenance["compatibility"]["override"]["reason"] == "validated camera replacement"
	assert provenance["compatibility"]["diagnostics"][0]["field"] == "detector_id"


def test_runner_reports_region_and_artifact_epoch_mismatches(tmp_path):
	manifest_path = calibration_manifest(tmp_path)
	scan = hdf5_scan(tmp_path)
	scan.detector.columns = 5
	scan.metadata["static_artifact_epoch"] = "epoch-b"

	with pytest.raises(CalibrationCompatibilityError) as caught:
		resolve_test_calibration(
			scan, normalization_recon(calibration_manifest=manifest_path),
			pipeline_root=tmp_path, scan_root=tmp_path,
		)

	assert {item.field for item in caught.value.report.diagnostics} == {
		"region", "static_artifact_epoch",
	}


def test_dynamic_normalizer_keeps_explicit_bundle_for_direct_stage_consumption(tmp_path):
	manifest_path = calibration_manifest(tmp_path)
	recon = Recon.model_validate({
		"pipeline": [{"kind": "normalize", "algorithm": "beam_tracking", "params": {
			"calibration_manifest": str(manifest_path),
		}}],
	})
	scan = hdf5_scan(tmp_path)

	resolution = resolve_test_calibration(
		scan, recon, pipeline_root=tmp_path, scan_root=tmp_path,
	)

	assert resolution.source == "external_bundle"
	assert resolution.bundle_ref is not None
	assert "flat_fields" not in scan.metadata
	assert "calibration_manifest" not in recon.pipeline[0].params


def test_explicit_legacy_maps_precede_embedded_hdf5(tmp_path):
	scan = hdf5_scan(tmp_path)
	scan.metadata["flat_fields"] = np.full((4, 2, 4), 7, dtype=np.float32)
	recon = normalization_recon()
	resolution = resolve_test_calibration(
		scan, recon, pipeline_root=tmp_path, scan_root=tmp_path,
	)
	assert resolution.source == "legacy_flat_fields"
	assert np.all(scan.metadata["flat_fields"] == 7)
	assert recon.pipeline[0].params["calibration_policy"] == "ignore"


def test_selected_bundle_is_integrity_checked_before_stages(tmp_path):
	manifest_path = calibration_manifest(tmp_path, corrupt_hash=True)
	with pytest.raises(ValueError, match="validation failed"):
		resolve_test_calibration(
			hdf5_scan(tmp_path), normalization_recon(calibration_manifest=manifest_path),
			pipeline_root=tmp_path, scan_root=tmp_path,
		)


def test_runner_seeds_typed_bundle_and_serializable_resolution(tmp_path, monkeypatch):
	manifest_path = calibration_manifest(tmp_path)
	_, bundle_ref = load_manifest(manifest_path)
	scan_path = tmp_path / "scan.yaml"
	scan_path.write_text(hdf5_scan(tmp_path).to_yaml(), encoding="utf-8")
	pipeline_path = tmp_path / "pipeline.yaml"
	write_yaml(pipeline_path, {
		"pipeline": [
			{"kind": "read", "algorithm": "hdf5_dxchange", "params": {
				"order": "projection", "y_start": 1, "y_stop": 3,
				"calibration_policy": "required",
			}},
			{"kind": "normalize", "algorithm": "weighted"},
		],
	})
	monkeypatch.setattr("lftomo.runner.Pipeline.run", lambda self, state: state)

	result = run_reconstruction(
		pipeline_path, scan_path, calibration_bundle=bundle_ref,
	)[0]

	assert result.artifacts["calibration_bundle"] == bundle_ref
	assert result.artifacts["calibration_compatibility"].compatible
	assert result.artifacts["calibration_resolution"]["source"] == "external_bundle"


def test_normalization_without_any_calibration_source_fails(tmp_path):
	projection = tmp_path / "projection.tif"
	tf.imwrite(projection, np.ones((4, 4), dtype=np.float32))
	scan = Scan.model_validate({
		**scan_document(projection),
		"projections": {
			"format": "tiff_stack", "path": projection, "pattern": "*.tif",
		},
	})
	with pytest.raises(ValueError, match="normalization requires"):
		resolve_test_calibration(
			scan,
			Recon.model_validate({
				"pipeline": [{"kind": "normalize", "algorithm": "weighted"}],
			}),
			pipeline_root=tmp_path,
			scan_root=tmp_path,
		)


@pytest.mark.parametrize("with_output", [False, True])
def test_metadata_root_is_a_fallback_for_planning_and_execution(tmp_path, with_output):
	from lftomo.pipeline import WindowConfig

	scan = tmp_path / "scan.yaml"
	scan.write_text(hdf5_scan(tmp_path).to_yaml())
	recon = normalization_recon()
	# Splitting an extent-sensitive filter across rows logs a warning during planning.
	recon.pipeline.append(StageConfig(kind="phase", algorithm="paganin_filter"))
	if with_output:
		recon.output_path = tmp_path / "output"
	pipeline = tmp_path / "pipeline.yaml"
	pipeline.write_text(recon.to_yaml())

	result, = run_reconstruction(pipeline, scan, metadata_root="metadata", window_config=WindowConfig(rows=1))

	root = recon.output_path if with_output else tmp_path / "metadata"
	record, = root.glob("recon_run*.jsonl")
	assert result.artifacts["run_record"] == record
	assert result.output_path == recon.output_path
	operator_log, = root.glob("imaging_log_*.txt")
	lines = operator_log.read_text()
	assert "Extent-sensitive" in lines
	assert "read.hdf5_dxchange" in lines
	assert not list(tmp_path.glob("imaging_log_*.txt"))
	if with_output:
		assert not (tmp_path / "metadata").exists()


def test_cli_records_each_run_without_an_output_directory(tmp_path):
	from lftomo.util.log import log

	log.set_logdir(tmp_path / "caller")
	scan_path = tmp_path / "scan.yaml"
	scan_path.write_text(hdf5_scan(tmp_path).to_yaml(), encoding="utf-8")
	pipeline_path = tmp_path / "pipeline.yaml"
	pipeline_path.write_text(normalization_recon().to_yaml(), encoding="utf-8")
	fixed = tmp_path / "script.jsonl"
	for count in (1, 2):
		result = CliRunner().invoke(main, [str(pipeline_path), str(scan_path), "--json-output", str(fixed)])
		assert result.exit_code == 0, result.output
		paths = list(tmp_path.glob("recon_run-*.jsonl"))
		assert len(paths) == count
		path, = [path for path in paths if str(path) in result.stdout]
		assert "run 0 [" in result.stdout and "TIME  |" in result.stdout
		assert all(line.startswith(("TIME  |", "STATUS|", "INFO  |", "WARN  |")) for line in result.stdout.splitlines())
		start, window, complete = _read_run_record(path)
		assert [start["event"], window["event"], complete["event"]] == ["start", "window", "complete"]
		assert start["output_path"] is start["recon_run"] is None
		assert window["output_files"] == []
		assert fixed.read_bytes().endswith(path.read_bytes())
	assert len(list(_read_run_record(fixed))) == 6
	operator_log, = tmp_path.glob("imaging_log_*.txt")
	assert all(str(path) in operator_log.read_text() for path in paths)
	log.write("Caller", "after the sweep")
	caller_log, = (tmp_path / "caller").glob("imaging_log_*.txt")
	assert [step for step, _ in _time_lines(caller_log.read_text())] == ["Caller"]


@pytest.mark.system
def test_interrupted_run_preserves_completed_windows(tmp_path, directional_scan):  # noqa: F811
	from lftomo.pipeline import WindowConfig
	from lftomo.util.log import log

	pipeline = _reconstruct_and_write(tmp_path / "pipeline.yaml", _NEGATIVE_LOG)
	output = tmp_path / "output"
	path = output / "recon_run.jsonl"
	prefixes = []

	def interrupt(phase, index, stage, error, window):
		if phase == "started" and stage.name == "write.tiff_slices":
			prefixes.append(path.read_bytes())
			if window.pos.Y:
				raise KeyboardInterrupt

	with pytest.raises(KeyboardInterrupt):
		run_reconstruction(pipeline, directional_scan, output, stage_observer=interrupt, window_config=WindowConfig(rows=8))
	log.write("Caller", "after interruption")
	caller_log, = tmp_path.glob("imaging_log_*.txt")
	assert [step for step, _ in _time_lines(caller_log.read_text())] == ["Caller"]
	start, window, failed = _read_run_record(path)
	assert [entry["event"] for entry in (start, window, failed)] == ["start", "window", "failed"]
	assert failed["error_type"] == "KeyboardInterrupt"
	assert window["extent"]["Y"] == [0, 8, 1]
	assert window["center"] == 7.5
	assert len(window["output_files"]) == 8
	assert all(Path(name).is_file() for name in window["output_files"])
	lines = path.read_bytes().splitlines(keepends=True)
	assert prefixes == [lines[0], lines[0] + lines[1]]
	# A kill instead of an orderly exception can leave an incomplete final write.
	torn = tmp_path / "torn.jsonl"
	torn.write_bytes(prefixes[1] + b'{"event": "comp')
	assert list(_read_run_record(torn)) == [start, window]


@pytest.mark.integration
def test_gpu_cli_records_cuda_gridrec_outputs_and_logs_plan(tmp_path):
	from tests.fixtures.tier1 import flat_dark_frames, projection_stack
	from tests.support import cuda_gridrec_engine as _cuda_engine

	_cuda_engine()
	size, theta, columns = 4, 24, 31
	flats, darks = flat_dark_frames(size=columns, n_flats=2, gain=10000, dark_level=20)
	transmission = np.exp(-0.7 * projection_stack(size=columns, n_projections=theta))
	counts = np.rint(darks[0] + transmission * (flats[0] - darks[0])).astype(np.uint16)
	counts, flats, darks = (values[..., :size, :] for values in (counts, flats, darks))
	data_path = tmp_path / "scan.h5"
	with h5py.File(data_path, "w") as handle:
		handle.create_dataset("exchange/data", data=counts)
		handle.create_dataset("exchange/data_white", data=flats)
		handle.create_dataset("exchange/data_dark", data=darks)
	document = scan_document(str(data_path))
	document["n_projections"] = document["acquisition"]["n_projections"] = theta
	document["detector"].update(rows=size, columns=columns)
	scan_path = tmp_path / "scan.yaml"
	write_yaml(scan_path, document)
	pipeline_path = tmp_path / "pipeline.yaml"
	write_yaml(pipeline_path, {"process_workers": 1, "pipeline": [
		{"kind": "read", "algorithm": "hdf5_dxchange"},
		{"kind": "normalize", "algorithm": "weighted"},
		{"kind": "phase", "algorithm": "negative_log"},
		{"kind": "recon", "algorithm": "gridrec_cuda", "params": {"center": columns / 2, "lateral_pad": 4}},
		{"kind": "write", "algorithm": "tiff_slices"},
	]})

	result = CliRunner().invoke(main, [
		str(pipeline_path), str(scan_path), "--output", str(tmp_path / "output"), "--gpu", "--json-output", str(tmp_path / "gpu.jsonl"),
	])

	assert result.exit_code == 0, result.output
	start, window, complete = _read_run_record(tmp_path / "gpu.jsonl")
	assert len(window["output_files"]) == size
	assert window["center"] == columns / 2
	assert "recon.gridrec_cuda" in result.stdout


def test_plain_runner_executes_algorithm_candidates_with_stable_outputs(tmp_path, monkeypatch):
	data_path = tmp_path / "scan.h5"
	with h5py.File(data_path, "w") as handle:
		handle.create_dataset("exchange/data", data=np.ones((3, 2, 4), dtype=np.float32))
		handle.create_dataset("exchange/data_white", data=np.full((2, 2, 4), 2, dtype=np.float32))
		handle.create_dataset("exchange/data_dark", data=np.zeros((2, 2, 4), dtype=np.float32))
	scan_path = tmp_path / "scan.yaml"
	write_yaml(scan_path, scan_document(str(data_path)))
	pipeline_path = tmp_path / "pipeline.yaml"
	write_yaml(pipeline_path, {
		"output_path": str(tmp_path / "output"),
		"pipeline": [
			{
				"id": "read",
				"kind": "read",
				"algorithm": "hdf5_dxchange",
				"params": {"order": "projection", "calibration_policy": "required"},
			},
			{"id": "normalize", "kind": "normalize", "algorithm": "weighted"},
			{
				"id": "stripe",
				"kind": "stripe",
				"sweep": {
					"kind": "cases",
					"cases": [
						{"name": "sort", "algorithm": "vo_sort", "params": {"size": 3}},
						{"name": "dead", "algorithm": "vo_dead", "params": {"size": 5, "snr": 2}},
					],
				},
			},
		],
	})
	monkeypatch.setattr("lftomo.runner.Pipeline.run", lambda self, state: state)

	results = run_reconstruction(pipeline_path, scan_path)

	assert len(results) == 2
	assert results[0].parameters["stage[stripe].algorithm"] == "vo_sort"
	assert results[1].parameters["stage[stripe].algorithm"] == "vo_dead"
	assert results[0].candidate_key != results[1].candidate_key
	assert results[0].output_path.name == f"candidate-{results[0].candidate_key[:16]}"
	assert results[1].output_path.name == f"candidate-{results[1].candidate_key[:16]}"
	assert all(
			stage.get("sweep") is None
			for result in results
			for stage in result.resolved_recon["pipeline"]
		)
	assert Recon.model_validate(results[0].resolved_recon)


@pytest.fixture
def tiff_stack_scan(tmp_path):
	"""The directional phantom as a stack of TIFF files with four legacy flat-field maps."""

	from tests.fixtures.tier1 import flat_dark_frames, projection_stack

	size, theta, columns = 16, 13, 15
	flats, darks = flat_dark_frames(size=size, n_flats=2, gain=10000, dark_level=20)
	transmission = np.exp(-0.7 * projection_stack(size=size, n_projections=theta))
	projections = np.rint(darks[0] + transmission * (flats[0] - darks[0]))[..., :columns].astype(np.uint16)
	folder = tmp_path / "tiff_projections"
	folder.mkdir()
	for index, image in enumerate(projections):
		tf.imwrite(folder / f"proj_{index:03d}.tif", image, rowsperstrip=3)
	maps = []
	for name, values in (("pre_gain", flats[0]), ("post_gain", flats[1]), ("pre_dark", darks[0]), ("post_dark", darks[1])):
		tf.imwrite(tmp_path / f"{name}.tif", values[:, :columns].astype(np.float32))
		maps.append(str(tmp_path / f"{name}.tif"))
	scan_path = tmp_path / "tiff_scan.yaml"
	write_yaml(scan_path, {
		"energy_keV": 20, "pixel_size_um": 1, "ssd_cm": 10, "n_projections": theta, "degrees_per_fov": 180,
		"detector": {"pixel_size_um": 1, "rows": size, "columns": columns},
		"acquisition": {"n_projections": theta, "rotation_end_deg": 180},
		"projections": {"format": "tiff_stack", "path": str(folder), "pattern": "proj_*.tif"},
		"metadata": {"flat_fields": maps},
	})
	return scan_path


def _cuda_projection_pipeline(path, *, device="cuda", order="projection", workers=1, reconstruct=True):
	"""Read a TIFF stack, then a CUDA projection span; optionally reconstruct and write each slice."""

	write_yaml(path, {"process_workers": workers, "pipeline": [
		{"kind": "read", "algorithm": "tiff_stack", "params": {"order": order}},
		{"kind": "normalize", "algorithm": "weighted", "params": {"device": device}},
		{"kind": "filter", "algorithm": "zinger", "params": {"device": device}},
		{"kind": "phase", "algorithm": "paganin_filter", "params": {
			"alpha": 0.5, "device": device, "precision": "float64",
		}},
		{"kind": "phase", "algorithm": "negative_log"},
		*([
			{"kind": "stripe", "algorithm": "vo_sort", "params": {"size": 3}},
			{"kind": "recon", "algorithm": "gridrec", "params": {"center": 7.5, "ncore": 1}},
			{"kind": "write", "algorithm": "tiff_slices", "params": {"naming_template": "slice_{slice:03d}.tif"}},
		] if reconstruct else []),
	]})
	return path


def _reads_at_spans(monkeypatch, fail_at=None):
	"""Record, as each CUDA projection span starts, how many window reads have allocated their raw buffer.

	With ``fail_at``, that span (counted from 1) raises instead of running.
	"""

	import lftomo.pipeline.execution as execution

	stream = execution._stream_cuda_projections
	reads = []

	def recorded(state, *args, **kwargs):
		reads.append(sum(
			event["role"] == "raw_staging" and event["action"] in ("allocate", "alias")
			for event in state.storage.allocation_events
		))
		if len(reads) == fail_at:
			raise RuntimeError(f"window {state.source_window.pos.Theta} failed")
		return stream(state, *args, **kwargs)

	monkeypatch.setattr(execution, "_stream_cuda_projections", recorded)
	return reads


@pytest.mark.system
@pytest.mark.integration
@pytest.mark.parametrize("order, workers", [("projection", 1), ("projection", 3), ("sinogram", 2)])
def test_cuda_projection_sweep_reads_each_next_window_during_the_span(
	tmp_path, monkeypatch, capsys, tiff_stack_scan, order, workers,
):
	"""Theta windows that read ahead reconstruct the slices of one Theta window, bit for bit.

	Each window's span starts after the next window's read has started.
	"""

	pytest.importorskip("cupy")
	from lftomo.pipeline import Backend, WindowConfig

	pipeline = _cuda_projection_pipeline(tmp_path / "pipeline.yaml", order=order, workers=workers)

	def run(output, theta):
		reads = _reads_at_spans(monkeypatch)
		run_reconstruction(
			pipeline, tiff_stack_scan, output, Backend(name="numpy", supports_gpu=True),
			window_config=WindowConfig(rows=6, theta=theta, axis="Theta"),
		)
		paths = sorted(output.glob("slice_*.tif"))
		return [path.name for path in paths], np.stack([tf.memmap(path, mode="r") for path in paths]), reads

	# One Theta window has no next read; four end with an edge window of one projection.
	whole = run(tmp_path / "whole", 13)
	assert "Read ahead" not in capsys.readouterr().out
	assert whole[2] == [1]
	windowed = run(tmp_path / "windowed", 4)
	assert "Read ahead" in capsys.readouterr().out
	assert windowed[2] == [2, 3, 4, 4]
	assert windowed[0] == whole[0] == [f"slice_{row:03d}.tif" for row in range(16)]
	assert np.ptp(whole[1]) > 0
	np.testing.assert_array_equal(windowed[1], whole[1])


@pytest.mark.system
@pytest.mark.integration
@pytest.mark.parametrize("device, theta", [("cuda", 4), ("cuda", 13), ("cpu", 4)])
def test_shared_memory_preflight_counts_the_window_read_ahead(
	tmp_path, monkeypatch, capsys, tiff_stack_scan, device, theta,
):
	"""A second buffer is optional. Only a run below the ordinary peak must fail."""

	if device == "cuda":
		pytest.importorskip("cupy")
	from lftomo.pipeline import Backend, WindowConfig

	peaks, room = _shm_preflight(monkeypatch)
	pipeline = _cuda_projection_pipeline(tmp_path / "pipeline.yaml", device=device, reconstruct=False)
	window_config = WindowConfig(theta=theta, axis="Theta")
	result, = run_reconstruction(
		pipeline, tiff_stack_scan, backend=Backend(name="numpy", supports_gpu=True), window_config=window_config,
	)
	peak, = peaks
	measured = result.artifacts["measured_shared_memory_bytes"]
	# Windows run in one order here, which the check replays exactly.
	assert measured == peak
	planned = result.artifacts["shared_memory_check"]["planned"]
	assert (planned < peak) is (theta < 13)
	if theta < 13:
		room["available"] = planned
		fallback, = run_reconstruction(
			pipeline, tiff_stack_scan, backend=Backend(name="numpy", supports_gpu=True), window_config=window_config,
		)
		assert "Insufficient shared memory for a second raw buffer" in capsys.readouterr().out
		assert fallback.artifacts["measured_shared_memory_bytes"] == planned
		assert fallback.artifacts["shared_memory_check"]["total"] == planned
	room["available"] = planned - 1
	with pytest.raises(MemoryError) as error:
		run_reconstruction(
			pipeline, tiff_stack_scan, backend=Backend(name="numpy", supports_gpu=True), window_config=window_config,
		)
	assert _peak_parts(str(error.value)) == {"planned": planned}


@pytest.mark.system
@pytest.mark.parametrize("source", ["tiff_stack", "hdf5_dxchange"])
@pytest.mark.parametrize("device, rows, center, padded", [
	("cpu", 4, False, True),
	("cpu", 3, True, True),
	("cpu", 3, False, False),
	("cuda", 3, False, True),
])
def test_read_ahead_matches_serial_reconstruction(
	tmp_path, monkeypatch, tiff_stack_scan, directional_scan, source, device, rows, center, padded,  # noqa: F811
):
	"""Compare the same windows with and without early reads, including a shorter last window."""

	import lftomo.runner as runner
	import lftomo.pipeline.execution as execution
	from lftomo.pipeline import Backend, WindowConfig

	tomopy = pytest.importorskip("tomopy")
	if device == "cuda":
		pytest.importorskip("cupy")
		# More than two batches exercise a refill while the span still reads later projections.
		monkeypatch.setattr(execution, "_CUDA_BATCH_BYTES", 1)
	scan = tiff_stack_scan if source == "tiff_stack" else directional_scan
	stages = [
		{"kind": "read", "algorithm": source},
		{"kind": "normalize", "algorithm": "weighted", "params": {"device": device}},
		_SLOPE_PAGANIN if padded else _NEGATIVE_LOG,
	]
	params = {"center": 7.5, "ncore": 1}
	if center:
		monkeypatch.setattr(tomopy, "find_center_pc", lambda *args, **kwargs: 7.5)
		stages.append({"kind": "center", "algorithm": "pc"})
		params.pop("center")
	stages.extend([
		{"kind": "recon", "algorithm": "gridrec", "params": params},
		{"kind": "write", "algorithm": "tiff_slices", "params": {"naming_template": "slice_{slice:03d}.tif"}},
	])
	pipeline = tmp_path / "pipeline.yaml"
	write_yaml(pipeline, {"process_workers": 2, "pipeline": stages})

	def run(output):
		result, = run_reconstruction(
			pipeline, scan, output, backend=Backend(name="numpy", supports_gpu=device == "cuda"),
			window_config=WindowConfig(rows=rows),
		)
		peak = result.artifacts["shared_memory_check"]["total"]
		assert result.artifacts["measured_shared_memory_bytes"] <= peak
		return peak, np.stack([tf.memmap(path, mode="r") for path in sorted(output.glob("slice_*.tif"))])

	peak, ahead = run(tmp_path / "ahead")
	monkeypatch.setattr(runner, "_reads_ahead", lambda *args: ())
	serial_peak, serial = run(tmp_path / "serial")
	assert ahead.shape[0] == 16 and np.ptp(serial) > 0
	np.testing.assert_array_equal(ahead, serial)
	if rows == 4:
		assert peak == serial_peak


def _record_window_events(events):
	def observe(phase, index, stage, error, source_window):
		events.append((phase, stage.name, source_window.pos.Theta))
	return observe


@pytest.mark.system
def test_hdf5_read_ahead_reports_a_missing_external_file_in_its_own_window(
	tmp_path, directional_scan,  # noqa: F811
):
	"""The last five frames are offline. A worker can still read the first two windows."""

	from lftomo.pipeline import WindowConfig

	with h5py.File(tmp_path / "scan.h5", "r+") as handle:
		data = handle["exchange/data"][...]
		del handle["exchange/data"]
		first = tmp_path / "first.raw"
		data[:8].tofile(first)
		handle.create_dataset("exchange/data", shape=data.shape, dtype=data.dtype, external=[
			(str(first), 0, data[:8].nbytes), (str(tmp_path / "missing.raw"), 0, data[8:].nbytes),
		])

	pipeline = tmp_path / "pipeline.yaml"
	write_yaml(pipeline, {"process_workers": 2, "pipeline": [
		{"kind": "read", "algorithm": "hdf5_dxchange"},
		{"kind": "normalize", "algorithm": "weighted"},
		_NEGATIVE_LOG,
	]})
	events = []
	with pytest.raises(OSError, match="external"):
		run_reconstruction(
			pipeline, directional_scan, stage_observer=_record_window_events(events),
			window_config=WindowConfig(theta=4, axis="Theta"),
		)
	assert [start for phase, name, start in events if phase == "completed" and name == "phase.negative_log"] == [0, 4]
	assert events[-1] == ("failed", "read.hdf5_dxchange", 8)


@pytest.mark.system
@pytest.mark.integration
@pytest.mark.parametrize("fault", ["truncated", "other_shape"])
def test_a_failed_read_ahead_is_raised_by_its_own_window(tmp_path, monkeypatch, tiff_stack_scan, fault):
	"""A read started during an earlier window fails in its own window, after the earlier ones finish.

	A truncated file fails in a worker; a file of another shape fails while
	the coordinator starts the read, during the window before.
	"""

	pytest.importorskip("cupy")
	from lftomo.pipeline import Backend, WindowConfig

	pipeline = _cuda_projection_pipeline(tmp_path / "pipeline.yaml", workers=2, reconstruct=False)
	broken = tmp_path / "tiff_projections" / "proj_009.tif"
	if fault == "truncated":
		with tf.TiffFile(broken) as handle:
			end = handle.pages[0].dataoffsets[0] + 64
		with open(broken, "r+b") as handle:
			handle.truncate(end)
		message = "ends before the image rows"
	else:
		tf.imwrite(broken, np.zeros((15, 16), dtype=np.uint16))
		message = "TIFF files must have one shape and dtype"
	events = []
	reads = _reads_at_spans(monkeypatch)
	with pytest.raises(ValueError, match=message):
		run_reconstruction(
			pipeline, tiff_stack_scan, backend=Backend(name="numpy", supports_gpu=True),
			stage_observer=_record_window_events(events), window_config=WindowConfig(theta=4, axis="Theta"),
		)
	stages = ["read.tiff_stack", "normalize.weighted", "filter.zinger", "phase.paganin_filter", "phase.negative_log"]
	finished = [(name, start) for phase, name, start in events if phase == "completed"]
	assert finished == [(name, start) for start in (0, 4) for name in stages]
	assert events[-1] == ("failed", "read.tiff_stack", 8)
	# The read of window 8 had started before window 4's span.
	assert reads == [2, 3]


@pytest.mark.system
@pytest.mark.integration
def test_a_window_error_precedes_the_next_window_read_it_started(tmp_path, monkeypatch, tiff_stack_scan):
	"""A window that fails raises its own error, not that of the next window's read, which stops."""

	pytest.importorskip("cupy")
	from lftomo.pipeline import Backend, WindowConfig

	pipeline = _cuda_projection_pipeline(tmp_path / "pipeline.yaml", workers=2, reconstruct=False)
	broken = tmp_path / "tiff_projections" / "proj_009.tif"
	with tf.TiffFile(broken) as handle:
		end = handle.pages[0].dataoffsets[0] + 64
	with open(broken, "r+b") as handle:
		handle.truncate(end)
	reads = _reads_at_spans(monkeypatch, fail_at=2)
	events = []
	with pytest.raises(RuntimeError, match="window 4 failed"):
		run_reconstruction(
			pipeline, tiff_stack_scan, backend=Backend(name="numpy", supports_gpu=True),
			stage_observer=_record_window_events(events), window_config=WindowConfig(theta=4, axis="Theta"),
		)
	# Window 8's read, of the truncated file, had started when window 4 failed.
	assert reads == [2, 3]
	assert ("started", "read.tiff_stack", 8) not in events
