"""A projection FFT, row correction and projection FFT in one authored Stage."""

from dataclasses import replace
from operator import add
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from lftomo.pipeline import (
	BoundedWorkRequest, BufferSpec, DataDomain, MultiStepStage, PadRequirement, Pipeline, StageContract,
	StageParams, StageStep, StepReduction, WindowConfig, resolve_streaming_segments,
)
from lftomo.pipeline.domains import PRESERVE
from lftomo.pipeline.stages import GridrecStage, STAGE_REGISTRY, register_stage
from lftomo.runner import _read_run_record, load_recon, plan_run, run_reconstruction
from lftomo.util.shapes import ProjOrder, ReconOrder, Y
from tests.fixtures.tier1 import projection_stack
from tests.support import streaming_scan, stripe_chain_state, write_yaml


_PROJECTION = StageContract(window_axes=("Theta",), required_window_axis="Theta", requires_full_axes=("X", "Y"))
_ROW = StageContract(window_axes=("Y",), required_window_axis="Y", requires_full_axes=("Theta", "X"))
_ENERGY = StepReduction("energy", add, np.sqrt)


def _filter(image):
	spectrum = np.fft.rfft2(image)
	spectrum[..., 1:, 1:] *= 0.5
	return np.fft.irfft2(spectrum, s=image.shape[-2:], axes=(-2, -1))


def _retrieve(state):
	index = state.work_index()
	baseline = state.artifacts["baseline"].array()[index]
	baseline[:] = _filter(np.asarray(state.working_array)[index])
	return {"energy": float(np.sum(baseline ** 2))}


def _correct(state):
	index = state.work_index()
	baseline = state.artifacts["baseline"].array()[index]
	mean = baseline.mean(axis=state.layout.axis_of("Theta"), keepdims=True)
	state.artifacts["correction"].array()[index] = baseline - mean
	return {"energy": float(np.sum(baseline ** 2))}


def _finish(state):
	index = state.work_index()
	result = np.asarray(state.working_array)[index]
	result[:] = state.artifacts["baseline"].array()[index] - _filter(state.artifacts["correction"].array()[index])
	return {"energy": float(np.sum(result ** 2))}


class _FilterStage(MultiStepStage):
	name = "phase.test_fft"
	contract = StageContract(
		accepts=(ProjOrder,), produces=PRESERVE, mutates_input=True,
		produces_domain=DataDomain.ATTENUATION, produces_artifacts=("energy",),
	)

	def steps(self):
		return (
			StageStep("retrieve", _retrieve, _PROJECTION, ("working_array",), ("baseline",), (_ENERGY,)),
			StageStep("correct", _correct, _ROW, ("baseline",), ("correction",), (_ENERGY,)),
			StageStep("finish", _finish, _PROJECTION, ("baseline", "correction"), ("working_array",), (_ENERGY,)),
		)

	def bounded_work_requests(self, input_spec):
		return tuple(
			BoundedWorkRequest(key, BufferSpec(input_spec.shape, dtype), key)
			for key, dtype in (("baseline", np.float64), ("correction", np.float32))
		)


def test_borrowed_array_runs_all_steps_and_retires_work():
	values = projection_stack(size=8, n_projections=7).astype(np.float32)
	state = stripe_chain_state(values.copy(), ProjOrder)
	Pipeline([_FilterStage()]).run(state)
	baseline = _filter(values).astype(np.float64)
	correction = (baseline - baseline.mean(axis=0, keepdims=True)).astype(np.float32)
	expected = (baseline - _filter(correction)).astype(np.float32)
	np.testing.assert_allclose(state.working_array, expected)
	np.testing.assert_allclose(state.artifacts["energy"], [
		np.linalg.norm(baseline), np.linalg.norm(baseline), np.linalg.norm(expected),
	], rtol=1e-6)
	assert "baseline" not in state.artifacts and "correction" not in state.artifacts


def test_configured_iterations_keep_column_work_and_reduce_each_step():
	class Accumulate(_FilterStage):
		class Params(StageParams):
			count: int

		def steps(self):
			columns = StageContract(window_axes=("X",), required_window_axis="X")
			keys = ("working_array", "total")
			return (StageStep("add", self.add_column, columns, keys, keys, (_ENERGY,)),) * self.params.count

		def bounded_work_requests(self, input_spec):
			return (BoundedWorkRequest("total", input_spec.buffer_spec, "total", fill_value=0),)

		def add_column(self, state):
			index = state.work_index()
			data = np.asarray(state.working_array)[index]
			total = state.artifacts["total"].array()[index]
			total += data
			data[:] = total
			return {"energy": float(np.sum(data ** 2))}

	values = projection_stack(size=8, n_projections=7).astype(np.float32)
	state = stripe_chain_state(values.copy(), ProjOrder)
	Pipeline([Accumulate(count=3)]).run(state)
	np.testing.assert_array_equal(state.working_array, 4 * values)
	np.testing.assert_allclose(state.artifacts["energy"], np.linalg.norm(values) * np.array([1, 2, 4]), rtol=1e-6)


def test_failure_does_not_publish_partial_reductions_or_leave_scratch(monkeypatch):
	def fail(state):
		raise RuntimeError("row operation failed")

	monkeypatch.setitem(globals(), "_correct", fail)
	state = stripe_chain_state(projection_stack(size=8, n_projections=7).astype(np.float32), ProjOrder)
	with pytest.raises(RuntimeError, match="row operation failed"):
		Pipeline([_FilterStage()]).run(state)
	assert not {"energy", "baseline", "correction"}.intersection(state.artifacts)


def test_missing_producer_fails_before_execution():
	class MissingBaseline(_FilterStage):
		def steps(self):
			return super().steps()[1:]

	state = stripe_chain_state(projection_stack(size=8, n_projections=7).astype(np.float32), ProjOrder)
	with pytest.raises(ValueError, match="reads uninitialized work.*baseline"):
		Pipeline([MissingBaseline()]).run(state)


def test_segments_keep_authored_positions():
	stage = _FilterStage()
	segments = resolve_streaming_segments([stage], streaming_scan(), WindowConfig(theta=2, rows=3))
	assert [(s.start, s.stop, s.axis, s.stage_step_start, s.stage_step_stop) for s in segments] == [
		(0, 1, "Theta", None, 1), (0, 1, "Y", 1, 2), (0, 1, "Theta", 2, None),
	]


@patch.dict(STAGE_REGISTRY)
def _run_both(tmp_path, directional_scan, monkeypatch, stage):
	register_stage(stage.name, stage)
	path = tmp_path / "pipeline.yaml"
	write_yaml(path, {"process_workers": 2, "pipeline": [
		{"kind": "read", "algorithm": "hdf5_dxchange", "params": {
			"order": "projection", "calibration_policy": "required",
			"theta_start": 1, "theta_stop": 13, "theta_stride": 2, "y_start": 2, "y_stop": 15,
		}},
		{"kind": "normalize", "algorithm": "weighted"},
		{"kind": "phase", "algorithm": "test_fft"},
		{"kind": "recon", "algorithm": "gridrec", "params": {"center": 8.0, "ncore": 1}},
		{"kind": "write", "algorithm": "npy_volume"},
	]})

	# Compare the actual Stage output before Gridrec groups rows into pairs.
	before_gridrec = []
	original = GridrecStage.run

	def capture(self, state):
		index = tuple(state.source_window.internal.axis_slice(axis) for axis in state.layout.names)
		before_gridrec.append(np.asarray(state.working_array)[index].copy())
		return original(self, state)

	monkeypatch.setattr(GridrecStage, "run", capture)
	whole, = run_reconstruction(path, directional_scan, tmp_path / "whole")
	config = WindowConfig(rows=5, theta=4, axis="Theta", intermediate_root=tmp_path / "work", retain_intermediates=True)
	recon, _ = load_recon(path)
	(prepared,), _ = plan_run(recon, directional_scan, window_config=config)
	planned = prepared[4]["intermediate_storage"]["boundaries"]
	assert not config.intermediate_root.exists()
	windowed, = run_reconstruction(path, directional_scan, tmp_path / "windowed", window_config=config)
	assert planned == windowed.artifacts["intermediate_storage"]["boundaries"]
	np.testing.assert_array_equal(before_gridrec[0], np.concatenate(before_gridrec[1:], axis=1))
	assert whole.artifacts["intermediates"] == []
	return whole, windowed


@pytest.mark.system
def test_direction_changes_match_whole_and_charge_repeated_reads(tmp_path, directional_scan, monkeypatch):
	whole, windowed = _run_both(tmp_path, directional_scan, monkeypatch, _FilterStage)
	left = np.load(tmp_path / "whole" / "reconstruction.npy")
	right = np.load(tmp_path / "windowed" / "reconstruction.npy")
	assert left.shape[0] == 13
	np.testing.assert_allclose(left, right, rtol=1e-6, atol=1e-6)
	for result in (whole, windowed):
		timings = [
			t for record in _read_run_record(result.artifacts["run_record"]) if record["event"] == "window"
			for t in record["timings"] if t["step"] == _FilterStage.name
		]
		assert {(t["stage_step_index"], t["stage_step"]) for t in timings} == {
			(0, "retrieve"), (1, "correct"), (2, "finish"),
		}
	np.testing.assert_allclose(whole.artifacts["energy"], windowed.artifacts["energy"], rtol=1e-6)
	report = windowed.artifacts["intermediate_storage"]
	files = windowed.artifacts["intermediates"]
	assert [item.get("artifact_key") for item in files] == ["baseline", "correction", None]
	assert report["estimated_peak_bytes"] == sum(Path(item["path"]).stat().st_size for item in files)
	size = 6 * 13 * 15
	assert [b["payload_bytes"] for b in report["boundaries"]] == [size * 8, size * 4, size * 4]
	assert [b["estimated_read_bytes"] for b in report["boundaries"]] == [size * 8, size * 12, size * 4]
	# The Theta sweep holds the following raw HDF5 window alongside the current one.
	check = windowed.artifacts["shared_memory_check"]
	assert check["overlap"] > 0
	assert check["planned"] + check["overlap"] == windowed.artifacts["measured_shared_memory_bytes"]


def _smooth(state):
	y, = state.work_indices("Y")
	row = np.asarray(state.working_array)[:, y - 1:y + 2, :].mean(axis=1)
	state.artifacts["smooth"].array()[:, y, :] = row


def _remember(state):
	index = state.work_index()
	row = state.artifacts["smooth"].array()[index]
	np.asarray(state.working_array)[index] = row
	state.artifacts["gram"].array()[state.work_index(ReconOrder)] = row[:, 0].T @ row[:, 0]


def _project(state):
	image = np.asarray(state.working_array)[state.work_index()]
	image[:] = _filter(image)


def _restore(state):
	gram = state.artifacts["gram"].array()[state.work_index(ReconOrder)]
	np.asarray(state.working_array)[state.work_index()] += np.diag(gram[0])


class _PaddedStage(_FilterStage):
	contract = replace(_FilterStage.contract, produces_artifacts=())

	def steps(self):
		padded = replace(_ROW, required_pad=PadRequirement(fixed=Y(1)))
		return (
			StageStep("smooth", _smooth, padded, ("working_array",), ("smooth",)),
			StageStep("remember", _remember, _ROW, ("smooth",), ("working_array", "gram")),
			StageStep("project", _project, _PROJECTION, ("working_array",), ("working_array",)),
			StageStep("restore", _restore, _ROW, ("working_array", "gram"), ("working_array",)),
		)

	def bounded_work_requests(self, input_spec):
		return (
			BoundedWorkRequest("smooth", BufferSpec(input_spec.shape, np.float32), "smooth"),
			BoundedWorkRequest("gram", BufferSpec(ReconOrder.of(input_spec.shape), np.float32), "gram"),
		)


@pytest.mark.system
def test_row_context_and_two_live_outputs(tmp_path, directional_scan, monkeypatch):
	_, windowed = _run_both(tmp_path, directional_scan, monkeypatch, _PaddedStage)
	segments = windowed.artifacts["streaming_segments"]
	assert [s["axis"] for s in segments] == ["Theta", "Y", "Theta", "Y"]
	assert segments[1]["stage_step_stop"] == 2
	files = windowed.artifacts["intermediates"]
	assert [item.get("artifact_key") for item in files] == [None, "gram", None, None]
	assert np.load(files[1]["path"]).shape == (13, 15, 15)
	report = windowed.artifacts["intermediate_storage"]
	assert report["estimated_peak_bytes"] == sum(Path(item["path"]).stat().st_size for item in files)
	# Each of the three row windows reads one extra row on both sides.
	assert report["boundaries"][0]["estimated_read_bytes"] == 6 * (13 + 6) * 15 * 4
