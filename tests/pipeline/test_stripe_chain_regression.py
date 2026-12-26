"""Regression guards for ordered, bounded stripe-removal chains."""

from pathlib import Path
import threading
import time

import numpy as np
import pytest

from lftomo.config import Acquisition, Detector, Recon, Scan, StageConfig, TIFFStackProjections
from lftomo.pipeline import (
	LocalArray,
	DataDomain,
	ExecutionKind,
	Pipeline,
	PipelineRunContext,
	PipelineState,
	PRESERVE,
)
from lftomo.pipeline.stages import (
	AllOfTheStripeStage,
	FourierWaveletStripeStage,
	VoDeadStripeStage,
	VoFamilyStripeStage,
	VoLargeStripeStage,
	VoSortStripeStage,
)
from lftomo.runner import load_recon
from lftomo.util.shapes import ProjOrder, SinoOrder
from tests.sample_data import attach_source_geometry


def _scan(theta: int, rows: int = 6, columns: int = 32) -> Scan:
	return Scan(
		energy_keV=20,
		pixel_size_um=1,
		n_projections=theta,
		degrees_per_fov=180,
		detector=Detector(pixel_size_um=1, rows=rows, columns=columns),
		acquisition=Acquisition(n_projections=theta, rotation_end_deg=180),
		projections=TIFFStackProjections(format="tiff_stack", path="projections"),
	)


def _fixture(theta: int = 32, rows: int = 6, columns: int = 32) -> np.ndarray:
	rng = np.random.default_rng(912)
	data = 1 + 0.02 * rng.standard_normal((theta, rows, columns), dtype=np.float32)
	data[:, :, columns // 3] *= 4
	data[:, :, columns // 2] *= 0.1
	return data


def _state(array: np.ndarray, layout: type, **geometry) -> PipelineState:
	theta = array.shape[0] if layout is ProjOrder else array.shape[1]
	rows = array.shape[1] if layout is ProjOrder else array.shape[0]
	return attach_source_geometry(
		working_array=LocalArray(array, layout(*array.shape)),
		scan=_scan(theta, rows, array.shape[2]),
		recon=Recon(pipeline=[StageConfig(kind="test")]),
		domain=DataDomain.ATTENUATION,
		**geometry,
	)


def _pipeline(stages, layout, *, workers=1):
	return Pipeline(
		stages,
		initial_layout=layout,
		initial_domain=DataDomain.ATTENUATION,
		bounded_workers=workers,
	)


def _fw_vo():
	return [
		FourierWaveletStripeStage(level=2, wname="db2", sigma=2),
		VoSortStripeStage(size=5),
	]


def test_r254_canonical_authors_fourier_wavelet_then_vo_sort():
	path = Path(__file__).parents[2] / "lftomo" / "pipelines" / "r254-canonical.yaml"
	recon, _ = load_recon(path)

	assert [
		stage.algorithm for stage in recon.pipeline if stage.kind == "stripe"
	] == ["fw", "vo_sort"]


def test_real_fw_vo_chain_uses_unit_views_and_matches_contiguous_sinograms(monkeypatch):
	projection = _fixture()
	sinogram = projection.transpose(1, 0, 2).copy()
	scratch = []
	stages = _fw_vo()
	original = stages[0].run_sinogram

	def record_scratch(row, state):
		assert "_sinogram_row_index" not in state.artifacts
		scratch.append((row.shape, row.nbytes, row.flags.c_contiguous, np.shares_memory(row, projection)))
		return original(row, state)

	monkeypatch.setattr(stages[0], "run_sinogram", record_scratch)
	bounded = _pipeline(stages, ProjOrder)
	contiguous = _pipeline(_fw_vo(), SinoOrder)
	bounded.run(_state(projection, ProjOrder))
	contiguous.run(_state(sinogram, SinoOrder))

	assert [(segment.start, segment.stop, segment.kind) for segment in bounded.plan.segments] == [
		(0, 2, ExecutionKind.BOUNDED_SINOGRAM),
	]
	assert len(scratch) == projection.shape[1]
	assert {item[0] for item in scratch} == {(projection.shape[0], projection.shape[2])}
	assert max(item[1] for item in scratch) < projection.nbytes
	assert all(not item[2] and item[3] for item in scratch)
	assert all(not step.materializations for step in bounded.plan.steps)
	np.testing.assert_allclose(
		projection, sinogram.transpose(1, 0, 2), rtol=1e-6, atol=1e-6,
	)


def test_reversing_non_commuting_fw_vo_chain_changes_the_result():
	authored = _fixture()
	reversed_order = authored.copy()
	_pipeline(_fw_vo(), ProjOrder).run(_state(authored, ProjOrder))
	_pipeline([
		VoSortStripeStage(size=5),
		FourierWaveletStripeStage(level=2, wname="db2", sigma=2),
	], ProjOrder).run(_state(reversed_order, ProjOrder))

	assert not np.allclose(authored, reversed_order, rtol=1e-6, atol=1e-6)


def test_vo_family_preserves_its_authored_order_and_matches_contiguous(monkeypatch):
	import lftomo.prep.stripe as stripe_module

	projection = _fixture()
	sinogram = projection.transpose(1, 0, 2).copy()
	order = ("remove_sort_vo", "remove_dead_vo", "remove_large_vo")
	bounded_stage = VoFamilyStripeStage(order=order, size=5, snr=2, norm=False)
	contiguous_stage = VoFamilyStripeStage(order=order, size=5, snr=2, norm=False)
	_pipeline([bounded_stage], ProjOrder).run(_state(projection, ProjOrder))
	_pipeline([contiguous_stage], SinoOrder).run(_state(sinogram, SinoOrder))
	np.testing.assert_allclose(
		projection, sinogram.transpose(1, 0, 2), rtol=1e-6, atol=1e-6,
	)

	calls = []
	monkeypatch.setattr(stripe_module, "_remove_sort_array", lambda *_args, **_kwargs: calls.append("remove_sort_vo"))
	monkeypatch.setattr(stripe_module, "_remove_dead_array", lambda *_args, **_kwargs: calls.append("remove_dead_vo"))
	monkeypatch.setattr(stripe_module, "_remove_large_array", lambda *_args, **_kwargs: calls.append("remove_large_vo"))
	bounded_stage.run_sinogram(np.ones((8, 8), dtype=np.float32), _state(_fixture(), ProjOrder))
	assert calls == list(order)


def test_full_array_stripe_stage_is_a_predictable_segment_barrier(monkeypatch):
	projection = _fixture()
	gathers = []
	monkeypatch.setattr(
		"tomopy.remove_all_stripe",
		lambda data, **_kwargs: np.asarray(data) + np.float32(0.125),
	)
	stages = [
		FourierWaveletStripeStage(level=2, wname="db2", sigma=2),
		AllOfTheStripeStage(snr=2, la_size=5, sm_size=3),
		VoSortStripeStage(size=5),
	]
	for stage in (stages[0], stages[2]):
		original = stage.run_sinogram
		monkeypatch.setattr(stage, "run_sinogram", lambda row, state, run=original:
			gathers.append(row.shape) or run(row, state))
	pipeline = _pipeline(stages, ProjOrder)
	pipeline.run(_state(projection, ProjOrder))

	assert [(item.start, item.stop, item.kind) for item in pipeline.plan.segments] == [
		(0, 1, ExecutionKind.BOUNDED_SINOGRAM),
		(1, 2, ExecutionKind.SEQUENTIAL),
		(2, 3, ExecutionKind.BOUNDED_SINOGRAM),
	]
	assert gathers == [(projection.shape[0], projection.shape[2])] * projection.shape[1] * 2
	assert np.isfinite(projection).all()


def test_ndarray_real_chain_uses_one_live_scratch():
	activity = {"lock": threading.Lock(), "current": 0, "peak": 0}
	stage = VoDeadStripeStage(snr=2, size=5, norm=False)
	original = stage.run_sinogram

	def tracked(sinogram, state):
		with activity["lock"]:
			activity["current"] += 1
			activity["peak"] = max(activity["peak"], activity["current"])
		time.sleep(0.005)
		try:
			return original(sinogram, state)
		finally:
			with activity["lock"]:
				activity["current"] -= 1

	stage.run_sinogram = tracked
	projection = _fixture(rows=8)
	_pipeline([stage, VoSortStripeStage(size=5)], ProjOrder, workers=2).run(
		_state(projection, ProjOrder)
	)

	assert activity["peak"] == 1
	row_scratch_bytes = projection.shape[0] * projection.shape[2] * projection.dtype.itemsize
	assert activity["peak"] * row_scratch_bytes < projection.nbytes


def _managed_vo_chain(workers: int):
	projection = _fixture(rows=4)
	scan = _scan(projection.shape[0], projection.shape[1], projection.shape[2])
	stages = [
		VoDeadStripeStage(snr=2, size=5, norm=False),
		VoLargeStripeStage(snr=2, size=5, drop_ratio=0.1, norm=True),
		VoSortStripeStage(size=5),
	]
	with PipelineRunContext(max_workers=workers) as context:
		working = context.storage.allocate(
			ProjOrder(*projection.shape), np.float32, role="normalized",
		)
		working.array()[...] = projection
		state = attach_source_geometry(
			working, scan, _state(projection, ProjOrder).recon,
			storage=context.storage, executor=context.executor,
			domain=DataDomain.ATTENUATION,
			y_start=7, physical_y=11,
		)
		result = Pipeline(
			stages, initial_layout=ProjOrder,
			initial_domain=DataDomain.ATTENUATION, bounded_workers=workers,
		).run(state)
		return (
			np.asarray(result.working_array).copy(),
			dict(result.artifacts["bounded_work_allocations"][0]),
			context.storage.allocation_events,
			dict(result.artifacts),
		)


@pytest.mark.system
def test_managed_vo_chain_allocates_row_indexed_work_once_and_matches_ndarray():
	expected = _fixture(rows=4)
	_pipeline([
		VoDeadStripeStage(snr=2, size=5, norm=False),
		VoLargeStripeStage(snr=2, size=5, drop_ratio=0.1, norm=True),
		VoSortStripeStage(size=5),
	], ProjOrder).run(_state(expected, ProjOrder))

	actual, report, events, artifacts = _managed_vo_chain(2)
	np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)
	assert report == {
		"scope": "window", "unit_axis": "Y", "units": 4,
		"buffers": [
			{
				"artifact_key": "_vo_float_work", "role": "vo_float_work",
				"shape": {"Y": 4, "Theta": 32, "X": 32},
				"dtype": np.dtype(np.float32).str, "bytes": 4 * 32 * 32 * 4, "per_worker": False,
			},
			{
				"artifact_key": "_vo_index_work", "role": "vo_index_work",
				"shape": {"Y": 4, "Theta": 32, "X": 32},
				"dtype": np.dtype(np.uint32).str, "bytes": 4 * 32 * 32 * 4, "per_worker": False,
			},
			{
				"artifact_key": "_vo_median_pad_work", "role": "vo_median_pad_work",
				"shape": {"Y": 4, "Theta": 32, "X": 36},
				"dtype": np.dtype(np.float32).str, "bytes": 4 * 32 * 36 * 4, "per_worker": False,
			},
		],
		"managed_bytes": 2 * 4 * 32 * 32 * 4 + 4 * 32 * 36 * 4,
		"allocation_count": 3,
		"indexing": "buffer_sample_ordinals",
	}
	work_events = [
		event for event in events
		if event["role"] in {
			"vo_float_work", "vo_index_work", "vo_median_pad_work",
		}
	]
	assert [event["action"] for event in work_events] == [
		"allocate", "allocate", "allocate", "retire", "retire", "retire",
	]
	assert "_vo_float_work" not in artifacts
	assert "_vo_index_work" not in artifacts
	assert "_vo_median_pad_work" not in artifacts
	assert "_sinogram_row_index" not in artifacts


@pytest.mark.system
def test_managed_vo_allocation_is_independent_of_worker_count():
	one, one_report, _events, _artifacts = _managed_vo_chain(1)
	two, two_report, _events, _artifacts = _managed_vo_chain(2)

	assert one_report == two_report
	np.testing.assert_allclose(one, two, rtol=1e-6, atol=1e-6)


@pytest.mark.system
@pytest.mark.parametrize("layout", [ProjOrder, SinoOrder])
def test_managed_theta_mirror_chain_matches_direct_arrays(layout):
	projection = _fixture(rows=4)
	data = projection if layout is ProjOrder else projection.transpose(1, 0, 2).copy()
	stages = [
		FourierWaveletStripeStage(level=2, wname="db2", sigma=2, theta_mirror=True),
		FourierWaveletStripeStage(level=3, wname="db2", sigma=1, theta_mirror=True),
	]
	expected = data.copy()
	_pipeline(stages, layout).run(_state(expected, layout))
	with PipelineRunContext(max_workers=2) as context:
		working = context.storage.allocate(layout(*data.shape), data.dtype, role="normalized")
		working.array()[...] = data
		source = _state(data, layout)
		state = attach_source_geometry(
			working, source.scan, source.recon, storage=context.storage,
			executor=context.executor, domain=DataDomain.ATTENUATION,
		y_start=7, physical_y=11)
		result = _pipeline(stages, layout, workers=2).run(state)
		np.testing.assert_array_equal(np.asarray(result.working_array), expected)


@pytest.mark.parametrize("stage", [
	FourierWaveletStripeStage(level=2),
	VoDeadStripeStage(size=5),
	VoSortStripeStage(size=5),
	VoFamilyStripeStage(size=5),
])
def test_chain_participant_contracts_preserve_layout_domain_and_mutate(stage):
	contract = stage.contract
	assert contract.accepts == (SinoOrder,)
	assert contract.prefers is SinoOrder
	assert contract.produces is PRESERVE
	assert contract.produces_domain is PRESERVE
	assert contract.bounded_views_from == (ProjOrder,)
	assert contract.mutates_input is True


@pytest.mark.integration
@pytest.mark.parametrize("layout", [ProjOrder, SinoOrder])
def test_cuda_vo_chain_preserves_cpu_results_and_transfers_one_row(layout):
	pytest.importorskip("cupy")
	from lftomo.pipeline.core import Backend
	from lftomo.pipeline.planning import ExecutionKind
	from lftomo.pipeline.stages.stripe import VoDeadStripeStage, VoLargeStripeStage

	projected = _fixture()
	array = projected if layout is ProjOrder else projected.transpose(1, 0, 2).copy()
	expected = array.copy()
	def stages(device):
		return [
			VoDeadStripeStage(size=5, norm=False, device=device),
			VoLargeStripeStage(size=5, device=device),
			VoSortStripeStage(size=5, device=device),
		]
	_pipeline(stages("cpu"), layout).run(_state(expected, layout))
	events = []
	Pipeline(stages("cuda"), initial_layout=layout, initial_domain=DataDomain.ATTENUATION,
		backend=Backend(name="numpy", supports_gpu=True), execution_observer=events.append,
	).run(_state(array, layout))
	np.testing.assert_allclose(array, expected, rtol=3e-5, atol=2e-6)
	assert len(events) == 2 and events[-1].span.kind is ExecutionKind.CUDA_SINOGRAM
	assert {r.metric:r.value for r in events[-1].resource_observations} == {
		"host_to_device": array.nbytes, "device_to_host": array.nbytes,
	}
