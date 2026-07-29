import numpy as np
import builtins
import pytest
import sys
from types import ModuleType

from lftomo.config import Recon, StageConfig
from lftomo.pipeline import Backend, LocalArray, DataDomain, PRESERVE, Pipeline
from lftomo.pipeline.stages import (
	BronnikovAidedCorrectionFilterStage, BronnikovAidedCorrectionStage,
	STAGE_REGISTRY, create_stage,
)
from lftomo.util.shapes import ProjOrder, SinoOrder
from lftomo.pipeline.stages.phase import BACNonFiniteError
from lftomo.storage import PipelineRunContext
from tests.sample_data import attach_source_geometry, synthetic_scan


def _state(array, config, layout=SinoOrder, **geometry):
	shape = layout(*array.shape)
	return attach_source_geometry(
		working_array=LocalArray(array, shape),
		scan=synthetic_scan(shape.Theta),
		recon=Recon(pipeline=[config]),
		**geometry,
	)


@pytest.fixture
def hotopy_holo(monkeypatch):
	"""Provide only the optional module boundary exercised by the BAC Stage."""

	hotopy = ModuleType("hotopy")
	holo = ModuleType("hotopy.holo")
	hotopy.holo = holo
	monkeypatch.setitem(sys.modules, "hotopy", hotopy)
	monkeypatch.setitem(sys.modules, "hotopy.holo", holo)
	return holo


def test_bac_aliases_are_registered_and_process_each_projection(monkeypatch, hotopy_holo):
	config = StageConfig(
		kind="phase",
		algorithm="bronnikov_aided",
		params={"alpha": 2, "gamma": 1.25, "invert": True, "processes": 2},
	)
	working = np.arange(3 * 4 * 5, dtype=np.float32).reshape(3, 4, 5)
	before = working.copy()
	calls = []

	class FakeBAC:
		def __call__(self, image):
			assert np.shares_memory(image, working)
			calls.append((self.kernel.shape, self.gamma, self.device))
			return image + 2

	monkeypatch.setattr(hotopy_holo, "BronnikovAidedCorrection", FakeBAC, raising=False)
	stage = create_stage(config)
	result = Pipeline([stage]).run(_state(working, config))

	assert STAGE_REGISTRY["phase.bac"] is BronnikovAidedCorrectionStage
	assert STAGE_REGISTRY["phase.bronnikov_aided"] is BronnikovAidedCorrectionStage
	assert stage.contract.resources.cpu_thread_pool == "torch"
	assert BronnikovAidedCorrectionFilterStage(alpha=2).contract.resources.cpu_thread_pool is None
	assert calls == [((3, 5), 1.25, None)] * working.shape[1]
	assert np.asarray(result.working_array) is working
	np.testing.assert_array_equal(working, -(before + 2))


@pytest.mark.system
def test_published_bac_kernel_matches_the_hotopy_constructor():
	holo = pytest.importorskip("hotopy.holo")
	config = StageConfig(kind="phase", algorithm="bac", params={"alpha": 0.3})
	state = _state(np.ones((7, 2, 11), dtype=np.float32), config)
	stage = create_stage(config)
	stage.prepare_projections(state)
	expected = holo.BronnikovAidedCorrection((7, 11), alpha=0.3).kernel.numpy()
	np.testing.assert_array_equal(np.asarray(state.artifacts["bac_hotopy_kernel"]), expected)


def test_disabled_bac_is_noop(monkeypatch, hotopy_holo):
	original_import = builtins.__import__

	def without_torch(name, *args, **kwargs):
		if name == "torch" or name.startswith("torch."):
			raise AssertionError("disabled BAC must not import Torch")
		return original_import(name, *args, **kwargs)

	monkeypatch.setattr(builtins, "__import__", without_torch)
	config = StageConfig(
		kind="phase",
		algorithm="bac",
		params={"alpha": 2, "enabled": False},
	)
	working = np.ones((2, 3, 4), dtype=np.float32)
	monkeypatch.setattr(
		hotopy_holo,
		"BronnikovAidedCorrection",
		lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("must not construct")),
		raising=False,
	)

	stage = create_stage(config)
	result = Pipeline([stage]).run(_state(working, config))

	assert np.asarray(result.working_array) is working
	np.testing.assert_array_equal(working, 1)
	assert stage.contract.accepts_domain == (
		DataDomain.TRANSMISSION, DataDomain.ATTENUATION,
	)
	assert stage.contract.produces_domain is PRESERVE
	assert stage.contract.mutates_input is False
	assert stage.contract.resources.cpu_thread_pool is None


def test_bac_projection_order_processes_contiguous_projection_images(monkeypatch, hotopy_holo):
	config = StageConfig(
		kind="phase", algorithm="bac",
		params={"alpha": 2, "gamma": 1.25},
	)
	working = np.arange(4 * 3 * 5, dtype=np.float32).reshape(4, 3, 5)
	before = working.copy()
	shapes = []

	class FakeBAC:
		def __call__(self, image):
			assert image.flags.c_contiguous
			shapes.append(self.kernel.shape)
			return image + 1

	monkeypatch.setattr(hotopy_holo, "BronnikovAidedCorrection", FakeBAC, raising=False)
	state = _state(working, config, ProjOrder)
	stage = create_stage(config)

	result = stage.run(state)

	assert ProjOrder in stage.contract.accepted_layouts
	assert shapes and set(shapes) == {(3, 5)}
	np.testing.assert_array_equal(result.working_array, before + 1)


def test_bac_reports_missing_optional_dependency(monkeypatch):
	config = StageConfig(kind="phase", algorithm="bac", params={"alpha": 2})
	stage = create_stage(config)
	original_import = builtins.__import__

	def without_hotopy(name, *args, **kwargs):
		if name == "hotopy.holo":
			raise ImportError("not installed")
		return original_import(name, *args, **kwargs)

	monkeypatch.setattr(builtins, "__import__", without_hotopy)
	with pytest.raises(RuntimeError, match="'bac' extra"):
		stage.run(_state(np.ones((1, 1, 2), dtype=np.float32), config))


class _NonFiniteBAC(BronnikovAidedCorrectionFilterStage):
	def _correct(self, image, state):
		result = image.copy()
		if image[0, 0] == 2:
			result[0, :2] = [np.nan, np.inf]
		return result


@pytest.mark.system
@pytest.mark.parametrize("managed", [False, True])
def test_bac_failure_keeps_all_window_counts_and_source_indices(managed):
	config = StageConfig(kind="phase", algorithm="bac_correction", params={"alpha": 2})
	values = np.repeat(np.arange(1, 4, dtype=np.float32)[:, None, None], 4, axis=2)
	stage = _NonFiniteBAC(alpha=2)
	with PipelineRunContext(max_workers=2) as context:
		state = _state(
			values.copy(), config, ProjOrder, theta_start=1, theta_stride=2, physical_theta=7,
		)
		if managed:
			buffer = context.storage.allocate(ProjOrder(*values.shape), np.float32)
			buffer.array()[...] = values
			state = state.with_array(buffer)
			state.storage = context.storage
		with pytest.raises(BACNonFiniteError, match="projection 3 .*2 pixels") as caught:
			if managed:
				context.executor.run_stage(state, stage)
			else:
				stage.run(state)
		qc = caught.value.qc
		assert qc is state.artifacts["bac_qc"]
		assert qc["projections"] == [
			{"projection_index": index, "acquisition_index": index, "nonfinite_count": count}
			for index, count in [(1, 0), (3, 2), (5, 0)]
		]
		assert np.isnan(np.asarray(state.working_array)[1, 0, 0])
		assert np.isinf(np.asarray(state.working_array)[1, 0, 1])


@pytest.mark.parametrize("clip_input", [False, True])
def test_bac_success_records_finite_projection_counts(hotopy_holo, clip_input):
	class FiniteBAC:
		def __init__(self, *args, **kwargs):
			pass

		def __call__(self, image):
			return image + 0.1

	hotopy_holo.BronnikovAidedCorrection = FiniteBAC
	config = StageConfig(kind="phase", algorithm="bac", params={
		"alpha": 1.6, "gamma": 1.2, "clip_input": clip_input,
	})
	state = _state(np.ones((3, 2, 4), dtype=np.float32), config, ProjOrder)
	values = np.asarray(state.working_array)
	values[:, 0] = np.nan
	state.source_window = state.source_window.rescope(
		pad=ProjOrder(0, 1, 0), pad_after=ProjOrder(0, 0, 0),
	)
	create_stage(config).run(state)
	assert np.isnan(values[:, 0]).all()
	np.testing.assert_array_equal(values[:, 1], np.float32(1.1))
	assert [item["nonfinite_count"] for item in state.artifacts["bac_qc"]["projections"]] == [0, 0, 0]


@pytest.mark.integration
@pytest.mark.parametrize("layout", [ProjOrder, SinoOrder])
def test_cuda_projection_bac_matches_individual_hotopy_and_reports_thinned_qc(layout, monkeypatch):
	cupy = pytest.importorskip("cupy")
	holo = pytest.importorskip("hotopy.holo")
	from lftomo.pipeline import execution

	config = StageConfig(kind="phase", algorithm="bac", params={
		"alpha": 1.6, "gamma": 1.2, "device": "cuda", "invert": True, "clip_input": True,
	})
	# Two uploads with a short final batch and one clipped projection.
	monkeypatch.setattr(execution, "_CUDA_BATCH_BYTES", 5 * 12 * 16 * execution._CUDA_SAMPLE_BYTES)
	images = np.broadcast_to(np.linspace(.65, .95, 7, dtype=np.float32)[:, None, None], (7, 12, 16)).copy()
	images[1, 3:8, 4:9] = .57
	images[-1] = 3
	operator = holo.BronnikovAidedCorrection((12, 16), alpha=1.6, gamma=1.2, device="cuda")
	expected = np.stack([-operator(np.where(image >= 2, np.float32(1), image)) for image in images])
	data = images if layout is ProjOrder else images.transpose(1, 0, 2).copy()
	state = _state(data, config, layout, theta_start=1, theta_stride=2, physical_theta=15,
		domain=DataDomain.TRANSMISSION)
	zinger = create_stage(StageConfig(kind="filter", algorithm="zinger", params={"device": "cuda"}))
	with cupy.cuda.Stream(non_blocking=True):
		result = Pipeline([zinger, create_stage(config)], backend=Backend(name="numpy", supports_gpu=True),
			initial_layout=layout, initial_domain=DataDomain.TRANSMISSION).run(state)
	np.testing.assert_array_equal(np.moveaxis(np.asarray(result.working_array), layout.axis_of("Theta"), 0),
		expected.astype(np.float32))
	assert result.domain is DataDomain.ATTENUATION
	assert result.artifacts["bac_qc"]["projections"] == [
		{"projection_index": i, "acquisition_index": i, "nonfinite_count": 0} for i in range(1, 15, 2)
	]


@pytest.mark.integration
def test_cuda_bac_failure_includes_early_and_late_batches(monkeypatch):
	pytest.importorskip("cupy")
	pytest.importorskip("hotopy.holo")
	from lftomo.pipeline import execution

	monkeypatch.setattr(execution, "_CUDA_BATCH_BYTES", 2 * 8 * 8 * execution._CUDA_SAMPLE_BYTES)
	config = StageConfig(kind="phase", algorithm="bac", params={"alpha": 1.6, "device": "cuda"})
	images = np.ones((3, 8, 8), dtype=np.float32)
	images[::2] = 0
	state = _state(images, config, ProjOrder, domain=DataDomain.TRANSMISSION)
	zinger = create_stage(StageConfig(kind="filter", algorithm="zinger", params={"device": "cuda"}))
	with pytest.raises(BACNonFiniteError) as caught:
		Pipeline([zinger, create_stage(config)], backend=Backend(name="numpy", supports_gpu=True),
			initial_layout=ProjOrder, initial_domain=DataDomain.TRANSMISSION).run(state)
	assert [p["nonfinite_count"] for p in caught.value.qc["projections"]] == [64, 0, 64]


def test_r254_bac_floors_nonpositive_output_before_inversion(monkeypatch, hotopy_holo):
	class FakeBAC:
		def __call__(self, image):
			return np.array([[np.nan, -1, 0, 0.5]], dtype=np.float32)

	monkeypatch.setattr(hotopy_holo, "BronnikovAidedCorrection", FakeBAC, raising=False)
	config = StageConfig(kind="phase", algorithm="bronnikov_aided", params={
		"alpha": 2.4, "gamma": 1.2, "floor_output_nonpositive": True, "invert": True,
	})
	working = np.ones((1, 1, 4), dtype=np.float32)
	result = Pipeline([create_stage(config)]).run(_state(working, config))
	np.testing.assert_array_equal(
		np.asarray(result.working_array), np.array([[[-1e-9, -1e-9, -1e-9, -0.5]]], dtype=np.float32),
	)
