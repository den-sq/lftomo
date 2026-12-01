import numpy as np
import builtins
import pytest
import sys
from types import ModuleType

from lftomo.config import Acquisition, Detector, Recon, Scan, StageConfig, TIFFStackProjections
from lftomo.pipeline import LocalArray, DataDomain, PRESERVE, Pipeline
from lftomo.pipeline.stages import (
	BronnikovAidedCorrectionFilterStage, BronnikovAidedCorrectionStage,
	STAGE_REGISTRY, create_stage,
)
from lftomo.util.shapes import ProjOrder, SinoOrder
from lftomo.pipeline.stages.phase import BACNonFiniteError
from lftomo.storage import PipelineRunContext
from tests.sample_data import attach_source_geometry


def _state(array, config, layout=SinoOrder, **geometry):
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
