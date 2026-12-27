import sys
from types import ModuleType

import numpy as np
import pytest

from lftomo.config import Acquisition, Detector, Recon, Scan, StageConfig, TIFFStackProjections
from lftomo.pipeline import (
	Backend,
	LocalArray,
	DataDomain,
	DomainCompatibilityError,
	PRESERVE,
	Pipeline,
	PipelineRunContext,
	validate_pipeline,
)
from lftomo.pipeline.stages import (
	BetaScaleStage,
	BronnikovAidedCorrectionFilterStage,
	BronnikovAidedCorrectionStage,
	NegativeLogStage,
	PaganinFilterStage,
	PaganinPhaseAbsorptionStage,
	PaganinStage,
	STAGE_REGISTRY,
	create_stage,
)
from lftomo.util.shapes import ProjOrder, SinoOrder
from tests.sample_data import attach_source_geometry


def _scan():
	return Scan(
		energy_keV=20,
		pixel_size_um=1.0,
		ssd_cm=10.0,
		n_projections=3,
		degrees_per_fov=180,
		detector=Detector(pixel_size_um=1.0),
		acquisition=Acquisition(n_projections=3, rotation_end_deg=180),
		projections=TIFFStackProjections(format="tiff_stack", path="projections"),
	)


def _fixture(layout):
	data = np.full((16, 3, 16), 0.8, dtype=np.float32)
	data[5:11, :, 5:11] = 0.35
	data[7:9, :, 7:9] = 0.55
	return data if layout is SinoOrder else data.transpose(1, 0, 2).copy()


def _run(stages, data, layout):
	config = StageConfig(kind="phase", algorithm="negative_log")
	state = attach_source_geometry(
		working_array=LocalArray(data, layout(*data.shape)),
		scan=_scan(),
		recon=Recon(pipeline=[config]),
		domain=DataDomain.TRANSMISSION,
	)
	return Pipeline(
		stages,
		initial_layout=layout,
		initial_domain=DataDomain.TRANSMISSION,
	).run(state)


def _independent_bac_kernel(shape, alpha):
	qy = 2 * np.pi * np.fft.fftfreq(shape[0])
	qx = 2 * np.pi * np.fft.fftfreq(shape[1])
	w2 = np.add.outer(qy**2, qx**2)
	return w2 / (w2 + alpha)


def _independent_bac(image, alpha, gamma):
	kernel = _independent_bac_kernel(image.shape, alpha)
	correction = -np.fft.ifft2(np.fft.fft2(image - 1) * kernel).real
	return image / (1 - gamma * correction)


def test_split_phase_algorithms_are_registered_with_true_domain_effects():
	assert STAGE_REGISTRY["phase.paganin_filter"] is PaganinFilterStage
	assert STAGE_REGISTRY["phase.bac_correction"] is BronnikovAidedCorrectionFilterStage
	assert STAGE_REGISTRY["phase.negative_log"] is NegativeLogStage
	assert STAGE_REGISTRY["phase.beta_scale"] is BetaScaleStage

	first = create_stage(StageConfig(
		kind="phase", id="phase-filter", algorithm="paganin_filter",
	))
	terminal = create_stage(StageConfig(
		kind="phase", id="terminal-log", algorithm="negative_log",
	))

	assert first.occurrence_id == "phase-filter"
	assert first.contract.produces_domain is PRESERVE
	assert terminal.occurrence_id == "terminal-log"
	assert terminal.contract.produces_domain is DataDomain.ATTENUATION


@pytest.mark.parametrize("params", [
	{"slope": 1e-9},
	{"material_alpha": 1.0},
	{"envelope_m": 0.1},
])
def test_cuda_paganin_rejects_unsupported_material_retrieval(params):
	with pytest.raises(ValueError, match="CUDA Paganin supports the alpha filter only"):
		PaganinFilterStage(device="cuda", **params)


def test_cuda_paganin_rejects_terminal_variant_and_cpu_backend():
	with pytest.raises(ValueError, match="only by phase.paganin_filter"):
		PaganinStage(device="cuda")
	with pytest.raises(ValueError, match="requires GPU"):
		validate_pipeline(
			[PaganinFilterStage(device="cuda")], _scan(),
			initial_layout=ProjOrder, initial_domain=DataDomain.TRANSMISSION,
		)


@pytest.mark.integration
@pytest.mark.parametrize("layout", [ProjOrder, SinoOrder])
def test_cuda_paganin_matches_cpu_transmission(layout):
	pytest.importorskip("cupy")
	expected = _fixture(layout)
	actual = expected.copy()
	_run([PaganinFilterStage(alpha=2)], expected, layout)
	config = StageConfig(
		kind="phase", algorithm="paganin_filter", params={"alpha": 2, "device": "cuda"},
	)
	with PipelineRunContext(max_workers=2) as context:
		buffer = context.storage.allocate(layout(*actual.shape), actual.dtype)
		buffer.array()[...] = actual
		state = attach_source_geometry(
			working_array=buffer, scan=_scan(), recon=Recon(pipeline=[config]),
			domain=DataDomain.TRANSMISSION, storage=context.storage, executor=context.executor,
		)
		result = Pipeline(
			[create_stage(config)], backend=Backend(name="numpy", supports_gpu=True),
			initial_layout=layout, initial_domain=DataDomain.TRANSMISSION,
		).run(state)

		np.testing.assert_allclose(np.asarray(result.working_array), expected, rtol=2e-6, atol=2e-7)
		assert result.domain is DataDomain.TRANSMISSION


@pytest.mark.integration
@pytest.mark.parametrize("layout", [ProjOrder, SinoOrder])
@pytest.mark.parametrize("batch", [1, 2, 3])
@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_cuda_phase_log_consumes_leased_projection_batches(layout, batch, precision, monkeypatch):
	cp = pytest.importorskip("cupy")
	from lftomo.pipeline import execution
	from lftomo.pipeline.planning import ExecutionKind
	from lftomo.pipeline.stages import phase
	from lftomo.storage import CudaBuffer

	actual = _fixture(layout)
	expected = actual.copy()
	params = {"epsilon": .4, "maximum": .9, "invert": True}
	_run([PaganinFilterStage(alpha=2, precision=precision), NegativeLogStage(**params)], expected, layout)

	retired = []
	log_blocks = []
	original_log = phase._negative_log
	original_close = CudaBuffer.close

	def log(image, **options):
		assert isinstance(image, cp.ndarray) and image.ndim == 3
		log_blocks.append(image.shape[0])
		return original_log(image, **options)

	def close(buffer):
		original_close(buffer)
		retired.append(buffer.array() is None)

	monkeypatch.setattr(phase, "_negative_log", log)
	monkeypatch.setattr(CudaBuffer, "close", close)
	# A budget of ``batch`` planes per upload: 16 x 16 samples at 64 bytes each.
	monkeypatch.setattr(execution, "_CUDA_BATCH_BYTES", batch * 16 * 16 * execution._CUDA_SAMPLE_BYTES)
	config = StageConfig(kind="phase", algorithm="negative_log")
	with PipelineRunContext() as context:
		handle = context.storage.allocate(layout(*actual.shape), actual.dtype)
		handle.array()[...] = actual
		state = attach_source_geometry(
			working_array=handle, scan=_scan(), recon=Recon(pipeline=[config]),
			domain=DataDomain.TRANSMISSION, storage=context.storage, executor=context.executor,
		)
		events = []
		result = Pipeline(
			[PaganinFilterStage(alpha=2, device="cuda", precision=precision), NegativeLogStage(**params)],
			backend=Backend(name="numpy", supports_gpu=True),
			initial_layout=layout, initial_domain=DataDomain.TRANSMISSION,
			execution_observer=events.append,
		).run(state)
		assert result.working_array is handle
		np.testing.assert_allclose(handle.array(), expected, rtol=2e-6, atol=2e-7)
	assert result.domain is DataDomain.ATTENUATION
	# Each batch of at most ``batch`` projections is filtered and logged on
	# device; every lease is released.
	assert log_blocks == [batch] * (3 // batch) + [3 % batch] * (3 % batch > 0)
	assert retired and all(retired)
	assert len(events) == 2 and events[-1].span.kind is ExecutionKind.CUDA_PROJECTION
	assert {r.metric: r.value for r in events[-1].resource_observations} == {
		"host_to_device": actual.nbytes, "device_to_host": actual.nbytes,
	}


@pytest.mark.integration
@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_cuda_projection_span_fits_its_batches_to_the_pool_limit(precision, monkeypatch):
	"""Under a CuPy pool limit the span takes smaller batches and keeps the result."""
	cp = pytest.importorskip("cupy")
	from lftomo.pipeline.stages import phase

	rng = np.random.default_rng(31)
	actual = rng.uniform(0.3, 0.9, size=(3, 40, 600)).astype(np.float32)
	expected = actual.copy()
	stages = [PaganinFilterStage(alpha=2, precision=precision), NegativeLogStage()]
	_run(stages, expected, ProjOrder)
	blocks = []
	original_log = phase._negative_log

	def log(image, **options):
		blocks.append(image.shape[0])
		return original_log(image, **options)

	monkeypatch.setattr(phase, "_negative_log", log)
	config = StageConfig(kind="phase", algorithm="negative_log")
	pool = cp.get_default_memory_pool()
	limit = pool.get_limit()
	pool.free_all_blocks()
	with PipelineRunContext() as context:
		handle = context.storage.allocate(ProjOrder(*actual.shape), actual.dtype)
		handle.array()[...] = actual
		state = attach_source_geometry(
			working_array=handle, scan=_scan(), recon=Recon(pipeline=[config]),
			domain=DataDomain.TRANSMISSION, storage=context.storage, executor=context.executor,
		)
		# 7 MiB more than in use: half of it holds two 40 x 600 planes at 64
		# bytes per sample, and the rest the filter, its transforms and plans.
		pool.set_limit(size=pool.used_bytes() + (7 << 20))
		try:
			Pipeline(
				[PaganinFilterStage(alpha=2, device="cuda", precision=precision), NegativeLogStage()],
				backend=Backend(name="numpy", supports_gpu=True),
				initial_layout=ProjOrder, initial_domain=DataDomain.TRANSMISSION,
			).run(state)
		finally:
			pool.set_limit(size=limit)
		np.testing.assert_allclose(handle.array(), expected, rtol=2e-6, atol=2e-7)
	assert blocks == [2, 1]


@pytest.mark.parametrize("layout", [ProjOrder, SinoOrder])
def test_paganin_filter_then_negative_log_matches_legacy_fused_stage(layout):
	legacy = _fixture(layout)
	split = legacy.copy()

	_run([PaganinStage(alpha=0.06)], legacy, layout)
	result = _run([
		PaganinFilterStage(alpha=0.06),
		NegativeLogStage(epsilon=1e-8),
	], split, layout)

	# The explicit Stage boundary stores the filtered intermediate at the working
	# array's float32 precision before applying the logarithm.
	np.testing.assert_allclose(split, legacy, rtol=3e-7, atol=3e-8)
	assert result.domain is DataDomain.ATTENUATION


@pytest.mark.parametrize("layout", [ProjOrder, SinoOrder])
def test_split_coupled_phase_absorption_matches_legacy_fused_stage(layout):
	legacy = _fixture(layout)
	split = legacy.copy()

	_run([PaganinPhaseAbsorptionStage(alpha=0.06)], legacy, layout)
	_run([
		PaganinFilterStage(alpha=0.06),
		NegativeLogStage(epsilon=1e-8, maximum=0.99999999),
		BetaScaleStage(),
	], split, layout)

	np.testing.assert_allclose(split, legacy, rtol=3e-7, atol=1e-16)


@pytest.mark.parametrize("layout", [ProjOrder, SinoOrder])
def test_bac_correction_then_negative_log_matches_legacy_fused_stage(monkeypatch, layout):
	alpha = 2.0
	gamma = 1.25
	legacy = _fixture(layout)
	split = legacy.copy()

	class IndependentBAC:
		# The Stage sets gamma, device and the published kernel, as on HoToPy's filter.
		def __call__(self, image):
			np.testing.assert_allclose(
				self.kernel, _independent_bac_kernel(image.shape, alpha), rtol=1e-14, atol=0,
			)
			return -np.log(_independent_bac(image, alpha, self.gamma))

	fake_hotopy = ModuleType("hotopy")
	fake_holo = ModuleType("hotopy.holo")
	fake_holo.BronnikovAidedCorrection = IndependentBAC
	fake_hotopy.holo = fake_holo
	monkeypatch.setitem(sys.modules, "hotopy", fake_hotopy)
	monkeypatch.setitem(sys.modules, "hotopy.holo", fake_holo)
	_run([BronnikovAidedCorrectionStage(alpha=alpha, gamma=gamma)], legacy, layout)
	_run([
		BronnikovAidedCorrectionFilterStage(alpha=alpha, gamma=gamma),
		NegativeLogStage(epsilon=None),
	], split, layout)

	np.testing.assert_allclose(split, legacy, rtol=2e-6, atol=2e-7)


@pytest.mark.system
@pytest.mark.parametrize("layout", [ProjOrder, SinoOrder])
def test_bac_correction_then_negative_log_matches_installed_hotopy(layout):
	pytest.importorskip("hotopy.holo")
	alpha = 2.0
	gamma = 1.25
	legacy = _fixture(layout)
	split = legacy.copy()

	_run([BronnikovAidedCorrectionStage(alpha=alpha, gamma=gamma)], legacy, layout)
	_run([
		BronnikovAidedCorrectionFilterStage(alpha=alpha, gamma=gamma),
		NegativeLogStage(epsilon=None),
	], split, layout)

	np.testing.assert_allclose(split, legacy, rtol=2e-6, atol=2e-7)


def test_multiple_transmission_corrections_compose_before_one_negative_log():
	data = _fixture(ProjOrder)
	configs = [
		StageConfig(
			kind="phase", id="paganin-prefilter", algorithm="paganin_filter",
			params={"alpha": 0.06},
		),
		StageConfig(
			kind="phase", id="bac-correction", algorithm="bac_correction",
			params={"alpha": 2.0, "gamma": 1.25},
		),
		StageConfig(kind="phase", id="attenuation", algorithm="negative_log"),
	]
	stages = [create_stage(config) for config in configs]

	plan = validate_pipeline(
		stages, _scan(), initial_layout=ProjOrder,
		initial_domain=DataDomain.TRANSMISSION,
	)
	result = _run(stages, data, ProjOrder)

	assert [step.output_domain for step in plan.steps] == [
		DataDomain.TRANSMISSION,
		DataDomain.TRANSMISSION,
		DataDomain.ATTENUATION,
	]
	assert result.domain is DataDomain.ATTENUATION
	assert np.isfinite(data).all()


def test_noncommuting_correction_orders_are_both_valid_experiment_candidates():
	first = _fixture(ProjOrder)
	second = first.copy()
	terminal = NegativeLogStage()

	_run([
		PaganinFilterStage(alpha=0.06),
		BronnikovAidedCorrectionFilterStage(alpha=2.0, gamma=1.25),
		terminal,
	], first, ProjOrder)
	_run([
		BronnikovAidedCorrectionFilterStage(alpha=2.0, gamma=1.25),
		PaganinFilterStage(alpha=0.06),
		NegativeLogStage(),
	], second, ProjOrder)

	assert not np.allclose(first, second, rtol=1e-7, atol=1e-8)


def test_terminal_conversion_rejects_later_corrections_and_duplicate_log():
	terminal = NegativeLogStage()
	correction = PaganinFilterStage()

	with pytest.raises(DomainCompatibilityError, match="paganin_filter.*got attenuation"):
		validate_pipeline(
			[terminal, correction], _scan(), initial_layout=ProjOrder,
			initial_domain=DataDomain.TRANSMISSION,
		)
	with pytest.raises(DomainCompatibilityError, match="negative_log.*got attenuation"):
		validate_pipeline(
			[terminal, NegativeLogStage()], _scan(), initial_layout=ProjOrder,
			initial_domain=DataDomain.TRANSMISSION,
		)
	with pytest.raises(DomainCompatibilityError, match="beta_scale.*got transmission"):
		validate_pipeline(
			[BetaScaleStage(), terminal], _scan(), initial_layout=ProjOrder,
			initial_domain=DataDomain.TRANSMISSION,
		)


def test_disabled_correction_is_a_domain_preserving_noop():
	data = _fixture(ProjOrder)
	before = data.copy()
	stage = BronnikovAidedCorrectionFilterStage(alpha=2.0, enabled=False)
	state = attach_source_geometry(
		working_array=LocalArray(data, ProjOrder(*data.shape)), scan=_scan(),
		recon=Recon(pipeline=[StageConfig(kind="phase", algorithm="bac_correction")]),
		domain=DataDomain.ATTENUATION,
	)

	result = Pipeline(
		[stage], initial_layout=ProjOrder, initial_domain=DataDomain.ATTENUATION,
	).run(state)

	np.testing.assert_array_equal(data, before)
	assert result.domain is DataDomain.ATTENUATION
	assert stage.contract.produces_domain is PRESERVE


def test_disabled_negative_log_does_not_claim_terminal_conversion():
	data = _fixture(ProjOrder)
	before = data.copy()
	stage = NegativeLogStage(enabled=False)

	result = _run([stage], data, ProjOrder)

	np.testing.assert_array_equal(data, before)
	assert result.domain is DataDomain.TRANSMISSION
	assert stage.contract.produces_domain is PRESERVE
	assert stage.contract.mutates_input is False


def test_split_operations_reject_invalid_unclipped_transmission_values():
	data = np.zeros((1, 4, 4), dtype=np.float32)

	with pytest.raises(ValueError, match="bac_correction produced non-positive"):
		_run([
			BronnikovAidedCorrectionFilterStage(alpha=2.0),
			NegativeLogStage(),
		], data.copy(), ProjOrder)
	with pytest.raises(ValueError, match="requires finite positive transmission"):
		_run([NegativeLogStage(epsilon=None)], data.copy(), ProjOrder)
