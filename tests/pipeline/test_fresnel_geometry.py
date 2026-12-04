"""Phase planning and execution consume the same effective Scan geometry."""

import numpy as np
import pytest

from lftomo.config import Acquisition, ConeGeometry, Detector, Helical, Recon, Scan, TIFFStackProjections
from lftomo.pipeline import BufferSpec, WindowConfig, resolve_streaming_plan
from lftomo.storage import LocalArray
from lftomo.pipeline.planning import stage_output_spec
from lftomo.pipeline.stages import HelicalIndexRemapStage, PaganinFilterStage
from lftomo.pipeline.stages import phase
from lftomo.pipeline.stages.filter import ZingerFilterStage
from lftomo.util.shapes import ProjOrder
from tests.sample_data import attach_source_geometry


def _state():
	data = np.full((3, 8, 8), 0.8, dtype=np.float32)
	return attach_source_geometry(
		working_array=LocalArray(data, ProjOrder(*data.shape)),
		scan=Scan(
			energy_keV=20,
			geometry=ConeGeometry(source_to_sample_m=0.5, sample_to_detector_m=0.5),
			n_projections=3, degrees_per_fov=180,
			detector=Detector(pixel_size_um=10, rows=8, columns=8),
			helical=Helical(enabled=True, pitch_um_per_projection=5),
			acquisition=Acquisition(n_projections=3, rotation_end_deg=180),
			projections=TIFFStackProjections(format="tiff_stack", path="projections"),
		),
		recon=Recon(pipeline=[]),
	)


def test_phase_filter_and_padding_derive_from_the_same_cone_geometry(monkeypatch):
	state = _state()
	filter_calls = []
	transfer = phase._paganin_transfer

	def record_transfer(shape, **parameters):
		filter_calls.append(parameters)
		return transfer(shape, **parameters)

	monkeypatch.setattr(phase, "_paganin_transfer", record_transfer)
	before, after = phase.PaganinPadRequirement().resolve(state.scan, state.working_array.shape)
	stage = PaganinFilterStage(alpha=0.06)
	phase.prepare_phase_filter(stage, state)
	prepared = state.artifacts["phase_filter"]
	stage.run(state)
	assert state.artifacts["phase_filter"] is prepared
	assert len(filter_calls) == 1
	assert filter_calls[0] == {"alpha": 0.06, "energy_kev": 20, "pixel_size_um": 5, "ssd_cm": 25}
	# Effective 5 um pixels at 25 cm require two added samples; 8 + 2 is fast.
	assert before == after == ProjOrder(0, 1, 1)
	assert np.isfinite(state.working_array).all()


@pytest.fixture
def owner_phase_scan():
	return Scan(
		energy_keV=20, pixel_size_um=0.65, ssd_cm=8.6,
		n_projections=3, degrees_per_fov=180,
		detector=Detector(pixel_size_um=0.65, rows=2160, columns=2560),
		acquisition=Acquisition(n_projections=3, rotation_end_deg=180),
		projections=TIFFStackProjections(format="tiff_stack", path="projections"),
	)


@pytest.mark.parametrize(("requirement", "expected"), [
	(phase.PaganinPadRequirement(alpha=0.06), ((20, 20), (20, 20), (20, 20), (32, 33))),
	(phase.PaganinPadRequirement(alpha=45), ((21, 22), (22, 22), (22, 23), (32, 33))),
	(phase.PaganinPadRequirement(alpha=50), ((22, 23), (22, 22), (22, 23), (32, 33))),
	(phase.PaganinPadRequirement(alpha=200), ((44, 44), (44, 45), (45, 45), (43, 43))),
	(phase.BacPadRequirement(alpha=1.6), ((4, 4), (3, 3), (9, 9), (16, 16))),
])
def test_phase_padding_matches_owner_scan_table(owner_phase_scan, requirement, expected):
	for length, (leading, trailing) in zip((32, 16, 2160, 2560), expected, strict=True):
		before, after = requirement.resolve(owner_phase_scan, ProjOrder(3, length, length))
		assert before == ProjOrder(0, leading, leading)
		assert after == ProjOrder(0, trailing, trailing)


def test_slope_in_metres_has_the_same_padding_as_its_equivalent_alpha(owner_phase_scan):
	# At 20 keV this slope in metres is alpha 50, including the cm-to-m conversion.
	requirement = phase.PaganinPadRequirement(slope=2.466587147250488e-10)
	before, after = requirement.resolve(owner_phase_scan, ProjOrder(3, 32, 2560))
	assert before == ProjOrder(0, 22, 32)
	assert after == ProjOrder(0, 23, 33)
	assert (before, after) == phase.PaganinPadRequirement(alpha=50).resolve(
		owner_phase_scan, ProjOrder(3, 32, 2560),
	)


def test_phase_padding_uses_the_future_write_extent_on_both_axes(owner_phase_scan):
	requirement = phase.PaganinPadRequirement(
		alpha=0.06, future_pad=(ProjOrder(0, 10, 5), ProjOrder(0, 10, 15)),
	)
	# Both axes write 52 samples; geometry adds 40 and rounds the transform to 96.
	before, after = requirement.resolve(owner_phase_scan, ProjOrder(3, 32, 32))
	assert before == after == ProjOrder(0, 22, 22)


def test_multimaterial_passes_keep_the_odd_added_sample_after(owner_phase_scan):
	# Geometry adds 40 to 11; rounding to 54 requires 21 before and 22 after.
	requirement = phase.PaganinPadRequirement(phase_fft_passes=3)
	before, after = requirement.resolve(owner_phase_scan, ProjOrder(3, 11, 11))
	assert before == ProjOrder(0, 63, 63)
	assert after == ProjOrder(0, 66, 66)


def test_zinger_then_paganin_keeps_the_owner_example_row_padding(owner_phase_scan):
	dataset = resolve_streaming_plan(
		[ZingerFilterStage(), PaganinFilterStage(alpha=0.06)],
		owner_phase_scan, WindowConfig(rows=32),
	)
	assert dataset.pad_before.Y == dataset.pad_after.Y == 21


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_native_geometry_change_invalidates_the_prepared_phase_filter(precision):
	state = _state()
	stage = PaganinFilterStage(alpha=0.06, precision=precision)
	phase.prepare_phase_filter(stage, state)
	before = state.artifacts["phase_filter"]
	state.scan.geometry.sample_to_detector_m = 1.0
	assert state.scan.magnification == 3
	assert state.scan.pixel_size_um == pytest.approx(10 / 3)
	assert state.scan.ssd_cm == pytest.approx(100 / 3)
	phase.prepare_phase_filter(stage, state)
	after = state.artifacts["phase_filter"]
	assert after is not before
	assert not np.array_equal(before, after)
	transfer = phase._paganin_transfer(
		(8, 8), alpha=0.06, energy_kev=20, pixel_size_um=10 / 3, ssd_cm=100 / 3,
	)
	# float32 keeps the half spectrum of the real transforms, rounded once.
	expected = transfer if precision == "float64" else transfer[:, :5].astype(np.float32)
	assert after.dtype == expected.dtype
	np.testing.assert_array_equal(after, expected)


def test_helical_planning_and_execution_use_effective_sample_pitch(monkeypatch):
	state = _state()
	stage = HelicalIndexRemapStage()
	calls = []
	output_geometry = stage.output_geometry

	def record_geometry(source_shape, pitch, source_window):
		calls.append((pitch, source_window))
		return output_geometry(source_shape, pitch, source_window)

	monkeypatch.setattr(stage, "output_geometry", record_geometry)
	planned = stage_output_spec(
		stage, BufferSpec.from_buffer(state.working_array), state.scan,
		dataset=state.dataset, source_window=state.source_window,
	)
	source_window = state.source_window
	result = stage.run(state)
	assert calls == [(1.0, source_window), (1.0, source_window)]
	assert BufferSpec.from_buffer(result.working_array) == planned
	np.testing.assert_array_equal(result.artifacts["helical_row_shifts"], [0, 1, 2])
