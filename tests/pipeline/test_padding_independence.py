"""Stage results in a window do not depend on unused buffer padding."""

import numpy as np
import pytest

import lftomo.pipeline as pipeline
from lftomo.config import StageConfig
from lftomo.pipeline.stages import create_stage
from lftomo.util.shapes import ProjOrder, SinoOrder, Y
from lftomo.util.window import TomoWindow
from tests.pipeline.test_geometry_stages import _state


@pytest.mark.parametrize("layout", [ProjOrder, SinoOrder])
@pytest.mark.parametrize("kind,algorithm,params,package", [
	("phase", "negative_log", {}, None),
	("phase", "beta_scale", {}, None),
	("phase", "paganin_filter", {}, None),
	("phase", "bac_correction", {"alpha": 2.0}, None),
	("stripe", "vo_sort", {"size": 3}, "lftomo.prep.stripe"),
	("movement_correct", "linear_shift", {"x": 0.5, "order": 1}, "scipy"),
	("helical_correct", "index_remap", {"pitch_px_per_projection": 0, "crop_valid": False}, None),
	("filter", "zinger", {}, "cv2"),
	("filter", "bilateral", {"diameter": 3}, "cv2"),
	("geometry", "detector_distortion", {"center_px": 4.3, "coefficients": [0.4, 0.2, 0.05]}, "cv2"),
])
def test_unused_y_padding_does_not_change_window_rows(layout, kind, algorithm, params, package):
	if package:
		pytest.importorskip(package, exc_type=ImportError)
	config = StageConfig(kind=kind, algorithm=algorithm, params=params)
	source = np.random.default_rng(0).uniform(0.2, 1.2, (6, 60, 9)).astype(np.float32)
	full = _state(source, config, ProjOrder)
	full.scan.geometry.pixel_size_um, full.scan.geometry.ssd_cm = 0.65, 8.6
	stage = create_stage(config)
	before, after = stage.contract.required_pad.resolve(
		full.scan, full.dataset.step_shape, physical_shape=full.dataset.physical_shape,
	)
	outputs = []
	for extra in (0, 2):
		window = TomoWindow.from_bounds(
			full.dataset.physical_shape, y=(26, 34),
			halo=(Y(before.Y + extra), Y(after.Y + extra)), dtype=np.float32,
		)
		values = source[window.with_pad().index].copy()
		if layout is SinoOrder:
			values = values.transpose(1, 0, 2).copy()
		state = full.with_array(pipeline.LocalArray(values, layout(*values.shape)))
		state.source_window = window
		result = stage.run(state)
		outputs.append(np.asarray(result.working_array)[layout.point_index(Y=window.internal.axis_slice("Y"))].copy())
	np.testing.assert_array_equal(*outputs)


@pytest.mark.system
def test_stage_reads_and_writes_follow_the_planned_window():
	from lftomo.config import Recon
	from lftomo.pipeline.stages import PaganinFilterStage, ZingerFilterStage
	from tests.pipeline.test_streaming import _scan
	from tests.sample_data import attach_source_geometry

	scan = _scan(rows=2048, columns=9, theta=2)
	scan.geometry.pixel_size_um, scan.geometry.ssd_cm = 0.65, 8.6
	stages = [ZingerFilterStage(), PaganinFilterStage()]
	dataset = pipeline.resolve_streaming_plan(stages, scan, pipeline.WindowConfig(rows=32))
	window = next(window for window in dataset if window.pos.Y == 1024)
	# Isolated high pixels expose every row zinger is allowed to replace.
	values = np.ones(window.with_pad().shape.as_tuple(), np.float32)
	values[:, :, 4] = 3
	state = attach_source_geometry(pipeline.LocalArray(values, ProjOrder(*values.shape)), scan, Recon(pipeline=[]))
	state.dataset, state.source_window = dataset, window
	for stage, rows in zip(stages, (slice(1, 73), slice(21, 53))):
		if isinstance(stage, PaganinFilterStage):
			values[:, :, 4] = 2
		before = values.copy()
		stage.run(state)
		changed = np.flatnonzero(np.any(values != before, axis=(0, 2)))
		np.testing.assert_array_equal(changed, np.arange(rows.start, rows.stop))
		assert state.source_window is window
		if isinstance(stage, PaganinFilterStage):
			expected = values.copy()
			values[...] = before
			values[:, (0, -1), :] = 100
			stage.run(state)
			np.testing.assert_array_equal(values[:, rows], expected[:, rows])
