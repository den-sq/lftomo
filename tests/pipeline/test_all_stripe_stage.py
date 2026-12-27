from dataclasses import replace

import numpy as np

from lftomo.config import Recon, StageConfig
from lftomo.pipeline import LocalArray, Pipeline
from lftomo.pipeline.stages import AllOfTheStripeStage, STAGE_REGISTRY, create_stage
from lftomo.util.shapes import ProjOrder, SinoOrder, Y
from tests.sample_data import attach_source_geometry, synthetic_scan


def _state(array, config):
	return attach_source_geometry(
		working_array=LocalArray(array, SinoOrder(*array.shape)),
		scan=synthetic_scan(array.shape[1]),
		recon=Recon(pipeline=[config]),
	)


def test_all_of_the_stripe_is_registered_and_transposes_for_tomopy(monkeypatch):
	config = StageConfig(
		kind="stripe",
		algorithm="all_of_the_stripe",
		params={"snr": 2.5, "la_size": 7, "sm_size": 3, "dim": 2, "ncore": 4},
	)
	working = np.arange(8 * 3 * 5, dtype=np.float32).reshape(8, 3, 5)
	before = working.copy()
	calls = {}

	def remove_all_stripe(data, **kwargs):
		calls["shape"] = data.shape
		calls["kwargs"] = kwargs
		calls["shares_input"] = np.shares_memory(data, working)
		return data + 10

	monkeypatch.setattr("tomopy.remove_all_stripe", remove_all_stripe)
	stage = create_stage(config)
	stage.contract = replace(stage.contract, required_pad=replace(
		stage.contract.required_pad, future_pad=(ProjOrder(0, 1, 0), ProjOrder(0, 2, 0)),
	))
	state = _state(working, config)
	window = state.source_window.rescope(pad=Y(3))
	state.source_window = window
	result = Pipeline([stage]).run(state)

	assert STAGE_REGISTRY["stripe.all_of_the_stripe"] is AllOfTheStripeStage
	assert calls["shape"] == (3, 5, 5)
	assert calls["kwargs"] == {
		"snr": 2.5,
		"la_size": 7,
		"sm_size": 3,
		"dim": 2,
		"ncore": 4,
		"nchunk": None,
	}
	assert calls["shares_input"] is True
	assert np.asarray(result.working_array) is working
	before[2:7] += 10
	np.testing.assert_array_equal(working, before)
	assert result.source_window is window
