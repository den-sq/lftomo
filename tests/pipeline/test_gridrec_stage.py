import numpy as np
import pytest

from lftomo.config import Acquisition, Detector, Recon, Scan, StageConfig, TIFFStackProjections
from lftomo.pipeline import LocalArray, Pipeline, PipelineState
from lftomo.pipeline.stages import GridrecStage, STAGE_REGISTRY, create_stage
from lftomo.util.shapes import ProjOrder, ReconOrder, SinoOrder, Y
from lftomo.util.window import CTFov, TomoDataSet, TomoWindow


def _state(array, config, artifacts=None, layout=ProjOrder):
	shape = layout(*array.shape)
	return PipelineState(
		working_array=LocalArray(array, shape),
		scan=Scan(
			energy_keV=20,
			pixel_size_um=1,
			n_projections=3,
			degrees_per_fov=180,
			detector=Detector(pixel_size_um=1),
			acquisition=Acquisition(n_projections=3, rotation_start_deg=10, rotation_end_deg=190),
			projections=TIFFStackProjections(format="tiff_stack", path="projections"),
		),
		recon=Recon(pipeline=[config]),
		artifacts={} if artifacts is None else artifacts,
		dataset=TomoDataSet.from_range(
			CTFov(shape.Theta, 180, 1), shape.to(ProjOrder), Y(shape.Y),
			dtype=array.dtype, angles=np.deg2rad(np.linspace(10, 190, shape.Theta, endpoint=False)),
		),
		source_window=TomoWindow.from_bounds(shape.to(ProjOrder), dtype=array.dtype),
	)


def test_gridrec_is_registered_and_uses_center_artifact(monkeypatch):
	config = StageConfig(
		kind="recon",
		algorithm="gridrec",
		params={"circle_mask": True, "ncore": 2},
	)
	working = np.ones((2, 3, 5), dtype=np.float32)
	calls = {}

	def recon(data, angles, **kwargs):
		calls["recon"] = (data, angles, kwargs)
		kwargs["init_recon"].fill(3)
		return kwargs["init_recon"]

	def circ_mask(data, **kwargs):
		calls["mask"] = kwargs
		data += 1
		return data

	monkeypatch.setattr("tomopy.recon", recon)
	monkeypatch.setattr("tomopy.circ_mask", circ_mask)
	stage = create_stage(config)
	result = Pipeline([stage]).run(_state(
		working, config, {"center": 2.5}, layout=SinoOrder,
	))

	assert STAGE_REGISTRY["recon.gridrec"] is GridrecStage
	assert stage.contract.accepted_layouts == (ProjOrder, SinoOrder)
	assert stage.contract.produces is ReconOrder
	assert calls["recon"][2]["algorithm"] == "gridrec"
	assert calls["recon"][2]["sinogram_order"] is True
	assert calls["recon"][2]["center"] == pytest.approx(2.5)
	np.testing.assert_allclose(calls["recon"][1], np.deg2rad([10, 70, 130]))
	assert calls["mask"] == {"axis": 0, "ratio": 1.0, "val": 0.0, "ncore": 2}
	assert result.working_array.dtype == np.float32
	np.testing.assert_array_equal(result.working_array, 4)
	assert stage.params.filter_name == "shepp"
	assert stage.params.circle_mask_ratio == 1.0


def test_gridrec_projection_order_accepts_center_param_and_crops(monkeypatch):
	config = StageConfig(
		kind="recon",
		algorithm="gridrec",
		params={
			"center": [2.0, 2.1],
			"circle_mask": False,
			"edge_buffer_left": 1,
			"edge_buffer_right": 1,
			"edge_buffer_input": True,
			"output_width": 2,
			"filter_name": "butterworth",
			"filter_parameters": [0.2, 2],
		},
	)
	working = np.ones((3, 2, 5), dtype=np.float32)
	calls = {}

	def recon(data, _angles, **kwargs):
		calls["data_shape"] = data.shape
		calls.update(kwargs)
		kwargs["init_recon"][...] = np.arange(18, dtype=np.float32).reshape(2, 3, 3)
		return kwargs["init_recon"]

	monkeypatch.setattr("tomopy.recon", recon)
	stage = create_stage(config)
	result = Pipeline([stage]).run(_state(working, config))

	assert ProjOrder in stage.contract.accepted_layouts
	assert stage.contract.consumes_artifacts == ()
	assert calls["sinogram_order"] is False
	assert calls["data_shape"] == (3, 2, 3)
	np.testing.assert_allclose(calls["center"], [2.0, 2.1])
	assert calls["filter_name"] == "butterworth"
	assert calls["filter_par"] == [0.2, 2]
	assert np.asarray(result.working_array).shape == (2, 3, 2)


def test_gridrec_uses_local_core_rows_and_keeps_global_window(monkeypatch):
	config = StageConfig(
		kind="recon", algorithm="gridrec",
		params={"circle_mask": False,
			"edge_buffer_left": 1, "edge_buffer_right": 1},
	)
	working = np.arange(3 * 4 * 7, dtype=np.float32).reshape(3, 4, 7)
	calls = {}

	def recon(data, _angles, **kwargs):
		calls["data"] = data.copy()
		calls["center"] = kwargs["center"]
		kwargs["init_recon"].fill(1)
		return kwargs["init_recon"]

	monkeypatch.setattr("tomopy.recon", recon)
	state = _state(working, config)
	window = TomoWindow(
		ProjOrder(3, 2, 5), ProjOrder(0, 1, 1), ProjOrder(0, 10, 1),
		ProjOrder(1, 1, 1), np.float32, np.float32,
		pad_after=ProjOrder(0, 1, 1),
	)
	state.source_window = window
	state.artifacts["center"] = np.array([2.0, 2.1, 2.2, 2.3])
	result = create_stage(config).run(state)

	np.testing.assert_array_equal(calls["data"], working[:, 1:3, 1:6])
	np.testing.assert_allclose(calls["center"], [2.1, 2.2])
	assert np.asarray(result.working_array).shape == (2, 5, 3)
	assert result.source_window is window


def test_gridrec_rejects_missing_or_wrong_length_center(monkeypatch):
	config = StageConfig(kind="recon", algorithm="gridrec")
	state = _state(np.ones((3, 2, 5), dtype=np.float32), config)
	stage = create_stage(config)

	with pytest.raises(ValueError, match="center parameter or center artifact"):
		stage.run(state)

	state.artifacts["center"] = [2.0]
	with pytest.raises(ValueError, match="one value for each of 2 slices"):
		stage.run(state)


def _reconstruct(sinograms, layout, algorithm, **params):
	"""Run one recon Stage on (slices, views, columns) sinograms supplied in ``layout``."""
	from lftomo.pipeline.core import Backend

	config = StageConfig(kind="recon", algorithm=algorithm, params={"circle_mask": False, **params})
	data = sinograms if layout is SinoOrder else np.ascontiguousarray(sinograms.transpose(1, 0, 2))
	state = _state(data, config, layout=layout)
	pipeline = Pipeline([create_stage(config)], backend=Backend(name="numpy", supports_gpu=True),
		initial_layout=layout)
	return np.asarray(pipeline.run(state).working_array), state.dataset.angles, pipeline.plan


def _padded_reference(algorithm, sinograms, angles, centers, pad, legacy_gain=True):
	"""Reconstruct edge-padded sinograms over their whole padded frame and keep its middle, the unpadded frame."""
	width = sinograms.shape[2]
	padded = np.pad(sinograms, ((0, 0), (0, 0), (pad, pad)), mode="edge")
	centers = np.broadcast_to(np.asarray(centers, np.float64) + pad, (len(sinograms),))
	if algorithm == "gridrec":
		import tomopy

		full = tomopy.recon(padded, angles, center=centers, sinogram_order=True, algorithm="gridrec",
			filter_name="shepp", ncore=1)
	return full[:, pad:pad + width, pad:pad + width]


@pytest.mark.system
@pytest.mark.parametrize("layout", [ProjOrder, SinoOrder])
def test_gridrec_lateral_pad_keeps_the_middle_of_the_padded_frame(layout):
	pytest.importorskip("tomopy")
	pad, centers = 17, [31.25, 31.5, 30.75]
	src = np.random.default_rng(36).normal(size=(3, 40, 63)).astype(np.float32)
	out, angles, _ = _reconstruct(src, layout, "gridrec", center=centers, ncore=1, lateral_pad=pad)
	np.testing.assert_array_equal(out, _padded_reference("gridrec", src, angles, centers, pad))


@pytest.mark.parametrize("algorithm", ["gridrec"])
@pytest.mark.parametrize("edge_buffers, columns, grid, limit", [
	({}, 63, 64, 32),
	# The bound applies to the columns left after edge_buffer_input removes the edge buffers.
	({"edge_buffer_left": 15, "edge_buffer_right": 16, "edge_buffer_input": True}, 32, 32, 16),
])
def test_gridrec_lateral_pad_may_at_most_double_the_fourier_grid(algorithm, edge_buffers, columns, grid, limit):
	shape = ProjOrder(Theta=24, Y=1, X=63)
	window = TomoWindow.from_bounds(shape, dtype=np.float32)

	def geometry(pad):
		config = StageConfig(kind="recon", algorithm=algorithm,
			params={"center": 31.5, "lateral_pad": pad, **edge_buffers})
		return create_stage(config).output_geometry(shape, window)

	allocation, output, _, _ = geometry(limit)
	assert allocation.X == output.X == columns
	with pytest.raises(ValueError, match=f"lateral_pad {limit + 1} more than doubles the {grid}-point Fourier "
			f"grid of {columns} reconstructed columns; use at most {limit}"):
		geometry(limit + 1)


@pytest.mark.parametrize("algorithm", [
	pytest.param("gridrec", marks=pytest.mark.system),
])
@pytest.mark.parametrize("edge_buffer_input", [False, True])
def test_gridrec_lateral_pad_with_edge_buffers_and_output_width(algorithm, edge_buffer_input):
	if algorithm == "gridrec":
		pytest.importorskip("tomopy")
	pad, left, right, kept, centers = 12, 2, 5, 41, [28.25, 28., 27.75]
	src = np.random.default_rng(38).normal(size=(3, 40, 63)).astype(np.float32)
	out, angles, _ = _reconstruct(src, ProjOrder, algorithm, center=centers, ncore=1, lateral_pad=pad,
		edge_buffer_left=left, edge_buffer_right=right, edge_buffer_input=edge_buffer_input, output_width=kept)
	reconstructed = src[..., left:63 - right] if edge_buffer_input else src
	start = (0 if edge_buffer_input else left) + (63 - left - right - kept) // 2
	expected = _padded_reference(algorithm, reconstructed, angles, centers, pad)[..., start:start + kept]
	np.testing.assert_array_equal(out, expected)
