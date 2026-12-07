import os
from pathlib import Path

import numpy as np
import pytest
import tifffile as tf

from lftomo.config import (
	Acquisition,
	Detector,
	HardwareTimestampAngleSource,
	Recon,
	Scan,
	StageConfig,
	TIFFStackProjections,
)
from lftomo.pipeline import (
	NumpyBackend,
	Pipeline,
	PipelineRunContext,
	PipelineState,
	Stage,
	StageContract,
	WindowConfig,
	resolve_streaming_plan,
)
from lftomo.storage import LocalArray
from lftomo.pipeline.core import ProjectionStage
from lftomo.pipeline.dispatch import DispatchKind, DispatchSpec
from lftomo.pipeline.stages import STAGE_REGISTRY, create_stage
from lftomo.pipeline.domains import DataDomain
from lftomo.pipeline.planning import _read_spec
from lftomo.util.mem import SharedNPArray, SharedNPManager
from lftomo.util.shapes import ProjOrder, SinoOrder, Y


class NoopStage(Stage):
	name = "noop"
	contract = StageContract(accepts=(SinoOrder,), produces=SinoOrder)

	def run(self, state):
		return state


def _state(projection_dir, count, size, config):
	scan = Scan(
		energy_keV=20,
		pixel_size_um=1.0,
		n_projections=count,
		degrees_per_fov=180,
		detector=Detector(pixel_size_um=1.0, rows=size, columns=size),
		acquisition=Acquisition(n_projections=count, rotation_end_deg=180),
		projections=TIFFStackProjections(
			format="tiff_stack", path=projection_dir, pattern="projection_*.tif"
		),
	)
	dataset = resolve_streaming_plan([create_stage(config)], scan)
	return PipelineState(
		working_array=np.empty(0), scan=scan,
		recon=Recon(pipeline=[config]),
		dataset=dataset, source_window=next(iter(dataset)),
	)


def _irregular_state(projection_dir, scanlog, size, configs, *, count=5):
	scan = Scan(
		energy_keV=20,
		pixel_size_um=1.0,
		n_projections=count,
		degrees_per_fov=180,
		detector=Detector(pixel_size_um=1.0, rows=size, columns=size),
		acquisition=Acquisition(
			n_projections=6,
			rotation_end_deg=180,
			angle_source=HardwareTimestampAngleSource(path=scanlog),
		),
		projections=TIFFStackProjections(
			format="tiff_stack", path=projection_dir, pattern="projection_*.tif"
		),
	)
	dataset = resolve_streaming_plan([create_stage(configs[0])], scan)
	return PipelineState(
		working_array=np.empty(0), scan=scan,
		recon=Recon(pipeline=configs),
		dataset=dataset, source_window=next(iter(dataset)),
	)


def _write_irregular_fixture(tmp_path, size=4):
	projection_dir = tmp_path / "projections"
	projection_dir.mkdir()
	stack = np.arange(5 * size * size, dtype=np.uint16).reshape(5, size, size)
	for index, image in enumerate(stack):
		tf.imwrite(projection_dir / f"projection_{index}.tif", image)
	scanlog = tmp_path / "scanlog.txt"
	scanlog.write_text(
		"projection\twall_clock\tdelta\thardware\n"
		+ "\n".join(
			f"projection_{index}\tunused\tunused\t{timestamp}"
			for index, timestamp in enumerate([0, 100, 300, 400, 500])
		)
		+ "\n",
		encoding="utf-8",
	)
	return projection_dir, scanlog, stack


def _run(state, *stages):
	with PipelineRunContext() as context:
		state.storage = context.storage
		result = Pipeline(list(stages), backend=NumpyBackend()).run(state)
		assert isinstance(result.working_array, SharedNPArray)
		return result.with_array(
			LocalArray(np.asarray(result.working_array).copy(), result.working_array.shape),
		)


def test_registered_tiff_stack_stage_reads_natural_order_into_pipeline(tmp_path):
	count, size = 4, 5
	projection_dir = tmp_path / "projections"
	projection_dir.mkdir()
	stack = np.arange(count * size * size, dtype=np.uint16).reshape(count, size, size)
	for index in (2, 0, 3, 1):
		tf.imwrite(projection_dir / f"projection_{index}.tif", stack[index], rowsperstrip=2)
	config = StageConfig(
		kind="read", algorithm="tiff_stack", params={"order": "sinogram", "threads": 2}
	)

	stage = create_stage(config)
	result = _run(_state(projection_dir, count, size, config), stage, NoopStage())

	assert "read.tiff_stack" in STAGE_REGISTRY
	assert stage.contract.produces is SinoOrder
	np.testing.assert_array_equal(result.working_array, np.transpose(stack, (1, 0, 2)))
	assert result.dataset.physical_shape == ProjOrder(Theta=count, Y=size, X=size)
	assert result.source_window.pos == ProjOrder(Theta=0, Y=0, X=0)
	assert result.layout is SinoOrder


def test_tiff_stack_stage_reads_multi_page_tiff(tmp_path):
	count, size = 3, 4
	stack = np.arange(count * size * size, dtype=np.uint16).reshape(count, size, size)
	path = tmp_path / "projections.tif"
	tf.imwrite(path, stack, photometric="minisblack")
	config = StageConfig(kind="read", algorithm="tiff_stack")

	result = _run(_state(path, count, size, config), create_stage(config))

	np.testing.assert_array_equal(result.working_array, stack)


def test_tiff_stack_stage_reads_bounded_y_window(tmp_path):
	count, size = 2, 6
	projection_dir = tmp_path / "projections"
	projection_dir.mkdir()
	stack = np.arange(count * size * size, dtype=np.uint16).reshape(count, size, size)
	for index, image in enumerate(stack):
		tf.imwrite(projection_dir / f"projection_{index}.tif", image)
	config = StageConfig(
		kind="read", algorithm="tiff_stack", params={"y_start": 2, "y_stop": 4}
	)

	state = _state(projection_dir, count, size, config)
	state.source_window = next(state.dataset.iter_with(pad=Y(3)))
	result = _run(state, create_stage(config))

	np.testing.assert_array_equal(result.working_array, np.pad(stack, ((0, 0), (1, 1), (0, 0)), mode="edge"))


def test_tiff_stack_stage_reads_bounded_theta_and_y_window(tmp_path):
	count, size = 5, 6
	projection_dir = tmp_path / "projections"
	projection_dir.mkdir()
	stack = np.arange(count * size * size, dtype=np.uint16).reshape(count, size, size)
	for index, image in enumerate(stack):
		tf.imwrite(projection_dir / f"projection_{index}.tif", image, rowsperstrip=2)
	config = StageConfig(
		kind="read", algorithm="tiff_stack",
		params={"theta_start": 1, "theta_stop": 4, "y_start": 2, "y_stop": 5},
	)

	result = _run(_state(projection_dir, count, size, config), create_stage(config))

	np.testing.assert_array_equal(result.working_array, stack[1:4, 2:5, :])


def test_tiff_stack_stage_reads_strided_theta_window_with_matching_angles(tmp_path):
	count, size = 6, 4
	projection_dir = tmp_path / "projections"
	projection_dir.mkdir()
	stack = np.arange(count * size * size, dtype=np.uint16).reshape(count, size, size)
	for index, image in enumerate(stack):
		tf.imwrite(projection_dir / f"projection_{index}.tif", image)
	config = StageConfig(
		kind="read", algorithm="tiff_stack",
		params={"theta_start": 1, "theta_stop": 6, "theta_stride": 2},
	)

	result = _run(_state(projection_dir, count, size, config), create_stage(config))

	np.testing.assert_array_equal(result.working_array, stack[1:6:2])
	planned = _read_spec(
		create_stage(config), result.scan,
		dataset=result.dataset, source_window=result.source_window,
	)
	read_window = result.dataset.full_window().with_pad(["Y"])
	assert planned.shape == read_window.frange.length.to(ProjOrder)
	assert planned.dtype == read_window.dtype
	np.testing.assert_allclose(
		result.dataset.angles[result.source_window.axis_slice("Theta")],
		np.deg2rad([30, 90, 150]),
	)
	assert result.source_window.shape.Theta == 5
	assert result.working_array.shape.Theta == 3
	assert result.source_window.step == ProjOrder(Theta=2, Y=1, X=1)
	assert result.dataset.pos == ProjOrder(Theta=1, Y=0, X=0)
	assert result.dataset.shape == ProjOrder(Theta=5, Y=size, X=size)
	assert result.dataset.sample_step == result.source_window.step


def test_irregular_indices_and_angles_share_theta_selection_and_stride(tmp_path):
	projection_dir, scanlog, stack = _write_irregular_fixture(tmp_path)
	config = StageConfig(
		kind="read",
		algorithm="tiff_stack",
		params={"theta_start": 1, "theta_stop": 5, "theta_stride": 2},
	)

	result = _run(
		_irregular_state(projection_dir, scanlog, 4, [config]),
		create_stage(config),
	)

	np.testing.assert_array_equal(result.working_array, stack[1:5:2])
	np.testing.assert_array_equal(result.dataset.acquisition_indices, [0, 1, 3, 4, 5])
	np.testing.assert_allclose(
		np.rad2deg(result.dataset.angles), [0, 30, 90, 120, 150], atol=2e-5,
	)
	np.testing.assert_allclose(
		np.rad2deg(result.dataset.angles[result.source_window.axis_slice("Theta")]),
		[30, 120], atol=2e-5,
	)


def test_irregular_angles_reach_center_and_reconstruction(tmp_path, monkeypatch):
	projection_dir, scanlog, _stack = _write_irregular_fixture(tmp_path)
	read_config = StageConfig(
		kind="read", algorithm="tiff_stack", params={"order": "sinogram"},
	)
	center_config = StageConfig(
		kind="center", algorithm="entropy_local",
		params={"start": 2, "range": 0, "max_expansions": 0},
	)
	recon_config = StageConfig(
		kind="recon", algorithm="gridrec",
		params={"circle_mask": False},
	)
	seen_angles = []

	def recon(data, angles, **kwargs):
		seen_angles.append(np.asarray(angles).copy())
		target = kwargs.get("init_recon")
		if target is None:
			return np.ones((data.shape[0], data.shape[2], data.shape[2]), dtype=np.float32)
		target.fill(1)
		return target

	monkeypatch.setattr("tomopy.recon", recon)
	monkeypatch.setattr("tomopy.circ_mask", lambda data, **_kwargs: data)
	with PipelineRunContext() as context:
		state = _irregular_state(
			projection_dir, scanlog, 4, [read_config, center_config, recon_config],
		)
		state.storage = context.storage
		state = Pipeline([create_stage(read_config)], backend=NumpyBackend()).run(state)
		state.domain = DataDomain.ATTENUATION
		result = Pipeline([
			create_stage(center_config), create_stage(recon_config),
		], backend=NumpyBackend()).run(state)

	expected = np.deg2rad([0, 30, 90, 120, 150])
	assert len(seen_angles) == 2
	for angles in seen_angles:
		np.testing.assert_allclose(angles, expected)
	shape = result.working_array.shape
	assert (shape.Y, shape.Z, shape.X) == (4, 4, 4)


def test_irregular_source_count_mismatch_is_still_rejected(tmp_path):
	projection_dir, scanlog, _stack = _write_irregular_fixture(tmp_path)
	config = StageConfig(kind="read", algorithm="tiff_stack")
	with pytest.raises(ValueError, match="scan declares 4.*source contains 5"):
		_run(_irregular_state(projection_dir, scanlog, 4, [config], count=4), create_stage(config))


def test_legacy_tiff_chunk_parameters_are_not_runtime_stage_state():
	config = StageConfig(kind="read", algorithm="tiff_stack", params={
		"sinogram_chunk_size": 140,
		"chunk_overlap": 30,
	})
	stage = create_stage(config)
	assert not hasattr(stage, "sinogram_chunk_size")
	assert not hasattr(stage, "chunk_overlap")


def _stack_scan(path, count, rows, columns, **fields):
	return Scan(
		**fields,
		energy_keV=20,
		pixel_size_um=1.0,
		n_projections=count,
		degrees_per_fov=180,
		detector=Detector(pixel_size_um=1.0, rows=rows, columns=columns),
		acquisition=Acquisition(n_projections=count, rotation_end_deg=180),
		projections=TIFFStackProjections(format="tiff_stack", path=path, pattern="projection_*.tif"),
	)


def _write_stack(projection_dir, stack, **kwargs):
	projection_dir.mkdir()
	for index, image in enumerate(stack, start=1):
		tf.imwrite(projection_dir / f"projection_{index}.tif", image, **kwargs)


def _read_windows(scan, config, dataset):
	"""Read every window of ``dataset`` and return each window's data in projection order."""

	results = []
	for source_window in dataset:
		state = PipelineState(
			working_array=np.empty(0), scan=scan, recon=Recon(pipeline=[config]),
			dataset=dataset, source_window=source_window,
		)
		stages = [create_stage(config)]
		if stages[0].contract.produces is SinoOrder:
			stages.append(NoopStage())
		result = _run(state, *stages)
		data = np.asarray(result.working_array)
		results.append((source_window, data if result.layout is ProjOrder else data.transpose(1, 0, 2)))
	return results


@pytest.mark.parametrize("order", ["projection", "sinogram"])
@pytest.mark.parametrize("window", [WindowConfig(rows=2), WindowConfig(axis="Theta", theta=2)], ids=["Y", "Theta"])
@pytest.mark.parametrize("multi_page", [False, True], ids=["files", "multi_page"])
def test_tiff_stack_windows_read_no_header_but_the_first(tmp_path, monkeypatch, order, window, multi_page):
	count, rows, columns = 5, 6, 4
	stack = np.arange(count * rows * columns, dtype=np.uint16).reshape(count, rows, columns)
	if multi_page:
		path = tmp_path / "projection_stack.tif"
		tf.imwrite(path, stack, photometric="minisblack")
		first = path.name
	else:
		path = tmp_path / "projections"
		_write_stack(path, stack, rowsperstrip=2)
		first = "projection_1.tif"
	config = StageConfig(kind="read", algorithm="tiff_stack", params={"order": order})
	scan = _stack_scan(path, count, rows, columns)
	dataset = resolve_streaming_plan([create_stage(config)], scan, window)
	opened = []

	class CountingTiffFile(tf.TiffFile):
		def __init__(self, file, *args, **kwargs):
			opened.append(Path(file).name)
			super().__init__(file, *args, **kwargs)

	monkeypatch.setattr(tf, "TiffFile", CountingTiffFile)
	windows = _read_windows(scan, config, dataset)

	assert len(windows) > 1
	for source_window, data in windows:
		np.testing.assert_array_equal(data, stack[source_window.index])
	# A window reads at most the first file's header, and no other.
	assert set(opened) <= {first}
	assert len(opened) <= len(windows)


@pytest.mark.parametrize("window", [WindowConfig(rows=2), WindowConfig(axis="Theta", theta=2)], ids=["Y", "Theta"])
def test_tiff_stack_reads_the_files_listed_when_planned(tmp_path, window):
	count, size = 4, 4
	stack = np.arange(count * size * size, dtype=np.uint16).reshape(count, size, size)
	projection_dir = tmp_path / "projections"
	_write_stack(projection_dir, stack)
	config = StageConfig(kind="read", algorithm="tiff_stack")
	scan = _stack_scan(projection_dir, count, size, size)
	dataset = resolve_streaming_plan([create_stage(config)], scan, window)
	# A file that sorts first appears after planning; listing again would shift every projection.
	tf.imwrite(projection_dir / "projection_0.tif", np.full((size, size), 999, dtype=np.uint16))

	windows = _read_windows(scan, config, dataset)

	assert len(windows) == 2
	for source_window, data in windows:
		np.testing.assert_array_equal(data, stack[source_window.index])


@pytest.mark.parametrize(("odd", "same_size"), [
	(np.zeros((4, 5), dtype=np.uint16), False),
	(np.zeros((4, 4), dtype=np.uint32), False),
	(np.zeros((2, 8), dtype=np.uint16), True),
	(np.zeros((4, 4), dtype=np.int16), True),
], ids=["shape", "dtype", "same_size_shape", "same_size_dtype"])
def test_tiff_stack_file_with_another_shape_or_dtype_is_rejected(tmp_path, odd, same_size):
	count, size = 3, 4
	projection_dir = tmp_path / "projections"
	_write_stack(projection_dir, np.zeros((count, size, size), dtype=np.uint16))
	tf.imwrite(projection_dir / "projection_2.tif", odd)
	sizes = {path.stat().st_size for path in projection_dir.iterdir()}
	assert (len(sizes) == 1) is same_size
	config = StageConfig(kind="read", algorithm="tiff_stack")
	scan = _stack_scan(projection_dir, count, size, size)
	dataset = resolve_streaming_plan([create_stage(config)], scan, WindowConfig(rows=2))

	with pytest.raises(ValueError, match="TIFF files must have one shape and dtype"):
		_read_windows(scan, config, dataset)


@pytest.mark.parametrize("same_size", [False, True], ids=["other_size", "same_size"])
@pytest.mark.parametrize("index", [1, 0], ids=["when_planned", "first_after_planning"])
def test_tiff_stack_file_with_a_longer_header_is_read_at_its_own_offset(tmp_path, same_size, index):
	"""Projection ``index`` gets a longer header: the second before planning, the first after."""

	count, size = 3, 4
	stack = np.arange(count * size * size, dtype=np.uint16).reshape(count, size, size)
	projection_dir = tmp_path / "projections"
	_write_stack(projection_dir, stack)
	longer = tmp_path / "longer.tif"
	tf.imwrite(longer, stack[index], description="x" * 1000)
	if same_size:
		# Bytes after the image data leave every offset alone but match the sizes.
		for path in projection_dir.iterdir():
			with open(path, "ab") as handle:
				handle.write(bytes(longer.stat().st_size - path.stat().st_size))
	target = projection_dir / f"projection_{index + 1}.tif"
	if index:
		longer.replace(target)
	config = StageConfig(kind="read", algorithm="tiff_stack", params={"order": "sinogram"})
	scan = _stack_scan(projection_dir, count, size, size)
	dataset = resolve_streaming_plan([create_stage(config)], scan, WindowConfig(rows=2))
	if not index:
		longer.replace(target)
	offsets = set()
	for path in projection_dir.iterdir():
		with tf.TiffFile(path) as handle:
			offsets.add(handle.pages[0].dataoffsets[0])
	assert len(offsets) == 2
	assert (len({path.stat().st_size for path in projection_dir.iterdir()}) == 1) is same_size

	for source_window, data in _read_windows(scan, config, dataset):
		np.testing.assert_array_equal(data, stack[source_window.index])


class _AddAcquisitionIndexStage(ProjectionStage):
	"""Add each projection's acquisition index, as the worker's dataset records it."""

	dispatch = DispatchSpec(DispatchKind.PROCESS, "run_projection_kernel", per_projection=True)

	def run_projection(self, image, state):
		held = state.source_window.with_pad().int_iter("Theta")
		image += np.uint16(state.dataset.acquisition_indices[held[next(state.work_indices("Theta"))]])


@pytest.mark.system
def test_process_workers_keep_dataset_provenance_after_a_tiff_stack_read(tmp_path):
	count, size = 4, 4
	stack = np.arange(count * size * size, dtype=np.uint16).reshape(count, size, size)
	projection_dir = tmp_path / "projections"
	_write_stack(projection_dir, stack)
	config = StageConfig(kind="read", algorithm="tiff_stack")
	scan = _stack_scan(projection_dir, count, size, size)
	dataset = resolve_streaming_plan([create_stage(config)], scan)
	with PipelineRunContext(max_workers=2) as context:
		state = PipelineState(
			working_array=np.empty(0), scan=scan, recon=Recon(pipeline=[config], process_workers=2),
			dataset=dataset, source_window=next(iter(dataset)),
		)
		state.storage = context.storage
		state = Pipeline([create_stage(config)], backend=NumpyBackend()).run(state)
		result = context.executor.run_stage(state, _AddAcquisitionIndexStage())

		np.testing.assert_array_equal(
			np.asarray(result.working_array), stack + np.arange(count, dtype=np.uint16)[:, None, None],
		)


def _padded_windows(scan, config, window):
	"""Plan windows whose reads carry Y context from Paganin and X context from distortion."""

	return resolve_streaming_plan([
		create_stage(config),
		create_stage(StageConfig(kind="geometry", algorithm="detector_distortion", params={
			"center_px": 4.0, "coefficients": [0.0, 0.2, 0.05],
		})),
		create_stage(StageConfig(kind="phase", algorithm="paganin_filter", params={"alpha": 0.5})),
	], scan, window)


def _expected_window(stack, source_window):
	"""The window's projections with every row and column outside the detector copied from its edge."""

	pad = 32
	padded = np.pad(stack, ((0, 0), (pad, pad), (pad, pad)), mode="edge")
	held = source_window.with_pad()
	rows = slice(held.pos.Y + pad, held.pos.Y + held.shape.Y + pad)
	columns = slice(held.pos.X + pad, held.pos.X + held.shape.X + pad)
	return padded[source_window.index[0], rows, columns]


def _read_without_executor(scan, config, dataset):
	"""Read every window on a storage backend that has no run executor."""

	results = []
	with SharedNPManager() as (manager,):
		for source_window in dataset:
			state = PipelineState(
				working_array=np.empty(0), scan=scan, recon=Recon(pipeline=[config]),
				dataset=dataset, source_window=source_window,
			)
			state.storage = manager
			result = create_stage(config).run(state)
			data = np.asarray(result.working_array).copy()
			results.append((source_window, data if result.layout is ProjOrder else data.transpose(1, 0, 2)))
	return results


@pytest.mark.parametrize("order", ["projection", "sinogram"])
@pytest.mark.parametrize("window", [WindowConfig(rows=3), WindowConfig(axis="Theta", theta=3)], ids=["Y", "Theta"])
@pytest.mark.parametrize("executor", ["workers", "none", "none_without_preadv"])
def test_tiff_stack_reads_padded_windows_of_mixed_strip_layouts(tmp_path, monkeypatch, order, window, executor):
	"""Files of different strip layouts and header lengths give each padded window the same values.

	The run's workers read shares of the files; without a run executor, the
	Stage reads them in order, with ``preadv`` or, where it is missing, ``readinto``.
	"""

	count, rows, columns = 7, 8, 6
	stack = np.arange(count * rows * columns, dtype=np.uint16).reshape(count, rows, columns) * 7
	projection_dir = tmp_path / "projections"
	projection_dir.mkdir()
	for index, image in enumerate(stack, start=1):
		tf.imwrite(
			projection_dir / f"projection_{index}.tif", image, rowsperstrip=(1, 3, rows)[index % 3],
			**({"description": "x" * (50 * index)} if index % 2 else {}),
		)
	config = StageConfig(kind="read", algorithm="tiff_stack", params={"order": order, "threads": 2})
	scan = _stack_scan(projection_dir, count, rows, columns, ssd_cm=5.0)
	dataset = _padded_windows(scan, config, window)
	assert any(source_window.pad_before.X for source_window in dataset)
	assert any(source_window.pad_before.Y for source_window in dataset)

	if executor == "workers":
		windows = _read_windows(scan, config, dataset)
	else:
		if executor == "none_without_preadv":
			monkeypatch.delattr(os, "preadv", raising=False)
		windows = _read_without_executor(scan, config, dataset)

	assert len(windows) > 2
	for source_window, data in windows:
		np.testing.assert_array_equal(data, _expected_window(stack, source_window))


@pytest.mark.parametrize("executor", ["workers", "none", "none_without_preadv"])
def test_tiff_stack_read_rejects_a_file_that_ends_before_its_rows(tmp_path, monkeypatch, executor):
	count, size = 4, 6
	stack = np.arange(count * size * size, dtype=np.uint16).reshape(count, size, size)
	projection_dir = tmp_path / "projections"
	_write_stack(projection_dir, stack)
	config = StageConfig(kind="read", algorithm="tiff_stack")
	scan = _stack_scan(projection_dir, count, size, size)
	dataset = resolve_streaming_plan([create_stage(config)], scan)
	truncated = projection_dir / "projection_3.tif"
	with tf.TiffFile(truncated) as handle:
		end = handle.pages[0].dataoffsets[0] + 2 * size * stack.itemsize
	with open(truncated, "r+b") as handle:
		handle.truncate(end)

	if executor == "none_without_preadv":
		monkeypatch.delattr(os, "preadv", raising=False)
	with pytest.raises(ValueError, match="ends before the image rows"):
		if executor == "workers":
			_read_windows(scan, config, dataset)
		else:
			_read_without_executor(scan, config, dataset)


@pytest.mark.parametrize("order", ["projection", "sinogram"])
def test_tiff_stack_read_finishes_short_positioned_reads(tmp_path, monkeypatch, order):
	"""Rows that the kernel returns in parts, and more rows than one positioned read takes, are read whole."""

	import itertools

	import lftomo.util.io as io

	if not hasattr(os, "preadv"):
		pytest.skip("the platform has no os.preadv")
	count, rows, columns = 5, 8, 6
	stack = np.arange(count * rows * columns, dtype=np.uint16).reshape(count, rows, columns) * 5
	projection_dir = tmp_path / "projections"
	_write_stack(projection_dir, stack, rowsperstrip=3)
	preadv = os.preadv
	# Bytes returned per call: part of a row, a row and a byte, ... A row holds 12 bytes.
	limits = itertools.cycle((1, 7, 2, 13, 30))
	requested = []

	def short_preadv(descriptor, buffers, offset):
		requested.append(len(buffers))
		limit, parts = next(limits), []
		for buffer in buffers:
			if limit <= 0:
				break
			parts.append(buffer[:limit])
			limit -= len(parts[-1])
		return preadv(descriptor, parts, offset)

	monkeypatch.setattr(os, "preadv", short_preadv)
	monkeypatch.setattr(io, "_IOV_MAX", 3)
	config = StageConfig(kind="read", algorithm="tiff_stack", params={"order": order})
	scan = _stack_scan(projection_dir, count, rows, columns, ssd_cm=5.0)
	dataset = _padded_windows(scan, config, WindowConfig(axis="Theta", theta=2))
	# Every row of a projection is its own run in the target, more of them than one call takes.
	assert all(source_window.pad_before.X for source_window in dataset)
	assert all(source_window.shape.Y > 3 for source_window in dataset)

	for source_window, data in _read_without_executor(scan, config, dataset):
		np.testing.assert_array_equal(data, _expected_window(stack, source_window))
	assert max(requested) == 3


@pytest.mark.parametrize("order", ["projection", "sinogram"])
@pytest.mark.parametrize("dtype", [np.float32, np.uint16])
@pytest.mark.parametrize("executor", ["workers", "none"])
def test_tiff_stack_reads_files_of_the_other_byte_order(tmp_path, order, dtype, executor):
	"""A stack in the other byte order gives the same values in every padded window, edges included.

	Rows are copied as stored and swapped where they were read, before the
	generated edges are made from them. The thread-pool reads kept for callers
	outside a run refuse such a stack.
	"""

	import sys

	from lftomo.pipeline.stages.read import _read_window
	from lftomo.util.io import distribute_tiff_read

	count, rows, columns = 7, 8, 6
	stack = (np.arange(count * rows * columns).reshape(count, rows, columns) * 3 + 1).astype(dtype)
	projection_dir = tmp_path / "projections"
	_write_stack(projection_dir, stack, byteorder=">" if sys.byteorder == "little" else "<")
	config = StageConfig(kind="read", algorithm="tiff_stack", params={"order": order, "threads": 2})
	scan = _stack_scan(projection_dir, count, rows, columns, ssd_cm=5.0)
	dataset = _padded_windows(scan, config, WindowConfig(rows=3))
	assert any(source_window.pad_before.X for source_window in dataset)

	windows = _read_windows(scan, config, dataset) if executor == "workers" else _read_without_executor(
		scan, config, dataset,
	)
	assert len(windows) > 2
	for source_window, data in windows:
		np.testing.assert_array_equal(data, _expected_window(stack, source_window))

	source_window = next(iter(dataset))
	state = PipelineState(
		working_array=np.empty(0), scan=scan, recon=Recon(pipeline=[config]), dataset=dataset,
		source_window=source_window,
	)
	read_window = _read_window(state)
	files = [projection_dir / f"projection_{index}.tif" for index in range(1, count + 1)]
	target = SharedNPArray(
		f"lftomo_other_order_{os.getpid()}_{order}_{np.dtype(dtype).name}_{executor}",
		read_window.with_pad().frange.length.to(ProjOrder), dtype, allocate=True,
	)
	try:
		with pytest.raises(ValueError, match="byte order"):
			distribute_tiff_read(files, target, read_window, source_page_offset=dataset.source_page_offset)
	finally:
		target.shutdown()


def test_a_direct_read_after_a_run_context_starts_no_workers(tmp_path):
	"""A caller-owned backend that a run context used reads in this process once that context has ended."""

	import multiprocessing

	count, size = 4, 6
	stack = np.arange(count * size * size, dtype=np.uint16).reshape(count, size, size)
	_write_stack(tmp_path / "projections", stack)
	config = StageConfig(kind="read", algorithm="tiff_stack")
	with SharedNPManager() as (manager,):
		with PipelineRunContext(storage=manager, max_workers=2):
			pass
		children = set(multiprocessing.active_children())
		state = _state(tmp_path / "projections", count, size, config)
		state.storage = manager
		result = create_stage(config).run(state)
		np.testing.assert_array_equal(np.asarray(result.working_array), stack)
		assert set(multiprocessing.active_children()) <= children


@pytest.mark.parametrize("order", ["projection", "sinogram"])
def test_thread_pool_tiff_reads_kept_for_callers_outside_a_run_fill_each_padded_window(tmp_path, order):
	"""``distribute_tiff_read`` and ``distribute_tiff_sinogram_read`` still place every row the Stage reads.

	With the generated edges filled as the Stage fills them, each window holds
	the same values as the Stage's worker-process read.
	"""

	from lftomo.pipeline.stages.read import _fill_generated_edges, _read_window
	from lftomo.util.io import distribute_tiff_read, distribute_tiff_sinogram_read

	count, rows, columns = 7, 8, 6
	stack = np.arange(count * rows * columns, dtype=np.uint16).reshape(count, rows, columns) * 7
	projection_dir = tmp_path / "projections"
	_write_stack(projection_dir, stack)
	config = StageConfig(kind="read", algorithm="tiff_stack", params={"order": order})
	scan = _stack_scan(projection_dir, count, rows, columns, ssd_cm=5.0)
	dataset = _padded_windows(scan, config, WindowConfig(rows=3))
	files = [projection_dir / f"projection_{index}.tif" for index in range(1, count + 1)]
	read, layout = (
		(distribute_tiff_read, ProjOrder) if order == "projection" else (distribute_tiff_sinogram_read, SinoOrder)
	)

	assert any(source_window.pad_before.X for source_window in dataset)
	for number, source_window in enumerate(dataset):
		state = PipelineState(
			working_array=np.empty(0), scan=scan, recon=Recon(pipeline=[config]),
			dataset=dataset, source_window=source_window,
		)
		read_window = _read_window(state)
		target = SharedNPArray(
			f"lftomo_kept_tiff_{os.getpid()}_{order}_{number}", read_window.with_pad().frange.length.to(layout),
			stack.dtype, allocate=True,
		)
		try:
			read(files, target, read_window, thread_max=2, source_page_offset=dataset.source_page_offset)
			data = target.array()
			_fill_generated_edges(data, read_window.internal, layout)
			data = data.copy() if layout is ProjOrder else data.transpose(1, 0, 2).copy()
		finally:
			target.shutdown()
		np.testing.assert_array_equal(data, _expected_window(stack, source_window))
