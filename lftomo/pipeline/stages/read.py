"""Projection input stages."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import Field, model_validator

from lftomo.angles import (
	angles_from_indices,
	hardware_timestamps,
	indices_from_angles,
	indices_from_hardware_timestamps,
	validate_acquisition_indices,
)
from lftomo.config import (
	ExplicitAngleSource,
	HDF5AngleSource,
	HDF5DxchangeProjections,
	HardwareTimestampAngleSource,
	NoiseRealisation,
	TIFFStackProjections,
	UniformAngleSource,
)
from lftomo.pipeline.core import (
	BoundedWorkRequest, BufferSpec, PipelineState, Stage, StageContract, StageParams,
)
from lftomo.pipeline.domains import DataDomain
from lftomo.storage import ManagedBuffer
from lftomo.util.shapes import DataShape, FlatFieldOrder, GenericOrder, ProjOrder, SinoOrder, Theta, X
from lftomo.util.window import TomoWindow


def _output_contract(order: str, *, required_metadata: tuple[str, ...],
		produces_artifacts: tuple[str, ...] = ()) -> StageContract:
	return StageContract(
		produces=ProjOrder if order == "projection" else SinoOrder,
		cacheable_prefix=True,
		produces_domain=DataDomain.RAW,
		window_axes=("Theta", "Y"),
		required_metadata=required_metadata,
		produces_artifacts=produces_artifacts,
		managed_artifacts=produces_artifacts,
	)


def _storage(state: PipelineState):
	if state.storage is None:
		raise RuntimeError("read stages require an active PipelineRunContext")
	return state.storage


def _source_angles(
	scan,
	count: int,
	*,
	hdf5_handle=None,
) -> tuple[np.ndarray, np.ndarray]:
	acquisition = scan.acquisition
	planned = acquisition.n_projections
	source = acquisition.angle_source
	angles = None
	if isinstance(source, UniformAngleSource):
		indices = np.arange(count, dtype=np.int64)
	elif isinstance(source, ExplicitAngleSource):
		indices = source.acquisition_indices
		angles = (
			None if source.angles_degrees is None
			else np.deg2rad(np.asarray(source.angles_degrees, dtype=np.float64))
		)
	elif isinstance(source, HardwareTimestampAngleSource):
		timestamps = hardware_timestamps(
			source.path,
			column=source.timestamp_column,
			delimiter=source.delimiter,
			header_rows=source.header_rows,
		)
		indices = indices_from_hardware_timestamps(
			timestamps, recorded_count=count, planned_count=planned,
		)
	elif isinstance(source, HDF5AngleSource):
		if hdf5_handle is None:
			raise ValueError("hdf5 angle source requires an HDF5 projection source")
		if source.path not in hdf5_handle:
			raise ValueError(f"HDF5 angle dataset {source.path!r} is missing")
		angles = np.asarray(hdf5_handle[source.path], dtype=np.float64)
		if source.units == "degrees":
			angles = np.deg2rad(angles)
		indices = None
	else:  # pragma: no cover - discriminated config union is exhaustive
		raise TypeError(f"unsupported angle source: {type(source).__name__}")

	if indices is None:
		indices = indices_from_angles(
			angles,
			recorded_count=count,
			planned_count=planned,
			rotation_start_deg=acquisition.rotation_start_deg,
			rotation_end_deg=acquisition.rotation_end_deg,
		)
	else:
		indices = validate_acquisition_indices(
			indices, recorded_count=count, planned_count=planned,
		)
	expected_angles = angles_from_indices(
		indices,
		planned_count=planned,
		rotation_start_deg=acquisition.rotation_start_deg,
		rotation_end_deg=acquisition.rotation_end_deg,
	)
	if angles is not None:
		# Recovering indices above validates angle/index consistency. Explicit
		# sources that supplied both still need that same check.
		resolved = indices_from_angles(
			angles,
			recorded_count=count,
			planned_count=planned,
			rotation_start_deg=acquisition.rotation_start_deg,
			rotation_end_deg=acquisition.rotation_end_deg,
		)
		if not np.array_equal(resolved, indices):
			raise ValueError("angles and acquisition indices select different slots")
		resolved_angles = np.asarray(angles, dtype=np.float32)
	else:
		resolved_angles = expected_angles
	return indices, resolved_angles


@dataclass(frozen=True)
class SourceMetadata:
	"""One source-header probe, ready to become the run's TomoDataSet."""

	physical_shape: ProjOrder
	dtype: np.dtype
	angles: np.ndarray
	acquisition_indices: np.ndarray
	source_files: tuple[Path, ...] | None = None
	source_page_offset: int | None = None


def _validated_source_metadata(
	scan,
	stage: Stage,
	*,
	shape,
	dtype,
	hdf5_handle=None,
) -> SourceMetadata:
	if len(shape) != 3:
		raise ValueError("projection source must have (Theta, Y, X) dimensions")
	physical_shape = ProjOrder(*map(int, shape))
	declared = scan.projection_shape()
	if physical_shape != declared:
		if physical_shape.Theta != declared.Theta:
			raise ValueError(
				f"scan declares {declared.Theta} projections but source contains "
				f"{physical_shape.Theta}"
			)
		raise ValueError(
			f"scan declares projection shape {declared} but source header contains {physical_shape}"
		)
	if (
		isinstance(stage, TIFFStackReadStage)
		and stage.params.projection_count is not None
		and physical_shape.Theta != stage.params.projection_count
	):
		raise ValueError(
			f"read stage declares {stage.params.projection_count} projections but TIFF source "
			f"contains {physical_shape.Theta}"
		)
	indices, angles = _source_angles(
		scan, physical_shape.Theta, hdf5_handle=hdf5_handle,
	)
	return SourceMetadata(
		physical_shape=physical_shape,
		dtype=np.dtype(dtype),
		angles=angles,
		acquisition_indices=indices,
	)


def probe_source_metadata(scan, stage: Stage) -> SourceMetadata:
	"""Open one source file once and resolve the complete acquisition metadata."""

	source = scan.projections
	if isinstance(stage, HDF5DxchangeReadStage):
		import h5py

		if not isinstance(source, HDF5DxchangeProjections):
			raise TypeError("read.hdf5_dxchange requires HDF5DxchangeProjections scan metadata")
		with h5py.File(source.path, "r") as handle:
			if source.data_path not in handle:
				raise ValueError(
					f"dxchange projection dataset {source.data_path!r} is missing from {source.path}"
				)
			data = handle[source.data_path]
			return _validated_source_metadata(
				scan, stage, shape=data.shape, dtype=data.dtype, hdf5_handle=handle,
			)
	if isinstance(stage, TIFFStackReadStage):
		import tifffile as tf

		if not isinstance(source, TIFFStackProjections):
			raise TypeError("read.tiff_stack requires TIFFStackProjections scan metadata")
		from lftomo.util.io import _tiff_stack_page_offset

		files = stage._source_files(source)
		with tf.TiffFile(files[0]) as handle:
			page = handle.pages[0]
			count = len(files) if len(files) > 1 else len(handle.pages)
			metadata = _validated_source_metadata(
				scan, stage, shape=(count, *page.shape), dtype=page.dtype,
			)
		if len(files) == 1:
			return metadata
		# Every window reads this listing, and reads a file of the first file's
		# size at the checked offset without opening its header.
		return replace(
			metadata, source_files=tuple(files), source_page_offset=_tiff_stack_page_offset(files),
		)
	raise TypeError(f"unsupported read stage for source probing: {stage.name}")


def _advise_following_frames(path, data, theta: slice) -> None:
	"""Drop this Theta window's frames from the cache and prefetch the next.

	Windows stream forward through a contiguous dataset, so the frames after
	this window are the next read. The advice only fills the page cache while
	the current window computes; it allocates no process memory. One call per
	frame: a single large range is truncated by the kernel's readahead limit.
	"""

	from lftomo.util.io import advise_runs

	offset = data.id.get_offset()
	if offset is None or (theta.step or 1) != 1:
		return
	frame = int(np.prod(data.shape[1:])) * data.dtype.itemsize
	stop = min(data.shape[0], theta.stop + (theta.stop - theta.start))
	# This window's frames are now in the run's buffer; drop their pages so a
	# full scan does not accumulate in the memory cgroup's cache.
	advise_runs(path, [(offset + theta.start * frame, (theta.stop - theta.start) * frame)], "dontneed",
		background=True)
	advise_runs(path, [(offset + index * frame, frame) for index in range(theta.stop, stop)], "willneed",
		background=True)


def _read_window(state: PipelineState, window: TomoWindow | None = None) -> TomoWindow:
	"""Clip a scope to physical samples, retaining its held-buffer coordinates."""

	window = state.source_window.with_pad() if window is None else window
	zero = window.pad_before.make_with(0)
	return window.rescope(
		pad=window.pad_before + type(zero).param_max(-window.pos, zero),
		pad_after=window.pad_after + type(zero).param_max(window.shape + window.pos - state.dataset.physical_shape, zero),
	)


def _fill_generated_edges(target: np.ndarray, kept: TomoWindow, layout: type[DataShape]) -> None:
	"""Copy detector edges into generated rows, then columns and corners.

	``kept`` is the window of the rows and columns that exist, in ``target``'s own coordinates.
	"""

	rows_kept = kept.axis_slice("Y")
	rows = np.moveaxis(target, layout.axis_of("Y"), 0)
	rows[:rows_kept.start] = rows[rows_kept.start]
	rows[rows_kept.stop:] = rows[rows_kept.stop - 1]
	columns_kept = kept.axis_slice("X")
	columns = np.moveaxis(target, layout.axis_of("X"), 0)
	columns[:columns_kept.start] = columns[columns_kept.start]
	columns[columns_kept.stop:] = columns[columns_kept.stop - 1]


def _projection_write_region(state: PipelineState, stage: Stage) -> tuple[tuple[slice, slice], TomoWindow]:
	"""Locate a projection Stage's written samples in the plane it reads.

	Returns the Y and X slices of the write region in the plane of the Stage's read window, and the
	window of the written samples that exist, in the write region's own coordinates, as
	``_fill_generated_edges`` takes it.
	"""

	writes = stage._window(state)
	reads = stage._window(state, read=True)
	selected = writes.internal.rescope(pos=writes.internal.pos - reads.internal.pos)
	kept = _read_window(state, writes).internal
	return (
		(selected.axis_slice("Y"), selected.axis_slice("X")),
		kept.rescope(pos=kept.pos - writes.internal.pos),
	)


def read_output_dtype(stage: Stage, window: TomoWindow) -> np.dtype:
	"""Derive read precision from canonical source/work dtypes."""

	return np.dtype(
		window.internal.dtype if getattr(getattr(stage, "params", None), "noise", None) is not None
		else window.dtype
	)


def _bind_source_state(
	state: PipelineState,
	working,
	read_window: TomoWindow,
	stage: Stage,
) -> PipelineState:
	shape = read_window.with_pad().frange.length.to(type(working.shape))
	if working.shape != shape or np.dtype(working.dtype) != read_output_dtype(stage, read_window):
		raise ValueError("read allocation disagrees with the planned source window")
	result = state.with_array(working, domain=DataDomain.RAW)
	if result.dataset is not state.dataset or result.source_window is not state.source_window:
		raise AssertionError("read replaced canonical plan geometry")
	return result


class HDF5DxchangeReadStage(Stage):
	"""Read projections and optional calibration fields from dxchange HDF5."""

	name = "read.hdf5_dxchange"

	contract = _output_contract(
		"projection", required_metadata=("projections.path", "projections.data_path"),
	)

	class Params(StageParams):
		order: Literal["projection", "sinogram"] = "projection"
		theta_start: int = 0
		theta_stop: int | None = None
		theta_stride: int = Field(default=1, ge=1)
		y_start: int = 0
		y_stop: int | None = None
		calibration_policy: Literal["ignore", "optional", "required"] = "optional"
		noise: NoiseRealisation | None = None
		theta_start_degrees: float | None = None
		theta_stop_degrees: float | None = None

		@model_validator(mode="before")
		@classmethod
		def normalize_theta_count(cls, values):
			values = dict(values)
			count = values.pop("theta_count", None)
			if values.get("theta_stop") is None:
				values["theta_stop"] = count
			return values

	@classmethod
	def contract_for(cls, params: Params) -> StageContract:
		artifacts = ("white_fields", "dark_fields") if params.calibration_policy == "required" else ()
		return replace(
			cls.contract,
			produces=ProjOrder if params.order == "projection" else SinoOrder,
			produces_artifacts=artifacts, managed_artifacts=artifacts,
		)

	def bounded_work_requests(self, input_spec: BufferSpec) -> tuple[BoundedWorkRequest, ...]:
		if self.params.noise is None:
			return ()
		return tuple(BoundedWorkRequest(
			f"_noise_{name}", BufferSpec(X(input_spec.shape.X), np.float64), f"noise_{name}",
		) for name in ("dark", "sigma", "samples"))

	def _add_noise(self, state: PipelineState) -> None:
		from lftomo.pipeline.execution import _prepare_bounded_work, _release_bounded_work

		noise = self.params.noise
		window = _read_window(state)
		requests = _prepare_bounded_work(state, (self,))
		try:
			columns = window.internal.axis_slice("X")
			dark = state.artifacts["_noise_dark"].array()[columns]
			sigma = state.artifacts["_noise_sigma"].array()[columns]
			samples = state.artifacts["_noise_samples"].array()[columns]
			fields = state.artifacts["dark_fields"].array()
			working = np.asarray(state.working_array)
			for row, source_row in zip(window.internal.int_iter("Y"), window.int_iter("Y")):
				# NumPy median owns an unavoidable dark-frame-by-X temporary;
				# preserve the calibration input artifact for downstream consumers.
				np.median(fields[:, row, columns], axis=0, out=dark)
				for projection, source_projection in zip(
					window.internal.int_iter("Theta"), window.int_iter("Theta"),
				):
					image = working[state.layout.point_index(Theta=projection, Y=row, X=columns)]
					acquisition = int(state.dataset.acquisition_indices[source_projection])
					rng = np.random.Generator(np.random.PCG64(
						np.random.SeedSequence([noise.seed, acquisition, source_row]),
					))
					rng.standard_normal(out=samples)
					np.subtract(image, dark, out=sigma)
					np.maximum(sigma, 0, out=sigma)
					np.multiply(sigma, noise.gain, out=sigma)
					np.add(sigma, noise.read, out=sigma)
					np.sqrt(sigma, out=sigma)
					np.multiply(samples, sigma, out=samples)
					np.add(image, samples, out=image)
		finally:
			_release_bounded_work(state, requests)

	def run(self, state: PipelineState) -> PipelineState:
		import h5py

		if state.backend.name != "numpy":
			raise TypeError("HDF5DxchangeReadStage currently requires the NumPy backend")
		source = state.scan.projections
		if not isinstance(source, HDF5DxchangeProjections):
			raise TypeError("read.hdf5_dxchange requires HDF5DxchangeProjections scan metadata")
		read_window = _read_window(state)
		dataset = state.dataset
		layout = self.contract.produces
		shape = read_window.with_pad().frange.length.to(layout)

		with h5py.File(source.path, "r") as handle:
			if source.data_path not in handle:
				raise ValueError(
					f"dxchange projection dataset {source.data_path!r} is missing from {source.path}"
				)
			data = handle[source.data_path]
			if data.ndim != 3:
				raise ValueError(f"{source.data_path!r} must have (Theta, Y, X) dimensions")
			if ProjOrder(*data.shape) != dataset.physical_shape:
				raise ValueError(
					"HDF5 source shape changed after the plan-time metadata probe"
				)
			if np.dtype(data.dtype) != np.dtype(dataset.dtype):
				raise ValueError("HDF5 source dtype changed after the plan-time metadata probe")
			memory = _storage(state).allocate(
				shape, read_output_dtype(self, read_window), role="raw_staging",
				reuse_from=("raw_staging", "reconstruction"),
			)
			target = memory.array()
			selection = read_window.index
			if layout is ProjOrder and data.chunks is None and data.compression is None:
				data.read_direct(target, source_sel=selection, dest_sel=read_window.internal.index)
				read_strategy = "direct"
				_advise_following_frames(source.path, data, read_window.axis_slice("Theta"))
			else:
				read_strategy = "bounded_scratch"
				selected_count = shape.Theta
				chunk = min(32, selected_count)
				theta_slice = read_window.axis_slice("Theta")
				y_slice = read_window.axis_slice("Y")
				for offset in range(0, selected_count, chunk):
					count = min(chunk, selected_count - offset)
					start = theta_slice.start + offset * theta_slice.step
					stop = start + count * theta_slice.step
					scratch = np.empty(
						(count, read_window.shape.Y, dataset.physical_shape.X), dtype=dataset.dtype,
					)
					data.read_direct(
						scratch,
						source_sel=np.s_[start:stop:theta_slice.step, y_slice, :],
					)
					target[layout.point_index(
						Theta=slice(offset, offset + count), Y=read_window.internal.axis_slice("Y"),
						X=read_window.internal.axis_slice("X"),
					)] = scratch if layout is ProjOrder else scratch.transpose(1, 0, 2)

			artifacts = dict(state.artifacts)
			artifacts["hdf5_read_strategy"] = read_strategy
			calibration_inputs = []
			if self.params.calibration_policy != "ignore":
				missing = [
					path for path in (source.white_path, source.dark_path) if path not in handle
				]
				if missing and self.params.calibration_policy == "required":
					raise ValueError(
						"dxchange calibration dataset(s) missing: " + ", ".join(missing)
					)
				if not missing:
					calibration_inputs.extend((
						("white_fields", source.white_path), ("dark_fields", source.dark_path),
					))
			noise_dark_only = self.params.noise is not None and not calibration_inputs
			if noise_dark_only:
				if source.dark_path not in handle:
					raise ValueError(f"raw noise requires dark dataset {source.dark_path!r}")
				calibration_inputs.append(("dark_fields", source.dark_path))
			for artifact_name, path in calibration_inputs:
				calibration = handle[path]
				if self.params.noise is not None and artifact_name == "dark_fields" and (
					calibration.ndim != 3 or calibration.shape[0] == 0
					or calibration.shape[1:] != (dataset.physical_shape.Y, dataset.physical_shape.X)
				):
					raise ValueError("raw noise requires non-empty dark frames matching the detector")
				artifact_shape = GenericOrder(calibration.shape[0], shape.Y, shape.X)
				artifact = _storage(state).allocate(
					artifact_shape, calibration.dtype, role=artifact_name,
					reuse_from=(artifact_name,) if noise_dark_only else (),
				)
				calibration.read_direct(
					artifact.array(), source_sel=np.s_[:, read_window.axis_slice("Y"), :],
					dest_sel=np.s_[
						:, read_window.internal.axis_slice("Y"), read_window.internal.axis_slice("X"),
					],
				)
				artifacts[artifact_name] = artifact
		result = _bind_source_state(state, memory, read_window, self)
		result.artifacts = artifacts
		try:
			if self.params.noise is not None:
				self._add_noise(result)
			_fill_generated_edges(target, read_window.internal, layout)
			for artifact_name, _path in calibration_inputs:
				_fill_generated_edges(result.artifacts[artifact_name].array(), read_window.internal, FlatFieldOrder)
		finally:
			if noise_dark_only:
				_storage(result).retire(result.artifacts.pop("dark_fields"), role="dark_fields")
		return result


class TIFFStackReadStage(Stage):
	"""Read a naturally sorted TIFF stack through lftomo's direct-byte reader."""

	name = "read.tiff_stack"

	contract = _output_contract(
		"projection", required_metadata=("projections.path", "projections.pattern"),
	)

	class Params(StageParams):
		order: Literal["projection", "sinogram"] = "projection"
		workers: int | None = Field(default=None, gt=0)
		"""The most worker processes that read a window's files; by default every worker of the run."""
		y_start: int = 0
		y_stop: int | None = None
		theta_start: int = 0
		theta_stop: int | None = None
		theta_stride: int = Field(default=1, ge=1)
		pattern: str | None = None
		projection_count: int | None = None

		@model_validator(mode="before")
		@classmethod
		def discard_legacy_chunk_options(cls, values):
			values = dict(values)
			values.pop("sinogram_chunk_size", None)
			values.pop("chunk_overlap", None)
			return values

	@classmethod
	def contract_for(cls, params: Params) -> StageContract:
		return replace(cls.contract, produces=ProjOrder if params.order == "projection" else SinoOrder)

	def _source_files(self, source: TIFFStackProjections) -> list[Path]:
		from natsort import natsorted

		path = Path(source.path)
		pattern = self.params.pattern or source.pattern
		files = natsorted(path.glob(pattern)) if path.is_dir() else [path]
		if not files:
			raise FileNotFoundError(f"no TIFF projections match {path / source.pattern}")
		return files

	# Set by the runner on a copy of the Stage when a sweep reads ahead: it
	# starts the next window's read and returns this window's, started
	# earlier, or the error starting it raised. The Stage then finishes that
	# read instead of starting one.
	_started: "Callable[[], _StartedRead | Exception] | None" = None

	def run(self, state: PipelineState) -> PipelineState:
		started = self._start_read(state) if self._started is None else self._started()
		if isinstance(started, Exception):
			raise started
		if started.window is not state.source_window:
			raise AssertionError("a read started for another window")
		if started.futures:
			started.executor._collect(started.futures)
		return _bind_source_state(state, started.memory, _read_window(state), self)

	def _start_read(self, state: PipelineState) -> _StartedRead:
		"""Allocate the window's raw buffer and start reading it.

		With the run's process executor, worker processes read contiguous shares
		of the window's files into the shared buffer, at most ``workers`` of them,
		and generate their projections' edges; ``run`` waits for them. Without
		one, as when a Stage runs on a storage backend outside a run context,
		this process reads the files in order before returning: Stages start no
		pools or threads of their own.
		"""
		from lftomo.util.io import _tiff_read_sources

		if state.backend.name != "numpy":
			raise TypeError("TIFFStackReadStage currently requires the NumPy backend")
		if not isinstance(state.scan.projections, TIFFStackProjections):
			raise TypeError("read.tiff_stack requires TIFFStackProjections scan metadata")

		dataset = state.dataset
		files = dataset.source_files
		if files is None:
			files = self._source_files(state.scan.projections)
		read_window = _read_window(state)
		layout = self.contract.produces
		shape = read_window.with_pad().frange.length.to(layout)
		memory = _storage(state).allocate(
			shape, dataset.dtype, role="raw_staging",
			reuse_from=("raw_staging", "reconstruction"),
		)
		physical_shape, sources, swap = _tiff_read_sources(files, memory, read_window, dataset.source_page_offset)
		executor = state.executor or getattr(state.storage, "pipeline_executor", None)
		if executor is None or not isinstance(memory, ManagedBuffer):
			_read_tiff_share(memory, read_window, physical_shape, Theta.drange(0, len(sources), 1), sources, swap)
			return _StartedRead(state.source_window, memory)
		count = min(self.params.workers or executor.max_workers, executor.max_workers, len(sources))
		bounds = [len(sources) * share // count for share in range(count + 1)]
		futures = executor._submit(_read_tiff_share, (
			(memory, read_window, physical_shape, Theta.drange(start, stop, 1), sources[start:stop], swap)
			for start, stop in zip(bounds, bounds[1:])
		))
		return _StartedRead(state.source_window, memory, futures, executor)


@dataclass(frozen=True)
class _StartedRead:
	"""A window's raw buffer and the worker tasks still reading into it."""

	window: TomoWindow
	memory: ManagedBuffer
	futures: tuple = ()
	executor: object = None

	def abandon(self) -> None:
		"""Stop reading a window that will not run: the caller is failing."""

		if self.futures:
			self.executor._abandon(self.futures)


def _read_tiff_share(
	memory, read_window: TomoWindow, physical_shape: ProjOrder, projections, sources, swap: bool = False,
) -> None:
	"""Read one share of a window's files into the held buffer and generate their projections' edges.

	``projections`` holds the buffer's Theta positions of ``sources``. Rows are
	copied as stored; with ``swap`` the files are in the other byte order, so the
	rows read are swapped in place before each projection's edges are made from
	its own rows and columns.
	"""
	from lftomo.util.io import _read_tiff_files

	_read_tiff_files(memory, read_window, physical_shape, projections, sources)
	layout = type(memory.shape)
	held = memory.array()[projections.slice_index(memory.shape)]
	if swap:
		rows, columns = read_window.internal.axis_slice("Y"), read_window.internal.axis_slice("X")
		read = held[:, rows, columns] if layout is ProjOrder else held[rows, :, columns]
		read.byteswap(inplace=True)
	_fill_generated_edges(held, read_window.internal, layout)
