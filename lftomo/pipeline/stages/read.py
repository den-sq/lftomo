"""Projection input stages."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
import mmap
import os
from pathlib import Path
from threading import Thread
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
	BoundedWorkRequest, BufferSpec, OutputRequest, PipelineState, Stage, StageContract, StageParams,
	_StageInput, allocate_output,
)
from lftomo.pipeline.domains import DataDomain
from lftomo.storage import ManagedBuffer, _RETENTION_PIN
from lftomo.util.shapes import DataShape, GenericOrder, Proj, ProjOrder, SinoOrder, Theta, X
from lftomo.util.window import TomoDataSet, TomoWindow


def _output_contract(order: str, *, required_metadata: tuple[str, ...]) -> StageContract:
	return StageContract(
		produces=ProjOrder if order == "projection" else SinoOrder,
		cacheable_prefix=True,
		produces_domain=DataDomain.RAW,
		window_axes=("Theta", "Y"),
		required_metadata=required_metadata,
	)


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


def _strip_bytes(window: TomoWindow, dataset: TomoDataSet) -> int:
	"""One projection's physical strip, excluding generated detector edges."""

	return window.shape.extract(Proj).nbytes(dataset.dtype)


def _advise_rows(
	state: PipelineState, data, window: TomoWindow, rows: TomoWindow,
	following: TomoWindow | None, retain: bool,
) -> Thread | None:
	"""Release consumed pages and fetch the next Y window's fresh strip.

	HDF5 can read a whole sieve past the start of the fresh rows even
	when the retained overlap shortened the selection. Leave that tail
	and the page straddling the next selection in cache.
	"""

	from lftomo.util.io import advise_runs, selection_runs

	offset = data.id.get_offset()
	if offset is None or not hasattr(os, "posix_fadvise"):
		return None
	dataset = state.dataset

	def runs(selection):
		return selection_runs(
			selection.index, shape=dataset.physical_shape, dtype=data.dtype, offset=offset,
		)

	used = runs(rows)
	if not used:
		return None
	ahead = []
	end = offset + data.id.get_storage_size()
	if following is not None:
		next_read = _read_window(state, following.with_pad())
		shared = _shared_rows(window, next_read) if retain else None
		fresh = next_read if shared is None else shared[2]
		if fresh is not None:
			size = _strip_bytes(next_read, dataset)
			ahead = [(start, min(size, end - start)) for start, _ in runs(fresh)]

	# Linux ignores partial pages for DONTNEED. Keep the first page of the
	# next read, including when the next window must reread its overlap.
	page = mmap.PAGESIZE
	sieve = data.file.id.get_access_plist().get_sieve_buf_size()
	drop = []
	for i, (address, length) in enumerate(used):
		start = address // page * page
		stop = (min(address + max(length, sieve), end) + page - 1) // page * page
		if ahead:
			future, size = ahead[i]
			# The current sieve can extend beyond a short final strip.
			tail = (future + size + page - 1) // page * page
			if tail < stop:
				drop.append((tail, stop - tail))
			stop = min(stop, future // page * page)
		if stop > start:
			drop.append((start, stop - start))
	path = state.scan.projections.path
	advise_runs(path, drop, "dontneed")
	return advise_runs(path, ahead, "willneed", background=True)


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


# Window retention (#180). When a sweep keeps rows, the runner hands each read this private
# artifact: the raw buffer of the sweep's last read, or None before the first. The read takes
# the rows both windows hold from it, reads only the rest, and leaves its own buffer in its
# place, pinned so that no allocation reuses it before the next read.
_KEPT_ROWS = "_kept_rows"


@dataclass(frozen=True)
class _KeptRows:
	"""A raw read buffer kept for the next read, and the read window whose rows it holds."""

	buffer: ManagedBuffer
	window: TomoWindow
	release: Callable | None = None


def _release_raw(state, projections=None):
	"""Only the normalizer consuming this kept buffer may release its projections."""

	kept = state.artifacts.get(_KEPT_ROWS)
	if kept is not None and kept.buffer is state.working_array and kept.release is not None:
		kept.release(projections)


def _retains_rows(stages, dataset: TomoDataSet, *, prepass: bool) -> bool:
	"""Whether a windowed sweep that starts at the source keeps each read's rows for the next read.

	The Stage after the read must be a normalization: it copies the raw rows into its own
	output (``_normalization_output``), so no Stage writes the kept rows. Consecutive Y
	windows share their padding rows, and a center prepass reads its window twice. A
	whole-volume run keeps nothing: one more raw volume would outweigh one read.
	"""

	if len(stages) < 2 or not stages[0].name.startswith("read.") or not stages[1].name.startswith("normalize."):
		return False
	if len(dataset.frange) < 2:
		return False
	pad = dataset.pad_before + dataset.pad_after
	return prepass or (dataset.step.names == ("Y",) and pad.Y > 0)


def _shared_rows(held: TomoWindow, read: TomoWindow) -> tuple[TomoWindow, TomoWindow, TomoWindow | None] | None:
	"""The rows of ``read`` that a buffer laid out for ``held`` already holds.

	Both are read windows of one sweep (``_read_window``). Returns the shared rows as placed
	in the held buffer and in the read's buffer, and the window of the rows still to read
	(None when every row is shared). Returns None when the buffers differ in layout,
	projections or columns, or when the shared rows do not start the read.
	"""

	if held.with_pad().shape != read.with_pad().shape:
		return None
	if any(held.axis_slice(axis) != read.axis_slice(axis) for axis in ("Theta", "X")):
		return None
	rows, held_rows = read.axis_slice("Y"), held.axis_slice("Y")
	stop = min(rows.stop, held_rows.stop)
	if held_rows.start > rows.start or stop <= rows.start:
		return None

	def rows_of(window, before, after):
		return window.rescope(
			pad=replace(window.pad_before, Y=window.pad_before.Y + before),
			pad_after=replace(window.pad_after, Y=window.pad_after.Y + after),
		)

	fresh = None if stop == rows.stop else rows_of(read, stop - rows.start, 0)
	return (
		rows_of(held, rows.start - held_rows.start, held_rows.stop - stop),
		rows_of(read, 0, rows.stop - stop),
		fresh,
	)


def _move_rows(target: np.ndarray, source: np.ndarray, layout: type[DataShape],
		target_rows: slice, source_rows: slice) -> None:
	"""Copy rows between raw buffers, which may be the same buffer, without a temporary copy.

	Rows move in blocks no longer than the distance they move, in the order that copies each
	row before it is overwritten, so no block overlaps the rows it is copied from.
	"""

	distance = target_rows.start - source_rows.start
	count = source_rows.stop - source_rows.start
	same = np.may_share_memory(target, source)
	if same and distance == 0:
		return
	step = abs(distance) if same else count
	starts = range(0, count, step)
	for start in (reversed(starts) if distance > 0 else starts):
		stop = min(start + step, count)
		target[layout.point_index(Y=slice(target_rows.start + start, target_rows.start + stop))] = (
			source[layout.point_index(Y=slice(source_rows.start + start, source_rows.start + stop))]
		)


def _keep_rows(result: PipelineState, request: OutputRequest, read_window: TomoWindow, release=None) -> PipelineState:
	"""Leave this read's buffer for the sweep's next read, when the sweep keeps rows."""

	if request.alias_retained is not None:
		previous = request._retained(result)
		if previous is None or previous.buffer.name != result.working_array.name:
			result.storage.pin(result.working_array, owner=_RETENTION_PIN)
		result.artifacts[request.alias_retained] = _KeptRows(result.working_array, read_window, release)
	return result


def read_output_dtype(stage: Stage, window: TomoWindow) -> np.dtype:
	"""Derive read precision from canonical source/work dtypes."""

	return np.dtype(
		window.internal.dtype if getattr(getattr(stage, "params", None), "noise", None) is not None
		else window.dtype
	)


def _bind_source_state(
	state: PipelineState,
	working,
) -> PipelineState:
	result = state.with_array(working, domain=DataDomain.RAW)
	if result.dataset is not state.dataset or result.source_window is not state.source_window:
		raise AssertionError("read replaced canonical plan geometry")
	return result


class _ReadStage(Stage):
	def output_request(self, input_spec):
		window = input_spec.source_window
		return OutputRequest(
			buffer_spec=BufferSpec(
				window.with_pad().frange.length.to(self.contract.produces), read_output_dtype(self, window),
			),
			role="raw_staging", reuse_from=("raw_staging", "reconstruction"),
			alias_retained=_KEPT_ROWS if _KEPT_ROWS in input_spec.artifacts else None,
		)

	def _allocate_read(self, state, read_window, *, deferred=False):
		"""Claim the output. Defer moving shared rows while their normalizer still needs them."""

		if state.storage is None:
			raise RuntimeError("read stages require an active PipelineRunContext")
		request = self.output_request(self._input(state))
		memory, _ = allocate_output(state, request)
		kept = request._retained(state)
		move, fresh = None, read_window
		if kept is not None:
			shared = _shared_rows(kept.window, read_window)
			if shared is not None and kept.buffer.dtype == memory.dtype:
				held, placed, fresh = shared
				# Different attachments of the same segment can have unrelated virtual addresses.
				source = memory if memory.name == kept.buffer.name else kept.buffer
				if deferred:
					move = source, held, placed
				else:
					_move_rows(
						memory.array(), source.array(), self.contract.produces,
						placed.internal.axis_slice("Y"), held.internal.axis_slice("Y"),
					)
			if not deferred:
				self._release_kept(state, kept, memory, request)
		return memory, fresh, request, move

	@staticmethod
	def _release_kept(state, kept, memory, request):
		if kept.buffer.name != memory.name:
			state.storage.unpin(kept.buffer, owner=_RETENTION_PIN)
			state.storage.retire(kept.buffer, role=request.role)

	# Set only on the coordinator's per-pass copy of the source Stage.
	_started: Callable | None = None
	_release: Callable | None = None

	def run(self, state: PipelineState) -> PipelineState:
		started = (self._started or self._start_read)(state)
		if started.window is not state.source_window:
			raise AssertionError("a read started for another window")
		if started.futures:
			started.executor._collect(started.futures)
		result = _bind_source_state(state, started.memory)
		self._finish_read(result, started)
		return _keep_rows(result, started.request, started.read_window, self._release)

	def _finish_read(self, result, started):
		"""Finish source-specific work once the read's workers have all returned."""

	def _start_read(self, state: PipelineState, *, deferred=False) -> _StartedRead:
		"""Start a whole read now, or refill the retained buffer by finished batch."""

		read_window = _read_window(state)
		memory, rows, request, move = self._allocate_read(state, read_window, deferred=deferred)
		executor = state.executor or getattr(state.storage, "pipeline_executor", None)
		started = _StartedRead(state.source_window, memory, request, read_window, rows, executor, move)
		if rows is None and not deferred:
			_fill_generated_edges(memory.array(), read_window.internal, self.contract.produces)
			return started
		if rows is not None:
			started.share = self._shares(state, started)
		if not deferred:
			started.release()
		return started


class HDF5DxchangeReadStage(_ReadStage):
	"""Read projections and optional calibration fields from dxchange HDF5."""

	name = "read.hdf5_dxchange"
	_following: TomoWindow | None = None
	_prefetch: Thread | None = None

	def _wait_for_prefetch(self):
		if self._prefetch is not None:
			self._prefetch.join()
			self._prefetch = None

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
		return replace(cls.contract, produces=ProjOrder if params.order == "projection" else SinoOrder)

	def bounded_work_requests(self, input_spec: _StageInput) -> tuple[BoundedWorkRequest, ...]:
		if self.params.noise is None:
			return ()
		import h5py

		source = input_spec.scan.projections
		with h5py.File(source.path, "r") as handle:
			if source.dark_path not in handle:
				raise ValueError(f"raw noise requires dark dataset {source.dark_path!r}")
			dark = handle[source.dark_path]
			physical = input_spec.dataset.physical_shape
			if dark.ndim != 3 or dark.shape[0] == 0 or dark.shape[1:] != (physical.Y, physical.X):
				raise ValueError("raw noise requires non-empty dark frames matching the detector")
			shape = input_spec.source_window.internal.with_pad().shape
			fields = BufferSpec(GenericOrder(dark.shape[0], shape.Y, shape.X), dark.dtype)
		return (BoundedWorkRequest("dark_fields", fields, "dark_fields"),) + tuple(
			BoundedWorkRequest(f"_noise_{name}", BufferSpec(X(shape.X), np.float64), f"noise_{name}")
			for name in ("dark", "sigma", "samples")
		)

	def _add_noise(self, state: PipelineState, handle, window: TomoWindow) -> None:
		"""Add noise to the rows of ``window``, the rows this read fetched."""

		from lftomo.pipeline.execution import _prepare_bounded_work, _release_bounded_work

		noise = self.params.noise
		requests = _prepare_bounded_work(state, (self,))
		try:
			columns = window.internal.axis_slice("X")
			dark = state.artifacts["_noise_dark"].array()[columns]
			sigma = state.artifacts["_noise_sigma"].array()[columns]
			samples = state.artifacts["_noise_samples"].array()[columns]
			fields = state.artifacts["dark_fields"].array()
			handle[state.scan.projections.dark_path].read_direct(
				fields, source_sel=np.s_[:, window.axis_slice("Y"), :],
				dest_sel=np.s_[:, window.internal.axis_slice("Y"), columns],
			)
			working = np.asarray(state.working_array)
			for row, source_row in zip(window.internal.int_iter("Y"), window.int_iter("Y")):
				# NumPy median owns an unavoidable dark-frame-by-X temporary.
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

	def _shares(self, state, started):
		if state.backend.name != "numpy":
			raise TypeError("HDF5DxchangeReadStage currently requires the NumPy backend")
		source = state.scan.projections
		if not isinstance(source, HDF5DxchangeProjections):
			raise TypeError("read.hdf5_dxchange requires HDF5DxchangeProjections scan metadata")
		# Divide the existing 32-projection scratch allowance across the run's workers.
		started.workers = min(32, started.executor.max_workers) if started.executor is not None else 1
		args = source, state.dataset, started.read_window, 32 // started.workers
		return lambda projections: (_read_hdf5_share, args)

	def _finish_read(self, result, started):
		"""Issue advice once for the window and apply noise only to the fresh rows."""

		source = result.scan.projections
		window, rows = started.read_window, started.rows
		self._wait_for_prefetch()
		with _hdf5_data(source, result.dataset, window, result.layout) as (data, direct, by_row):
			result.artifacts["hdf5_read_strategy"] = "direct" if direct else "bounded_scratch"
			if rows is not None and direct:
				if by_row:
					self._prefetch = _advise_rows(
						result, data, window, rows, self._following, started.request.alias_retained is not None,
					)
				else:
					_advise_following_frames(source.path, data, window.axis_slice("Theta"))
			if self.params.calibration_policy == "required":
				missing = [path for path in (source.white_path, source.dark_path) if path not in data.file]
				if missing:
					raise ValueError("dxchange calibration dataset(s) missing: " + ", ".join(missing))
			if self.params.noise is not None and rows is not None:
				self._add_noise(result, data.file, rows)
				# Generated edges must repeat the noisy detector samples.
				_fill_generated_edges(started.memory.array(), window.internal, result.layout)


@contextmanager
def _hdf5_data(source, dataset, window, layout):
	"""Open and check the source in the process using it. No h5py object crosses a process boundary."""

	import h5py

	by_row = (
		layout is ProjOrder and dataset.step.names == ("Y",) and len(dataset.frange) > 1
		and window.shape.X == dataset.physical_shape.X
	)
	if by_row:
		# Gather a padded destination's short runs with one read per angle.
		access = h5py.h5p.create(h5py.h5p.FILE_ACCESS)
		access.set_sieve_buf_size(_strip_bytes(window, dataset))
		handle = h5py.File(h5py.h5f.open(os.fsencode(source.path), h5py.h5f.ACC_RDONLY, fapl=access))
	else:
		handle = h5py.File(source.path, "r")
	with handle:
		if source.data_path not in handle:
			raise ValueError(f"dxchange projection dataset {source.data_path!r} is missing from {source.path}")
		data = handle[source.data_path]
		if data.ndim != 3:
			raise ValueError(f"{source.data_path!r} must have (Theta, Y, X) dimensions")
		if ProjOrder(*data.shape) != dataset.physical_shape:
			raise ValueError("HDF5 source shape changed after the plan-time metadata probe")
		if np.dtype(data.dtype) != np.dtype(dataset.dtype):
			raise ValueError("HDF5 source dtype changed after the plan-time metadata probe")
		yield data, layout is ProjOrder and data.chunks is None and data.compression is None, by_row


def _read_hdf5_share(memory, rows, projections, source, dataset, window, chunk):
	"""Read the assigned packed projections from their physical, possibly strided, Theta positions."""

	layout, target = type(memory.shape), memory.array()
	angles = rows.int_iter("Theta")
	first, end = projections.start.Theta, projections.stop.Theta
	with _hdf5_data(source, dataset, window, layout) as (data, direct, _):
		if direct:
			chunk = end - first
		for offset in range(first, end, chunk):
			stop = min(end, offset + chunk)
			selection = slice(angles[offset], angles[stop - 1] + 1, rows.axis_slice("Theta").step)
			source_sel = (selection, rows.axis_slice("Y"), rows.axis_slice("X"))
			dest_sel = layout.point_index(
				Theta=slice(offset, stop), Y=rows.internal.axis_slice("Y"), X=rows.internal.axis_slice("X"),
			)
			if direct:
				data.read_direct(target, source_sel=source_sel, dest_sel=dest_sel)
			else:
				scratch = np.empty((stop - offset, rows.shape.Y, rows.shape.X), dtype=dataset.dtype)
				data.read_direct(scratch, source_sel=source_sel)
				target[dest_sel] = scratch if layout is ProjOrder else scratch.transpose(1, 0, 2)


class TIFFStackReadStage(_ReadStage):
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

	def _shares(self, state, started):
		"""Resolve files once, sending each worker only its own projection paths."""
		from lftomo.util.io import _tiff_read_sources

		if state.backend.name != "numpy":
			raise TypeError("TIFFStackReadStage currently requires the NumPy backend")
		if not isinstance(state.scan.projections, TIFFStackProjections):
			raise TypeError("read.tiff_stack requires TIFFStackProjections scan metadata")
		started.workers = self.params.workers
		dataset = state.dataset
		files = dataset.source_files
		if files is None:
			files = self._source_files(state.scan.projections)
		shape, sources, swap = _tiff_read_sources(files, started.memory, started.rows, dataset.source_page_offset)

		def share(projections):
			return _read_tiff_share, (shape, sources[projections.start.Theta:projections.stop.Theta], swap)

		return share


@dataclass
class _StartedRead:
	"""The read Stage owns these shares until collection or cancellation."""

	window: TomoWindow
	memory: ManagedBuffer
	request: OutputRequest
	read_window: TomoWindow
	rows: TomoWindow | None
	executor: object
	move: tuple | None
	share: Callable | None = None
	workers: int | None = None
	futures: list = field(default_factory=list)

	def release(self, projections=None):
		"""Split a whole window or a finished CUDA batch into disjoint worker shares."""

		if projections is None:
			projections = Theta.drange(0, self.read_window.internal.shape.Theta, 1)
		count = 1 if self.executor is None else min(
			self.workers or self.executor.max_workers, self.executor.max_workers, len(projections),
		)
		bounds = [projections.start.Theta + len(projections) * i // count for i in range(count + 1)]

		def shares():
			for start, stop in zip(bounds, bounds[1:]):
				share = Theta.drange(start, stop, 1)
				function, args = self.share(share) if self.share is not None else (None, ())
				yield self.memory, self.rows, self.read_window, self.move, share, function, args

		if self.executor is None:
			for args in shares():
				_read_share(*args)
		else:
			# A per-read worker limit also spans successive CUDA releases.
			if self.workers is not None and self.workers < self.executor.max_workers:
				wait = len(self.futures) + count - self.workers
				if wait > 0:
					self.executor._collect(self.futures[:wait])
					del self.futures[:wait]
			self.futures.extend(self.executor._submit(_read_share, shares()))

	def abandon(self) -> None:
		"""Stop reading a window that will not run: the caller is failing."""

		if self.futures:
			self.executor._abandon(self.futures)


def _read_share(memory, rows, read_window, move, projections, function, args):
	"""Move the overlap and refill only projections released by the current window."""

	layout = type(memory.shape)
	held = memory.array()[projections.slice_index(memory.shape)]
	if move is not None:
		buffer, source, target = move
		original = held if buffer is memory else buffer.array()[projections.slice_index(buffer.shape)]
		_move_rows(held, original, layout, target.internal.axis_slice("Y"), source.internal.axis_slice("Y"))
	if rows is not None:
		function(memory, rows, projections, *args)
	_fill_generated_edges(held, read_window.internal, layout)


def _read_tiff_share(memory, rows, projections, physical_shape, sources, swap):
	"""Read fresh rows in file order and convert only their new samples to native byte order."""
	from lftomo.util.io import _read_tiff_files

	_read_tiff_files(memory, rows, physical_shape, projections, sources)
	if swap:
		layout = type(memory.shape)
		held = memory.array()[projections.slice_index(memory.shape)]
		read_rows, columns = rows.internal.axis_slice("Y"), rows.internal.axis_slice("X")
		read = held[:, read_rows, columns] if layout is ProjOrder else held[read_rows, :, columns]
		read.byteswap(inplace=True)
