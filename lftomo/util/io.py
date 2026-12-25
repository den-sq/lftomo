from collections.abc import Mapping, Callable
from dataclasses import Field, fields
from functools import partial
from multiprocessing import Pool, cpu_count
from multiprocessing.pool import ThreadPool
from multiprocessing.connection import Connection
import os
from os import PathLike
from pathlib import Path
import threading
from typing import Sequence

import h5py
import numpy as np
from natsort import natsorted
from numpy.typing import ArrayLike
from skimage import measure
import tifffile as tf

from .log import log, LOG
from lftomo.storage import FileBackedNPArray, buffer_view

from .mem import SharedNPArray, SharedNPManager
from .shapes import (
	ReconOrder, ContigMemIter, DataRange, DataShape, IntIter, MemAddressIter,
	ProjOrder, SinoOrder, Theta, Y,
)
from .window import TomoWindow


def np_convert(dtype: np.dtype, source: ArrayLike):
	if np.issubdtype(dtype, np.integer):
		dtype_range = np.iinfo(dtype).max - np.iinfo(dtype).min
		source_range = np.max(source) - np.min(source)

		# Avoid divide by 0, esp. as numpy segfaults when you do.
		if source_range == 0.0:
			source_range = 1.0

		return (source * max(int(dtype_range / source_range), 1)).astype(dtype)
	elif np.issubdtype(dtype, np.floating):
		return source.astype(dtype)


def byte_buffer(buffer) -> memoryview:
	"""Return a writable byte view of a contiguous typed buffer or array."""

	return memoryview(buffer.array() if hasattr(buffer, "array") else buffer).cast("B")


def byteread_helper(target: memoryview, image: PathLike, source_offsets: int | ArrayLike,
					target_offsets: int | ArrayLike, size: int):
	""" Sinogram order-capable reader using direct buffer reading.

		TODO: Figure out if you can get rid of for loop - order matters.

		:param target: Writable byte buffer to read into (see ``byte_buffer``).
		:param image: Path to image to read from.
		:param offsets: Array of memory offsets to read into.  Should be sequential in file.
		:param size: Size of chunk of memory to read.
	"""
	if isinstance(source_offsets, Sequence) and isinstance(target_offsets, Sequence):
		raise ValueError("At least one offset should be length 1 or this gets real confusing, don't try it.")

	with open(image, "rb") as handle:
		if not isinstance(source_offsets, Sequence):
			handle.seek(source_offsets)
			if not isinstance(target_offsets, Sequence):
				handle.readinto(target[target_offsets:target_offsets + size])
			else:
				for i in range(len(target_offsets)):
					handle.readinto(target[target_offsets[i]:target_offsets[i] + size])
		else:
			for i in range(len(source_offsets)):
				handle.seek(source_offsets[i])
				handle.readinto(target[target_offsets + i * size:target_offsets + (i + 1) * size])


def _direct_tiff_page(page) -> tuple[tuple[int, int], np.dtype, int]:
	if page.compression != 1 or not page.is_contiguous:
		raise ValueError("direct TIFF reading requires uncompressed contiguous pages")
	# The samples' dtype as stored: in the file's byte order when they have more than one byte.
	dtype = np.dtype(page.dtype)
	if dtype.itemsize > 1:
		dtype = dtype.newbyteorder(page.parent.byteorder)
	return page.shape, dtype, int(page.dataoffsets[0])


def _tiff_stack_page_offset(source_files: Sequence[PathLike]) -> int | None:
	"""Return page 0's data offset if every file of the first file's size has its layout.

	``_tiff_window_sources`` reads a file of the first file's size at this offset
	without opening its header, so each such file's header is checked here, once.
	If one has another shape, dtype or offset, or cannot be read directly, return
	None, and every header is read and checked in each window.
	"""

	def layout(path):
		try:
			with tf.TiffFile(path) as handle:
				return _direct_tiff_page(handle.pages[0])
		except (ValueError, tf.TiffFileError):
			return None

	first = layout(source_files[0])
	size = os.stat(source_files[0]).st_size
	if first is None or any(
		os.stat(path).st_size == size and layout(path) != first for path in source_files[1:]
	):
		return None
	return first[2]


def _tiff_window_sources(
	source_files: Sequence[PathLike], window: TomoWindow, source_page_offset: int | None = None,
) -> tuple[ProjOrder, np.dtype, list[tuple[Path, int]]]:
	"""Return the stack's shape and dtype, and each window projection's file and data offset.

	``source_page_offset`` comes from ``_tiff_stack_page_offset`` when the run was
	planned. While the first file's page 0 still starts there, another file of the
	same size is read at that offset without opening it here; a file of any other
	size has its header read and checked.
	"""

	files = source_files
	if not files:
		raise ValueError("TIFF source list is empty")
	indices = range(*window.axis_slice("Theta").indices(2 ** 63 - 1))
	indices = list(indices)
	with tf.TiffFile(files[0]) as handle:
		(first_rows, first_columns), dtype, first_offset = _direct_tiff_page(handle.pages[0])
		if len(files) == 1:
			count = len(handle.pages)
			if not indices or indices[-1] >= count:
				raise ValueError("TIFF Theta window exceeds the source stack")
			sources = []
			for index in indices:
				shape, page_dtype, offset = _direct_tiff_page(handle.pages[index])
				if shape != (first_rows, first_columns) or page_dtype != dtype:
					raise ValueError("TIFF pages must have one shape and dtype")
				sources.append((Path(files[0]), offset))
			return ProjOrder(count, first_rows, first_columns), dtype, sources
	count = len(files)
	if not indices or indices[-1] >= count:
		raise ValueError("TIFF Theta window exceeds the source stack")
	first_size = os.stat(files[0]).st_size if source_page_offset == first_offset else None
	sources = [(Path(files[indices[0]]), first_offset)] if indices[0] == 0 else []
	for index in indices[len(sources):]:
		if first_size is not None and os.stat(files[index]).st_size == first_size:
			sources.append((Path(files[index]), first_offset))
			continue
		with tf.TiffFile(files[index]) as handle:
			shape, page_dtype, offset = _direct_tiff_page(handle.pages[0])
		if shape != (first_rows, first_columns) or page_dtype != dtype:
			raise ValueError("TIFF files must have one shape and dtype")
		sources.append((Path(files[index]), offset))
	return ProjOrder(count, first_rows, first_columns), dtype, sources


def _contiguous_address(
	dr: DataRange, *, offset: int, shape: DataShape, stride: DataShape,
) -> tuple[int, int]:
	addresses = dr.get_iter(partial(
		ContigMemIter, offset=offset, shape=shape, stride=stride, jump=["Theta"],
	))
	return int(next(addresses)), int(addresses.conv.contig_stride)


def _address(dr: DataRange, *, offset: int, stride: DataShape) -> int:
	return int(next(dr.get_iter(partial(MemAddressIter, offset=offset, stride=stride))))


def bytewrite_helper(source: memoryview, image: PathLike, source_offset: int, target_offset: int, size: int):
	"""Write one run of a byte buffer into a file at its offset; ``byteread_helper``'s twin."""

	with open(image, "r+b") as handle:
		handle.seek(target_offset)
		handle.write(source[source_offset:source_offset + size])


def selection_runs(
	index: tuple[slice, ...], *, shape: DataShape, dtype: np.dtype, offset: int = 0,
	split_rows: bool = False,
) -> list[tuple[int, int]] | None:
	"""Return ``(address, bytes)`` for each outermost-axis sample of a basic selection.

	``index`` holds one slice per axis of ``shape``'s layout, as
	``TomoWindow.packed_index`` returns it. Each sample is one run when the
	selection keeps the innermost axis whole and steps the middle axis by one,
	as a row window of a Theta-major intermediate does. Otherwise, as with
	partial columns, strided rows or Theta in the middle, this returns None.
	``split_rows`` instead returns each contiguous inner-axis segment separately,
	for scattering into a padded destination without changing source eligibility.
	"""

	names = shape.names
	outer, middle, inner = (
		range(*part.indices(getattr(shape, name))) for part, name in zip(index, names, strict=True)
	)
	if middle.step != 1 or (not split_rows and inner != range(getattr(shape, names[2]))):
		return None
	if split_rows and inner.step != 1:
		return None
	stride = shape.stride(np.dtype(dtype))
	axis = {name: next(s for s in DataShape.__subclasses__() if s.names == (name,)) for name in names[:2]}
	rows = axis[names[1]].drange(middle.start, middle.stop, 1)
	base = _address(axis[names[0]].drange(outer.start, outer.start + 1, 1), offset=offset, stride=stride)
	step = outer.step * getattr(stride, names[0])
	if split_rows:
		first = _address(rows, offset=base, stride=stride) + inner.start * getattr(stride, names[2])
		size = len(inner) * getattr(stride, names[2])
		return [
			(first + sample * step + row * getattr(stride, names[1]), size)
			for sample in range(len(outer)) for row in range(len(middle))
		]
	first, size = _contiguous_address(rows, offset=base, shape=shape, stride=stride)
	# _contiguous_address breaks runs at Theta, so a Theta-middle layout yields single rows.
	if size != len(middle) * getattr(stride, names[1]):
		return None
	# Building iterators per sample costs 40 ms for 1969 projections; samples
	# are evenly spaced, so the rest follow from the first.
	return [(first + index * step, size) for index in range(len(outer))]


def distribute_npy_read(
	intermediate: FileBackedNPArray, index: tuple[slice, ...], target, target_index: tuple[slice, ...],
	thread_max: int = 8,
) -> list[tuple[int, int]] | None:
	"""Read an NPY selection into a selection of a contiguous target with positioned reads.

	Faulting a strided window of a large file through a mapping reads one page
	at a time: a 16-row window of the Theta-major B10 intermediate took 16 to
	80 s on the transfer SSD, against well under a second for these reads.
	Returns the file runs read, or None after copying a selection that is not
	run-shaped through the mapping.
	"""

	runs = selection_runs(index, shape=intermediate.shape, dtype=intermediate.dtype, offset=intermediate.data_offset)
	targets = selection_runs(target_index, shape=target.shape, dtype=target.dtype)
	if runs is not None and targets is None:
		targets = selection_runs(target_index, shape=target.shape, dtype=target.dtype, split_rows=True)
	if runs is None or targets is None:
		view = intermediate[index]
		try:
			buffer_view(target)[target_index] = view.array()
		finally:
			view.close()
		return None
	if len(targets) < len(runs) or len(targets) % len(runs):
		raise ValueError("NPY source and target selections have incompatible run counts")
	rows_per_run = len(targets) // len(runs)
	buffer = byte_buffer(target)
	calls = []
	for sample, (address, size) in enumerate(runs):
		destinations = targets[sample * rows_per_run:(sample + 1) * rows_per_run]
		row_size = destinations[0][1]
		if size != rows_per_run * row_size:
			raise ValueError("NPY source and target selections have incompatible run sizes")
		calls.append((
			buffer, intermediate.path, address,
			destinations[0][0] if rows_per_run == 1 else [destination for destination, _ in destinations],
			row_size,
		))
	with ThreadPool(min(thread_max, len(runs))) as pool:
		pool.starmap(byteread_helper, calls)
	return runs


def distribute_npy_write(
	intermediate: FileBackedNPArray, index: tuple[slice, ...], source, source_index: tuple[slice, ...],
	thread_max: int = 8,
) -> list[tuple[int, int]] | None:
	"""Write a selection of a buffer into an NPY-backed buffer with positioned writes.

	Writing through a mapping leaves every page dirty in the run's memory
	cgroup until the kernel writes it back. Returns the file runs written, or
	None after copying selections that are not run-shaped through the mapping.
	"""

	runs = selection_runs(index, shape=intermediate.shape, dtype=intermediate.dtype, offset=intermediate.data_offset)
	origins = selection_runs(source_index, shape=source.shape, dtype=source.dtype)
	if runs is None or origins is None:
		intermediate.array()[index] = buffer_view(source)[source_index]
		return None
	buffer = byte_buffer(source)
	with ThreadPool(min(thread_max, len(runs))) as pool:
		pool.starmap(bytewrite_helper, [
			(buffer, intermediate.path, origin, address, size)
			for (address, size), (origin, _size) in zip(runs, origins, strict=True)
		])
	return runs


def advise_runs(path: PathLike, runs, advice: str, *, background: bool = False) -> threading.Thread | None:
	"""Pass ``posix_fadvise`` advice ("willneed" or "dontneed") for file runs.

	"willneed" starts reading runs into the page cache; "dontneed" starts
	writeback of dirty runs and drops clean ones, so a large file does not
	accumulate in the run's memory cgroup. Advice allocates no process memory.
	It blocks while the device queue is busy, so ``background`` issues it from
	a thread. Return that thread so a sweep can drain its outstanding advice.
	"""

	flag = getattr(os, f"POSIX_FADV_{advice.upper()}", None)
	if flag is None or not runs:
		return

	def advise():
		descriptor = os.open(path, os.O_RDONLY)
		try:
			for address, size in runs:
				os.posix_fadvise(descriptor, address, size, flag)
		finally:
			os.close(descriptor)

	if background:
		thread = threading.Thread(target=advise, name="lftomo-advice", daemon=True)
		thread.start()
		return thread
	advise()


def _tiff_read_sources(
	source_files: Sequence[PathLike], target_mem, window: TomoWindow, source_page_offset: int | None,
) -> tuple[ProjOrder, list[tuple[Path, int]], bool]:
	"""Check a window's target and return the stack's shape, each projection's file and data offset,
	and whether the files' samples are in the other byte order, so the rows read need swapping."""

	physical_shape, stored, sources = _tiff_window_sources(source_files, window, source_page_offset)
	dtype = stored.newbyteorder("=")
	if np.dtype(window.dtype) != dtype:
		raise ValueError("TIFF dtype changed after the plan-time metadata probe")
	if window.pos + window.shape > physical_shape:
		raise ValueError("TIFF source shape changed after the plan-time metadata probe")
	layout = type(target_mem.shape)
	expected = window.with_pad().frange.length.to(layout)
	if layout not in (ProjOrder, SinoOrder) or target_mem.shape != expected or target_mem.dtype != dtype:
		raise ValueError(
			f"target must have shape {expected} and dtype {dtype}, "
			f"got {target_mem.shape} and {target_mem.dtype}"
		)
	return physical_shape, sources, not stored.isnative


try:
	_IOV_MAX = os.sysconf("SC_IOV_MAX")
except (AttributeError, ValueError, OSError):
	_IOV_MAX = 1024


def _read_runs(target: memoryview, path: PathLike, address: int, runs: list[tuple[int, int]]) -> None:
	"""Read a file's consecutive bytes from ``address`` into the target's ``(offset, bytes)`` runs.

	``os.preadv`` places all of them with one positioned system call; one more
	follows only if the kernel returns part of the request. A file that ends
	first is an error. Without ``preadv``, one seek and one read per run,
	after checking the file's size.
	"""

	if not hasattr(os, "preadv"):
		if os.stat(path).st_size < address + sum(size for _offset, size in runs):
			raise ValueError(f"{path} ends before the image rows read at byte {address}")
		offsets = [offset for offset, _size in runs]
		byteread_helper(target, path, address, offsets if len(runs) > 1 else offsets[0], runs[0][1])
		return
	views = [target[offset:offset + size] for offset, size in runs]
	descriptor = os.open(path, os.O_RDONLY)
	try:
		done = 0
		while done < len(views):
			count = os.preadv(descriptor, views[done:done + _IOV_MAX], address)
			if not count:
				raise ValueError(f"{path} ends before the image rows read at byte {address}")
			address += count
			while count:
				size = len(views[done])
				if count < size:
					views[done] = views[done][count:]
					break
				count -= size
				done += 1
	finally:
		os.close(descriptor)
		for view in views:
			view.release()


def _read_tiff_files(
	target_mem, window: TomoWindow, physical_shape: ProjOrder, projections: DataRange,
	sources: Sequence[tuple[Path, int]],
) -> None:
	"""Read the window's rows of each file into its projection of a projection- or sinogram-order target.

	``projections`` holds the target's Theta positions of ``sources``, in order.
	A file's rows are consecutive bytes; every projection's rows lie at the same
	offsets from its Theta position, so the addresses are found once and each file
	takes one positioned read.
	"""

	dtype = np.dtype(target_mem.dtype)
	source_stride = physical_shape.stride(dtype)
	target_stride = target_mem.shape.stride(dtype)
	y = window.axis_slice("Y")
	source_address, source_size = _contiguous_address(
		Y.drange(y.start, y.stop, y.step), offset=0, shape=window.shape, stride=source_stride,
	)
	y = window.internal.axis_slice("Y")
	rows = [int(offset) for offset in Y.drange(y.start, y.stop, y.step).get_iter(partial(
		MemAddressIter, offset=window.internal.axis_slice("X").start * target_stride.X, stride=target_stride,
	))]
	row_size = source_stride.Y
	if source_size != len(rows) * row_size:
		raise ValueError("TIFF source and target rows are not equivalent")
	# Rows that follow each other in the target, as in a projection-order target
	# without column padding, are one run.
	runs = []
	for offset in rows:
		if runs and runs[-1][0] + runs[-1][1] == offset:
			runs[-1][1] += row_size
		else:
			runs.append([offset, row_size])
	target = byte_buffer(target_mem)
	try:
		for position, (path, page_offset) in zip(projections.get_iter(IntIter), sources, strict=True):
			base = _address(Theta.drange(position, position + 1, 1), offset=0, stride=target_stride)
			_read_runs(target, path, page_offset + source_address, [(base + offset, size) for offset, size in runs])
	finally:
		target.release()


def _tiff_read_geometry(
	source_files: Sequence[PathLike], target_mem: SharedNPArray, window: TomoWindow,
	layout: type[DataShape], source_page_offset: int | None,
) -> tuple[list[tuple[Path, int]], DataShape, DataShape, DataRange, DataRange]:
	physical_shape, dtype, sources = _tiff_window_sources(source_files, window, source_page_offset)
	if not dtype.isnative:
		raise ValueError(
			"the thread-pool TIFF reads require files in this machine's byte order; read.tiff_stack swaps others"
		)
	if np.dtype(window.dtype) != dtype:
		raise ValueError("TIFF dtype changed after the plan-time metadata probe")
	if window.pos + window.shape > physical_shape:
		raise ValueError("TIFF source shape changed after the plan-time metadata probe")
	expected = window.with_pad().frange.length.to(layout)
	if target_mem.shape != expected or target_mem.dtype != dtype:
		raise ValueError(
			f"target must have shape {expected} and dtype {dtype}, "
			f"got {target_mem.shape} and {target_mem.dtype}"
		)
	source_stride = physical_shape.stride(dtype)
	target_stride = expected.stride(dtype)
	y = window.axis_slice("Y")
	source_rows = Y.drange(y.start, y.stop, y.step)
	y = window.internal.axis_slice("Y")
	target_rows = Y.drange(y.start, y.stop, y.step)
	return sources, source_stride, target_stride, source_rows, target_rows


def distribute_tiff_read(
	source_files: Sequence[PathLike], target_mem: SharedNPArray, window: TomoWindow,
	thread_max: int = cpu_count() * 2, *, source_page_offset: int | None = None,
) -> None:
	"""Read a canonical source window into a projection-order buffer on threads.

	Kept for callers outside a run: ``read.tiff_stack`` no longer uses it and
	reads on the run's worker processes instead. This reads on up to
	``thread_max`` threads of the calling process (default ``cpu_count() * 2``)
	with one ``readinto`` per file, or per row when the target has column
	padding. Each call releases the interpreter lock only for the system call
	itself; the Python work around each small read holds it. Beside GPU work
	in the same process those threads starve the thread that issues CUDA
	kernels. On AAA588 (512-projection windows with column
	padding, about 46,000 calls per window) a window took 2.33 s, against
	1.25 s with the Stage's worker-process read; this function's read took
	1.18 s where one process reading the files in order took 0.56 s. Unlike
	the Stage it fills no generated edges and does not reject a file that
	ends early.
	"""

	(sources, source_stride, target_stride, source_rows, target_rows) = _tiff_read_geometry(
		source_files, target_mem, window, ProjOrder, source_page_offset,
	)
	target = byte_buffer(target_mem)
	calls = []
	for target_theta, (path, page_offset) in enumerate(sources):
		source_address, source_size = _contiguous_address(
			source_rows, offset=page_offset, shape=window.shape, stride=source_stride,
		)
		theta_address = _address(
			Theta.drange(target_theta, target_theta + 1, 1), offset=0, stride=target_stride,
		)
		if target_stride.Y != source_stride.Y:
			target_offsets = list(target_rows.get_iter(partial(
				MemAddressIter,
				offset=theta_address + window.internal.axis_slice("X").start * target_stride.X,
				stride=target_stride,
			)))
			calls.append((target, path, source_address, target_offsets, source_stride.Y))
		else:
			target_address, target_size = _contiguous_address(
				target_rows, offset=theta_address, shape=target_mem.shape, stride=target_stride,
			)
			if source_size != target_size:
				raise ValueError("TIFF source and projection target rows are not equivalent")
			calls.append((target, path, source_address, target_address, source_size))
	with ThreadPool(min(thread_max, len(calls))) as pool:
		pool.starmap(byteread_helper, calls)


def distribute_tiff_sinogram_read(
	source_files: Sequence[PathLike], target_mem: SharedNPArray, window: TomoWindow,
	thread_max: int = cpu_count() * 2, *, source_page_offset: int | None = None,
) -> None:
	"""Read a canonical source window into a sinogram-order buffer on threads.

	Kept for callers outside a run: ``read.tiff_stack`` no longer uses it and
	reads on the run's worker processes instead. This reads on up to
	``thread_max`` threads of the calling process (default ``cpu_count() * 2``)
	with one ``readinto`` per row of each file. Each call releases the
	interpreter lock only for the system call itself; the Python work around
	each small read holds it. Beside GPU work in the same process those
	threads starve the thread that issues CUDA kernels. On AAA588
	(512-projection windows with column
	padding, about 46,000 calls per window) a window took 2.33 s, against
	1.25 s with the Stage's worker-process read; this function's read took
	1.18 s where one process reading the files in order took 0.56 s. Unlike
	the Stage it fills no generated edges and does not reject a file that
	ends early.
	"""

	(sources, source_stride, target_stride, source_rows, target_rows) = _tiff_read_geometry(
		source_files, target_mem, window, SinoOrder, source_page_offset,
	)
	target = byte_buffer(target_mem)
	calls = []
	for target_theta, (path, page_offset) in enumerate(sources):
		source_address, source_size = _contiguous_address(
			source_rows, offset=page_offset, shape=window.shape, stride=source_stride,
		)
		theta_address = _address(
			Theta.drange(target_theta, target_theta + 1, 1), offset=0, stride=target_stride,
		)
		target_offsets = list(target_rows.get_iter(partial(
			MemAddressIter,
			offset=theta_address + window.internal.axis_slice("X").start * target_stride.X,
			stride=target_stride,
		)))
		row_size = source_stride.Y
		if source_size != len(target_offsets) * row_size:
			raise ValueError("TIFF source and sinogram target rows are not equivalent")
		calls.append((target, path, source_address, target_offsets, row_size))
	with ThreadPool(min(thread_max, len(calls))) as pool:
		pool.starmap(byteread_helper, calls)


def get_file_set(source_files: ArrayLike, shape: type = ProjOrder):
	# TODO: Handle 4D
	# TODO: Handle limited iteration over theta
	suffix = Path(source_files[0]).suffix
	if suffix == ".h5":
		# Single h5 file with dataset.
		h5_ds = h5py.File(source_files[0], 'r')['exchange']['data']
		itemsize = np.dtype(h5_ds.dtype).itemsize

		source_base_offset = h5_ds.id.get_offset()
		# input_shape = shape(h5_ds.shape)
		input_stride = shape(h5_ds.nbytes // len(h5_ds), h5_ds.shape[2] * itemsize, itemsize)
		source_set = [source_files[0]] * len(h5_ds)

	elif suffix in [".tif", ".tiff"]:
		with tf.TiffFile(source_files[0]) as tif:
			itemsize = np.dtype(tif.pages[0].dtype).itemsize

			source_base_offset = tif.pages[0].dataoffsets[0]
			if len(source_files) == 1: 	# Multi-Page Tiff
				index_offset = tif.pages[1].dataoffsets[0] - source_base_offset
				source_set = [source_files[0]] * len(tif.pages)
			else: 					# Single Page Tiff(s)
				index_offset = 0
				source_set = natsorted(source_files)
			# input_shape = shape(len(source_set), *tif.pages[0].shape)
			input_stride = shape(index_offset, tif.pages[0].shape[1] * itemsize, itemsize)

	return source_base_offset, input_stride, source_set 	# input_shape


def file_interval_pad(base: DataRange, shape: DataShape, file_fields: list[str | Field]):
	intervals = [f.name if isinstance(f, Field) else f for f in file_fields]
	full_range_fields = set(intervals + [f.name for f in fields(base.step)])
	if len(full_range_fields) == len(fields(base.step)):
		return base
	else:
		# File stop points from shape object
		fstop = shape.extract(DataShape.gen(intervals))

		return DataRange(base.start.merge(fstop.make_with(0)),
						base.stop.merge(fstop),
						base.step.merge(fstop.make_with(1)))


def read_window(window: TomoWindow,
					source_files: ArrayLike,
					target_mem: SharedNPArray,
					thread_max: int = cpu_count() * 2,
					mem_window: TomoWindow = None,
					file_read_func: Callable = get_file_set,
					read_func: Callable = byteread_helper,
					file_fields: list[str | Field] = ["Theta"]):
	# TODO: iteration over file fields isn't checked for in source set.
	# TODO: padding?
	# TODO: Revise mem iter setup.
	# f_range.extract(DataShape.gen(file_fields)) as a pass
	log.write("RW START")

	mem_offset = 0

	# If we don't have a separate internal window, just clone ours.
	if mem_window is None:
		mem_window = window.internal

	file_offset, input_stride, source_set = file_read_func(source_files, type(window.shape))

	log.write("RW FILE INFO")

	m_range = file_interval_pad(mem_window.frange, window.shape, file_fields)
	f_range = file_interval_pad(window.frange, window.shape, file_fields)

	# Create indicies.
	i_mem = m_range.get_iter(conv=partial(ContigMemIter, offset=mem_offset, shape=window.shape, stride=window.stride,
							jump=file_fields))
	i_file = f_range.get_iter(conv=partial(ContigMemIter, offset=file_offset, shape=window.shape, stride=input_stride,
							jump=file_fields))

	m_contig = i_mem.conv.contig_stride
	f_contig = i_file.conv.contig_stride

	if (m_contig % f_contig) and (f_contig % m_contig):
		log.write("FILE READ", "Source and target memory not fully contiguous.", log_level=LOG.WARN)

	log.write("RW INDICIES")

	def addr_batch(addr, count, comp):
		vals = np.fromiter(addr, dtype=int, count=count)
		return vals[::count // len(source_set)] if comp else vals.reshape(len(source_set), count // len(source_set))

	# log.write("FILE READ", f"read length {read_length} from {i_mem.conv.contig_stride, i_file.conv.contig_stride}")

	m_addr = addr_batch(i_mem, len(m_range), m_contig >= f_contig)
	f_addr = addr_batch(i_file, len(f_range), f_contig >= m_contig)

	log.write("RW ADDR")

	sources = zip(m_addr, f_addr, source_set)

	log.write("RW ZIP")

	# Disperse reading amongst threads.
	# We're reading in contiguous memory blocks, so go with the shortest of the two memory steps.
	with ThreadPool(thread_max) as pool:
		pool.starmap(read_func, [(byte_buffer(target_mem), image_path, file_addr, mem_addr, min(m_contig, f_contig))
									for mem_addr, file_addr, image_path in sources])

	log.write("RW READ")


def read_file(filename, source_shape, source_type, source_base_offset, target_mem, source_slice):
	source = np.memmap(filename, dtype=source_type, mode='r', shape=source_shape, offset=source_base_offset)
	with target_mem as tm:
		tm[:] = source[source_slice]


def file_loader(conn: Connection, source: ArrayLike):
	win = conn.recv()

	log.write("File Read", "File Loader Started")

	if win is None:
		# Exit early message.
		return
	if not isinstance(win, TomoWindow):
		return

	try:
		with SharedNPManager() as (snm,):
			full_win = win.with_pad()
			read_mem = snm.SharedNPArray(full_win.shape, full_win.dtype)
			read_window(full_win, source, target_mem=read_mem)
			conn.send(read_mem)
			try:
				while conn.recv() is not None:
					log.write("File Read", "Reading Window")
					read_window(win.with_pad(), source, target_mem=read_mem)
					conn.send(read_mem)
			except EOFError:
				log.write("File Read", "EOF Reached, exiting.")
	except Exception as ex:
		log.write("File Read", f"Error while reading files: {ex}")

	log.write("File Read", "Exiting.")
	conn.close()




def write_centers(center_mem: SharedNPArray, path: PathLike, center_range, angles,
					proc_count: int = cpu_count(), calc_entropy: bool = True,
					disk_write: bool = True) -> Mapping:
	""" Creates the reconstructions for a set of centers to disk, calculating entropy
		for center finding and/or writing to disk.

		:param center_mem: Metadata for center sinograms.
		:param path: Base path for center files.
		:param center_range: Centers to iterate through.
		:param angles: Reconstruction angles.
		:param proc_count: # of simulatenous processes to use for reconstruction and writing.
		:param calc_entropy: Whether to make an entropy calculation for a center calculation.
		:param disk_write: Whether to write center slices to disk.
	"""

	if not (disk_write or calc_entropy):
		log.write("Center Finding", "Given no tasks (disk write or entropy calculation.)", LOG.ERROR)
		return

	import tomopy

	center_entropy = {}

	recon_shape = ReconOrder(Y=len(center_range), Z=center_mem.shape.X, X=center_mem.shape.X)

	cf_write_mem = SharedNPArray("cf_write_mem", dtype=np.float32, shape=recon_shape, allocate=True)
	with center_mem as center_data, cf_write_mem as write_mem:
		for i, cent in enumerate(center_range):
			write_mem[i, :, :] = tomopy.recon(np.expand_dims(center_data, axis=0), angles, center=cent,
												sinogram_order=True, algorithm='gridrec')
			if calc_entropy:
				center_entropy[str(cent)] = measure.shannon_entropy(write_mem[i, :, :])

	if disk_write:
		with Pool(proc_count) as pool:
			pool.starmap(write_slice, [(cf_write_mem, Path(path, f"center_{cent:.2f}.tif"), i)
											for i, cent in enumerate(center_range)])

	if calc_entropy:
		return sorted(center_entropy.items(), key=lambda item: item[1])[0][0]
	else:
		return None


def write_slice(sha: SharedNPArray, path: PathLike, i=None, out_type: np.dtype = None):
	""" Writes a portion of image in memory to disk.

		:param sha: Metadata for shared memory array.
		:param path: Path on disk to write to.
		:param i: Slice to write.
		:param slice_act: Field of named tuple we are slicing the write at.
	"""
	with sha[i] as data:
		if out_type is None:
			tf.imwrite(path, data)
		else:
			tf.imwrite(path, np_convert(out_type, data))
