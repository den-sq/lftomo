"""Storage contracts and run-scoped lifecycle coordination."""

from __future__ import annotations

from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from io import BytesIO
import os
from pathlib import Path
import shutil
import tempfile
import threading
from types import TracebackType
from typing import Any, Callable, Self

import numpy as np

from lftomo.util.shapes import DataShape, Proj, Theta, X, XSlice, Y, YSlice, Z


_VIEW_SHAPES = {
	("Y", "X"): Proj,
	("Theta", "X"): YSlice,
	("Theta", "Y"): XSlice,
	("Theta",): Theta,
	("Y",): Y,
	("X",): X,
	("Z",): Z,
}


class TypedBuffer(ABC):
	"""Array storage that owns its semantic shape and dtype."""

	@property
	@abstractmethod
	def shape(self) -> DataShape:
		"""Return the logical array shape."""

	@property
	@abstractmethod
	def dtype(self) -> np.dtype:
		"""Return the logical array dtype."""

	@abstractmethod
	def array(self) -> np.ndarray:
		"""Open and return the process-local NumPy view."""

	@abstractmethod
	def __getitem__(self, view: Any) -> "TypedBuffer":
		"""Return a typed basic-index view without materializing a copy."""

	def __array__(self, dtype=None, copy=None) -> np.ndarray:
		"""Expose the numerical view at a NumPy boundary."""

		result = self.array()
		if dtype is not None:
			if copy is False and np.dtype(dtype) != result.dtype:
				raise ValueError("dtype conversion cannot be honored with copy=False")
			result = result.astype(dtype, copy=False)
		if copy:
			result = result.copy()
		return result


class ManagedBuffer(TypedBuffer):
	"""A reopenable typed buffer with explicit storage ownership."""

	def close(self) -> None:
		"""Release this process's attachment, if one is open."""

	def read_into(self, target: np.ndarray) -> None:
		"""Copy this buffer into ``target``; backends may read more efficiently."""

		target[...] = self.array()

	def prefetch(self) -> None:
		"""Hint that this buffer will be read soon; a no-op unless overridden."""

	def write_from(self, source: np.ndarray, index: Any = ()) -> None:
		"""Write ``source`` into ``index`` of this buffer; backends may write more efficiently."""

		self.array()[index] = source


def is_advanced_index(index: Any) -> bool:
	"""Return whether ``index`` would materialize rather than preserve a view."""

	if isinstance(index, tuple):
		return any(
			isinstance(item, (list, np.ndarray)) and not isinstance(item, slice)
			for item in index
		)
	return isinstance(index, (list, np.ndarray)) and not isinstance(index, slice)


def basic_view_shape(shape: DataShape, views: list[Any]) -> DataShape:
	"""Apply basic array views while retaining the canonical named axes."""

	names = list(shape.names)
	values = list(shape.as_tuple())
	for view in views:
		indices = view if isinstance(view, tuple) else (view,)
		if Ellipsis in indices:
			position = indices.index(Ellipsis)
			missing = len(values) - (len(indices) - 1)
			indices = indices[:position] + (slice(None),) * missing + indices[position + 1:]
		indices += (slice(None),) * (len(values) - len(indices))
		if len(indices) != len(values) or any(index is None for index in indices):
			raise TypeError("new-axis ManagedBuffer views have no canonical DataShape")
		selected = [
			(name, len(range(*index.indices(size))))
			for name, size, index in zip(names, values, indices, strict=True)
			if not isinstance(index, (int, np.integer))
		]
		names = [name for name, _value in selected]
		values = [value for _name, value in selected]
	shape_type = type(shape) if tuple(names) == shape.names else _VIEW_SHAPES.get(tuple(names))
	if shape_type is None:
		raise TypeError(f"no canonical DataShape for basic view axes {tuple(names)!r}")
	return shape_type(*values)


class LocalArray(TypedBuffer):
	"""Borrow an in-process array without granting managed-storage ownership.

	The input shape names the axes and verifies the boundary once. Only the
	axis layout is retained; extents and dtype come from the borrowed array.
	"""

	def __init__(self, array: Any, shape: DataShape):
		if isinstance(array, TypedBuffer):
			raise TypeError("use an existing TypedBuffer directly instead of wrapping it in LocalArray")
		if not isinstance(shape, DataShape):
			raise TypeError("LocalArray.shape must be a DataShape")
		if tuple(array.shape) != shape.as_tuple():
			raise ValueError("LocalArray shape disagrees with the borrowed array")
		self._array = array
		self._layout = type(shape)

	@property
	def shape(self) -> DataShape:
		return self._layout(*self._array.shape)

	@property
	def dtype(self) -> np.dtype:
		return np.dtype(self._array.dtype)

	def array(self) -> np.ndarray:
		return np.asarray(self._array)

	def __getitem__(self, view: Any) -> "LocalArray":
		if is_advanced_index(view):
			raise IndexError("advanced indices copy data and cannot represent a typed buffer view")
		shape = basic_view_shape(self.shape, [view])
		return type(self)(self._array[view], shape)


class FileBackedNPArray(ManagedBuffer):
	"""Reopenable ``.npy`` mapping suitable for worker processes.

	Existing files are read-only by default; ``create`` allocates a writable
	file without replacing an existing file.
	"""

	def __init__(self, path: str | Path, shape: DataShape | None = None,
			views: list[Any] | None = None, mode: str = "r"):
		if mode not in ("r", "r+"):
			raise ValueError("FileBackedNPArray mode must be 'r' or 'r+'")
		self.__path = Path(path)
		self.__views = [] if views is None else views
		self.__base_shape = shape
		self.__mode = mode
		self.__mapping = None
		self.__written: list[tuple[int, int]] = []
		probe = np.load(self.__path, mmap_mode="r", allow_pickle=False)
		try:
			if shape is not None:
				if len(shape.as_tuple()) != probe.ndim:
					raise ValueError(
						"FileBackedNPArray DataShape rank disagrees with the NPY header"
					)
				if shape.as_tuple() != probe.shape:
					raise ValueError(
						"FileBackedNPArray DataShape extents disagree with the NPY header"
					)
			view = probe
			for index in self.__views:
				view = view[index]
			self.__shape = (
				view.shape if shape is None else basic_view_shape(shape, self.__views)
			)
			self.__dtype = view.dtype
		finally:
			mmap = getattr(probe, "_mmap", None)
			if mmap is not None:
				mmap.close()

	@classmethod
	def estimated_file_bytes(cls, shape: DataShape, dtype: np.dtype) -> int:
		"""Estimate NPY bytes including its header, excluding filesystem overhead."""

		header = BytesIO()
		np.lib.format.write_array_header_1_0(header, {
			"descr": np.lib.format.dtype_to_descr(np.dtype(dtype)),
			"fortran_order": False, "shape": shape.as_tuple(),
		})
		return header.tell() + shape.nbytes(dtype)

	@classmethod
	def create(cls, path: str | Path, shape: DataShape, dtype: np.dtype) -> Self:
		"""Create an exclusively owned writable NPY file with canonical shape."""

		if not isinstance(shape, DataShape):
			raise TypeError("FileBackedNPArray.create shape must be a DataShape")
		path = Path(path)
		# Reserve the name before NumPy's writable creation mode can truncate it.
		with path.open("xb"):
			pass
		mapping = np.lib.format.open_memmap(
			path, mode="w+", dtype=dtype, shape=shape.as_tuple(),
		)
		try:
			mapping.flush()
		finally:
			mapping._mmap.close()
		return cls(path, shape, mode="r+")

	@property
	def path(self) -> Path:
		return self.__path

	@property
	def shape(self) -> DataShape | tuple[int, ...]:
		return self.__shape

	@property
	def dtype(self) -> np.dtype:
		return self.__dtype

	def array(self) -> np.ndarray:
		if self.__mapping is None:
			self.__mapping = np.load(self.__path, mmap_mode=self.__mode, allow_pickle=False)
		view = self.__mapping
		for index in self.__views:
			view = view[index]
		return view

	def __getitem__(self, view: Any) -> "FileBackedNPArray":
		if is_advanced_index(view):
			raise IndexError(
				"This would be an advanced index and create copies, so should not be used here."
			)
		return type(self)(
			self.__path, self.__base_shape, self.__views + [view], self.__mode,
		)

	def _file_runs(self, view: np.ndarray) -> list[tuple[int, int, int]] | None:
		"""Return ``(index, file offset, bytes)`` per first-axis entry, if contiguous."""

		itemsize = view.dtype.itemsize
		if view.ndim < 1 or not view.size or not all(
			view.strides[axis] == int(np.prod(view.shape[axis + 1:])) * itemsize
			for axis in range(1, view.ndim)
		):
			return None
		inner = int(np.prod(view.shape[1:])) * itemsize
		base = view.__array_interface__["data"][0] - self.__mapping.__array_interface__["data"][0]
		start = self.__mapping.offset + base
		return [(index, start + index * view.strides[0], inner) for index in range(view.shape[0])]

	def read_into(self, target: np.ndarray, *, threads: int = 8) -> None:
		"""Copy this view into ``target`` with concurrent positioned reads.

		A strided window of a large file read through the mapping faults one
		page at a time: a 16-row sinogram window of the Theta-major B10
		intermediate took 16-80 s on the transfer SSD. Reading each contiguous
		run with ``pread`` from several threads keeps the device queue full and
		takes well under a second. The pages are dropped from the cache after
		the copy; each intermediate region is read once. Views without
		contiguous rows fall back to the mapped copy.
		"""

		view = self.array()
		if target.shape != view.shape or target.dtype != view.dtype:
			raise ValueError("read_into target must match the view's shape and dtype")
		runs = self._file_runs(view) if target.flags.c_contiguous else None
		if runs is None:
			target[...] = view
			return
		flat = target.reshape(view.shape[0], -1).view(np.uint8)
		descriptor = os.open(self.__path, os.O_RDONLY)
		try:
			def read(run):
				index, offset, length = run
				buffer = memoryview(flat[index])
				done = 0
				while done < length:
					count = os.preadv(descriptor, [buffer[done:]], offset + done)
					if count == 0:
						raise EOFError(f"{self.__path} ended inside a mapped view")
					done += count
				os.posix_fadvise(descriptor, offset, length, os.POSIX_FADV_DONTNEED)

			with ThreadPoolExecutor(max_workers=max(1, threads)) as pool:
				list(pool.map(read, runs))
		finally:
			os.close(descriptor)

	def prefetch(self) -> None:
		"""Ask the kernel to start reading this view's contiguous runs.

		Called for the next window while the current one computes, so its
		``read_into`` copies from the page cache. Advice only: it allocates no
		process memory, and it runs in a thread because it blocks while the
		device queue is busy.
		"""

		runs = self._file_runs(self.array())
		if runs is None:
			return

		def advise():
			descriptor = os.open(self.__path, os.O_RDONLY)
			try:
				for _index, offset, length in runs:
					os.posix_fadvise(descriptor, offset, length, os.POSIX_FADV_WILLNEED)
			finally:
				os.close(descriptor)

		threading.Thread(target=advise, name="lftomo-prefetch", daemon=True).start()

	def write_from(self, source: np.ndarray, index: Any = ()) -> None:
		"""Write ``source`` into ``index`` of this view with positioned writes.

		Writing a multi-gigabyte intermediate through the mapping leaves every
		page cached and dirty, charged to the run's memory cgroup until the
		kernel writes it back; on a slow device that pressure stalls the whole
		run and swaps out other processes. Each call starts writeback for its
		own pages and drops the previous call's, now written, from the cache, so
		call it on one handle per file. Views without contiguous rows fall back
		to the mapped copy.
		"""

		view = self.array()[index]
		if source.shape != view.shape:
			raise ValueError("write_from source must match the view's shape")
		runs = self._file_runs(view)
		if runs is None or self.__mode != "r+":
			view[...] = source
			return
		descriptor = os.open(self.__path, os.O_WRONLY)
		try:
			for entry, offset, length in runs:
				block = np.ascontiguousarray(source[entry], dtype=view.dtype)
				buffer = memoryview(block.reshape(-1).view(np.uint8))
				done = 0
				while done < length:
					done += os.pwritev(descriptor, [buffer[done:]], offset + done)
			for offset, length in self.__written:
				os.posix_fadvise(descriptor, offset, length, os.POSIX_FADV_DONTNEED)
			self.__written = [(offset, length) for _index, offset, length in runs]
			for offset, length in self.__written:
				# For dirty pages this starts writeback; they are dropped next call.
				os.posix_fadvise(descriptor, offset, length, os.POSIX_FADV_DONTNEED)
		finally:
			os.close(descriptor)

	def flush(self) -> None:
		"""Persist writes from this process's open mapping, if any."""

		if self.__mapping is not None and self.__mode == "r+":
			self.__mapping.flush()

	def close(self) -> None:
		if self.__mapping is not None:
			try:
				self.flush()
			finally:
				mmap = getattr(self.__mapping, "_mmap", None)
				if mmap is not None:
					mmap.close()
				self.__mapping = None

	shutdown = close

	def __enter__(self) -> np.ndarray:
		return self.array()

	def __exit__(self, *args, **kwargs) -> None:
		self.close()

	def __reduce__(self):
		return type(self), (self.__path, self.__base_shape, self.__views, self.__mode)


def select_buffer_alias(
	required: int, retired: dict[str, list[str]], reuse_from: tuple[str, ...], *,
	capacity: Callable[[str], int], pinned: Callable[[str], bool],
	alias_from: str | None = None, proof: str | None = None,
) -> tuple[str | None, str | None]:
	"""Select a physical alias using the manager's ordered capacity policy.

	The owner supplies capacity and pin facts; planning can use the same policy
	without constructing or importing a production allocator or storage backend.
	"""

	for role in reuse_from:
		for candidate in retired.get(role, ()):
			if not pinned(candidate) and capacity(candidate) >= required:
				return candidate, f"retired:{role}"
	if alias_from is not None and not pinned(alias_from) and capacity(alias_from) >= required:
		return alias_from, proof
	return None, None


class StorageBackend(ABC):
	"""Allocator used by a pipeline run for owned working storage."""

	def create_intermediate_directory(self, root: Path, *, retain: bool) -> Path:
		"""Create a fresh directory; process-backed owners also track owner death."""

		root.mkdir(parents=True, exist_ok=True)
		return Path(tempfile.mkdtemp(prefix="lftomo-intermediates-", dir=root))

	def release_intermediate_directory(self, directory: Path) -> None:
		"""Remove one directory previously created for a non-retained run."""

		shutil.rmtree(directory)

	@abstractmethod
	def allocate(
		self,
		shape: DataShape,
		dtype: np.dtype,
		*,
		aliases: tuple[tuple[Any, np.dtype], ...] = (),
		role: str | None = None,
		reuse_from: tuple[str, ...] = (),
		alias_from: ManagedBuffer | None = None,
		proof: str | None = None,
	) -> ManagedBuffer | list[ManagedBuffer]:
		"""Allocate storage, optionally using an explicitly proved named alias."""

	@abstractmethod
	def fork(self, source: Any, *, shape: DataShape, label: str) -> ManagedBuffer:
		"""Allocate an owned copy of ``source``."""

	@abstractmethod
	def retire(self, buffer: ManagedBuffer, *, role: str | None = None) -> None:
		"""Mark a successfully replaced logical buffer as no longer live."""

	@abstractmethod
	def pin(self, buffer: ManagedBuffer, *, owner: str) -> None:
		"""Prevent a buffer from participating in alias reuse for ``owner``."""

	@abstractmethod
	def unpin(self, buffer: ManagedBuffer, *, owner: str) -> None:
		"""Release one external liveness pin."""


class PipelineRunContext:
	"""Own the storage backend for the complete lifetime of a pipeline run.

	The context is intentionally separate from ``PipelineState``: state threads
	the actual buffer handle and an allocator reference, while this object owns
	manager startup and shutdown. Callers that provide an existing backend retain
	responsibility for its lifetime. File intermediates always belong to the
	context: each run gets a fresh directory, removed on exit unless explicitly
	retained for inspection. The shared-memory backend performs creation and
	cleanup in its surviving manager, so owner death removes non-retained files
	too. Retention does not enable reuse on a later run.
	"""

	def __init__(self, storage: StorageBackend | None = None, *,
			enable_aliasing: bool = True, enable_engine_aliasing: bool = True,
			max_workers: int = 2, worker_timeout_seconds: float | None = None,
			multiprocessing_context: str = "spawn",
			intermediate_root: str | Path | None = None,
			retain_intermediates: bool = False):
		self.storage = storage
		self._owns_storage = storage is None
		self.enable_aliasing = enable_aliasing
		self.enable_engine_aliasing = enable_engine_aliasing
		self.max_workers = max_workers
		self.worker_timeout_seconds = worker_timeout_seconds
		self.multiprocessing_context = multiprocessing_context
		self.intermediate_root = self.resolve_intermediate_root(intermediate_root)
		self.retain_intermediates = retain_intermediates
		self._intermediate_directory: Path | None = None
		self._intermediates: list[FileBackedNPArray] = []
		self.executor = None
		self._entered = False
		self._spent = False

	@staticmethod
	def resolve_intermediate_root(root: str | Path | None = None) -> Path:
		"""Resolve the shared preflight and runtime intermediate location."""

		return Path(tempfile.gettempdir() if root is None else root).resolve()

	@property
	def intermediate_directory(self) -> Path | None:
		"""The fresh directory allocated for this run, if a file was requested."""

		return self._intermediate_directory

	@property
	def intermediate_paths(self) -> tuple[Path, ...]:
		"""Paths of the run's intermediates, including after context shutdown."""

		return tuple(buffer.path for buffer in self._intermediates)

	def create_intermediate(
		self, shape: DataShape, dtype: np.dtype, *, name: str | None = None,
	) -> FileBackedNPArray:
		"""Allocate a typed file whose attachment and cleanup belong to this run."""

		if not self._entered:
			raise RuntimeError("intermediates require an active PipelineRunContext")
		filename = name or f"intermediate-{len(self._intermediates):04d}.npy"
		if Path(filename).name != filename or filename in (".", ".."):
			raise ValueError("intermediate name must be a filename without directories")
		if not filename.endswith(".npy"):
			filename += ".npy"
		if self._intermediate_directory is None:
			self._intermediate_directory = self.storage.create_intermediate_directory(
				self.intermediate_root, retain=self.retain_intermediates,
			)
		buffer = FileBackedNPArray.create(self._intermediate_directory / filename, shape, dtype)
		self._intermediates.append(buffer)
		return buffer

	def __enter__(self) -> Self:
		if self._entered:
			raise RuntimeError("PipelineRunContext is already active")
		if self._spent:
			raise RuntimeError("PipelineRunContext cannot be re-entered after exit")
		self._entered = True
		if self.storage is None:
			# Local import avoids a cycle between the contracts and concrete backend.
			from lftomo.util.mem import SharedNPManager

			manager = SharedNPManager(
				enable_aliasing=self.enable_aliasing,
				enable_engine_aliasing=self.enable_engine_aliasing,
			)
			manager.start()
			self.storage = manager
		from lftomo.pipeline.execution import PipelineExecutor

		self.executor = PipelineExecutor(
			self.max_workers, timeout_seconds=self.worker_timeout_seconds,
			context=self.multiprocessing_context,
		)
		# ``state.executor`` is the explicit Pipeline path.  The storage link also
		# lets directly invoked Stages (and states created before context entry)
		# discover the same run-owned executor without a second pool.
		setattr(self.storage, "pipeline_executor", self.executor)
		return self

	def __exit__(
		self,
		exc_type: type[BaseException] | None,
		exc_value: BaseException | None,
		traceback: TracebackType | None,
	) -> None:
		try:
			with ExitStack() as cleanup:
				if self._owns_storage and self.storage is not None:
					shutdown = getattr(self.storage, "shutdown", None)
					if shutdown is not None:
						cleanup.callback(shutdown)
				if self._intermediate_directory is not None and not self.retain_intermediates:
					cleanup.callback(
						self.storage.release_intermediate_directory, self._intermediate_directory,
					)
				for buffer in self._intermediates:
					cleanup.callback(buffer.close)
				if self.executor is not None:
					cleanup.callback(self.executor.close)
		finally:
			self.executor = None
			self._entered = False
			self._spent = True


def buffer_view(buffer: Any) -> np.ndarray:
	"""Return a process-local NumPy view of a pipeline buffer."""

	if isinstance(buffer, TypedBuffer):
		return buffer.array()
	if isinstance(buffer, np.ndarray):
		return buffer
	return np.asarray(buffer)
