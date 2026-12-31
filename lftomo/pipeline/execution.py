"""Run-scoped dispatch for shared-memory pipeline kernels."""

from __future__ import annotations

from concurrent.futures import Future, ProcessPoolExecutor, TimeoutError, wait
from concurrent.futures.process import BrokenProcessPool
from contextlib import ExitStack
from copy import copy
from dataclasses import dataclass, replace
import multiprocessing
import os
import signal
import threading
import time
from typing import Any, Callable, Iterable, Iterator, Sequence

import numpy as np

from lftomo.pipeline.core import (
	BoundedWorkRequest,
	BufferSpec,
	MultiStepStage,
	_allocate_buffer,
	_buffer_index,
	_publish_output,
	_stage_window,
	_within,
	PipelineState,
	ProjectionStage,
	Stage,
	allocate_output,
	commit_output,
	collect_bounded_work,
)
from lftomo.pipeline.dispatch import DispatchKind
from lftomo.storage import CudaBuffer, ManagedBuffer, StorageBackend, TypedBuffer, buffer_view
from lftomo.util.log import LOG, log
from lftomo.util.process import watch_parent_exit
from lftomo.util.shapes import DataRange, DataShape, IntIter, Proj, ProjOrder, ReconOrder, SinoOrder, Theta, Y, YSlice
from lftomo.util.window import TomoWindow


class WorkerTimeoutError(TimeoutError):
	"""A process task exceeded its Stage deadline and the pool was killed."""


@dataclass(frozen=True)
class _WorkerState:
	scan: Any
	recon: Any
	artifacts: dict[str, Any]
	backend: Any
	dataset: Any
	source_window: TomoWindow
	domain: Any


_WORKER_CPU_THREAD_LIMIT: int | None = None
# This process's slot of per-worker bounded work; the coordinator uses slot 0.
_WORKER_SLOT = 0
# Artifact naming each prepared per-worker work key and its dispatched axis.
_PER_WORKER_WORK = "_per_worker_work"
# This worker's open mapping of each per-worker segment, by segment name.
_WORKER_MAPPINGS: dict[str, ManagedBuffer] = {}


def _worker_initializer(cpu_thread_limit: int, slot_counter=None, slots: int = 1) -> None:
	"""Set the run-owned thread ceiling, worker slot, process group and owner-death watch."""

	global _WORKER_CPU_THREAD_LIMIT, _WORKER_SLOT
	_WORKER_CPU_THREAD_LIMIT = cpu_thread_limit
	if slot_counter is not None:
		with slot_counter.get_lock():
			_WORKER_SLOT = slot_counter.value
			slot_counter.value += 1
		if _WORKER_SLOT >= slots:
			raise RuntimeError("pipeline worker started beyond its pool's per-worker work slots")

	if hasattr(os, "setsid"):
		try:
			os.setsid()
		except OSError:
			pass
	signal.signal(signal.SIGINT, signal.SIG_IGN)
	# The owner cannot submit the executor's normal shutdown sentinels after
	# a fatal signal. Exit even if this worker is idle or executing a task.
	watch_parent_exit(lambda: os._exit(0))


def _limit_worker_cpu_threads(stage: Stage) -> None:
	"""Cap a declared native pool only inside a run-owned process worker."""

	if (
		_WORKER_CPU_THREAD_LIMIT is None
		or stage.contract.resources.cpu_thread_pool != "torch"
	):
		return
	try:
		import torch
	except ImportError:
		# The Stage's numerical boundary owns its actionable dependency error.
		return
	if torch.get_num_threads() > _WORKER_CPU_THREAD_LIMIT:
		torch.set_num_threads(_WORKER_CPU_THREAD_LIMIT)


def _worker_state(
	buffer: ManagedBuffer, payload: _WorkerState, work_range: DataRange,
) -> PipelineState:
	artifacts = dict(payload.artifacts)
	# Hand this process its own slot of per-worker work, mapped once per segment:
	# mapping it again for each task costs a page fault per page.
	for key, axis in artifacts.get(_PER_WORKER_WORK, {}).items():
		handle = artifacts[key]
		axis_type = next(shape for shape in DataShape.__subclasses__() if shape.names == (axis,))
		index = axis_type.drange(_WORKER_SLOT, _WORKER_SLOT + 1, 1).slice_index(handle.shape)
		mapped = _WORKER_MAPPINGS.get(key)
		if mapped is None or (mapped.name, mapped.shape, mapped.dtype) != (handle.name, handle[index].shape, handle.dtype):
			if mapped is not None:
				mapped.close()
			mapped = _WORKER_MAPPINGS[key] = handle[index]
			mapped.array()
		artifacts[key] = mapped
	return PipelineState(
		working_array=buffer,
		scan=payload.scan,
		recon=payload.recon,
		artifacts=artifacts,
		backend=payload.backend,
		storage=None,
		dataset=payload.dataset,
		source_window=payload.source_window,
		domain=payload.domain,
		work_range=work_range,
	)


def _work_ranges(state: PipelineState, axis: str, *, stage: Stage | None = None) -> Iterator[DataRange]:
	"""Assign samples within the Stage's write window and worker assignment."""

	assigned = state.assigned_range(axis)
	axis_type = type(assigned.step)
	indices = assigned.get_iter(IntIter)
	if isinstance(stage, MultiStepStage):
		indices = state.source_window.internal.int_iter(axis)
		if state.work_range is not None and axis in state.work_range.step.names:
			bounds, = assigned.slice_index(axis_type)
			allowed = range(bounds.start, bounds.stop, bounds.step)
			indices = (index for index in indices if index in allowed)
	elif axis == "Y" and stage is not None:
		rows = stage._write_rows(state)
		indices = rows if state.work_range is None else (index for index in indices if index in rows)
	for index in indices:
		yield axis_type.drange(index, index + 1, 1)


def _work_states(
	state: PipelineState, axis: str, *, stage: Stage, work_keys: tuple[str, ...] = (),
) -> Iterator[tuple[np.ndarray, PipelineState]]:
	"""Derive numerical views while retaining the held window and full buffer."""

	writes = stage._window(state).internal if axis == "Y" else None
	data = np.asarray(state.working_array)
	for work_range in _work_ranges(state, axis, stage=stage):
		index = getattr(work_range.start, axis)
		row_state = copy(state)
		row_state.work_range = work_range
		scoped_envelope = axis == "Theta" and "phase_envelope" in state.artifacts
		scoped_keys = (*work_keys, *(("phase_envelope",) if scoped_envelope else ()))
		row_state.artifacts = dict(state.artifacts) if scoped_keys else state.artifacts
		if work_keys:
			assigned = replace(
				work_range,
				start=work_range.start - writes.pos.extract(work_range.start),
				stop=work_range.stop - writes.pos.extract(work_range.stop),
			)
			for key in work_keys:
				handle = state.artifacts[key]
				row_state.artifacts[key] = handle[assigned.slice_index(handle.shape)]
		if scoped_envelope:
			_scope_phase_envelope(row_state)
		yield data[state.layout.point_index(**{
			axis: index, **({"X": writes.axis_slice("X")} if axis == "Y" else {}),
		})], row_state
		if scoped_keys:
			state.artifacts.update({
				key: value for key, value in row_state.artifacts.items() if key not in scoped_keys
			})


def _scope_phase_envelope(state: PipelineState) -> None:
	"""Derive the assigned projection's view of the prepared envelope."""

	envelope = state.artifacts["phase_envelope"]
	state.artifacts["phase_envelope"] = envelope[state.work_index(envelope.shape)]


def run_sinogram_stage(stage: Stage, state: PipelineState) -> PipelineState:
	"""Apply a Stage's ``run_sinogram`` kernel to each assigned detector row.

	The kernel receives a writable, potentially strided ``(Theta, X)`` view
	and a state holding the full buffer, source window, and assigned row range.
	It may mutate the view and return
	``None``, or return replacement values to copy into that same view.
	Artifacts remain shared with the input state. The original state object is
	returned after its array has been updated.

	This is the serial implementation for a Stage's ``run`` method. It accepts
	NumPy arrays and managed buffers without allocating a new working buffer
	or creating an executor; pipeline bounded dispatch owns parallel execution.
	"""

	if state.backend.name != "numpy":
		raise TypeError(f"{stage.name} currently requires the NumPy backend")
	if np.asarray(state.working_array).ndim != 3:
		raise ValueError(f"{stage.name} expects a three-dimensional tomography array")
	for sinogram, row_state in _work_states(state, "Y", stage=stage):
		result = stage.run_sinogram(sinogram, row_state)
		if result is not None and result is not sinogram:
			sinogram[...] = result
	return state


def _staging_worker():
	"""A thread a CUDA span uses to copy between pinned staging and host buffers.

	NumPy releases the GIL while it copies, so the copies overlap the kernels the
	coordinator launches and waits for. The thread only copies host memory,
	queues transfers on the span's copy stream and waits for events of work
	already queued, so its tasks always finish.
	"""
	from concurrent.futures import ThreadPoolExecutor

	return ThreadPoolExecutor(max_workers=1, thread_name_prefix="lftomo-cuda-staging")


def _finish_download(event, staged, host):
	event.synchronize()
	host[...] = staged


class _PinnedDownloads:
	"""Device-to-host copies through pinned slots on a copy stream.

	A copy waits for the work queued on the launching stream; the staging
	worker then moves it into its host view. The next copy into the same slot
	waits for that.
	"""

	def __init__(self, staging, transfers, compute, worker):
		self.staging = staging
		self.transfers = transfers
		self.compute = compute
		self.worker = worker
		self.pending = [None] * len(staging)
		self.count = 0
		self.nbytes = 0

	def put(self, device, host):
		"""Queue ``device`` for ``host`` after the queued work; return the device copy's event."""
		slot = self.count % len(self.staging)
		self.drain(slot)
		staged = self.staging[slot][:len(device)]
		self.transfers.wait_event(self.compute.record())
		device.get(stream=self.transfers, out=staged, blocking=False)
		event = self.transfers.record()
		self.pending[slot] = self.worker.submit(_finish_download, event, staged, host)
		self.count += 1
		self.nbytes += device.nbytes
		return event

	def drain(self, slot=None):
		"""Wait until the copy of ``slot``, or of every slot, is in its host view."""
		for index in range(len(self.pending)) if slot is None else (slot,):
			pending, self.pending[index] = self.pending[index], None
			if pending is not None:
				pending.result()


class _DeviceRows:
	"""Upload a window's sinogram rows into device row blocks ahead of their kernels.

	The staging worker gathers each row into one of the pinned slots and queues
	its copy on a non-blocking stream, so the next rows cross PCIe while the
	current row computes on the launching stream. With two blocks, a block is
	refilled after ``release`` of its last row.
	"""

	def __init__(self, hosts, blocks, staging, transfers, compute, worker):
		# The pool can return blocks whose previous owner still has writes
		# queued on the allocating stream. Order the first fill as well as refills.
		transfers.wait_event(compute.record())
		self.hosts = hosts
		self.blocks = blocks
		self.staging = staging
		self.transfers = transfers
		self.compute = compute
		self.worker = worker
		self.block_rows = blocks[0].shape[0]
		self.queued = 0
		self.ready = {}
		# Each slot's last upload event; only the staging worker reads and writes it.
		self.slots = [None] * len(staging)
		self.released = {}
		self.nbytes = 0

	def row(self, index):
		return self.blocks[index // self.block_rows % len(self.blocks)][index % self.block_rows]

	def _upload(self, index, refill):
		if refill is not None:
			self.transfers.wait_event(refill)
		slot = index % len(self.staging)
		if self.slots[slot] is not None:
			self.slots[slot].synchronize()
		np.copyto(self.staging[slot], self.hosts[index])
		self.row(index).set(self.staging[slot], stream=self.transfers)
		self.slots[slot] = self.transfers.record()
		return self.slots[slot]

	def prefetch(self, limit=1):
		"""Queue up to ``limit`` further rows whose block is free."""
		for _ in range(limit):
			index = self.queued
			if index == len(self.hosts):
				return
			reused = index // self.block_rows - len(self.blocks)
			refill = None
			if reused >= 0:
				if reused not in self.released:
					return
				if index % self.block_rows == 0:
					# The block's first new row waits for its last reader; the rest follow it on the stream.
					refill = self.released[reused]
			self.ready[index] = self.worker.submit(self._upload, index, refill)
			self.nbytes += self.row(index).nbytes
			self.queued += 1

	def take(self, index):
		"""Order the launching stream after row ``index``'s upload and return the device row."""
		if self.queued <= index:
			self.prefetch(index + 1 - self.queued)
		if index not in self.ready:
			raise RuntimeError(f"device row {index} was taken before its block was released")
		self.compute.wait_event(self.ready.pop(index).result())
		return self.row(index)

	def release(self, index):
		"""Row ``index`` has no further readers; its block may be refilled once queued work ends."""
		if (index + 1) % self.block_rows == 0 or index + 1 == len(self.hosts):
			self.released[index // self.block_rows] = self.compute.record()


class _ResidentRows(_DeviceRows):
	"""Device row blocks filled from rows already on the device, on the same schedule as uploads.

	``hosts`` holds device views of the rows; each is copied into its block on the copy stream, in the
	calling thread, so a window's GPU work stays with one issuing thread and nothing crosses PCIe.
	"""

	def __init__(self, rows, blocks, transfers, compute):
		super().__init__(rows, blocks, [], transfers, compute, _Inline())

	def _upload(self, index, refill):
		if refill is not None:
			self.transfers.wait_event(refill)
		with self.transfers:
			self.row(index)[...] = self.hosts[index].array()
		return self.transfers.record()


# Rows of one device block: a Gridrec pair, so one block uploads while the other computes.
_BLOCK_ROWS = 2


class _Inline:
	"""Run a staging task in the calling thread: device-to-device copies need no staging worker."""

	def submit(self, task, *args):
		future = Future()
		future.set_result(task(*args))
		return future

	def shutdown(self):
		pass


class _MemberTimes:
	"""GPU time of each member of a CUDA span, from CUDA event pairs around its work on the launching stream.

	A pair brackets one member's work on one batch or row; the pairs are read
	once the span's work is queued. The spans of two windows launch on the same
	legacy default stream, so while another span runs, a pair also holds the
	kernels that span queues between the pair's events: ``shared`` says that
	another CUDA span ran during this one.
	"""

	_lock = threading.Lock()
	_active: set = set()

	def __init__(self, count: int):
		self.pairs = [[] for _ in range(count)]
		self.shared = False

	def __enter__(self):
		with self._lock:
			if self._active:
				self.shared = True
				for other in self._active:
					other.shared = True
			self._active.add(self)
		return self

	def __exit__(self, *_exception):
		with self._lock:
			self._active.discard(self)

	def time(self, index: int, work: Callable, *args):
		import cupy

		start = cupy.cuda.Event()
		start.record()
		try:
			return work(*args)
		finally:
			end = cupy.cuda.Event()
			end.record()
			self.pairs[index].append((start, end))

	def samples(self) -> tuple[tuple[float, ...], ...]:
		"""Each member's seconds per pair, once its last pair has completed."""
		import cupy

		for pairs in self.pairs:
			if pairs:
				pairs[-1][1].synchronize()
		return tuple(tuple(cupy.cuda.get_elapsed_time(start, end) / 1e3 for start, end in pairs) for pairs in self.pairs)


def _device_budget() -> int:
	"""Free device memory, counting CuPy's cached blocks and capped by its pool limit (``CUPY_GPU_MEMORY_LIMIT``)."""
	import cupy

	pool = cupy.get_default_memory_pool()
	free = cupy.cuda.runtime.memGetInfo()[0] + pool.total_bytes() - pool.used_bytes()
	if pool.get_limit():
		free = min(free, pool.get_limit() - pool.used_bytes())
	return free


def _device_block_rows(budget: int, row_bytes: int, rows: int, reserved: int, *, together: int) -> tuple[int, int]:
	"""Rows per device block and the number of blocks.

	Two blocks of ``_BLOCK_ROWS`` rows alternate; a window of at most that many
	rows takes one block. The blocks do not grow with the window, so a budget
	measured while another runner thread uses the device cannot hand this span
	the whole window. If ``budget`` cannot hold them with ``reserved`` and one row
	of margin, blocks of one row hold the ``together`` rows a kernel reads at once.
	"""
	plan = (rows, 1) if rows <= _BLOCK_ROWS else (_BLOCK_ROWS, 2)
	if (plan[0] * plan[1] + 1) * row_bytes + reserved <= budget:
		return plan
	return 1, min(together, rows)


def run_cuda_sinogram_segment(
	state: PipelineState, stages: Sequence[Stage], *, checkpoint=None,
	failure_observer=None, transfer_observer=None, timing_observer=None,
) -> PipelineState:
	"""Run a CUDA stripe chain on device-resident row blocks.

	Rows are uploaded once, ahead of their kernels, and each stripe Stage runs on
	the device row. Without a reconstruction the corrected rows return to the
	host. A planned ``recon.gridrec_cuda`` at the end reconstructs each slice
	pair from the device rows instead, so only reconstructed planes return;
	manual centers between them run first, as they read no rows.
	"""
	if not state.backend.supports_gpu or state.backend.name != "numpy":
		raise TypeError("CUDA sinogram execution requires a GPU-capable NumPy backend")
	import cupy

	from lftomo.pipeline.stages.gridrec_cuda import GridrecCudaStage, _PairReconstruction

	stage = stages[0]
	allocator = state.storage if state.storage is not None else StorageBackend
	reconstruction = stages[-1] if isinstance(stages[-1], GridrecCudaStage) else None
	kernels = tuple(member for member in stages if callable(getattr(member, "run_sinogram", None)))
	positions = {id(member): position for position, member in enumerate(stages)}
	timer = _MemberTimes(len(stages))
	try:
		corrected = stage._window(state)
		writes = corrected.internal
		row_spec = BufferSpec(replace(writes.shape.to(SinoOrder), Y=1), state.working_array.dtype)
		row = row_spec.shape.extract(YSlice)
		requests = collect_bounded_work(kernels, row_spec)
		resident = isinstance(state.working_array, CudaBuffer)
		rows = list(_device_work_states(state, stage) if resident else _work_states(state, "Y", stage=stage))
		with ExitStack() as leases:
			leases.enter_context(timer)
			planes = {item.artifact_key: leases.enter_context(allocator.cuda_workspace(
				item.buffer_spec.shape, item.buffer_spec.dtype,
			)) for item in requests}
			transfers = cupy.cuda.Stream(non_blocking=True)
			compute = cupy.cuda.get_current_stream()
			# One staging thread for uploads and one for downloads, so neither waits behind the other.
			uploads, worker = _staging_worker(), _staging_worker()
			leases.callback(uploads.shutdown)
			leases.callback(worker.shutdown)
			# Kernels share the compute stream and reuse one another's temporaries.
			reserved = max(kernel._cuda_transient_bytes(row_spec, planes) for kernel in kernels)
			if reconstruction is not None:
				for stage in stages[len(kernels):-1]:
					state = stage.run(state)
				stage = reconstruction
				pairs = _PairReconstruction(reconstruction, state, leases, transfers, worker)
				reserved = max(reserved, pairs.device_bytes())
				# Gridrec's input window within the corrected rows, located as the projection span locates its planes.
				inputs = reconstruction._input_window(state.source_window)
				held = inputs.rescope(pos=inputs.pos - corrected.pos)
				if inputs.interval("Y") != corrected.interval("Y") or len(rows) != corrected.shape.Y:
					raise ValueError("fused CUDA Gridrec requires the corrected rows to be its input rows")
				input_x = held.axis_slice("X")
				if input_x.start < 0 or input_x.stop > corrected.shape.X:
					raise ValueError("fused CUDA Gridrec requires its input columns within the corrected rows")
				stage = stages[0]
			block_rows, blocks = _device_block_rows(
				_device_budget(), row.nbytes(row_spec.dtype), max(1, len(rows)), reserved,
				together=1 if reconstruction is None else 2,
			)
			row_blocks = [leases.enter_context(allocator.cuda_workspace(
				replace(row_spec.shape, Y=block_rows), row_spec.dtype,
			)).array() for _ in range(blocks)]
			sources = [view for view, _ in rows]
			device_rows = _ResidentRows(sources, row_blocks, transfers, compute) if resident else _DeviceRows(
				sources, row_blocks,
				[leases.enter_context(allocator.cuda_host_workspace(row, row_spec.dtype)).array() for _ in range(2)],
				transfers, compute, uploads,
			)
			downloads = None if reconstruction is not None else _PinnedDownloads([
				leases.enter_context(allocator.cuda_host_workspace(row, row_spec.dtype)).array() for _ in range(2)
			], transfers, compute, worker)
			# Staging tasks, then pending copies, finish before their pinned and device leases end.
			leases.callback(transfers.synchronize)
			leases.callback(uploads.shutdown)
			leases.callback(worker.shutdown)
			# Page-locked staging is outside managed storage and its ledger, so the plan reports it.
			returned = downloads if reconstruction is None else pairs.downloads
			pinned = sum(slot.nbytes for slot in (*device_rows.staging, *returned.staging))
			log.write(stage.name, f"CUDA sinogram span: {len(rows)} rows in {blocks} device block(s) of "
				f"{block_rows} rows, {pinned / 2**30:.2f} GiB page-locked staging"
				f"{', reconstructed on device' if reconstruction is not None else ''}",
				log_level=LOG.INFO)

			def correct(index):
				nonlocal stage
				stage = stages[0]
				if checkpoint is not None:
					checkpoint()
				device = device_rows.take(index)
				row_state = rows[index][1]
				row_state.artifacts = {**row_state.artifacts, **planes}
				for stage in kernels:
					timer.time(positions[id(stage)], stage.run_sinogram, device, row_state)
				return device

			device_rows.prefetch(2)
			if reconstruction is None:
				for index, (host, _row_state) in enumerate(rows):
					downloads.put(correct(index), host)
					device_rows.release(index)
					device_rows.prefetch(2)
				downloads.drain()
				downloaded = downloads.nbytes
			else:
				for start in range(0, pairs.slices, 2):
					count = min(2, pairs.slices - start)
					for index in range(start, start + count):
						correct(index)
						device_rows.prefetch()
					stage = reconstruction
					band = pairs.band(count)

					def gather(band=band, start=start, count=count):
						for slot in range(count):
							band[:, slot] = device_rows.row(start + slot)[:, input_x]
							device_rows.release(start + slot)
						pairs.reconstruct(start, band)

					timer.time(len(stages) - 1, gather)
					device_rows.prefetch(2)
				state = pairs.finish(state)
				downloaded = pairs.downloads.nbytes
			# Rows handed over on the device crossed no bus. The resident rows go back to the pool when the span returns.
			uploaded = 0 if resident else device_rows.nbytes
		if transfer_observer is not None:
			transfer_observer(uploaded, downloaded)
		if timing_observer is not None:
			timing_observer(timer.samples(), timer.shared)
	except BaseException as error:
		if isinstance(state.working_array, CudaBuffer):
			state.working_array.close()
		if failure_observer is not None:
			failure_observer(stage, error)
		raise
	return state


def _device_work_states(state: PipelineState, stage: Stage):
	"""Give the fused stripe kernels device views in the same Y assignments as host execution."""
	columns = stage._window(state).internal.axis_slice("X")
	for work_range in _work_ranges(state, "Y", stage=stage):
		row_state = copy(state)
		row_state.work_range = work_range
		index = state.layout.point_index(Y=work_range.start.Y, X=columns)
		yield state.working_array[index], row_state


# Device bytes for one batch of CUDA projection planes, at an estimated 64
# bytes per read-canvas sample: raw and work planes, two staging slots of
# each, and the kernels' temporaries (normalization blends in float64). A
# batch takes at most this cap and half of ``_device_budget()``, which leaves
# the other half to artifacts, cuFFT plans and pool fragmentation. CUDA
# Paganin transforms a fixed number of planes at a time
# (``phase._CUDA_FFT_PLANES``), so its plans do not grow with the batch.
_CUDA_BATCH_BYTES = 2 << 30
_CUDA_SAMPLE_BYTES = 64


def _projection_batches(indices: Iterable[int], size: int) -> Iterator[tuple[int, int]]:
	"""Group ascending buffer positions into runs of at most ``size`` consecutive ones."""

	start = stop = None
	for index in indices:
		if start is not None and (index != stop or stop - start == size):
			yield start, stop
			start = None
		if start is None:
			start = index
		stop = index + 1
	if start is not None:
		yield start, stop


def _stream_cuda_projections(
	state: PipelineState, source: np.ndarray, target: np.ndarray, reads: TomoWindow, returns: TomoWindow, *,
	process: Callable, checkpoint=None, resident: CudaBuffer | None = None,
) -> tuple[int, int]:
	"""Process the assigned projections on device in batches; return transferred bytes.

	``source`` and ``target`` are host arrays in the state's layout; ``target``
	may be ``source``. Each run of consecutive assigned projections uploads its
	``reads`` planes once, in native byte order, from registered shared
	pages or pinned staging on a copy stream. ``process(raw, planes, projections)``
	fills planes in ``target``'s dtype on the current stream; ``projections``
	is ``reads`` over the batch's projections, and ``planes`` is ``raw`` when
	``target`` is ``source``. Only ``returns``, the rows the Stage after the
	span reads, comes down into ``target``, through pinned staging on another
	copy stream, while later batches are processed; the rest of ``target``
	keeps what it held. The host waits for a batch only to reuse its slots,
	two batches later, and for the last two at the end. With ``resident``,
	the destination is a compact working buffer in the input layout and
	no rows come down.

	Device allocations stay on the current stream, whose CuPy pool arena
	later spans and stages reuse. The copy streams are non-blocking, so they
	overlap work on the legacy default stream, and allocate nothing.
	"""
	import cupy
	from lftomo.pipeline.stages.read import _release_raw

	indices = list(state.work_indices("Theta"))
	if not indices:
		return 0, 0
	held = state.source_window.with_pad().int_iter("Theta")
	canvas, region = reads.internal, returns.internal
	budget = min(_CUDA_BATCH_BYTES, _device_budget() // 2)
	size = max(1, min(len(indices), budget // (canvas.shape.extract(Proj).prod() * _CUDA_SAMPLE_BYTES)))
	planes = replace(canvas.shape.extract(ProjOrder), Theta=size)
	written = replace(region.shape.extract(ProjOrder), Theta=size)
	relative = region.rescope(pos=region.pos - canvas.pos)
	selected = slice(None), relative.axis_slice("Y"), relative.axis_slice("X")
	upload = source.dtype.newbyteorder("=")
	dtype = target.dtype
	in_place = target is source
	theta = state.layout.axis_of("Theta")
	source = np.moveaxis(source, theta, 0)[:, canvas.axis_slice("Y"), canvas.axis_slice("X")]
	if resident is None:
		target = np.moveaxis(target, theta, 0)[:, region.axis_slice("Y"), region.axis_slice("X")]
	else:
		target = cupy.moveaxis(resident.array(), theta, 0)
	allocator = state.storage if state.storage is not None else StorageBackend
	compute = cupy.cuda.get_current_stream()
	upstream, downstream = cupy.cuda.Stream(non_blocking=True), cupy.cuda.Stream(non_blocking=True)
	transferred = [0, 0]
	pending = [None, None]
	with ExitStack() as leases:
		raw = [leases.enter_context(allocator.cuda_workspace(planes, upload)).array() for _ in range(2)]
		# A previous pool owner can still be writing either slot on compute.
		# Order both first uploads here. Later batches wait in finish(slot).
		upstream.wait_event(compute.record())
		work = None if in_place else leases.enter_context(allocator.cuda_workspace(planes, dtype)).array()
		down = [] if resident else [leases.enter_context(allocator.cuda_workspace(written, dtype)).array() for _ in range(2)]
		# Only the full native projection canvas can upload its shared bytes
		# directly. Other windows still need packing or byte-order conversion.
		registered = None
		if (not in_place and state.storage is not None and state.layout is ProjOrder
				and source.flags.c_contiguous and source.dtype.isnative
				and source.shape == state.working_array.shape.as_tuple()):
			registered = state.storage._cuda_upload_source(state.working_array)
		if registered is not None:
			source = registered.array()
		staged = [] if registered is not None else [
			leases.enter_context(allocator.cuda_host_workspace(planes, upload)).array() for _ in range(2)
		]
		fetched = [] if resident else [
			leases.enter_context(allocator.cuda_host_workspace(written, dtype)).array() for _ in range(2)
		]

		def finish(slot):
			# The batch's work has ended, so its staging and device slots may be refilled.
			start, stop, done = pending[slot]
			pending[slot] = None
			done.synchronize()
			if not resident:
				target[start:stop] = fetched[slot][:stop - start]
				transferred[1] += fetched[slot][:stop - start].nbytes
			_release_raw(state, Theta.drange(start, stop, 1))

		try:
			for number, (start, stop) in enumerate(_projection_batches(indices, size)):
				slot, count = number % 2, stop - start
				if pending[slot] is not None:
					finish(slot)
				if checkpoint is not None:
					checkpoint()
				batch = source[start:stop]
				if staged:
					np.copyto(staged[slot][:count], batch)
					batch = staged[slot][:count]
				raw[slot][:count].set(batch, stream=upstream)
				transferred[0] += batch.nbytes
				compute.wait_event(upstream.record())
				with compute:
					block = raw[slot][:count]
					result = block if in_place else work[:count]
					process(block, result, reads.rescope(
						pos=Theta(held[start]), shape=Theta(held[stop - 1] + 1 - held[start]),
					))
					if resident:
						target[start:stop] = result[selected]
					else:
						down[slot][:count] = result[selected]
						downstream.wait_event(compute.record())
				if resident:
					pending[slot] = start, stop, compute.record()
					continue
				down[slot][:count].get(stream=downstream, out=fetched[slot][:count], blocking=False)
				pending[slot] = start, stop, downstream.record()
			for slot in sorted(range(2), key=lambda slot: (pending[slot] or (0,))[0]):
				if pending[slot] is not None:
					finish(slot)
		finally:
			for stream in (upstream, compute, downstream):
				stream.synchronize()
	return transferred[0], transferred[1]


def run_cuda_projection_segment(
	state: PipelineState, stages: Sequence[Stage], *, checkpoint=None, _resident: bool = False,
	failure_observer=None, transfer_observer=None, timing_observer=None,
) -> PipelineState:
	"""Process batches of device projections through the planned filter and point stages.

	Each member applies to a ``(K, Y, X)`` block of planes with the same result
	for each plane as alone. A CUDA normalizer at the head fills each block
	from the raw upload with the kernel it binds for the window. Only the rows
	the last member writes, which the Stage after the span reads, come down.
	"""
	if not state.backend.supports_gpu or state.backend.name != "numpy":
		raise TypeError("CUDA projection execution requires a GPU-capable NumPy backend")

	from lftomo.pipeline.validation import _cuda_projection_source

	stage = stages[0]
	resident = None
	try:
		source = stage
		# A planned CUDA normalizer writes its planes from the raw upload.
		normalizing = _cuda_projection_source(source)
		reads = source._window(state, read=not normalizing)

		def plane_index(window, base):
			relative = window.rescope(pos=window.pos - base.pos)
			return relative.axis_slice("Y"), relative.axis_slice("X")

		bound = []
		for member in stages[1:] if normalizing else stages:
			stage = member
			member_reads = member._window(state, read=True).internal
			member_writes = member._window(state).internal
			kernel = member.cuda_kernel(state) if hasattr(member, "cuda_kernel") else None
			bound.append((member, kernel, (slice(None), *plane_index(member_reads, reads.internal)),
				(slice(None), *plane_index(member_writes, member_reads))))

		stage = source
		host = np.asarray(state.working_array)
		# The normalizer's work-dtype output, kernel and completion; other spans work in place.
		target, normalize, finish = source._cuda_source(state) if normalizing else (host, None, None)

		timer = _MemberTimes(len(stages))
		first = 1 if normalizing else 0

		def apply(stage, kernel, planes, selected):
			# The planner admits only point operations without a kernel.
			result = kernel(planes) if kernel is not None else stage.run_projection(planes, state)
			planes[selected] = result[selected]
			if hasattr(kernel, "observe"):
				kernel.observe(planes[selected])

		def process(raw, block, projections):
			"""Fill a ``(K, Y, X)`` block of the source's planes and apply the bound members to it."""
			nonlocal stage
			if normalize is not None:
				timer.time(0, normalize, raw, block, projections)
			for position, (stage, kernel, read_index, selected) in enumerate(bound, start=first):
				timer.time(position, apply, stage, kernel, block[read_index], selected)
			stage = source

		# The rows the Stage after the span reads: those its last member writes.
		returns = stages[-1]._window(state)
		# Keep the returned region live before sizing the transient batches.
		if _resident:
			allocator = state.storage if state.storage is not None else StorageBackend
			resident = allocator._cuda_buffer(returns.internal.shape.to(state.layout), target.dtype)
		with timer:
			uploaded, downloaded = _stream_cuda_projections(
				state, host, target, reads, returns, process=process, checkpoint=checkpoint, resident=resident,
			)
		if finish is not None:
			state = finish()
		# Summarize device results before passing the rows to the next span.
		for stage, kernel, _, _ in bound:
			if hasattr(kernel, "finish"):
				kernel.finish(state)
		if resident is not None:
			# The compact buffer begins at the first returned sample. Preserve
			# scan coordinates and discard only the padding already consumed.
			state = _publish_output(state, resident)
			zero = returns.pad_before.make_with(0)
			state.source_window = replace(returns, pad_before=zero, pad_after=zero)
		if transfer_observer is not None:
			transfer_observer(uploaded, downloaded)
		if timing_observer is not None:
			timing_observer(timer.samples(), timer.shared)
	except BaseException as error:
		if resident is not None:
			resident.close()
		if failure_observer is not None:
			failure_observer(stage, error)
		raise
	return state


def run_projection_stage(stage: Stage, state: PipelineState) -> PipelineState:
	"""Own declared work for direct serial projection execution."""

	requests = _prepare_bounded_work(state, (stage,), "Theta")
	try:
		stage.prepare_projections(state)
		return stage.finish_projections(_run_projection_views(stage, state))
	finally:
		_release_bounded_work(state, requests)


def _run_projection_views(stage: Stage, state: PipelineState) -> PipelineState:
	"""Run a projection kernel on views derived from the assigned range."""

	if state.backend.name != "numpy":
		raise TypeError(f"{stage.name} currently requires the NumPy backend")
	if np.asarray(state.working_array).ndim != 3:
		raise ValueError(f"{stage.name} expects a three-dimensional tomography array")
	writes = stage._window(state)
	reads = stage._window(state, read=True)
	selected = writes.internal.rescope(pos=writes.internal.pos - reads.internal.pos)
	for held, projection_state in _work_states(state, "Theta", stage=stage):
		image = held[reads.internal.axis_slice("Y"), reads.internal.axis_slice("X")]
		envelope = projection_state.artifacts.get("phase_envelope")
		if isinstance(envelope, TypedBuffer):
			projection_state.artifacts["phase_envelope"] = envelope[projection_state.layout.point_index(
				Y=reads.internal.axis_slice("Y"), X=reads.internal.axis_slice("X"),
			)]
		result = stage.run_projection(image, projection_state)
		if result is not None and result is not image:
			index = selected.axis_slice("Y"), selected.axis_slice("X")
			image[index] = result[index]
	return state


def _run_step_kernel(handle, kernel, payload, work_range):
	return kernel(_worker_state(handle, payload, work_range))


def _step_state(state, stage, step, requests):
	"""Scope working and scratch views to exactly the context this step can read."""
	reads = _stage_window(state, step.contract, read=True)
	writes = _stage_window(state, step.contract)
	working = state.working_array[_buffer_index(reads, state.layout)]
	artifacts = dict(state.artifacts)
	scratch = _within(reads, stage._window(state, read=True))
	for request in requests:
		key = request.artifact_key
		handle = artifacts.pop(key)
		if key in step.reads or key in step.writes:
			artifacts[key] = handle[_buffer_index(scratch, type(handle.shape))]
	return replace(state, working_array=working, source_window=_within(writes, reads), artifacts=artifacts)


def _run_stage_steps(stage: MultiStepStage, state: PipelineState) -> PipelineState:
	"""Dispatch one barrier per declared operation, in memory or in a directional segment."""
	requests = _prepare_bounded_work(state, (stage,))
	try:
		if stage._load_work is not None:
			stage._load_work(state)
		partials = {} if stage._partials is None else stage._partials
		executor = state.executor or getattr(state.storage, "pipeline_executor", None)
		for index in stage._indices:
			step = stage._steps[index]
			started = time.perf_counter()
			task = _step_state(state, stage, step, requests)
			working = task.working_array
			payload = _payload(task)
			axis = step.contract.required_window_axis
			work = _work_ranges(task, axis, stage=stage)
			args = ((working, step.kernel, payload, assignment) for assignment in work)
			if executor is not None and isinstance(working, ManagedBuffer):
				results = executor.submit_all(_run_step_kernel, args)
			else:
				results = (_run_step_kernel(*arg) for arg in args)
			for result in results:
				for reduction in step.reductions:
					key = index, reduction.artifact_key
					value = result[reduction.artifact_key]
					partials[key] = reduction.combine(partials[key], value) if key in partials else value
			if "timings" in state.artifacts:
				state.artifacts["timings"].append({
					"step": stage.name, "stage_step": step.name, "stage_step_index": index,
					"wall_seconds": round(time.perf_counter() - started, 3),
				})
		if stage._save_work is not None:
			stage._save_work(state)
		if stage._partials is None:
			stage._finalize(partials, state.artifacts)
		return state
	finally:
		_release_bounded_work(state, requests)


def run_material_retrieval_kernel(source, baseline, payload, stage, work_range, denominator):
	"""Retrieve assigned projections into a coordinator-owned baseline plane."""
	for projection in work_range.get_iter(IntIter):
		index = type(source.shape).point_index(Theta=projection)
		stage.retrieve(
			buffer_view(source)[index], buffer_view(baseline)[index],
			payload.scan, buffer_view(denominator),
		)


def run_material_classification_kernel(current, psi, synthesis, previous, payload,
		stage, work_range, angles_deg, iteration):
	"""Classify assigned rows and synthesize their material line integrals."""
	changes = 0
	for row in work_range.get_iter(IntIter):
		index = type(current.shape).point_index(Y=row)
		changes += stage.classify_row(
			buffer_view(current)[index], buffer_view(psi)[index], buffer_view(synthesis)[index],
			None if previous is None else buffer_view(previous)[ReconOrder.point_index(Y=row)],
			angles_deg, payload.scan, iteration,
		)
	return changes


def run_material_correction_kernel(psi, synthesis, correction, payload, stage, work_range, denominator):
	"""Apply assigned transverse filters using the run-owned executor."""
	for projection in work_range.get_iter(IntIter):
		index = type(psi.shape).point_index(Theta=projection)
		stage.correct(
			buffer_view(psi)[index], buffer_view(synthesis)[index], buffer_view(correction)[index],
			payload.scan, buffer_view(denominator),
		)


def run_multimaterial_stage(stage: Stage, state: PipelineState) -> PipelineState:
	"""Coordinate the composite loop using explicit ranges and managed scratch.

	Read-only configuration, acquisition angles, and reopenable buffers cross IPC.
	All reusable arrays belong to the run storage and are retired even if a
	classification fails. Direct NumPy callers execute the same kernels serially.
	"""
	if state.backend.name != "numpy" or state.layout not in (ProjOrder, SinoOrder):
		raise TypeError("phase.multimaterial requires NumPy tomography data")
	if not np.issubdtype(state.working_array.dtype, np.floating):
		raise TypeError("phase.multimaterial requires floating-point transmission")
	writes = stage._window(state)
	reads = stage._window(state, read=True)
	source = state.working_array[state.layout.point_index(
		Y=reads.internal.axis_slice("Y"), X=reads.internal.axis_slice("X"),
	)]
	angles = np.rad2deg(state.dataset.angles[state.source_window.axis_slice("Theta")])
	if len(angles) != state.working_array.shape.Theta:
		raise ValueError("phase.multimaterial projection count disagrees with source angles")
	denominator = stage._prepare_filter(state)
	executor = state.executor or getattr(state.storage, "pipeline_executor", None)
	parallel = (
		executor is not None and state.storage is not None
		and isinstance(state.working_array, ManagedBuffer)
	)
	payload = _payload(state)

	def dispatch(kernel, arguments):
		return executor.submit_all(kernel, arguments) if parallel else [kernel(*args) for args in arguments]

	requests = _prepare_bounded_work(state, (stage,))
	work = state.artifacts
	row_tasks = copy(state)
	row_tasks.work_range = Y.drange(0, reads.frange.length.Y, 1)

	try:
		dispatch(run_material_retrieval_kernel, (
			(
				source, work["_multimaterial_baseline"], payload, stage, work_range, denominator,
			)
			for work_range in _work_ranges(state, "Theta")
		))
		norms, changes = [], []
		for iteration in range(stage.params.n_iter + 1):
			np.subtract(
				buffer_view(work["_multimaterial_baseline"]), buffer_view(work["_multimaterial_correction"]),
				out=buffer_view(work["_multimaterial_current"]), casting="unsafe",
			)
			counts = dispatch(run_material_classification_kernel, (
				(
					work["_multimaterial_current"], work["_multimaterial_psi"],
					work["_multimaterial_synthesis"], work.get("_multimaterial_previous_labels"),
					payload, stage, work_range, angles, iteration,
				)
				for work_range in _work_ranges(row_tasks, "Y")
			))
			if iteration == stage.params.n_iter:
				break
			dispatch(run_material_correction_kernel, (
				(
					work["_multimaterial_psi"], work["_multimaterial_synthesis"],
					work["_multimaterial_correction"], payload, stage, work_range, denominator,
				)
				for work_range in _work_ranges(state, "Theta")
			))
			# Reuse the synthesized-phase plane after its last consumer this pass.
			np.square(buffer_view(work["_multimaterial_correction"]), out=buffer_view(work["_multimaterial_psi"]))
			norms.append(float(np.sqrt(buffer_view(work["_multimaterial_psi"]).mean())))
			if iteration:
				changes.append(float(sum(counts) / work["_multimaterial_previous_labels"].shape.prod()))
		selected = writes.internal.rescope(pos=writes.internal.pos - reads.internal.pos)
		index = state.layout.point_index(
			Y=selected.axis_slice("Y"), X=selected.axis_slice("X"),
		)
		buffer_view(source)[index] = buffer_view(work["_multimaterial_current"])[index]
		state.artifacts["correction_norms"] = norms
		state.artifacts["label_change"] = changes
		return state
	finally:
		_release_bounded_work(state, requests)


def run_projection_kernel(
	handle: ManagedBuffer,
	stage: Stage,
	payload: _WorkerState,
	work_range: DataRange,
) -> dict[str, Any]:
	"""Module-level adapter that mutates only the assigned shared projections."""

	state = _worker_state(handle, payload, work_range)
	before = set(state.artifacts)
	_limit_worker_cpu_threads(stage)
	# ProjectionStage preparation and completion belong to the coordinator;
	# workers only apply their assigned numerical kernels to the held buffer.
	from lftomo.pipeline.stages.normalize import _NormalizeStage

	if isinstance(stage, ProjectionStage):
		result = _run_projection_views(stage, state)
	elif isinstance(stage, _NormalizeStage):
		result = stage._normalize(state)
	else:
		result = stage.run(state)
	return {
		key: value for key, value in result.artifacts.items()
		if key not in before and not isinstance(value, ManagedBuffer)
	}


def run_sinogram_chain_kernel(
	handle: ManagedBuffer,
	stages: tuple[Stage, ...],
	payload: _WorkerState,
	work_range: DataRange,
	collect_timings: bool = False,
	work_keys: tuple[str, ...] = (),
) -> tuple[float, ...]:
	"""Process assigned rows through a complete bounded Stage chain."""

	state = _worker_state(handle, payload, work_range)
	timings = [0.0] * len(stages) if collect_timings else []
	for working, row_state in _work_states(state, "Y", stage=stages[0], work_keys=work_keys):
		for index, stage in enumerate(stages):
			if row_state.work_range.start.Y not in stage._write_rows(row_state):
				continue
			_limit_worker_cpu_threads(stage)
			started = time.perf_counter() if collect_timings else None
			result = stage.run_sinogram(working, row_state)
			if started is not None:
				timings[index] += time.perf_counter() - started
			if result is not None and result is not working:
				working[...] = result
	return tuple(timings)


def _prepare_bounded_work(
	state: PipelineState, stages: Sequence[Stage], axis: str | None = None,
) -> tuple[BoundedWorkRequest, ...]:
	"""Allocate and initialize Stage-declared work once for the complete segment.

	Requests required for serial fallback use the same
	allocation boundary even without managed dispatch. A mixed-axis composite has
	no single dispatched axis to validate against every requested layout.
	"""

	input_spec = stages[0]._input(state)._work(read=axis != "Y")
	requests = collect_bounded_work(stages, input_spec)
	managed = isinstance(state.working_array, ManagedBuffer) and state.storage is not None
	if not managed and not isinstance(stages[0], MultiStepStage):
		requests = tuple(request for request in requests if request.required_for_fallback)
	if any(request.artifact_key in state.artifacts for request in requests):
		raise ValueError("bounded work artifacts are private to one segment")
	if axis is not None and any(
		axis in request.buffer_spec.shape.names and getattr(request.buffer_spec.shape, axis) != getattr(input_spec.shape, axis)
		for request in requests if not request.per_worker
	):
		raise ValueError(f"bounded work must preserve the dispatched {axis} extent")
	slots = _worker_slots(state) if managed else 1
	allocated: list[BoundedWorkRequest] = []
	try:
		for request in requests:
			physical = request._for_dispatch(axis, slots)
			buffer, values = _allocate_buffer(
				state, physical.buffer_spec, role=physical.role, reuse_from=physical._reuse_from,
			)
			state.artifacts[request.artifact_key] = buffer
			if request.per_worker:
				state.artifacts[_PER_WORKER_WORK] = {
					**state.artifacts.get(_PER_WORKER_WORK, {}), request.artifact_key: axis,
				}
			allocated.append(request)
			if request.fill_value is not None:
				values.fill(request.fill_value)
	except BaseException:
		_release_bounded_work(state, tuple(allocated))
		raise
	if requests and state.storage is not None:
		state.artifacts.setdefault("bounded_work_allocations", []).append({
			**_bounded_work_report(state, requests, axis),
			"units": getattr(input_spec.shape, axis) if axis is not None else None,
		})
	return requests


def _worker_slots(state: PipelineState) -> int:
	"""Return the per-worker work slots a managed segment's executor can use."""

	executor = state.executor or getattr(state.storage, "pipeline_executor", None)
	return executor.max_workers if executor is not None else 1


def _bounded_work_report(
	state: PipelineState, requests: tuple[BoundedWorkRequest, ...], axis: str | None,
) -> dict[str, Any]:
	"""Report allocated geometry from the buffers fulfilling Stage requests."""

	buffers = []
	for request in requests:
		buffer = state.artifacts[request.artifact_key]
		buffers.append({
			"artifact_key": request.artifact_key,
			"role": request.role,
			"shape": buffer.shape.as_dict(),
			"dtype": buffer.dtype.str,
			"bytes": buffer.shape.nbytes(buffer.dtype),
			"per_worker": request.per_worker,
		})
	return {
		"scope": "window",
		"unit_axis": axis,
		"buffers": buffers,
		"managed_bytes": sum(buffer["bytes"] for buffer in buffers),
		"allocation_count": len(requests),
		"indexing": "buffer_sample_ordinals",
	}


def _release_bounded_work(
	state: PipelineState, requests: tuple[BoundedWorkRequest, ...],
) -> None:
	"""Remove and retire segment work only after all assigned work completes."""

	for request in requests:
		buffer = state.artifacts.pop(request.artifact_key)
		if state.storage is not None and isinstance(buffer, ManagedBuffer):
			state.storage.retire(buffer)
	per_worker = {
		key: axis for key, axis in state.artifacts.pop(_PER_WORKER_WORK, {}).items()
		if key in state.artifacts
	}
	if per_worker:
		state.artifacts[_PER_WORKER_WORK] = per_worker


def write_tiff_slice_kernel(
	handle: ManagedBuffer, path: Any, dtype: np.dtype,
) -> None:
	"""Write one slice from a reopenable handle; no ndarray crosses IPC."""

	from lftomo.pipeline.stages.write import _write_array_slice

	# Keep the sliced handle alive for the full write.  Its ``array`` view does
	# not own the reopened shared-memory mapping and becomes invalid when the
	# temporary handle is finalized.
	values = handle.array()
	_write_array_slice(values[0], path, dtype)


def run_layout_fill_kernel(
	source: ManagedBuffer, target: ManagedBuffer,
) -> None:
	"""Copy one projection between manager-owned layout buffers."""

	target.array()[...] = source.array()


def run_affine_fill_kernel(
	source: ManagedBuffer,
	target: ManagedBuffer,
	stage: Stage,
	payload: _WorkerState,
	work_range: DataRange,
) -> None:
	"""Transform one projection into a manager-owned fused output."""

	_limit_worker_cpu_threads(stage)
	from lftomo.pipeline.stages.geometry import transform_affine_projection

	state = _worker_state(source, payload, work_range)
	source_values = source.array()
	target_values = target.array()
	for projection in work_range.get_iter(IntIter):
		image = source_values[type(source.shape).point_index(Theta=projection)]
		transform_affine_projection(
			stage, image, state, projection,
			target=target_values[type(target.shape).point_index(Theta=projection)],
		)


def run_helical_fill_kernel(
	source: ManagedBuffer,
	target: ManagedBuffer,
	shift_px: int,
	row_start: int,
	row_stop: int,
	crop_valid: bool,
) -> None:
	"""Fill one projection of a manager-owned helical-remap output."""

	source_image = source.array()
	target_image = target.array()
	if crop_valid:
		target_image[:] = source_image[row_start + shift_px:row_stop + shift_px]
		return
	rows = np.arange(row_start, row_stop)
	source_rows = rows + shift_px
	valid = (source_rows >= 0) & (source_rows < source.shape.Y)
	target_image[valid] = source_image[source_rows[valid]]


def _payload(state: PipelineState) -> _WorkerState:
	from lftomo.pipeline.stages.read import _KEPT_ROWS

	scan = state.scan
	recon = state.recon
	dataset = state.dataset
	if getattr(dataset, "source_files", None) is not None:
		# Only the coordinating read Stage uses the source listing. Pickling
		# 10,000 paths costs about 15 ms per task, so workers do without it.
		dataset = replace(dataset, source_files=None, source_page_offset=None)
	if "flat_fields" in scan.metadata:
		metadata = dict(scan.metadata)
		metadata.pop("flat_fields", None)
		scan = scan.model_copy(update={"metadata": metadata})
	if any(config.kind == "phase" and "envelope_m" in config.params for config in recon.pipeline):
		# Replay config is not a second carrier of the already prepared work plane.
		recon = recon.model_copy(update={"pipeline": [
			config.model_copy(update={"params": {
				key: value for key, value in config.params.items() if key != "envelope_m"
			}}) if config.kind == "phase" else config for config in recon.pipeline
		]})
	return _WorkerState(
		scan=scan,
		recon=recon,
		# The retention pin and release callback belong to the coordinator.
		artifacts={k: v for k, v in state.artifacts.items() if k != _KEPT_ROWS},
		backend=state.backend,
		dataset=dataset,
		source_window=state.source_window,
		domain=state.domain,
	)


class PipelineExecutor:
	"""Persistent, recoverable process pool owned by one Pipeline run."""

	def __init__(self, max_workers: int, *, timeout_seconds: float | None = None,
			context: str = "spawn"):
		if max_workers < 1:
			raise ValueError("pipeline executor workers must be positive")
		if timeout_seconds is not None and timeout_seconds <= 0:
			raise ValueError("pipeline worker timeout must be positive")
		self.max_workers = max_workers
		self.timeout_seconds = timeout_seconds
		self.context_name = context
		self._pool: ProcessPoolExecutor | None = None
		self._lock = threading.Lock()

	def _ensure_pool(self) -> ProcessPoolExecutor:
		with self._lock:
			if self._pool is None:
				available_cpus = (
					getattr(os, "process_cpu_count", os.cpu_count)()
					or os.cpu_count() or 1
				)
				context = multiprocessing.get_context(self.context_name)
				self._pool = ProcessPoolExecutor(
					max_workers=self.max_workers,
					mp_context=context,
					initializer=_worker_initializer,
					initargs=(
						max(1, available_cpus // self.max_workers),
						context.Value("i", 0), self.max_workers,
					),
				)
			return self._pool

	def _kill_pool(self) -> None:
		with self._lock:
			pool, self._pool = self._pool, None
		if pool is None:
			return
		# ProcessPoolExecutor has no public immediate worker-termination API on
		# every supported Python version.  Inspecting ``_processes`` is confined
		# to this compatibility boundary and covered by timeout/recovery tests.
		processes = tuple(getattr(pool, "_processes", {}).values())
		for process in processes:
			if process.pid is None:
				continue
			try:
				if hasattr(os, "killpg"):
					os.killpg(process.pid, signal.SIGKILL)
			except ProcessLookupError:
				pass
			# A worker may be unable to create its own process group (notably
			# under some spawn/forkserver supervisors).  Always target the PID
			# as well so timeout recovery never depends on ``setsid`` succeeding.
			if process.is_alive():
				try:
					process.kill()
				except ProcessLookupError:
					pass
		pool.shutdown(wait=False, cancel_futures=True)
		for process in processes:
			process.join(timeout=2)

	def close(self) -> None:
		with self._lock:
			pool, self._pool = self._pool, None
		if pool is not None:
			pool.shutdown(wait=True, cancel_futures=True)

	def submit_all(self, function: Callable, arguments: Iterable[tuple]) -> list[Any]:
		return self._collect(self._submit(function, arguments))

	def _submit(self, function: Callable, arguments: Iterable[tuple]) -> list[Future]:
		"""Queue tasks without waiting for them; ``_collect`` waits, ``_abandon`` cancels."""

		futures = []
		try:
			pool = self._ensure_pool()
			for args in arguments:
				futures.append(pool.submit(function, *args))
		except BaseException as error:
			self._stop(futures, error)
			raise
		return futures

	def _collect(self, futures: Sequence[Future]) -> list[Any]:
		"""Return the results of submitted tasks in order, with the Stage deadline.

		Each task's deadline runs while the coordinator waits for it. A task that
		raises ``TimeoutError`` itself, as an I/O timeout does, fails with that
		error; only a task still running at its deadline is a worker timeout.
		"""

		results = []
		try:
			for future in futures:
				if not wait((future,), timeout=self.timeout_seconds).done:
					break
				results.append(future.result())
			else:
				return results
		except BaseException as error:
			self._stop(futures, error)
			raise
		self._kill_pool()
		raise WorkerTimeoutError(f"pipeline worker exceeded {self.timeout_seconds} seconds")

	def _stop(self, futures: Sequence[Future], error: BaseException) -> None:
		if isinstance(error, BrokenProcessPool):
			self._kill_pool()
			return
		# A completed deterministic kernel error does not poison the worker.
		# If sibling tasks remain live, terminate the pool so they cannot mutate
		# shared buffers after the parent has observed failure.
		for future in futures:
			future.cancel()
		if any(not future.done() for future in futures):
			self._kill_pool()

	def _abandon(self, futures: Sequence[Future]) -> None:
		"""Cancel queued tasks and wait for running ones, ignoring their outcome.

		The caller is already failing, and the tasks' buffers outlive this wait.
		"""

		for future in futures:
			future.cancel()
		try:
			_, running = wait(futures, timeout=self.timeout_seconds)
		except BaseException:
			self._kill_pool()
			raise
		if running:
			self._kill_pool()

	def run_projection_stage(self, state: PipelineState, stage: Stage) -> PipelineState:
		"""Dispatch assigned projections while retaining parent-owned handoff."""

		if not isinstance(state.working_array, ManagedBuffer):
			return stage.run(state)
		from lftomo.pipeline.stages import dispatch_for_stage

		spec = dispatch_for_stage(stage)
		if spec.kind is not DispatchKind.PROCESS or not spec.per_projection:
			return stage.run(state)

		from lftomo.pipeline.stages.normalize import _NormalizeStage

		if state.layout not in (ProjOrder, SinoOrder):
			return stage.run(state)
		if isinstance(stage, _NormalizeStage):
			return stage._run(state, self)
		requests = _prepare_bounded_work(state, (stage,), "Theta")
		try:
			if isinstance(stage, ProjectionStage):
				stage.prepare_projections(state)
			for artifacts in self._dispatch_projections(state, stage):
				state.artifacts.update(artifacts)
			return stage.finish_projections(state) if isinstance(stage, ProjectionStage) else state
		finally:
			_release_bounded_work(state, requests)

	def _dispatch_projections(self, state, stage):
		if "phase_envelope" in state.artifacts and hasattr(stage.params, "envelope_m"):
			stage = copy(stage)
			stage.params = stage.params.model_copy(update={"envelope_m": None})
		return self.submit_all(run_projection_kernel, (
			(state.working_array, stage, _payload(state), work_range)
			for work_range in _work_ranges(state, "Theta")
		))

	def run_out_of_place_stage(self, state: PipelineState, stage: Stage) -> PipelineState:
		"""Fill a shape/layout-changing output through shared-buffer handles."""

		if not isinstance(state.working_array, ManagedBuffer):
			return stage.run(state)
		input_spec = stage._input(state)
		request = stage.output_request(input_spec)
		if request is None:
			if not stage.contract.mutates_input or state.layout not in (ProjOrder, SinoOrder):
				return stage.run(state)
			self.submit_all(run_projection_kernel, (
				(state.working_array, stage, _payload(state), work_range)
				for work_range in _work_ranges(state, "Theta")
			))
			return state
		output, _ = allocate_output(state, request)
		artifacts = stage._fill_output(state, output, self, input_spec)
		result = commit_output(state, output, request)
		result.source_window = stage.output_window(state.source_window)
		result.artifacts.update(artifacts)
		return result

	def run_stage(self, state: PipelineState, stage: Stage) -> PipelineState:
		"""Apply registry dispatch and an explicit nested-core budget."""

		from lftomo.pipeline.stages import dispatch_for_stage

		spec = dispatch_for_stage(stage)
		if spec.kernel == "manager_owned_parallel_fill":
			return self.run_out_of_place_stage(state, stage)
		if spec.kind is not DispatchKind.ENGINE:
			return self.run_projection_stage(state, stage)
		budget = stage.contract.resources.preferred_cpus or self.max_workers
		original_params = stage.params
		original_contract = stage.contract
		if "ncore" in type(original_params).model_fields:
			stage.params = original_params.model_copy(update={
				"ncore": min(self.max_workers, original_params.ncore or budget),
			})
			stage.contract = replace(
				type(stage).contract_for(stage.params), required_pad=original_contract.required_pad,
			)
		try:
			return stage.run(state)
		finally:
			stage.params = original_params
			stage.contract = original_contract


def run_bounded_sinogram_segment(
	state: PipelineState,
	stages: Sequence[Stage],
	*,
	max_workers: int = 1,
	failure_observer: Callable[[Stage, BaseException], None] | None = None,
	timing_observer: Callable[[tuple[tuple[float, ...], ...]], None] | None = None,
	checkpoint: Callable[[], None] | None = None,
	executor: PipelineExecutor | None = None,
) -> PipelineState:
	"""Dispatch each bounded row once for an entire fused Stage chain."""

	if state.backend.name != "numpy":
		raise TypeError("bounded sinogram segments currently require the NumPy backend")
	if state.layout not in (ProjOrder, SinoOrder):
		raise ValueError("bounded sinogram execution requires tomography layout input")
	if max_workers < 1:
		raise ValueError("bounded sinogram workers must be positive")
	data = np.asarray(state.working_array)
	if data.ndim != 3:
		raise ValueError("bounded sinogram execution expects a three-dimensional array")
	for stage in stages:
		if not callable(getattr(stage, "run_sinogram", None)):
			raise TypeError(f"{stage.name} declares bounded views but has no run_sinogram kernel")
	# The ndarray sinogram path retains its numerical fallback without imposing
	# managed-work dtype/capacity requirements on that path.
	requests = (
		_prepare_bounded_work(state, stages, "Y")
		if isinstance(state.working_array, ManagedBuffer) and state.storage is not None else ()
	)
	# Per-worker work is indexed by the worker's slot, not the assigned row.
	work_keys = tuple(request.artifact_key for request in requests if not request.per_worker)
	member_samples: list[list[float]] = [[] for _stage in stages]
	try:
		if isinstance(state.working_array, ManagedBuffer) and executor is not None:
			if checkpoint is not None:
				checkpoint()
			try:
				rows = executor.submit_all(run_sinogram_chain_kernel, (
					(
						state.working_array, tuple(stages), _payload(state), work_range,
						timing_observer is not None, work_keys,
					)
					for work_range in _work_ranges(state, "Y", stage=stages[0])
				))
			except BaseException as error:
				if failure_observer is not None:
					failure_observer(stages[0], error)
				raise
			if timing_observer is not None:
				for row in rows:
					if len(row) != len(stages):
						raise RuntimeError("bounded worker returned incomplete member timing data")
					for member_index, elapsed in enumerate(row):
						member_samples[member_index].append(elapsed)
		else:
			# ndarray-only hermetic execution is deliberately serial.
			for working, row_state in _work_states(state, "Y", stage=stages[0], work_keys=work_keys):
				for member_index, stage in enumerate(stages):
					if row_state.work_range.start.Y not in stage._write_rows(row_state):
						continue
					if checkpoint is not None:
						checkpoint()
					started = time.perf_counter() if timing_observer is not None else None
					result = stage.run_sinogram(working, row_state)
					if started is not None:
						member_samples[member_index].append(time.perf_counter() - started)
					if result is not None and result is not working:
						working[...] = result
	finally:
		_release_bounded_work(state, requests)
	if timing_observer is not None:
		timing_observer(tuple(tuple(samples) for samples in member_samples))
	return state
