"""Regression checks for initial CUDA uploads into recycled device storage."""

from contextlib import ExitStack

import numpy as np
import pytest

from lftomo.pipeline import execution
from lftomo.storage import StorageBackend
from lftomo.util.shapes import ProjOrder, SinoOrder, YSlice
from tests.fixtures.tier1 import projection_stack
from tests.pipeline.test_stripe_chain_regression import _state


pytestmark = pytest.mark.integration


def _queue_previous_writes(cupy, shape, slots):
	"""Return pool blocks with a last write queued on their allocating stream."""
	# Keep the stream busy long enough for a non-blocking upload to overtake
	# the previous owner's final writes. The test checks data, not timings.
	work = cupy.ones(2 ** 21, dtype=np.float32)
	with ExitStack() as leases:
		previous = [leases.enter_context(StorageBackend.cuda_workspace(shape, np.float32)) for _ in range(slots)]
		addresses = {buffer.array().data.ptr for buffer in previous}
		for _ in range(80):
			work *= 1.01
		for buffer in previous:
			buffer.array().fill(-1)
	return addresses


def test_cuda_projection_upload_waits_for_recycled_slots(monkeypatch):
	cupy = pytest.importorskip("cupy")
	source = projection_stack(size=32, n_projections=4)
	expected = source.copy()
	state = _state(source, ProjOrder)
	window = state.source_window
	shape = ProjOrder(1, window.internal.shape.Y, window.internal.shape.X)
	monkeypatch.setattr(execution, "_CUDA_BATCH_BYTES", shape.prod() * execution._CUDA_SAMPLE_BYTES)
	used = []

	def observe(raw, planes, projections):
		used.append(raw.data.ptr)

	# Warm the pinned slots before queuing work: allocating new pinned memory
	# can synchronize the device and hide the race.
	with ExitStack() as leases:
		for _ in range(4):
			leases.enter_context(StorageBackend.cuda_host_workspace(shape, np.float32))
	with cupy.cuda.using_allocator(cupy.cuda.MemoryPool().malloc):
		# Two raw slots and two download slots come from this pool.
		recycled = _queue_previous_writes(cupy, shape, 4)
		execution._stream_cuda_projections(state, source, source, window, window, process=observe)

	assert len(set(used)) == 2 and set(used) <= recycled
	np.testing.assert_array_equal(source, expected)


def test_cuda_host_rows_wait_for_recycled_blocks():
	cupy = pytest.importorskip("cupy")
	hosts = projection_stack(size=32, n_projections=16)[:, :4].transpose(1, 0, 2)
	shape = SinoOrder(2, *hosts.shape[1:])
	compute = cupy.cuda.get_current_stream()
	transfers = cupy.cuda.Stream(non_blocking=True)
	with ExitStack() as leases, cupy.cuda.using_allocator(cupy.cuda.MemoryPool().malloc):
		staging = [leases.enter_context(StorageBackend.cuda_host_workspace(
			shape.extract(YSlice), hosts.dtype,
		)).array() for _ in range(2)]
		recycled = _queue_previous_writes(cupy, shape, 2)
		blocks = [leases.enter_context(StorageBackend.cuda_workspace(shape, hosts.dtype)).array() for _ in range(2)]
		assert {block.data.ptr for block in blocks} == recycled
		worker = leases.enter_context(execution._staging_worker())
		rows = execution._DeviceRows(hosts, blocks, staging, transfers, compute, worker)
		rows.prefetch(len(hosts))
		actual = np.stack([rows.take(index).get() for index in range(len(hosts))])

	np.testing.assert_array_equal(actual, hosts)
