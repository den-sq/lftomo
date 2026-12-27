"""Regression checks for initial CUDA uploads into recycled device storage."""

from contextlib import ExitStack

import numpy as np
import pytest

from lftomo.pipeline import execution
from lftomo.storage import StorageBackend
from lftomo.util.shapes import ProjOrder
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
