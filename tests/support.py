"""Setup helpers shared by test modules.

Test modules import these instead of importing private helpers from one another.
"""

from dataclasses import replace
import json
from pathlib import Path
import re
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from lftomo.config import Recon, Scan, StageConfig
from lftomo.pipeline import DataDomain, LocalArray, PipelineState
from lftomo.pipeline.stages import create_stage
from lftomo.util.shapes import ProjOrder, SinoOrder
from tests.sample_data import attach_source_geometry, synthetic_scan


def streaming_scan(rows=12, columns=8, theta=4):
	return synthetic_scan(theta, rows=rows, columns=columns, ssd_cm=10)


def phase_chain_scan():
	return synthetic_scan(3, pixel_size_um=1.0, ssd_cm=10.0)


def dispatch_scan(theta=6, rows=2, columns=8):
	return synthetic_scan(
		theta, rows=rows, columns=columns, ssd_cm=10,
		metadata={"flat_fields": np.stack([
			np.full((rows, columns), 20, np.float32),
			np.full((rows, columns), 40, np.float32),
			np.zeros((rows, columns), np.float32),
			np.zeros((rows, columns), np.float32),
		])},
	)


def dispatch_recon(output_path=None):
	return Recon(
		pipeline=[StageConfig(kind="test")], output_path=output_path,
		process_workers=2,
	)


def stripe_chain_scan(theta: int, rows: int = 6, columns: int = 32) -> Scan:
	return synthetic_scan(theta, rows=rows, columns=columns)


def stripe_chain_state(array: np.ndarray, layout: type, **geometry) -> PipelineState:
	theta = array.shape[0] if layout is ProjOrder else array.shape[1]
	rows = array.shape[1] if layout is ProjOrder else array.shape[0]
	return attach_source_geometry(
		working_array=LocalArray(array, layout(*array.shape)),
		scan=stripe_chain_scan(theta, rows, array.shape[2]),
		recon=Recon(pipeline=[StageConfig(kind="test")]),
		domain=DataDomain.ATTENUATION,
		**geometry,
	)


def geometry_state(array, config, layout=SinoOrder):
	shape = layout(*array.shape)
	return attach_source_geometry(
		working_array=LocalArray(array, shape),
		scan=synthetic_scan(shape.Theta),
		recon=Recon(pipeline=[config]),
	)


def prefer_theta(monkeypatch, stage_type):
	contract_for = stage_type.contract_for.__func__
	monkeypatch.setattr(stage_type, "contract_for", classmethod(
		lambda cls, params: replace(contract_for(cls, params), preferred_window_axis="Theta"),
	))


def write_yaml(path: Path, value):
	path.write_text(yaml.safe_dump(value, sort_keys=False), encoding="utf-8")


def time_lines(output):
	"""(step, statement) of each operator TIME line written by the canonical Logger."""

	return [
		(fields[1].strip(), json.loads(fields[6]))
		for fields in (line.split("|", 6) for line in output.splitlines())
		if len(fields) == 7 and fields[0].strip() == "TIME"
	]


def vo_gridrec_stages(vo=("cuda", "cuda", "cuda"), recon="gridrec_cuda", **recon_params):
	dead, large, sort = vo
	recon_params = {"circle_mask": False, "lateral_pad": 9, **recon_params}
	if recon == "gridrec":
		recon_params = {"circle_mask": False, "ncore": 1}
	return [create_stage(config) for config in (
		StageConfig(kind="stripe", algorithm="vo_dead", params={"size": 5, "device": dead}),
		StageConfig(kind="stripe", algorithm="vo_large", params={"size": 5, "device": large}),
		StageConfig(kind="stripe", algorithm="vo_sort", params={"size": 5, "device": sort}),
		StageConfig(kind="center", algorithm="manual", params={"value_px": 15.25, "tilt": .05}),
		StageConfig(kind="recon", algorithm=recon, params=recon_params),
	)]


def shm_preflight(monkeypatch):
	"""Record each checked peak; set ``room["available"]`` to fake free /dev/shm bytes."""

	import lftomo.runner as runner_module
	import lftomo.util.mem as mem_module

	peaks, room = [], {"available": None}
	monkeypatch.setattr(mem_module, "platform", "linux")
	statvfs = mem_module.os.statvfs

	def space(path):
		if path != "/dev/shm" or room["available"] is None:
			return statvfs(path)
		return SimpleNamespace(f_bavail=room["available"], f_frsize=1)
	monkeypatch.setattr(mem_module.os, "statvfs", space)
	check_capacity = runner_module.SharedNPManager.check_capacity

	def record_capacity(peak):
		peaks.append(peak)
		check_capacity(peak)

	monkeypatch.setattr(runner_module.SharedNPManager, "check_capacity", staticmethod(record_capacity))
	return peaks, room


def peak_parts(message):
	"""Byte counts that a shared-memory error names as parts of its peak."""

	patterns = {
		"planned": "of planned shared buffers",
		"overlap": "that overlapping windows keep live",
		"intermediate": "of intermediate files",
		"retained": "of them retained by earlier candidates",
	}
	return {
		key: int(match.group(1)) for key, pattern in patterns.items()
		if (match := re.search(rf"(\d+) bytes \([\d.]+ MiB\) {pattern}", message))
	}


def cuda_gridrec_engine():
	cp = pytest.importorskip("cupy")
	engine = pytest.importorskip("gridrec_gpu")
	if int(cp.cuda.Device().compute_capability) < 75:
		pytest.skip("repeatable tensor Gridrec requires sm_75 or newer")
	return engine
