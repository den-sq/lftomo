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
from scipy.ndimage import affine_transform, gaussian_filter
import yaml

from lftomo.calibration import BeamBandShiftModel, CalibrationBuildSession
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


def band_shift_fixture(tmp_path, *, stretch=True, residual=True, acquisition_indices=None, height=64, post=False):
	count, width = 7, 48
	y, x = np.indices((height, width))
	dark = (8 + 0.02 * x).astype(np.float32)
	white = (dark + 1000 * (1 + 0.15 * np.sin(y / 3) + 0.025 * np.cos(x / 5))).astype(np.float32)
	schedule = np.column_stack((np.linspace(-3, 9, count), np.linspace(1, 0.96, count) if stretch else np.ones(count)))
	change = (0.025 * np.sin(y / 9) * np.cos(x / 31)).astype(np.float32)
	model = BeamBandShiftModel(yc=32, dy_end=9, sigma_x=3, residual_component="residual" if residual else None)
	if post:
		# A stationary detector defect must not follow the moving beam texture.
		white[18:20, 20:24] *= 0.7
		model = BeamBandShiftModel.model_validate({**model.model_dump(), "post": {
			"white_component": "post_gain", "dark_component": "post_dark",
			"dy": 9, "magnification": 0.96,
		}})
	# The measured B10 harness smooths only X with nearest edge extension.
	base = gaussian_filter(np.log(np.maximum(white - dark, 1)), (0, model.sigma_x), mode="nearest")
	if post:
		post_dark = dark + 2.4
		post_white = post_dark + 1.08 * (white - dark) * np.exp(affine_transform(
			base, ((1 / 0.96, 0), (0, 1)), offset=(32 + (-32 - 9) / 0.96, 0),
			order=3, mode="nearest") - base)
		post_base = gaussian_filter(np.log(post_white - post_dark), (0, model.sigma_x), mode="nearest")
	transmission = (0.7 + 0.08 * np.sin(y / 7) * np.cos(x / 4)).astype(np.float32)
	projections = []
	for index, (dy, magnification) in enumerate(schedule):
		shifted = affine_transform(base, ((1 / magnification, 0), (0, 1)),
			offset=(model.yc + (-model.yc - dy) / magnification, 0), order=3, mode="nearest")
		ratio = np.exp(shifted - base)
		if residual:
			ratio *= np.exp(np.clip(dy / model.dy_end, 0, model.s_max) * change)
		gain = np.maximum(white - dark, 1) * ratio
		offset_dark = dark
		if post:
			fraction = index / (count - 1)
			post_shifted = affine_transform(post_base, ((0.96 / magnification, 0), (0, 1)),
				offset=(32 + 9 + 0.96 * (-32 - dy) / magnification, 0), order=3, mode="nearest")
			post_gain = (post_white - post_dark) * np.exp(post_shifted - post_base)
			gain = np.exp((1 - fraction) * np.log(gain) + fraction * np.log(post_gain))
			offset_dark = (1 - fraction) * dark + fraction * post_dark
		projections.append(transmission * gain + offset_dark)
	build = CalibrationBuildSession(
		tmp_path / "bundle", calibration_id="band-shift", producer={"package": "test", "version": "1"},
		compatibility={"detector_id": "test", "region": {"height": height, "width": width}},
	)
	for name, values, kind in (("pre_gain", white, "detector_static"), ("pre_dark", dark, "dark"), ("residual", change, "beam_residual")):
		build.write_array_component(name, [values], shape=values.shape, dtype="float32", axes=("Y", "X"),
			kind=kind, coordinate_frame="beam" if kind == "beam_residual" else "detector")
	if post:
		for name, values, kind in (("post_gain", post_white, "detector_static"), ("post_dark", post_dark, "dark")):
			build.write_array_component(name, [values], shape=values.shape, dtype="float32", axes=("Y", "X"),
				kind=kind, coordinate_frame="detector")
	build.write_array_component("beam_schedule", [schedule], shape=schedule.shape, dtype="float64", axes=("Theta", "Parameter"),
		kind="beam_schedule", coordinate_frame="beam",
		time_axis={"kind": "projection_index", "values": acquisition_indices}, band_shift=model)
	ref = build.finalize()
	scan = Scan.model_validate({
		"energy_keV": 20, "pixel_size_um": 1, "ssd_cm": 10,
		"n_projections": count, "degrees_per_fov": 180,
		"detector": {"pixel_size_um": 1, "rows": height, "columns": width, "name": "test"},
		"acquisition": {"n_projections": count, "rotation_end_deg": 180},
		"projections": {"format": "tiff_stack", "path": ".", "pattern": "*.tif"},
	})
	return np.asarray(projections, dtype=np.float32), transmission, scan, ref
