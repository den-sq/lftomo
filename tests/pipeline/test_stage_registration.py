"""External Stages use the ordinary configuration and execution paths."""

from importlib import import_module
from pathlib import Path
import os
import subprocess
import sys
from unittest.mock import patch

import numpy as np
import pytest
from pydantic import ValidationError

from lftomo.config import Recon, StageConfig
from lftomo.pipeline import (
	DispatchKind, DispatchSpec, PipelineRunContext, ProjectionStage, Stage, StageParams,
)
from lftomo.pipeline.stages import NegativeLogStage, STAGE_REGISTRY, create_stage, register_stage
from lftomo.util.shapes import ProjOrder, Theta
from tests.sample_data import attach_source_geometry
from tests.support import dispatch_recon, dispatch_scan, write_yaml


@pytest.fixture(autouse=True)
def isolated_registry():
	with patch.dict(STAGE_REGISTRY):
		yield


class _Gain(ProjectionStage):
	name = "example.gain"

	class Params(StageParams):
		gain: float

	def run_projection(self, image, state):
		image *= self.params.gain


class _Offset(Stage):
	name = "example.offset"

	def run(self, state):
		np.asarray(state.working_array)[state.work_index()] += 1
		return state


def test_registration_rejects_collisions_and_validates_supplied_parameters():
	with pytest.raises(ValueError, match="stripe.fw"):
		register_stage("stripe.fw", _Gain)
	register_stage(_Gain.name, _Gain)
	with pytest.raises(ValueError, match="example.gain"):
		register_stage(_Gain.name, _Offset)
	with pytest.raises(ValidationError, match="gian"):
		Recon.from_yaml("pipeline: [{kind: example, algorithm: gain, params: {gian: 2}}]")


@pytest.mark.parametrize("stage_type", [NegativeLogStage, ProjectionStage])
def test_new_key_cannot_redispatch_builtins(stage_type):
	with pytest.raises(ValueError, match="built-in"):
		register_stage("example.alias", stage_type, DispatchSpec(DispatchKind.SERIAL, "stage.run"))
	stage = create_stage(StageConfig(kind="phase", algorithm="negative_log"))
	assert stage.dispatch.per_projection


def test_plain_stage_requires_an_unambiguous_dispatch():
	class Offset(Stage):
		name = "example.offset"

		def __init__(self):
			super().__init__()
			self.dispatch = None  # No instance override of the registered default.

		def run(self, state):
			return state

	with pytest.raises(ValueError, match="example.offset.*DispatchSpec"):
		register_stage(Offset.name, Offset)
	serial = DispatchSpec(DispatchKind.SERIAL, "stage.run")
	register_stage(Offset.name, Offset, dispatch=serial)
	with pytest.raises(ValueError, match="example.other.*dispatch"):
		register_stage("example.other", Offset, DispatchSpec(DispatchKind.ENGINE))
	assert create_stage(StageConfig(kind="example", algorithm="offset")).dispatch == serial


@pytest.mark.system
@pytest.mark.parametrize("plain", [False, True])
def test_projection_registration_changes_only_the_assigned_plane(plain):
	if plain:
		register_stage(_Offset.name, _Offset, DispatchSpec(
			DispatchKind.PROCESS, "run_projection_kernel", per_projection=True,
		))
		config = StageConfig(kind="example", algorithm="offset")
	else:
		register_stage(_Gain.name, _Gain)
		config = StageConfig(kind="example", algorithm="gain", params={"gain": 3})
	with PipelineRunContext(max_workers=2) as context:
		buffer = context.storage.allocate(ProjOrder(3, 2, 8), np.float32)
		buffer.array().fill(1)
		state = attach_source_geometry(
			buffer, dispatch_scan(theta=3), dispatch_recon(), work_range=Theta.drange(1, 2, 1),
		)
		context.executor.run_stage(state, create_stage(config))
		expected = np.ones((3, 2, 8), np.float32)
		expected[1] = 2 if plain else 3
		np.testing.assert_array_equal(buffer.array(), expected)


@pytest.mark.system
def test_external_sinogram_runs_from_python_and_cli(tmp_path, directional_scan, monkeypatch):
	from lftomo.runner import run_reconstruction

	(tmp_path / "scale_rows.py").write_text("""
from lftomo.pipeline import SinogramStage, StageParams
from lftomo.pipeline.stages import register_stage

class Scale(SinogramStage):
    name = "example.scale"
    class Params(StageParams):
        gain: float

    def run_sinogram(self, sinogram, state):
        sinogram *= self.params.gain

register_stage(Scale.name, Scale)
""", encoding="utf-8")
	path = tmp_path / "pipeline.yaml"
	pipeline = [
		{"kind": "read", "algorithm": "hdf5_dxchange", "params": {"order": "projection"}},
		{"kind": "normalize", "algorithm": "weighted"},
		{"kind": "phase", "algorithm": "negative_log"},
		{"kind": "recon", "algorithm": "gridrec", "params": {"center": 8, "ncore": 1}},
		{"kind": "write", "algorithm": "npy_volume"},
	]
	write_yaml(path, {"process_workers": 2, "pipeline": pipeline})
	run_reconstruction(path, directional_scan, tmp_path / "original")
	pipeline.insert(3, {"kind": "example", "algorithm": "scale", "params": {"gain": 2}})
	write_yaml(path, {"process_workers": 2, "pipeline": pipeline})
	monkeypatch.syspath_prepend(str(tmp_path))
	monkeypatch.setenv("PYTHONPATH", str(Path(__file__).parents[2]), prepend=os.pathsep)
	subprocess.run([
		sys.executable, "-m", "lftomo.runner", str(path), str(directional_scan),
		"--stage-module", "scale_rows", "--output", "cli",
	], check=True)
	try:
		import_module("scale_rows")
		run_reconstruction(path, directional_scan, tmp_path / "python")
	finally:
		sys.modules.pop("scale_rows", None)
	expected = np.load(tmp_path / "original" / "reconstruction.npy") * 2
	for output in ("cli", "python"):
		np.testing.assert_allclose(np.load(tmp_path / output / "reconstruction.npy"), expected)
