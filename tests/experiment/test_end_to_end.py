from pathlib import Path

import numpy as np
import pytest

from lftomo.config import (
	Acquisition,
	Detector,
	Recon,
	Scan,
	TIFFStackProjections,
)
from lftomo.evaluation import PreviewContract
from lftomo.experiment import (
	CodeIdentity,
	ConfigurationIdentity,
	DatasetIdentity,
	EnvironmentIdentity,
	ExperimentConfig,
	FidelityExperimentRunner,
	FidelityIdentity,
	Tier2Bounds,
	audit_tier2_results,
	build_tier2_plan,
	export_blinded_previews,
	write_tier2_plan,
)
from lftomo.experiment.protocol import Tier2ExperimentPlan
from lftomo.experiment.runner import ExperimentInputs, TrialExecution
from lftomo.experiment.cli import load_experiment_config
from lftomo.experiment.selection import select_candidates
from lftomo.experiment.models import OutputRecord
from lftomo.pipeline import NumpyBackend, Pipeline, PipelineState
from lftomo.pipeline.domains import DataDomain
from lftomo.pipeline.stages import create_stage
from lftomo.storage import LocalArray
from lftomo.util.shapes import ProjOrder

from lftomo.util.window import TomoWindow


HASHES = [f"{index:064x}" for index in range(1, 10)]


from tests.sample_data import attach_source_geometry


def experiment_config():
	return ExperimentConfig.model_validate({
		"name": "hermetic-known-winner",
		"candidate_space": {
			"pipeline": [
				{
					"id": "stripe-sort", "kind": "stripe", "algorithm": "vo_sort",
					"params": {"size": 3},
				},
				{
					"id": "stripe-large", "kind": "stripe", "algorithm": "vo_large",
					"params": {"size": 3, "snr": 2.5, "drop_ratio": 0.1},
				},
				{
					"id": "phase-filter", "kind": "phase", "algorithm": "paganin_filter",
					"sweep": {
						"kind": "list", "params": {"alpha": [0.02, 0.05, 0.1]},
					},
				},
				{
					"id": "negative-log", "kind": "phase", "algorithm": "negative_log",
					"params": {"epsilon": 1e-6},
				},
			],
		},
		"sampler": {"name": "exhaustive", "seed": 17},
		"resources": {
			"max_concurrency": 2, "memory_gb": 2, "max_output_bytes": 2000000,
		},
		"metrics": [{
			"id": "nrmse", "metric": "reference.nrmse",
			"protocol_version": "1", "direction": "minimize", "units": "ratio",
		}],
		"objectives": [{"metric_id": "nrmse"}],
		"windows": [
			{"id": "top", "role": "tuning", "y_start": 0, "y_stop": 1},
			{"id": "middle", "role": "tuning", "y_start": 1, "y_stop": 3},
			{"id": "blind", "role": "held_out", "y_start": 3, "y_stop": 4},
		],
		"fidelities": [
			{
				"id": "screen", "windows": ["top", "middle", "blind"],
				"projection_stride": 2, "projection_limit": 8,
				"memory_gb": 1, "max_output_bytes": 100000,
			},
			{
				"id": "final", "windows": ["top", "middle", "blind"],
				"projection_stride": 1, "memory_gb": 2,
			},
		],
		"aggregation": {"name": "mean", "metric_ids": ["nrmse"]},
		"output": {
			"screening": "metrics_and_previews", "final_fidelity_id": "final",
			"write_full_finalists": True, "max_bytes": 2000000,
		},
		"promotion": {
			"reduction_factor": 3, "min_survivors": 1,
			"ties": "stable_cut", "invalid": "fail", "failures": "fail",
		},
	})


def scan():
	return Scan(
		energy_keV=20,
		pixel_size_um=0.7,
		ssd_cm=8,
		n_projections=8,
		degrees_per_fov=180,
		detector=Detector(pixel_size_um=0.7, rows=4, columns=8),
		acquisition=Acquisition(n_projections=8, rotation_end_deg=180),
		projections=TIFFStackProjections(format="tiff_stack", path=Path("unused")),
	)


def inputs():
	return ExperimentInputs(
		source=TomoWindow.from_bounds(scan().projection_shape(), dtype=np.float32),
		dataset=DatasetIdentity(dataset_id="synthetic", content_hash=HASHES[0]),
		configuration=ConfigurationIdentity(scan_config_hash=HASHES[1]),
		code=CodeIdentity(version="test", git_commit="abcdef123456", dirty=False),
		environment=EnvironmentIdentity(
			python="3.11", platform="hermetic", backend="numpy",
			dependencies={"numpy": np.__version__},
		),
	)


def run_fragment(recon, source):
	stages = [create_stage(stage) for stage in recon.pipeline]
	assert [stage.name for stage in stages] == [
		"stripe.vo_sort", "stripe.vo_large", "phase.paganin_filter", "phase.negative_log",
	]
	state = attach_source_geometry(
		working_array=LocalArray(source.copy(), ProjOrder(*source.shape)),
		scan=scan(),
		recon=recon,
		backend=NumpyBackend(),
		domain=DataDomain.TRANSMISSION,
	)
	result = Pipeline(
		stages,
		backend=NumpyBackend(),
		validation_mode="fragment",
		initial_layout=ProjOrder,
		initial_domain=DataDomain.TRANSMISSION,
		bounded_workers=2,
	).run(state)
	return np.asarray(result.working_array)


class HermeticWorkflowExecutor:
	def __init__(self, source, reference):
		self.source = source
		self.reference = reference

	def __call__(self, identity, output_root):
		result = run_fragment(identity.resolved_recon, self.source)
		window_metrics = {}
		for window_id, window in identity.fidelity.windows.items():
			actual = result[:, window.axis_slice("Y")]
			expected = self.reference[:, window.axis_slice("Y")]
			dynamic_range = float(np.ptp(expected)) or 1.0
			nrmse = float(np.sqrt(np.mean((actual - expected) ** 2)) / dynamic_range)
			window_metrics[window_id] = {"nrmse": [nrmse]}
		artifacts = {}
		outputs = ()
		if identity.fidelity.id == "screen":
			path = output_root / "preview.npy"
			path.parent.mkdir(parents=True, exist_ok=True)
			np.save(path, result[0])
			artifacts["preview"] = str(path)
		if identity.fidelity.id == "final":
			path = output_root / "finalist.npy"
			path.parent.mkdir(parents=True, exist_ok=True)
			np.save(path, result)
			outputs = (OutputRecord(
				role="finalist_output", path=path, bytes=path.stat().st_size,
			),)
		return TrialExecution(
			metrics={"nrmse": window_metrics["top"]["nrmse"][0]},
			window_metrics=window_metrics,
			artifacts=artifacts,
			outputs=outputs,
		)


@pytest.mark.system
def test_hermetic_known_winner_full_workflow_is_deterministic_and_auditable(tmp_path, monkeypatch):
	config = experiment_config()
	experiment_inputs = inputs()
	built = []
	original = FidelityIdentity.from_reference

	def record(cls, reference, windows, source):
		assert source is experiment_inputs.source
		result = original(reference, windows, source)
		built.append(result)
		return result

	monkeypatch.setattr(FidelityIdentity, "from_reference", classmethod(record))
	rng = np.random.default_rng(20260804)
	source = np.clip(
		0.82 + rng.normal(0, 0.025, size=(8, 4, 8))
		+ np.linspace(-0.03, 0.03, 8)[:, None, None],
		0.5,
		1.0,
	).astype(np.float32)
	target_recon = config.candidate_space.model_copy(deep=True)
	target_recon.pipeline[2].params["alpha"] = 0.05
	target_recon.pipeline[2].sweep = None
	reference = run_fragment(target_recon, source)

	executor = HermeticWorkflowExecutor(source, reference)
	summary = FidelityExperimentRunner(config, experiment_inputs, tmp_path, executor).run()
	assert [len(level.attempts) for level in summary.levels] == [3, 1]
	# Ranking round-trips attempts through their serialized documents.
	for level in summary.levels:
		for attempt in level.attempts:
			assert attempt.identity.fidelity.model_dump(mode="json") in [
				fidelity.model_dump(mode="json") for fidelity in built
			]
	winner = summary.levels[-1].attempts[0]
	assert winner.identity.resolved_recon.pipeline[2].params["alpha"] == 0.05
	assert winner.result.metrics["nrmse"] == 0
	assert winner.result.promotion.parent_trial_id is not None
	assert winner.result.outputs[0].path.is_file()

	preview_contract = PreviewContract(
		scale_min=float(reference.min()), scale_max=float(reference.max()),
		blinded=True, format="png",
	)
	preview_images = {
		attempt.identity.candidate.value: np.load(
			attempt.observations["artifacts"]["preview"],
		)
		for attempt in summary.levels[0].attempts
	}
	previews = export_blinded_previews(
		preview_images,
		tmp_path,
		preview_contract,
		blinding_key="hermetic-private-key",
		max_bytes=100000,
	)
	built.clear()
	plan = build_tier2_plan(
		config,
		experiment_inputs,
		environment_lock_hash=HASHES[2],
		projection_manifest_hash=HASHES[3],
		preview=preview_contract,
		blinding_key_id="fixture-key-v1",
		bounds=Tier2Bounds(
			max_candidates=3,
			max_screen_window_rows=2,
			max_screen_projections=8,
			max_output_bytes=2000000,
			max_memory_gb=2,
		),
	)
	for fidelity, level in zip(plan.fidelities, summary.levels, strict=True):
		assert any(fidelity is result for result in built)
		assert fidelity.held_out_window_ids == ("blind",)
		assert fidelity.model_dump(mode="json") == level.attempts[0].identity.fidelity.model_dump(mode="json")
	plan_path = tmp_path / "tier2-plan.json"
	write_tier2_plan(plan_path, plan)
	assert Tier2ExperimentPlan.model_validate_json(plan_path.read_text()).model_dump(mode="json") == plan.model_dump(mode="json")
	assert plan.timeout_seconds_by_fidelity == {"final": None, "screen": None}
	tampered = plan.model_copy(update={"blinding_key_id": "different-key"})
	with pytest.raises(ValueError, match="content-addressed payload"):
		write_tier2_plan(tmp_path / "tampered-plan.json", tampered)
	assert audit_tier2_results(plan, summary, previews).passed

	resumed = FidelityExperimentRunner(config, experiment_inputs, tmp_path, executor).run()
	assert resumed.promotions == summary.promotions
	for resumed_level, original_level in zip(resumed.levels, summary.levels):
		assert [attempt.model_dump(mode="json") for attempt in resumed_level.attempts] == [
			attempt.model_dump(mode="json") for attempt in original_level.attempts
		]
		assert resumed_level.leaderboard == original_level.leaderboard
		assert resumed_level.preflight.model_dump(
			mode="json", exclude={"path_resources"},
		) == original_level.preflight.model_dump(
			mode="json", exclude={"path_resources"},
		)
		assert resumed_level.preflight.path_resources.accepted is True


def test_tier2_plan_rejects_dirty_code_and_missing_held_out_protocol():
	config = experiment_config()
	preview = PreviewContract(scale_min=0, scale_max=1, blinded=True)
	bounds = Tier2Bounds(
		max_candidates=3,
		max_screen_window_rows=2,
		max_screen_projections=8,
		max_output_bytes=2000000,
		max_memory_gb=2,
	)
	dirty = inputs()
	dirty.code = dirty.code.model_copy(update={"dirty": True})
	with pytest.raises(ValueError, match="clean, pinned code commit"):
		build_tier2_plan(
			config, dirty,
			environment_lock_hash=HASHES[2],
			projection_manifest_hash=HASHES[3],
			preview=preview,
			blinding_key_id="fixture-key-v1",
			bounds=bounds,
		)
	document = config.model_dump(mode="json")
	for window in document["windows"]:
		window["role"] = "tuning"
	without_holdout = ExperimentConfig.model_validate(document)
	with pytest.raises(ValueError, match="held-out window"):
		build_tier2_plan(
			without_holdout, inputs(),
			environment_lock_hash=HASHES[2],
			projection_manifest_hash=HASHES[3],
			preview=preview,
			blinding_key_id="fixture-key-v1",
			bounds=bounds,
		)


def test_documented_tier2_template_resolves_ordered_complete_candidates():
	root = Path(__file__).resolve().parents[2]
	config = load_experiment_config(root / "examples" / "experiment-tier2-template.yaml")
	candidates = select_candidates(config)

	assert len(candidates) == 32
	for candidate in candidates:
		stage_ids = [stage.id for stage in candidate.recon.pipeline]
		assert stage_ids.index("stripe-primary") < stage_ids.index("stripe-sort")
		assert stage_ids.index("phase-filter") < stage_ids.index("negative-log")
		resolved = candidate.recon.model_copy(deep=True)
		for stage in resolved.pipeline:
			stage.params.pop("calibration_manifest", None)
		[create_stage(stage) for stage in resolved.pipeline]
