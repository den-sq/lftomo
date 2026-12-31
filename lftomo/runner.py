"""Load canonical YAML configurations and execute reconstruction pipelines."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from contextlib import contextmanager, ExitStack
from copy import copy, deepcopy
import json
import os
from pathlib import Path
import shutil
import threading
import time
from typing import Any, Callable
from uuid import uuid4

import click
import h5py
import numpy as np
import tifffile as tf
import yaml

from lftomo.calibration import (
	CalibrationBundle,
	CalibrationBundleRef,
	CalibrationTarget,
	CompatibilityReport,
	DetectorRegion,
	check_compatibility,
	load_manifest,
	validate_bundle,
)
from lftomo.config import (
	CALIBRATION_RESOLUTION_FIELDS,
	HDF5DxchangeProjections,
	HardwareTimestampAngleSource,
	Recon,
	Scan,
	StageConfig,
)
from lftomo.pipeline import (
	Backend,
	BufferSpec,
	CandidateLimitError,
	NumpyBackend,
	Pipeline,
	PipelineRunContext,
	PipelineState,
	ExecutionSpanObserver,
	Stage,
	StageObserver,
	WindowConfig,
	expand_recon_sweeps,
	resolve_streaming_plan,
	validate_pipeline,
)
from lftomo.pipeline.stages import _load_stage_modules, create_stage
from lftomo.pipeline.domains import DataDomain
from lftomo.pipeline.core import (
	_StageInput, _buffer_index, _log_time, _within, MultiStepStage, allocate_output,
)
from lftomo.pipeline.planning import (
	PipelinePlan, _ReadMode, _artifact_keys, _intermediate_request, _overlapped_streaming_peak,
	_replay_sweeps, _window_runs, reserve_streaming_buffers,
)
from lftomo.pipeline.runtime import collect_libtomo_identity
from lftomo.pipeline.streaming import StreamingSegment, WindowPlanError, resolve_streaming_segments
from lftomo.pipeline.validation import _declarations, _fused_reconstruction_start
from lftomo.storage import CudaBuffer, FileBackedNPArray, ManagedBuffer, _RETENTION_PIN, buffer_view
from lftomo.util.converter import CONVERTER
from lftomo.util.mem import SharedNPManager
from lftomo.util.log import log, LOG
from lftomo.util.shapes import ReconOrder, Y
from lftomo.util.window import TomoDataSet, TomoWindow


PipelineStateExecutor = Callable[
	[PipelineState, tuple[Stage, ...], tuple[StageConfig, ...], PipelinePlan],
	PipelineState,
]


@dataclass(frozen=True)
class RunResult:
	"""Summary of one completed concrete reconstruction run."""

	index: int
	parameters: dict[str, Any]
	output_path: Path | None
	artifacts: dict[str, Any]
	candidate_key: str = ""
	resolved_recon: dict[str, Any] | None = None


@dataclass(frozen=True)
class CalibrationResolution:
	"""Resolved calibration source and provenance seeded into a pipeline run."""

	source: str
	bundle_ref: CalibrationBundleRef | None = None
	compatibility: CompatibilityReport | None = None
	legacy_paths: tuple[Path, ...] = ()

	def provenance(self) -> dict[str, Any]:
		return {
			"source": self.source,
			"bundle_ref": None if self.bundle_ref is None else self.bundle_ref.model_dump(mode="json"),
			"compatibility": (
				None if self.compatibility is None else self.compatibility.model_dump(mode="json")
			),
			"legacy_paths": [str(path) for path in self.legacy_paths],
		}


def _output_metadata_root(output_path: Path | None, metadata_root: Path | None = None) -> Path:
	"""Keep metadata with the output, falling back to the caller's directory or cwd."""

	if output_path is None:
		return metadata_root if metadata_root is not None else Path.cwd()
	return output_path.parent if output_path.suffix.lower() in {".h5", ".hdf5", ".npy"} else output_path


@contextmanager
def _preserve_logdir():
	"""Leave the enclosing application's shared logger pointing at its own files."""

	# Logger exposes only a setter. Read the existing directory once, including
	# the relative default, so the caller's destination survives failed runs too.
	previous = log._Logger__logs["general"][0].parent
	try:
		yield
	finally:
		log.set_logdir(previous)


@contextmanager
def _record_run(run, output_path: Path | None, initial_artifacts: dict, json_output: Path | None,
			*, metadata_root: Path | None):
	"""Append the same durable line to the run record and optional sweep destination."""

	root = _output_metadata_root(output_path, metadata_root)
	log.set_logdir(root)
	manifest = root / "recon_run.yaml" if output_path is not None else None
	if output_path is not None and json_output in (output_path, manifest, root / "bac_qc.json"):
		raise ValueError(f"The JSON Lines destination conflicts with a run output: {json_output}")
	with ExitStack() as stack:
		streams = []
		path = root / "recon_run.jsonl"
		if output_path is None or path.exists():
			path = root / f"recon_run-{uuid4().hex}.jsonl"
		if json_output is not None and json_output != path:
			json_output.parent.mkdir(parents=True, exist_ok=True)
			stream = stack.enter_context(json_output.open("a+b"))
			if stream.tell():
				# Appending after a torn line would make it an invalid interior line.
				stream.seek(-1, os.SEEK_END)
				if stream.read(1) != b"\n":
					raise ValueError(f"Cannot append after an incomplete line in {json_output}")
				try:
					first = next(_read_run_record(json_output))
				except ValueError as error:
					raise ValueError(f"Expected a run record at {json_output}") from error
				if not isinstance(first, dict) or first.get("event") != "start":
					raise ValueError(f"Expected a run record at {json_output}")
			streams.append(stream)
		streams.insert(0, stack.enter_context(path.open("xb")))

		def append(event, **fields):
			line = (json.dumps(_json_value({"event": event, **fields}), allow_nan=False) + "\n").encode()
			for stream in streams:
				stream.write(line)
				stream.flush()
				os.fsync(stream.fileno())

		append("start", index=run.index, candidate_key=run.candidate_key, parameters=run.parameters,
			output_path=output_path, calibration_source=initial_artifacts["calibration_resolution"]["source"],
			shared_memory_check=initial_artifacts["shared_memory_check"], recon_run=manifest)
		try:
			yield path, manifest, append
		except BaseException as error:
			try:
				append("failed", error_type=type(error).__name__, message=str(error))
			except OSError as failure:
				error.add_note(f"Could not record failure in {path}: {failure}")
			raise
		else:
			append("complete")


def _record_window(append, window, artifacts, stages, stage_index_offset):
	"""Project only the completed window's extent, products and measured times."""

	from lftomo.pipeline.stages.recon import GridrecStage

	center = next((
		stage._center_source(artifacts) for stage in stages if isinstance(stage, GridrecStage)
	), artifacts.get("center"))
	append("window", stage_index_offset=stage_index_offset,
		extent={axis: CONVERTER.unstructure(bounds) for axis, bounds in zip(window.shape.names, window.index)},
		output_files=artifacts.get("output_files", []), center=center, timings=artifacts["timings"])


def _read_run_record(path: Path):
	"""Yield committed JSONL entries, ignoring only an unterminated tail."""

	with path.open("rb") as stream:
		for line in stream:
			if line.endswith(b"\n"):
				yield json.loads(line)


def _write_bac_qc(output_path: Path, records: list[dict], *, complete: bool) -> Path:
	"""Persist Stage-produced QC at the explicit run destination."""

	root = _output_metadata_root(output_path)
	root.mkdir(parents=True, exist_ok=True)
	path = root / "bac_qc.json"
	path.write_text(json.dumps({"complete": complete, "windows": records}, indent=2) + "\n")
	return path


@contextmanager
def _record_bac_failure(output_path: Path | None):
	from lftomo.pipeline.stages.phase import BACNonFiniteError

	try:
		yield
	except BACNonFiniteError as error:
		if output_path is not None:
			# The error owns the failing held window's complete per-projection QC.
			# No later window or downstream Stage has run, so label it incomplete.
			_write_bac_qc(output_path, [error.qc], complete=False)
		raise


def _bac_qc_records(artifacts: dict) -> list[dict]:
	"""Select QC from the runner's existing per-segment/window result tree."""

	if "streaming_segments" in artifacts:
		return [
			window["artifacts"]["bac_qc"]
			for segment in artifacts["streaming_segments"]
			for window in segment["window_results"]
			if "bac_qc" in window["artifacts"]
		]
	return [artifacts["bac_qc"]] if "bac_qc" in artifacts else []


def _load_yaml(path: Path) -> dict[str, Any]:
	with path.open("r", encoding="utf-8") as stream:
		value = yaml.safe_load(stream)
	if not isinstance(value, dict):
		raise ValueError(f"configuration must contain a YAML mapping: {path}")
	return value


def resolve_pipeline_path(value: str | Path) -> Path:
	"""Resolve an explicit path or a bundled canonical template name."""
	path = Path(value)
	if path.is_file():
		return path.resolve()
	name = path.name if path.suffix else f"{path.name}.yaml"
	if not name.endswith("-canonical.yaml") and not path.suffix:
		name = f"{path.name}-canonical.yaml"
	candidate = Path(__file__).with_name("pipelines") / name
	if candidate.is_file():
		return candidate
	available = sorted(item.stem for item in candidate.parent.glob("*.yaml"))
	raise FileNotFoundError(f"unknown pipeline {value!s}; bundled templates: {available}")


def load_recon(value: str | Path) -> tuple[Recon, Path]:
	"""Load a Recon from an explicit YAML path or bundled template name."""
	path = resolve_pipeline_path(value)
	data = _load_yaml(path)
	# Provenance envelopes used by frozen references may add these fields around
	# the canonical Recon document; retain them as metadata instead of rejecting.
	metadata = dict(data.get("metadata") or {})
	for key in ("schema_version", "resolved_from"):
		if key in data:
			metadata[key] = data.pop(key)
	data["metadata"] = metadata
	return Recon.model_validate(data), path


def load_scan(path: str | Path) -> tuple[Scan, Path]:
	"""Load Scan YAML and resolve its projection source relative to that YAML."""
	path = Path(path).resolve()
	scan = Scan.model_validate(_load_yaml(path))
	projection_path = Path(scan.projections.path)
	if not projection_path.is_absolute():
		scan.projections.path = (path.parent / projection_path).resolve()
	angle_source = scan.acquisition.angle_source
	if isinstance(angle_source, HardwareTimestampAngleSource) and not angle_source.path.is_absolute():
		angle_source.path = (path.parent / angle_source.path).resolve()
	return scan, path


@dataclass(frozen=True)
class ResolvedScan:
	"""One parsed Scan and its source path for relative calibration provenance."""

	scan: Scan
	path: Path


def resolve_scan(value: str | Path | ResolvedScan) -> ResolvedScan:
	"""Convert a file input once, retaining an already resolved Scan by identity."""

	if isinstance(value, ResolvedScan):
		return value
	return ResolvedScan(*load_scan(value))


def _read_tiff_map(path: Path, y_start: int, y_stop: int | None) -> np.ndarray:
	try:
		values = tf.memmap(path)
	except (OSError, ValueError):
		values = np.asarray(tf.imread(path))
	if values.ndim == 3:
		values = values[:, y_start:y_stop].mean(axis=0)
		return np.asarray(values, dtype=np.float32)
	return np.asarray(values[y_start:y_stop], dtype=np.float32)


_LEGACY_COMPONENTS = ("pre_gain", "post_gain", "pre_dark", "post_dark")


def _normalization_stage(recon: Recon):
	return next((stage for stage in recon.pipeline if stage.kind == "normalize"), None)


def _disable_embedded_calibration(recon: Recon) -> None:
	read = next((stage for stage in recon.pipeline if stage.kind == "read"), None)
	if read is not None and read.algorithm == "hdf5_dxchange":
		read.params["calibration_policy"] = "ignore"


def _resolve_path(value: str | Path, root: Path) -> Path:
	path = Path(value).expanduser()
	return path.resolve() if path.is_absolute() else (root / path).resolve()


def _detector_shape(scan: Scan) -> tuple[int, int]:
	detector = scan.detector
	if detector.rows is None or detector.columns is None:
		if not isinstance(scan.projections, HDF5DxchangeProjections):
			return detector.projection_shape().as_tuple()
		with h5py.File(scan.projections.path, "r") as handle:
			shape = handle[scan.projections.data_path].shape
		detector = detector.model_copy(update={
			"rows": int(shape[1]), "columns": int(shape[2]),
		})
	return detector.projection_shape().as_tuple()


def calibration_target(scan: Scan, source_window: TomoWindow) -> CalibrationTarget:
	"""Build compatibility facts from the canonical source selection."""

	columns = _detector_shape(scan)[1]
	selection = source_window.with_pad(["Y"]).interval("Y")
	metadata = scan.metadata
	return CalibrationTarget(
		detector_id=metadata.get("detector_id") or scan.detector.name,
		beamline=metadata.get("beamline") or metadata.get("location"),
		optics_id=metadata.get("optics_id"),
		energy_keV=scan.energy_keV,
		exposure_ms=scan.acquisition.exposure_ms,
		temperature_c=metadata.get("temperature_c"),
		region=DetectorRegion(
			y_start=selection.start.Y, x_start=0,
			height=selection.length.Y, width=columns,
			binning_y=int(metadata.get("binning_y", 1)),
			binning_x=int(metadata.get("binning_x", 1)),
			orientation=metadata.get("orientation", "identity"),
		),
		static_artifact_epoch=metadata.get("static_artifact_epoch"),
		camera_segment=metadata.get("camera_segment"),
		beam_state=metadata.get("beam_state"),
		motor_axes=metadata.get("motor_axes", {}),
		acquisition_time=metadata.get("acquisition_time"),
	)


def _manifest_selection(recon: Recon, pipeline_root: Path) -> tuple[Path | None, dict[str, Any]]:
	selections = []
	options: dict[str, Any] = {}
	for stage in recon.pipeline:
		if stage.kind != "normalize":
			continue
		if stage.params.get("calibration_manifest") is not None:
			selections.append(_resolve_path(stage.params["calibration_manifest"], pipeline_root))
		for name in CALIBRATION_RESOLUTION_FIELDS - {"calibration_manifest"}:
			if name in stage.params:
				options[name] = stage.params[name]
	if selections and any(path != selections[0] for path in selections[1:]):
		raise ValueError("pipeline selects conflicting calibration manifests")
	return (selections[0] if selections else None), options


def _strip_resolution_params(recon: Recon) -> None:
	for stage in recon.pipeline:
		for name in CALIBRATION_RESOLUTION_FIELDS:
			stage.params.pop(name, None)


def _bundle_ref_path(ref: CalibrationBundleRef) -> Path:
	return Path(ref.manifest_path).expanduser().resolve()


def _selected_components(bundle: CalibrationBundle, normalize, options: dict[str, Any]) -> list[str]:
	configured = options.get("calibration_components")
	if configured is not None:
		return [configured] if isinstance(configured, str) else list(configured)
	if normalize is not None and normalize.algorithm in ("weighted", "theta_switch", "taper_blended"):
		if all(name in bundle.manifest.components for name in _LEGACY_COMPONENTS):
			return list(_LEGACY_COMPONENTS)
	return list(bundle.manifest.components)


def _bundle_flat_fields(
	bundle: CalibrationBundle, names: list[str], y_start: int, y_stop: int | None,
) -> np.ndarray | None:
	if not all(name in names for name in _LEGACY_COMPONENTS):
		return None
	return np.stack([
		bundle.read_component(name, y_start=y_start, y_stop=y_stop) for name in _LEGACY_COMPONENTS
	]).astype(np.float32)


def resolve_calibration(
	scan: Scan,
	recon: Recon,
	*,
	source_window: TomoWindow,
	pipeline_root: str | Path,
	scan_root: str | Path,
	seeded_bundle: CalibrationBundleRef | None = None,
	verify_hashes: bool = True,
) -> CalibrationResolution:
	"""Resolve calibration precedence and mutate Scan/Recon to the selected source."""

	pipeline_root = Path(pipeline_root).resolve()
	scan_root = Path(scan_root).resolve()
	selection = source_window.with_pad(["Y"]).interval("Y")
	y_start, y_stop = selection.start.Y, selection.stop.Y
	normalize = _normalization_stage(recon)
	manifest_path, options = _manifest_selection(recon, pipeline_root)
	if manifest_path is not None and seeded_bundle is not None:
		if manifest_path != _bundle_ref_path(seeded_bundle):
			raise ValueError("pipeline manifest conflicts with caller-seeded calibration bundle")
	selected_path = manifest_path or (
		None if seeded_bundle is None else _bundle_ref_path(seeded_bundle)
	)
	if selected_path is not None:
		manifest, ref = load_manifest(selected_path)
		if seeded_bundle is not None and seeded_bundle.calibration_id != manifest.calibration_id:
			raise ValueError("caller-seeded calibration ID does not match its manifest")
		validate_bundle(ref.manifest_path, verify_hashes=verify_hashes, raise_on_error=True)
		bundle = CalibrationBundle(manifest, ref)
		names = _selected_components(bundle, normalize, options)
		policy = options.get("compatibility_policy", "error")
		if policy not in ("error", "override"):
			raise ValueError("runner compatibility_policy must be 'error' or 'override'")
		report = check_compatibility(
			bundle,
			calibration_target(scan, source_window),
			components=names,
			policy=policy,
			override_reason=options.get("compatibility_override_reason"),
		)
		fields = _bundle_flat_fields(bundle, names, y_start, y_stop)
		if normalize is not None and normalize.algorithm in ("weighted", "theta_switch", "taper_blended"):
			if fields is None:
				raise ValueError(
					"selected external bundle must provide pre_gain, post_gain, pre_dark, and post_dark "
					"for legacy normalization"
				)
			scan.metadata["flat_fields"] = fields
			_disable_embedded_calibration(recon)
		# Legacy normalizers consume four materialized Y-window maps. Dynamic
		# normalizers consume the typed bundle reference from PipelineState directly;
		# never fall through and let a lower-precedence legacy/HDF5 source replace it.
		_strip_resolution_params(recon)
		return CalibrationResolution(
			source="external_bundle", bundle_ref=ref, compatibility=report,
		)

	_strip_resolution_params(recon)
	if normalize is None:
		return CalibrationResolution(source="none")
	if "flat_fields" in scan.metadata:
		fields = scan.metadata["flat_fields"]
		paths: tuple[Path, ...] = ()
		if isinstance(fields, (list, tuple)) and all(isinstance(item, (str, Path)) for item in fields):
			paths = tuple(_resolve_path(item, scan_root) for item in fields)
			scan.metadata["flat_fields"] = np.stack([
				_read_tiff_map(path, y_start, y_stop) for path in paths
			])
		else:
			values = np.asarray(fields)
			rows, columns = _detector_shape(scan)
			if values.shape == (4, rows, columns):
				scan.metadata["flat_fields"] = values[:, y_start:y_stop]
		_disable_embedded_calibration(recon)
		return CalibrationResolution(source="legacy_flat_fields", legacy_paths=paths)

	path_params = [normalize.params.get(name) for name in _LEGACY_COMPONENTS]
	if all(value is not None for value in path_params):
		paths = tuple(_resolve_path(value, pipeline_root) for value in path_params)
		scan.metadata["flat_fields"] = np.stack([
			_read_tiff_map(path, y_start, y_stop) for path in paths
		])
		_disable_embedded_calibration(recon)
		return CalibrationResolution(source="legacy_stage_paths", legacy_paths=paths)

	if isinstance(scan.projections, HDF5DxchangeProjections):
		with h5py.File(scan.projections.path, "r") as handle:
			missing = [
				path for path in (scan.projections.white_path, scan.projections.dark_path)
				if path not in handle
			]
			if missing:
				raise ValueError("embedded HDF5 calibration dataset(s) missing: " + ", ".join(missing))
			white = handle[scan.projections.white_path]
			dark = handle[scan.projections.dark_path]
			scan.metadata["flat_fields"] = np.stack([
				white[0, y_start:y_stop], white[-1, y_start:y_stop],
				dark[0, y_start:y_stop], dark[-1, y_start:y_stop],
			]).astype(np.float32)
		# The four bounded maps above are the resolved calibration source. Do not
		# have the read Stage materialize every embedded flat/dark frame again.
		_disable_embedded_calibration(recon)
		return CalibrationResolution(source="embedded_hdf5")

	raise ValueError(
		"normalization requires an explicit calibration bundle, legacy four-map fields, "
		"or embedded HDF5 whites/darks"
	)


def _estimated_output_bytes(recon: Recon, dataset: TomoDataSet) -> int:
	"""Estimate float32 reconstructed-volume output without reading projection data."""

	if recon.output_path is None:
		return 0
	return dataset.full_window().recon_shape().nbytes(np.float32)


class _ReplayCenterArtifactStage(Stage):
	"""Main-pass placeholder for a center produced by the replay pre-pass."""

	def __init__(self, source: Stage):
		self.name = f"{source.name}.prepass_artifact"
		self.contract = source.contract
		self.occurrence_id = getattr(source, "occurrence_id", None)

	def run(self, state: PipelineState) -> PipelineState:
		if "center" not in state.artifacts:
			raise RuntimeError("center replay pre-pass did not produce a center artifact")
		return state


def _center_prepass_stop(stages: list[Stage]) -> int | None:
	"""Exclusive end of the processed prefix replayed for automatic centers."""

	return max((
		index + 1 for index, stage in enumerate(stages)
		if stage.name.startswith("center.") and stage.name != "center.manual"
	), default=None)


def _window_phases(stages: list[Stage]) -> tuple[int, int | None, bool]:
	"""Where a window's writers and reconstruction phase start, and if the phase is fused.

	Writers start at the first ``write.`` Stage. The reconstruction phase, which
	a final-sweep window runs in a thread, starts at the first ``recon.`` Stage
	before them, or earlier at a CUDA span that ends in it.
	"""

	writer_start = next((
		index for index, stage in enumerate(stages) if stage.name.startswith("write.")
	), len(stages))
	reconstruction_start = next((
		index for index, stage in enumerate(stages[:writer_start])
		if stage.name.startswith("recon.")
	), None)
	if reconstruction_start is None:
		return writer_start, None, False
	# A device span that ends in the reconstruction runs with it.
	span_start = _fused_reconstruction_start(stages[:writer_start], reconstruction_start)
	return writer_start, span_start, span_start < reconstruction_start


def _device_handoff_start(plan: PipelinePlan) -> int | None:
	"""Where a window's first phase starts its GPU work, if it ends in a CUDA projection span.

	The span then keeps its rows on the device for the fused CUDA sinogram span that starts the
	reconstruction phase, and the GPU work starts only once the previous window's reconstruction has
	finished its own, so one thread issues GPU work at a time.
	"""

	from lftomo.pipeline.planning import ExecutionKind

	device = (ExecutionKind.CUDA_PROJECTION, ExecutionKind.CUDA_SINOGRAM)
	if not plan.segments or plan.segments[-1].kind is not ExecutionKind.CUDA_PROJECTION:
		return None
	return next(segment.start for segment in plan.segments if segment.kind in device)


def _reads_ahead(stages: list[Stage], plan: PipelinePlan, dataset: TomoDataSet):
	"""Plan each transition once, for both capacity replay and the coordinator."""

	from lftomo.pipeline.stages.read import _ReadStage

	if len(dataset.frange) < 2 or not stages or not isinstance(stages[0], _ReadStage):
		return ()
	kept = plan.steps[0].output_request.alias_retained is not None
	windows = iter(dataset)
	previous = next(windows)
	modes = []
	for window in windows:
		same = kept and previous.with_pad().frange.length == window.with_pad().frange.length
		modes.append(_ReadMode.RETAINED if same else _ReadMode.SECOND)
		previous = window
	return tuple(modes)


class _ReadAhead:
	"""One outstanding source read per sweep. The consuming Stage owns its errors."""

	def __init__(self, stage: Stage):
		self.stage, self.next = stage, None

	def take(self, following=None, mode=None) -> Stage:
		"""A prepass takes the pending read. Only the main pass starts its successor."""

		from lftomo.pipeline.stages.read import _KEPT_ROWS, _KeptRows

		def begin(state):
			current, self.next = self.next, None
			if isinstance(current, Exception):
				raise current
			if current is None:
				current = self.stage._start_read(state)
			else:
				kept = current.request._retained(state)
				if kept is not None:
					self.stage._release_kept(state, kept, current.memory, current.request)
			if mode is not None:
				artifacts = dict(state.artifacts)
				if _KEPT_ROWS in artifacts:
					artifacts[_KEPT_ROWS] = (
						_KeptRows(current.memory, current.read_window) if mode is _ReadMode.RETAINED else None
					)
				try:
					self.next = self.stage._start_read(
						replace(state, source_window=following, artifacts=artifacts),
						deferred=mode is _ReadMode.RETAINED,
					)
				except Exception as error:
					self.next = error
			return current

		self.stage._started = begin
		self.stage._release = self._release if mode is _ReadMode.RETAINED else None
		return self.stage

	def _release(self, projections=None):
		"""Start just the shares whose raw input the normalizer has finished using."""

		if not isinstance(self.next, Exception):
			try:
				self.next.release(projections)
			except Exception as error:
				self.next.abandon()
				self.next = error

	def abandon(self) -> None:
		"""Stop the next read on failure, before its buffers are released."""

		if self.next is not None and not isinstance(self.next, Exception):
			self.next.abandon()
		self.next = None


def _detached_artifact(value: Any) -> Any:
	if isinstance(value, ManagedBuffer):
		return buffer_view(value).copy()
	if isinstance(value, dict):
		return {key: _detached_artifact(item) for key, item in value.items()}
	if isinstance(value, list):
		return [_detached_artifact(item) for item in value]
	if isinstance(value, tuple):
		return tuple(_detached_artifact(item) for item in value)
	if isinstance(value, np.ndarray):
		return value.copy()
	return deepcopy(value)


def _persistent_artifacts(state: PipelineState, declared: tuple[str, ...]) -> dict[str, Any]:
	"""Return declared artifacts that have a signature, which outlive the window."""

	persistent = {}
	for key in declared:
		if key in state.artifacts and f"{key}_signature" in state.artifacts:
			persistent[key] = state.artifacts[key]
			persistent[f"{key}_signature"] = state.artifacts[f"{key}_signature"]
	return persistent


def _retire_window_state(state: PipelineState, keep: dict[str, Any] | None = None) -> None:
	if state.storage is None:
		return
	handles = [state.working_array]
	handles.extend(state.artifacts.values())
	# Persistent artifacts are retired when they are replaced or the segment ends.
	seen = {
		value.name for value in (keep or {}).values()
		if isinstance(value, ManagedBuffer) and not isinstance(value, CudaBuffer)
	}
	for value in handles:
		if isinstance(value, CudaBuffer):
			value.close()
			continue
		if not isinstance(value, ManagedBuffer) or value.name in seen:
			continue
		seen.add(value.name)
		state.storage.retire(value, role=getattr(value, "role", None))


def _planned_pipeline(
	stages: list[Stage], scan: Scan, backend: Backend,
	available_artifacts: dict[str, Any], observer: StageObserver | None, recon: Recon,
	*, execution_observer: ExecutionSpanObserver | None = None,
	stage_index_offset: int = 0, mode: str = "complete",
	initial_layout=None, initial_domain=None, initial_buffer=None,
	dataset, source_window,
) -> Pipeline:
	plan = validate_pipeline(
		stages, scan, backend, available_artifacts=available_artifacts,
		mode=mode, initial_layout=initial_layout, initial_domain=initial_domain,
		initial_buffer=initial_buffer,
		enable_aliasing=recon.buffer_aliasing,
		enable_engine_aliasing=recon.tomopy_input_aliasing,
		dataset=dataset, source_window=source_window,
	)
	pipeline = Pipeline(
		stages, backend=backend, validate=False, observer=observer,
		execution_observer=execution_observer,
		stage_indices=tuple(range(stage_index_offset, stage_index_offset + len(stages))),
	)
	pipeline.plan = plan
	return pipeline


def _center_artifacts(state: PipelineState) -> dict[str, Any]:
	return {
		key: _detached_artifact(value)
		for key, value in state.artifacts.items()
		if key == "center" or key.startswith("center_") or key == "output_files"
	}


def _materialized_shape(window, layout):
	return window.recon_shape() if layout is ReconOrder else window.frange.length.to(layout)


def _file_index(index, layout):
	"""A reconstruction workspace carries one square plane per selected Y."""
	if layout is ReconOrder:
		return layout.point_index(Y=index[0])
	return index


@dataclass
class _Intermediate:
	"""One run-owned file at a change of direction, shared by all its readers."""

	buffer: FileBackedNPArray
	coverage: TomoWindow
	written: list = field(default_factory=list)

	def _write(self, window, source):
		from lftomo.util.io import advise_runs, distribute_npy_write

		layout = type(source.shape)
		index = _file_index(self.coverage.packed_index(window, Y if layout is ReconOrder else layout), layout)
		runs = distribute_npy_write(self.buffer, index, source, _buffer_index(window, layout)) or []
		advise_runs(self.buffer.path, self.written + runs, "dontneed")
		self.written = runs

	def _read(self, state, target, following=None):
		from lftomo.util.io import advise_runs, distribute_npy_read, selection_runs
		from lftomo.pipeline.stages.read import _fill_generated_edges, _read_window

		layout = type(self.buffer.shape)
		# Positioned reads copy bytes. An equal item size alone would silently
		# reinterpret a workspace whose declaration changed between segments.
		if type(target.shape) is not layout or target.dtype != self.buffer.dtype:
			raise WindowPlanError("intermediate layout or dtype changed between producer and consumer")
		exist = _read_window(state)
		index = _file_index(self.coverage.packed_index(exist, Y if layout is ReconOrder else layout), layout)
		advise_runs(self.buffer.path, distribute_npy_read(
			self.buffer, index, target, _buffer_index(exist, layout),
		), "dontneed")
		_fill_generated_edges(buffer_view(target), exist.internal, layout)
		if following is not None:
			ahead = _read_window(replace(state, source_window=following))
			advise_runs(self.buffer.path, selection_runs(
				_file_index(self.coverage.packed_index(ahead, Y if layout is ReconOrder else layout), layout),
				shape=self.buffer.shape, dtype=self.buffer.dtype, offset=self.buffer.data_offset,
			), "willneed", background=True)


def _run_streaming_pipeline(
	*, stages: list[Stage], concrete: Recon, run_scan: Scan,
	initial_artifacts: dict[str, Any], backend: Backend, run_context,
	dataset: TomoDataSet, buffer_plan: PipelinePlan,
	stage_observer: StageObserver | None,
	execution_observer: ExecutionSpanObserver | None,
	incoming: _Intermediate | None = None,
	incoming_domain: DataDomain | None = None,
	stage_index_offset: int = 0,
	publish_window: Callable[[PipelineState], None] | None = None,
	record: Callable | None = None,
) -> dict[str, Any]:
	"""Execute one whole-volume or multi-window run through the same driver."""

	from lftomo.pipeline.stages.read import HDF5DxchangeReadStage

	aggregated = dict(initial_artifacts)
	aggregated["streaming_dataset"] = CONVERTER.unstructure(dataset)
	window_records = []
	output_files = []
	reserve = getattr(run_context.storage, "reserve", None)
	if reserve is not None:
		for event in buffer_plan.allocation_schedule:
			reserve(event.role, event.bytes)
	# Windows whose reconstruction thread has started, oldest first: at most one
	# still writing and one reconstructing.
	pending = []
	reads = None
	# Keep the next window and any file advice local to this sweep. The
	# reader can be reused by another run, including one with another axis.
	row_reader = None
	if incoming is None and stages and isinstance(stages[0], HDF5DxchangeReadStage):
		row_reader = copy(stages[0])
	if incoming is None and any(buffer_plan._read_ahead):
		reads = _ReadAhead(row_reader if row_reader is not None else copy(stages[0]))
		log.write("Read ahead", f"{stages[0].name} reads the next window on the run's workers", LOG.INFO)
	started = time.perf_counter()
	declared = _artifact_keys(buffer_plan.steps)
	# Persistent artifacts of the latest window, carried into the next one.
	carried: dict[str, Any] = {}
	# The raw rows of the sweep's last read, which the next read takes the rows it shares from (#180).
	source = buffer_plan.steps[0].output_request
	retained_key = source.alias_retained if source is not None else None
	kept_rows = None

	def with_kept_rows(artifacts):
		return {**artifacts, retained_key: kept_rows} if retained_key is not None else artifacts

	def take_kept_rows(state):
		nonlocal kept_rows
		if retained_key is not None:
			kept_rows = state.artifacts.pop(retained_key)

	def release_kept_rows():
		nonlocal kept_rows
		if kept_rows is not None:
			run_context.storage.unpin(kept_rows.buffer, owner=_RETENTION_PIN)
			run_context.storage.retire(kept_rows.buffer, role=source.role)
			kept_rows = None

	def carry(state):
		carried.update(_persistent_artifacts(state, declared))

	def retire_carried():
		for key in declared:
			value = carried.get(key)
			if run_context.storage is not None and isinstance(value, ManagedBuffer):
				run_context.storage.retire(value, role=getattr(value, "role", None))
		carried.clear()

	def finish_window(state, window, center_artifacts):
		window_artifacts = {
			key: _detached_artifact(value) for key, value in state.artifacts.items()
			if not isinstance(value, ManagedBuffer)
		}
		files = window_artifacts.get("output_files", [])
		output_files.extend(path for path in files if path not in output_files)
		window_records.append({
			"window": CONVERTER.unstructure(window),
			"center_artifacts": center_artifacts,
			"artifacts": window_artifacts,
		})
		aggregated.update(window_artifacts)
		_retire_window_state(state, carried)
		done, total = len(window_records), len(dataset.frange)
		elapsed = time.perf_counter() - started
		_log_time(f"window {done}/{total}", window,
			f"done; {elapsed:.1f} s elapsed, ETA {elapsed * (total - done) / done:.1f} s")

	def settle_pending(*, writing=False):
		# Finish started windows in order. A window's reconstruction stays
		# allocated until its slices are written; a later reconstruction may
		# reuse it only afterwards. With ``writing``, the newest window may keep
		# writing if it writes after its reconstruction (``reconstructed``):
		# wait only for that reconstruction, so the next one can start.
		# planning._overlapped_streaming_peak replays this retirement order
		# for the shared-memory check; change both together.
		while pending:
			thread, outcome, reconstructed, window, center_artifacts = pending[0]
			if writing and len(pending) == 1 and reconstructed is not None:
				reconstructed.wait()
				if "error" not in outcome:
					return
			pending.pop(0)
			thread.join()
			if "error" in outcome:
				raise outcome["error"]
			finish_window(outcome["state"], window, center_artifacts)

	def run_window(window, following, mode):
		def initial_state(artifacts):
			state = PipelineState(
				np.empty((0,), dtype=np.float32), run_scan, concrete,
				artifacts=dict(artifacts), backend=backend,
				storage=run_context.storage, executor=run_context.executor,
				dataset=dataset, source_window=window,
			)
			if buffer_plan.steps[0].input_buffer is not None:
				# A step that overwrites the working array has no input file for
				# it. Its window still needs the planned writable handoff.
				source = incoming.buffer if incoming is not None else buffer_plan.steps[0].input_buffer
				working, _ = allocate_output(state, _intermediate_request(BufferSpec(
					window.internal.with_pad().shape.to(type(source.shape)), source.dtype,
				)))
				if incoming is not None:
					incoming._read(state, working, following)
				state = state.with_array(working, domain=incoming_domain)
			return state

		def input_options(state):
			return dict(
				mode="fragment",
				initial_domain=state.domain,
				initial_buffer=(
					BufferSpec.from_buffer(state.working_array)
					if isinstance(state.working_array, ManagedBuffer) else None
				),
			)

		window_stages = list(stages)
		if row_reader is not None:
			row_reader._following = following
			window_stages[0] = row_reader
		window_initial = {**initial_artifacts, **carried, "timings": []}
		center_artifacts = {}
		prepass_stop = _center_prepass_stop(window_stages)
		if prepass_stop is not None:
			prepass_stages = window_stages[:prepass_stop]
			if reads is not None:
				prepass_stages[0] = reads.take()
			for i, stage in enumerate(prepass_stages):
				if isinstance(stage, MultiStepStage):
					# Replay contributes the result once, after center determination.
					prepass_stages[i] = copy(stage)
					prepass_stages[i]._partials = {}
			prepass_state = initial_state(with_kept_rows(window_initial))
			prepass = _planned_pipeline(
				prepass_stages, run_scan, backend, prepass_state.artifacts, stage_observer,
				concrete, execution_observer=execution_observer,
				dataset=dataset, source_window=window,
				stage_index_offset=stage_index_offset, **input_options(prepass_state),
			)
			prepass_state = prepass.run(prepass_state)
			take_kept_rows(prepass_state)
			center_artifacts = _center_artifacts(prepass_state)
			carry(prepass_state)
			_retire_window_state(prepass_state, carried)
			window_initial.update(carried)
			window_initial.update(center_artifacts)
			window_stages = [
				_ReplayCenterArtifactStage(stage)
				if stage.name.startswith("center.") and stage.name != "center.manual"
				else stage
				for stage in window_stages
			]
		if reads is not None:
			window_stages[0] = reads.take(following, mode)
		writer_start, reconstruction_start, fused = _window_phases(window_stages)
		compute_stages = window_stages[:writer_start]
		writer_stages = window_stages[writer_start:]
		writer = Pipeline(
			writer_stages, backend=backend, validate=False, observer=stage_observer,
			execution_observer=execution_observer,
			stage_indices=tuple(range(
				stage_index_offset + writer_start,
				stage_index_offset + writer_start + len(writer_stages),
			)),
		) if writer_stages else None

		def write(state):
			if writer is not None:
				if state.domain is not DataDomain.RECON:
					raise ValueError("windowed writers require a reconstruction-producing Stage")
				state = writer.run(state)
			if publish_window is not None:
				publish_window(state)
			# Writes are ordered. The next prefix may fail before the coordinator
			# collects this result, so persist it here, before the writer returns.
			if record is not None:
				_record_window(record, window, state.artifacts, stages, stage_index_offset)
			return state

		state = initial_state(with_kept_rows(window_initial))
		if reconstruction_start is None:
			settle_pending()
			compute = _planned_pipeline(
				compute_stages, run_scan, backend, state.artifacts, stage_observer,
				concrete, execution_observer=execution_observer,
				dataset=dataset, source_window=window,
				stage_index_offset=stage_index_offset, **input_options(state),
			)
			state = compute.run(state)
			take_kept_rows(state)
			carry(state)
		else:
			prefix_stages = compute_stages[:reconstruction_start]

			def planned(begin, end):
				return _planned_pipeline(
					prefix_stages[begin:end], run_scan, backend,
					state.artifacts, stage_observer, concrete,
					execution_observer=execution_observer,
					dataset=dataset, source_window=window,
					stage_index_offset=stage_index_offset + begin, **input_options(state),
				)

			prefix = planned(0, len(prefix_stages))
			handoff = _device_handoff_start(prefix.plan) if fused and publish_window is None else None
			if handoff is None:
				state = prefix.run(state)
			else:
				# One thread issues GPU work at a time: this window reads while the previous one
				# reconstructs, then its CUDA projection span waits for that reconstruction and hands
				# its rows to the CUDA sinogram span on the device.
				if handoff:
					state = planned(0, handoff).run(state)
				settle_pending(writing=True)
				prefix = planned(handoff, len(prefix_stages))
				prefix._resident_output = True
				state = prefix.run(state)
			take_kept_rows(state)
			carry(state)
			settle_pending(writing=True)
			reconstruction = _planned_pipeline(
				compute_stages[reconstruction_start:], run_scan, backend,
				state.artifacts, stage_observer, concrete,
				execution_observer=execution_observer,
				stage_index_offset=stage_index_offset + reconstruction_start,
				**input_options(state),
				dataset=dataset, source_window=state.source_window,
			)
			if publish_window is None:
				# Reconstruct and write this window while the next one gathers and
				# filters its sinograms. The next reconstruction waits for both, so
				# at most one extra sinogram window is live. A fused span leaves the
				# next window only its gather, so its write overlaps the next
				# window's span instead: the next reconstruction waits only for
				# this one, which keeps one more reconstruction window live, and
				# windows are still written one at a time, in order.
				outcome = {}
				reconstructed = threading.Event() if fused else None
				previous = pending[-1] if pending else None

				def finish(state=state, outcome=outcome, reconstructed=reconstructed, previous=previous):
					try:
						state = reconstruction.run(state)
						if reconstructed is not None:
							reconstructed.set()
						if previous is not None:
							previous[0].join()
							if "error" in previous[1]:
								# The runner raises the earlier window's error first.
								outcome["error"] = previous[1]["error"]
								return
						outcome["state"] = write(state)
					except BaseException as error:
						outcome["error"] = error
					finally:
						if reconstructed is not None:
							reconstructed.set()

				thread = threading.Thread(target=finish, name="lftomo-reconstruct", daemon=True)
				thread.start()
				pending.append((thread, outcome, reconstructed, window, center_artifacts))
				return
			state = reconstruction.run(state)
		finish_window(write(state), window, center_artifacts)
	try:
		windows = list(dataset)
		modes = iter(buffer_plan._read_ahead)
		for window, following in zip(windows, windows[1:] + [None]):
			run_window(window, following, next(modes, None))
		settle_pending()
	except BaseException:
		# Never leave a writer thread or a read using buffers the caller is about to release.
		for thread, *_ in pending:
			thread.join()
		if reads is not None:
			reads.abandon()
		raise
	finally:
		if row_reader is not None:
			row_reader._wait_for_prefetch()
		retire_carried()
		release_kept_rows()
	aggregated["window_results"] = window_records
	if output_files:
		aggregated["output_files"] = output_files
	allocation_events = getattr(run_context.storage, "allocation_events", ())
	aggregated["allocation_events"] = [dict(event) for event in allocation_events]
	physical = {
		event["name"]: int(event["bytes"])
		for event in allocation_events if event["action"] == "allocate"
	}
	aggregated["measured_shared_memory_bytes"] = sum(physical.values())
	return aggregated


def _transfers(segments, stages):
	"""Resolve each read to the last segment producing that value.

	A file may skip segments or feed several. Only a write that reaches a
	reader needs storage. The ordinary Stage handoff is the working array.
	"""
	sources = {}
	transfers = []
	for index, segment in enumerate(segments):
		members = segment._stages(stages)
		reads = {"working_array"}
		if segment.stage_step_start is not None:
			reads, _ = members[0]._dependencies()
		# A first read of initialized scratch uses its request's fill value.
		incoming = {key: sources[key] for key in sorted(reads & sources.keys())}
		for key, producer in incoming.items():
			transfers[producer][2].add(key)
		transfers.append((members, incoming, set()))
		if segment.stage_step_stop is None or not members[-1]._indices.start:
			# Names belong to one authored Stage. Only the working array can
			# come from preceding Stages in the segment.
			sources = {"working_array": index}
		if segment.stage_step_stop is not None:
			_, writes = members[-1]._dependencies()
			sources.update(dict.fromkeys(writes, index))
	for members, incoming, outgoing in transfers:
		yield members, incoming, sorted(outgoing)


def _bind_steps(segment, members, incoming, publish, partials):
	"""Bind scratch I/O and reductions only on coordinator-local Stage views."""
	def load_work(state):
		for key, source in incoming.items():
			if key != "working_array":
				source._read(state, state.artifacts[key])

	for i, stage in enumerate(members):
		if isinstance(stage, MultiStepStage) and not stage.contract.no_op:
			part = members[i] = copy(stage)
			part._partials = partials.setdefault(segment.start + i, {})
			if i == 0 and segment.stage_step_start is not None:
				part._load_work = load_work
			if i == len(members) - 1 and segment.stage_step_stop is not None:
				part._save_work = publish


def _publish_intermediates(run_context, index, segment, stage, outputs, outgoing):
	"""Write each window before the corresponding working and scratch buffers retire."""
	def publish(state):
		for position, key in enumerate(outputs):
			source = state.working_array if key == "working_array" else state.artifacts[key]
			if key not in outgoing:
				coverage = segment.dataset.full_window().rescope(dtype=source.dtype)
				suffix = "" if key == "working_array" else f"-{position:03d}"
				buffer = run_context.create_intermediate(
					_materialized_shape(coverage, type(source.shape)), source.dtype,
					name=f"segment-{index:03d}{suffix}",
				)
				outgoing[key] = _Intermediate(buffer, coverage)
			window = state.source_window
			if key != "working_array":
				# Scratch starts at this Stage's read origin, after earlier
				# Stages in the same segment have consumed their padding.
				window = _within(window, stage._window(state, read=True))
			outgoing[key]._write(window, source)
	return publish


def _run_directional_pipeline(
	*, segments: tuple[StreamingSegment, ...], buffer_plans: tuple[PipelinePlan, ...],
	stages: list[Stage], run_context, **kwargs,
) -> dict[str, Any]:
	"""Materialize live outputs before running the next directional segment."""

	if len(buffer_plans) > 1:
		reserve_streaming_buffers(
			buffer_plans, run_context.storage,
			window_counts=tuple(len(segment.dataset.frange) for segment in segments),
			prepass_stops=tuple(_center_prepass_stop(segment._stages(stages)) for segment in segments),
		)
	records = []
	intermediates = []
	files = {}
	partials = {}
	transfers = _transfers(segments, stages)
	for index, (segment, plan, transfer) in enumerate(zip(segments, buffer_plans, transfers, strict=True)):
		members, inputs, outputs = transfer
		incoming = {key: files[producer, key] for key, producer in inputs.items()}
		outgoing = {}
		publish = _publish_intermediates(run_context, index, segment, members[-1], outputs, outgoing)
		if len(segments) > 1 or len(segment.dataset.frange) > 1:
			_bind_steps(segment, members, incoming, publish, partials)
		artifacts = _run_streaming_pipeline(
			stages=members, run_context=run_context,
			dataset=segment.dataset, buffer_plan=plan,
			incoming=incoming.get("working_array"),
			incoming_domain=plan.steps[0].input_domain, stage_index_offset=segment.start,
			publish_window=publish if outputs and segment.stage_step_stop is None else None,
			**kwargs,
		)
		records.append({
			**segment._record(), "dataset": CONVERTER.unstructure(segment.dataset),
			"window_results": artifacts["window_results"],
		})
		for source in incoming.values():
			source.buffer.close()
		for key, item in outgoing.items():
			item.buffer.close()
			item.written.clear()
			files[index, key] = item
			intermediates.append({
				"path": str(item.buffer.path), "complete": True,
				"window": CONVERTER.unstructure(item.coverage),
				"layout": type(item.buffer.shape).__name__, "dtype": str(item.buffer.dtype),
				"domain": plan.steps[-1].output_domain.name.lower() if key == "working_array" else None,
				**({"artifact_key": key} if key != "working_array" else {}),
			})
	for index, values in partials.items():
		stages[index]._finalize(values, artifacts)
	artifacts["streaming_segments"] = records
	artifacts["intermediates"] = intermediates
	artifacts["intermediate_directory"] = run_context.intermediate_directory
	artifacts["intermediates_retained"] = run_context.retain_intermediates
	return artifacts


def _intermediate_boundaries(segments, buffer_plans, stages):
	"""Count each NPY file once and each physical window read at its consumer."""
	from lftomo.pipeline.stages.read import _read_window

	boundaries = []
	files = {}
	multi = any(isinstance(stage, MultiStepStage) for stage in stages)
	for index, (members, inputs, outputs) in enumerate(_transfers(segments, stages)):
		segment, plan = segments[index], buffer_plans[index]
		dataset = segment.dataset
		if index and multi:
			traffic = 0
			for window in dataset:
				exist = _read_window(segment, window.with_pad())
				for key, producer in inputs.items():
					spec = files[producer, key]
					traffic += _materialized_shape(exist, spec.layout).nbytes(spec.dtype)
			boundaries[-1]["estimated_read_bytes"] = traffic * (2 if _center_prepass_stop(members) else 1)
		if index == len(segments) - 1:
			break
		coverage = dataset.full_window()
		specs = {"working_array": plan.steps[-1].output_buffer}
		specs.update((r.artifact_key, r.buffer_spec) for r in plan.steps[-1]._step_work or ())
		payload = storage = 0
		for key in outputs:
			spec = files[index, key] = specs[key]
			shape = _materialized_shape(coverage, spec.layout)
			payload += shape.nbytes(spec.dtype)
			storage += FileBackedNPArray.estimated_file_bytes(shape, spec.dtype)
		boundaries.append({
			"segment": index, "after_stage": segment.stop - 1,
			"payload_bytes": payload, "estimated_file_bytes": storage,
		})
	return boundaries


def _existing_ancestor(path: Path) -> Path:
	"""Nearest existing directory, which names the filesystem of a root created lazily."""

	while not path.exists() and path != path.parent:
		path = path.parent
	return path


def _plan_intermediate_storage(
	boundaries: list[dict[str, int]], root: Path,
) -> dict[str, Any]:
	"""Report coexisting NPY bytes and advisory free space before execution."""

	# Completed boundaries remain present until the run context exits, even
	# after their mappings close. Retention changes cleanup, not this peak.
	peak_bytes = sum(boundary["estimated_file_bytes"] for boundary in boundaries)
	result = {
		"root": str(root), "boundaries": boundaries,
		"estimated_peak_bytes": peak_bytes, "available_bytes": None,
		"estimate_basis": "coexisting NPY files including headers; excludes filesystem overhead",
	}
	if not boundaries:
		return result
	log.write(
		"Intermediate storage",
		f"root={root}; boundary file bytes="
		f"{[boundary['estimated_file_bytes'] for boundary in boundaries]}; "
		f"peak coexisting bytes={peak_bytes} (including NPY headers)",
		LOG.INFO,
	)
	# A configured root may be created lazily at first publication.
	try:
		available = shutil.disk_usage(_existing_ancestor(root)).free
	except OSError as error:
		log.write(
			"Intermediate storage", f"Cannot inspect free space for {root}: {error}; proceeding.",
			LOG.WARN,
		)
	else:
		result["available_bytes"] = available
		if available < peak_bytes:
			log.write(
				"Intermediate storage",
				f"Estimated intermediate peak {peak_bytes} bytes exceeds available space "
				f"{available} bytes at {root}; advisory only, proceeding. "
				"Choose --intermediate-root on a larger filesystem if needed.",
				LOG.WARN,
			)
	return result


def _log_skipped_stages(run_index: int, stages, plan) -> None:
	"""Say once that each Stage that changes nothing is skipped; it has no TIME line or events."""
	for stage, step in zip(stages, plan.steps, strict=True):
		if stage.contract.no_op:
			log.write(
				"Plan", f"run {run_index}: {step.index}:{stage.name} changes nothing as configured; it is not executed",
				LOG.INFO,
			)


def _window_artifacts(plan, stages, dataset, scan, initial_artifacts):
	"""Resolve only the handoffs through the last persistent buffer producer."""

	stop = max(step.index for step in plan.steps if step.artifact_requests) + 1
	initial = plan.steps[0].input_buffer
	for window in dataset:
		buffer = None if initial is None else BufferSpec(
			window.internal.with_pad().shape.to(initial.layout), initial.dtype,
		)
		declarations = _declarations(
			stages[:stop], scan, dataset, window, initial_artifacts, buffer,
		)
		yield {
			(index, request.artifact_key): request
			for index, (_, _, _, persistent) in enumerate(declarations) for request in persistent
		}


def _check_shared_memory(
	stages: list[Stage], segments: tuple[StreamingSegment, ...],
	buffer_plans: list[PipelinePlan], window_config: WindowConfig, *,
	whole_selection: bool, retained_bytes: int, scan: Scan, initial_artifacts: dict[str, Any],
) -> tuple[int, dict[str, Any], list[dict[str, int]]]:
	"""Check the peak a run takes from ``/dev/shm`` before its manager starts.

	The manager keeps every shared segment until the run ends, so the peak is
	the replay of all sweeps, plus what overlapping windows keep live: the next
	window's read in a sweep that reads ahead, and the windows the final sweep
	overlaps. A custom executor's whole selection has no center prepass and no
	overlap. Intermediate files on the same tmpfs also remain until the run
	ends, as do the ``retained_bytes`` of earlier candidates. Return the
	intermediate bytes retained on it after this run, the bytes counted for
	the run report's ``shared_memory_check`` and the boundary estimates.
	"""

	sweeps = []
	for index, (segment, plan) in enumerate(zip(segments, buffer_plans, strict=True)):
		pipeline = segment._stages(stages)
		stop = None if whole_selection else _center_prepass_stop(pipeline)
		count = len(segment.dataset.frange)
		declarations = None
		if (count > 1 or stop is not None) and _artifact_keys(plan.steps):
			declarations = _window_artifacts(plan, pipeline, segment.dataset, scan, initial_artifacts)
		sweeps.append(_window_runs(plan, count, stop, declarations))
		if not whole_selection and index == 0:
			buffer_plans[index] = replace(plan, _read_ahead=_reads_ahead(pipeline, plan, segment.dataset))
	planned = _replay_sweeps(buffer_plans, sweeps)
	_writer_start, phase_start, fused = _window_phases(stages[segments[-1].start:segments[-1].stop])

	def overlap_bytes():
		if whole_selection or (phase_start is None and _ReadMode.SECOND not in buffer_plans[0]._read_ahead):
			return 0
		peak = _overlapped_streaming_peak(
			buffer_plans, sweeps, phase=None if phase_start is None else (phase_start, fused),
		)
		return max(0, peak - planned)

	overlap = overlap_bytes()
	intermediate = 0
	on_shm = False
	root = PipelineRunContext.resolve_intermediate_root(window_config.intermediate_root)
	boundaries = _intermediate_boundaries(segments, buffer_plans, stages)
	if boundaries:
		try:
			on_shm = os.stat(_existing_ancestor(root)).st_dev == os.stat("/dev/shm").st_dev
			if on_shm:
				intermediate = sum(boundary["estimated_file_bytes"] for boundary in boundaries)
		except OSError as error:
			log.write(
				"Shared memory",
				f"Cannot compare the filesystem of {root} with /dev/shm: {error}; "
				"intermediate files are left out of the shared-memory peak.",
				LOG.WARN,
			)
	# The bytes this check counts, as the run report's ``shared_memory_check`` records them.
	files = intermediate + retained_bytes
	check = {
		"planned": planned, "overlap": overlap, "intermediate": files,
		"total": planned + overlap + files, "intermediate_on_shm": on_shm,
	}
	try:
		try:
			SharedNPManager.check_capacity(check["total"])
		except MemoryError:
			plan = buffer_plans[0]
			if _ReadMode.SECOND not in plan._read_ahead or not overlap:
				raise
			buffer_plans[0] = replace(plan, _read_ahead=tuple(
				None if mode is _ReadMode.SECOND else mode for mode in plan._read_ahead
			))
			overlap = overlap_bytes()
			check.update(overlap=overlap, total=planned + overlap + files)
			SharedNPManager.check_capacity(check["total"])
			log.write("Read ahead", "Insufficient shared memory for a second raw buffer. "
				"Skipping read-ahead where it needs one.", LOG.WARN)
	except MemoryError as error:
		def amount(count):
			return f"{count} bytes ({count / 1024**2:.1f} MiB)"

		parts = [f"{amount(planned)} of planned shared buffers"]
		if overlap:
			parts.append(f"{amount(overlap)} that overlapping windows keep live")
		if files:
			parts.append(
				f"{amount(files)} of intermediate files under {root}"
				+ (f", {amount(retained_bytes)} of them retained by earlier candidates" if retained_bytes else "")
			)
		raise MemoryError(f"{error}. The peak is {' + '.join(parts)}" + (
			". The intermediate files are on the /dev/shm filesystem, and smaller windows do not "
			"reduce them: put --intermediate-root on another filesystem or narrow the "
			"y_start/y_stop selection" if files else ""
		)) from None
	return (retained_bytes + intermediate if window_config.retain_intermediates else retained_bytes), check, boundaries


def plan_run(recon: Recon, scan_path: str | Path | ResolvedScan,
			backend: Backend | None = None, *, pipeline_root: str | Path = ".",
			calibration_bundle: CalibrationBundleRef | None = None,
			verify_calibration_hashes: bool = True,
			window_config: WindowConfig | None = None,
			source_window: TomoWindow | None = None, whole_selection: bool = False,
			_log_to_output: bool = False, _metadata_root: Path | None = None):
	"""Resolve and validate every candidate before execution; return plans and workers."""
	from lftomo.pipeline.stages.read import _KEPT_ROWS, _retains_rows

	resolved_scan = resolve_scan(scan_path)
	scan = resolved_scan.scan
	backend = backend or NumpyBackend()
	window_config = window_config or WindowConfig()
	runs = expand_recon_sweeps(recon)
	# Construct every resolved Stage before touching calibration or projection
	# payloads. This rejects invalid structures and algorithm-specific parameters
	# for the entire candidate set as one preflight operation.
	preflight_stages = []
	for run in runs:
		preflight = run.recon.model_copy(deep=True)
		_strip_resolution_params(preflight)
		preflight_stages.append([create_stage(config) for config in preflight.pipeline])
	planned = []
	for run, planning_stages in zip(runs, preflight_stages, strict=True):
		if not planning_stages:
			validate_pipeline(planning_stages, scan, backend, mode="complete")
		concrete = run.recon.model_copy(deep=True)
		if len(runs) > 1 and concrete.output_path is not None:
			concrete.output_path = concrete.output_path / run.output_key
		# Streaming can warn during planning. A standalone dry run must not
		# create output directories just to select a log target.
		if _log_to_output:
			log.set_logdir(_output_metadata_root(concrete.output_path, _metadata_root))
		# Capture the rerunnable candidate before calibration resolution removes
		# source-selection directives from the executable copy.
		resolved_document = concrete.model_dump(mode="json")
		run_scan = scan.model_copy(deep=False)
		# Candidates may add metadata keys but must treat shared detector-sized
		# arrays as immutable. Copy only the mapping.
		run_scan.metadata = dict(scan.metadata)
		if not whole_selection:
			segments = resolve_streaming_segments(
				planning_stages, run_scan, window_config, source_window=source_window,
			)
		else:
			# Custom executors own their complete, whole-selection pipeline lifecycle.
			segments = (StreamingSegment(
				0, len(planning_stages),
				resolve_streaming_plan(
					planning_stages, run_scan, window_config, source_window=source_window,
				),
			),)
		planned.append((
			run, concrete, resolved_document, run_scan, segments, planning_stages,
		))
	estimates = [
		_estimated_output_bytes(concrete, segments[-1].dataset)
		for _run, concrete, _document, _scan, segments, _stages in planned
	]
	total_output = sum(estimates)
	limit = recon.candidate_limits.max_estimated_output_bytes
	if total_output > limit:
		raise CandidateLimitError(
			f"candidate outputs are estimated at {total_output} bytes, exceeding "
			f"max_estimated_output_bytes={limit}; narrow the space/output window "
			"or raise the configured limit explicitly"
		)
	prepared = []
	# Intermediate bytes that earlier candidates retain on /dev/shm.
	retained = 0
	for run, concrete, resolved_document, run_scan, segments, planning_stages in planned:
		if _log_to_output:
			log.set_logdir(_output_metadata_root(concrete.output_path, _metadata_root))
		resolution = resolve_calibration(
			run_scan,
			concrete,
			source_window=segments[0].dataset.full_window(),
			pipeline_root=pipeline_root,
			scan_root=resolved_scan.path.parent,
			seeded_bundle=calibration_bundle,
			verify_hashes=verify_calibration_hashes,
		)
		initial_artifacts: dict[str, Any] = {
			"calibration_resolution": resolution.provenance(),
		}
		if resolution.bundle_ref is not None:
			initial_artifacts["calibration_bundle"] = resolution.bundle_ref
		if resolution.compatibility is not None:
			initial_artifacts["calibration_compatibility"] = resolution.compatibility
		stages = [
			planned_stage if isinstance(planned_stage, MultiStepStage) else create_stage(config)
			for planned_stage, config in zip(planning_stages, concrete.pipeline, strict=True)
		]
		for stage, planned_stage in zip(stages, planning_stages, strict=True):
			stage.contract = replace(stage.contract, required_pad=planned_stage.contract.required_pad)
		# Validate every selected complete structure before the first projection
		# Stage runs. Candidate N cannot fail contract validation after candidate
		# N-1 has already produced output.
		dataset = segments[0].dataset
		largest = max(dataset, key=lambda item: item.with_pad().frange.length.nbytes(dataset.dtype))
		workers = concrete.process_workers or min(4, os.cpu_count() or 1)
		# Only the source sweep can carry raw rows. An empty slot declares
		# retention before the first read has a buffer to hand off.
		first_stages = stages[segments[0].start:segments[0].stop]
		source_artifacts = initial_artifacts
		if _retains_rows(first_stages, dataset, prepass=_center_prepass_stop(first_stages) is not None):
			source_artifacts = {**initial_artifacts, _KEPT_ROWS: None}
		complete_plan = validate_pipeline(
			stages,
			run_scan,
			backend,
			available_artifacts=source_artifacts,
			mode="complete",
			enable_aliasing=concrete.buffer_aliasing,
			enable_engine_aliasing=concrete.tomopy_input_aliasing,
			dataset=dataset,
			source_window=largest,
			workers=workers,
		)
		_log_skipped_stages(run.index, stages, complete_plan)
		buffer_plans = []
		resolved_segments = []
		previous = None
		for segment in segments:
			if len(segments) == 1:
				buffer_plans.append(complete_plan)
				resolved_segments.append(segment)
				break
			dataset = segment.dataset if previous is None else replace(
				segment.dataset, dtype=previous.output_buffer.dtype,
			)
			largest = max(dataset, key=lambda item: item.with_pad().frange.length.nbytes(dataset.dtype))
			input_buffer = None if previous is None else BufferSpec(
				largest.with_pad().frange.length.to(previous.output_buffer.layout), dataset.dtype,
			)
			plan = validate_pipeline(
				segment._stages(stages), run_scan, backend,
				available_artifacts=source_artifacts if previous is None else initial_artifacts, mode="fragment",
				initial_buffer=input_buffer,
				initial_domain=None if previous is None else previous.output_domain,
				enable_aliasing=concrete.buffer_aliasing,
				enable_engine_aliasing=concrete.tomopy_input_aliasing,
				dataset=dataset, source_window=largest, workers=workers,
			)
			previous = plan.steps[-1]
			if segment.stop < len(stages) or segment.stage_step_stop is not None:
				# Check complete published coverage, not only the largest chunk:
				# e.g. helical cropping may be zero in the first Theta window.
				full_window = dataset.full_window()
				full_output = None if input_buffer is None else BufferSpec(
					full_window.with_pad().frange.length.to(input_buffer.layout), input_buffer.dtype,
				)
				role = _intermediate_request(full_output).role if full_output is not None else None
				for stage in segment._stages(stages):
					request = stage.output_request(_StageInput(
						full_output, role, run_scan, dataset, full_window, initial_artifacts, stage,
					))
					if request is not None:
						full_output, role = request.buffer_spec, request.role
					full_window = stage.output_window(full_window)
				published = dataset.full_window().with_pad().frange.length.to(full_output.layout)
				if full_output.shape != published:
					raise WindowPlanError(
						f"{stages[segment.stop - 1].name} changes the materialized shape "
						"before a direction boundary; transformed intermediates are not supported",
					)
			buffer_plans.append(plan)
			resolved_segments.append(replace(segment, dataset=dataset))
		retained, initial_artifacts["shared_memory_check"], boundaries = _check_shared_memory(
			stages, tuple(resolved_segments), buffer_plans, window_config,
			whole_selection=whole_selection, retained_bytes=retained,
			scan=run_scan, initial_artifacts=initial_artifacts,
		)
		if any(isinstance(stage, MultiStepStage) for stage in stages):
			initial_artifacts["intermediate_storage"] = {"boundaries": boundaries}
		prepared.append((
			run, concrete, resolved_document, run_scan, initial_artifacts, stages,
			tuple(resolved_segments), tuple(buffer_plans),
		))
	return prepared, workers


@_preserve_logdir()
def run_reconstruction(pipeline_path: str | Path, scan_path: str | Path | ResolvedScan,
			output_path: str | Path | None = None, backend: Backend | None = None, *,
			calibration_bundle: CalibrationBundleRef | None = None,
			verify_calibration_hashes: bool = True,
			state_executor: PipelineStateExecutor | None = None,
			stage_observer: StageObserver | None = None,
			execution_observer: ExecutionSpanObserver | None = None,
			window_config: WindowConfig | None = None,
			source_window: TomoWindow | None = None,
			json_output: str | Path | None = None,
			metadata_root: str | Path | None = None) -> list[RunResult]:
	"""Execute runs, optionally using a canonical window instead of read bounds.

	Without an output path, metadata_root directs the run record and operator
	log to a directory without enabling volume writes.
	"""
	recon, resolved_pipeline_path = load_recon(pipeline_path)
	resolved_scan = resolve_scan(scan_path)
	if output_path is not None:
		recon.output_path = Path(output_path).resolve()
	elif recon.output_path is not None and not recon.output_path.is_absolute():
		recon.output_path = (Path.cwd() / recon.output_path).resolve()
	if metadata_root is not None:
		metadata_root = Path(metadata_root).resolve()
	backend = backend or NumpyBackend()
	window_config = window_config or WindowConfig()
	prepared, workers = plan_run(
		recon, resolved_scan, backend, pipeline_root=resolved_pipeline_path.parent,
		calibration_bundle=calibration_bundle, verify_calibration_hashes=verify_calibration_hashes,
		window_config=window_config, source_window=source_window,
		whole_selection=state_executor is not None, _log_to_output=True, _metadata_root=metadata_root,
	)
	intermediate_root = PipelineRunContext.resolve_intermediate_root(window_config.intermediate_root)
	libtomo = collect_libtomo_identity()
	if json_output is not None:
		json_output = Path(json_output).resolve()
	results = []
	for (
		run, concrete, resolved_document, run_scan, initial_artifacts, stages,
		segments, buffer_plans,
	) in prepared:
		with _record_run(
			run, concrete.output_path, initial_artifacts, json_output, metadata_root=metadata_root,
		) as (record_path, manifest_path, record):
			# Check each candidate immediately before execution so retained files
			# from earlier candidates are reflected in the filesystem's free space.
			boundaries = initial_artifacts.get("intermediate_storage", {}).get("boundaries")
			if boundaries is None:
				boundaries = _intermediate_boundaries(segments, buffer_plans, stages)
			initial_artifacts["intermediate_storage"] = _plan_intermediate_storage(boundaries, intermediate_root)
			dataset = segments[-1].dataset
			resolved_metadata = resolved_document.setdefault("metadata", {})
			resolved_metadata["streaming_dataset"] = CONVERTER.unstructure(dataset)
			resolved_metadata["streaming_segments"] = [{
				**segment._record(),
				"dataset": CONVERTER.unstructure(segment.dataset),
			} for segment in segments]
			resolved_metadata["intermediate_storage"] = initial_artifacts["intermediate_storage"]
			with _record_bac_failure(concrete.output_path), PipelineRunContext(
				enable_aliasing=concrete.buffer_aliasing,
				enable_engine_aliasing=concrete.tomopy_input_aliasing,
				max_workers=workers,
				worker_timeout_seconds=concrete.worker_timeout_seconds,
				intermediate_root=intermediate_root,
				retain_intermediates=window_config.retain_intermediates,
			) as run_context:
				if state_executor is not None:
					if len(dataset.frange) != 1:
						raise ValueError(
							"custom state executors are whole-volume-only; windowed prefix-cache "
							"semantics remain deferred",
						)
					state = PipelineState(
						working_array=np.empty((0,), dtype=np.float32),
						scan=run_scan,
						recon=concrete,
						artifacts={
							**initial_artifacts,
							"streaming_dataset": CONVERTER.unstructure(dataset),
							"timings": [],
						},
						backend=backend,
						storage=run_context.storage,
						executor=run_context.executor,
						dataset=dataset,
						source_window=next(iter(dataset)),
					)
					state = state_executor(state, tuple(stages), tuple(concrete.pipeline), buffer_plans[0])
					_record_window(record, state.source_window, state.artifacts, stages, 0)
					# Experiment-managed arrays belong to the run context. Do not return
					# handles after its manager has shut down; only durable/ordinary
					# artifacts cross the trial boundary.
					artifacts = {
						key: _detached_artifact(value)
						for key, value in state.artifacts.items()
						if not isinstance(value, ManagedBuffer)
					}
					# Prefix-cache acceptance needs the same run-owned lifecycle ledger
					# returned by the ordinary driver. Capture it before the manager exits;
					# managed handles themselves remain deliberately excluded above.
					allocation_events = getattr(run_context.storage, "allocation_events", ())
					artifacts["allocation_events"] = [dict(event) for event in allocation_events]
					physical = {
						event["name"]: int(event["bytes"])
						for event in allocation_events if event["action"] == "allocate"
					}
					artifacts["measured_shared_memory_bytes"] = sum(physical.values())
				else:
					artifacts = _run_directional_pipeline(
						stages=stages, concrete=concrete, run_scan=run_scan,
						initial_artifacts=initial_artifacts, backend=backend,
						run_context=run_context, segments=segments, buffer_plans=buffer_plans,
						stage_observer=stage_observer,
						execution_observer=execution_observer, record=record,
					)
				artifacts["run_record"] = record_path
				results.append(RunResult(
					run.index,
					run.parameters,
					concrete.output_path,
					artifacts,
					candidate_key=run.candidate_key,
					resolved_recon=resolved_document,
				))
			if concrete.output_path is not None:
				bac_qc = _bac_qc_records(artifacts)
				if bac_qc:
					artifacts["bac_qc_path"] = _write_bac_qc(
						concrete.output_path, bac_qc, complete=True,
					)
				with manifest_path.open("w", encoding="utf-8") as stream:
					yaml.safe_dump({
						"resolved_recon": resolved_document,
						"streaming_dataset": CONVERTER.unstructure(dataset),
						"streaming_segments": resolved_metadata["streaming_segments"],
						"intermediates": artifacts.get("intermediates", []),
						"intermediate_storage": initial_artifacts["intermediate_storage"],
						"intermediates_retained": window_config.retain_intermediates,
						"runtime": {
							"libtomo": None if libtomo is None else libtomo.model_dump(mode="json"),
						},
					}, stream, sort_keys=False)
				artifacts["recon_run"] = manifest_path
	return results


def _json_value(value: Any) -> Any:
	if hasattr(value, "model_dump"):
		return value.model_dump(mode="json")
	if isinstance(value, TomoWindow):
		return CONVERTER.unstructure(value)
	if isinstance(value, Path):
		return str(value)
	if isinstance(value, dict):
		return {str(key): _json_value(item) for key, item in value.items()}
	if isinstance(value, (list, tuple)):
		return [_json_value(item) for item in value]
	if isinstance(value, np.ndarray):
		return value.tolist()
	if isinstance(value, np.generic):
		return value.item()
	return value


def _stage_module_option(*, expose_value=False):
	def load(ctx, param, modules):
		try:
			_load_stage_modules(modules)
		except (ImportError, TypeError, ValueError) as error:
			raise click.BadParameter(str(error)) from error
		return modules

	return click.option(
		"--stage-module", "stage_modules", multiple=True, callback=load, expose_value=expose_value,
		help="Import a trusted Python module that registers Stages before config validation. Repeatable.",
	)


@click.command()
@_stage_module_option()
@click.argument("pipeline_path", type=click.Path(path_type=Path))
@click.argument("scan_path", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--output", "output_path", type=click.Path(path_type=Path), help="Override Recon.output_path.")
@click.option("--gpu", is_flag=True, help="Declare that the selected runtime provides CUDA support.")
@click.option("--json-output", type=click.Path(path_type=Path, dir_okay=False),
	help="Also append each run record to this JSON Lines file.")
@click.option("--window-rows", type=click.IntRange(min=1), help="Machine-selected core rows per window.")
@click.option("--window-theta", type=click.IntRange(min=1), help="Projections per Theta window (defaults to --window-rows in bounded runs).")
@click.option("--window-columns", type=click.IntRange(min=1), help="Columns per X window.")
@click.option("--window-axis", type=click.Choice(["Y", "Theta", "X"]), default="Y",
	help="Default direction; Stage requirements and preferences take precedence.")
@click.option("--intermediate-root", type=click.Path(file_okay=False, path_type=Path),
	help="Directory for fresh run-owned intermediate arrays (defaults to system temporary storage).")
@click.option("--retain-intermediates", is_flag=True, help="Keep intermediate arrays after success or failure.")
def main(pipeline_path: Path, scan_path: Path, output_path: Path | None,
			gpu: bool, json_output: Path | None, window_rows: int | None,
			window_theta: int | None, window_columns: int | None, window_axis: str,
			intermediate_root: Path | None, retain_intermediates: bool) -> None:
	"""Execute PIPELINE_PATH (or a bundled template name) for SCAN_PATH."""
	backend = Backend(name="numpy", supports_gpu=True) if gpu else NumpyBackend()
	results = run_reconstruction(
		pipeline_path, scan_path, output_path, backend, json_output=json_output,
		window_config=WindowConfig(
			rows=window_rows, theta=window_theta, columns=window_columns, axis=window_axis,
			intermediate_root=intermediate_root,
			retain_intermediates=retain_intermediates,
		),
	)
	with _preserve_logdir():
		for result in results:
			record = result.artifacts["run_record"]
			log.set_logdir(record.parent)
			log.write("Run", f"run {result.index} [{result.candidate_key[:16]}]: {record}", LOG.STATUS)


if __name__ == "__main__":
	main()
