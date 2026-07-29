"""Tier-2 numerical reproduction and bounded-memory comparison helpers."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import hashlib
from importlib.metadata import PackageNotFoundError, version as package_version
import os
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory, gettempdir
from typing import Any

import numpy as np
import tifffile as tf

from lftomo.angles import angles_from_indices
from lftomo.config import Recon, Scan, TIFFStackProjections, UniformAngleSource
from lftomo.pipeline import DataDomain, Pipeline, PipelineRunContext, PipelineState, WindowConfig
from lftomo.pipeline.runtime import tomopy_numpy_incompatible
from lftomo.pipeline.stages import HelicalIndexRemapStage, TIFFStackReadStage, create_stage
from lftomo.pipeline.stages.normalize import _normalize_with_maps
from lftomo.runner import (
	ResolvedScan, _LEGACY_COMPONENTS, _load_yaml, _resolve_path, load_scan, run_reconstruction,
)
from lftomo.util.converter import CONVERTER
from lftomo.util.io import _read_tiff_files, _tiff_window_sources
from lftomo.util.shapes import ChunkGrid, Interval, ProjOrder, Theta, Y
from lftomo.util.window import CTFov, TomoDataSet, TomoWindow


class ReferenceNotReproducible(RuntimeError):
	"""The archived metadata records that the exact producer or input is absent."""


class RuntimeEnvironmentError(RuntimeError):
	"""The numerical runtime violates the reconstruction environment contract."""


def _validate_tomopy_numpy_runtime() -> None:
	"""Reject only the TomoPy/NumPy pairing known to be incompatible."""

	try:
		tomopy_version = package_version("tomopy")
	except PackageNotFoundError as error:
		raise RuntimeEnvironmentError(
			"TomoPy is required for Tier-2 numerical reproduction. "
			"Recreate the environment.yml runtime."
		) from error
	if tomopy_numpy_incompatible(np.__version__, tomopy_version):
		raise RuntimeEnvironmentError(
			f"NumPy {np.__version__} requires TomoPy >=1.15.3; "
			f"found TomoPy {tomopy_version}. Recreate the environment.yml runtime."
		)


@dataclass(frozen=True)
class NumericalTolerance:
	"""Scale-independent acceptance thresholds for frozen historical outputs."""

	max_nrmse: float = 0.15
	min_correlation: float = 0.95
	max_normalized_bias: float = 0.05


@dataclass(frozen=True)
class SliceComparison:
	slice: int
	file: str
	sha256: str
	nrmse: float
	correlation: float
	normalized_bias: float
	passed: bool


@dataclass(frozen=True)
class ReferenceReport:
	dataset: str
	producer: str
	pipeline: str
	window: Interval
	core_window: Interval
	layout: str
	theta_batch_size: int | None
	tolerance: NumericalTolerance
	comparisons: tuple[SliceComparison, ...]

	@property
	def passed(self) -> bool:
		return all(item.passed for item in self.comparisons)

	def as_dict(self) -> dict[str, Any]:
		result = asdict(self)
		result["window"] = CONVERTER.unstructure(self.window)
		result["core_window"] = CONVERTER.unstructure(self.core_window)
		result["passed"] = self.passed
		return result


def sha256_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
	"""Hash a potentially multi-gigabyte reference without loading it at once."""
	digest = hashlib.sha256()
	with path.open("rb") as stream:
		while chunk := stream.read(chunk_bytes):
			digest.update(chunk)
	return digest.hexdigest()


def checksum_manifest(path: Path) -> dict[str, str]:
	"""Parse a sha256sum-compatible reference manifest."""
	entries = {}
	for line in path.read_text(encoding="utf-8").splitlines():
		if not line.strip():
			continue
		digest, relative = line.split(maxsplit=1)
		if len(digest) != 64:
			raise ValueError(f"invalid SHA-256 entry in {path}: {line!r}")
		entries[relative.lstrip("* ")] = digest
	return entries


def compare_slice(generated: np.ndarray, reference_path: Path,
			tolerance: NumericalTolerance, tile_rows: int = 256) -> SliceComparison:
	"""Compare one generated slice to a TIFF using bounded-memory row tiles."""
	reference = tf.memmap(reference_path, mode="r")
	generated = np.asarray(generated)
	if generated.shape != reference.shape:
		raise ValueError(
			f"shape mismatch for {reference_path.name}: {generated.shape} != {reference.shape}"
		)
	count = generated.size
	sse = sum_ref = sum_gen = sum_ref2 = sum_gen2 = sum_cross = 0.0
	minimum = np.inf
	maximum = -np.inf
	for start in range(0, generated.shape[0], tile_rows):
		stop = min(start + tile_rows, generated.shape[0])
		actual = np.asarray(generated[start:stop], dtype=np.float64)
		expected = np.asarray(reference[start:stop], dtype=np.float64)
		difference = actual - expected
		sse += float(np.sum(difference * difference))
		sum_ref += float(np.sum(expected))
		sum_gen += float(np.sum(actual))
		sum_ref2 += float(np.sum(expected * expected))
		sum_gen2 += float(np.sum(actual * actual))
		sum_cross += float(np.sum(expected * actual))
		minimum = min(minimum, float(np.min(expected)))
		maximum = max(maximum, float(np.max(expected)))
	dynamic_range = maximum - minimum
	if not np.isfinite(dynamic_range) or dynamic_range <= 0:
		raise ValueError(f"reference has no finite dynamic range: {reference_path}")
	nrmse = np.sqrt(sse / count) / dynamic_range
	bias = abs(sum_gen - sum_ref) / count / dynamic_range
	ref_variance = sum_ref2 - sum_ref * sum_ref / count
	gen_variance = sum_gen2 - sum_gen * sum_gen / count
	denominator = np.sqrt(max(ref_variance, 0) * max(gen_variance, 0))
	correlation = (sum_cross - sum_ref * sum_gen / count) / denominator if denominator else 0.0
	passed = bool(
		nrmse <= tolerance.max_nrmse
		and correlation >= tolerance.min_correlation
		and bias <= tolerance.max_normalized_bias
	)
	return SliceComparison(
		slice=-1,
		file=reference_path.name,
		sha256="",
		nrmse=float(nrmse),
		correlation=float(correlation),
		normalized_bias=float(bias),
		passed=passed,
	)


def _reference_file(archive: Path, slice_index: int) -> Path:
	matches = [path for path in (archive / "recon").glob("*.tif*") if str(slice_index) in path.stem]
	if len(matches) != 1:
		raise ValueError(f"expected one reference TIFF for slice {slice_index}, found {matches}")
	return matches[0]


def _processing_halo(recon) -> int:
	values = [0]
	for stage in recon.pipeline:
		for name in ("window_size", "chunk_overlap"):
			value = stage.params.get(name)
			if isinstance(value, int):
				values.append(value)
	if any(stage.algorithm in {"bronnikov_aided", "bac"} for stage in recon.pipeline):
		values.append(12)
	return max(values)


def aligned_producer_window(selected: list[int] | tuple[int, ...], row_count: int,
			chunk_size: int, overlap: int, start: int = 0) -> tuple[Interval, Interval]:
	"""Return the producer chunk and retained core containing selected detector rows."""
	if not selected:
		raise ValueError("selected detector rows cannot be empty")
	first, last = min(selected), max(selected)
	grid = ChunkGrid(
		size=chunk_size,
		stride=chunk_size - 2 * overlap,
		length=row_count - start,
		tail="clamp",
		halo=overlap,
	)
	index = grid.index_of(first - start)
	window, core = grid[index]
	window_start, window_stop = start + window.start, start + window.stop
	core_start, core_stop = start + core.start, start + core.stop
	if first < core_start or last >= core_stop:
		raise ValueError(
			f"selected rows [{first}, {last + 1}) do not fit one producer core "
			f"[{core_start}, {core_stop})"
		)
	return Y.interval(window_start, window_stop), Y.interval(core_start, core_stop)


def _cap_parallelism(recon, workers: int = 2) -> None:
	"""Avoid multiplying large row windows across producer-era worker counts."""
	recon.process_workers = min(recon.process_workers or workers, workers)
	for stage in recon.pipeline:
		if isinstance(stage.params.get("processes"), int):
			stage.params["processes"] = min(stage.params["processes"], workers)
		if isinstance(stage.params.get("ncore"), int):
			stage.params["ncore"] = min(stage.params["ncore"], workers)


@dataclass(frozen=True)
class _HelicalInput:
	"""The raw acquisition and the remapped transmission have different coordinates."""

	raw: TomoWindow
	reader: TIFFStackReadStage
	remap: HelicalIndexRemapStage
	gain: Path
	dark: Path
	dataset: TomoDataSet


def _helical_input(stages, write, scan, root, available, selected) -> _HelicalInput:
	"""Resolve the R2.54 read/normalize/remap prefix into a bounded source."""
	read, normalize, remap = stages[:3]
	if (normalize["kind"], normalize["algorithm"]) != ("normalize", "helical_pre_gain_dark") or (
		remap["kind"], remap["algorithm"]
	) != ("helical_correct", "index_remap"):
		raise ValueError("expected R2.54 helical normalization followed by index remapping")
	params = read["params"]
	maps = normalize["params"]
	geometry = remap["params"]
	start, count = params["window_start"], params["window_count"]
	first = write["params"]["start"]
	if available != list(range(first, first + len(available))):
		raise ValueError("helical slice identifiers must match the archived writer")
	if params["source_projection_count"] != scan.n_projections or geometry["detector_rows"] != scan.detector.rows:
		raise ValueError("helical archive dimensions differ from scan.yaml")
	if not isinstance(scan.acquisition.angle_source, UniformAngleSource) or not params["theta_endpoint"]:
		raise ValueError("R2.54 helical windows require uniform endpoint-inclusive angles")
	if geometry["projection_start"] != 0 or count != geometry["projections_per_rotation"]:
		raise ValueError("expected one complete helical rotation with local projection indices")
	active = maps["active_calibration"]
	if active not in ("pre", "post") or maps["pre_subtracted"]:
		raise ValueError("expected an unsubtracted pre or post helical calibration")
	raw = TomoWindow.from_bounds(scan.projection_shape(), theta=(start, start + count))
	# The archived producer reconstructs one turn from zero, even though the
	# corresponding files are thousands of projections into the acquisition.
	angles = angles_from_indices(
		np.asarray(raw.internal.int_iter("Theta")), planned_count=raw.shape.Theta,
		rotation_start_deg=params["theta_start_degrees"], rotation_end_deg=params["theta_stop_degrees"],
	)
	degrees = params["theta_stop_degrees"] - params["theta_start_degrees"]
	dataset = TomoDataSet.from_range(
		CTFov(raw.shape.Theta, degrees, 1), ProjOrder(raw.shape.Theta, len(available), raw.shape.X),
		Y.drange(selected[0] - first, selected[-1] - first + 1, len(selected)),
		dtype=np.float32, angles=angles, acquisition_indices=np.asarray(raw.int_iter("Theta")),
	)
	# The expanded producer record predates the explicit negative-log Stage.
	# These are the executed copy's minus-log and reconstruction filter.
	stages[:3] = [{"kind": "phase", "algorithm": "negative_log", "params": {"epsilon": None}}]
	gridrec = next(stage["params"] for stage in stages if (stage["kind"], stage["algorithm"]) == ("recon", "gridrec"))
	if gridrec.pop("angular_range_degrees") != degrees:
		raise ValueError("helical gridrec and source angular ranges differ")
	gridrec.setdefault("filter_name", "butterworth")
	gridrec.setdefault("filter_parameters", [0.2, 2])
	return _HelicalInput(
		raw, TIFFStackReadStage(pattern=params["pattern"]),
		HelicalIndexRemapStage(
			going_up=geometry["going_up"],
			pitch_px_per_projection=(raw.shape.Y + 1) / geometry["detector_height_traversal_projections"],
		),
		_resolve_path(maps[f"{active}_gain"], root), _resolve_path(maps[f"{active}_dark"], root), dataset,
	)


def _materialize_helical(scan: Scan, source: _HelicalInput, window: TomoWindow, context: PipelineRunContext):
	"""Gather only the requested diagonal rows into a managed transmission buffer."""
	raw = source.raw
	files = source.reader._source_files(scan.projections)
	if len(files) != scan.n_projections:
		raise ValueError(f"expected {scan.n_projections} helical projections, found {len(files)}")
	shape, dtype, sources = _tiff_window_sources(files[raw.axis_slice("Theta")], raw.internal)
	if shape != raw.shape:
		raise ValueError("helical projection shape differs from scan.yaml")
	gain, dark = (tf.memmap(path, mode="r") for path in (source.gain, source.dark))
	if gain.shape != dark.shape or gain.shape != (raw.shape.Y, raw.shape.X):
		raise ValueError("helical calibration shape differs from scan.yaml")
	_, shifts, start, stop = source.remap.output_geometry(
		raw.shape, source.remap.params.pitch_px_per_projection, raw.internal,
	)
	# The upward producer anchors the *whole frozen chunk* at the bottom.
	# Selecting just its first slice must not move that slice to the last row.
	if stop - start < source.dataset.physical_shape.Y:
		raise ValueError("helical output chunk exceeds the valid detector rows")
	anchor = stop - source.dataset.physical_shape.Y if source.remap.params.going_up else start
	target = context.storage.allocate(window.internal.shape, window.work_dtype, role="helical_transmission")
	plane = window.internal.rescope(shape=Theta(1))
	scratch = context.storage.allocate(plane.shape, dtype.newbyteorder("="), role="helical_raw_rows")
	try:
		for index, shift, file in zip(window.internal.int_iter("Theta"), shifts, sources, strict=True):
			rows = plane.rescope(pos=Y(int(anchor + window.pos.Y + shift)))
			_read_tiff_files(scratch, rows, raw.shape, Theta.drange(0, plane.shape.Theta, 1), [file])
			image = scratch.array()[0]
			if not dtype.isnative:
				image.byteswap(inplace=True)
			selection = rows.axis_slice("Y")
			target.array()[index] = _normalize_with_maps(
				image.astype(np.float32), np.asarray(gain[selection], dtype=np.float32),
				np.asarray(dark[selection], dtype=np.float32), False,
			)
	finally:
		context.storage.retire(scratch)
	return target


def _run_helical_reference(scan, recon, source, scratch_root):
	with PipelineRunContext(max_workers=recon.process_workers, intermediate_root=scratch_root) as context:
		window = source.dataset.full_window()
		state = PipelineState(
			working_array=_materialize_helical(scan, source, window, context), scan=scan, recon=recon,
			storage=context.storage, executor=context.executor, dataset=source.dataset,
			source_window=window, domain=DataDomain.TRANSMISSION,
		)
		Pipeline(
			[create_stage(config) for config in recon.pipeline],
			initial_layout=state.layout, initial_domain=state.domain,
		).run(state)


def _adapt_archive_stages(stages, producer: str, root: Path) -> None:
	"""Apply producer defaults omitted by the original records, preserving explicit values."""
	for stage in stages:
		key = stage["kind"], stage["algorithm"]
		params = stage.setdefault("params", {})
		if key == ("recon", "gridrec"):
			# Layout is now supplied by the bound buffer, angles by the acquisition.
			if params.pop("sinogram_order", False) or not params.pop("angle_endpoint", True):
				raise ValueError("unsupported archived gridrec layout or angle convention")
			if producer == "phase_contrast":
				params.setdefault("edge_buffer_input", True)
				params.setdefault("circle_mask", False)
		elif key in (("normalize", "theta_switch"), ("normalize", "taper_blended")):
			params.setdefault("floor_nonpositive", True)
			for name in _LEGACY_COMPONENTS:
				if params.get(name) is not None:
					params[name] = str(_resolve_path(params[name], root))
		elif key == ("phase", "bronnikov_aided"):
			params.setdefault("clip_input" if producer == "phase_contrast" else "floor_output_nonpositive", True)
		elif key[0] == "write":
			raise ValueError("only a terminal archive writer is supported")


def _archive_pipeline(
		path: Path, scan: Scan, dataset: str, producer: str, available, selected,
) -> tuple[Recon, _HelicalInput | None]:
	"""Translate the frozen producer vocabulary once, before Stage validation."""
	document = _load_yaml(path)
	identity = document["metadata"]
	if (identity["dataset"], identity["producer"]) != (dataset, producer) or scan.metadata["dataset"] != dataset:
		raise ValueError(f"scan, archive and expanded pipeline must match {dataset}/{producer}")
	if (dataset, producer) not in {
		("striping_tiff", "r254"), ("helical_tiff", "r254"), ("phase_contrast_tiff", "phase_contrast"),
	}:
		raise ValueError(f"no executable archive recipe for {dataset}/{producer}")
	stages = document["pipeline"]
	read, write = stages[0], stages[-1]
	if (read["kind"], read["algorithm"]) != ("read", "tiff_stack") or not isinstance(
		scan.projections, TIFFStackProjections,
	):
		raise ValueError(f"{dataset}/{producer} requires a TIFF stack")
	if (write["kind"], write["algorithm"]) != ("write", "tiff_slices"):
		raise ValueError("expected an archived TIFF slice writer")
	root = path.parents[2]
	params = read["params"]
	if _resolve_path(params.pop("path"), root) != scan.projections.path.resolve():
		raise ValueError("archived projection path differs from scan.yaml")
	# Only the harness chooses where and how to write the comparison slices.
	stages.pop()
	helical = None
	if dataset == "helical_tiff":
		helical = _helical_input(stages, write, scan, root, available, selected)
	elif producer == "r254":
		if (params.pop("theta_start_degrees"), params.pop("theta_stop_degrees")) != (
			scan.acquisition.rotation_start_deg, scan.acquisition.rotation_end_deg,
		):
			raise ValueError("archived rotation differs from scan.yaml")
		params["projection_count"] = params.pop("theta_count")

	_adapt_archive_stages(stages, producer, root)
	stages.append({"kind": "write", "algorithm": "tiff_slices", "params": {
		"naming_template": "rec_{slice:05d}.tif", "slice_start": 0 if helical is None else write["params"]["start"],
	}})
	recon = Recon(pipeline=stages, metadata=identity)
	_cap_parallelism(recon)
	return recon, helical


def _check_provenance(metadata: dict[str, Any]) -> None:
	input_metadata = metadata.get("input") or {}
	if input_metadata.get("recovered_input_note"):
		raise ReferenceNotReproducible(str(input_metadata["recovered_input_note"]))
	source_metadata = metadata.get("source") or {}
	provenance_note = str(source_metadata.get("provenance_note", ""))
	exact_producer_unavailable = source_metadata.get("exact_producer_available") is False
	legacy_unversioned_copy = (
		"surviving_copy_modified_at" in source_metadata
		and "modified after" in provenance_note.lower()
	)
	if exact_producer_unavailable or legacy_unversioned_copy:
		reason = source_metadata.get("reproduction_note") or provenance_note
		raise ReferenceNotReproducible(str(reason))


def _reference_selection(metadata, producer, slices):
	available = metadata["reference_selection"]["slices"]
	selected = list(available if slices is None else slices)
	if not selected:
		raise ValueError("reference selection must not be empty")
	if selected != list(range(min(selected), max(selected) + 1)):
		raise ValueError("Tier-2 reference selection must be a contiguous row window")
	if not set(selected).issubset(available):
		raise ValueError("requested slices are outside the frozen reference selection")
	if metadata["producer"] != producer:
		raise ValueError("archive producer does not match the requested producer")
	return available, selected


def _compare_output(archive, output, selected, tolerance, diagnostics) -> tuple[SliceComparison, ...]:
	manifest = checksum_manifest(archive / "recon.sha256")
	comparisons = []
	for slice_index in selected:
		reference_path = _reference_file(archive, slice_index)
		relative = str(reference_path.relative_to(archive))
		expected_digest = manifest.get(relative)
		if expected_digest is None:
			raise ValueError(f"reference checksum missing for {relative}")
		digest = sha256_file(reference_path)
		if digest != expected_digest:
			raise ValueError(f"reference checksum mismatch for {relative}")
		generated = output / f"rec_{slice_index:05d}.tif"
		comparison = compare_slice(tf.memmap(generated, mode="r"), reference_path, tolerance)
		if diagnostics is not None:
			diagnostics.mkdir(parents=True, exist_ok=True)
			# Exclusive creation also protects frozen TIFFs reached through links.
			with generated.open("rb") as src, (diagnostics / f"unified_{slice_index:05d}.tif").open("xb") as dst:
				copyfileobj(src, dst)
		comparisons.append(replace(comparison, slice=slice_index, sha256=digest))
	return tuple(comparisons)


def run_reference_archive(root: str | Path, producer: str,
			tolerance: NumericalTolerance | None = None,
			slices: list[int] | tuple[int, ...] | None = None,
			theta_batch_size: int | None = None,
			generated_output_dir: str | Path | None = None) -> ReferenceReport:
	"""Run the matching expanded pipeline and compare with immutable producer TIFFs."""
	root = Path(root)
	archive = root / "reference" / producer
	metadata = _load_yaml(archive / "metadata.yaml")
	_check_provenance(metadata)
	_validate_tomopy_numpy_runtime()
	available, selected = _reference_selection(metadata, producer, slices)
	pipeline_path = archive / "pipeline.yaml"
	scan, scan_path = load_scan(root / "scan.yaml")
	recon, helical = _archive_pipeline(pipeline_path, scan, metadata["dataset"], producer, available, selected)
	batch_size = None
	if helical is not None:
		window = helical.raw.interval("Theta")
		core_window = Theta.interval(selected[0], selected[-1] + 1)
		layout = "helical_projection"
	else:
		layout = "projection"
		batch_size = theta_batch_size or int(os.environ.get("LFTOMO_REFERENCE_THETA_BATCH", "4"))
		producer_core = None
		if producer == "phase_contrast":
			read = recon.pipeline[0]
			chunk, producer_core = aligned_producer_window(
				selected, scan.detector.projection_shape().Y,
				int(read.params["sinogram_chunk_size"]), int(read.params.get("chunk_overlap", 0)),
			)
			halo = (selected[0] - chunk.start.Y, chunk.stop.Y - selected[-1] - 1)
		else:
			halo = _processing_halo(recon)
		source_window = TomoWindow.from_bounds(
			scan.projection_shape(), y=(selected[0], selected[-1] + 1), halo=halo,
		)
		window = source_window.with_pad().interval("Y")
		core_window = producer_core or source_window.interval("Y")
	scratch_root = Path(os.environ.get("LFTOMO_TIER2_SCRATCH", gettempdir()))
	diagnostics = None if generated_output_dir is None else Path(generated_output_dir).resolve()
	for destination in (scratch_root.resolve(), diagnostics):
		if destination is not None and destination.is_relative_to(archive.resolve()):
			raise ValueError("generated output must be outside the immutable reference archive")
	scratch_root.mkdir(parents=True, exist_ok=True)
	with TemporaryDirectory(prefix=".lftomo-reference-", dir=scratch_root) as temporary:
		output = Path(temporary) / "recon"
		if helical is not None:
			recon.output_path = output
			_run_helical_reference(scan, recon, helical, scratch_root)
		else:
			resolved_pipeline = Path(temporary) / "pipeline.yaml"
			resolved_pipeline.write_text(recon.to_yaml(), encoding="utf-8")
			run_reconstruction(
				resolved_pipeline, ResolvedScan(scan, scan_path), output,
				source_window=source_window,
				window_config=WindowConfig(axis="Theta", theta=batch_size, rows=1, intermediate_root=scratch_root),
			)
		tolerance = tolerance or NumericalTolerance()
		comparisons = _compare_output(archive, output, selected, tolerance, diagnostics)
		return ReferenceReport(
			dataset=str(metadata["dataset"]),
			producer=producer,
			pipeline=str(pipeline_path.resolve()),
			window=window,
			core_window=core_window,
			layout=layout,
			theta_batch_size=batch_size,
			tolerance=tolerance,
			comparisons=comparisons,
		)
