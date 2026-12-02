"""Tier-2 numerical reproduction and bounded-memory comparison helpers."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
from importlib.metadata import PackageNotFoundError, version as package_version
import os
from pathlib import Path
from tempfile import TemporaryDirectory, gettempdir
from typing import Any

import numpy as np
import tifffile as tf
import yaml

from lftomo.config import StageConfig
from lftomo.pipeline import WindowConfig
from lftomo.pipeline.runtime import tomopy_numpy_incompatible
from lftomo.runner import ResolvedScan, _LEGACY_COMPONENTS, _resolve_path, load_recon, load_scan, run_reconstruction
from lftomo.util.converter import CONVERTER
from lftomo.util.shapes import ChunkGrid, Interval, Y
from lftomo.util.window import TomoWindow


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


_TEMPLATES = {
	"b10_recon": "b10-recon-canonical",
	"r254": "r254-canonical",
	"phase_contrast": "phase-contrast-canonical",
	"recon_minimal": "recon-minimal-canonical",
}


def _yaml(path: Path) -> dict[str, Any]:
	with path.open("r", encoding="utf-8") as stream:
		value = yaml.safe_load(stream)
	if not isinstance(value, dict):
		raise ValueError(f"expected YAML mapping in {path}")
	return value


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


def run_reference_archive(root: str | Path, producer: str,
			tolerance: NumericalTolerance | None = None,
			slices: list[int] | tuple[int, ...] | None = None,
			theta_batch_size: int | None = None) -> ReferenceReport:
	"""Regenerate selected rows with their canonical producer and compare them."""
	root = Path(root)
	archive = root / "reference" / producer
	metadata = _yaml(archive / "metadata.yaml")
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
	_validate_tomopy_numpy_runtime()
	selected = list(slices or metadata["reference_selection"]["slices"])
	if not selected:
		raise ValueError("reference selection must not be empty")
	if selected != list(range(min(selected), max(selected) + 1)):
		raise ValueError("Tier-2 reference selection must be a contiguous row window")
	try:
		template = _TEMPLATES[producer]
	except KeyError as error:
		raise ValueError(f"no canonical template registered for producer {producer!r}") from error
	recon, pipeline_path = load_recon(template)
	scan, scan_path = load_scan(root / "scan.yaml")
	_cap_parallelism(recon)
	if producer == "phase_contrast":
		read = next(config for config in recon.pipeline if config.kind == "read")
		chunk_size = int(read.params["sinogram_chunk_size"])
		overlap = int(read.params.get("chunk_overlap", 0))
		window, core_window = aligned_producer_window(
			selected, scan.detector.projection_shape().Y, chunk_size, overlap,
		)
		for config in recon.pipeline:
			if config.kind == "geometry" and config.algorithm == "affine_skew":
				config.params["center_y_px"] = -min(selected)
	else:
		halo = _processing_halo(recon)
		window = Y.interval(
			max(0, min(selected) - halo),
			min(scan.detector.projection_shape().Y, max(selected) + halo + 1),
		)
		core_window = Y.interval(min(selected), max(selected) + 1)
		for config in recon.pipeline:
			if config.kind == "read":
				config.params["order"] = "sinogram"

	source_window = TomoWindow.from_bounds(
		scan.projection_shape(), y=(min(selected), max(selected) + 1),
		halo=(min(selected) - window.start.Y, window.stop.Y - max(selected) - 1),
	)
	# Archives locate their legacy maps beside the projection source. Resolve
	# those paths before writing the executable configuration to scratch.
	for config in recon.pipeline:
		if config.kind == "normalize":
			for name in _LEGACY_COMPONENTS:
				if config.params.get(name) is not None:
					config.params[name] = str(_resolve_path(config.params[name], Path(scan.projections.path).parent))
	recon.pipeline = [config for config in recon.pipeline if config.kind != "write"] + [
		StageConfig(kind="write", algorithm="tiff_slices", params={"naming_template": "rec_{slice:05d}.tif"}),
	]
	batch_size = (theta_batch_size or int(os.environ.get("LFTOMO_REFERENCE_THETA_BATCH", "4"))) if producer == "phase_contrast" else None
	layout = "projection" if producer == "phase_contrast" else "sinogram"
	scratch_root = Path(os.environ.get("LFTOMO_TIER2_SCRATCH", gettempdir()))
	scratch_root.mkdir(parents=True, exist_ok=True)
	with TemporaryDirectory(prefix=".lftomo-reference-", dir=scratch_root) as temporary:
		output = Path(temporary) / "recon"
		resolved_pipeline = Path(temporary) / "pipeline.yaml"
		resolved_pipeline.write_text(recon.to_yaml(), encoding="utf-8")
		run_reconstruction(
			resolved_pipeline, ResolvedScan(scan, scan_path), output,
			source_window=source_window,
			window_config=WindowConfig(
				axis="Theta" if batch_size is not None else "Y", theta=batch_size,
				rows=1 if batch_size is not None else None, intermediate_root=scratch_root,
			),
		)
		tolerance = tolerance or NumericalTolerance()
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
			comparison = compare_slice(tf.memmap(output / f"rec_{slice_index:05d}.tif", mode="r"), reference_path, tolerance)
			comparisons.append(SliceComparison(
				slice=slice_index,
				file=comparison.file,
				sha256=digest,
				nrmse=comparison.nrmse,
				correlation=comparison.correlation,
				normalized_bias=comparison.normalized_bias,
				passed=comparison.passed,
			))
		return ReferenceReport(
			dataset=str(metadata["dataset"]),
			producer=producer,
			pipeline=str(pipeline_path),
			window=window,
			core_window=core_window,
			layout=layout,
			theta_batch_size=batch_size,
			tolerance=tolerance,
			comparisons=tuple(comparisons),
		)
