import hashlib
from pathlib import Path
import shutil

import numpy as np
import pytest
import tifffile as tf
import yaml

import lftomo.reference as reference_module
from lftomo.reference import (
	NumericalTolerance,
	ReferenceReport,
	ReferenceNotReproducible,
	RuntimeEnvironmentError,
	_validate_tomopy_numpy_runtime,
	aligned_producer_window,
	checksum_manifest,
	compare_slice,
	run_reference_archive,
	sha256_file,
)
from lftomo.util.converter import CONVERTER
from lftomo.util.shapes import ChunkGrid, Interval, Theta, Y


@pytest.mark.parametrize(("numpy_version", "tomopy_version", "compatible"), (
	("1.26.4", "1.14.4", True),
	("2.0.0", "1.15.2", False),
	("2.0.0", "1.15.3", True),
))
def test_reference_runtime_rejects_only_incompatible_tomopy_numpy_pair(
	monkeypatch, numpy_version, tomopy_version, compatible,
):
	monkeypatch.setattr(reference_module.np, "__version__", numpy_version)
	monkeypatch.setattr(reference_module, "package_version", lambda _name: tomopy_version)

	if compatible:
		_validate_tomopy_numpy_runtime()
	else:
		with pytest.raises(RuntimeEnvironmentError, match="requires TomoPy >=1.15.3"):
			_validate_tomopy_numpy_runtime()


def test_phase_contrast_rows_use_chunk_grid_inverse_and_interval_bounds(monkeypatch):
	lookups = []
	index_of = ChunkGrid.index_of
	monkeypatch.setattr(
		ChunkGrid,
		"index_of",
		lambda grid, row: (lookups.append(row), index_of(grid, row))[1],
	)
	window, core = aligned_producer_window(
		list(range(2000, 2010)), row_count=4440, chunk_size=140, overlap=30,
	)

	assert window == Y.interval(1920, 2060)
	assert core == Y.interval(1950, 2030)
	assert lookups == [2000]


def test_reference_report_serializes_canonical_intervals():
	report = ReferenceReport(
		dataset="test", producer="test", pipeline="test.yaml",
		window=Y.interval(10, 20), core_window=Y.interval(12, 18),
		layout="sinogram", theta_batch_size=None,
		tolerance=NumericalTolerance(), comparisons=(),
	)
	document = report.as_dict()

	assert CONVERTER.structure(document["window"], Interval) == report.window
	assert CONVERTER.structure(document["core_window"], Interval) == report.core_window


@pytest.mark.system
def test_reference_with_post_run_unversioned_producer_is_not_reproducible(tmp_path):
	archive = tmp_path / "reference" / "r254"
	archive.mkdir(parents=True)
	(archive / "metadata.yaml").write_text(
		"""source:
  surviving_copy_modified_at: '2025-01-17T17:27:13-05:00'
  provenance_note: The surviving script copy was modified after this output was produced.
""",
		encoding="utf-8",
	)

	with pytest.raises(ReferenceNotReproducible, match="modified after"):
		run_reference_archive(tmp_path, "r254")


def test_checksum_manifest_and_streaming_hash(tmp_path):
	data = tmp_path / "slice.tif"
	data.write_bytes(b"reference bytes")
	digest = hashlib.sha256(b"reference bytes").hexdigest()
	manifest = tmp_path / "recon.sha256"
	manifest.write_text(f"{digest}  recon/slice.tif\n", encoding="utf-8")

	assert checksum_manifest(manifest) == {"recon/slice.tif": digest}
	assert sha256_file(data, chunk_bytes=3) == digest


def test_bounded_memory_numerical_comparison_passes_small_perturbations(tmp_path):
	reference = np.linspace(-2, 4, 120, dtype=np.float32).reshape(10, 12)
	path = tmp_path / "reference.tif"
	tf.imwrite(path, reference)
	generated = reference + np.float32(0.01)

	result = compare_slice(
		generated,
		path,
		NumericalTolerance(max_nrmse=0.01, min_correlation=0.999, max_normalized_bias=0.01),
		tile_rows=2,
	)

	assert result.passed
	assert type(result.passed) is bool
	assert result.nrmse == pytest.approx(0.01 / 6)
	assert result.correlation == pytest.approx(1)


def test_numerical_comparison_opens_frozen_reference_read_only(tmp_path, monkeypatch):
	reference = np.arange(12, dtype=np.float32).reshape(3, 4)
	path = tmp_path / "reference.tif"
	tf.imwrite(path, reference)
	modes = []
	real_memmap = tf.memmap

	def recording_memmap(filename, *args, **kwargs):
		modes.append(kwargs.get("mode"))
		return real_memmap(filename, *args, **kwargs)

	monkeypatch.setattr(tf, "memmap", recording_memmap)
	compare_slice(reference, path, NumericalTolerance())

	assert modes == ["r"]


def test_numerical_comparison_rejects_unrelated_output(tmp_path):
	reference = np.arange(64, dtype=np.float32).reshape(8, 8)
	path = tmp_path / "reference.tif"
	tf.imwrite(path, reference)

	result = compare_slice(reference[::-1], path, NumericalTolerance(), tile_rows=3)

	assert not result.passed
	assert result.correlation < NumericalTolerance().min_correlation


def _archive(tmp_path, dataset, producer):
	metadata = Path(__file__).parent / "tier2_metadata"
	archive = tmp_path / "reference" / producer
	shutil.copytree(metadata / "references" / dataset / producer, archive)
	shutil.copyfile(metadata / f"{dataset}.yaml", tmp_path / "scan.yaml")
	return archive


@pytest.mark.parametrize(("dataset", "producer"), [
	("phase_contrast_hdf5", "r254"), ("phase_contrast_hdf5", "b10_recon"), ("striping_tiff", "recon_minimal"),
])
def test_archives_without_exact_provenance_still_skip(tmp_path, dataset, producer):
	_archive(tmp_path, dataset, producer)
	with pytest.raises(ReferenceNotReproducible):
		run_reference_archive(tmp_path, producer)


def test_striping_uses_archived_tiff_pipeline_and_only_writes_to_scratch(tmp_path, monkeypatch):
	archive = _archive(tmp_path, "striping_tiff", "r254")
	recipe = archive / "pipeline.yaml"
	document = yaml.safe_load(recipe.read_text())
	# Distinguish an actual expansion from either a bundled template or a hard-coded TIFF recipe.
	next(stage for stage in document["pipeline"] if stage["kind"] == "center")["params"]["value_px"] = 6179.5
	recipe.write_text(yaml.safe_dump(document))
	(archive / "recon").mkdir()
	frozen = archive / "recon/rec_01800.tif"
	tf.imwrite(frozen, np.arange(64, dtype=np.float32).reshape(8, 8))
	digest = sha256_file(frozen)
	(archive / "recon.sha256").write_text(f"{digest}  recon/rec_01800.tif\n")

	def run(pipeline, scan, output, *, source_window, window_config):
		from lftomo.runner import load_recon

		recon, _ = load_recon(pipeline)
		assert recon.output_path is None
		assert recon.pipeline[0].algorithm == "tiff_stack"
		assert recon.pipeline[0].params["projection_count"] == 3937
		assert next(stage for stage in recon.pipeline if stage.kind == "center").params["value_px"] == 6179.5
		assert Path(recon.pipeline[1].params["pre_gain"]) == archive / "gains/gain.tif"
		assert not output.is_relative_to(archive)
		assert source_window.interval("Y") == Y.interval(1800, 1801)
		output.mkdir()
		shutil.copyfile(frozen, output / frozen.name)

	monkeypatch.setattr(reference_module, "_validate_tomopy_numpy_runtime", lambda: None)
	monkeypatch.setattr(reference_module, "run_reconstruction", run)
	diagnostics = tmp_path / "generated"
	report = run_reference_archive(tmp_path, "r254", slices=[1800], generated_output_dir=diagnostics)
	assert sha256_file(diagnostics / "unified_01800.tif") == digest
	assert report.passed and report.pipeline == str(recipe)
	assert sha256_file(frozen) == digest
	with pytest.raises(ValueError, match="outside the immutable"):
		run_reference_archive(tmp_path, "r254", slices=[1800], generated_output_dir=archive / "recon")
	linked = tmp_path / "linked"
	linked.mkdir()
	(linked / "unified_01800.tif").symlink_to(frozen)
	with pytest.raises(FileExistsError):
		run_reference_archive(tmp_path, "r254", slices=[1800], generated_output_dir=linked)
	monkeypatch.setenv("LFTOMO_TIER2_SCRATCH", str(archive / "recon"))
	with pytest.raises(ValueError, match="outside the immutable"):
		run_reference_archive(tmp_path, "r254", slices=[1800])


def test_reference_rejects_mismatched_pipeline(tmp_path, monkeypatch):
	archive = _archive(tmp_path, "striping_tiff", "r254")
	document = yaml.safe_load((archive / "pipeline.yaml").read_text())
	document["metadata"]["dataset"] = "phase_contrast_hdf5"
	(archive / "pipeline.yaml").write_text(yaml.safe_dump(document))
	monkeypatch.setattr(reference_module, "_validate_tomopy_numpy_runtime", lambda: None)
	with pytest.raises(ValueError, match="must match"):
		run_reference_archive(tmp_path, "r254")


def test_helical_archive_uses_local_rotation_and_absolute_file_indices(tmp_path):
	archive = _archive(tmp_path, "helical_tiff", "r254")
	scan, _ = reference_module.load_scan(tmp_path / "scan.yaml")
	available = list(range(8350, 8360))
	_, source = reference_module._archive_pipeline(
		archive / "pipeline.yaml", scan, "helical_tiff", "r254", available, available[2:5],
	)
	assert source.raw.interval("Theta") == Theta.interval(8350, 16350)
	assert source.dataset.full_window().interval("Y") == Y.interval(2, 5)
	np.testing.assert_array_equal(source.dataset.acquisition_indices, np.arange(8350, 16350))
	np.testing.assert_array_equal(source.dataset.angles, np.linspace(0, 2 * np.pi, 8000, dtype=np.float32))
	_, shifts, _, stop = source.remap.output_geometry(
		source.raw.shape, source.remap.params.pitch_px_per_projection, source.raw.internal,
	)
	np.testing.assert_array_equal(stop - 1 + shifts, 3055 - np.rint(3057 * np.arange(8000) / 8756))


@pytest.mark.system
def test_bounded_helical_subset_matches_direct_reconstruction(tmp_path, monkeypatch):
	tomopy = pytest.importorskip("tomopy")
	archive = _archive(tmp_path, "helical_tiff", "r254")
	scan = yaml.safe_load((tmp_path / "scan.yaml").read_text())
	scan["n_projections"] = scan["acquisition"]["n_projections"] = 32
	scan["detector"].update(rows=8, columns=32)
	(tmp_path / "scan.yaml").write_text(yaml.safe_dump(scan))
	metadata = yaml.safe_load((archive / "metadata.yaml").read_text())
	metadata["reference_selection"]["slices"] = [12, 13]
	(archive / "metadata.yaml").write_text(yaml.safe_dump(metadata))
	document = yaml.safe_load((archive / "pipeline.yaml").read_text())
	read, _, remap, _, center, _, write = document["pipeline"]
	read["params"].update(source_projection_count=32, window_start=12, window_count=16)
	remap["params"].update(detector_rows=8, projections_per_rotation=16, detector_height_traversal_projections=24)
	center["params"]["value_px"] = 16
	write["params"]["start"] = 12
	(archive / "pipeline.yaml").write_text(yaml.safe_dump(document))
	(tmp_path / "projections").mkdir()
	(archive / "gains").mkdir()
	(archive / "recon").mkdir()
	gain = np.full((8, 32), 210, np.float32)
	dark = np.full((8, 32), 10, np.float32)
	tf.imwrite(archive / "gains/gain.tif", gain)
	tf.imwrite(archive / "gains/dark.tif", dark)
	transmission = []
	for i in range(32):
		path = tmp_path / f"projections/proj_{i}.tif"
		if not 12 <= i < 28:
			path.write_bytes(b"outside the requested window")
			continue
		frame = (80 + np.arange(8)[:, None] * 9 + (np.arange(32) + i) % 21).astype(np.uint16)
		tf.imwrite(path, frame)
		# The first of two frozen rows is one above the producer's bottom row.
		transmission.append((frame[6 - round(9 * (i - 12) / 24)].astype(np.float32) - 10) / 200)
	expected = tomopy.recon(
		-np.log(np.asarray(transmission)[:, None, :]), np.linspace(0, 2 * np.pi, 16, dtype=np.float32),
		center=16, algorithm="gridrec", filter_name="butterworth", filter_par=[0.2, 2], ncore=1,
	)
	frozen = archive / "recon/rec_00012.tif"
	tf.imwrite(frozen, expected[0])
	(archive / "recon.sha256").write_text(f"{sha256_file(frozen)}  recon/rec_00012.tif\n")
	read_rows = []
	read_files = reference_module._read_tiff_files

	def record(target, window, shape, projections, sources):
		read_rows.append((sources[0][0].name, list(window.int_iter("Y"))))
		read_files(target, window, shape, projections, sources)

	monkeypatch.setattr(reference_module, "_read_tiff_files", record)
	report = run_reference_archive(tmp_path, "r254", slices=[12])
	assert report.window == Theta.interval(12, 28)
	assert report.core_window == Theta.interval(12, 13)
	assert report.comparisons[0].nrmse < 1e-6
	assert report.passed
	assert read_rows == [(f"proj_{12 + i}.tif", [6 - round(9 * i / 24)]) for i in range(16)]
