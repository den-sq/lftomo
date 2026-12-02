"""Real-data numerical comparisons and frozen references on the recon-data runner."""

import json
import os
from pathlib import Path

import pytest

from lftomo.reference import ReferenceNotReproducible, run_reference_archive
from tests.tier2 import DATASETS


pytestmark = pytest.mark.tier2


CASES = [
	(dataset, producer)
	for dataset in DATASETS.values()
	for producer in dataset.producers
]


@pytest.mark.system
@pytest.mark.legacy_gridrec
@pytest.mark.parametrize("dataset,producer", CASES, ids=lambda value: getattr(value, "name", value))
def test_tier2_numerical_reference(request, dataset, producer):
	root: Path = request.getfixturevalue(f"dataset_{dataset.name}")
	archive = root / "reference" / producer
	if not any((archive / "recon").glob("*.tif*")):
		pytest.skip(f"reference slot is not populated: {archive}")
	limit = os.environ.get("LFTOMO_TIER2_SLICES")
	slices = None
	if limit:
		metadata = __import__("yaml").safe_load((archive / "metadata.yaml").read_text(encoding="utf-8"))
		slices = metadata["reference_selection"]["slices"][:int(limit)]
	try:
		report = run_reference_archive(root, producer, slices=slices)
	except ReferenceNotReproducible as error:
		pytest.skip(f"exact producer input is unavailable: {error}")

	report_dir = os.environ.get("LFTOMO_TIER2_REPORT_DIR")
	if report_dir:
		path = Path(report_dir)
		path.mkdir(parents=True, exist_ok=True)
		(path / f"{dataset.name}-{producer}.json").write_text(
			json.dumps(report.as_dict(), indent=2) + "\n",
			encoding="utf-8",
		)
	failed = [comparison for comparison in report.comparisons if not comparison.passed]
	assert not failed, failed


@pytest.mark.system
def test_b10_bac_row_roi_matches_interior_scan(tmp_path, dataset_phase_contrast_hdf5):
	import numpy as np
	import tifffile
	import yaml

	from lftomo.pipeline import WindowConfig
	from lftomo.runner import run_reconstruction

	pytest.importorskip("hotopy.holo")
	root = dataset_phase_contrast_hdf5.resolve()
	manifest = root / "bundle/calibration.yaml"
	if not manifest.is_file():
		pytest.skip(f"accepted B10 calibration bundle is unavailable: {manifest}")
	images = []
	# Keep real scan context around the four comparison rows in the reference.
	for name, start, stop, theta, rows in (
		("reference", 1736, 1764, 1969, 16),
		("roi", 1748, 1752, 128, 2),
	):
		pipeline = tmp_path / f"{name}.yaml"
		pipeline.write_text(yaml.safe_dump({"process_workers": 2, "pipeline": [
			{"kind": "read", "algorithm": "hdf5_dxchange", "params": {
				"order": "projection", "calibration_policy": "ignore", "y_start": start, "y_stop": stop,
			}},
			{"kind": "normalize", "algorithm": "beam_band_shift", "params": {
				"calibration_manifest": str(manifest),
			}},
			{"kind": "filter", "algorithm": "zinger"},
			{"kind": "phase", "algorithm": "bac", "params": {"alpha": 1.6, "gamma": 1.2, "device": "cpu"}},
			{"kind": "stripe", "algorithm": "vo_sort", "params": {"size": 21, "dim": 1}},
			{"kind": "center", "algorithm": "manual", "params": {
				"value_px": 1282.79, "tilt": -0.000121, "reference_y": 1080.0,
			}},
			{"kind": "recon", "algorithm": "gridrec", "params": {"filter_name": "shepp"}},
			{"kind": "write", "algorithm": "tiff_slices", "params": {"naming_template": "{slice:05d}"}},
		]}))
		output = tmp_path / name
		run_reconstruction(pipeline, root / "scan.yaml", output, window_config=WindowConfig(
			axis="Theta", theta=theta, rows=rows, intermediate_root=tmp_path / "scratch",
		))
		assert [path.name for path in sorted(output.glob("*.tif"))] == [f"{row:05d}.tif" for row in range(start, stop)]
		images.append(np.stack([tifffile.memmap(output / f"{row:05d}.tif", mode="r") for row in range(1748, 1752)]))
		assert np.isfinite(images[-1]).all()
		qc = json.loads((output / "bac_qc.json").read_text())
		assert qc["complete"] is True
		counts = [item for window in qc["windows"] for item in window["projections"]]
		assert [item["projection_index"] for item in counts] == list(range(1969))
		assert all(item["nonfinite_count"] == 0 for item in counts)
	expected, actual = images
	assert np.ptp(expected) > 0
	np.testing.assert_allclose(actual, expected, rtol=0, atol=0.01 * np.ptp(expected))
