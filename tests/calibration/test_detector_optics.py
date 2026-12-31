from datetime import datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from lftomo.calibration import DetectorOpticsTable, DetectorOpticsWindow, load_detector_optics


def _utc(*parts):
	return datetime(*parts, tzinfo=timezone.utc)


def _evidence():
	return {"phantom": "QRM-70119", "measured_on": "2026-12-29", "method": "plumb line", "frames": ["frames/"]}


def _window(identifier, start, stop, **values):
	record = {"id": identifier, "trip": "T", "valid_from": start, "valid_until": stop, "status": "measured",
		"pixel_um": 0.6, "distortion": {"k1_per_1000px2": 5e-4, "centre_yx": [4000.0, 6000.0]},
		"calibration": _evidence()}
	record.update(values)
	return record


def _table(*windows):
	return {"detector_id": "camera", "optics_id": "lens", "sensor_shape": [8742, 11648], "model": "radial",
		"windows": list(windows)}


def test_packaged_table_is_valid_and_covers_the_b7_setup_changes():
	table = load_detector_optics()
	assert table.detector_id == "vieworks_vp101mx"
	assert table.sensor_shape == (8742, 11648)
	reseat, new_scintillator = _utc(2023, 6, 22, 15, 54, 7), _utc(2023, 6, 25, 4, 43, 50)
	assert table.window_at(reseat - timedelta(seconds=1)).id == "b7_before_reseat"
	assert table.window_at(reseat).id == "b7_after_reseat"
	assert table.window_at(new_scintillator).id == "b7_new_scintillator"
	assert table.window_at(_utc(2023, 10, 6, 6)).id == "b8"
	for window in table.windows:
		if window.status != "unmeasured":
			for frame in window.calibration.frames:      # paths only, so they can be resolved
				assert frame.startswith("Z:/") and "(" not in frame, frame


@pytest.mark.parametrize("folder_timestamp, expected", [
	# Acquisition folder timestamps on the lab share: each trip's first and last scan, the scans either side of a
	# setup change, and the scans tests and Tier-2 use.
	(1652561811, "b4"), (1653171676, "b4"), (1653290425, "b4"),
	(1666180225, "b5"), (1666763868, "b5"),
	(1670325880, "b6_before_beam_refocus"), (1670377803, "b6_before_beam_refocus"),
	(1670537991, "b6_between_refocus"),
	(1670563526, "b6_after_refocus"), (1670804974, "b6_after_refocus"),
	(1687283430, "b7_before_reseat"), (1687445435, "b7_before_reseat"),
	(1687449247, "b7_after_reseat"), (1687581222, "b7_after_reseat"), (1687665956, "b7_after_reseat"),
	(1687668230, "b7_new_scintillator"), (1687760485, "b7_new_scintillator"), (1687766272, "b7_new_scintillator"),
	(1696505353, "b8"), (1696573090, "b8"), (1696838409, "b8"),
	(1714600304, "b9"), (1714902053, "b9"),
])
def test_known_acquisitions_resolve_to_their_window(folder_timestamp, expected):
	acquired = datetime.fromtimestamp(folder_timestamp, tz=timezone.utc)
	assert load_detector_optics().window_at(acquired).id == expected


def test_every_measured_record_carries_its_evidence_and_unmeasured_ones_a_reason():
	table = load_detector_optics()
	statuses = {window.status for window in table.windows}
	assert statuses == {"measured", "pixel_only", "unmeasured"}
	for window in table.windows:
		if window.status == "measured":
			assert window.distortion.centre_se_yx is not None
		else:
			assert window.reason


def test_lookup_needs_an_aware_time_inside_a_window():
	table = load_detector_optics()
	with pytest.raises(LookupError, match="no vieworks_vp101mx setup window"):
		table.window_at(_utc(2021, 1, 1))
	with pytest.raises(ValueError, match="time zone"):
		table.window_at(datetime(2023, 10, 6, 6))


def test_round_trip_through_yaml():
	table = load_detector_optics()
	assert DetectorOpticsTable.from_yaml(table.to_yaml()) == table


def test_overlapping_windows_are_rejected():
	first = _window("a", _utc(2023, 1, 1), _utc(2023, 1, 3))
	second = _window("b", _utc(2023, 1, 2), _utc(2023, 1, 4))
	with pytest.raises(ValidationError, match="windows a and b overlap"):
		DetectorOpticsTable.model_validate(_table(first, second))
	DetectorOpticsTable.model_validate(_table(first, _window("b", _utc(2023, 1, 3), _utc(2023, 1, 4))))


@pytest.mark.parametrize("values, message", [
	({"distortion": None}, "status 'measured' does not match"),
	({"status": "pixel_only", "reason": "one view"}, "status 'pixel_only' does not match"),
	({"status": "unmeasured", "pixel_um": None, "distortion": None, "calibration": None}, "needs a reason"),
	({"calibration": None}, "needs its calibration evidence"),
	({"valid_until": _utc(2022, 12, 31)}, "valid_until must follow valid_from"),
])
def test_inconsistent_records_are_rejected(values, message):
	with pytest.raises(ValidationError, match=message):
		DetectorOpticsWindow.model_validate(_window("a", _utc(2023, 1, 1), _utc(2023, 1, 2), **values))


def test_window_times_must_carry_a_time_zone():
	with pytest.raises(ValidationError, match="time zone"):
		DetectorOpticsWindow.model_validate(_window("a", datetime(2023, 1, 1), _utc(2023, 1, 2)))
