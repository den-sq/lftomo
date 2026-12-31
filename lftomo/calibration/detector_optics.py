"""Measured detector pixel size and radial lens distortion, one record per setup window.

The packaged table (``detector_optics.yaml``) holds phantom calibrations of one camera and lens. A record covers
the scans acquired from ``valid_from`` (inclusive) to ``valid_until`` (exclusive); look a scan up by its
acquisition time. Positions are (y, x) in full-sensor coordinates of the raw frame files: a hardware-cropped frame
adds its crop offset. The distortion model is the table's ``model``.
"""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator, model_validator

from lftomo.config.models import ConfigModel


DETECTOR_OPTICS_SCHEMA_VERSION = "1.0"
DEFAULT_TABLE = Path(__file__).with_name("detector_optics.yaml")


class RadialDistortion(ConfigModel):
	"""Coefficient and centre of ``observed = c + (u - c)(1 + k1 r^2)``, r in units of 1000 px."""

	k1_per_1000px2: float
	k1_se: float | None = Field(default=None, ge=0)
	centre_yx: tuple[float, float]
	centre_se_yx: tuple[float, float] | None = Field(
		default=None, description="Standard errors of the centre; null when the fit does not constrain it.")
	edge_rms_px: float | None = Field(default=None, ge=0)


class RegionOffset(ConfigModel):
	"""Where a family of scans' camera region sits on the sensor."""

	scans: str = Field(min_length=1)
	offset_yx: tuple[float, float]
	uncertainty_px: float | None = Field(default=None, ge=0)
	method: str = Field(min_length=1)


class CalibrationEvidence(ConfigModel):
	"""How a record was measured, and where its inputs and outputs are."""

	phantom: str = Field(min_length=1)
	measured_on: date
	energy_keV: float | None = Field(default=None, gt=0)
	method: str = Field(min_length=1)
	frames: list[str] = Field(min_length=1)
	evidence: list[str] = Field(default_factory=list)


class DetectorOpticsWindow(ConfigModel):
	"""Pixel size and distortion for scans acquired in one setup window."""

	id: str = Field(min_length=1)
	trip: str = Field(min_length=1)
	valid_from: datetime
	valid_until: datetime
	status: Literal["measured", "pixel_only", "unmeasured"]
	pixel_um: float | None = Field(default=None, gt=0, description="Pixel at the distortion centre.")
	pixel_um_uncertainty: float | None = Field(default=None, ge=0)
	distortion: RadialDistortion | None = None
	chip_mirrored: bool | None = Field(
		default=None, description="The phantom appears mirrored left-right relative to B8's frames.")
	calibration: CalibrationEvidence | None = None
	region_offsets: list[RegionOffset] = Field(default_factory=list)
	reason: str | None = Field(default=None, description="Why a value is missing; required unless measured.")
	notes: str | None = None

	@field_validator("valid_from", "valid_until")
	@classmethod
	def _aware(cls, value: datetime):
		if value.tzinfo is None:
			raise ValueError("window times must carry a time zone")
		return value

	@model_validator(mode="after")
	def _consistent(self):
		if self.valid_until <= self.valid_from:
			raise ValueError(f"{self.id}: valid_until must follow valid_from")
		has_pixel, has_distortion = self.pixel_um is not None, self.distortion is not None
		expected = {"measured": (True, True), "pixel_only": (True, False), "unmeasured": (False, False)}[self.status]
		if (has_pixel, has_distortion) != expected:
			raise ValueError(f"{self.id}: status {self.status!r} does not match the values given")
		if self.status != "unmeasured" and self.calibration is None:
			raise ValueError(f"{self.id}: a measured value needs its calibration evidence")
		if self.status != "measured" and not self.reason:
			raise ValueError(f"{self.id}: status {self.status!r} needs a reason")
		return self

	def contains(self, when: datetime) -> bool:
		return self.valid_from <= when < self.valid_until


class DetectorOpticsTable(ConfigModel):
	"""Setup windows of one camera and lens, without overlaps."""

	schema_version: Literal["1.0"] = DETECTOR_OPTICS_SCHEMA_VERSION
	detector_id: str = Field(min_length=1)
	optics_id: str = Field(min_length=1)
	sensor_shape: tuple[int, int]
	model: str = Field(min_length=1)
	windows: list[DetectorOpticsWindow] = Field(min_length=1)

	@model_validator(mode="after")
	def _disjoint(self):
		ids = [window.id for window in self.windows]
		if len(set(ids)) != len(ids):
			raise ValueError("window ids must be unique")
		ordered = sorted(self.windows, key=lambda window: window.valid_from)
		for earlier, later in zip(ordered, ordered[1:]):
			if later.valid_from < earlier.valid_until:
				raise ValueError(f"windows {earlier.id} and {later.id} overlap")
		return self

	def window_at(self, when: datetime) -> DetectorOpticsWindow:
		"""The record covering a scan acquired at ``when``; LookupError when no window covers it."""
		if when.tzinfo is None:
			raise ValueError("acquisition time must carry a time zone")
		for window in self.windows:
			if window.contains(when):
				return window
		raise LookupError(f"no {self.detector_id} setup window covers {when.isoformat()}")


def load_detector_optics(path: str | Path | None = None) -> DetectorOpticsTable:
	"""Read and validate a detector optics table; the packaged one by default."""
	return DetectorOpticsTable.from_yaml(Path(path or DEFAULT_TABLE).read_text(encoding="utf-8"))
