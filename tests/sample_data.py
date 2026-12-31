from pathlib import Path

import numpy as np

from lftomo.config import Acquisition, Detector, Scan, TIFFStackProjections
from lftomo.util.shapes import ProjOrder, ReconOrder, Y, ImgSlice
from lftomo.util.window import DataRef, TomoDataSet, CTFov, TomoWindow


DATA_INPUT = Path(__file__).parents[1] / "data" / "input"


def synthetic_scan(n_projections, *, rows=None, columns=None, pixel_size_um=1, energy_keV=20, degrees=180, **fields):
	"""A TIFF-stack scan over ``degrees`` for tests that need a valid scan and no data.

	Detector ``rows`` and ``columns`` and extra Scan fields such as ``ssd_cm`` or ``metadata`` are passed only when
	given, so the scan equals the literal it replaces, including which fields are set.
	"""
	extents = {name: value for name, value in (("rows", rows), ("columns", columns)) if value is not None}
	return Scan(
		energy_keV=energy_keV, pixel_size_um=pixel_size_um, n_projections=n_projections, degrees_per_fov=degrees,
		detector=Detector(pixel_size_um=pixel_size_um, **extents),
		acquisition=Acquisition(n_projections=n_projections, rotation_end_deg=degrees),
		projections=TIFFStackProjections(format="tiff_stack", path="projections"),
		**fields,
	)


def attach_source_geometry(
	working_array, scan, recon, *, theta_start=0, theta_stride=1, y_start=0,
	physical_theta=None, physical_y=None, **kwargs,
):
	"""Construct a test state with canonical source geometry already attached."""
	from lftomo.pipeline import PipelineState

	shape = working_array.shape
	if isinstance(shape, ReconOrder):
		shape = ProjOrder(scan.n_projections, shape.Y, shape.X)
	else:
		shape = shape.to(ProjOrder)
	physical_theta = scan.n_projections if physical_theta is None else physical_theta
	physical_y = y_start + shape.Y if physical_y is None else physical_y
	physical = ProjOrder(physical_theta, physical_y, shape.X)
	angles = np.linspace(0, np.pi, physical_theta, endpoint=False)
	dataset = TomoDataSet.from_range(
		CTFov(physical_theta, 180, 1), physical, Y(physical.Y),
		dtype=working_array.dtype, angles=angles,
	)
	theta_stop = theta_start + (shape.Theta - 1) * theta_stride + 1
	source_window = TomoWindow.from_bounds(
		physical,
		y=(y_start, y_start + shape.Y),
		theta=(theta_start, theta_stop, theta_stride),
		dtype=working_array.dtype,
	)
	return PipelineState(working_array, scan, recon, dataset=dataset, source_window=source_window, **kwargs)


def generate_dataref():
	shape = ProjOrder(Theta=1900, Y=24, X=2048)
	pos = Y(1024)
	step = Y(1)
	pad = ImgSlice(Y=2, X=4)
	dtype = np.int16
	offset = 1024

	return DataRef(shape, pad, pos, step, dtype, offset=offset)


def generate_dataset():
	fov = CTFov(1969, 180, 1)
	shape = ProjOrder(Theta=1969, Y=240, X=2048)
	over = Y(24)
	dtype = np.int16
	work_dtype = np.float32

	return TomoDataSet.from_range(
		fov, shape, over, dtype=dtype, work_dtype=work_dtype,
		angles=np.linspace(0, np.deg2rad(fov.Degrees), shape.Theta, endpoint=False),
	)


def disk_dataset():
	fov = CTFov(Theta=None, Degrees=180, Count=1)
	over = Y("24")
	work_dtype = np.float32

	return TomoDataSet.from_disk(DATA_INPUT / "Sam19", fov, ProjOrder, over, None, work_dtype)
