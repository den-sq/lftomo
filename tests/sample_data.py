from pathlib import Path

import numpy as np

from lftomo.util.shapes import ProjOrder, ReconOrder, Y, ImgSlice
from lftomo.util.window import DataRef, TomoDataSet, CTFov, TomoWindow


DATA_INPUT = Path(__file__).parents[1] / "data" / "input"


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
