# These lists change only with the owner's review.
from lftomo.pipeline.core import PipelineState
from lftomo.util.shapes import DataRange, DataShape
from lftomo.util.window import DataRef, TomoDataSet, TomoWindow

ALLOWED = {
	DataRef: {
		"axis_slice", "dtype", "frange", "index", "int_iter", "interval", "itemsize", "nbytes", "offset", "pad",
		"pad_after", "pad_before", "pos", "rescope", "shape", "slice_iter", "step", "step_iter", "step_shape",
		"stride", "with_crop", "with_output_padding", "with_pad",
	},
	TomoWindow: {"from_bounds", "internal", "packed_index", "recon_shape", "work_dtype"},
	TomoDataSet: {
		"acquisition_indices", "angle_steps", "angles", "fov", "from_disk", "from_range", "full_window",
		"iter_with", "physical_shape", "sample_step", "source_files", "source_page_offset", "work_dtype",
	},
	DataRange: {"get_iter", "length", "shape", "slice_index", "start", "step", "stop"},
	DataShape: {
		"as_dict", "as_tuple", "axis_of", "cut", "drange", "extract", "gen", "interval", "is_sub", "make_with",
		"max_field", "merge", "names", "nbytes", "param_max", "param_min", "point_index", "prod",
		"range_at_interval", "stride", "to", "transpose", "transposed_view",
	},
	PipelineState: {
		"artifacts", "assigned_range", "backend", "dataset", "domain", "executor", "layout", "recon", "scan",
		"source_window", "storage", "with_array", "work_index", "work_indices", "work_range", "working_array",
	},
}


def public(cls):
	names = set(vars(cls)) | set(getattr(cls, "__annotations__", {}))
	return {name for name in names if not name.startswith("_")}


def test_no_new_members():
	gained = {cls.__name__: sorted(public(cls) - allowed) for cls, allowed in ALLOWED.items()}
	gained = {name: extra for name, extra in gained.items() if extra}
	assert not gained, f"new public members, ask the owner first: {gained}"
