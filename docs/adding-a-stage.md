# Adding a Stage

This guide adds a small sinogram-scaling Stage and a runnable test. Work from
the repository root in the
[development environment](https://github.com/den-sq/lftomo#installation). The example
keeps the arithmetic simple so the contract, registration, and execution path
are visible.

## Choose the execution pattern

`SinogramStage` and `ProjectionStage` iterate the rows or projections assigned
to the current invocation. Use plain `Stage` for orchestration or a whole-array
operation that is not process-dispatched. For [out-of-tree Stages](#out-of-tree-stages),
use `register_stage`. Built-in dispatch is declared in `lftomo/pipeline/dispatch.py`.

| Work | Stage pattern | Dispatch group | Existing example |
| --- | --- | --- | --- |
| Independent projections | Extend `ProjectionStage` and implement `run_projection(image, state)` for a `(Y, X)` view; the base iterates the assigned projections. | `_PROJECTION_PROCESS` | `BilateralFilterStage` |
| Independent projections, Stage-owned loop | Plain `Stage` whose `run` iterates `state.work_indices("Theta")` (or indexes with `state.work_index()`) and derives source positions with `state.source_window.with_pad().int_iter("Theta")`; see below. | `_PROJECTION_PROCESS` | `ThetaSwitchNormalizeStage`, `BetaScaleStage` |
| Independent detector rows | Extend `SinogramStage` and implement `run_sinogram(sinogram, state)` for a `(Theta, X)` view; the base iterates the assigned rows and declares bounded views from `ProjOrder`. | `_BOUNDED_PROCESS` | `VoSortStripeStage` |
| A fixed sequence that changes direction | Extend `MultiStepStage` and declare `steps()`. | `_COMPOSITE_PROCESS` | [FFT and row correction](#declare-a-multi-step-stage) |
| A new output allocation | Declare `output_request(input_spec)`. Pass the same request to `allocate_output` and `commit_output` around the fill. | `_OUT_OF_PLACE_PROCESS` for an existing supported fill path | `LayoutConvertStage` |
| An external engine owns parallelism | `run(state)` calls the engine with its assigned core budget; declare runtime dependencies and resource needs. | `_ENGINE` | `GridrecStage` |

The out-of-place group classifies a Stage; it does not generate a worker fill
implementation. A new fill algorithm must extend the existing managed fill
path. Keep Stage classes and worker callables at module scope so process workers
can import them. Reuse the run's storage manager and executor for owned scratch
and parallel work. See [Pipeline API](api-pipeline.md) for lifecycle details.

## Implement the row kernel

Create `lftomo/pipeline/stages/example_sino_scale.py`:

```python
from dataclasses import replace

import numpy as np
from pydantic import Field

from lftomo.pipeline import DataDomain, PipelineState, SinogramStage, StageParams


class SinogramScaleStage(SinogramStage):
	name = "example.sino_scale"
	contract = replace(
		SinogramStage.contract,
		accepts_domain=(DataDomain.ATTENUATION,), cacheable_prefix=True,
	)

	class Params(StageParams):
		gain: float = Field(default=1.0, gt=0)

	def run_sinogram(self, sinogram: np.ndarray, state: PipelineState) -> None:
		sinogram *= self.params.gain
```

`SinogramStage.run` delegates to the public `run_sinogram_stage` adapter, which
calls the kernel once per assigned detector row with a `(Theta, X)` NumPy view
and a state retaining the full working buffer and held `source_window`.
`state.work_range` assigns packed-buffer ordinals; `state.work_indices("Y")`
iterates them. `window.with_pad().int_iter("Y")` gives the source positions
corresponding to `window.internal.with_pad().int_iter("Y")`, including source
stride and realized padding. Make `held = window.with_pad().int_iter("Y")`
once before the loop and use `held[index]` without advancing the iterator.
The view may be strided. Mutate it and return `None`, or return a replacement
array which the helper copies into that row. The helper returns the original
parent state and creates no executor. `Pipeline` invokes the same kernel for
bounded chains through its existing run-scoped executor; ndarray tests run
serially. `ProjectionStage` similarly delegates to `run_projection_stage` for
its assigned projections. Each base supplies `run`; authors implement the
numerical kernel.

A plain `Stage` with its own `run` may also be placed in `_PROJECTION_PROCESS`.
Process dispatch then calls that `run` once per assigned projection, and every
worker receives the full working buffer with `state.work_range` naming its
projection. `run` must therefore process only the assigned projections: loop over
`state.work_indices("Theta")`, or index with `state.work_index()` for a vectorized
operation. `window.with_pad().int_iter("Theta")` gives the source positions
corresponding to `window.internal.with_pad().int_iter("Theta")`; collect it
once before the loop and index it with each assigned ordinal. A loop over the whole array
(`range(data.shape[...])`, or `data *= ...` without the index) still passes
serial tests, where the assignment is the whole buffer, but under process dispatch
it repeats the whole buffer in every worker.

### What a kernel can read from `state`

| Field | What it gives you |
| --- | --- |
| `state.scan` | [Scan metadata](api/config.md#lftomo.config.models.Scan), including `energy_keV`, effective sample pitch `pixel_size_um`, propagation distance `ssd_cm` (when known), `projections`, `helical` and `metadata`. |
| `state.dataset` | The source's `physical_shape` and `dtype`, plus `angles` in radians and `acquisition_indices` for each recorded projection. |
| `state.source_window` | The held [window](window-model.md) in source coordinates, including the sampling stride and padding information. |
| `state.recon` | The resolved run configuration. Read this Stage's validated parameters from `self.params`. |
| `state.domain` / `state.layout` | What the values represent (such as attenuation) and how the working buffer's axes are ordered (such as `ProjOrder`). |
| `state.artifacts` | Named results from earlier Stages and the [managed buffers](#managed-buffers-and-artifacts) available to this invocation. |

Each `run_sinogram` call is assigned exactly one detector row (`Y`).
The state retains the full working buffer. In the `(Theta, X)` sinogram
passed to the kernel, each array row corresponds to one projection.

```python
def run_sinogram(self, sinogram, state):
    # One angle in radians per projection in this sinogram.
    angles = state.dataset.angles[state.source_window.axis_slice("Theta")]

    # Map the assigned buffer position to the source detector row.
    (ordinal,) = state.work_indices("Y")
    row = state.source_window.with_pad().int_iter("Y")[ordinal]
```

For example, with `y_start: 5`, `y_stop: 15`, `theta_start: 10` and
`theta_stop: 100` at unit stride without padding, ordinals 0–9 map to
detector rows 5–14. Each call gets the 90 angles for projections 10–99.

### Managed buffers and artifacts

For reusable work in a bounded segment or composite Stage, override
`Stage.bounded_work_requests(input_spec)` and return `BoundedWorkRequest`
values. Each request names its temporary artifact key and allocation role,
and owns a `BufferSpec` plus an optional scalar `fill_value`. Set
`required_for_fallback=True` for composite work required even without managed
dispatch; optional canvases retain their serial numerical fallback instead.
Express numerical
padding through `TomoWindow` before deriving the allocation shape. The generic
executor allocates once for the segment through the run's `StorageBackend`,
passes full reopenable handles and assignments to workers, derives the current
kernel's scratch views from its assignment, and retires the storage after all
assignments complete, including on failure. Plain ndarray execution keeps
the existing serial numerical fallback. Retired work can be reused by its named
role on a later segment or window; requested initialization runs again on reuse.

Stages sharing a key share one allocation: dtype, layout, initialization and
non-growing extents must agree. A request can explicitly permit larger capacity
along `grow_axes`; Vo median padding uses `("X",)` so a chain shares its largest
requested line canvas. Kernels must accept that capacity. Work must preserve
the extent of the dispatched axis. The declaration input exposes the scoped
shape, dtype and layout, with references to the canonical window, dataset
and scan. Allocation declarations may depend only on initial artifacts in
`input_spec.artifacts` because preflight cannot see artifacts produced by
earlier Stages during execution.
Use `self._input(state)` when resolving a declaration at runtime. For scratch,
the segment scopes the input to the Stage's work before calling
`collect_bounded_work`. Temporary keys are removed before prefix publication.
Allocation reports are derived from the allocated buffers
in `state.artifacts["bounded_work_allocations"]`.

Set `per_worker=True` when the work is one unit that each worker reuses for
every sample it processes, such as a canvas or a row block. The request is one
unit on the dispatched axis; the segment allocates one slot per executor
worker, and the executor hands each worker process its own slot, mapped once.
The Stage reads the first unit of the buffer it is given. All per-worker
requests share one role, so a worker's scratch is the same physical segment
from Stage to Stage, and the planner sizes it by the worker count. Declare one
per-worker request per Stage and divide it inside the Stage when it needs
several blocks at once.

A read-only array that every worker reads and that depends only on the scan
and the Stage's parameters, such as a Fourier kernel or a calibration plane,
is a persistent artifact. Return an `ArtifactRequest(artifact_key, buffer_spec,
role, signature)` from `artifact_requests(input_spec)`. Include everything
that changes the array in its signature. Preflight and execution both compare
signatures by equality unless the request supplies `matches(previous, current)`.
For example, the slope filter compares the FFT window's shape and padding.
Pass the request to `run_artifact(state, request, build)` during preparation.
The runner reuses a matching artifact across windows and the prefix cache
snapshots it if created.
Declare dependencies used for structural validation in `produces_artifacts`.

For a handoff, return `OutputRequest(buffer_spec=..., role=...)` from
`output_request(input_spec)`. Supply `allocation_spec` if publishing a view
of a larger allocation. Put reuse roles, input alias proof and any retirement
override in `reuse_from`, `alias_input` and `retire_input_as`. Set
`alias_retained` to the key of the artifact carrying the previous window's
buffer when the output needs its contents. The parallel fill path calls the
Stage's `_fill_output` with the allocated buffer.

### Layout, domain and parameters

Declare layouts and numerical domains separately: `ProjOrder` and `SinoOrder`
describe memory axes; `RAW`, `TRANSMISSION`, `ATTENUATION`, and `RECON` describe
the values. This example accepts attenuation and preserves both domain and
layout. Set `produces_domain` explicitly when an algorithm changes the domain.
`cacheable_prefix=True` promises deterministic results fully represented by the
config, contract, backend, state inputs, and declared artifacts; leave it false
unless that promise holds. Declare required metadata, artifacts, padding, and
full-axis requirements when the algorithm needs them.

For any Stage whose numerical result depends on input extent, declare the
affected axes in `extent_sensitive_axes`. For example, the phase filters use
`extent_sensitive_axes=("Y", "X")` because their two-dimensional FFTs depend on
both detector extents. Use `()` to explicitly declare no sensitivity. The
default `None` means undeclared; the registry-wide phase declaration test
rejects it for every `phase.*` Stage. Streaming reads the instance contract
and warns when it partitions a declared axis (`Y`, `Theta`, or `X`); there is no
phase-name list to update. This property describes numerical sensitivity:
`required_pad` declares needed source context, while `requires_full_axes`
prohibits splitting an axis. Extent sensitivity allows splitting with the
warning that fixed-window parity does not imply whole-volume equivalence.

Declare supported iteration directions in `window_axes`. A Stage can specify
`required_window_axis` or `preferred_window_axis`; both must belong to its
supported axes and cannot name a required full axis. For example, an external
Stage that consumes complete detector images can prefer `Theta`, while another
external Stage supports only `Y`. The runner groups consecutive operations with the same direction into segments and
materializes live buffers at their boundaries. See [windowed streaming](windowed-streaming.md) for size limits,
intermediate lifecycle, and boundary restrictions.

The nested `Params` model owns configured values. `StageParams` rejects unknown
keys and is immutable; use `Field` bounds and `Literal` choices for scalar
constraints, and model validators for relationships between fields. The base
constructor validates the supplied parameters into `stage.params` and resolves
`stage.contract` through `contract_for(cls, params)`. Kernels read `self.params`;
there is no second copy on the Stage. Inspect the schema with
`SinogramScaleStage.Params.model_json_schema()`.

Configuration validation imports the Stage registry to read these models.
Keep numerical engines and I/O dependencies inside the methods that use them,
so loading parameters and inspecting schemas works in the lightweight environment.

Keep one class-level contract when parameters do not change its facts, as
above. For parameter-dependent facts, override the `contract_for` classmethod
and return `dataclasses.replace(cls.contract, ...)` using the validated model.
The default returns the class declaration. Planning, validation, and execution
read the resolved instance contract. Optional-dependency preflight reads
`StageClass.contract.runtime_requirements` before construction, so those
requirements stay invariant on the class. The base owns parameter validation
and contract resolution; a Stage needs no constructor or `from_config` wrapper
for the ordinary case.

If a configuration (such as `enabled: false`) makes `run()` return its input
unchanged, with the same buffer, values, dtype, layout, domain and window and no
artifacts, set `no_op=True` in the contract `contract_for` returns for it.
Execution then skips the Stage, so spans form around it; see
[Stages that change nothing](api-pipeline.md#stages-that-change-nothing). Set it
only when that is true of `run()`, and add the configuration to the identity
cases in `tests/pipeline/test_no_op_stages.py`.

## Declare a multi-step Stage

Use `MultiStepStage` when the parameters determine the entire sequence before
execution. One Stage owns the parameters, layout, domain transition and published
artifacts. The pipeline configuration still has one entry. For example, a
projection FFT can feed a correction that needs every angle for one row, then
another FFT can use both results.

```python
from operator import add

import numpy as np

from lftomo.pipeline import (
    BoundedWorkRequest, BufferSpec, MultiStepStage, PRESERVE,
    StageContract, StageStep, StepReduction,
)
from lftomo.util.shapes import ProjOrder


class FilterStage(MultiStepStage):
    name = "example.filter"
    contract = StageContract(
        accepts=(ProjOrder,), produces=PRESERVE, mutates_input=True,
        produces_domain=PRESERVE, produces_artifacts=("energy",),
    )

    def steps(self):
        projection = StageContract(
            window_axes=("Theta",), required_window_axis="Theta", requires_full_axes=("Y", "X"),
        )
        row = StageContract(
            window_axes=("Y",), required_window_axis="Y", requires_full_axes=("Theta", "X"),
        )
        energy = StepReduction("energy", add, np.sqrt)
        return (
            StageStep("retrieve", retrieve, projection, ("working_array",), ("baseline",)),
            StageStep("correct", correct, row, ("baseline",), ("correction",)),
            StageStep("finish", finish, projection, ("baseline", "correction"), ("working_array",), (energy,)),
        )

    def bounded_work_requests(self, input_spec):
        return tuple(
            BoundedWorkRequest(key, BufferSpec(input_spec.shape, dtype), key)
            for key, dtype in (("baseline", np.float64), ("correction", np.float32))
        )
```

Define the kernels at module scope or use importable Stage methods. Each takes
a worker `PipelineState`. For example, with the projection filter defined in
the runnable test in `tests/pipeline/test_multi_step.py`, the last kernel is

```python
def finish(state):
    index = state.work_index()
    result = np.asarray(state.working_array)[index]
    baseline = state.artifacts["baseline"].array()[index]
    correction = state.artifacts["correction"].array()[index]
    result[:] = baseline - _filter(correction)
    return {"energy": float(np.sum(result ** 2))}
```

- Build the tuple from `self.params` in execution order. A fixed iteration count
  can repeat a step name. The planner needs every operation up front.
- Use each step's contract for direction (`Theta`, `Y` or `X`), full axes and
  `required_pad`. A worker gets the step's read extent and an assignment within
  its write extent. Read neighbors from that view and write only the assignment.
  Use separate input and output buffers when neighboring workers need the old values.
- List each read and write, including both for an in-place update. Use
  `"working_array"` for the pipeline handoff. Other names are bounded work keys.
  Write them before reading them or declare a `fill_value`. Use window-shaped
  tomography buffers or `ReconOrder.of(input_spec.shape)` for square planes
  indexed by row. Use `state.work_index(ReconOrder)` for those planes.
- Return a partial for each declared reduction. The coordinator combines them
  in assignment and window order, then calls `finalize` once per declaring step.
  The Stage publishes a list per artifact key in step order. This example
  computes one square root after summing the squared samples. Steps without
  reductions can return `None`. Use buffers for values needed by later steps.

Whole-selection runs execute the sequence in memory. Windowed runs group
adjacent steps and Stages that share a direction. Here the baseline file feeds
both later segments. Only the correction needs a new file at the second change.
The [intermediate lifecycle](windowed-streaming.md) applies to all of these
files. The runner retires private work after use.

Segment `start` and `stop` still index authored Stages. Optional
`stage_step_start` and `stage_step_stop` select a suffix of the first Stage
and a prefix of the last, with an exclusive stop. Each boundary reports
`payload_bytes` written, `estimated_file_bytes` including NPY headers and
`estimated_read_bytes` for the next segment, including rereads and overlapping
context. In window timings, `step` identifies the Stage, `stage_step` names
the operation and `stage_step_index` gives its zero-based position.

## Register a built-in Stage

Make both edits before importing the Stage registry; registry/dispatch
completeness is checked at import time.

1. In `lftomo/pipeline/stages/__init__.py`, import
   `SinogramScaleStage` from `.example_sino_scale`, add
   `"example.sino_scale": SinogramScaleStage` to `STAGE_REGISTRY`, and add
   `"SinogramScaleStage"` to `__all__`.
2. In `lftomo/pipeline/dispatch.py`, add `"example.sino_scale"` to
   `_BOUNDED_PROCESS`. Each built-in key belongs to exactly one dispatch group.
   For a built-in multi-step Stage, add its key to `_COMPOSITE_PROCESS` with
   `_MULTI_STEP_DISPATCH` as the value. The base uses the same classification
   for extension Stages.

The YAML entry below can then follow an attenuation-producing Stage in an
existing reconstruction pipeline. YAML keeps `params` as its serialized mapping;
`StageConfig` validates supplied keys and values against the registered `Params`
model. Required values may remain unresolved in a template until materialization.
`create_stage` requires the complete parameter model and supplies the occurrence
and dispatch metadata.

```yaml
- kind: example
  algorithm: sino_scale
  params:
    gain: 2.0
```

## Out-of-tree Stages

For an external Stage, put the [row kernel example](#implement-the-row-kernel)
in an importable `my_stages.py` outside `lftomo`. Skip the two built-in edits.
At the end of that module add

```python
from lftomo.pipeline.stages import register_stage

register_stage(SinogramScaleStage.name, SinogramScaleStage)
```

Use the same YAML entry above. Install the module or put its directory on
`PYTHONPATH` for the coordinator and workers. In Python, import it before
loading the configuration. Guard the run so a spawned process can safely
import the script.

```python
import my_stages
from lftomo.runner import run_reconstruction

if __name__ == "__main__":
    run_reconstruction("pipeline.yaml", "scan.yaml")
```

From the command line, name each trusted registration module explicitly.
Repeat the option for multiple modules and on subsequent CLI invocations,
including `resume` and `rerun`.

```console
lftomo-run pipeline.yaml scan.yaml --stage-module my_stages
lftomo-experiment run experiment.yaml scan.yaml --root results --stage-module my_stages
```

Imports run before parameter validation. Use a unique key and keep the class
at module scope. Duplicate keys raise an error. To adapt a built-in, register
a subclass. A class-level `DispatchSpec`
is honored, including the one on `MultiStepStage`. Otherwise `SinogramStage`
and `ProjectionStage` default to the bounded row and projection kernels.
A plain `Stage` must declare dispatch on the class or pass `dispatch=` to
`register_stage`. Import `DispatchKind` and `DispatchSpec` from `lftomo.pipeline`.
For example, `DispatchSpec(DispatchKind.PROCESS,
"run_projection_kernel", per_projection=True)` gives every worker the full
buffer. Use `state.work_indices("Theta")` or `state.work_index()` and the
source mapping [described above](#implement-the-row-kernel). Test a single
assigned projection and check that its neighbors stay unchanged.

Implement the base's kernel and declare the contract your operation needs.
Define `Params` for any parameters. Override `contract_for` only for facts
that vary with those parameters. Declare `output_request`, `artifact_requests`
and `bounded_work_requests` only for output handoffs, persistent buffers and
segment work respectively. Multi-step reductions and CUDA span participation
are optional and follow the same rules as for built-ins.

Spawned experiment trials import the requested modules. Only replay trusted
result roots, since `ExperimentLifecycle.from_replay()` imports the modules
recorded in the bundle. Experiment prefix caching stops before an external
Stage even if it declares `cacheable_prefix=True`. The code identity covers
lftomo alone. After editing a module, start a fresh process and use `rerun`
to recompute completed trials.

## Add the minimum test

Create `tests/pipeline/test_example_sino_scale.py`. It checks configured
construction, the in-place result in both layouts, and the planner's bounded
row path. The input is an explicit arithmetic example; no projection files are
read.

```python
import numpy as np
import pytest

from lftomo.config import (
	Acquisition, Detector, Recon, Scan, StageConfig, TIFFStackProjections,
)
from lftomo.pipeline import (
	DataDomain, ExecutionKind, LocalArray, Pipeline, PipelineState,
)
from lftomo.pipeline.stages import SinogramScaleStage, create_stage
from lftomo.util.shapes import ProjOrder, SinoOrder


@pytest.mark.parametrize("layout", [ProjOrder, SinoOrder])
def test_sinogram_scale(layout):
	config = StageConfig(kind="example", algorithm="sino_scale", params={"gain": 2})
	scan = Scan(
		energy_keV=20, pixel_size_um=1, n_projections=4, degrees_per_fov=180,
		detector=Detector(pixel_size_um=1, rows=3, columns=5),
		acquisition=Acquisition(n_projections=4, rotation_end_deg=180),
		projections=TIFFStackProjections(format="tiff_stack", path="unused"),
	)
	shape = scan.projection_shape().to(layout)
	working = np.arange(60, dtype=np.float32).reshape(shape.as_tuple())
	expected = working * 2
	state = PipelineState(
		working_array=LocalArray(working, shape), scan=scan, recon=Recon(pipeline=[config]),
		domain=DataDomain.ATTENUATION,
	)
	stage = create_stage(config)
	pipeline = Pipeline(
		[stage], initial_layout=layout, initial_domain=state.domain,
	)

	result = pipeline.run(state)

	assert isinstance(stage, SinogramScaleStage)
	assert np.asarray(result.working_array) is working
	assert result.layout is layout
	assert result.domain is DataDomain.ATTENUATION
	np.testing.assert_array_equal(working, expected)
	expected_kind = (
		ExecutionKind.BOUNDED_SINOGRAM if layout is ProjOrder
		else ExecutionKind.SEQUENTIAL
	)
	assert pipeline.plan.segments[0].kind is expected_kind
```

Run the example and registration checks:

```bash
python -m pytest -q tests/pipeline/test_example_sino_scale.py \
  tests/pipeline/test_process_dispatch.py::test_registry_dispatch_is_mechanically_complete
```

For a scientific algorithm, replace the scaling arithmetic and its expectation
with a relevant numerical reference. Add managed-storage or dispatch provenance
checks when the change introduces allocations or worker behavior; the existing
`test_managed_storage.py` and `test_bounded_segments.py` cover those seams.
