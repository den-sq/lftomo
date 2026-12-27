# Agent instructions

These instructions apply to the entire `lftomo` repository. Keep this file
concise: exact behavior belongs in the referenced source, documentation, and
regression tests rather than in a second specification here.

## Before implementation

- Reuse before reinventing. Inspect the repository for the owning abstraction,
  helper, or contract before adding one. Ask: "Am I adding a second way to do
  what a named canonical facility already does?"
- Surface a load-bearing choice before implementing it when the issue does not
  determine correctness, ownership or lifecycle, concurrency, resource
  behavior, persistence, compatibility, or an operator-visible contract.
  State the alternatives, existing seam inspected, proposed choice, and
  consequences. Stop for explicit approval if the choice changes scope or
  introduces an overlapping mechanism.
- Make the smallest cohesive change that composes with, and where necessary
  extends, the owning seam. A smaller local diff is not preferable when it
  creates a parallel architecture.
- Treat a new warning caused by the change as a finding: fix it or cite and
  explain it in the implementation record.

## Canonical ownership

### Windows and padding

Read `docs/window-model.md` first. If this file and that page disagree, the page wins.

- There is one `TomoWindow` for the region being worked on. Take everything from it:
  - rows in the scan: `window.index`, `window.frange`
  - rows held, with padding: `window.with_pad()`
  - the same rows in the buffer: `window.internal`, `window.internal.with_pad()`
  - loops and work for workers: `int_iter()`, `step_iter()`, `slice_iter()`
- The rows a Stage writes come from `window.rescope(pad=...)`. The page has the number to pass and a
  worked chain of Stages. Make that window where it is used, and do not store it.
- Index a buffer only with `internal`. Scan rows are not buffer rows.
- A Stage reads only the rows the Stage before it wrote. It does not read every row the buffer holds.
- `packed_index` finds a window's rows in an array that holds the whole selection of a run. It has four
  places, listed on the page. Ask the owner before adding one. Do not use it on a window's own buffer.
- A Stage always has a window. Do not write a path for `source_window is None`.
- Do not make a second window, `DataRef` or range for the same region. Do not store or pass copies of start,
  stop, pad, shape or offset numbers, pass the window.
- Do not add a class, field, method or parameter to `DataRef`, `TomoWindow`, `TomoDataSet`, `DataRange`,
  `DataShape` or `PipelineState` unless the issue quotes the owner asking for that name.
  `tests/util/test_window_surface.py` pins the list.
- Loop bounds and scratch sizes come from the window, not from the shape of the buffer.
- Use the names in the code. If the window cannot give you what you need, stop and ask the owner.

### Managed storage and work planes

- `lftomo.storage.TypedBuffer` owns bound buffer shape, dtype, and layout.
  Execution reads those facts from the buffer; `LocalArray` adapts borrowed
  NumPy or Dask arrays at input. `BufferSpec` is only an unbound allocation or
  serialization descriptor, never a second geometry record on runtime state
  or worker payloads. Deserialize it into a typed buffer once, and derive it
  from a typed buffer only at a planning or serialization boundary.
- `lftomo.storage.ManagedBuffer`, `StorageBackend`, and `PipelineRunContext`,
  implemented for shared memory by `lftomo.util.mem.SharedNPArray` and
  `SharedNPManager`, own production storage and lifecycle.
- Route the work planes of the Vo-family stripe Stages through that seam. This
  rule is for those Stages only, not for the temporaries of other Stages.
  A Stage declares segment workspace through `Stage.bounded_work_requests`
  using `BufferSpec`. "Bounded" describes lifetime, not extent: the generic
  execution lifecycle merges requests across the segment, allocates each once
  per segment execution, gives each worker a view for its assigned `DataRange`
  (or, for per-worker work, its own slot), and retires it when the segment
  completes. A workspace's extent on the
  dispatched axis is the extent the Stage computes, taken from the canonical
  window as described under "Windows and padding", never from the bound
  buffer or `with_pad()` by default.
- Workers hold the window and the shared buffer. The assigned `DataRange`
  selects which of the Stage's computed samples a worker processes, and
  `TomoWindow` translates those ordinals to source coordinates.
- The requesting Stage owns only the algorithm-specific parts of its
  workspace: dtype, initialization, and padding the algorithm generates itself
  (for example `stripe.fw`'s mirrored Θ extension), which it still expresses
  through `TomoWindow`. The extent on the windowed axis comes from the window,
  not from the Stage or the executor. Temporary work is separate from
  persistent artifacts and prefix-cache state.
- Declare persistent read-only buffers in `Stage.artifact_requests(input_spec)`.
  Each `ArtifactRequest` owns the key, buffer spec, role, build signature and
  optional comparison function. Pass it to `run_artifact(state, request, build)`
  in `lftomo.pipeline.core`. Preflight and execution use the same signature
  comparison to reuse a buffer across windows of a segment. The requests are
  the sole source of persistent keys for the runner and prefix cache. The
  cache skips artifacts the Stage did not create.
- Declare unavoidable output temporaries created by external numerical
  libraries. Do not promise zero allocation when the external API cannot
  provide it.
- Consult `docs/api-pipeline.md`, `tests/pipeline/test_managed_storage.py`, and
  `tests/pipeline/test_buffer_planning.py`.

### Parallel dispatch

- In the order-aware Stage and Vo execution path, preserve the run-scoped
  process executor and gather-once / run-chain / scatter-once design in
  `lftomo.pipeline.execution` and `lftomo.pipeline.dispatch`.
- Do not create nested pools. Keep the work planes of the Vo-family stripe
  Stages indexed by source/window row and independent of worker count.
- Other Stages may request per-worker scratch (`BoundedWorkRequest.per_worker`).
  If any stage requests per-worker scratch, each worker has an assigned
  scratch. Per-worker requests share one role, so the same scratch is reused
  between stages for that same worker. The executor hands each worker process
  its slot; a Stage reads the first unit of the buffer it is given.
- This does not prohibit separately justified bounded concurrency for I/O or
  event persistence. For CPU-heavy work, explicitly account for the supported
  Python versions, the GIL, external-engine threading, and process ownership;
  threads are not a silent default.
- Keep `lftomo.pipeline.stages.STAGE_DISPATCH` complete. Consult
  `docs/order-aware-layout.md`, `docs/stripe-chain-regression.md`,
  `tests/pipeline/test_process_dispatch.py`, and
  `tests/pipeline/test_bounded_segments.py`.

### Logging and progress events

- Send operator output through `log.write`, write machine-readable output to
  files, report experiment progress through the span events and `ProgressEvent`,
  and use `warnings` for Python deprecations.
- `lftomo.util.log.Logger`/`LOG` are the human and operator logging seam.
  `lftomo.experiment.events.ProgressEvent` and `ProgressEventWriter` are the
  structured durable progress seam. They are complementary, not
  interchangeable.
- Do not add direct timestamp formatting, implicit CWD log files,
  `print`-based operational logging, or a private progress stream. Presentation
  belongs in `hatmehyt`; lftomo owns the structured event and logging contract.
- Consult `tests/util/test_log.py` and `tests/experiment/test_lifecycle.py`.

### Acquisition and pipeline contracts

- Preserve projection provenance through `lftomo.angles`, the acquisition
  models in `lftomo.config.models`, and `TomoDataSet.angles` and
  `acquisition_indices`. The authoritative semantics and regression coverage
  are in `docs/irregular-projection-angles.md`, `tests/test_angles.py`, and
  `tests/test_tier2_irregular_angles.py`.
- Extend the public `Stage`, `StageContract`, and `PipelineState` contracts in
  `lftomo.pipeline.core` and the public configuration models in
  `lftomo.config.models`; do not fork them into an algorithm-local lifecycle or
  configuration path. Consult `docs/api-pipeline.md` and
  `tests/pipeline/test_core.py`.

## Issues and PRs

- Every issue starts with the user's instruction, quoted word for word. If the quote is missing, stop
  and ask for it.

The rules below apply to all execution core items, including but not limited to windowing, memory and
buffer management, storage management, and streaming.

- Change the call sites the issue lists. If you need a name that is not under "Names: Added", stop and ask.
  "Names" does not include the creation of private helper functions or other non-public API not directly
  addressed in the issue.
- Do not edit this file or `docs/window-model.md` in a feature PR.
- In the PR, give the names added and removed, the net source lines, and for each changed Stage the
  expression its row loop comes from.
- "Same output as before" is not the pass mark when the issue lists output that may change.

## Verification and review record

- Run the smallest relevant test selection while iterating, then the supported
  non-Tier-2 suite when the change is broad enough to warrant it. Do not run
  data-dependent Tier-2 or acceptance work unless the task calls for it and
  the required external data is available.
- For architecture-sensitive behavior, prove the canonical seam was exercised;
  output equivalence alone is insufficient. The proof is PR evidence, not a
  new test: state the seams the change uses, the existing seams searched, and
  paste the evidence that each was exercised (an allocation report, lifecycle
  events, a dispatch trace, or a public-adapter identity check) in the PR
  template's `Shared-basis audit` and `Verification` sections.
- Do not add a test that reads the source of `lftomo/`, with `ast`, with
  `inspect` or as text, to check names, counts or spelling. A test runs the
  code and fails when the output is wrong. A rule about how code is written
  goes in this file and is checked in review. Do not add tests that only
  assert how one change is wired to a seam.

## Code Review Rules

- Every implementation PR must complete the repository PR template's
  `Shared-basis audit` and retain any load-bearing decisions that were surfaced
  before implementation.
- Treat an undeclared overlapping mechanism as a defect even when output tests
  pass. Require the PR's seam evidence when the change concerns storage,
  windowing, logging, lifecycle, dispatch, or another canonical ownership seam.
- Treat a test that reads source text, or a test that only asserts one
  change's wiring to a seam, as a finding.
