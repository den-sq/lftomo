# GPU branch integration and ownership

This is the working agreement for `experiment/gpu-resident` in
`den-sq/lftomo`. It supports development on multiple machines without formal
issues or pull requests at this stage. It does not replace [AGENTS.md](../AGENTS.md)
or the existing pipeline contracts, and does not imply that a GPU-resident
backend is already implemented.

## Branches and integration

- `experiment/gpu-resident` is the shared integration branch. The primary
  AAA592 reconstruction worker is its initial integrator and pushes coherent,
  checked milestones there.
- Each worker develops on a separate branch, for example
  `work/gpu-worker2-stripe-kernels`, based on the shared branch. Push task
  branches to GitHub so another machine can inspect or continue the work.
- Agree on the task, owner, affected interfaces and base commit before working
  concurrently on overlapping code. Hand over the branch name and commit hash
  when work is ready for integration; unfinished work remains explicitly
  identified on its task branch.
- The integrator fetches the task branch, reviews the diff and its verification,
  and integrates it using a fast-forward or merge. No PR is required.
- Preserve published shared history: do not rebase or force-push the integration
  branch. If a push is rejected because it advanced, fetch and reconcile those
  commits, then repeat checks affected by the reconciliation.
- The integrator also merges `origin/master` at suitable checkpoints, resolves
  conflicts and checks affected behavior before pushing. Other workers then
  merge the updated integration branch into their task branches.

For an existing clone, a second worker can start with:

```bash
git fetch origin
git switch -c work/gpu-worker2-stripe-kernels origin/experiment/gpu-resident
# Commit the agreed task's changes, then publish the task branch.
git push -u origin work/gpu-worker2-stripe-kernels
```

The branch name is an example, not an assignment of stripe work.

## Work ownership

| Area | Coordination responsibility |
| --- | --- |
| Shared branch, upstream merges and integration conflicts | Primary AAA592 worker initially; transfer this role explicitly in a handoff. |
| Storage, buffer lifecycle, planning and execution interfaces | Primary worker initially. Agree interface changes with the integrator before another worker changes their consumers. |
| Individual GPU stages and numerical kernels | Assign one owner per task. Suitable parallel work for the second machine once the buffer/execution interface it needs is agreed. |
| Verification on each machine | The author checks their change locally; the integrator checks the combined result where the change requires it. Record which hardware was actually tested. |

No second-machine implementation task is assigned by this document. Update
this ownership section if the integration or core-interface responsibility
changes. Avoid simultaneous independent designs for the same storage or
execution facility.

## Architectural ownership

GPU support extends the existing owners rather than creating a second runner
or independent device-state model:

- [The window model](window-model.md) remains authoritative for geometry,
  indexing, padding and stage extents. GPU chunking must preserve its support
  and edge rules.
- `TypedBuffer` owns bound shape, dtype and layout. `ManagedBuffer`,
  `StorageBackend` and `PipelineRunContext` own storage and lifetime. Extend
  these seams for device allocations; do not keep competing runtime metadata
  or allocation registries alongside them. See [the pipeline API](api-pipeline.md).
- Stage declarations and the existing execution/dispatch path continue to own
  stage requirements, workspaces and scheduling. See
  [order-aware execution](order-aware-layout.md) and
  [windowed streaming](windowed-streaming.md).

This agreement does not authorize new public window/state APIs or override
the repository's owner-approval requirements. Surface a concrete interface
decision before implementing it.

The initial backend direction is CuPy/CUDA with float32, reusing the supplied
Gridrec implementation where appropriate. Keep compatible consecutive stages
resident within a bounded memory budget, including calibration, halos and
external-library workspaces. Any required host staging must be explicit;
whole-volume residency and a single upload/download are not assumed.

## Checkpoints and evidence

Keep residency/performance changes separate from changes to calibration,
filtering or other scientific semantics. Port existing experimental changes
in cohesive commits after inspecting their dependencies.

For an implementation handoff, use the commit message and accompanying user
update to record the change, relevant interface decisions, verification commands
and results, and remaining limitations. For GPU behavior or performance claims,
identify the tested commit, GPU and software environment, numerical reference,
elapsed time, peak memory and transfer measurements relevant to the claim.
Distinguish component timings from end-to-end timings and untested hardware
from tested hardware.

Use the smallest meaningful checks for the change, broadening them when shared
core behavior warrants it under the repository instructions. Establish
numerical behavior and managed ownership/lifecycle together; output similarity
alone does not demonstrate GPU residency. Documentation-only commits do not
require GPU runs.

Keep scan data, reconstructed images and run-specific benchmark artifacts out
of Git. Share their locations and concise results in the handoff. This page
records the collaboration agreement, not a second experiment log.
