"""Pipeline contract validation and concrete plan construction."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any, Sequence

import numpy as np

from lftomo.pipeline.core import (
	Backend, BufferSpec, MultiStepStage, NumpyBackend, Stage, _StageInput, collect_bounded_work,
)
from lftomo.pipeline.domains import DataDomain
from lftomo.pipeline.planning import (
	Materialization,
	MaterializationKind,
	ExecutionKind,
	PipelinePlan,
	PlanSegment,
	PlanStep,
	_intermediate_request,
	build_allocation_schedule,
)
from lftomo.util.window import TomoDataSet, TomoWindow
from lftomo.util.shapes import ProjOrder, SinoOrder


class ValidationMode(str, Enum):
	"""Validation scope for a complete YAML pipeline or reusable fragment."""

	COMPLETE = "complete"
	FRAGMENT = "fragment"


@dataclass
class PipelineValidationError(ValueError):
	"""Base class for Pipeline validation failures."""

	stage: str
	field: str
	message: str

	def __str__(self) -> str:
		return f"{self.stage}: {self.field}: {self.message}"


class ShapeCompatibilityError(PipelineValidationError):
	"""Raised when adjacent Stage layout contracts do not compose."""


class DomainCompatibilityError(PipelineValidationError):
	"""Raised when Stage domains do not compose monotonically."""


class CompletePipelineError(PipelineValidationError):
	"""Raised when a complete runner/YAML pipeline violates its skeleton."""


class RowIdentityError(PipelineValidationError):
	"""Raised when a detector-row operation follows detector resampling."""


class MissingMetadataError(PipelineValidationError):
	"""Raised when a Stage requires metadata absent from Scan."""


class MissingArtifactError(PipelineValidationError):
	"""Raised when a Stage consumes an artifact no upstream Stage produces."""


class BackendCompatibilityError(PipelineValidationError):
	"""Raised when a Stage requires a capability the backend does not provide."""


class MutationForkError(PipelineValidationError):
	"""Raised when a fork assumes a shared prefix after upstream mutation."""


def _cuda_projection_kernel(stage: Stage, *, in_span: bool = False) -> bool:
	# A Torch CUDA stage can consume an existing CuPy span without making
	# CuPy or a GPU backend a new requirement for standalone HoToPy calls.
	return callable(getattr(stage, "cuda_kernel", None)) and (
		stage.contract.resources.requires_gpu or (in_span and getattr(stage.params, "device", None) == "cuda")
	)


def _cuda_projection_source(stage: Stage) -> bool:
	"""A CUDA Stage whose ``_cuda_source`` binds the kernel that fills a projection span's planes from the raw upload."""
	params = getattr(stage, "params", None)
	return getattr(params, "device", None) == "cuda" and callable(getattr(stage, "_cuda_source", None))


def _executed(stages: Sequence[Stage], index: int) -> int:
	"""First position from ``index`` whose Stage runs; execution skips no-op Stages."""
	while index < len(stages) and stages[index].contract.no_op:
		index += 1
	return index


def _executed_names(stages: Sequence[Stage], start: int, stop: int) -> tuple[str, ...]:
	return tuple(stage.name for stage in stages[start:stop] if not stage.contract.no_op)


def _cuda_sinogram_kernel(stage: Stage) -> bool:
	from lftomo.pipeline.stages.stripe import _DeviceStripeStage

	return isinstance(stage, _DeviceStripeStage) and stage.contract.resources.requires_gpu


def _cuda_sinogram_stop(stages: Sequence[Stage], index: int) -> int | None:
	"""Exclusive stop of the ``CUDA_SINOGRAM`` span starting at ``index``, if one starts there.

	Consecutive CUDA stripe Stages form the span. A following ``recon.gridrec_cuda``
	joins it and reconstructs from the device rows; manual centers between them
	only supply the center artifact, and no-op Stages do not run, so neither
	breaks it.
	"""
	from lftomo.pipeline.stages.center import ManualCenterStage
	from lftomo.pipeline.stages.gridrec_cuda import GridrecCudaStage

	if not _cuda_sinogram_kernel(stages[index]):
		return None
	stop = index + 1
	while (following := _executed(stages, stop)) < len(stages) and _cuda_sinogram_kernel(stages[following]):
		stop = following + 1
	tail = _executed(stages, stop)
	while tail < len(stages) and type(stages[tail]) is ManualCenterStage:
		tail = _executed(stages, tail + 1)
	return tail + 1 if tail < len(stages) and type(stages[tail]) is GridrecCudaStage else stop


def _fused_reconstruction_start(stages: Sequence[Stage], index: int) -> int:
	"""First Stage of the ``CUDA_SINOGRAM`` span that reconstructs at ``index``, else ``index``."""
	position = 0
	while position < index:
		stop = _cuda_sinogram_stop(stages, position)
		if stop is not None and stop > index:
			return position
		position = position + 1 if stop is None else stop
	return index


def _has_path(obj: Any, dotted_path: str) -> bool:
	current = obj
	for part in dotted_path.split("."):
		if isinstance(current, dict):
			if part not in current:
				return False
			current = current[part]
		else:
			if not hasattr(current, part):
				return False
			current = getattr(current, part)
		if current is None:
			return False
	return True


def _layout_name(layout: type[Any] | None) -> str:
	return "unknown" if layout is None else layout.__name__


def _domain_name(domain: DataDomain | None) -> str:
	return "unknown" if domain is None else domain.name.lower()


def _complete_skeleton(stages: tuple[Stage, ...] | list[Stage]) -> None:
	if not stages or not stages[0].name.startswith("read."):
		raise CompletePipelineError(
			stage="0:<pipeline>", field="read",
			message="complete pipelines must begin with exactly one read Stage",
		)
	read_indices = [index for index, stage in enumerate(stages) if stage.name.startswith("read.")]
	if read_indices != [0]:
		raise CompletePipelineError(
			stage=f"{read_indices[-1]}:{stages[read_indices[-1]].name}", field="read",
			message="complete pipelines may only read at index 0",
		)


def _declarations(stages, scan, dataset, window, artifacts, buffer):
	"""Resolve each handoff in order, including the window a Stage publishes."""
	role = _intermediate_request(buffer).role if buffer is not None else None
	for stage in stages:
		context = request = None
		persistent = ()
		if dataset is not None and window is not None:
			context = _StageInput(buffer, role, scan, dataset, window, artifacts, stage)
			if buffer is not None or not stage.contract.accepted_layouts:
				request = stage.output_request(context)
				persistent = stage.artifact_requests(context)
		yield context, buffer, request, persistent
		if request is not None:
			buffer, role = request.buffer_spec, request.role
		if window is not None and buffer is not None and buffer.layout in (ProjOrder, SinoOrder):
			window = stage.output_window(window)


def validate_pipeline(
	stages: tuple[Stage, ...] | list[Stage],
	scan: Any,
	backend: Backend | None = None,
	available_artifacts: Any = (),
	*,
	mode: ValidationMode | str = ValidationMode.FRAGMENT,
	initial_layout: type[Any] | None = None,
	initial_domain: DataDomain | None = None,
	initial_buffer: BufferSpec | None = None,
	enable_aliasing: bool = True,
	enable_engine_aliasing: bool = True,
	external_pins: tuple[str, ...] = (),
	dataset: TomoDataSet | None = None,
	source_window: TomoWindow | None = None,
	workers: int = 1,
) -> PipelinePlan:
	"""Validate a Stage sequence and return its resolved execution plan.

	Supply both ``dataset`` and ``source_window`` to size Stage allocations.
	Without either, the schedule covers only the supplied ``initial_buffer``.
	``workers`` is the executor's process count, which sizes per-worker work.
	"""

	try:
		mode = ValidationMode(mode)
	except ValueError as error:
		raise ValueError("validation mode must be 'complete' or 'fragment'") from error
	if mode is ValidationMode.COMPLETE:
		_complete_skeleton(stages)
		current_layout = None
		current_domain = None
	else:
		if initial_buffer is not None and initial_layout not in (None, initial_buffer.layout):
			raise ValueError("initial layout disagrees with the input buffer")
		current_layout = initial_layout if initial_buffer is None else initial_buffer.layout
		current_domain = initial_domain

	backend = backend or NumpyBackend()
	produced_artifacts = set(available_artifacts)
	upstream_mutated = False
	row_identity_available = True
	normalize_transitions = 0
	attenuation_transitions = 0
	steps: list[PlanStep] = []
	warnings: list[str] = []
	artifacts = available_artifacts if isinstance(available_artifacts, Mapping) else {}
	declarations = _declarations(stages, scan, dataset, source_window, artifacts, initial_buffer)
	inputs = []

	for index, stage in enumerate(stages):
		occurrence = getattr(stage, "occurrence_id", None)
		stage_name = f"{occurrence if occurrence is not None else index}:{stage.name}"
		contract = stage.contract
		input_layout = current_layout
		input_domain = current_domain

		accepted = contract.accepted_layouts
		if (
			current_layout is not None
			and accepted is not None
			and current_layout not in accepted
			and current_layout not in contract.bounded_views_from
		):
			expected = ", ".join(item.__name__ for item in accepted)
			raise ShapeCompatibilityError(
				stage=stage_name, field="accepts",
				message=f"accepts ({expected}), got {_layout_name(current_layout)}; add an explicit layout.convert",
			)

		accepted_domains = contract.accepts_domain
		if current_domain is not None and accepted_domains is not None and current_domain not in accepted_domains:
			expected = ", ".join(item.name.lower() for item in accepted_domains)
			raise DomainCompatibilityError(
				stage=stage_name, field="accepts_domain",
				message=f"accepts ({expected}), got {_domain_name(current_domain)}",
			)

		output_layout = contract.output_layout(current_layout)
		output_domain = contract.output_domain(current_domain)
		if (
			current_layout in (ProjOrder, SinoOrder)
			and output_layout in (ProjOrder, SinoOrder)
			and output_layout is not current_layout
			and stage.name != "layout.convert"
			and not contract.fused_transition
		):
			raise ShapeCompatibilityError(
				stage=stage_name, field="produces",
				message="tomography layout changes require layout.convert or fused_transition=True",
			)
		if current_domain is not None and output_domain is not None and output_domain.value < current_domain.value:
			raise DomainCompatibilityError(
				stage=stage_name, field="produces_domain",
				message=f"domain cannot move backward from {_domain_name(current_domain)} to {_domain_name(output_domain)}",
			)

		if current_domain is DataDomain.RAW and output_domain is DataDomain.TRANSMISSION:
			if not stage.name.startswith("normalize.") and stage.name != "weighted-normalize":
				raise DomainCompatibilityError(
					stage=stage_name, field="produces_domain",
					message="only normalize Stages may convert raw counts to transmission",
				)
			normalize_transitions += 1
		if current_domain is DataDomain.TRANSMISSION and output_domain is DataDomain.ATTENUATION:
			attenuation_transitions += 1

		for metadata_path in contract.required_metadata:
			if not _has_path(scan, metadata_path):
				raise MissingMetadataError(
					stage=stage_name, field=f"required_metadata.{metadata_path}",
					message="missing from Scan config",
				)

		for artifact_name in contract.consumes_artifacts:
			if artifact_name not in produced_artifacts:
				raise MissingArtifactError(
					stage=stage_name, field=f"consumes_artifacts.{artifact_name}",
					message="not produced by an upstream Stage",
				)

		if contract.resources.requires_gpu and not backend.supports_gpu:
			raise BackendCompatibilityError(
				stage=stage_name, field="resources.requires_gpu",
				message=f"Stage requires GPU but backend {backend.name!r} does not support GPU execution",
			)

		if contract.forks_pipeline and upstream_mutated:
			raise MutationForkError(
				stage=stage_name, field="forks_pipeline",
				message="cannot share a prefix after an upstream Stage mutated input state",
			)

		if contract.requires_row_identity and not row_identity_available:
			raise RowIdentityError(
				stage=stage_name, field="requires_row_identity",
				message="detector row identity was destroyed by an upstream resampling Stage",
			)

		step_warnings: list[str] = []
		if contract.no_op:
			message = f"{stage_name} changes nothing as configured; it is planned but not executed"
			step_warnings.append(message)
			warnings.append(message)
		preferred = contract.preferred_layout
		if input_layout is not None and preferred is not None and input_layout is not preferred:
			message = (
				f"{stage_name} accepts {_layout_name(input_layout)} but prefers {preferred.__name__}"
			)
			step_warnings.append(message)
			warnings.append(message)

		materializations: list[Materialization] = []
		if stage.name == "layout.convert":
			reason = str(getattr(stage.params, "reason", "")).strip()
			if not reason:
				raise ShapeCompatibilityError(
					stage=stage_name, field="reason",
					message="YAML-authored layout conversions require a non-empty reason",
				)
			if input_layout is not None and output_layout is input_layout:
				raise ShapeCompatibilityError(
					stage=stage_name, field="produces",
					message="layout.convert must change the current layout",
				)
			materializations.append(Materialization(
				MaterializationKind.LAYOUT_CONVERSION, reason=reason,
			))

		context, input_buffer, request, persistent = next(declarations)
		inputs.append(context)
		step_work = None
		if isinstance(stage, MultiStepStage) and not contract.no_op and context is not None and input_buffer is not None:
			step_work = tuple(
				item._for_dispatch(None, workers)
				for item in collect_bounded_work((stage,), context._work(read=True))
			)
		# TomoPy works on contiguous float32 SinoOrder sinograms of the reconstructed rows and columns. It copies
		# projection-order input itself; a lateral pad makes the Stage build that array, padded, in any layout.
		pad = getattr(getattr(stage, "params", None), "lateral_pad", 0)
		if stage.materializes_tomopy_input and (input_layout is ProjOrder or pad):
			allocation = None if request is None else request._physical_spec
			sinograms = None if allocation is None else SinoOrder(
				Y=allocation.shape.Y, Theta=context.source_window.internal.shape.Theta,
				X=allocation.shape.X + 2 * pad,
			)
			materializations.append(Materialization(
				MaterializationKind.TOMOPY_BOUNDARY,
				reason=(
					f"the Stage edge-pads TomoPy's contiguous SinoOrder working array by {pad} columns a side"
					if pad else "TomoPy materializes its contiguous SinoOrder working array"
				),
				hidden=not pad,
				bytes=None if sinograms is None else sinograms.nbytes(np.float32),
			))
		steps.append(PlanStep(
			index=index, stage_name=stage.name,
			input_layout=input_layout, output_layout=output_layout,
			input_domain=input_domain, output_domain=output_domain,
			materializations=tuple(materializations), warnings=tuple(step_warnings),
			input_buffer=input_buffer, output_request=request, artifact_requests=persistent, _step_work=step_work,
		))
		upstream_mutated = upstream_mutated or contract.mutates_input
		row_identity_available = row_identity_available and not contract.resamples_detector
		produced_artifacts.update(contract.produces_artifacts)
		current_layout = output_layout
		current_domain = output_domain

	if mode is ValidationMode.COMPLETE:
		if normalize_transitions != 1:
			raise CompletePipelineError(
				stage="<pipeline>", field="normalize",
				message=f"expected exactly one raw-to-transmission transition, found {normalize_transitions}",
			)
		if any(stage.name.startswith("recon.") for stage in stages) and attenuation_transitions != 1:
			raise CompletePipelineError(
				stage="<pipeline>", field="attenuation",
				message=f"expected exactly one transmission-to-attenuation transition, found {attenuation_transitions}",
			)

	from lftomo.pipeline.stages.phase import NegativeLogStage

	segments: list[PlanSegment] = []
	index = 0
	while index < len(stages):
		stage = stages[index]
		step = steps[index]
		contract = stage.contract
		# A no-op Stage gets no segment of its own, and spans are planned as if
		# it were absent: one may cover its position without running it.
		if contract.no_op:
			index += 1
			continue
		# CUDA projection kernels consume their own canonical read extent on
		# the same lease, which a CUDA normalizer can produce. A point log can
		# terminate that sequence.
		following = _executed(stages, index + 1)
		if (_cuda_projection_kernel(stage) or (
			_cuda_projection_source(stage)
			and following < len(stages) and _cuda_projection_kernel(stages[following], in_span=True)
		)):
			stop = index + 1
			while (following := _executed(stages, stop)) < len(stages) and _cuda_projection_kernel(
				stages[following], in_span=True,
			):
				stop = following + 1
			following = _executed(stages, stop)
			if following < len(stages) and type(stages[following]) is NegativeLogStage:
				stop = following + 1
			segments.append(PlanSegment(index, stop, ExecutionKind.CUDA_PROJECTION,
				_executed_names(stages, index, stop)))
			index = stop
			continue
		stop = _cuda_sinogram_stop(stages, index)
		if stop is not None:
			segments.append(PlanSegment(index, stop, ExecutionKind.CUDA_SINOGRAM,
				_executed_names(stages, index, stop)))
			index = stop
			continue
		bounded = (
			step.input_layout is ProjOrder
			and ProjOrder in contract.bounded_views_from
			and step.output_layout is step.input_layout
			and step.output_domain is step.input_domain
			and not contract.consumes_artifacts
			and not contract.produces_artifacts
			and not contract.forks_pipeline
			and callable(getattr(stage, "run_sinogram", None))
		)
		if not bounded:
			segments.append(PlanSegment(
				start=index, stop=index + 1, kind=ExecutionKind.SEQUENTIAL,
				stage_names=(stage.name,),
			))
			index += 1
			continue
		stop = index + 1
		while (following := _executed(stages, stop)) < len(stages):
			next_stage = stages[following]
			next_step = steps[following]
			next_contract = next_stage.contract
			if not (
				not _cuda_sinogram_kernel(next_stage)
				and next_step.input_layout is ProjOrder
				and ProjOrder in next_contract.bounded_views_from
				and next_step.output_layout is next_step.input_layout
				and next_step.output_domain is next_step.input_domain
				and not next_contract.consumes_artifacts
				and not next_contract.produces_artifacts
				and not next_contract.forks_pipeline
				and callable(getattr(next_stage, "run_sinogram", None))
			):
				break
			stop = following + 1
		segments.append(PlanSegment(
			start=index, stop=stop, kind=ExecutionKind.BOUNDED_SINOGRAM,
			stage_names=_executed_names(stages, index, stop),
		))
		index = stop

	resolved_steps = tuple(steps)
	resolved_segments = tuple(segments)
	schedule = build_allocation_schedule(
		resolved_steps, stages, inputs,
		enable_aliasing=enable_aliasing,
		enable_engine_aliasing=enable_engine_aliasing,
		external_pins=external_pins,
		segments=resolved_segments,
		initial_buffer=initial_buffer,
		workers=workers,
	)
	return PipelinePlan(
		steps=resolved_steps, segments=resolved_segments, warnings=tuple(warnings),
		allocation_schedule=schedule,
	)
