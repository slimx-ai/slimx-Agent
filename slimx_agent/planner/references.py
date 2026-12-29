"""How one planned step names the output of another.

While a plan is a proposal a reference is a 1-based position ("1" is the first step). A host
stores the producer's step id instead, and maps ids back to positions when it copies steps.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, cast
from uuid import UUID

from slimx_agent.planner.schema import AgentPlanStep

# The host-owned ``input_refs`` key naming earlier steps whose output a step is given. A plan holds
# 1-based plan positions ("1" is the first step); a persisted step holds its producers' step ids
# (``bind_step_outputs``), and a copied plan maps ids back to positions (``copied_input_refs``).
STEP_OUTPUTS_REF = "step_outputs"
# A continued plan's reference to a completed output of the attempt it continues (step ids of that
# run). Host-written only; the step receives that output exactly as ``step_outputs`` would.
CARRIED_STEP_OUTPUTS_REF = "carried_step_outputs"
# The steps whose successful output is text.
STEP_OUTPUT_PRODUCER_TYPES = ("model_call", "compare_models", "create_synthesis")
# The steps whose request carries the outputs they name (a write_file only in a build run, the one
# mode that executes it). The host supplies synthesis and report context automatically.
STEP_OUTPUT_CONSUMER_TYPES = ("model_call", "compare_models", "write_file", "apply_annotations")


def _annotation_call(step: AgentPlanStep) -> bool:
    # Validate the proposal shape only. The host must prove the key belongs to a frozen
    # source window and the earlier call actually saw that window before admitting a write.
    key = (step.params or {}).get("annotation_window")
    return step.type == "model_call" and isinstance(key, str) and bool(key.strip())


def step_output_problems(steps: Sequence[AgentPlanStep]) -> list[str]:
    """Every ``step_outputs`` reference must name an earlier step that produces output text."""
    problems: list[str] = []
    producers = ", ".join(STEP_OUTPUT_PRODUCER_TYPES)
    consumers = ", ".join(STEP_OUTPUT_CONSUMER_TYPES)
    for index, step in enumerate(steps, start=1):
        values = (step.input_refs or {}).get(STEP_OUTPUTS_REF) or []
        if step.type == "apply_annotations" and (
            not values or set(step.input_refs or {}) != {STEP_OUTPUTS_REF} or step.params
        ):
            problems.append(
                f"Step {index} apply_annotations requires only input_refs.step_outputs "
                "naming this run's earlier annotation calls, without write parameters."
            )
            continue
        if values and step.type not in STEP_OUTPUT_CONSUMER_TYPES:
            problems.append(
                f"Step {index} {step.title!r} ({step.type}) does not receive earlier outputs "
                f"through input_refs.{STEP_OUTPUTS_REF}. Use this field only on {consumers} steps. "
                "The host assembles context automatically for create_synthesis and compose_report. "
                "Earlier outputs may be compacted or omitted to fit."
            )
            continue
        for value in values:
            text = value.strip()
            number = int(text) if text.isascii() and text.isdigit() else 0
            if not 1 <= number < index:
                earlier = f"1 to {index - 1}" if index > 1 else "none: it is the first step"
                problems.append(
                    f"Step {index} {step.title!r}: input_refs.{STEP_OUTPUTS_REF} entry "
                    f"{value[:60]!r} is not the number of an earlier step ({earlier})."
                )
            elif step.type == "apply_annotations" and not _annotation_call(steps[number - 1]):
                problems.append(
                    f"Step {index} apply_annotations requires an earlier annotation model_call "
                    f"with a host-selected annotation_window. Check step {number}."
                )
            elif steps[number - 1].type not in STEP_OUTPUT_PRODUCER_TYPES:
                problems.append(
                    f"Step {index} {step.title!r}: step {number} is a {steps[number - 1].type} "
                    f"step and has no output text; input_refs.{STEP_OUTPUTS_REF} may name only "
                    f"earlier {producers} steps."
                )
    return problems


def rebind_step_outputs(
    before: Sequence[AgentPlanStep], after: Sequence[AgentPlanStep]
) -> list[str]:
    """Keep ``step_outputs`` positions on the same producers after a repair reorders, inserts or
    drops steps. A reference to a removed producer is dropped and returned as a problem."""
    position = {id(step): index for index, step in enumerate(after, start=1)}
    problems: list[str] = []
    for step in after:
        refs = step.input_refs or {}
        if not refs.get(STEP_OUTPUTS_REF):
            continue
        mapped: list[str] = []
        for value in refs[STEP_OUTPUTS_REF]:
            text = value.strip()
            number = int(text) if text.isascii() and text.isdigit() else 0
            producer = before[number - 1] if 1 <= number <= len(before) else None
            if producer is None:
                mapped.append(value)  # already invalid: validation names it
            elif id(producer) in position:
                mapped.append(str(position[id(producer)]))
            else:
                problems.append(
                    f"Step {step.title!r} uses the output of step {number} {producer.title!r}, "
                    "which the plan repair removed."
                )
        step.input_refs = {**refs, STEP_OUTPUTS_REF: mapped}
    return problems


def bind_step_outputs(rows: Sequence[Any]) -> None:
    """Replace the plan positions in new ``AgentStep`` rows (in plan order, ids assigned) with
    their producers' step ids, the persisted form every later reader validates."""
    for index, row in enumerate(rows):
        refs = row.input_refs_json
        if not isinstance(refs, dict) or STEP_OUTPUTS_REF not in refs:
            continue
        ids: list[str] = []
        for value in refs[STEP_OUTPUTS_REF] or []:
            text = str(value).strip()
            number = int(text) if text.isascii() and text.isdigit() else 0
            if not 1 <= number <= index:
                raise ValueError(f"step_outputs entry {str(value)[:60]!r} is not an earlier step")
            ids.append(str(rows[number - 1].id))
        row.input_refs_json = {**refs, STEP_OUTPUTS_REF: list(dict.fromkeys(ids))}


def copied_input_refs(
    row: Any, positions: Mapping[Any, int], *, carry: bool
) -> dict[str, list[str]] | None:
    """A persisted step's ``input_refs`` for a new plan that copies some of its run's steps.

    ``positions`` maps each copied step id to its 1-based position in the new plan. A producer the
    new plan does not carry is the earlier attempt's completed work: with ``carry`` (a continuation
    of that attempt) the step keeps receiving its output (``CARRIED_STEP_OUTPUTS_REF``); a template
    (no ``carry``) holds only positions, so an output of another run is not part of it."""
    refs = row.input_refs_json
    if not isinstance(refs, dict) or not (
        STEP_OUTPUTS_REF in refs or CARRIED_STEP_OUTPUTS_REF in refs
    ):
        return cast("dict[str, list[str]] | None", refs)
    kept: list[str] = []
    carried: list[str] = list(refs.get(CARRIED_STEP_OUTPUTS_REF) or []) if carry else []
    for value in refs.get(STEP_OUTPUTS_REF) or []:
        try:
            producer: UUID | None = UUID(str(value))
        except ValueError:
            producer = None
        if producer in positions:
            kept.append(str(positions[producer]))
        elif getattr(row, "type", None) == "apply_annotations":
            raise ValueError("apply_annotations requires the original producers in this plan")
        elif carry:
            carried.append(str(value))
    if getattr(row, "type", None) == "apply_annotations" and (
        refs.get(CARRIED_STEP_OUTPUTS_REF) or not kept
    ):
        raise ValueError("apply_annotations cannot carry outputs from another run")
    copied = {
        key: value
        for key, value in refs.items()
        if key not in (STEP_OUTPUTS_REF, CARRIED_STEP_OUTPUTS_REF)
    }
    if kept:
        copied[STEP_OUTPUTS_REF] = kept
    if carried:
        copied[CARRIED_STEP_OUTPUTS_REF] = list(dict.fromkeys(carried))
    return copied or None
