"""Read a model's reply as a plan: salvage what is clear, refuse the rest with usable feedback."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

from pydantic import ValidationError

from slimx_agent.contracts import ALLOWED_STEP_TYPES
from slimx_agent.planner.contract import PlanRequest, UnavailableStep, check_limit
from slimx_agent.planner.files import required_input_paths
from slimx_agent.planner.references import STEP_OUTPUTS_REF, step_output_problems
from slimx_agent.planner.schema import (
    PROPOSED_LIMIT,
    AgentPlan,
    AgentPlanStep,
    PlanValidationError,
    RetryablePlanValidationError,
)
from slimx_agent.tools import StepExecutionError


def repair_plan_data(
    data: object,
    *,
    reference_keys: Iterable[str] | None = None,
    _origins: list[int | None] | None = None,
) -> object:
    """Best-effort salvage of a small model's plan *before* strict validation: drop steps whose
    ``type`` isn't in the allowlist (rather than fail the whole plan — or, worse, run a mislabeled
    step) and fill an obviously-missing title. Non-dict input or a non-list ``steps`` is returned
    unchanged so ``validate_plan`` rejects it. Too-many-steps is deliberately NOT truncated here —
    that's left for ``validate_plan`` to reject so a retry-with-feedback can produce a shorter plan
    instead of silently dropping the tail. Keeps the strict validator as the real gate; this only
    widens what a flaky local model can produce and still have accepted. ``reference_keys`` are the
    ``input_refs`` keys the host reads: any other key is removed with a note, and without them
    every key is kept. The caller's ``data`` is never changed."""
    if not isinstance(data, dict):
        return data
    # Schema echo: small models sometimes return the SCHEMA (e.g. assumptions =
    # {"type": "array", "items": …}) instead of values. Salvage what can be salvaged —
    # keep only string assumptions (else []) so a good steps list isn't rejected over
    # garbage assumptions; an echoed/missing steps value becomes [] so validation gives
    # the clean "at least one step" feedback the retry loop can act on.
    assumptions = data.get("assumptions")
    if not isinstance(assumptions, list):
        data = {**data, "assumptions": []}
    else:
        data = {**data, "assumptions": [a for a in assumptions if isinstance(a, str)]}
    steps = data.get("steps")
    if not isinstance(steps, list):
        return {**data, "steps": []}
    repaired: list[dict[str, Any]] = []
    # The planner numbers steps as it wrote them; a dropped step must not shift later references.
    kept: dict[int, int] = {}
    notes: list[str] = []
    for position, raw in enumerate(steps, start=1):
        if (
            not isinstance(raw, dict)
            or not isinstance(raw.get("type"), str)
            or raw.get("type") not in ALLOWED_STEP_TYPES
        ):
            # read() reports omissions to the reviewer. Keep the legacy low-level
            # salvage API's assumptions unchanged when called on its own.
            if _origins is not None:
                notes.append(f"Removed proposed step {position}. It had no supported action type.")
            continue
        if _origins is not None:
            _origins.append(position)
        kept[position] = len(repaired) + 1
        # Models (large ones included) often put the step text under an alias key instead of
        # `instruction` (and the step name under `name`). Adopt the first non-empty alias so a
        # semantically-complete plan isn't rejected — or worse, accepted with empty prompts
        # that only fail later at execution ("model_call requires an instruction").
        if not str(raw.get("instruction") or "").strip():
            for alias in ("description", "prompt", "task", "details"):
                alias_value = str(raw.get(alias) or "").strip()
                if alias_value:
                    raw = {**raw, "instruction": alias_value}
                    break
        title = str(raw.get("title") or raw.get("name") or "").strip()
        if title and not raw.get("title"):
            raw = {**raw, "title": title}
        if not title:
            instruction = str(raw.get("instruction") or "").strip()
            raw = {**raw, "title": instruction[:60] or f"Step {len(repaired) + 1}"}
        # Normalize the proposal before approval. Do not edit an admitted action or infer owners.
        if raw["type"] == "write_file" and isinstance(raw.get("params"), dict):
            params = dict(raw["params"])
            for key in ("provides", "uses"):
                values = params.get(key)
                if isinstance(values, str):
                    values = [values]
                if isinstance(values, list) and all(isinstance(v, str) for v in values):
                    params[key] = list(dict.fromkeys(v.strip() for v in values))
            raw = {**raw, "params": params}
        repaired.append(raw)
    known = None if reference_keys is None else {*reference_keys, STEP_OUTPUTS_REF}
    for index, raw in enumerate(repaired):
        refs = raw.get("input_refs")
        if isinstance(refs, dict):
            # input_refs holds the ids the host reads. Any other key (a description such as
            # {"analysis": ["the previous step"]}) would be ignored at execution, so it is removed
            # here and the plan says so, instead of the step silently running without it.
            unknown = [key for key in refs if known is not None and key not in known]
            if raw.get("type") in ("create_synthesis", "compose_report"):
                # The host assembles their context independently of these references.
                refs = {key: value for key, value in refs.items() if key != STEP_OUTPUTS_REF}
                raw = repaired[index] = {**raw, "input_refs": refs or None}
            if unknown:
                named = [key for key in unknown if refs[key]]
                refs = {key: value for key, value in refs.items() if key not in unknown}
                raw = repaired[index] = {**raw, "input_refs": refs or None}
                if named:
                    notes.append(
                        f"Step {index + 1} {str(raw.get('title') or '')[:80]!r}: the planner's "
                        f"input reference {', '.join(repr(key[:40]) for key in named)} names no "
                        "earlier result the step can receive, so it was removed; the step does "
                        "not receive an earlier output."
                    )
        if isinstance(refs, dict) and isinstance(refs.get(STEP_OUTPUTS_REF), list):
            positions = []
            for value in refs[STEP_OUTPUTS_REF]:
                text = str(value).strip() if isinstance(value, (int, str)) else None
                number = int(text) if text and text.isascii() and text.isdigit() else 0
                positions.append(
                    str(kept[number])
                    if number in kept
                    else f"{number} (removed: not an allowed step type)"
                    if 1 <= number <= len(steps)
                    else value
                )
            repaired[index] = {**raw, "input_refs": {**refs, STEP_OUTPUTS_REF: positions}}
    return {**data, "steps": repaired, "assumptions": [*data["assumptions"], *notes]}


def validate_plan(
    data: object,
    *,
    offered: Sequence[str] | None = None,
    unavailable: Iterable[UnavailableStep] = (),
    max_proposed_steps: int | None = None,
) -> AgentPlan:
    """The strict gate for any plan: a model's, a host's own, or one read back from storage.

    ``offered`` limits the step types to those this run was given; without it only the shared
    vocabulary applies. ``max_proposed_steps`` is for a list a model wrote; leave it out for every
    other plan. Validation is structural. It never authorizes a step.
    """
    check_limit(max_proposed_steps)
    if not isinstance(data, dict):
        raise PlanValidationError("Planner output was not a JSON object")
    try:
        plan = AgentPlan.model_validate(data, context={PROPOSED_LIMIT: max_proposed_steps})
    except ValidationError as exc:
        raise PlanValidationError(str(exc)) from exc
    for step in plan.steps:
        try:
            required_input_paths(step)
        except StepExecutionError as exc:
            raise PlanValidationError(str(exc)) from exc
    # A reference to an earlier output must name one the step can receive; the planner is asked
    # again rather than the step running without it (unknown keys are removed by the repair).
    if problems := step_output_problems(plan.steps):
        raise RetryablePlanValidationError(" ".join(problems))
    if offered is None:
        return plan
    allowed = set(offered)
    blocked = {item.type: item for item in unavailable}
    for index, step in enumerate(plan.steps, start=1):
        item = blocked.get(step.type)
        if step.type not in allowed:
            reason = item.reason_code if item else "not_advertised_for_run"
            remediation = (
                item.remediation
                if item
                else f"Use only the exact advertised step types: {', '.join(offered) or '(none)'}."
            )
            raise PlanValidationError(
                f"Step {index} {step.title!r} uses unadvertised type {step.type!r}; "
                f"reason_code={reason}; remediation={remediation}"
            )
        if item is not None:
            # A type offered by mistake cannot override the readiness the prompt was built from.
            raise PlanValidationError(
                f"Step {index} {step.title!r} uses unavailable type {step.type!r}; "
                f"reason_code={item.reason_code}; "
                f"remediation={item.remediation}"
            )
    return plan


def read(
    request: PlanRequest, data: object, *, _origins: list[int | None] | None = None
) -> AgentPlan:
    """The plan in a model's reply to ``request``, or a :class:`PlanValidationError` whose text is
    the feedback for another attempt. The model's own steps are counted here and nowhere else."""
    raw = data.get("steps") if isinstance(data, dict) else None
    limit = request.max_proposed_steps
    if isinstance(raw, list) and limit is not None and len(raw) > limit:
        raise PlanValidationError(f"Plan has too many steps ({len(raw)} > {limit})")
    return validate_plan(
        repair_plan_data(
            data,
            reference_keys=request.reference_keys,
            _origins=[] if _origins is None else _origins,
        ),
        offered=request.offered_types,
        unavailable=request.unavailable,
        max_proposed_steps=request.max_proposed_steps,
    )


def with_research_checkpoint(plan: AgentPlan) -> AgentPlan:
    """Return a copy with a checkpoint if the proposal omitted one.

    The host decides whether the run needs a checkpoint and validates the resulting
    proposal against the tools offered for that run.
    """
    result = plan.model_copy(deep=True)
    if not any(step.type == "research_iterate" for step in result.steps):
        result.steps.append(
            AgentPlanStep(
                title="Progress checkpoint",
                type="research_iterate",
                instruction=(
                    "Review everything gathered so far against the goal, record findings and "
                    "open questions on the research ledger, and extend the plan with follow-up "
                    "steps if material gaps remain."
                ),
                expected_output="Updated research ledger; follow-up steps when gaps remain",
                requires_approval=False,
            )
        )
    return result


def extend(
    raw_steps: object,
    *,
    allowed_types: Iterable[str],
    max_steps: int,
    reference_keys: Iterable[str] | None = None,
) -> list[AgentPlanStep]:
    """The follow-up steps of a research checkpoint, each salvaged and validated on its own.

    One malformed proposal never voids the others. At most ``max_steps`` are kept, the caller's
    own allowance for one round, with at most one further checkpoint and that one last. An
    allowance of zero or less keeps none."""
    steps = raw_steps if isinstance(raw_steps, list) else []
    repaired = repair_plan_data({"steps": steps}, reference_keys=reference_keys)
    candidates = repaired["steps"] if isinstance(repaired, dict) else []
    allowed = set(allowed_types)
    out: list[AgentPlanStep] = []
    for raw in candidates:
        if len(out) >= max_steps:
            break
        if raw.get("type") not in allowed:
            continue
        try:
            step = AgentPlanStep.model_validate(raw)
        except ValidationError:
            continue
        if step.type == "apply_annotations" or (step.input_refs or {}).get(STEP_OUTPUTS_REF):
            # The checkpoint numbers no steps, so such a reference has nothing to bind to; the
            # step would run without the output it asked for. It is dropped like a malformed one.
            continue
        if step.type == "research_iterate" and any(s.type == "research_iterate" for s in out):
            continue
        out.append(step)
    # The next checkpoint always goes last so the follow-up work runs before the next review.
    out.sort(key=lambda step: step.type == "research_iterate")
    return out
