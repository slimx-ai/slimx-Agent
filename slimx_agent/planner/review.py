"""Review normalizations and generated steps against host-owned evidence obligations."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from slimx_agent.planner.build import Delivery, repair_build
from slimx_agent.planner.check import read, validate_plan
from slimx_agent.planner.contract import BuildChecks, PlanRequest
from slimx_agent.planner.schema import AgentPlan, RetryablePlanValidationError


@dataclass(frozen=True)
class PlanChange:
    original: int | None
    final: int | None
    operation: str
    reason: str
    step_type: str
    requirements: tuple[str, ...] = ()
    path: str | None = None
    references: tuple[int, ...] = ()


@dataclass(frozen=True)
class PlanReview:
    plan: AgentPlan
    changes: tuple[PlanChange, ...]
    producers: dict[str, tuple[int, ...]]


class MissingEvidence(RetryablePlanValidationError):
    """The host cannot approve a plan that no longer obtains a required input."""

    def __init__(self, missing: tuple[str, ...], changes: tuple[PlanChange, ...]):
        self.missing = missing
        self.changes = changes
        super().__init__("Supply an evidence producer for " + ", ".join(missing))


def read_review(
    request: PlanRequest,
    data: object,
    *,
    requirement_producers: Mapping[str, Sequence[int]] | None = None,
    independently_verified: frozenset[str] = frozenset(),
    delivery: Delivery | None = None,
    existing_paths: Sequence[str] = (),
    checks: BuildChecks | None = None,
) -> PlanReview:
    """Check a proposal before approval, with one lineage from model to final plan.

    The host supplies a key for each required piece of evidence and the alternative
    producers' original one-based positions. An empty list means no producer.
    A host may mark requirements independently verified only after checking current
    evidence. The proposal and its text cannot assert either fact.
    """
    originals: list[int | None] = []
    plan = read(request, data, _origins=originals)
    retained = set(originals)
    assert isinstance(data, dict)
    raw = data["steps"]
    if request.shape in ("build", "change"):
        plan, problems = repair_build(
            plan,
            required_paths=request.build.required_paths,
            implementation_revision=request.shape == "change",
            existing_paths=existing_paths,
            allow_document_only=request.build.deliverable == "documentation",
            delivery=delivery,
            checks=checks,
            _origins=originals,
        )
        if problems:
            raise RetryablePlanValidationError(" ".join(problems))
        # Host additions have no model step limit, but must be offered and ready.
        plan = validate_plan(
            plan.model_dump(), offered=request.offered_types, unavailable=request.unavailable
        )
    final = {
        position: number for number, position in enumerate(originals, 1) if position is not None
    }
    owners: dict[int, list[str]] = {}
    producers: dict[str, tuple[int, ...]] = {}
    for key, positions in (requirement_producers or {}).items():
        if (
            not isinstance(key, str)
            or not key.strip()
            or any(type(n) is not int or not 1 <= n <= len(raw) for n in positions)
        ):
            raise ValueError("expected a named requirement and original proposal positions")
        for position in positions:
            owners.setdefault(position, []).append(key)
        producers[key] = tuple(final[n] for n in positions if n in final)
    changes: list[PlanChange] = []
    for position, source in enumerate(raw, 1):
        after = final.get(position)
        affected = tuple(owners.get(position, ()))
        if after is None:
            name = source.get("type") if isinstance(source, dict) else None
            reason = "build_repair" if position in retained else "unsupported_type"
            changes.append(
                PlanChange(
                    position,
                    None,
                    "drop",
                    reason,
                    name if isinstance(name, str) and name.isidentifier() else "",
                    affected,
                )
            )
            continue
        step = plan.steps[after - 1]
        normalized = any(
            source.get(k) != getattr(step, k)
            for k in ("title", "instruction", "params", "input_refs")
        )
        if normalized or after != position:
            refs = tuple(int(value) for value in (step.input_refs or {}).get("step_outputs", ()))
            changes.append(
                PlanChange(
                    position,
                    after,
                    "normalize" if normalized else "move",
                    "references" if source.get("input_refs") != step.input_refs else "plan_repair",
                    step.type,
                    affected,
                    references=refs,
                )
            )
    for after, (original, step) in enumerate(zip(originals, plan.steps, strict=True), 1):
        if original is None:
            path = (step.params or {}).get("path")
            changes.append(
                PlanChange(
                    None,
                    after,
                    "insert",
                    "required_file" if path else "packaging",
                    step.type,
                    path=path,
                )
            )
    missing = tuple(
        key
        for key, positions in producers.items()
        if not positions and key not in independently_verified
    )
    if missing:
        raise MissingEvidence(missing, tuple(changes))
    return PlanReview(plan, tuple(changes), producers)
